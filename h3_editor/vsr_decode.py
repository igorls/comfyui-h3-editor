"""Streaming RelayVSR Flash decoder to avoid holding duplicate full-resolution frame buffers in host RAM.

No top-level ComfyUI or PyTorch imports so host unit tests can import this module directly.
"""

import contextlib
import gc


def _resize_frame(frame_bchw, out_h, out_w):
    import torch.nn.functional as F

    try:
        out = F.interpolate(frame_bchw, size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=True)
    except TypeError:
        out = F.interpolate(frame_bchw, size=(out_h, out_w), mode="bicubic", align_corners=False)
    return out.clamp_(0.0, 1.0)


def _can_stream_relay_flash(fsm):
    required = (
        "decode_output_shape",
        "decode_frame",
        "prepare_condition",
        "grid_rope",
        "backbone",
        "latent_stride",
        "upscale_factor",
    )
    return fsm is not None and all(hasattr(fsm, attr) for attr in required)


def _fallback_decode(vae, samples_in, images, detail, width, height):
    import torch

    decoded = vae.decode(samples_in, vae_options={"lq_images": images, "detail": float(detail)})
    decoded = decoded.reshape(-1, *decoded.shape[-3:])
    out_w, out_h = int(width or 0), int(height or 0)
    if out_w > 0 and out_h > 0 and (decoded.shape[1] != out_h or decoded.shape[2] != out_w):
        total = int(decoded.shape[0])
        channels = int(decoded.shape[3])
        out = torch.empty((total, out_h, out_w, channels), device=decoded.device, dtype=decoded.dtype)
        with torch.no_grad():
            for i in range(total):
                frame_bchw = decoded[i:i + 1].movedim(-1, 1).to(torch.float32)
                resized = _resize_frame(frame_bchw, out_h, out_w)
                out[i].copy_(resized[0].movedim(0, -1).to(dtype=out.dtype))
        del decoded
        return out
    return decoded


def decode_relay_vsr(
    vae,
    samples_in,
    images,
    detail=1.0,
    width=0,
    height=0,
    *,
    keyframe_fn=None,
    model_management=None,
    progress_bar=None,
):
    """Decode RelayVSR Flash latents frame by frame directly into a single NHWC buffer.

    When both ``width > 0`` and ``height > 0``, each decoded frame is resized immediately on
    the compute device before writing into the single target-sized CPU buffer, avoiding the
    multiple full 2x float32 host-RAM copies produced by ``VSRDecode`` + ``ImageScale``.

    Never calls ``unload_all_models()``: on high-VRAM hosts that offloads GPU-resident
    weights into CPU RAM and worsens host-RAM pressure.
    """
    import torch
    import torch.nn.functional as F

    detail = float(detail)
    width = int(width or 0)
    height = int(height or 0)

    if model_management is None:
        try:
            import comfy.model_management as model_management
        except ImportError:
            model_management = None

    if keyframe_fn is None:
        try:
            from comfy.ldm.wan.model_vsr import relay_keyframes as keyframe_fn
        except ImportError:
            keyframe_fn = None

    if progress_bar is None:
        try:
            from comfy.utils import ProgressBar as progress_bar
        except ImportError:
            progress_bar = None

    if hasattr(vae, "throw_exception_if_invalid"):
        vae.throw_exception_if_invalid()
    if hasattr(vae, "seamless_pad"):
        samples_in = vae.seamless_pad(samples_in, (-2, -1), 1)

    fsm = getattr(vae, "first_stage_model", None)
    if not (_can_stream_relay_flash(fsm) and keyframe_fn is not None):
        return _fallback_decode(vae, samples_in, images, detail, width, height)

    out_shape = fsm.decode_output_shape(samples_in.shape, lq_images=images, detail=detail)
    full_h, full_w = int(out_shape[-2]), int(out_shape[-1])
    b = int(samples_in.shape[0])
    frames, lq_height, lq_width = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])

    out_h, out_w = (height, width) if (width > 0 and height > 0) else (full_h, full_w)
    need_resize = out_h != full_h or out_w != full_w

    vae_device = getattr(vae, "device", samples_in.device)
    vae_dtype = getattr(vae, "vae_dtype", samples_in.dtype)
    out_dtype = vae.vae_output_dtype() if hasattr(vae, "vae_output_dtype") else torch.float32
    if hasattr(vae, "output_device"):
        out_device = vae.output_device
    elif model_management is not None and hasattr(model_management, "intermediate_device"):
        out_device = model_management.intermediate_device()
    else:
        out_device = torch.device("cpu")

    device_ctx = (
        model_management.cuda_device_context(vae_device)
        if (model_management is not None and hasattr(model_management, "cuda_device_context"))
        else contextlib.nullcontext()
    )

    with device_ctx:
        if model_management is not None and hasattr(vae, "patcher"):
            memory_used = vae.memory_used_decode(samples_in.shape, vae_dtype)
            pause_ctx = contextlib.nullcontext()
            try:
                import comfy.model_prefetch as model_prefetch

                pause_ctx = model_prefetch.pause_malloc_graph()
            except Exception:
                pass
            with pause_ctx:
                model_management.load_models_gpu(
                    [vae.patcher],
                    memory_required=memory_used,
                    force_full_load=getattr(vae, "disable_offload", False),
                )

        gc.collect()
        out = torch.empty((b * frames, out_h, out_w, 3), device=out_device, dtype=out_dtype)
        pbar = progress_bar(b * frames) if progress_bar is not None else None
        depth = len(fsm.backbone.blocks)
        keyframes = keyframe_fn(frames)
        pad_w = max(0, int(samples_in.shape[-1]) * fsm.latent_stride - lq_width)
        pad_h = max(0, int(samples_in.shape[-2]) * fsm.latent_stride - lq_height)

        with torch.no_grad():
            for bi in range(b):
                x_b = samples_in[bi:bi + 1].to(device=vae_device, dtype=vae_dtype)
                _, _, _, height_lat, width_lat = x_b.shape
                freqs = fsm.grid_rope(0, height_lat, width_lat, x_b.device)
                freqs_past = fsm.grid_rope(-1, height_lat, width_lat, x_b.device)
                start = fsm.prepare_condition(x_b[:, :, 0], freqs)

                for window, (first, last) in enumerate(zip(keyframes, keyframes[1:] or keyframes)):
                    if model_management is not None and hasattr(model_management, "throw_exception_if_processing_interrupted"):
                        model_management.throw_exception_if_processing_interrupted()
                    end = fsm.prepare_condition(x_b[:, :, min(window + 1, len(keyframes) - 1)], freqs)
                    condition = list(zip(start, end))
                    history = [None] * depth

                    lr_window = images[first:last + 1].to(device=x_b.device)[..., :3].movedim(-1, 1) * 2.0 - 1.0
                    if pad_w or pad_h:
                        lr_window = F.pad(lr_window, (0, pad_w, 0, pad_h), mode="replicate")

                    for i, frame in enumerate(range(first, last + 1)):
                        decoded, history = fsm.decode_frame(
                            lr_window[i:i + 1],
                            x_b.dtype,
                            freqs,
                            freqs_past,
                            condition,
                            history,
                            detail,
                        )
                        # Shared keyframe was already written by the previous window; here it only seeds history.
                        if window == 0 or frame > first:
                            rgb = decoded[..., :full_h, :full_w].to(torch.float32).add(1.0).div_(2.0).clamp_(0.0, 1.0)
                            if need_resize:
                                rgb = _resize_frame(rgb, out_h, out_w)
                            out[bi * frames + frame].copy_(rgb[0].movedim(0, -1).to(device=out_device, dtype=out_dtype))
                            if pbar is not None:
                                pbar.update(1)

                    start = end
                    del lr_window, condition, history

    return out
