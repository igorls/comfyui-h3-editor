"""Export an edited cut as straight-alpha WebM from a flat RGB background."""

import subprocess
import tempfile
from functools import lru_cache

import numpy as np
from PIL import Image

if __package__:
    from . import media, sprite
else:
    import media
    import sprite


MATTES = ("flat", "light")
CRF = {"best": 15, "high": 23, "small": 33}


@lru_cache(maxsize=4)
def check_encoders(ffmpeg):
    """Fail before composing the timeline on builds with no WebM alpha encoder."""
    try:
        vp9 = subprocess.run([ffmpeg, "-hide_banner", "-h", "encoder=libvpx-vp9"],
                             capture_output=True, text=True, check=True, timeout=10)
        opus = subprocess.run([ffmpeg, "-hide_banner", "-h", "encoder=libopus"],
                              capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"could not check FFmpeg for transparent WebM: {error}") from error
    if "yuva420p" not in vp9.stdout or "Encoder libopus " not in opus.stdout:
        raise RuntimeError("transparent WebM needs an FFmpeg build with VP9 alpha (libvpx-vp9) and libopus")


def matte_frame(rgb, matte):
    """Return straight RGBA for solid-backdrop footage or light on black."""
    ground, _, flat = sprite.backdrop(rgb.astype(np.float32) / 255)
    if not flat:
        raise ValueError("transparent WebM needs a flat backdrop extending to the frame edges")
    if matte == "flat":
        return np.asarray(sprite.with_matte(Image.fromarray(rgb)))
    if matte != "light":
        raise ValueError("unknown alpha matte")
    if ground.max() > 0.06:
        raise ValueError("the light matte needs a black backdrop")

    # A light plate is already composited against black. Divide the RGB by its peak to
    # store straight color, and use that peak as coverage. Compositing on black recovers
    # the original light. A short ramp suppresses the compression noise near black.
    peak = rgb.max(axis=2, keepdims=True).astype(np.float32)
    strength = ((peak - 3) / 6).clip(0, 1)
    color = rgb / np.maximum(peak, 1)
    color[strength[..., 0] == 0] = 0
    return np.concatenate(((color * 255).round(), (peak * strength).round()), axis=2).astype(np.uint8)


def export_video(source, target, width, height, fps, frames, quality, matte):
    """Read the composed cut a frame at a time and encode VP9 alpha with its mixed audio."""
    if frames < 1:
        raise ValueError("there are no frames to export")
    check_encoders(media.ffmpeg())
    decoder = media.command(["ffmpeg", "-v", "error", "-i", source, "-map", "0:v:0",
                             "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    encoder = media.command(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                             "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-i", source,
                             "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libvpx-vp9",
                             "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", str(CRF[quality]),
                             "-cpu-used", "4", "-row-mt", "1", "-auto-alt-ref", "0",
                             "-c:a", "libopus", "-b:a", "192k", target])
    picture_bytes = width * height * 3
    with tempfile.TemporaryFile() as decode_log, tempfile.TemporaryFile() as encode_log:
        with subprocess.Popen(decoder, stdout=subprocess.PIPE, stderr=decode_log) as decode:
            try:
                with subprocess.Popen(encoder, stdin=subprocess.PIPE, stderr=encode_log) as encode:
                    try:
                        for frame in range(frames):
                            picture = decode.stdout.read(picture_bytes)
                            if len(picture) != picture_bytes:
                                decode.wait()
                                decode_log.seek(0)
                                detail = decode_log.read().decode(errors="replace").strip()
                                raise RuntimeError(detail or f"the composed cut stopped at frame {frame}")
                            rgb = np.frombuffer(picture, dtype=np.uint8).reshape(height, width, 3)
                            try:
                                rgba = matte_frame(rgb, matte)
                            except ValueError as error:
                                raise ValueError(f"frame {frame}: {error}") from error
                            encode.stdin.write(rgba.tobytes())
                        encode.stdin.close()
                    except BrokenPipeError:
                        encode.wait()
                    finally:
                        if not encode.stdin.closed and encode.poll() is None:
                            encode.kill()
                    if encode.wait():
                        encode_log.seek(0)
                        detail = encode_log.read().decode(errors="replace").strip()
                        raise RuntimeError(detail or "ffmpeg could not encode VP9 with alpha")
            finally:
                if decode.poll() is None:
                    decode.kill()
