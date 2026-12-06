"""Small-face crop-and-refine post-pass for MiniMax H3 wide shots.

Tracks small faces at full video resolution with OpenCV's YuNet detector (MIT, 232 KB),
extracts a sub-pixel smooth head-and-shoulders crop (512x512) with zero-lag quadratic
Savitzky-Golay smoothing, refines it via H3 ref2va (optionally anchored to the clip's Cast
portrait), and composites it back with per-frame face registration lock, border-ring Lab
color matching, cosine elliptical feathering, and occlusion fade.

No ComfyUI import at module level so every function is directly unit-testable.
"""

import json
import math
import os
import urllib.request

import numpy as np

try:
    from . import lips, motion_replace
except ImportError:
    import lips
    import motion_replace

YUNET_FILE = lips.FACE_FILE
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

CROP_SIZE = 512
PAD_FACTOR = 4.0
MIN_SIDE = 88
SCORE_THRESH = 0.40
MIN_DETECTED_FRAMES = 3
MAX_OCCLUSION_GAP = 8
FADE_FRAMES = 4
MAX_REGISTER_SHIFT = 24.0
FACE_DETAIL_MOST = 249

DEFAULT_STRENGTH = "balanced"
STRENGTHS = {
    "light": {
        "title": "Light",
        "sigmas": "0.675, 0.385, 0.159, 0.0",
        "about": "3 steps: stays closest to the original expression and lighting.",
    },
    "balanced": {
        "title": "Balanced",
        "sigmas": "0.76, 0.54, 0.32, 0.14, 0.0",
        "about": "4 steps: crisp identity recovery with clean collar and head lock.",
    },
    "strong": {
        "title": "Strong",
        "sigmas": "0.82, 0.62, 0.38, 0.16, 0.0",
        "about": "4 steps: strongest rebuild for severely distorted tiny faces.",
    },
}


def clean_strength(value):
    """Validate and normalize a Fix faces strength preset name."""
    if value in (None, ""):
        return DEFAULT_STRENGTH
    key = str(value).strip().lower()
    if key not in STRENGTHS:
        raise ValueError("face detail strength must be one of %s" % ", ".join(STRENGTHS))
    return key


def sigmas_for(strength=DEFAULT_STRENGTH):
    return STRENGTHS[clean_strength(strength)]["sigmas"]


def yunet_path():
    return os.path.join(lips.folder(), YUNET_FILE)


def ensure_yunet(path=None, auto_download=True):
    """Return path to YuNet ONNX face detector, downloading the 232 KB MIT model once if needed."""
    target = path or yunet_path()
    if os.path.exists(target) and os.path.getsize(target) > 10000:
        return target
    if not auto_download:
        raise FileNotFoundError(
            "YuNet face detector (%s) is missing from %s" % (YUNET_FILE, os.path.dirname(target))
        )
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".download"
    try:
        urllib.request.urlretrieve(YUNET_URL, tmp)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return target


def savgol_smooth(arr, window=15, poly=2):
    """Zero-phase local polynomial smoother preserving constant velocity at f=0 and f=N-1."""
    arr = np.asarray(arr, dtype=np.float64)
    n = len(arr)
    if n <= 2:
        return arr.copy()
    w = min(int(window) | 1, n if n % 2 == 1 else n - 1)
    if w <= poly:
        return arr.copy()
    half = w // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        a = max(0, min(n - w, i - half))
        b = a + w
        t = np.arange(a, b, dtype=np.float64) - i
        wts = np.exp(-0.5 * (t / max(1.0, half * 0.55)) ** 2)
        vander = np.vander(t, poly + 1, increasing=True)
        vw = vander * wts[:, None]
        coef, *_ = np.linalg.lstsq(vw, arr[a:b] * wts, rcond=None)
        out[i] = coef[0]
    return out


def visibility_curve(detected_mask, max_gap=MAX_OCCLUSION_GAP, fade=FADE_FRAMES):
    """Build per-frame temporal visibility alpha [0..1], bridging short drops and fading at entry/exit.

    Prevents compositing a face over an occluder or the back of a turned head when the face leaves
    or turns away for longer than `max_gap` frames.
    """
    mask = [bool(v) for v in detected_mask]
    n = len(mask)
    if not n:
        return np.zeros(0, dtype=np.float64)
    bridged = list(mask)
    i = 0
    while i < n:
        if bridged[i]:
            i += 1
            continue
        j = i
        while j < n and not bridged[j]:
            j += 1
        # Bridge interior short drops (e.g., blinks/brief motion blur) up to max_gap frames.
        if i > 0 and j < n and (j - i) <= max_gap:
            for k in range(i, j):
                bridged[k] = True
        i = j

    alpha = np.array([1.0 if v else 0.0 for v in bridged], dtype=np.float64)
    if fade <= 1:
        return alpha

    # Ramp smoothly into/out of contiguous visible segments where they meet invisible gaps.
    i = 0
    while i < n:
        if not bridged[i]:
            i += 1
            continue
        j = i
        while j < n and bridged[j]:
            j += 1
        seg_len = j - i
        # Fade in only if preceded by invisible frames
        if i > 0:
            ramp = min(int(fade), seg_len)
            for k in range(ramp):
                alpha[i + k] = min(alpha[i + k], (k + 1) / float(ramp + 1))
        # Fade out only if followed by invisible frames
        if j < n:
            ramp = min(int(fade), seg_len)
            for k in range(ramp):
                alpha[j - 1 - k] = min(alpha[j - 1 - k], (k + 1) / float(ramp + 1))
        i = j
    return alpha


def track_primary_face(frames_bgr, model_path, score_thresh=SCORE_THRESH):
    """Detect and smoothly track the primary face across every frame at full resolution."""
    import cv2

    if not len(frames_bgr):
        raise ValueError("No frames to track")
    h, w = frames_bgr[0].shape[:2]
    detector = cv2.FaceDetectorYN.create(model_path, "", (w, h), float(score_thresh))
    raw = []
    confs = []
    prev_center = None
    for frame in frames_bgr:
        _, faces = detector.detect(np.ascontiguousarray(frame))
        chosen = None
        if faces is not None and len(faces):
            if prev_center is None:
                chosen = max(faces, key=lambda f: float(f[14]) * math.sqrt(max(1.0, float(f[2] * f[3]))))
            else:
                px, py = prev_center

                def cost(f):
                    cx = float(f[0] + f[2] * 0.5)
                    cy = float(f[1] + f[3] * 0.5)
                    return math.hypot(cx - px, cy - py) / max(w, h) - 0.15 * float(f[14])

                chosen = min(faces, key=cost)
        if chosen is not None:
            fx, fy, fw, fh, conf = (
                float(chosen[0]), float(chosen[1]), float(chosen[2]), float(chosen[3]), float(chosen[14])
            )
            cx, cy = fx + fw * 0.5, fy + fh * 0.5
            prev_center = (cx, cy)
            raw.append((cx, cy, fw, fh))
            confs.append(conf)
        else:
            raw.append(None)
            confs.append(0.0)

    valid = [i for i, r in enumerate(raw) if r is not None]
    if len(valid) < min(MIN_DETECTED_FRAMES, len(frames_bgr)):
        raise ValueError("No face was found in this take. Fix faces works on shots with a visible character face.")

    n = len(frames_bgr)
    xs = np.interp(np.arange(n), valid, [raw[i][0] for i in valid])
    ys = np.interp(np.arange(n), valid, [raw[i][1] for i in valid])
    fws = np.interp(np.arange(n), valid, [raw[i][2] for i in valid])
    fhs = np.interp(np.arange(n), valid, [raw[i][3] for i in valid])

    xs_s = savgol_smooth(xs, window=15, poly=2)
    ys_s = savgol_smooth(ys, window=15, poly=2)
    fws_s = savgol_smooth(fws, window=21, poly=2)
    fhs_s = savgol_smooth(fhs, window=21, poly=2)
    alpha_temporal = visibility_curve([r is not None for r in raw])

    return {
        "cx": xs_s,
        "cy": ys_s,
        "fw": fws_s,
        "fh": fhs_s,
        "alpha_temporal": alpha_temporal,
        "detected": len(valid),
        "total": n,
        "mean_conf": float(np.mean([c for c in confs if c > 0])),
        "median_face_px": [round(float(np.median(fws_s)), 1), round(float(np.median(fhs_s)), 1)],
    }


def build_crop_boxes(track, frame_w, frame_h, pad_factor=PAD_FACTOR, min_side=MIN_SIDE):
    """Constant-size floating-point head+shoulders crop box (x0, y0, side) per frame."""
    face_span = np.maximum(track["fw"], track["fh"])
    side = int(round(max(float(min_side), float(np.percentile(face_span, 90)) * float(pad_factor))))
    side = min(side, int(frame_w), int(frame_h))
    side = max(64, (side // 2) * 2)
    boxes = []
    for i in range(len(track["cx"])):
        cx = float(track["cx"][i])
        cy = float(track["cy"][i]) + 0.15 * float(track["fh"][i])
        x0 = float(min(max(0.0, cx - side * 0.5), frame_w - side))
        y0 = float(min(max(0.0, cy - side * 0.5), frame_h - side))
        boxes.append((x0, y0, float(side)))
    return boxes, side


def crop_affine(x0, y0, side, out_size):
    """Sub-pixel pixel-center-aligned affine matrix mapping source frame -> [0..out_size) crop."""
    scale = float(out_size) / float(side)
    tx = -float(x0) * scale + 0.5 * (scale - 1.0)
    ty = -float(y0) * scale + 0.5 * (scale - 1.0)
    return np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float64)


def extract_crop_frames(frames_bgr, boxes, out_size=CROP_SIZE, target_length=None):
    """Extract sub-pixel smooth crops, optionally padding tail frames to H3's 5 + 17k grid."""
    import cv2

    crops = []
    for frame, (x0, y0, side) in zip(frames_bgr, boxes):
        mat = crop_affine(x0, y0, side, out_size)
        interp = cv2.INTER_CUBIC if out_size > side else cv2.INTER_AREA
        crops.append(cv2.warpAffine(frame, mat, (out_size, out_size), flags=interp, borderMode=cv2.BORDER_REFLECT_101))
    need = int(target_length) if target_length is not None else motion_replace.snap_grid_frames(len(crops))
    while len(crops) < need:
        crops.append(crops[-1].copy())
    return crops[:need]


def serialize_track(track, boxes, orig_frames, crop_size=CROP_SIZE):
    return json.dumps({
        "orig_frames": int(orig_frames),
        "crop_size": int(crop_size),
        "median_face_px": track.get("median_face_px"),
        "detected": int(track.get("detected", orig_frames)),
        "cx": [round(float(v), 3) for v in track["cx"]],
        "cy": [round(float(v), 3) for v in track["cy"]],
        "fw": [round(float(v), 3) for v in track["fw"]],
        "fh": [round(float(v), 3) for v in track["fh"]],
        "alpha_temporal": [round(float(v), 4) for v in track["alpha_temporal"]],
        "boxes": [[round(float(a), 3), round(float(b), 3), round(float(s), 3)] for a, b, s in boxes],
    })


def deserialize_track(text):
    data = json.loads(text)
    track = {
        "cx": np.asarray(data["cx"], dtype=np.float64),
        "cy": np.asarray(data["cy"], dtype=np.float64),
        "fw": np.asarray(data["fw"], dtype=np.float64),
        "fh": np.asarray(data["fh"], dtype=np.float64),
        "alpha_temporal": np.asarray(data.get("alpha_temporal") or [1.0] * len(data["cx"]), dtype=np.float64),
        "median_face_px": data.get("median_face_px"),
        "detected": int(data.get("detected", len(data["cx"]))),
    }
    boxes = [tuple(float(v) for v in row) for row in data["boxes"]]
    return track, boxes, int(data.get("orig_frames", len(boxes))), int(data.get("crop_size", CROP_SIZE))


def composite_refined_face(orig_frames_bgr, refined_crops_bgr, boxes, track, model_path=None, register_face=True):
    """Sub-pixel Lab-matched elliptical-feather composite with per-frame refined-face registration lock."""
    import cv2

    n = min(len(orig_frames_bgr), len(refined_crops_bgr), len(boxes))
    if n == 0:
        return []
    h, w = orig_frames_bgr[0].shape[:2]
    out_size = refined_crops_bgr[0].shape[0]
    gains = np.ones((n, 3), dtype=np.float64)
    biases = np.zeros((n, 3), dtype=np.float64)
    crop_masks = []
    alpha_temporal = track.get("alpha_temporal")
    if alpha_temporal is None or len(alpha_temporal) < n:
        alpha_temporal = np.ones(n, dtype=np.float64)

    dx_corr = np.zeros(n, dtype=np.float64)
    dy_corr = np.zeros(n, dtype=np.float64)
    if register_face and model_path and os.path.exists(model_path):
        det_ref = cv2.FaceDetectorYN.create(model_path, "", (out_size, out_size), 0.35)
        raw_dx, raw_dy = [], []
        for i in range(n):
            x0, y0, side = boxes[i]
            scale = float(out_size) / float(side)
            exp_x = (float(track["cx"][i]) - x0) * scale
            exp_y = (float(track["cy"][i]) - y0) * scale
            _, faces = det_ref.detect(np.ascontiguousarray(refined_crops_bgr[i]))
            if faces is not None and len(faces):
                best = min(faces, key=lambda f: math.hypot((f[0] + f[2] * 0.5) - exp_x, (f[1] + f[3] * 0.5) - exp_y))
                rx_c, ry_c = float(best[0] + best[2] * 0.5), float(best[1] + best[3] * 0.5)
                raw_dx.append(float(np.clip(exp_x - rx_c, -MAX_REGISTER_SHIFT, MAX_REGISTER_SHIFT)))
                raw_dy.append(float(np.clip(exp_y - ry_c, -MAX_REGISTER_SHIFT, MAX_REGISTER_SHIFT)))
            else:
                raw_dx.append(None)
                raw_dy.append(None)
        valid = [i for i, v in enumerate(raw_dx) if v is not None]
        if valid:
            dx_i = np.interp(np.arange(n), valid, [raw_dx[i] for i in valid])
            dy_i = np.interp(np.arange(n), valid, [raw_dy[i] for i in valid])
            dx_corr = savgol_smooth(dx_i, window=5, poly=2)
            dy_corr = savgol_smooth(dy_i, window=5, poly=2)

    yy_c, xx_c = np.mgrid[0:out_size, 0:out_size].astype(np.float32)

    for i in range(n):
        x0, y0, side = boxes[i]
        scale = float(out_size) / float(side)
        mat = crop_affine(x0, y0, side, out_size)
        orig_crop = cv2.warpAffine(
            orig_frames_bgr[i], mat, (out_size, out_size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        ).astype(np.float32)
        ref_crop = refined_crops_bgr[i].astype(np.float32)

        fx = (float(track["cx"][i]) - x0) * scale - float(dx_corr[i])
        fy = (float(track["cy"][i]) - y0) * scale - float(dy_corr[i])
        rx = max(12.0 * scale, float(track["fw"][i]) * 0.95 * scale)
        ry = max(14.0 * scale, float(track["fh"][i]) * 1.05 * scale)

        dist = np.sqrt(((xx_c - fx) / rx) ** 2 + ((yy_c - fy) / ry) ** 2)
        t = np.clip((dist - 0.75) / (1.45 - 0.75), 0.0, 1.0)
        alpha = 0.5 * (1.0 + np.cos(np.pi * t))
        edge_margin = max(8, int(out_size * 0.08))
        edge_x = np.minimum(xx_c, out_size - 1 - xx_c) / float(edge_margin)
        edge_y = np.minimum(yy_c, out_size - 1 - yy_c) / float(edge_margin)
        alpha *= np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)
        crop_masks.append(alpha)

        ring = alpha < 0.15
        if ring.sum() > 200:
            orig_lab = cv2.cvtColor(orig_crop / 255.0, cv2.COLOR_BGR2Lab)
            ref_lab = cv2.cvtColor(ref_crop / 255.0, cv2.COLOR_BGR2Lab)
            for ch in range(3):
                om, osd = float(orig_lab[..., ch][ring].mean()), float(orig_lab[..., ch][ring].std())
                rm, rsd = float(ref_lab[..., ch][ring].mean()), float(ref_lab[..., ch][ring].std())
                g = float(np.clip(osd / max(rsd, 1e-3), 0.85, 1.15)) if ch == 0 else 1.0
                gains[i, ch] = g
                biases[i, ch] = om - rm * g

    for ch in range(3):
        gains[:, ch] = savgol_smooth(gains[:, ch], window=15, poly=2)
        biases[:, ch] = savgol_smooth(biases[:, ch], window=15, poly=2)

    out_frames = []
    for i in range(n):
        t_alpha = float(alpha_temporal[i])
        if t_alpha <= 1e-4:
            out_frames.append(orig_frames_bgr[i].copy())
            continue
        frame = orig_frames_bgr[i].copy()
        x0, y0, side = boxes[i]
        inv_scale = float(side) / float(out_size)
        shift_x_src = float(dx_corr[i]) * inv_scale
        shift_y_src = float(dy_corr[i]) * inv_scale
        rx0 = max(0, int(math.floor(x0 + min(0.0, shift_x_src))) - 4)
        ry0 = max(0, int(math.floor(y0 + min(0.0, shift_y_src))) - 4)
        rx1 = min(w, int(math.ceil(x0 + side + max(0.0, shift_x_src))) + 4)
        ry1 = min(h, int(math.ceil(y0 + side + max(0.0, shift_y_src))) + 4)
        rw, rh = rx1 - rx0, ry1 - ry0

        ref_crop = refined_crops_bgr[i].astype(np.float32)
        ref_lab = cv2.cvtColor(ref_crop / 255.0, cv2.COLOR_BGR2Lab)
        for ch in range(3):
            ref_lab[..., ch] = ref_lab[..., ch] * gains[i, ch] + biases[i, ch]
        ref_lab[..., 0] = np.clip(ref_lab[..., 0], 0.0, 100.0)
        ref_lab[..., 1] = np.clip(ref_lab[..., 1], -127.0, 127.0)
        ref_lab[..., 2] = np.clip(ref_lab[..., 2], -127.0, 127.0)
        matched_crop = np.clip(cv2.cvtColor(ref_lab, cv2.COLOR_Lab2BGR) * 255.0, 0.0, 255.0)

        sigma_aa = max(0.0, 0.45 * (float(out_size) / float(side)))
        matched_aa = cv2.GaussianBlur(matched_crop, (0, 0), sigma_aa) if sigma_aa > 0.3 else matched_crop

        tx = (x0 + shift_x_src - rx0) + 0.5 * (inv_scale - 1.0)
        ty = (y0 + shift_y_src - ry0) + 0.5 * (inv_scale - 1.0)
        m_inv = np.array([[inv_scale, 0.0, tx], [0.0, inv_scale, ty]], dtype=np.float64)

        warped_face = cv2.warpAffine(matched_aa, m_inv, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_alpha = cv2.warpAffine(
            crop_masks[i], m_inv, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        a = np.clip(warped_alpha * t_alpha, 0.0, 1.0)[..., None]
        orig_roi = frame[ry0:ry1, rx0:rx1].astype(np.float32)
        blended = np.clip(warped_face * a + orig_roi * (1.0 - a), 0.0, 255.0).astype(np.uint8)
        frame[ry0:ry1, rx0:rx1] = blended
        out_frames.append(frame)
    return out_frames


def refine_prompt(style="", cast_ref_count=0, cast_description=""):
    """Build a focused close-up portrait prompt for the face crop refine pass."""
    parts = []
    if style and str(style).strip():
        parts.append(str(style).strip().rstrip(".") + ".")
    if cast_ref_count > 0:
        subject = "<Picture 1>"
        if cast_description and str(cast_description).strip():
            subject = "<Picture 1> (%s)" % str(cast_description).strip().rstrip(".")
        parts.append(
            "Close-up natural portrait of %s keeping the exact same head pose, gaze, facial expression, "
            "lip movement, lighting direction, and background as the source video. "
            "Crisp natural skin texture, clear eyes, sharp facial features matching <Picture 1>." % subject
        )
    else:
        parts.append(
            "Close-up natural portrait keeping the exact same head pose, gaze, facial expression, "
            "lip movement, lighting direction, and background as the source video. "
            "Crisp natural skin texture, clear eyes, sharp realistic facial features."
        )
    return " ".join(parts)
