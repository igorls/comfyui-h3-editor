"""Unit tests for face_detail.py and project.plan_face_detail."""

import unittest

import numpy as np

from h3_editor import face_detail
from h3_editor import project as store


def make_project_with_final(frames=124, with_cast=True, dialogue="", footage=False):
    proj = store.new_project("WideScene")
    cast_ids = []
    if with_cast:
        proj.setdefault("cast", []).append({
            "id": "p1", "name": "Elena", "description": "Italian chef in dark apron",
            "file": "chef.jpg", "subfolder": "h3take/WideScene/cast",
        })
        cast_ids.append("p1")
    take = {
        "id": "t1", "file": "c1_t1.mp4", "subfolder": "h3take/WideScene/clips",
        "quality": "footage" if footage else "final",
        "frames": frames, "seed": 42, "size": [1920, 1088],
    }
    clip = {
        "id": "c1", "name": "Wide Plaza",
        "kind": "footage" if footage else "generated",
        "action": "" if footage else "Wide establishing shot of Elena walking across the plaza.",
        "dialogue": dialogue,
        "cast": cast_ids,
        "seconds": 5,
        "takes": [take],
        "active": "t1",
    }
    proj["clips"].append(clip)
    proj["timeline"].append({"id": "i1", "clip": "c1", "start": 0, "in": 0, "out": frames})
    return proj, clip, take


class FaceDetailMathTest(unittest.TestCase):
    def test_savgol_smooth_preserves_constant_velocity_without_boundary_lag(self):
        # Constant -4.2 px/frame pan across 30 frames: must have zero lag at f=0 and f=29
        pan = 1400.0 - 4.2 * np.arange(30, dtype=np.float64)
        smoothed = face_detail.savgol_smooth(pan, window=15, poly=2)
        self.assertLess(float(np.max(np.abs(smoothed - pan))), 1e-6)

    def test_savgol_smooth_reduces_high_frequency_jitter(self):
        base = 500.0 - 2.0 * np.arange(40, dtype=np.float64)
        noisy = base + np.where(np.arange(40) % 2 == 0, 2.0, -2.0)
        smoothed = face_detail.savgol_smooth(noisy, window=15, poly=2)
        self.assertLess(float(np.std(smoothed - base)), 0.4)

    def test_visibility_curve_bridges_short_gaps_and_fades_long_occlusions(self):
        # 10 visible, 4 missed (bridged), 10 visible, 12 missed (occluded), 10 visible
        det = [True] * 10 + [False] * 4 + [True] * 10 + [False] * 12 + [True] * 10
        alpha = face_detail.visibility_curve(det, max_gap=8, fade=4)
        self.assertEqual(len(alpha), len(det))
        # Start and end stay full 1.0 (no fade at clip boundaries when visible)
        self.assertEqual(alpha[0], 1.0)
        self.assertEqual(alpha[-1], 1.0)
        # Short 4-frame blink/blur gap stays bridged at 1.0
        self.assertTrue(all(v == 1.0 for v in alpha[10:14]))
        # Long 12-frame occlusion drops cleanly to 0.0
        self.assertTrue(all(v == 0.0 for v in alpha[24:36]))
        # 4 frames before and after the long occlusion ramp smoothly between 0 and 1
        self.assertTrue(0.0 < alpha[23] < alpha[22] < alpha[21] < alpha[20] < 1.0)
        self.assertTrue(0.0 < alpha[36] < alpha[37] < alpha[38] < alpha[39] < 1.0)

    def test_crop_boxes_and_affine_preserve_subpixel_center_and_roundtrip_track(self):
        track = {
            "cx": np.linspace(1404.3, 1360.1, 10),
            "cy": np.linspace(527.9, 525.2, 10),
            "fw": np.full(10, 18.0),
            "fh": np.full(10, 24.0),
            "alpha_temporal": np.ones(10),
            "detected": 10,
            "median_face_px": [18.0, 24.0],
        }
        boxes, side = face_detail.build_crop_boxes(track, 1920, 1088)
        self.assertEqual(side % 2, 0)
        self.assertGreaterEqual(side, face_detail.MIN_SIDE)
        # Sub-pixel float x0 preserves fractional precision (no integer snap)
        self.assertTrue(any(abs(x0 - round(x0)) > 1e-3 for x0, _, _ in boxes))
        # Crop center maps to exact pixel center of 512x512 crop
        x0, y0, s = boxes[0]
        mat = face_detail.crop_affine(x0, y0, s, 512)
        src_center = np.array([x0 + s * 0.5 - 0.5, y0 + s * 0.5 - 0.5, 1.0])
        dst_center = mat @ src_center
        self.assertAlmostEqual(float(dst_center[0]), 255.5, places=4)
        self.assertAlmostEqual(float(dst_center[1]), 255.5, places=4)

        raw = face_detail.serialize_track(track, boxes, orig_frames=10, crop_size=512)
        t2, b2, orig_n, csize = face_detail.deserialize_track(raw)
        self.assertEqual((orig_n, csize, len(b2)), (10, 512, 10))
        self.assertAlmostEqual(float(t2["cx"][0]), 1404.3, places=2)

    def test_extract_pads_to_h3_grid_and_composite_restores_exact_frame_count(self):
        # 10 synthetic 240x320 frames -> padded to 22 frames (5 + 17*1) -> composited back to 10 frames
        frames = [np.full((240, 320, 3), 120 + i, dtype=np.uint8) for i in range(10)]
        track = {
            "cx": np.full(10, 160.0),
            "cy": np.full(10, 120.0),
            "fw": np.full(10, 24.0),
            "fh": np.full(10, 30.0),
            "alpha_temporal": np.ones(10),
        }
        boxes, _ = face_detail.build_crop_boxes(track, 320, 240)
        crops = face_detail.extract_crop_frames(frames, boxes, out_size=128)
        self.assertEqual(len(crops), 22)
        self.assertEqual(crops[0].shape, (128, 128, 3))
        out = face_detail.composite_refined_face(frames, crops[:10], boxes, track, register_face=False)
        self.assertEqual(len(out), 10)
        # Pixels far outside the face ellipse stay 100% untouched
        self.assertTrue(np.array_equal(out[0][:20, :20], frames[0][:20, :20]))


class PlanFaceDetailTest(unittest.TestCase):
    def test_plan_face_detail_wires_ref2va_crop_and_cast_portrait(self):
        proj, clip, source = make_project_with_final(frames=124, with_cast=True, dialogue="Watch the sauce.")
        job, graph = store.plan_render(proj, "WideScene", clip["id"], store.FACE_DETAIL_QUALITY, detail="balanced")

        self.assertEqual(job["quality"], "final")
        self.assertEqual(job["face_fixed"], source["id"])
        self.assertEqual(job["face_strength"], "balanced")
        self.assertEqual(job["size"], [1920, 1088])

        self.assertEqual(graph["30"]["class_type"], "H3LoadClip")
        self.assertEqual(graph["280"]["class_type"], "H3ExtractFaceCrop")
        self.assertEqual(graph["281"]["class_type"], "H3CompositeFaceCrop")
        self.assertEqual(graph["10"]["inputs"]["video_mode"], "v2v")
        self.assertEqual(graph["10"]["inputs"]["strength"], "regenerate")
        self.assertEqual(graph["10"]["inputs"]["keep"], 1.0)
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (512, 512))
        self.assertEqual(graph["10"]["inputs"]["source_video"], ["280", 0])
        self.assertEqual(graph["10"]["inputs"]["audio_hold"], "full")
        self.assertEqual(graph["10"]["inputs"]["source_audio"], ["30", 1])
        self.assertEqual(graph["10"]["inputs"]["ref_images.ref_image_0"], ["50", 0])
        self.assertIn("<Picture 1>", graph["10"]["inputs"]["prompt"])
        self.assertEqual(graph["12"]["inputs"]["sigmas"], face_detail.STRENGTHS["balanced"]["sigmas"])
        self.assertEqual(graph["18"]["inputs"]["images"], ["281", 0])
        self.assertEqual(graph["18"]["inputs"]["audio"], ["30", 1])

        # finish_render preserves face_fixed & face_strength onto the accepted take
        job["id"] = "prompt-fd-1"
        store.add_pending(proj, job)
        store.finish_render(proj, "prompt-fd-1", {"filename": "c1_fd.mp4", "subfolder": "h3take/WideScene/clips"},
                            {"frames": 124, "poster": "c1_fd.jpg", "size": [1920, 1088]})
        active = store.active_take(clip)
        self.assertEqual(active["face_fixed"], "t1")
        self.assertEqual(active["face_strength"], "balanced")

    def test_plan_face_detail_works_on_silent_footage_without_cast(self):
        proj, clip, _ = make_project_with_final(frames=100, with_cast=False, footage=True)
        job, graph = store.plan_render(proj, "WideScene", clip["id"], store.FACE_DETAIL_QUALITY, detail="strong")
        # 100 frames snaps upward to 107 (5 + 17*6) for H3Take while H3CompositeFaceCrop trims back to 100
        self.assertEqual(graph["10"]["inputs"]["length"], 107)
        self.assertEqual(graph["10"]["inputs"]["audio_hold"], "off")
        self.assertNotIn("ref_images.ref_image_0", graph["10"]["inputs"])
        self.assertEqual(graph["12"]["inputs"]["sigmas"], face_detail.STRENGTHS["strong"]["sigmas"])
        self.assertEqual(job["face_strength"], "strong")

    def test_plan_face_detail_refuses_drafts_long_clips_and_bad_strengths(self):
        proj, clip, take = make_project_with_final(frames=124)
        take["quality"] = "draft"
        with self.assertRaisesRegex(ValueError, "draft"):
            store.plan_render(proj, "WideScene", clip["id"], store.FACE_DETAIL_QUALITY)

        take["quality"] = "final"
        take["frames"] = face_detail.FACE_DETAIL_MOST + 1
        with self.assertRaisesRegex(ValueError, "up to"):
            store.plan_render(proj, "WideScene", clip["id"], store.FACE_DETAIL_QUALITY)

        take["frames"] = 124
        with self.assertRaisesRegex(ValueError, "strength"):
            store.plan_render(proj, "WideScene", clip["id"], store.FACE_DETAIL_QUALITY, detail="extreme")


if __name__ == "__main__":
    unittest.main()
