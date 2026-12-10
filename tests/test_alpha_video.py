"""The transparent export keeps real alpha, timeline timing and the default MP4 path."""

import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from aiohttp import web

from h3_editor import alpha_video
from h3_editor import media
from h3_editor import project as store
from test_editor_api import _load_editor_api


def ffmpeg(*args):
    return subprocess.run(media.command(["ffmpeg", "-v", "error", *map(str, args)]),
                          capture_output=True, check=True, timeout=20).stdout


class MatteTests(unittest.TestCase):
    def test_flat_preserves_enclosed_black_details(self):
        rgb = np.zeros((64, 64, 3), np.uint8)
        rgb[8:56, 8:56] = [112, 145, 197]
        rgb[20:40, 20:40] = [0, 0, 0]
        result = alpha_video.matte_frame(rgb, "flat")
        self.assertEqual(result[0, 0, 3], 0)
        self.assertTrue(np.array_equal(result[18, 17], [112, 145, 197, 255]))
        self.assertTrue(np.array_equal(result[23, 23], [0, 0, 0, 255]))

    def test_black_light_matte_keeps_soft_coverage(self):
        rgb = np.zeros((64, 64, 3), np.uint8)
        rgb[30:40, 30:40] = [30, 90, 120]
        result = alpha_video.matte_frame(rgb, "light")
        self.assertEqual(result[0, 0, 3], 0)
        np.testing.assert_allclose(result[34, 34, :3] * (120 / 255), [30, 90, 120], atol=1)
        self.assertEqual(result[34, 34, 3], 120)

    def test_non_flat_edges_and_non_black_light_plate_fail(self):
        rgb = np.indices((64, 64)).sum(axis=0).astype(np.uint8)
        rgb = np.repeat(rgb[..., None], 3, axis=2) * 2
        with self.assertRaisesRegex(ValueError, "flat backdrop"):
            alpha_video.matte_frame(rgb, "flat")
        with self.assertRaisesRegex(ValueError, "black backdrop"):
            alpha_video.matte_frame(np.full((64, 64, 3), 128, np.uint8), "light")

    def test_codec_must_accept_alpha_and_opus(self):
        no_alpha = SimpleNamespace(stdout="Supported pixel formats: yuv420p")
        opus = SimpleNamespace(stdout="Encoder libopus [libopus Opus]:")
        alpha_video.check_encoders.cache_clear()
        with mock.patch.object(alpha_video.subprocess, "run", side_effect=[no_alpha, opus]):
            with self.assertRaisesRegex(RuntimeError, "VP9 alpha"):
                alpha_video.check_encoders("test-ffmpeg")
        vp9 = SimpleNamespace(stdout="Supported pixel formats: yuv420p yuva420p")
        with mock.patch.object(alpha_video.subprocess, "run", side_effect=[vp9, no_alpha]):
            with self.assertRaisesRegex(RuntimeError, "libopus"):
                alpha_video.check_encoders("test-ffmpeg")


class Request:
    match_info = {"name": "ExportTest"}

    def __init__(self, **body):
        self.body = body

    async def json(self):
        return self.body


class TimelineAlphaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name)
        self.api, _, _ = _load_editor_api(self.output, self.output)
        self.cut = store.new_project("ExportTest")
        take = {"file": "clip.mp4", "frames": 24, "quality": "footage", "id": "t1", "size": [128, 128]}
        store.add_footage(self.cut, "Test plate", take)
        self.api.write_project("ExportTest", self.cut)

    def make_footage(self):
        try:
            alpha_video.check_encoders(media.ffmpeg())
        except RuntimeError as error:
            self.skipTest(str(error))
        ffmpeg("-y", "-f", "lavfi", "-i", "color=black:s=128x128:r=24:d=1",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
               "-vf", "drawbox=x=24:y=24:w=80:h=80:color=cyan:t=fill,drawbox=x=48:y=48:w=24:h=24:color=black:t=fill",
               "-c:v", "libx264", "-c:a", "aac", self.output / "clip.mp4")

    async def test_default_and_alpha_range_plans(self):
        default = json.loads((await self.api.export(Request(plan=True))).text)["plan"]
        self.assertNotIn("format", default)
        self.assertEqual((default["width"], default["height"], default["frames"]), (128, 128, 24))
        alpha = json.loads((await self.api.export(
            Request(plan=True, format="webm-alpha", scale=0.5, range={"from": 6, "to": 19}))).text)["plan"]
        self.assertEqual((alpha["width"], alpha["height"], alpha["frames"]), (64, 64, 13))
        self.assertEqual((alpha["format"], alpha["matte"]), ("webm-alpha", "flat"))

    async def test_invalid_format_and_matte_inputs(self):
        for body in ({"format": []}, {"format": {}}, {"format": None}, {"format": "webm"},
                     {"matte": "light"}, {"format": "webm-alpha", "matte": []},
                     {"format": "webm-alpha", "matte": "unknown"}):
            with self.subTest(body=body), self.assertRaises(web.HTTPBadRequest):
                await self.api.export(Request(plan=True, **body))

    async def test_missing_encoder_fails_before_composition(self):
        with mock.patch.object(self.api.alpha_video, "check_encoders", side_effect=RuntimeError("missing alpha encoder")):
            with self.assertRaises(web.HTTPInternalServerError) as failed:
                await self.api.export(Request(format="webm-alpha"))
        self.assertIn("missing alpha encoder", failed.exception.text)
        self.assertFalse(list(self.output.glob("**/.export_*")))

    async def test_export_default_and_decode_real_alpha_range(self):
        self.make_footage()
        form = {"range": {"from": 3, "to": 11}, "scale": 0.5}
        mp4 = json.loads((await self.api.export(Request(**form))).text)
        self.assertEqual(mp4["filename"], "ExportTest_001.mp4")
        mp4_path = self.output / mp4["subfolder"] / mp4["filename"]
        opaque = ffmpeg("-i", mp4_path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgba", "-")
        self.assertEqual(len(opaque), 8 * 64 * 64 * 4)
        self.assertEqual(min(opaque[3::4]), 255)

        alpha = json.loads((await self.api.export(Request(format="webm-alpha", **form))).text)
        self.assertEqual(alpha["filename"], "ExportTest_001.webm")
        alpha_path = self.output / alpha["subfolder"] / alpha["filename"]
        decoded = ffmpeg("-c:v", "libvpx-vp9", "-i", alpha_path, "-map", "0:v:0", "-vf", "alphaextract",
                         "-f", "rawvideo", "-pix_fmt", "gray", "-")
        masks = np.frombuffer(decoded, np.uint8).reshape((-1, 64, 64))
        self.assertEqual(masks.shape[0], 8)
        self.assertLess(int(masks[:, 2, 2].max()), 4)
        self.assertGreater(int(masks[:, 32, 32].min()), 250)
        pcm = ffmpeg("-i", alpha_path, "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-")
        self.assertEqual(len(pcm) // 2, 8 * 2000)
        self.assertGreater(int(np.abs(np.frombuffer(pcm, "<i2")).max()), 500)
        self.assertFalse(list(self.output.glob("**/.export_*")))
