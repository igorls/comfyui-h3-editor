"""CPU unit tests for editor_api motion model downloader routes, mux_motion_audio, assemble_prompt_edit, assemble_splice, and edit.motion."""

import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from h3_editor import fetch
from h3_editor import project as store

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_editor_api(models_dir, output_dir, node_mappings=None, file_lists=None):
    """Import the real editor_api module in an isolated package namespace with stubbed ComfyUI globals."""
    pkg_name = "_h3_test_pkg"
    file_lists = file_lists or {}

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = str(models_dir)
    folder_paths.folder_names_and_paths = {
        k: ([os.path.join(str(models_dir), k)], {".safetensors"})
        for k in ("diffusion_models", "unet_gguf", "loras", "latent_upscale_models",
                  "text_encoders", "clip", "vae", "checkpoints", "model_patches", "background_removal")
    }
    folder_paths.filename_list_cache = {}
    folder_paths.get_output_directory = lambda: str(output_dir)
    folder_paths.get_input_directory = lambda: str(output_dir)
    folder_paths.get_user_directory = lambda: str(output_dir)
    folder_paths.get_folder_paths = lambda kind: [os.path.join(str(models_dir), kind)]
    folder_paths.get_filename_list = lambda kind: list(file_lists.get(kind, []))

    comfy_nodes = types.ModuleType("nodes")
    comfy_nodes.NODE_CLASS_MAPPINGS = dict(node_mappings or {})

    # Wire a lightweight package pointing at h3_editor/ so editor_api's relative imports resolve cleanly.
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(REPO_ROOT / "h3_editor")]
    patched = {
        "folder_paths": folder_paths,
        "nodes": comfy_nodes,
        pkg_name: pkg,
        f"{pkg_name}.fetch": fetch,
        f"{pkg_name}.project": store,
    }
    for sub in ("archive", "cuts", "listen", "lips", "scene", "detail", "media", "vosr2", "looks", "patches", "policy", "hybrid"):
        patched[f"{pkg_name}.{sub}"] = importlib.import_module(f"h3_editor.{sub}")

    with mock.patch.dict(sys.modules, patched):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.editor_api", REPO_ROOT / "h3_editor" / "editor_api.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.editor_api"] = mod
        spec.loader.exec_module(mod)
    return mod, folder_paths, comfy_nodes


class _FakeRequest:
    def __init__(self, body=None, query=None):
        self._body = body
        self.can_read_body = body is not None
        self.query = query or {}

    async def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class MotionApiRoutesTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.models_dir = os.path.join(self.tmp.name, "models")
        self.output_dir = os.path.join(self.tmp.name, "output")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        self.node_mappings = {name: object() for name in (*store.SAM3_NODES, *store.MOTION_NODES)}
        self.file_lists = {
            "diffusion_models": [store.PROFILES["hyperflow"]["unet"][0]],
            "checkpoints": [],
            "loras": [],
            "model_patches": [],
            "vae": [],
        }
        self.api, self.folder_paths, self.comfy_nodes = _load_editor_api(
            self.models_dir, self.output_dir, self.node_mappings, self.file_lists,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _run_with_stubs(self):
        return mock.patch.dict(sys.modules, {"folder_paths": self.folder_paths, "nodes": self.comfy_nodes})

    async def test_available_models_discovers_sam3_and_motion_checkpoints(self):
        self.file_lists["checkpoints"] = [store.MOTION_SAM3, store.MOTION_POSE]
        self.file_lists["model_patches"] = [store.MOTION_CONTROL_V2]
        with self._run_with_stubs():
            avail = self.api.available_models()
        self.assertIn("sam3-nodes", avail)
        self.assertIn("motion-nodes", avail)
        self.assertIn("motion-checkpoints:" + store.MOTION_SAM3, avail)
        self.assertIn("motion-control:" + store.MOTION_CONTROL_V2, avail)

    async def test_motion_setup_get_download_and_cancel_routes(self):
        # Routes are registered
        route_paths = {(m, p) for m, p, _ in self.api.ROUTES}
        self.assertIn(("GET", "/h3take/api/models/motion"), route_paths)
        self.assertIn(("POST", "/h3take/api/models/motion/download"), route_paths)
        self.assertIn(("POST", "/h3take/api/models/motion/cancel"), route_paths)

        with self._run_with_stubs():
            resp = await self.api.motion_model_setup(_FakeRequest())
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.text)
            self.assertFalse(data["ready"])
            self.assertIn("replace", data["groups"])
            self.assertIn("pose", data["groups"])
            self.assertIn("sharp", data["groups"])
            self.assertEqual(data["groups"]["replace"]["missing"], ["sam3", "swap_lora"])

            # Bad group query returns 400
            bad = await self.api.motion_model_setup(_FakeRequest(query={"groups": "nope"}))
            self.assertEqual(bad.status, 400)

            # POST /download builds exact pinned plan for requested groups and invokes fetch.start
            started = []
            with mock.patch.object(fetch, "start", side_effect=lambda plan, cb: started.append((plan, cb))), \
                 mock.patch.object(self.api, "free_space", return_value=[]):
                dl = await self.api.motion_model_download(_FakeRequest(body={"groups": ["replace"]}))
            self.assertEqual(dl.status, 200)
            self.assertEqual(len(started), 1)
            plan = started[0][0]
            self.assertEqual([item["id"] for item in plan], ["sam3", "swap_lora"])
            for item in plan:
                self.assertTrue(fetch.allowed(item["url"]), item["url"])
                self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")

            # Disk short returns 507
            short_rows = [{"folder": self.models_dir, "needs": 2_000_000_000, "free": 100_000_000}]
            with mock.patch.object(self.api, "free_space", return_value=short_rows):
                short_resp = await self.api.motion_model_download(_FakeRequest(body={"groups": ["replace"]}))
            self.assertEqual(short_resp.status, 507)

            # Active download conflict returns 409
            with mock.patch.object(fetch, "start", side_effect=fetch.Refused("already running")), \
                 mock.patch.object(self.api, "free_space", return_value=[]):
                busy_resp = await self.api.motion_model_download(_FakeRequest(body={"groups": ["replace"]}))
            self.assertEqual(busy_resp.status, 409)

            # Invalid groups body returns 400
            bad_body = await self.api.motion_model_download(_FakeRequest(body={"groups": "replace"}))
            self.assertEqual(bad_body.status, 400)

            # Cancel calls fetch.cancel and returns report
            with mock.patch.object(fetch, "cancel") as cancel_mock:
                cancel_resp = await self.api.motion_model_cancel(_FakeRequest())
            self.assertEqual(cancel_resp.status, 200)
            cancel_mock.assert_called_once()


class MotionAudioAndPromptEditTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.models_dir = os.path.join(self.tmp.name, "models")
        self.output_dir = os.path.join(self.tmp.name, "output")
        self.clips_dir = os.path.join(self.output_dir, "h3take_projects", "p", "clips")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.clips_dir, exist_ok=True)
        self.api, self.folder_paths, self.comfy_nodes = _load_editor_api(self.models_dir, self.output_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_with_stubs(self):
        return mock.patch.dict(sys.modules, {"folder_paths": self.folder_paths, "nodes": self.comfy_nodes})

    async def test_mux_motion_audio_preserves_sharp_resolution_and_handles_exact_and_trimmed_frames(self):
        source_path = os.path.join(self.clips_dir, "src.mp4")
        rendered_path = os.path.join(self.clips_dir, "out.mp4")
        with open(source_path, "wb") as f:
            f.write(b"src")
        with open(rendered_path, "wb") as f:
            f.write(b"ren")

        recorded = []

        async def fake_run(args):
            recorded.append(list(args))
            with open(args[-1], "wb") as f:
                f.write(b"muxed")
            return ""

        # Case 1: multi-window exact frame count -> -c:v copy, never scales down 1088x1920!
        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=[
                 {"width": 1088, "height": 1920, "frames": 230},
                 {"width": 1088, "height": 1920, "frames": 230},
             ]), \
             mock.patch.object(self.api.media, "has_sound", return_value=True), \
             mock.patch.object(self.api, "run", side_effect=fake_run):
            out = await self.api.mux_motion_audio(rendered_path, {
                "file": "src.mp4", "subfolder": "h3take_projects/p/clips", "in": 0, "out": 230,
            })
        self.assertEqual(out, rendered_path)
        cmd = recorded[-1]
        self.assertIn("-c:v", cmd)
        self.assertEqual(cmd[cmd.index("-c:v") + 1], "copy")
        self.assertNotIn("-shortest", cmd)
        self.assertFalse(any("scale=" in arg for arg in cmd))

        # Case 2: single-window padded (73f -> 60f) with silent source -> trims without scaling + anullsrc
        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=[
                 {"width": 1088, "height": 1920, "frames": 73},
                 {"width": 1088, "height": 1920, "frames": 60},
             ]), \
             mock.patch.object(self.api.media, "has_sound", return_value=False), \
             mock.patch.object(self.api, "run", side_effect=fake_run):
            await self.api.mux_motion_audio(rendered_path, {
                "file": "src.mp4", "subfolder": "h3take_projects/p/clips", "in": 12, "out": 72,
            })
        cmd2 = recorded[-1]
        self.assertIn("anullsrc=r=48000:cl=stereo", cmd2)
        self.assertIn("trim=end_frame=60,setpts=PTS-STARTPTS", cmd2)
        self.assertEqual(cmd2[cmd2.index("-r") + 1], "24")
        self.assertFalse(any("scale=" in arg for arg in cmd2))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    async def test_mux_motion_audio_real_ffmpeg_keeps_sharp_resolution_and_exact_frames(self):
        source_path = os.path.join(self.clips_dir, "real_src.mp4")
        rendered_path = os.path.join(self.clips_dir, "real_ren.mp4")
        # 544x960 source (3s = 72f) with sine audio; 1088x1920 rendered Sharp output (73f padded -> 60f)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=544x960:r=24:d=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", source_path,
        ], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=green:s=1088x1920:r=24:d=3.042",
            "-frames:v", "73", "-c:v", "libx264", "-pix_fmt", "yuv420p", rendered_path,
        ], check=True)

        def probe(path, count=True):
            out = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames", "-of", "json", path,
            ], text=True)
            s = json.loads(out)["streams"][0]
            return {"width": int(s["width"]), "height": int(s["height"]), "frames": int(s["nb_read_frames"]),
                    "avg_frame_rate": s["avg_frame_rate"]}

        async def probe_async(path, count=True):
            return probe(path, count)

        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=probe_async), \
             mock.patch.object(self.api.media, "has_sound", return_value=True):
            await self.api.mux_motion_audio(rendered_path, {
                "file": "real_src.mp4", "subfolder": "h3take_projects/p/clips", "in": 6, "out": 66,
            })

        result = probe(rendered_path)
        self.assertEqual((result["width"], result["height"], result["frames"]), (1088, 1920, 60))
        self.assertEqual(result["avg_frame_rate"], "24/1")

    async def test_assemble_prompt_edit_preserves_full_clip_sharp_resolution_and_keeps_partial_at_source(self):
        source_path = os.path.join(self.clips_dir, "src.mp4")
        rendered_path = os.path.join(self.clips_dir, "ren.mp4")
        with open(source_path, "wb") as f:
            f.write(b"src")
        with open(rendered_path, "wb") as f:
            f.write(b"ren")

        recorded = []

        async def fake_run(args):
            recorded.append(list(args))
            with open(args[-1], "wb") as f:
                f.write(b"edited")
            return ""

        # Full-clip Sharp edit (0..120 of 120): preserves 1088x1920 instead of scaling down to 544x960
        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=[
                 {"width": 544, "height": 960},
                 {"width": 1088, "height": 1920, "frames": 124},
                 {"width": 1088, "height": 1920, "frames": 120},
             ]), \
             mock.patch.object(self.api, "run", side_effect=fake_run):
            await self.api.assemble_prompt_edit(rendered_path, {
                "file": "src.mp4", "subfolder": "h3take_projects/p/clips", "in": 0, "out": 120, "frames": 120,
            })
        fc_full = recorded[-1][recorded[-1].index("-filter_complex") + 1]
        self.assertIn("scale=1088:1920:", fc_full)

        # Partial-clip edit (24..96 of 120): stays at original 544x960 to match prefix/suffix
        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=[
                 {"width": 544, "height": 960},
                 {"width": 1088, "height": 1920, "frames": 73},
                 {"width": 544, "height": 960, "frames": 120},
             ]), \
             mock.patch.object(self.api, "run", side_effect=fake_run):
            await self.api.assemble_prompt_edit(rendered_path, {
                "file": "src.mp4", "subfolder": "h3take_projects/p/clips", "in": 24, "out": 96, "frames": 120,
            })
        fc_partial = recorded[-1][recorded[-1].index("-filter_complex") + 1]
        self.assertIn("scale=544:960:", fc_partial)
        self.assertIn("settb=1/24,setpts=N", fc_partial)
        self.assertEqual(recorded[-1][recorded[-1].index("-r") + 1], "24")

    async def test_assemble_splice_pins_cfr_output_and_reports_a_wrong_count(self):
        source_path = os.path.join(self.clips_dir, "src.mp4")
        rendered_path = os.path.join(self.clips_dir, "ren.mp4")
        with open(source_path, "wb") as f:
            f.write(b"src")
        with open(rendered_path, "wb") as f:
            f.write(b"ren")

        recorded = []

        async def fake_run(args):
            recorded.append(list(args))
            with open(args[-1], "wb") as f:
                f.write(b"spliced")
            return ""

        splice = {"file": "src.mp4", "subfolder": "h3take_projects/p/clips", "frames": 90,
                  "in": 30, "out": 90, "trim_start": 13, "is_edit": False}
        # The join is normalized to an integer 24 fps clock and the output rate is pinned, so the
        # encoder can neither duplicate frames nor drift to a variable rate.
        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=[
                 {"width": 640, "height": 352},
                 {"width": 960, "height": 544, "frames": 73},
                 {"width": 960, "height": 544, "frames": 90},
             ]), \
             mock.patch.object(self.api, "run", side_effect=fake_run):
            out = await self.api.assemble_splice(rendered_path, splice)
        cmd = recorded[-1]
        self.assertEqual(cmd[cmd.index("-r") + 1], "24")
        self.assertNotIn("-fps_mode", cmd)
        self.assertIn("settb=1/24,setpts=N", cmd[cmd.index("-filter_complex") + 1])
        self.assertTrue(out.endswith("_part.mp4"))

        # A build that duplicates frames is reported with the numbers it produced.
        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=[
                 {"width": 640, "height": 352},
                 {"width": 960, "height": 544, "frames": 73},
                 {"width": 960, "height": 544, "frames": 93},
             ]), \
             mock.patch.object(self.api, "run", side_effect=fake_run):
            with self.assertRaises(self.api.web.HTTPInternalServerError) as caught:
                await self.api.assemble_splice(rendered_path, splice)
        self.assertIn("93 frames came back, 90 were expected", caught.exception.text)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg and ffprobe")
    async def test_assemble_splice_real_ffmpeg_keeps_exact_frames_and_cfr_timing(self):
        source_path = os.path.join(self.clips_dir, "real_src.mp4")
        rendered_path = os.path.join(self.clips_dir, "real_ren.mp4")
        # A 90-frame draft at draft size and a 73-frame refine slice at a larger size, both 24 fps.
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=640x352:r=24:d=3.75",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=32000:duration=3.75",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", source_path,
        ], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=green:s=960x544:r=24:d=3.042",
            "-frames:v", "73", "-c:v", "libx264", "-pix_fmt", "yuv420p", rendered_path,
        ], check=True)

        def probe(path, count=True):
            out = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames",
                "-show_entries", "format=duration", "-of", "json", path,
            ], text=True)
            data = json.loads(out)
            s = data["streams"][0]
            return {"width": int(s["width"]), "height": int(s["height"]), "frames": int(s["nb_read_frames"]),
                    "r_frame_rate": s["r_frame_rate"], "avg_frame_rate": s["avg_frame_rate"],
                    "duration": float(data["format"]["duration"])}

        async def probe_async(path, count=True):
            return probe(path, count)

        with self._run_with_stubs(), \
             mock.patch.object(self.api, "video_info", side_effect=probe_async):
            out = await self.api.assemble_splice(rendered_path, {
                "file": "real_src.mp4", "subfolder": "h3take_projects/p/clips", "frames": 90,
                "in": 30, "out": 90, "trim_start": 13, "is_edit": False,
            })
        result = probe(out)
        # Before the fix, a bundled static build resampled the join to 25 fps and returned 93 frames;
        # passthrough alone kept the count but left a variable-rate file a frame short in duration.
        self.assertEqual((result["width"], result["height"], result["frames"]), (960, 544, 90))
        self.assertEqual(result["r_frame_rate"], "24/1")
        self.assertEqual(result["avg_frame_rate"], "24/1")
        self.assertAlmostEqual(result["duration"], 3.75, places=5)

    async def test_backwards_compatible_edit_motion_supports_replace_up_to_30s_and_sharp_size(self):
        avail = set(store.PROFILES["hyperflow"]["unet"] + store.PROFILES["hyperflow"]["unet_text"]) | {
            "sam3-nodes",
            "motion-checkpoints:" + store.MOTION_SAM3,
            store.MOTION_SWAP_LORA,
            store.RELAYVSR_MODEL,
            store.RELAYVSR_VAE,
        }
        project = store.new_project("Legacy")
        store.set_project(project, {"format": "9:16", "sizes": {"final": "sharp"}})
        take = {"id": "orig", "file": "src.mp4", "subfolder": "h3take_projects/legacy/clips",
                "frames": 240, "size": [544, 960]}
        src, _ = store.add_footage(project, "src", take)
        job, graph = store.plan_render(project, "legacy", src["id"], "final", seed=11, available=avail, edit={
            "take": "orig", "in": 0, "out": 240, "prompt": "",
            "motion": {"character": {"file": "char.png"}, "mode": "replace", "style": "preserve"},
        })
        # Full-clip Sharp edit keeps 1088x1920 on job["size"] and runs 2-window relay
        self.assertEqual(job["size"], [1088, 1920])
        self.assertIn("328", graph)
        self.assertEqual(graph["328"]["inputs"]["trim_to"], 240)

    async def test_check_motion_cache_and_pipeline_report_and_clear(self):
        import numpy as np
        from PIL import Image

        folder = "demo_motion"
        clips_dir = os.path.join(self.output_dir, store.ROOT, folder, "clips")
        assets_dir = os.path.join(self.output_dir, store.ROOT, folder, "assets")
        os.makedirs(clips_dir, exist_ok=True)
        os.makedirs(assets_dir, exist_ok=True)

        src_path = os.path.join(clips_dir, "dance.mp4")
        with open(src_path, "wb") as f:
            f.write(b"source-mp4-bytes")
        char_path = os.path.join(assets_dir, "hero.png")
        Image.new("RGB", (32, 32), (180, 120, 90)).save(char_path)

        # Populate sidecar mask, pose, and cutout caches
        store.motion_replace.save_mask_cache(src_path, 0, np.ones((73, 16, 12), dtype=np.float32), total_frames=120)
        store.motion_replace.save_pose_cache(src_path, 0, [{"people": []}] * 73, total_frames=120)
        store.motion_replace.save_cutout_cache(char_path, np.full((32, 32, 3), 0.5, dtype=np.float32))

        src_rel = f"{store.ROOT}/{folder}/clips/dance.mp4"
        char_obj = {"file": "hero.png", "subfolder": f"{store.ROOT}/{folder}/assets"}

        with self._run_with_stubs():
            hits = self.api.check_motion_cache({"file": src_rel, "first": 0, "last": 73}, char_obj, {})
            self.assertEqual(hits, {"mask": True, "pose": True, "cutout": True})

            project = store.new_project("Demo Motion")
            store.set_project(project, {"format": "9:16"})
            src_clip, _ = store.add_footage(project, "dance", {
                "id": "t0", "file": "dance.mp4", "subfolder": f"{store.ROOT}/{folder}/clips",
                "frames": 120, "size": [544, 960],
            })
            m_clip, _ = store.add_motion_clip(
                project, src_clip["id"], first=0, last=72,
                motion={"character": char_obj, "mode": "replace", "style": "auto", "strength": 0.35},
            )

            avail = set(store.PROFILES["hyperflow"]["unet"] + store.PROFILES["hyperflow"]["unet_text"]) | {
                "sam3-nodes", "motion-checkpoints:" + store.MOTION_SAM3,
                store.MOTION_SWAP_LORA, "sdpose-nodes",
                "motion-det:" + store.MOTION_DETECTOR, "motion-pose:" + store.MOTION_POSE,
            }
            report = self.api._motion_pipeline_report(project, folder, m_clip["id"], available=avail)
            self.assertEqual(report["clip"]["id"], m_clip["id"])
            by_id = {s["id"]: s for s in report["clip"]["stages"]}
            self.assertEqual(by_id["source"]["status"], "ready")
            self.assertEqual(by_id["cutout"]["status"], "cached")
            self.assertEqual(by_id["segmentation"]["status"], "cached")
            self.assertEqual(by_id["pose"]["status"], "cached")
            self.assertIn("/motion/preview?", by_id["segmentation"]["preview_url"])
            self.assertIn("/motion/preview?", by_id["pose"]["preview_url"])
            self.assertEqual(len(report["caches"]), 3)

            # Clear mask cache via handler
            req = _FakeRequest(body={"kind": "mask", "file": src_rel})
            req.match_info = {"name": folder}
            resp = await self.api.motion_cache_clear(req)
            self.assertEqual(resp.status, 200)
            self.assertEqual(json.loads(resp.text)["removed"], 1)
            self.assertFalse(store.motion_replace.has_mask_cache(src_path, 0, 73))
            self.assertTrue(store.motion_replace.has_pose_cache(src_path, 0, 73))

            # Clear remaining caches with kind="all"
            req_all = _FakeRequest(body={"kind": "all"})
            req_all.match_info = {"name": folder}
            resp_all = await self.api.motion_cache_clear(req_all)
            self.assertEqual(json.loads(resp_all.text)["removed"], 2)
            self.assertFalse(store.motion_replace.has_pose_cache(src_path, 0, 73))
            self.assertFalse(store.motion_replace.has_cutout_cache(char_path))

            # Verify rescene + realism_fast pipeline report uses 107f windows and surfaces Pass-2 refine nodes
            m_rescene, _ = store.add_motion_clip(
                project, src_clip["id"], first=0, last=120,
                motion={"character": char_obj, "mode": "rescene", "preset": "realism_fast", "style": "photoreal"},
            )
            rep_rescene = self.api._motion_pipeline_report(project, folder, m_rescene["id"], available=avail | {"h3-image-sampler"})
            self.assertEqual(rep_rescene["clip"]["mode"], "rescene")
            self.assertEqual(rep_rescene["clip"]["preset"], "realism_fast")
            r_by_id = {s["id"]: s for s in rep_rescene["clip"]["stages"]}
            self.assertEqual(len(r_by_id["sampling"]["windows"]), 2)  # 120f > 107f -> 2 double-carry windows
            self.assertEqual(r_by_id["segmentation"]["status"], "off")
            self.assertIn("Source plate off", r_by_id["plate"]["detail"])
            self.assertIn("90", r_by_id["sampling"]["nodes"])

            # Verify Draft quality with preset="realism_fast" reports Draft (quick preview) & 124f single-pass window
            m_draft, _ = store.add_motion_clip(
                project, src_clip["id"], first=0, last=120,
                motion={"character": char_obj, "mode": "rescene", "preset": "realism_fast", "quality": "draft", "style": "photoreal"},
            )
            rep_draft = self.api._motion_pipeline_report(project, folder, m_draft["id"], available=avail | {"h3-image-sampler"})
            self.assertEqual(rep_draft["clip"]["quality"], "draft")
            self.assertEqual(rep_draft["clip"]["preset"], "realism_fast")
            d_by_id = {s["id"]: s for s in rep_draft["clip"]["stages"]}
            self.assertEqual(d_by_id["sampling"]["title"], "Diffusion (Draft)")
            self.assertIn("Draft (quick preview)", d_by_id["sampling"]["badge"])
            self.assertIn("Mode: Draft (quick preview)", d_by_id["sampling"]["detail"])
            self.assertNotIn("double latent carry", d_by_id["sampling"]["detail"])
            self.assertEqual(len(d_by_id["sampling"]["windows"]), 1)  # 120f <= 124f -> single draft window

            # Pending final job overrides saved draft quality in pipeline report
            project.setdefault("pending", []).append({"id": "job-final", "clip": m_draft["id"], "quality": "final"})
            rep_pending = self.api._motion_pipeline_report(project, folder, m_draft["id"], available=avail | {"h3-image-sampler"})
            self.assertEqual(rep_pending["clip"]["quality"], "final")
            p_by_id = {s["id"]: s for s in rep_pending["clip"]["stages"]}
            self.assertEqual(len(p_by_id["sampling"]["windows"]), 2)
            self.assertIn("Natural Skin", p_by_id["sampling"]["badge"])


class RefModApiRoutesTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.models_dir = os.path.join(self.tmp.name, "models")
        self.output_dir = os.path.join(self.tmp.name, "output")
        self.refmods_dir = os.path.join(self.models_dir, "refmods")
        os.makedirs(self.refmods_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        self.listed = ["None", "Fenka.safetensors", "Kotya.safetensors", "sub/Sarah.safetensors", "Plain.safetensors"]

        class FakeLoader:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"mod_1": (list(self.listed),)}}

        self.node_mappings = {
            "MiniMaxH3RefModsLoader": FakeLoader,
            "MiniMaxH3RefModApply": object(),
        }
        self.api, self.folder_paths, self.comfy_nodes = _load_editor_api(
            self.models_dir, self.output_dir, self.node_mappings, {},
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _run_with_stubs(self):
        return mock.patch.dict(sys.modules, {"folder_paths": self.folder_paths, "nodes": self.comfy_nodes})

    async def test_refmods_status_finds_sidecar_previews_and_refresh_clears_cache(self):
        web = self.api.web

        os.makedirs(os.path.join(self.refmods_dir, "sub"), exist_ok=True)
        with open(os.path.join(self.refmods_dir, "Fenka.JPG"), "wb") as f:
            f.write(b"\xff\xd8\xff\xd9")
        with open(os.path.join(self.refmods_dir, "Kotya.preview.png"), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
        with open(os.path.join(self.refmods_dir, "sub", "Sarah.webp"), "wb") as f:
            f.write(b"RIFFxxxxWEBP")
        # Decoy image outside refmods must never be returned via traversal.
        with open(os.path.join(self.models_dir, "secret.png"), "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")

        self.folder_paths.filename_list_cache["refmods"] = ("stale",)
        with self._run_with_stubs():
            resp = await self.api.refmods_list(_FakeRequest())
            data = json.loads(resp.text)
            self.assertNotIn("refmods", self.folder_paths.filename_list_cache)
            self.assertTrue(data["installed"])
            self.assertEqual(data["files"], ["Fenka.safetensors", "Kotya.safetensors", "sub/Sarah.safetensors", "Plain.safetensors"])
            self.assertEqual(set(data["previews"].keys()), {"Fenka.safetensors", "Kotya.safetensors", "sub/Sarah.safetensors"})

            # Safe preview serving
            file_resp = await self.api.refmod_preview(_FakeRequest(query={"file": "sub/Sarah.safetensors"}))
            self.assertIsInstance(file_resp, web.FileResponse)
            self.assertEqual(os.path.realpath(str(file_resp._path)), os.path.realpath(os.path.join(self.refmods_dir, "sub", "Sarah.webp")))

            # Missing preview or unknown/traversal names are refused with 404 / None
            self.assertIsNone(self.api.refmod_preview_path("../secret.safetensors"))
            self.assertIsNone(self.api.refmod_preview_path("/secret.safetensors"))
            self.assertIsNone(self.api.refmod_preview_path("C:\\secret.safetensors"))
            for bad in ("Plain.safetensors", "../secret.safetensors", "Missing.safetensors", ""):
                with self.assertRaises(web.HTTPNotFound):
                    await self.api.refmod_preview(_FakeRequest(query={"file": bad}))

    async def test_clip_prompt_preview_returns_compiled_reference_and_text_prompts(self):
        class _JsonRequest(_FakeRequest):
            def __init__(self, body, match_info=None):
                super().__init__(query={})
                self._body = body
                self.match_info = match_info or {"name": "demo"}

            async def json(self):
                return self._body

        project = {
            "style": "Highly realistic live-action",
            "language": "English",
            "cast": [
                {"id": "p1", "name": "Ana", "file": "ana.png", "description": "a woman in a dark coat", "voice": {"file": "ana.wav"}},
                {"id": "p2", "name": "Hallway", "file": "hall.png", "description": "a dim concrete hallway"},
            ],
            "clips": [],
            "timeline": [],
        }
        ref_clip = {
            "id": "c1",
            "action": "@Ana walks down @Hallway.",
            "camera": "Profile 3/4 shot",
            "speaker": "@Ana, hesitant",
            "dialogue": "Hello?",
            "sound": "Interior ambience.",
            "music": "",
            "cast": ["p1", "p2"],
        }
        resp = await self.api.clip_prompt_preview(_JsonRequest({"project": project, "clip": ref_clip}))
        data = json.loads(resp.text)
        self.assertTrue(data["references"])
        self.assertIn("subject_definitions:", data["prompt"])
        self.assertIn("<Subject 1> is a woman in a dark coat in <Picture 1>.", data["prompt"])
        self.assertIn("<Subject 2> is a dim concrete hallway in <Picture 2>.", data["prompt"])
        self.assertIn("<Audio 1> is the voice-timbre reference for <Subject 1> (S1).", data["prompt"])
        self.assertIn("<d>[English] Hello?</d>", data["prompt"])

        text_clip = {"id": "c2", "action": "Rain falls on a window.", "camera": "Static", "sound": "Soft rain.", "music": ""}
        resp2 = await self.api.clip_prompt_preview(_JsonRequest({"project": project, "clip": text_clip}))
        data2 = json.loads(resp2.text)
        self.assertFalse(data2["references"])
        self.assertIn("integrated_multimodal_description:", data2["prompt"])


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg is not installed")
class CutChecksAndContinuityApiTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.models_dir = os.path.join(self.tmp.name, "models")
        self.output_dir = os.path.join(self.tmp.name, "output")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        self.api, self.folder_paths, self.comfy_nodes = _load_editor_api(self.models_dir, self.output_dir)

    def tearDown(self):
        self.tmp.cleanup()

    async def test_score_cuts_and_continuity_detect_edge_fade_dips_and_clear_with_audio_crossfade(self):
        data = store.new_project("continuity_demo")
        park = store.add_cast(data, {"name": "Park", "file": "park.png", "description": "moonlit park"})
        items = []
        clips_dir = os.path.join(self.output_dir, "clips")
        os.makedirs(clips_dir, exist_ok=True)
        colors = ("red", "blue", "green", "purple", "orange", "teal")
        for idx, color in enumerate(colors):
            fname = f"c{idx}.mp4"
            fpath = os.path.join(clips_dir, fname)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", f"color={color}:s=96x54:r=24:d=3",
                "-f", "lavfi", "-i", f"anoisesrc=d=3:r=48000:a=0.25:seed={idx + 1}",
                "-t", "3", "-c:v", "libx264", "-c:a", "aac", fpath,
            ], check=True, timeout=30)
            clip, item = store.add_clip(data, {"name": f"Shot {idx + 1}", "cast": [park["id"]], "seconds": 3})
            store.accept_take(data, clip["id"], {"id": f"t{idx}", "frames": 72, "file": fname, "subfolder": "clips", "quality": "draft"})
            store.update_item(data, item["id"], {"in": 12, "out": 48, "fade_in": 3 if idx > 0 else 0, "fade_out": 3 if idx < 5 else 0}, ripple=True)
            items.append(item)

        with mock.patch.dict(sys.modules, {"folder_paths": self.folder_paths, "nodes": self.comfy_nodes}):
            rows = await self.api.score_cuts(data)
            self.assertEqual(len(rows), 5)
            self.assertTrue(all(r["sound"].get("composed") for r in rows))
            self.assertTrue(all(r["sound"]["kind"] == "dip" for r in rows), rows)
            cont = await self.api.score_continuity(data, rows)
            kinds = {c["kind"] for c in cont}
            self.assertIn("audio_dips", kinds)
            self.assertIn("framing_resets", kinds)
            self.assertIn("fragmented_cut", kinds)

            # Switch from edge fades to hard-cut audio_crossfade=6: dips disappear cleanly.
            store.set_project(data, {"audio_crossfade": 6})
            for item in items:
                store.update_item(data, item["id"], {"fade_in": 0, "fade_out": 0})
            rows2 = await self.api.score_cuts(data)
            self.assertTrue(all(r["sound"]["kind"] == "continuous" for r in rows2), rows2)
            cont2 = await self.api.score_continuity(data, rows2)
            self.assertNotIn("audio_dips", {c["kind"] for c in cont2})
            self.assertNotIn("audio_resets", {c["kind"] for c in cont2})

    async def test_save_presets_persists_custom_checkpoint_lora(self):
        payload = {
            "checkpoints": [{
                "id": "m_turbo",
                "title": "DopeRef Turbo",
                "unet": "dope_ref.safetensors",
                "base": "h3",
                "steps": {"draft": 8, "final": 8},
                "lora": {"file": "MiniMax-H3/my_turbo.safetensors", "strength": 0.85},
            }],
        }
        with mock.patch.dict(sys.modules, {"folder_paths": self.folder_paths, "nodes": self.comfy_nodes}):
            saved = await self.api.save_presets(_FakeRequest(body=payload))
            self.assertEqual(saved.status, 200)
            body = json.loads(saved.text)
            self.assertEqual(body["checkpoints"][0]["lora"], {"file": "MiniMax-H3/my_turbo.safetensors", "strength": 0.85})
            listed = await self.api.presets(_FakeRequest())
            self.assertEqual(json.loads(listed.text)["checkpoints"][0]["lora"],
                             {"file": "MiniMax-H3/my_turbo.safetensors", "strength": 0.85})


if __name__ == "__main__":
    unittest.main()
