import unittest

try:
    import torch
except ImportError:
    torch = None

from h3_editor import project as store
from h3_editor import vosr2
from h3_editor import vsr_decode
from h3_editor.project import add_clip, add_pending, finish_render, new_project, plan_render

FILES = {"relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors", "relayvsr/relayvsr_flash_vae_x2_fp32.safetensors"}


def rendered(quality="final", frames=124):
    """A project with one clip that has one finished take."""
    project = new_project("Test")
    clip, _ = add_clip(project, {"action": "One."})
    job, _ = plan_render(project, "Test", clip["id"], quality)
    job["id"] = "prompt-1"
    add_pending(project, job)
    finish_render(project, "prompt-1", {"filename": "x.mp4", "subfolder": "h3take_projects/Test/clips"}, {"frames": frames, "poster": "x.jpg"})
    return project, clip


class UpscaleTest(unittest.TestCase):
    def test_vosr2_is_explicit_and_can_stream_longer_clips(self):
        project, clip = rendered(frames=300)
        job, graph = plan_render(project, "Test", clip["id"], "upscale", available={vosr2.REGISTERED}, upscaler="vosr2")
        self.assertEqual(graph["31"], {"class_type": "VOSR2ModelLoader", "inputs": {"model": "VOSR2", "dtype": "default"}})
        self.assertEqual(graph["19"]["class_type"], "H3VOSR2Video")
        self.assertEqual(graph["19"]["inputs"]["file"], "h3take_projects/Test/clips/x.mp4")
        self.assertEqual(graph["19"]["inputs"]["model"], ["31", 0])
        self.assertEqual((job["upscaler"], job["upscaled"], job["size"]), ("vosr2", clip["active"], [3840, 2176]))
        self.assertNotIn("detail", job)
        with self.assertRaisesRegex(ValueError, "RelayVSR"):
            store.pick_upscaler(None, {vosr2.REGISTERED})
        with self.assertRaisesRegex(ValueError, "ComfyUI-VOSR2"):
            store.pick_upscaler("vosr2", set())
        self.assertEqual(store.pick_upscaler(None, {vosr2.REGISTERED} | FILES)[0], "relayvsr")

    def test_an_upscale_reads_the_final_and_saves_a_take_at_twice_the_size(self):
        project, clip = rendered()
        job, graph = plan_render(project, "Test", clip["id"], "upscale", available=FILES)
        self.assertEqual(graph["30"]["inputs"]["file"], "h3take_projects/Test/clips/x.mp4")
        self.assertEqual(graph["31"]["inputs"]["unet_name"], "relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors")
        self.assertEqual(graph["32"]["inputs"]["vae_name"], "relayvsr/relayvsr_flash_vae_x2_fp32.safetensors")
        self.assertEqual(graph["19"]["class_type"], "SaveVideo")
        self.assertIn("%s_%s" % (clip["id"], job["take"]), graph["19"]["inputs"]["filename_prefix"])
        self.assertEqual(job["size"], [3840, 2176])
        self.assertEqual(job["loads"], "relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors")

    def test_the_upscaled_take_is_a_final_that_names_where_it_came_from(self):
        project, clip = rendered()
        source = store.active_take(clip)
        job, _ = plan_render(project, "Test", clip["id"], "upscale", available=FILES)
        job["id"] = "prompt-2"
        add_pending(project, job)
        finish_render(project, "prompt-2", {"filename": "y.mp4", "subfolder": "h3take_projects/Test/clips"}, {"frames": 124, "poster": "y.jpg"})
        take = store.active_take(clip)
        self.assertEqual((take["quality"], take["size"], take["upscaled"]), ("final", [3840, 2176], source["id"]))
        self.assertEqual(store.take_size(project, take), (3840, 2176))
        self.assertEqual(take["models"]["profile"], source["models"]["profile"])
        self.assertEqual(len(clip["takes"]), 2)

    def test_detail_is_half_unless_asked_and_is_kept_on_the_take(self):
        project, clip = rendered()
        job, graph = plan_render(project, "Test", clip["id"], "upscale", available=FILES)
        self.assertEqual((graph["35"]["class_type"], graph["35"]["inputs"]["detail"], job["detail"]), ("H3VSRDecode", 0.5, 0.5))
        self.assertEqual((graph["35"]["inputs"]["width"], graph["35"]["inputs"]["height"]), (0, 0))
        job, graph = plan_render(project, "Test", clip["id"], "upscale", available=FILES, detail=0.25)
        self.assertEqual(graph["35"]["inputs"]["detail"], 0.25)
        job["id"] = "prompt-2"
        add_pending(project, job)
        finish_render(project, "prompt-2", {"filename": "y.mp4", "subfolder": "s"}, {"frames": 124, "poster": "y.jpg"})
        self.assertEqual(store.active_take(clip)["detail"], 0.25)

    def test_detail_outside_0_to_1_is_refused(self):
        project, clip = rendered()
        with self.assertRaisesRegex(ValueError, "from 0 to 1"):
            plan_render(project, "Test", clip["id"], "upscale", available=FILES, detail=2)

    def test_seedvr2_is_used_when_asked_for_and_installed(self):
        project, clip = rendered()
        both = FILES | {"seedvr2_3b_int8_convrot.safetensors", "seedvr2_ema_vae_fp16.safetensors"}
        job, graph = plan_render(project, "Test", clip["id"], "upscale", available=both, upscaler="seedvr2")
        self.assertEqual(graph["31"]["inputs"]["unet_name"], "seedvr2_3b_int8_convrot.safetensors")
        self.assertEqual(graph["40"]["inputs"]["resize_type.multiplier"], 2.0)
        self.assertEqual(graph["18"]["inputs"]["images"], ["47", 0])
        self.assertEqual((job["upscaler"], job["size"]), ("seedvr2", [3840, 2176]))
        self.assertNotIn("detail", job)
        self.assertNotIn("33", graph)

    def test_the_first_installed_upscaler_is_the_default(self):
        project, clip = rendered()
        only = {"seedvr2_3b_int8_convrot.safetensors", "seedvr2_ema_vae_fp16.safetensors"}
        job, _ = plan_render(project, "Test", clip["id"], "upscale", available=only)
        self.assertEqual(job["upscaler"], "seedvr2")
        job, _ = plan_render(project, "Test", clip["id"], "upscale", available=FILES | only)
        self.assertEqual(job["upscaler"], "relayvsr")

    def test_an_upscaler_that_is_not_installed_says_what_it_needs(self):
        project, clip = rendered()
        with self.assertRaisesRegex(ValueError, "SeedVR2 needs seedvr2_3b_int8_convrot.safetensors"):
            plan_render(project, "Test", clip["id"], "upscale", available=FILES, upscaler="seedvr2")
        with self.assertRaisesRegex(ValueError, "must be one of"):
            plan_render(project, "Test", clip["id"], "upscale", available=FILES, upscaler="magic")

    def test_the_status_lists_each_upscaler_and_what_is_missing(self):
        rows = {row["id"]: row for row in store.upscaler_status(FILES)}
        self.assertTrue(rows["relayvsr"]["installed"])
        self.assertEqual((rows["seedvr2"]["installed"], len(rows["seedvr2"]["missing"])), (False, 2))

    def test_an_upscaled_take_is_not_upscaled_again(self):
        project, clip = rendered()
        job, _ = plan_render(project, "Test", clip["id"], "upscale", available=FILES)
        job["id"] = "prompt-2"
        add_pending(project, job)
        finish_render(project, "prompt-2", {"filename": "y.mp4", "subfolder": "s"}, {"frames": 124, "poster": "y.jpg"})
        with self.assertRaisesRegex(ValueError, "already upscaled"):
            plan_render(project, "Test", clip["id"], "upscale", available=FILES)

    def test_a_draft_is_not_upscaled(self):
        project, clip = rendered("draft")
        with self.assertRaisesRegex(ValueError, "Render a final first"):
            plan_render(project, "Test", clip["id"], "upscale", available=FILES)

    def test_a_clip_with_no_render_is_refused(self):
        project = new_project("Test")
        clip, _ = add_clip(project, {"action": "One."})
        with self.assertRaisesRegex(ValueError, "no render"):
            plan_render(project, "Test", clip["id"], "upscale", available=FILES)

    def test_a_long_clip_is_refused(self):
        project, clip = rendered(frames=300)
        with self.assertRaisesRegex(ValueError, "300 frames"):
            plan_render(project, "Test", clip["id"], "upscale", available=FILES)

    def test_missing_files_are_named(self):
        project, clip = rendered()
        with self.assertRaisesRegex(ValueError, "relayvsr_flash_vae_x2_fp32.safetensors"):
            plan_render(project, "Test", clip["id"], "upscale", available={"relayvsr_x2_lightx2v_int8_convrot.safetensors"}, upscaler="relayvsr")

    def test_files_in_the_models_root_are_found_too(self):
        project, clip = rendered()
        flat = {"relayvsr_x2_lightx2v_int8_convrot.safetensors", "relayvsr_flash_vae_x2_fp32.safetensors"}
        _, graph = plan_render(project, "Test", clip["id"], "upscale", available=flat)
        self.assertEqual(graph["31"]["inputs"]["unet_name"], "relayvsr_x2_lightx2v_int8_convrot.safetensors")


@unittest.skipUnless(torch is not None, "requires torch")
class VSRDecodeStreamingTest(unittest.TestCase):
    @staticmethod
    def _keyframes(frames):
        # Match RelayVSR's shared-keyframe windowing with a small interval (16).
        return list(range(0, frames - 1, 16)) + [frames - 1]

    @staticmethod
    def _make_mock_vae(upscale_factor=2, latent_stride=8):
        class _Backbone:
            blocks = [object(), object()]

        class _RelayFlashStub:
            def __init__(self):
                self.upscale_factor = upscale_factor
                self.latent_stride = latent_stride
                self.backbone = _Backbone()
                self.decoded_calls = 0

            def decode_output_shape(self, input_shape, lq_images=None, detail=1.0):
                frames, h, w = lq_images.shape[:3]
                return (input_shape[0], 3, frames, h * self.upscale_factor, w * self.upscale_factor)

            def grid_rope(self, t, height, width, device):
                return torch.full((1, 1, 1), float(t), device=device)

            def prepare_condition(self, latent, freqs):
                return [latent, latent]

            def decode_frame(self, lr, dtype, freqs, freqs_past, condition, history, detail):
                self.decoded_calls += 1
                upscaled = torch.nn.functional.interpolate(
                    lr.float(), scale_factor=self.upscale_factor, mode="bilinear", align_corners=False
                )
                return upscaled, [history[0] if history[0] is not None else 1, 1]

        class _VAEStub:
            def __init__(self):
                self.first_stage_model = _RelayFlashStub()
                self.device = torch.device("cpu")
                self.output_device = torch.device("cpu")
                self.vae_dtype = torch.float32
                self.disable_offload = False

            def vae_output_dtype(self):
                return torch.float32

            def throw_exception_if_invalid(self):
                return None

        return _VAEStub()

    def test_streaming_multi_window_resize_and_shared_keyframe(self):
        frames, lq_h, lq_w = 20, 12, 16
        vae = self._make_mock_vae(upscale_factor=2, latent_stride=8)
        # Distinct luminance per frame lets us verify exact frame indexing across shared keyframe 16.
        images = torch.zeros((frames, lq_h, lq_w, 3), dtype=torch.float32)
        for i in range(frames):
            images[i].fill_(i / float(frames - 1))
        keyframes = self._keyframes(frames)
        self.assertEqual(keyframes, [0, 16, 19])
        latents = torch.zeros((1, 48, len(keyframes), 2, 2), dtype=torch.float32)
        progress = []

        class _PBar:
            def __init__(self, total):
                self.total = total

            def update(self, n):
                progress.append(n)

        out = vsr_decode.decode_relay_vsr(
            vae, latents, images, detail=0.8, width=24, height=16,
            keyframe_fn=self._keyframes, model_management=None, progress_bar=_PBar,
        )
        self.assertEqual(tuple(out.shape), (20, 16, 24, 3))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        # Keyframe 16 is decoded twice (end of window 0 and history seed of window 1) but written once.
        self.assertEqual(vae.first_stage_model.decoded_calls, frames + 1)
        self.assertEqual(sum(progress), frames)
        for i in range(frames):
            expected = i / float(frames - 1)
            self.assertAlmostEqual(float(out[i].mean()), expected, places=4)

    def test_streaming_native_2x_when_size_is_zero(self):
        frames, lq_h, lq_w = 20, 12, 16
        vae = self._make_mock_vae(upscale_factor=2, latent_stride=8)
        images = torch.full((frames, lq_h, lq_w, 3), 0.25, dtype=torch.float32)
        latents = torch.zeros((1, 48, len(self._keyframes(frames)), 2, 2), dtype=torch.float32)
        out = vsr_decode.decode_relay_vsr(
            vae, latents, images, detail=1.0, width=0, height=0,
            keyframe_fn=self._keyframes, model_management=None, progress_bar=None,
        )
        self.assertEqual(tuple(out.shape), (20, 24, 32, 3))
        self.assertAlmostEqual(float(out.mean()), 0.25, places=4)

    def test_fallback_when_relay_flash_methods_missing(self):
        calls = []

        class _PlainVAE:
            def decode(self, samples_in, vae_options=None):
                calls.append((tuple(samples_in.shape), vae_options))
                return torch.full((1, 4, 24, 32, 3), 0.5, dtype=torch.float32)

        images = torch.zeros((4, 12, 16, 3), dtype=torch.float32)
        samples = torch.zeros((1, 48, 2, 2, 2), dtype=torch.float32)
        out = vsr_decode.decode_relay_vsr(_PlainVAE(), samples, images, detail=0.6, width=20, height=14)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["detail"], 0.6)
        self.assertEqual(tuple(out.shape), (4, 14, 20, 3))
        self.assertAlmostEqual(float(out.mean()), 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
