"""Needs torch and safetensors. No ComfyUI."""

import os
import tempfile
import unittest

try:
    import torch
    import safetensors.torch
    from h3_editor import holds
except ImportError:
    torch = None


class _Nested:
    """Stands in for ComfyUI's NestedTensor: the streams of an AV latent."""
    is_nested = True

    def __init__(self, tensors):
        self.tensors = tensors

    def unbind(self):
        return self.tensors


def take(frames=124, channels=4, height=2, width=3):
    """A latent whose every picture step and sound tick holds its own index, so a slice says where it came from."""
    steps = ((frames - 5) // 17) * 5 + 2
    ticks = int(round(frames / 24.0 * 40))
    video = torch.arange(steps, dtype=torch.float32).view(1, 1, steps, 1, 1).expand(1, channels, steps, height, width)
    audio = torch.arange(ticks, dtype=torch.float32).view(1, 1, 1, ticks).expand(1, 8, 2, ticks)
    return _Nested([video.clone(), audio.clone()])


@unittest.skipIf(torch is None, "needs torch and safetensors")
class GridTest(unittest.TestCase):
    def test_a_part_starts_on_a_multiple_of_17_and_is_a_legal_length(self):
        self.assertTrue(holds.on_grid(0, 39))
        self.assertTrue(holds.on_grid(85, 39))
        self.assertFalse(holds.on_grid(39, 39))
        self.assertFalse(holds.on_grid(17, 40))

    def test_sound_is_whole_steps_every_three_frames(self):
        self.assertTrue(holds.whole_ticks(51, 39))
        self.assertFalse(holds.whole_ticks(85, 39))

    def test_the_end_of_a_whole_take_is_already_on_the_grid(self):
        for frames in (39, 90, 124, 141, 362):
            self.assertEqual(holds.snap_out(frames, 39), frames)

    def test_a_trimmed_end_moves_back_by_less_than_17_frames(self):
        for out in range(39, 200):
            snapped = holds.snap_out(out, 39)
            self.assertTrue(holds.on_grid(snapped - 39, 39))
            self.assertTrue(0 <= out - snapped < 17)

    def test_an_end_stays_where_it_is_when_the_clip_has_no_frames_to_give(self):
        self.assertEqual(holds.snap_out(100, 39, least=60), 100)
        self.assertEqual(holds.snap_out(100, 39, least=51), 90)

    def test_a_trimmed_start_moves_forward_by_less_than_17_frames(self):
        for start in range(0, 100):
            snapped = holds.snap_in(start, 39, 1000)
            self.assertTrue(holds.on_grid(snapped, 39))
            self.assertTrue(0 <= snapped - start < 17)
        self.assertEqual(holds.snap_in(39, 39, 85), 39)

    def test_the_file_is_named_after_the_take(self):
        self.assertEqual(holds.hold_path("a/c1_t1_00001_.mp4"), "a/c1_t1.hold.safetensors")
        self.assertEqual(holds.hold_path("a/c1_t1_00001__edit.mp4"), "a/c1_t1.hold.safetensors")
        self.assertEqual(holds.hold_path("a/c1_t1_00001__part.mp4"), "a/c1_t1.hold.safetensors")
        self.assertEqual(holds.hold_path("a/footage.mp4"), "a/footage.hold.safetensors")

    def test_slice_window_always_covers_the_requested_frames_on_grid(self):
        for total in (39, 124, 243):
            for first, stop, minimum in ((0, 20, 5), (0, 20, 48), (18, 35, 5), (total - 10, total, 48)):
                if stop > total:
                    continue
                grid_in, grid_len = holds.slice_window(first, stop, total, min_frames=minimum)
                self.assertTrue(holds.on_grid(grid_in, grid_len))
                self.assertLessEqual(0, grid_in)
                self.assertLessEqual(grid_in, first)
                self.assertLessEqual(stop, grid_in + grid_len)
                self.assertLessEqual(grid_in + grid_len, total)
                self.assertGreaterEqual(grid_len, min(minimum, total))


@unittest.skipIf(torch is None, "needs torch and safetensors")
class FileTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "clips", "c1_t1.hold.safetensors")

    def tearDown(self):
        self.folder.cleanup()

    def test_the_whole_take_is_saved_picture_and_sound(self):
        holds.save(self.path, take(124))
        saved = safetensors.torch.load_file(self.path)
        self.assertEqual(tuple(saved["video"].shape), (1, 4, 37, 2, 3))
        self.assertEqual(tuple(saved["audio"].shape), (1, 8, 2, 207))
        self.assertEqual(saved["video"].dtype, torch.float16)

    def test_a_whole_take_comes_back_to_be_finished(self):
        holds.save(self.path, take(124))
        video, audio = holds.load_take(self.path)
        self.assertEqual((tuple(video.shape), tuple(audio.shape)), ((1, 4, 37, 2, 3), (1, 8, 2, 207)))
        self.assertEqual(video.dtype, torch.float32)
        self.assertTrue(torch.equal(video[0, 0, :, 0, 0], torch.arange(37, dtype=torch.float32)))

    def test_a_take_without_its_latents_cannot_be_finished(self):
        with self.assertRaisesRegex(FileNotFoundError, "Render it again"):
            holds.load_take(self.path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        safetensors.torch.save_file({"tail": torch.zeros(1, 4, 5, 2, 3)}, self.path)
        with self.assertRaisesRegex(ValueError, "no whole take"):
            holds.load_take(self.path)

    def test_the_last_frames_come_back_as_they_were_sampled(self):
        holds.save(self.path, take(124))
        held = holds.part(self.path, 85, 124, 124)
        self.assertEqual(held["samples"][0, 0, :, 0, 0].tolist(), [float(n) for n in range(25, 37)])

    def test_any_cut_on_the_grid_can_be_held(self):
        holds.save(self.path, take(124))
        held = holds.part(self.path, 34, 73, 124)
        self.assertEqual(held["samples"][0, 0, :, 0, 0].tolist(), [float(n) for n in range(10, 22)])
        self.assertEqual(holds.part(self.path, 0, 39, 124)["samples"][0, 0, :, 0, 0].tolist(), [float(n) for n in range(12)])

    def test_a_cut_off_the_grid_is_left_to_the_video_file(self):
        holds.save(self.path, take(124))
        self.assertIsNone(holds.part(self.path, 39, 78, 124))
        self.assertIsNone(holds.part(self.path, 80, 119, 124))

    def test_sound_comes_along_when_the_part_takes_whole_steps(self):
        holds.save(self.path, take(141))
        held = holds.part(self.path, 102, 141, 141)
        self.assertEqual(held["audio"][0, 0, 0].tolist(), [float(n) for n in range(170, 235)])
        self.assertEqual(holds.part(self.path, 51, 90, 141)["audio"][0, 0, 0, 0].item(), 85.0)

    def test_sound_is_left_to_the_file_between_steps(self):
        holds.save(self.path, take(124))
        held = holds.part(self.path, 85, 124, 124)
        self.assertNotIn("audio", held)

    def test_a_file_of_another_take_is_not_used(self):
        holds.save(self.path, take(124))
        self.assertIsNone(holds.part(self.path, 102, 141, 141))

    def test_a_picture_alone_is_saved_without_sound(self):
        holds.save(self.path, take(124).tensors[0])
        self.assertNotIn("audio", holds.part(self.path, 0, 39, 124))

    def test_a_refined_final_is_saved_at_both_sizes(self):
        holds.save(self.path, take(124), take(124, height=4, width=6))
        saved = safetensors.torch.load_file(self.path)
        self.assertEqual(tuple(saved["video"].shape), (1, 4, 37, 2, 3))
        self.assertEqual(tuple(saved["final"].shape), (1, 4, 37, 4, 6))

    def test_a_part_of_a_refined_final_comes_back_at_both_sizes(self):
        holds.save(self.path, take(124), take(124, height=4, width=6))
        held = holds.part(self.path, 85, 124, 124)
        self.assertEqual(tuple(held["samples"].shape), (1, 4, 12, 2, 3))
        self.assertEqual(tuple(held["final"].shape), (1, 4, 12, 4, 6))
        self.assertEqual(held["final"][0, 0, :, 0, 0].tolist(), [float(n) for n in range(25, 37)])

    def test_a_draft_has_no_refined_latent(self):
        holds.save(self.path, take(124))
        self.assertNotIn("final", holds.part(self.path, 85, 124, 124))

    def test_a_refined_latent_of_another_length_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not the same take"):
            holds.save(self.path, take(124), take(141, height=4, width=6))

    def test_files_from_before_whole_takes_are_still_read(self):
        video = take(124).tensors[0]
        os.makedirs(os.path.dirname(self.path))
        safetensors.torch.save_file({"head": video[:, :, :12].half().contiguous(), "tail": video[:, :, -12:].half().contiguous()}, self.path)
        self.assertEqual(holds.part(self.path, 85, 124, 124)["samples"][0, 0, 0, 0, 0].item(), 25.0)
        self.assertEqual(holds.part(self.path, 0, 39, 124)["samples"][0, 0, -1, 0, 0].item(), 11.0)
        self.assertIsNone(holds.part(self.path, 34, 73, 124))

    def test_no_file_or_a_broken_one_gives_nothing(self):
        self.assertIsNone(holds.part(self.path, 85, 124, 124))
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "wb") as f:
            f.write(b"not a safetensors file")
        self.assertIsNone(holds.part(self.path, 85, 124, 124))

    def test_load_take_slices_on_grid_and_partial_flag_blocks_extend_holds(self):
        self.assertFalse(holds.has_take(self.path))
        holds.save(self.path, take(124), partial=True)
        self.assertTrue(holds.has_take(self.path))
        # Extend/bridge holds ignore partial latents, while load_take can still load and slice them.
        self.assertIsNone(holds.part(self.path, 0, 39, 124))
        video, audio = holds.load_take(self.path, 34, 90)
        self.assertEqual(tuple(video.shape), (1, 4, 17, 2, 3))
        self.assertEqual(video[0, 0, :, 0, 0].tolist(), [float(n) for n in range(10, 27)])
        self.assertEqual(audio.shape[-1], holds.audio_ticks(56))
        with self.assertRaisesRegex(ValueError, "multiple of 17"):
            holds.load_take(self.path, 10, 49)


@unittest.skipIf(torch is None, "needs torch and safetensors")
class HeldTest(unittest.TestCase):
    def setUp(self):
        self.window = {"mode": "span", "first": 0, "ticks": 65, "total": 150, "source_second": 0.0}
        self.like = torch.zeros(1, 8, 2, 150)

    def test_a_picture_of_the_right_steps_and_size_is_held(self):
        held = {"samples": torch.ones(1, 4, 12, 22, 40)}
        self.assertIsNotNone(holds.held_picture(held, 12, 352, 640))
        self.assertIsNone(holds.held_picture(held, 12, 1088, 1920))
        self.assertIsNone(holds.held_picture(held, 7, 352, 640))
        self.assertIsNone(holds.held_picture(None, 12, 352, 640))

    def test_each_pass_of_a_final_holds_the_latent_of_its_own_size(self):
        held = {"samples": torch.zeros(1, 4, 12, 48, 84), "final": torch.ones(1, 4, 12, 68, 120)}
        self.assertEqual(holds.held_picture(held, 12, 768, 1344).max().item(), 0.0)
        self.assertEqual(holds.held_picture(held, 12, 1088, 1920).min().item(), 1.0)
        self.assertIsNone(holds.held_picture(held, 12, 352, 640))

    def test_sound_of_the_right_ticks_is_held(self):
        held = {"samples": torch.ones(1, 4, 12, 22, 40), "audio": torch.ones(1, 8, 2, 65)}
        self.assertEqual(tuple(holds.held_sound(held, self.window, self.like).shape), (1, 8, 2, 65))

    def test_sound_is_encoded_when_the_hold_has_none_or_does_not_fit(self):
        self.assertIsNone(holds.held_sound({"samples": torch.ones(1, 4, 12, 22, 40)}, self.window, self.like))
        held = {"audio": torch.ones(1, 8, 2, 60)}
        self.assertIsNone(holds.held_sound(held, self.window, self.like))
        held = {"audio": torch.ones(1, 8, 2, 65)}
        self.assertIsNone(holds.held_sound(held, dict(self.window, mode="full"), self.like))
        self.assertIsNone(holds.held_sound(held, dict(self.window, source_second=0.5), self.like))
        self.assertIsNone(holds.held_sound(held, self.window, torch.zeros(1, 16, 2, 150)))
        self.assertIsNone(holds.held_sound(held, None, self.like))


@unittest.skipIf(torch is None, "needs torch")
class AnchorLatentTest(unittest.TestCase):
    def test_zero_strength_returns_tensor_unchanged(self):
        video = torch.randn(1, 4, 16, 8, 8)
        out = holds.anchor_video_latent(video, strength=0.0, hold_steps=4)
        self.assertTrue(torch.equal(out, video))

    def test_self_anchor_keeps_held_steps_exact_and_pulls_drifted_tail(self):
        torch.manual_seed(7)
        held = torch.randn(1, 4, 6, 8, 8) * 1.0 + 2.0
        # Simulated darkened + over-contrasted generated tail.
        drifted = torch.randn(1, 4, 10, 8, 8) * 2.5 - 3.0
        video = torch.cat([held, drifted], dim=2)
        out = holds.anchor_video_latent(video, strength=1.0, mode="mean_and_std", hold_steps=6, ramp_steps=0)
        self.assertTrue(torch.equal(out[:, :, :6], held))
        ref_mean = held.mean(dim=(2, 3, 4))
        ref_std = held.std(dim=(2, 3, 4), unbiased=False)
        out_mean = out[:, :, 6:].mean(dim=(2, 3, 4))
        out_std = out[:, :, 6:].std(dim=(2, 3, 4), unbiased=False)
        self.assertTrue(torch.allclose(out_mean, ref_mean, atol=1e-4))
        self.assertTrue(torch.allclose(out_std, ref_std, atol=1e-3))

    def test_ramp_steps_blend_gradually_after_hold(self):
        held = torch.ones(1, 2, 4, 4, 4) * 10.0
        gen = torch.zeros(1, 2, 6, 4, 4)
        video = torch.cat([held, gen], dim=2)
        out = holds.anchor_video_latent(video, strength=0.6, mode="mean_only", hold_steps=4, ramp_steps=2)
        self.assertTrue(torch.equal(out[:, :, :4], held))
        # Step 4 gets weight 0.6 * 1/3 = 0.2 -> 2.0; step 5 gets 0.6 * 2/3 = 0.4 -> 4.0; step 6+ gets 0.6 -> 6.0.
        self.assertAlmostEqual(out[0, 0, 4, 0, 0].item(), 2.0, places=4)
        self.assertAlmostEqual(out[0, 0, 5, 0, 0].item(), 4.0, places=4)
        self.assertAlmostEqual(out[0, 0, 6, 0, 0].item(), 6.0, places=4)

    def test_explicit_reference_and_mean_only_preserves_std(self):
        torch.manual_seed(11)
        ref = torch.randn(1, 3, 4, 6, 6) * 0.5 + 5.0
        video = torch.randn(1, 3, 8, 6, 6) * 2.0 - 4.0
        orig_std = video.std(dim=(2, 3, 4), unbiased=False)
        out = holds.anchor_video_latent(video, reference=ref, strength=1.0, mode="mean_only", hold_steps=0)
        self.assertTrue(torch.allclose(out.mean(dim=(2, 3, 4)), ref.mean(dim=(2, 3, 4)), atol=1e-4))
        self.assertTrue(torch.allclose(out.std(dim=(2, 3, 4), unbiased=False), orig_std, atol=1e-4))

    def test_per_frame_matches_each_step_independently(self):
        torch.manual_seed(13)
        ref = torch.randn(1, 2, 4, 8, 8) + 1.0
        # Two steps with very different means.
        s0 = torch.randn(1, 2, 1, 8, 8) - 5.0
        s1 = torch.randn(1, 2, 1, 8, 8) + 7.0
        video = torch.cat([s0, s1], dim=2)
        out = holds.anchor_video_latent(video, reference=ref, strength=1.0, mode="mean_and_std", hold_steps=0, per_frame=True)
        ref_mean = ref.mean(dim=(2, 3, 4))
        self.assertTrue(torch.allclose(out[:, :, 0].mean(dim=(2, 3)), ref_mean, atol=1e-4))
        self.assertTrue(torch.allclose(out[:, :, 1].mean(dim=(2, 3)), ref_mean, atol=1e-4))

    def test_channel_mismatch_and_invalid_mode_raise(self):
        video = torch.zeros(1, 4, 6, 4, 4)
        with self.assertRaisesRegex(ValueError, "channels"):
            holds.anchor_video_latent(video, reference=torch.zeros(1, 8, 4, 4, 4), strength=0.5)
        with self.assertRaisesRegex(ValueError, "mode"):
            holds.anchor_video_latent(video, strength=0.5, mode="invalid")


if __name__ == "__main__":
    unittest.main()
