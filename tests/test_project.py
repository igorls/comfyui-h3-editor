import copy
import re
import unittest

from h3_editor import project as project_module

from h3_editor.policy import bridge_spans, legal_length, video_span
from h3_editor.project import (clean_conditioner_url, conditioners_for, project_models, projection_for, projections_for, small_encoder_size, add_sound, remove_sound, update_sound, MODELS, PRESET_LIMIT, PROFILES, REALISM_LORAS, REFINE_TAIL, active_take, add_cast, add_clip, apply_op, cast_pictures, clean_checkpoints,
                     clip_prompt, describe, encoder_status, update_cast, export_command, export_plan, finals_status,
                     frame_of, installed_profile, is_hyperflow, item_length, linked_length, lora_status, new_project, pick_file,
                     plan_render, profile_status, project_models, refmod_graph, render_graph, render_models, set_project, slug, update_clip,
                     snap_frames, tempo_chain, without_nodes, CONTEXT_WINDOWS, REFINE_WINDOW)

HYPERFLOW = set(PROFILES["hyperflow"]["unet"] + PROFILES["hyperflow"]["unet_text"])
BASE_TURBO = set(PROFILES["h3_turbo"]["unet"] + PROFILES["h3_turbo"]["unet_text"] + [PROFILES["h3_turbo"]["lora"][0]])
FINALS = {MODELS["latent_upscaler"], MODELS["lora"]}
from h3_editor.prompting import compose_prompt, compose_reference_prompt, tag_subjects


def clip(**extra):
    base = {"id": "c1", "action": "A keeper walks to the window.", "seconds": 5, "takes": []}
    base.update(extra)
    return base


class PromptEditTest(unittest.TestCase):
    def test_renders_only_the_range_and_attaches_an_inactive_full_length_take(self):
        for kind in ("footage", "generated"):
            with self.subTest(kind=kind):
                source = {"id": "original", "file": "source.mp4", "subfolder": "h3take_projects/test/clips",
                          "frames": 124, "size": [640, 352]}
                original = clip(name="Test shot", kind=kind, takes=[source], active=source["id"])
                project = new_project("Test")
                project["clips"] = [original]
                project["timeline"] = [{"id": "i1", "clip": "c1", "start": 0, "in": 12, "out": 110}]
                before = copy.deepcopy(project["timeline"])
                job, graph = plan_render(project, "test", "c1", "draft", available=HYPERFLOW, edit={
                    "take": "original", "in": 20, "out": 96, "prompt": "Make the jacket red.",
                    "first": {"file": "frame.png", "subfolder": "h3take_projects/test/assets"},
                })
                conditioning = graph["10"]["inputs"]
                self.assertEqual((conditioning["checkpoint"], conditioning["anchor"], conditioning["length"]),
                                 ("ref2va", "start", 90))
                self.assertEqual(conditioning["ref_videos.ref_video_0"], ["213", 0])
                self.assertEqual((graph["213"]["inputs"]["first"], graph["213"]["inputs"]["last"]), (20, 96))
                self.assertEqual(graph["20"]["inputs"]["partial"], True)
                job["id"] = "render"
                project_module.add_pending(project, job)
                project_module.finish_render(project, "render", {"filename": "edited.mp4"},
                                             {"poster": "edited.jpg", "frames": 124})
                self.assertEqual(original["active"], "original")
                self.assertEqual(original["takes"][-1]["edit"]["out"], 96)
                self.assertEqual(project["timeline"], before)
                _, final_graph = plan_render(project, "test", "c1", "final", available=HYPERFLOW | FINALS, edit={
                    "take": "original", "in": 20, "out": 96, "prompt": "Make the jacket red.",
                })
                self.assertNotIn("20", final_graph)

    def test_rejects_a_missing_take_or_invalid_source_range(self):
        shot = clip(takes=[{"id": "original", "frames": 400, "file": "source.mp4"}])
        edit = {"take": "original", "in": 0, "out": 90, "prompt": "Change the sky"}
        for fields in ({"take": "stale"}, {"out": 47}, {"out": 361}, {"out": 401}, {"in": True}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                project_module.prompt_edit(shot, dict(edit, **fields))

    def test_motion_uses_pose_control_and_a_soft_character_reference(self):
        files = HYPERFLOW | BASE_TURBO | {
            "motion-nodes",
            project_module.MOTION_DETECTOR,
            "motion-checkpoints:" + project_module.MOTION_POSE,
            "motion-control:" + project_module.MOTION_CONTROL,
        }
        source = {"id": "original", "file": "source.mp4", "frames": 124, "size": [640, 352]}
        project = new_project("Dance")
        project["clips"] = [clip(name="Dance", profile="hyperflow", takes=[source], active="original")]
        project["models"] = {"unet": PROFILES["hyperflow"]["unet"][0]}
        edit = {"take": "original", "in": 20, "out": 96,
                "motion": {"character": {"file": "character.png"}, "strength": 1.4}}
        job, graph = plan_render(project, "dance", "c1", "draft", available=files, edit=edit)
        self.assertEqual(graph["10"]["inputs"]["ref_images.ref_image_0"], ["214", 0])
        self.assertNotIn("ref_videos.ref_video_0", graph["10"]["inputs"])
        self.assertNotIn("start_image", graph["10"]["inputs"])
        self.assertEqual(graph["218"]["inputs"]["bboxes"], ["216", 0])
        self.assertEqual(graph["221"]["inputs"]["strength"], 1.4)
        self.assertEqual(graph["9"]["inputs"]["model"], ["221", 0])
        self.assertEqual(job["models"]["profile"], "h3_turbo")
        self.assertEqual(job["edit"]["motion"]["profile"], "h3_turbo")
        self.assertEqual(project["clips"][0]["profile"], "hyperflow")
        with self.assertRaisesRegex(ValueError, "motion transfer needs"):
            plan_render(project, "dance", "c1", "draft", available=HYPERFLOW, edit=edit)


class PromptTest(unittest.TestCase):
    def test_three_core_fields_in_order(self):
        text = compose_prompt("Live-action, cinematic", "A keeper walks.")
        self.assertTrue(text.startswith("integrated_multimodal_description: [Shot 1] Live-action, cinematic, A keeper walks."))
        self.assertLess(text.index("overall_soundscape:"), text.index("non_diegetic_music:"))
        self.assertTrue(text.endswith("non_diegetic_music: N/A"))

    def test_dialogue_uses_the_speaker_format(self):
        text = compose_prompt("", "He turns.", speaker="The old keeper with a low voice", dialogue="Who goes there?")
        self.assertIn("The old keeper with a low voice (S1) says: <d>[English] Who goes there?</d>", text)

    def test_a_first_frame_adds_the_instruction_line(self):
        text = compose_prompt("", "He turns.", first_frame=True)
        self.assertTrue(text.startswith("For the target video, at 0.00 seconds"))
        self.assertIn("\n\nintegrated_multimodal_description:", text)


class ReferencePromptTest(unittest.TestCase):
    tom = {"name": "Tom", "description": "the elderly keeper with a white beard"}
    sea = {"name": "Sea", "description": "the black storm sea"}

    def test_six_sections_in_order(self):
        text = compose_reference_prompt("Cinematic", "@Tom walks.", subjects=[self.tom])
        names = ["subject_definitions:", "summary:", "retention_analysis:", "detailed_description:", "overall_soundscape:", "non_diegetic_music:"]
        self.assertEqual(sorted(text.index(n) for n in names), [text.index(n) for n in names])
        self.assertIn("[reference generation] <Subject 1> walks.", text)
        self.assertIn("<Subject 1> is the elderly keeper with a white beard in <Picture 1>.", text)

    def test_frames_take_the_first_picture_numbers(self):
        text = compose_reference_prompt("", "@Tom walks.", subjects=[self.tom], first_frame=True, last_frame=True)
        self.assertIn("<Picture 1> is the first frame of [Shot 1].", text)
        self.assertIn("<Picture 2> is the last frame of [Shot 1].", text)
        self.assertIn("in <Picture 3>.", text)
        self.assertIn("The shot begins from <Picture 1>.", text)
        self.assertIn("The shot ends on <Picture 2>.", text)
        self.assertIn("[keyframe completion + reference generation]", text)

    def test_an_unmentioned_subject_is_still_placed_in_the_shot(self):
        text = compose_reference_prompt("", "Rain falls.", subjects=[self.tom])
        self.assertIn("[Shot 1] <Subject 1> appears in the shot. Rain falls.", text)

    def test_names_become_tags_whatever_the_case(self):
        self.assertEqual(tag_subjects("@tom and @SEA", [self.tom, self.sea]), "<Subject 1> and <Subject 2>")

    def test_a_speaker_can_be_a_subject(self):
        text = compose_reference_prompt("", "@Tom turns.", subjects=[self.tom], speaker="@Tom", dialogue="Who goes there?")
        self.assertIn("<Subject 1> (S1) says: <d>[English] Who goes there?</d>", text)


class ProjectTest(unittest.TestCase):
    def test_slug_keeps_paths_inside_the_folder(self):
        self.assertEqual(slug("My Scene"), "My_Scene")
        self.assertEqual(slug("../../etc"), "etc")
        with self.assertRaises(ValueError):
            slug("../..")

    def test_lengths_snap_to_the_h3_grid(self):
        self.assertEqual(snap_frames(5), 124)
        self.assertEqual((snap_frames(3.3) - 5) % 17, 0)
        self.assertEqual(snap_frames(0.1), 22)

    def test_a_clip_renders_to_its_own_file(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3)
        self.assertEqual(graph["19"]["inputs"]["filename_prefix"], "h3take_projects/x/clips/c1_t1")
        self.assertEqual(graph["10"]["inputs"]["width"], 640)
        self.assertEqual(graph["12"]["inputs"]["steps"], 4)
        self.assertIn("integrated_multimodal_description", graph["10"]["inputs"]["prompt"])

    def test_a_clip_renders_with_the_moving_preview(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3)
        self.assertEqual(graph["13"]["inputs"]["model"], ["9", 0])
        self.assertEqual(graph["9"]["inputs"]["folder"], "h3take_projects/x/preview")

    def test_a_long_final_refines_in_windows_and_draws_its_first_pass_whole(self):
        project = new_project("x")
        project["format"] = "9:16"
        graph = render_graph(project, "x", clip(seconds=20.75), "t1", "final", 3)
        self.assertEqual(graph["10"]["inputs"]["length"], 498)
        windows = graph["99"]
        self.assertEqual(windows["class_type"], CONTEXT_WINDOWS)
        self.assertEqual((windows["inputs"]["context_length"], windows["inputs"]["context_overlap"]), REFINE_WINDOW)
        self.assertEqual(windows["inputs"]["model"], ["9", 0])
        self.assertEqual(graph["88"]["inputs"]["model"], ["99", 0])
        self.assertEqual(graph["13"]["inputs"]["model"], ["9", 0])

    def test_a_final_up_to_a_long_take_and_a_long_draft_have_no_windows(self):
        project = new_project("x")
        self.assertNotIn("99", render_graph(project, "x", clip(seconds=10.0), "t1", "final", 3))
        self.assertNotIn("99", render_graph(project, "x", clip(seconds=20.75), "t1", "draft", 3))

    def test_without_the_windows_node_a_long_final_refines_whole(self):
        graph = render_graph(new_project("x"), "x", clip(seconds=20.75), "t1", "final", 3)
        plain = without_nodes(graph, {CONTEXT_WINDOWS})
        self.assertNotIn("99", plain)
        self.assertEqual(plain["88"]["inputs"]["model"], ["9", 0])
        self.assertIn("99", graph)

    def test_a_prompt_only_clip_renders_on_hyperflow_fl2va(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3)
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")
        self.assertEqual(graph["1"]["inputs"]["unet_name"], MODELS["unet_text"])
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "fl2va")
        self.assertEqual(graph["12"], {"class_type": "H3HyperFlowSigmas", "inputs": {"model": ["5", 0], "steps": 4}})

    def test_a_clip_with_references_renders_on_hyperflow_ref2va(self):
        graph = render_graph(new_project("x"), "x", clip(first={"file": "f.png"}), "t1", "draft", 3)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], MODELS["unet"])
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "ref2va")

    def test_a_final_is_refined_at_the_larger_size(self):
        project = new_project("x")
        project["format"] = "9:16"
        graph = render_graph(project, "x", clip(), "t1", "final", 3)
        self.assertEqual(graph["12"]["inputs"]["steps"], 6)
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (768, 1344))
        self.assertEqual((graph["80"]["inputs"]["width"], graph["80"]["inputs"]["height"]), (1088, 1920))
        self.assertEqual(graph["82"]["inputs"]["samples"], ["15", 0])
        self.assertEqual((graph["82"]["inputs"]["width"], graph["82"]["inputs"]["height"]), (1088, 1920))
        self.assertEqual(graph["83"]["inputs"], {"upscaled": ["82", 0], "take": ["80", 1]})
        self.assertEqual(graph["87"]["inputs"], {"sigmas": ["12", 0], "step": 3})
        self.assertEqual(graph["88"]["inputs"]["conditioning"], ["80", 0])
        self.assertEqual(graph["90"]["inputs"]["sigmas"], ["87", 1])
        self.assertEqual(graph["18"]["inputs"]["images"], ["91", 0])
        # The sound is the first pass's.
        self.assertEqual(graph["18"]["inputs"]["audio"], ["17", 0])
        self.assertEqual(render_models(graph)["upscaler"], MODELS["latent_upscaler"])

    def test_a_final_samples_both_passes_with_the_realism_slider(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "final", 3)
        self.assertEqual(graph["95"]["inputs"], {"model": ["1", 0], "lora_name": MODELS["lora"], "strength": 1.2, "start_sigma": 0.93})
        # HyperFlow's six steps after the video shift of 12. The slider must reach most of them: at a
        # start of 0.75 it only joined for the last three, and finals came out nearly as without it.
        steps = [1.0, 0.983, 0.915, 0.675, 0.385, 0.159]
        self.assertGreaterEqual(sum(1 for s in steps if s <= graph["95"]["inputs"]["start_sigma"]), 4)
        self.assertEqual(graph["5"]["inputs"]["model"], ["95", 0])
        used = render_models(graph)
        self.assertEqual((used["lora"], used["lora_strength"]), (MODELS["lora"], 1.2))

    def test_a_linked_final_runs_the_realism_slider_at_half_strength(self):
        # Its held frames went through the slider already: at full strength a chain of extensions grows harsher with
        # each one, and with none the skin turns waxy. Half keeps the texture without piling it up.
        project = new_project("x")
        made, item = add_clip(project, {"action": "A keeper walks to the window.", "seconds": 5})
        project_module.accept_take(project, made["id"], {"id": "t0", "file": "a.mp4", "subfolder": "s", "frames": 124,
                                                         "quality": "final"})
        after, _ = project_module.add_linked(project, item["id"], "extend_after", action="She opens it.")
        graph = render_graph(project, "x", after, "t1", "final", 3)
        self.assertAlmostEqual(graph["95"]["inputs"]["strength"], 0.6)
        self.assertAlmostEqual(render_models(graph)["lora_strength"], 0.6)
        # The clip it carries on from runs it at the project's strength.
        self.assertAlmostEqual(render_graph(project, "x", made, "t2", "final", 3)["95"]["inputs"]["strength"], 1.2)
        # The share follows the project's own setting, and a project that turns it off turns it off everywhere.
        set_project(project, {"realism": 0.8})
        self.assertAlmostEqual(render_graph(project, "x", after, "t1", "final", 3)["95"]["inputs"]["strength"], 0.4)
        set_project(project, {"realism": 0})
        self.assertNotIn("95", render_graph(project, "x", after, "t1", "final", 3))
        # Drafts never run it.
        self.assertNotIn("95", render_graph(project, "x", after, "t1", "draft", 3))

    def test_the_refine_take_holds_what_the_first_take_holds(self):
        track = {"file": "t.wav", "subfolder": "s", "from": 2.0}
        graph = render_graph(new_project("x"), "x", clip(track=track, first={"file": "f.png"}), "t1", "final", 3)
        first, refine = graph["10"]["inputs"], graph["80"]["inputs"]
        for key in ("audio_hold", "source_audio", "start_image", "anchor", "prompt"):
            self.assertEqual(refine[key], first[key])

    def test_each_profile_builds_its_own_graph(self):
        for name, family in PROFILES.items():
            project = new_project("x")
            project["profile"] = name
            for quality in ("draft", "final"):
                with self.subTest(profile=name, quality=quality):
                    graph = render_graph(project, "x", clip(first={"file": "f.png"}), "t1", quality, 3)
                    # A family that hands its finals to another one renders them as that one does.
                    profile = PROFILES[family["finals"]] if quality == "final" and family.get("finals") else family
                    unet = profile["unet"][0]
                    self.assertEqual(graph["1"]["inputs"]["unet_name"], unet)
                    self.assertEqual(graph["10"]["inputs"]["checkpoint"], "ref2va")
                    self.assertEqual(graph["11"]["inputs"]["sampler_name"], profile["sampler"])
                    sigmas = graph["12"]
                    if is_hyperflow(unet):
                        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")
                        self.assertEqual(sigmas["class_type"], "H3HyperFlowSigmas")
                    else:
                        self.assertEqual(graph["1"]["class_type"], "UNETLoader")
                        if profile.get("scheduler") == "beta57":
                            self.assertEqual(sigmas["class_type"], "BetaSamplingScheduler")
                        elif profile.get("sigmas"):
                            self.assertEqual(sigmas, {"class_type": "ManualSigmas", "inputs": {"sigmas": profile["sigmas"]}})
                        else:
                            self.assertEqual((sigmas["class_type"], sigmas["inputs"]["scheduler"]), ("BasicScheduler", "simple"))
                    self.assertEqual(project_module.sigma_steps(sigmas), profile["steps"][quality])
                    if profile.get("lora"):
                        self.assertEqual(graph["94"]["inputs"]["model"], ["1", 0])
                        self.assertEqual(graph["94"]["inputs"]["lora_name"], profile["lora"][0])
                    else:
                        self.assertNotIn("94", graph)
                    if quality == "final":
                        self.assertEqual(graph["95"]["inputs"]["model"], ["94", 0] if profile.get("lora") else ["1", 0])
                        self.assertEqual(graph["5"]["inputs"]["model"], ["95", 0])
                        refine = graph["87"]
                        if profile.get("refine_sigmas"):
                            self.assertEqual(refine, {"class_type": "ManualSigmas", "inputs": {"sigmas": profile["refine_sigmas"]}})
                            self.assertEqual(graph["90"]["inputs"]["sigmas"], ["87", 0])
                        else:
                            self.assertEqual(refine["inputs"], {"sigmas": ["12", 0], "step": profile["refine_from"]})
                            self.assertEqual(graph["90"]["inputs"]["sigmas"], ["87", 1])
                    else:
                        self.assertEqual(graph["5"]["inputs"]["model"], ["94", 0] if profile.get("lora") else ["1", 0])

    def test_a_prompt_only_clip_uses_the_familys_fl2va_or_else_its_ref2va(self):
        for name, checkpoint in (("hyperflow", "fl2va"), ("h3", "fl2va"), ("singularity", "ref2va")):
            project = new_project("x")
            project["profile"] = name
            graph = render_graph(project, "x", clip(), "t1", "draft", 3)
            expected = (PROFILES[name].get("unet_text") or PROFILES[name]["unet"])[0]
            self.assertEqual((graph["1"]["inputs"]["unet_name"], graph["10"]["inputs"]["checkpoint"]), (expected, checkpoint))

    def test_a_profiles_files_are_found_among_the_installed_ones(self):
        installed = {"DasiwaMinimaxH3_dasiwaHybridV4Turbo_123.safetensors", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"}
        self.assertEqual(pick_file(PROFILES["dasiwa_turbo"]["unet"], installed), "DasiwaMinimaxH3_dasiwaHybridV4Turbo_123.safetensors")
        self.assertIsNone(pick_file(PROFILES["dasiwa"]["unet"], installed))
        rows = {row["id"]: row for row in profile_status(installed)}
        self.assertTrue(rows["h3"]["available"])
        self.assertEqual(rows["h3_turbo"]["missing"], [PROFILES["h3_turbo"]["lora"][0]])
        self.assertFalse(rows["hyperflow"]["available"])
        project = new_project("x")
        project["profile"] = "h3"
        # Without its fl2va installed, a family renders prompt-only clips on its ref2va.
        self.assertIsNone(project_models(project, {"minimax_h3_ref2va_pruned_int8_convrot.safetensors"})["unet_text"])

    def test_an_unknown_profile_is_refused_and_an_old_one_renders_on_hyperflow(self):
        with self.assertRaises(ValueError):
            set_project(new_project("x"), {"profile": "nope"})
        project = new_project("x")
        project["profile"] = "gone"
        self.assertEqual(render_graph(project, "x", clip(), "t1", "draft", 3)["1"]["inputs"]["unet_name"], MODELS["unet_text"])

    def test_a_draft_is_not_refined(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3)
        for node in ("80", "91", "95"):
            self.assertNotIn(node, graph)
        self.assertEqual(graph["18"]["inputs"]["images"], ["16", 0])
        self.assertEqual(graph["5"]["inputs"]["model"], ["1", 0])

    def test_hyperflow_takes_any_quantization_when_its_int8_and_q8_are_not_installed(self):
        q4 = {"minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf", "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"}
        self.assertTrue({row["id"]: row for row in profile_status(q4)}["hyperflow"]["available"])
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3, q4)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")

    def test_hyperflow_renders_on_its_int8_files_when_no_gguf_is_installed(self):
        int8 = {"minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors",
                "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors"}
        self.assertTrue({row["id"]: row for row in profile_status(int8)}["hyperflow"]["available"])
        graph = render_graph(new_project("x"), "x", clip(), "t1", "final", 3, int8)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors")
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")
        self.assertEqual(graph["12"], {"class_type": "H3HyperFlowSigmas", "inputs": {"model": ["5", 0], "steps": 6}})
        graph = render_graph(new_project("x"), "x", clip(first={"file": "f.png"}), "t1", "draft", 3, int8)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors")

    def test_hyperflow_takes_its_int8_file_before_any_gguf_whatever_folder_each_is_in(self):
        names = PROFILES["hyperflow"]["unet"]
        int8 = "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors"
        q8 = "hyperflow/minimax_h3_ref2va_hyperflow_flash_14b-Q8_0.gguf"
        q4 = "minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf"
        self.assertEqual(names[0], "hyperflow/" + int8)
        self.assertEqual(pick_file(names, {int8, q4, q8}), int8)
        self.assertEqual(pick_file(names, {"z/" + int8, "a/" + q4, q8}), "z/" + int8)
        self.assertEqual(pick_file(names, {int8, "a/" + int8, names[0], q8}), names[0])
        # The fl2va file is never taken for ref2va.
        self.assertIsNone(pick_file(names, {"hyperflow/minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors"}))

    def test_hyperflow_without_its_int8_file_takes_q8_in_its_folder_then_the_first_by_name(self):
        names = PROFILES["hyperflow"]["unet"]
        q8 = "minimax_h3_ref2va_hyperflow_flash_14b-Q8_0.gguf"
        q4 = "minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf"
        self.assertEqual(pick_file(names, {q4, "hyperflow/" + q8}), "hyperflow/" + q8)
        self.assertEqual(pick_file(names, {q4, q8}), q4)
        self.assertEqual(pick_file(names, {"z/" + q4, "a/" + q8}), "z/" + q4)

    def test_a_file_in_a_folder_is_found_as_windows_lists_it(self):
        names = PROFILES["hyperflow"]["unet"]
        int8 = names[0].replace("/", "\\")
        q8 = "hyperflow\\minimax_h3_ref2va_hyperflow_flash_14b-Q8_0.gguf"
        self.assertEqual(pick_file(names, {int8, q8}), int8)
        self.assertEqual(pick_file(names, {q8, "minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf"}), q8)
        for name in (int8, q8):
            self.assertTrue({row["id"]: row for row in profile_status({name})}["hyperflow"]["available"], name)
            graph = render_graph(new_project("x"), "x", clip(first={"file": "f.png"}), "t1", "draft", 3, {name})
            self.assertEqual((graph["1"]["class_type"], graph["1"]["inputs"]["unet_name"]), ("H3HyperFlowLoader", name))

    def test_a_hyperflow_file_is_told_by_its_name(self):
        for name in ("minimax_h3_ref2va_hyperflow_flash_14b-Q8_0.gguf", "hyperflow/any.gguf", "hyperflow\\Any.GGUF",
                     "minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors",
                     "hyperflow\\minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors"):
            self.assertTrue(is_hyperflow(name), name)
        # A folder named hyperflow does not make a plain H3 checkpoint one.
        for name in ("minimax_h3_ref2va_pruned_int8_convrot.safetensors", "hyperflow/other_h3.safetensors", "", None):
            self.assertFalse(is_hyperflow(name), name)

    def test_a_project_without_a_profile_renders_with_the_first_one_installed(self):
        self.assertEqual(installed_profile(BASE_TURBO), "h3_turbo")
        self.assertEqual(installed_profile(BASE_TURBO | HYPERFLOW), "hyperflow")
        self.assertEqual(installed_profile(set()), "hyperflow")
        self.assertEqual(installed_profile(None), "hyperflow")
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3, BASE_TURBO | FINALS)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], PROFILES["h3_turbo"]["unet_text"][0])
        self.assertEqual(graph["94"]["inputs"]["lora_name"], PROFILES["h3_turbo"]["lora"][0])
        # A profile the project names is kept, installed or not.
        project = new_project("x")
        project["profile"] = "hyperflow"
        graph = render_graph(project, "x", clip(), "t1", "draft", 3, BASE_TURBO)
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")

    def test_a_final_renders_without_the_slider_or_upscaler_when_they_are_missing(self):
        project = new_project("x")
        project["format"] = "9:16"
        made, _ = add_clip(project, {"action": "A keeper walks to the window."})
        job, graph = plan_render(project, "x", made["id"], "final", 3, HYPERFLOW)
        for node in ("80", "91", "95"):
            self.assertNotIn(node, graph)
        self.assertEqual(graph["18"]["inputs"]["images"], ["16", 0])
        self.assertNotIn("size", job)
        self.assertNotIn("lora", job["models"])
        self.assertEqual(len(finals_status(HYPERFLOW)), 2)
        self.assertEqual(finals_status(HYPERFLOW | FINALS), [])
        _, graph = plan_render(project, "x", made["id"], "final", 3, HYPERFLOW | FINALS)
        self.assertIn("91", graph)
        self.assertEqual(graph["95"]["inputs"]["lora_name"], MODELS["lora"])

    def test_a_project_that_names_a_retired_model_renders_with_the_current_one(self):
        project = new_project("x")
        project["models"] = {"unet": "fasth3_omniref_qad_nvfp4_comfy.safetensors", "clip": MODELS["clip"]}
        graph = render_graph(project, "x", clip(first={"file": "f.png"}), "t1", "draft", 3)
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")
        self.assertEqual(graph["1"]["inputs"]["unet_name"], MODELS["unet"])

    def test_a_safetensors_unet_keeps_the_plain_loader_and_scheduler(self):
        project = new_project("x")
        project["models"] = {"unet": "other_h3.safetensors"}
        graph = render_graph(project, "x", clip(), "t1", "draft", 3)
        self.assertEqual(graph["1"]["class_type"], "UNETLoader")
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "other_h3.safetensors")
        self.assertEqual(graph["12"]["class_type"], "BasicScheduler")
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "ref2va")

    def test_an_empty_clip_is_not_rendered(self):
        with self.assertRaises(ValueError):
            render_graph(new_project("x"), "x", clip(action=" "), "t1", "draft", 3)

    def test_prompt_uses_the_project_style(self):
        project = new_project("x")
        project["style"] = "Claymation"
        self.assertIn("[Shot 1] Claymation, A keeper", clip_prompt(project, clip()))

    def test_active_take_falls_back_to_the_newest(self):
        takes = [{"id": "t1"}, {"id": "t2"}]
        self.assertEqual(active_take({"takes": takes, "active": "t1"})["id"], "t1")
        self.assertEqual(active_take({"takes": takes})["id"], "t2")
        self.assertIsNone(active_take({"takes": []}))


class FinishTest(unittest.TestCase):
    """A final made from the clip's draft: the draft's own latents enlarged and refined, in place of a new first pass."""

    def drafted(self, **fields):
        project = new_project("x")
        set_project(project, dict({"format": "9:16"}, **fields))
        made, _ = add_clip(project, {"action": "A keeper walks to the window."})
        _, draft = plan_render(project, "x", made["id"], "draft", 3, HYPERFLOW | FINALS)
        clip = project_module.find_clip(project, made["id"])
        clip["takes"] = [{"id": "td", "file": "%s_td_00001_.mp4" % made["id"], "subfolder": "h3take_projects/x/clips",
                          "frames": draft["10"]["inputs"]["length"], "quality": "draft", "seed": 77}]
        clip["active"] = "td"
        return project, clip

    def test_a_finish_refines_the_draft_s_latents_at_full_size(self):
        project, clip = self.drafted()
        job, graph = plan_render(project, "x", clip["id"], "finish", None, HYPERFLOW | FINALS)
        self.assertEqual(graph["15"], {"class_type": "H3LoadTake", "inputs": {"file": "h3take_projects/x/clips/%s_td_00001_.mp4" % clip["id"]}})
        for node in ("13", "16"):
            self.assertNotIn(node, graph)
        # The enlarge, the draft's sound and the saved hold all start from the draft's latents.
        self.assertEqual(graph["82"]["inputs"]["samples"], ["15", 0])
        self.assertEqual(graph["17"]["inputs"]["samples"], ["15", 0])
        self.assertEqual(graph["20"]["inputs"]["latent"], ["15", 0])
        self.assertEqual(graph["18"]["inputs"]["images"], ["91", 0])
        self.assertEqual((job["quality"], job["seed"], job["finished"], job["size"]), ("final", 77, "td", [1088, 1920]))
        self.assertEqual(graph["14"]["inputs"]["noise_seed"], 77)
        # Nothing in the graph still points at a node that is gone.
        for node in graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                    self.assertIn(value[0], graph)

    def test_finishing_a_whole_draft_after_cache_cleanup_explains_how_to_recover(self):
        project, clip = self.drafted()
        with self.assertRaisesRegex(ValueError, "no saved latents. Render a new draft"):
            plan_render(project, "x", clip["id"], "finish", available=HYPERFLOW | FINALS, has_latents=lambda take: False)

    def test_only_a_draft_can_be_finished(self):
        project, clip = self.drafted()
        clip["takes"][0]["quality"] = "final"
        with self.assertRaisesRegex(ValueError, "no draft to finish"):
            plan_render(project, "x", clip["id"], "finish", None, HYPERFLOW | FINALS)

    def test_a_clip_whose_length_changed_needs_a_new_draft(self):
        project, clip = self.drafted()
        clip["seconds"] = 8
        with self.assertRaisesRegex(ValueError, "Render a new draft"):
            plan_render(project, "x", clip["id"], "finish", None, HYPERFLOW | FINALS)

    def test_a_small_draft_can_be_finished_at_the_chosen_final_size(self):
        for size, expected in (("large", [768, 1344]), ("medium", [544, 960]), ("576x1024", [576, 1024])):
            with self.subTest(size=size):
                project, clip = self.drafted(sizes={"draft": "small", "final": size})
                job, graph = plan_render(project, "x", clip["id"], "finish", None, HYPERFLOW | FINALS)
                self.assertEqual(job["size"], expected)
                self.assertEqual(job["finished"], "td")
                self.assertEqual(graph["15"]["class_type"], "H3LoadTake")
                self.assertEqual([graph["80"]["inputs"][side] for side in ("width", "height")], expected)
                self.assertEqual(graph["82"]["inputs"]["samples"], ["15", 0])
                self.assertEqual(graph["17"]["inputs"]["samples"], ["15", 0])
                self.assertEqual(graph["18"]["inputs"]["images"], ["91", 0])

    def test_finishing_needs_the_latent_upscaler(self):
        project, clip = self.drafted(sizes={"final": "large"})
        with self.assertRaisesRegex(ValueError, "install the latent upscaler"):
            plan_render(project, "x", clip["id"], "finish", None, HYPERFLOW)

    def test_a_sharp_final_needs_a_new_render(self):
        project, clip = self.drafted(sizes={"final": "sharp"})
        with self.assertRaisesRegex(ValueError, "Sharp"):
            plan_render(project, "x", clip["id"], "finish", None, HYPERFLOW | FINALS)


class PartialFinishTest(unittest.TestCase):
    """Finishing only part of a draft (prompt edit on footage or generated shot), reusing draft latents when possible."""

    def footage_with_prompt_edit_draft(self, frames=240, edit_in=0, edit_out=240, sizes=None):
        project = new_project("Cut")
        if sizes:
            project["sizes"] = sizes
        src = {"id": "t0", "file": "footage.mp4", "subfolder": "h3take_projects/cut/clips",
               "frames": frames, "quality": "footage", "size": [1920, 1080]}
        draft = {"id": "t1", "file": "c1_t1_00001__edit.mp4", "subfolder": "h3take_projects/cut/clips",
                 "frames": frames, "quality": "draft", "seed": 42, "size": [1920, 1080],
                 "edit": {"take": "t0", "in": edit_in, "out": edit_out, "prompt": "Make the jacket red.",
                          "first": {"file": "first.png", "subfolder": "h3take_projects/cut/assets"}}}
        shot = clip(name="Footage", kind="footage", action="", takes=[src, draft], active="t1")
        project["clips"] = [shot]
        project["timeline"] = [
            {"id": "i1", "clip": "c1", "start": 0, "in": 0, "out": 100},
            {"id": "i2", "clip": "c1", "start": 100, "in": 100, "out": frames},
        ]
        return project, shot

    def test_split_prompt_edit_draft_finalizes_one_part_reusing_latents_then_the_rest(self):
        project, shot = self.footage_with_prompt_edit_draft(frames=240)
        # Before finishing, both split items count as draft in export_plan.
        self.assertEqual(export_plan(project)["drafts"], 2)

        # Finalize only the second split part (100..240) reusing the draft's latents.
        job1, graph1 = plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS,
                                   part={"in": 100, "out": 240}, has_latents=lambda t: True)
        self.assertEqual(graph1["15"]["class_type"], "H3LoadTake")
        self.assertEqual(graph1["15"]["inputs"], {
            "file": "h3take_projects/cut/clips/c1_t1_00001__edit.mp4", "first": 85, "last": 243,
        })
        self.assertEqual(graph1["80"]["inputs"]["length"], 158)
        self.assertEqual((graph1["213"]["inputs"]["first"], graph1["213"]["inputs"]["last"]), (85, 240))
        # Replacement first frame at 0 is not pinned when refining a slice starting at frame 85.
        self.assertNotIn("start_image", graph1["80"]["inputs"])
        self.assertNotIn("20", graph1)
        self.assertNotIn("finish_fallback", job1)
        self.assertEqual(job1["finished"], "t1")
        self.assertEqual(job1["final_ranges"], [[100, 240]])
        self.assertEqual(job1["splice"], {
            "file": "c1_t1_00001__edit.mp4", "subfolder": "h3take_projects/cut/clips",
            "frames": 240, "in": 100, "out": 240, "trim_start": 15, "is_edit": True,
        })
        job1["id"] = "j1"
        project_module.add_pending(project, job1)
        project_module.finish_render(project, "j1", {"filename": "c1_t2_00001__part.mp4", "subfolder": "h3take_projects/cut/clips"},
                                     {"poster": "p.jpg", "frames": 240, "size": [1920, 1080]})
        self.assertEqual(shot["active"], job1["take"])
        self.assertEqual(active_take(shot)["final_ranges"], [[100, 240]])
        # Only the first split item (0..100) still counts as draft.
        self.assertEqual(export_plan(project)["drafts"], 1)
        # Attempting to re-finalize the already-finalized second half is refused.
        with self.assertRaisesRegex(ValueError, "already at final"):
            plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS,
                        part={"in": 100, "out": 240}, has_latents=lambda t: True)

        # Now finalize the first split part (0..100) on top of the partially finalized take.
        job2, graph2 = plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS,
                                   part={"in": 0, "out": 100}, has_latents=lambda t: True)
        # Still reuses the original draft's latents (t1), but splices onto t2 so 100..240 stay final.
        self.assertEqual(graph2["15"]["inputs"], {
            "file": "h3take_projects/cut/clips/c1_t1_00001__edit.mp4", "first": 0, "last": 107,
        })
        self.assertIn("start_image", graph2["80"]["inputs"])
        self.assertEqual(job2["splice"]["file"], "c1_t2_00001__part.mp4")
        self.assertEqual(job2["splice"]["trim_start"], 0)
        # Merged ranges now cover 0..240, so final_ranges is omitted (complete final).
        self.assertNotIn("final_ranges", job2)
        job2["id"] = "j2"
        project_module.add_pending(project, job2)
        project_module.finish_render(project, "j2", {"filename": "c1_t3_00001__part.mp4", "subfolder": "h3take_projects/cut/clips"},
                                     {"poster": "p2.jpg", "frames": 240, "size": [1920, 1080]})
        self.assertNotIn("final_ranges", active_take(shot))
        self.assertEqual(export_plan(project)["drafts"], 0)

    def test_short_split_part_expands_window_to_meet_video_reference_minimum(self):
        project, _ = self.footage_with_prompt_edit_draft(frames=95, edit_in=0, edit_out=95)
        job, graph = plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS,
                                 part={"in": 80, "out": 95}, has_latents=lambda t: True)
        ref_first, ref_last = graph["213"]["inputs"]["first"], graph["213"]["inputs"]["last"]
        self.assertGreaterEqual(ref_last - ref_first, 48)
        self.assertLessEqual(ref_first, 80)
        self.assertEqual(ref_last, 95)
        self.assertEqual(job["splice"]["trim_start"], 80 - ref_first)

    def test_fallback_renders_fresh_final_when_draft_latents_are_missing_or_sharp_is_chosen(self):
        project, _ = self.footage_with_prompt_edit_draft(frames=240)
        # Missing latents -> fresh Final prompt edit for the selected range.
        job, graph = plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS,
                                 part={"in": 100, "out": 240}, has_latents=lambda t: False)
        self.assertIn("finish_fallback", job)
        self.assertEqual(graph["15"]["class_type"], "SamplerCustomAdvanced")
        self.assertEqual((graph["213"]["inputs"]["first"], graph["213"]["inputs"]["last"]), (100, 240))
        self.assertEqual(job["splice"]["trim_start"], 0)
        # Short part fallback expands window to >= 48 frames and sets trim_start accordingly.
        job_short, graph_short = plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS,
                                             part={"in": 220, "out": 240}, has_latents=lambda t: False)
        self.assertEqual(graph_short["213"]["inputs"]["last"] - graph_short["213"]["inputs"]["first"], 48)
        self.assertEqual(job_short["splice"]["trim_start"], 220 - graph_short["213"]["inputs"]["first"])
        # Missing latent upscaler -> fallback.
        job_no_up, graph_no_up = plan_render(project, "cut", "c1", "finish", available=HYPERFLOW,
                                             part={"in": 100, "out": 240}, has_latents=lambda t: True)
        self.assertIn("latent upscaler", job_no_up["finish_fallback"])
        self.assertEqual(graph_no_up["15"]["class_type"], "SamplerCustomAdvanced")
        # Sharp final size -> fallback using RelayVSR sharp final.
        sharp_project, _ = self.footage_with_prompt_edit_draft(frames=240, sizes={"final": "sharp"})
        relay = set(project_module.UPSCALERS["relayvsr"]["files"].values())
        job_sharp, graph_sharp = plan_render(sharp_project, "cut", "c1", "finish", available=HYPERFLOW | FINALS | relay,
                                             part={"in": 100, "out": 240}, has_latents=lambda t: True)
        self.assertIn("Sharp", job_sharp["finish_fallback"])
        self.assertEqual(graph_sharp["15"]["class_type"], "SamplerCustomAdvanced")
        self.assertEqual(graph_sharp["35"]["class_type"], "H3VSRDecode")
        self.assertNotIn("36", graph_sharp)

    def test_partial_finish_on_normal_generated_draft_slices_latents_and_shifts_timing(self):
        project = new_project("Cut")
        project["style"] = "Oil paint"
        shot = clip(name="Shot", seconds=5,
                    first={"file": "start.png"}, last={"file": "end.png"},
                    mid_guides=[{"frame": 20, "file": "early.png"}, {"frame": 70, "file": "mid.png"}],
                    style_markers=[{"frame": 0, "style": "Oil paint"}, {"frame": 60, "style": "Ink"}],
                    track={"file": "song.wav", "from": 2.0},
                    takes=[{"id": "td", "file": "c1_td_00001_.mp4", "subfolder": "h3take_projects/cut/clips",
                            "frames": 124, "quality": "draft", "seed": 99}],
                    active="td")
        project["clips"] = [shot]
        job, graph = plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS,
                                 part={"in": 50, "out": 100}, has_latents=lambda t: True)
        self.assertEqual(graph["15"]["class_type"], "H3LoadTake")
        self.assertEqual(graph["15"]["inputs"], {
            "file": "h3take_projects/cut/clips/c1_td_00001_.mp4", "first": 34, "last": 107,
        })
        self.assertEqual(graph["80"]["inputs"]["length"], 73)
        self.assertNotIn("start_image", graph["80"]["inputs"])
        self.assertNotIn("end_image", graph["80"]["inputs"])
        # Guide at 70 shifted by -34 -> 36; guide at 20 dropped.
        self.assertEqual(graph["80"]["inputs"]["mid_frames"], "36")
        # Track audio is preserved by splice rather than overwritten with a short slice.
        self.assertNotIn("track", job)
        self.assertEqual(job["splice"], {
            "file": "c1_td_00001_.mp4", "subfolder": "h3take_projects/cut/clips",
            "frames": 124, "in": 50, "out": 100, "trim_start": 16, "is_edit": False,
        })
        self.assertEqual(job["final_ranges"], [[50, 100]])

    def test_rejects_part_outside_edit_range_or_on_non_finish(self):
        project, _ = self.footage_with_prompt_edit_draft(frames=240, edit_in=100, edit_out=200)
        with self.assertRaisesRegex(ValueError, "outside the edited draft range"):
            plan_render(project, "cut", "c1", "finish", available=HYPERFLOW | FINALS, part={"in": 0, "out": 80})
        with self.assertRaisesRegex(ValueError, "only supported when finishing"):
            plan_render(project, "cut", "c1", "final", available=HYPERFLOW | FINALS, part={"in": 0, "out": 80})


class SizeTest(unittest.TestCase):
    """The sizes a project can render at instead of the usual ones for its format."""

    def test_ratios_presets_and_custom_budget_drive_the_queued_graph(self):
        for shape in ("3:2", "4:3", "7:5", "21:9", "5:4", "4:5"):
            project, (job, graph) = self.planned("final", sizes={"final": {"longest_side": 1280}}, format=shape)
            width, height = job["size"]
            self.assertEqual(max(width, height), 1280)
            self.assertEqual((width % 32, height % 32), (0, 0))
            self.assertEqual([graph["10"]["inputs"][key] for key in ("width", "height")], [width, height])
            self.assertEqual(project["sizes"]["final"], "%sx%s" % (width, height))
            self.assertEqual(project_module.project_card(project)["format"], shape)
        one = new_project("test")
        set_project(one, {"sizes": {"draft": {"megapixels": 0.786432}}, "format": " 8 : 6 "})
        self.assertEqual((one["format"], one["sizes"]["draft"]), ("4:3", "1024x768"))
        for target in ({"megapixels": 0}, {"megapixels": float("inf")}, {"megapixels": True},
                       {"longest_side": 9999}, {"longest_side": 256}, {"longest_side": 512, "megapixels": 1}):
            with self.assertRaises(ValueError):
                set_project(one, {"sizes": {"draft": target}})
        self.assertEqual(one["sizes"]["draft"], "1024x768")

    def planned(self, quality, **fields):
        project = new_project("x")
        set_project(project, fields)
        made, _ = add_clip(project, {"action": "A keeper walks to the window."})
        return project, plan_render(project, "x", made["id"], quality, 3, HYPERFLOW | FINALS)

    def test_the_usual_sizes_are_the_first_choices_and_match_the_formats(self):
        for shape, sizes in project_module.FORMATS.items():
            usual = {"format": shape}
            self.assertEqual(project_module.render_size(usual, "draft"), sizes["draft"] + (False,))
            self.assertEqual(project_module.render_size(usual, "final"), sizes["final"] + (True,))
            self.assertEqual(project_module.SIZES[shape]["small"], sizes["draft"])
            self.assertEqual(project_module.SIZES[shape]["large"], sizes["final"])
            for width, height in project_module.SIZES[shape].values():
                self.assertEqual((width % 32, height % 32), (0, 0))

    def test_a_project_that_names_no_size_renders_as_before(self):
        _, (job, graph) = self.planned("final")
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (1344, 768))
        self.assertEqual(job["size"], [1920, 1088])
        _, (job, graph) = self.planned("draft")
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (640, 352))
        self.assertNotIn("size", job)

    def test_a_smaller_final_is_sampled_at_that_size_and_not_enlarged(self):
        project, (job, graph) = self.planned("final", format="9:16", sizes={"final": "medium"})
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (544, 960))
        for node in ("80", "82", "90"):
            self.assertNotIn(node, graph)
        self.assertEqual(job["size"], [544, 960])
        self.assertEqual(project_module.take_size(project, {"id": "t", "quality": "final", "size": job["size"]}), (544, 960))

    def test_a_large_final_keeps_h3s_own_size_and_records_none(self):
        _, (job, graph) = self.planned("final", sizes={"final": "large"})
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (1344, 768))
        self.assertNotIn("80", graph)
        self.assertNotIn("size", job)

    def test_beta57_is_made_with_comfyuis_own_node(self):
        project = new_project("x")
        set_project(project, {"profile": "prism"})
        made, _ = add_clip(project, {"action": "A keeper walks to the window."})
        files = HYPERFLOW | FINALS | {"PRISM_DMAD_PDMD_int8.safetensors"}
        job, graph = plan_render(project, "x", made["id"], "final", 3, files)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "PRISM_DMAD_PDMD_int8.safetensors")
        self.assertEqual(graph["12"], {"class_type": "BetaSamplingScheduler", "inputs": {"model": ["5", 0], "steps": 8, "alpha": 0.5, "beta": 0.7}})
        self.assertEqual(graph["11"]["inputs"]["sampler_name"], "euler")
        self.assertEqual(job["models"]["steps"], 8)

    def test_a_sharp_final_is_upscaled_two_times_and_scaled_down_to_the_full_size(self):
        relay = {"relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors", "relayvsr/relayvsr_flash_vae_x2_fp32.safetensors"}
        project = new_project("x")
        set_project(project, {"sizes": {"final": "sharp"}})
        made, _ = add_clip(project, {"action": "A keeper walks to the window."})
        job, graph = plan_render(project, "x", made["id"], "final", 3, HYPERFLOW | FINALS | relay)
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (1344, 768))
        self.assertNotIn("80", graph)
        self.assertEqual(graph["33"]["inputs"]["images"], ["16", 0])
        self.assertEqual(graph["35"]["class_type"], "H3VSRDecode")
        self.assertEqual(graph["35"]["inputs"]["detail"], 1.0)
        self.assertEqual((graph["35"]["inputs"]["width"], graph["35"]["inputs"]["height"]), (1920, 1088))
        self.assertEqual(graph["18"]["inputs"]["images"], ["35", 0])
        self.assertNotIn("36", graph)
        self.assertEqual((job["size"], job["upscaler"]), ([1920, 1088], "relayvsr"))
        self.assertEqual(job["models"]["video_upscaler"], "relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors")
        # A draft of the same project is as any other draft.
        _, draft = plan_render(project, "x", made["id"], "draft", 3, HYPERFLOW | FINALS | relay)
        self.assertNotIn("35", draft)
        self.assertNotIn("36", draft)

    def test_a_sharp_final_names_the_upscaler_files_it_is_missing(self):
        project = new_project("x")
        set_project(project, {"sizes": {"final": "sharp"}})
        made, _ = add_clip(project, {"action": "A keeper walks to the window."})
        with self.assertRaisesRegex(ValueError, "relayvsr_x2_lightx2v_int8_convrot.safetensors"):
            plan_render(project, "x", made["id"], "final", 3, HYPERFLOW | FINALS)

    def test_a_medium_draft_records_its_size(self):
        _, (job, graph) = self.planned("draft", sizes={"draft": "medium"})
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (960, 544))
        self.assertEqual(job["size"], [960, 544])

    def test_setting_sizes_keeps_only_the_ones_that_differ_and_refuses_unknown_ones(self):
        project = new_project("x")
        set_project(project, {"sizes": {"draft": "small", "final": "large"}})
        self.assertEqual(project["sizes"], {"final": "large"})
        self.assertEqual(describe(project)["sizes"], {"draft": {"width": 640, "height": 352, "name": "small"},
                                                      "final": {"width": 1344, "height": 768, "name": "large"}})
        set_project(project, {"sizes": {"final": "full"}})
        self.assertNotIn("sizes", project)
        set_project(project, {"sizes": {"draft": "medium"}})
        set_project(project, {"sizes": None})
        self.assertNotIn("sizes", project)
        for wrong in ({"final": "huge"}, {"draft": "large"}, {"preview": "small"}, "small"):
            with self.assertRaises(ValueError):
                set_project(project, {"sizes": wrong})

    def test_a_size_of_the_projects_own_renders_as_written_and_is_recorded(self):
        _, (job, graph) = self.planned("final", sizes={"final": "1024x576"})
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (1024, 576))
        self.assertNotIn("91", graph)
        self.assertEqual(job["size"], [1024, 576])
        _, (job, graph) = self.planned("draft", sizes={"draft": "832x480"})
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (832, 480))
        self.assertEqual(job["size"], [832, 480])

    def test_a_size_of_its_own_may_have_another_shape_than_the_format(self):
        project, (job, _) = self.planned("final", format="16:9", sizes={"final": "1344x576"})
        self.assertEqual(job["size"], [1344, 576])
        self.assertEqual(describe(project)["sizes"]["final"], {"width": 1344, "height": 576, "name": "1344x576"})

    def test_a_size_of_its_own_is_tidied_however_it_was_typed(self):
        project = new_project("x")
        set_project(project, {"sizes": {"draft": " 1024 × 576 ", "final": "1280X704"}})
        self.assertEqual(project["sizes"], {"draft": "1024x576", "final": "1280x704"})

    def test_a_size_of_its_own_off_the_grid_or_out_of_range_is_refused(self):
        project = new_project("x")
        for wrong in ("1280x720", "1000x576", "224x224", "4096x2304", "1024", "1024x576x3", "x576", [1024, 576]):
            with self.assertRaises(ValueError, msg=wrong) as raised:
                set_project(project, {"sizes": {"final": wrong}})
            self.assertIn("multiple of 32", str(raised.exception))
        # One in a project file written by hand falls back to the usual size.
        self.assertEqual(project_module.render_size({"sizes": {"final": "1280x720"}}, "final"), (1344, 768, True))

    def test_the_editor_is_told_what_a_size_of_its_own_may_be(self):
        for shape, table in project_module.size_choices().items():
            own = table["own"]
            self.assertEqual((own["step"], own["min"], own["max"]), (32, 256, 2048))
            self.assertIsNotNone(project_module.own_size("%sx%s" % tuple(own["first"])))

    def test_a_size_the_editor_does_not_know_falls_back_to_the_usual_one(self):
        self.assertEqual(project_module.render_size({"sizes": {"final": "huge", "draft": 7}}, "final"), (1344, 768, True))
        self.assertEqual(project_module.render_size({"sizes": "small"}, "draft"), (640, 352, False))

    def test_the_editor_is_told_every_choice_with_the_size_it_comes_out_at(self):
        table = project_module.size_choices()
        self.assertEqual([row["id"] for row in table["16:9"]["final"]], ["full", "sharp", "large", "medium", "small"])
        self.assertEqual(table["16:9"]["final"][1], {"id": "sharp", "width": 1344, "height": 768, "out": [1920, 1088]})
        self.assertEqual(table["16:9"]["final"][0], {"id": "full", "width": 1344, "height": 768, "out": [1920, 1088]})
        self.assertEqual(table["1:1"]["draft"][1], {"id": "medium", "width": 768, "height": 768, "out": [768, 768]})


class NoteTest(unittest.TestCase):
    """Notes pinned to a frame of a take, as the editor and agents write them."""

    def setUp(self):
        self.project = new_project("x")
        made, item = add_clip(self.project, {"action": "A keeper walks to the window.", "seconds": 4})
        self.clip = made
        made["takes"] = [{"id": "t1", "frames": 90, "quality": "draft"}]
        made["active"] = "t1"
        item = self.project["timeline"][0]
        item.update({"start": 24, "in": 10, "out": 80})

    def test_a_note_keeps_its_take_frame_and_finds_its_place_on_the_timeline(self):
        names = {}
        made = apply_op(self.project, {"op": "add_note", "as": "n", "fields": {
            "clip": self.clip["id"], "frame": 40, "text": "The hand is blurred.",
            "shape": {"type": "rect", "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}}}, names)
        note = project_module.find_note(self.project, made["note"])
        self.assertEqual((note["take"], note["frame"], note["status"]), ("t1", 40, "open"))
        row = describe(self.project)["notes"][0]
        self.assertEqual(row["timeline_frame"], 24 + 30)
        self.assertEqual(row["where"], "a box from 10% to 40% across and 20% to 60% down")
        self.project["timeline"][0]["start"] = 100
        self.assertEqual(describe(self.project)["notes"][0]["timeline_frame"], 130)
        self.project["timeline"][0]["speed"] = 2
        self.assertEqual(describe(self.project)["notes"][0]["timeline_frame"], 115)
        self.project["timeline"][0]["in"] = 50
        self.assertIsNone(describe(self.project)["notes"][0]["timeline_frame"])

    def test_a_range_note_starts_at_its_first_frame_and_a_new_take_is_flagged(self):
        made = apply_op(self.project, {"op": "add_note", "fields": {
            "clip": self.clip["id"], "frame": 5, "range": {"from": 12, "to": 30}, "text": "The line is late."}}, {})
        note = project_module.find_note(self.project, made["note"])
        self.assertEqual((note["frame"], note["range"]), (12, {"from": 12, "to": 30}))
        self.clip["takes"].append({"id": "t2", "frames": 90})
        self.clip["active"] = "t2"
        self.assertTrue(describe(self.project)["notes"][0]["earlier_take"])

    def test_resolving_reopening_and_removing(self):
        made = apply_op(self.project, {"op": "add_note", "fields": {"clip": self.clip["id"], "frame": 0, "text": "Too dark."}}, {})
        apply_op(self.project, {"op": "resolve_note", "note": made["note"], "resolution": "Brighter light in the action."}, {})
        row = describe(self.project)["notes"][0]
        self.assertEqual((row["status"], row["resolution"]), ("resolved", "Brighter light in the action."))
        apply_op(self.project, {"op": "reopen_note", "note": made["note"]}, {})
        self.assertEqual(describe(self.project)["notes"][0]["status"], "open")
        apply_op(self.project, {"op": "remove_note", "note": made["note"]}, {})
        self.assertEqual(describe(self.project)["notes"], [])

    def test_open_notes_come_first_and_notes_go_with_their_clip(self):
        first = apply_op(self.project, {"op": "add_note", "fields": {"clip": self.clip["id"], "frame": 60, "text": "B"}}, {})
        apply_op(self.project, {"op": "add_note", "fields": {"clip": self.clip["id"], "frame": 20, "text": "A"}}, {})
        apply_op(self.project, {"op": "resolve_note", "note": first["note"]}, {})
        self.assertEqual([r["text"] for r in describe(self.project)["notes"]], ["A", "B"])
        apply_op(self.project, {"op": "remove_clip", "clip": self.clip["id"]}, {})
        self.assertEqual(self.project["notes"], [])

    def test_notes_that_cannot_be_placed_are_refused(self):
        for fields in ({"clip": self.clip["id"], "frame": 90, "text": "x"},
                       {"clip": self.clip["id"], "frame": 3, "text": "  "},
                       {"clip": self.clip["id"], "frame": 3, "text": "x", "range": {"from": 9, "to": 2}},
                       {"clip": self.clip["id"], "frame": 3, "text": "x", "shape": {"type": "pin", "x": 1.5, "y": 0}},
                       {"clip": self.clip["id"], "frame": 3, "text": "x", "shape": {"type": "rect", "x": 0.8, "y": 0, "w": 0.5, "h": 0.1}},
                       {"clip": self.clip["id"], "take": "t9", "frame": 3, "text": "x"}):
            with self.assertRaises(ValueError, msg=str(fields)):
                apply_op(self.project, {"op": "add_note", "fields": fields}, {})
        bare, _ = add_clip(self.project, {"action": "Not rendered."})
        with self.assertRaises(ValueError):
            apply_op(self.project, {"op": "add_note", "fields": {"clip": bare["id"], "frame": 0, "text": "x"}}, {})

    def test_notes_merge_like_other_lists(self):
        base = copy.deepcopy(self.project)
        mine, theirs = copy.deepcopy(base), copy.deepcopy(base)
        apply_op(mine, {"op": "add_note", "fields": {"clip": self.clip["id"], "frame": 1, "text": "From the editor."}}, {})
        apply_op(theirs, {"op": "add_note", "fields": {"clip": self.clip["id"], "frame": 2, "text": "From an agent."}}, {})
        merged = project_module.merge(base, mine, theirs)
        self.assertEqual(sorted(n["text"] for n in merged["notes"]), ["From an agent.", "From the editor."])


class LoraTest(unittest.TestCase):
    def test_a_projects_loras_stack_on_every_render_in_their_order(self):
        project = new_project("x")
        set_project(project, {"loras": [{"file": "film.safetensors", "strength": 0.8},
                                        {"file": "grain.safetensors", "strength": -0.5}]})
        draft = render_graph(project, "x", clip(), "t1", "draft", 3)
        self.assertEqual(draft["100"]["inputs"], {"model": ["1", 0], "lora_name": "film.safetensors", "strength": 0.8})
        self.assertEqual(draft["101"]["inputs"], {"model": ["100", 0], "lora_name": "grain.safetensors", "strength": -0.5})
        self.assertEqual(draft["5"]["inputs"]["model"], ["101", 0])
        final = render_graph(project, "x", clip(), "t1", "final", 3)
        # After the Realism Slider, and on the model both passes sample with.
        self.assertEqual(final["100"]["inputs"]["model"], ["95", 0])
        self.assertEqual(final["5"]["inputs"]["model"], ["101", 0])
        self.assertEqual(render_models(final)["loras"], [{"file": "film.safetensors", "strength": 0.8},
                                                         {"file": "grain.safetensors", "strength": -0.5}])
        self.assertNotIn("loras", render_models(render_graph(new_project("x"), "x", clip(), "t1", "draft", 3)))

    def test_a_lora_that_is_off_at_zero_or_missing_is_left_out(self):
        project = new_project("x")
        set_project(project, {"loras": [{"file": "off.safetensors", "on": False}, {"file": "zero.safetensors", "strength": 0},
                                        {"file": "gone.safetensors"}, {"file": "styles/film.safetensors", "strength": 1.2}]})
        self.assertEqual([r["on"] for r in project["loras"]], [False, True, True, True])
        # ComfyUI on Windows lists a file in a folder with a backslash, and its loader takes it that way.
        graph = render_graph(project, "x", clip(), "t1", "draft", 3, HYPERFLOW | {"zero.safetensors", "styles\\film.safetensors"})
        self.assertEqual(graph["100"]["inputs"]["lora_name"], "styles\\film.safetensors")
        self.assertNotIn("101", graph)
        # A project file written by hand cannot break a render.
        project["loras"] = ["film", {"file": 3}, {"file": "a.safetensors", "strength": "strong"}, {"file": "b.safetensors", "strength": 9}]
        graph = render_graph(project, "x", clip(), "t1", "draft", 3)
        self.assertEqual(graph["100"]["inputs"], {"model": ["1", 0], "lora_name": "b.safetensors", "strength": 2.0})

    def test_loras_are_checked_when_they_are_set(self):
        project = new_project("x")
        for bad in ("film.safetensors", [{"strength": 1}], [{"file": "a", "strength": 5}], [{"file": "a", "strength": True}],
                    [{"file": "a"}, {"file": "a"}], [{"file": "a", "weight": 1}], [{"file": str(n)} for n in range(9)]):
            with self.assertRaises(ValueError):
                set_project(project, {"loras": bad})
        set_project(project, {"loras": [{"file": "a.safetensors"}]})
        row = project["loras"][0]
        self.assertEqual((row["file"], row["strength"], row["on"]), ("a.safetensors", 1.0, True))
        self.assertTrue(row["id"])
        set_project(project, {"loras": [dict(row, strength=0.5)]})
        self.assertEqual(project["loras"][0]["id"], row["id"])
        set_project(project, {"loras": []})
        self.assertEqual(project["loras"], [])

    def test_a_clip_adds_its_own_loras_after_the_projects(self):
        project = new_project("x")
        set_project(project, {"loras": [{"file": "film.safetensors", "strength": 0.8}]})
        graph = render_graph(project, "x", clip(loras=[{"file": "hero.safetensors", "strength": 1.1}]), "t1", "draft", 3)
        self.assertEqual(graph["100"]["inputs"]["lora_name"], "film.safetensors")
        self.assertEqual(graph["101"]["inputs"], {"model": ["100", 0], "lora_name": "hero.safetensors", "strength": 1.1})
        self.assertEqual(graph["5"]["inputs"]["model"], ["101", 0])
        # Another clip of the same project renders without it.
        self.assertNotIn("101", render_graph(project, "x", clip(), "t1", "draft", 3))

    def test_a_clip_can_change_or_drop_a_project_lora(self):
        project = new_project("x")
        set_project(project, {"loras": [{"file": "film.safetensors", "strength": 0.8}, {"file": "grain.safetensors"}]})
        softer = render_graph(project, "x", clip(loras=[{"file": "film.safetensors", "strength": 0.3}]), "t1", "draft", 3)
        # It keeps the project's place in the order.
        self.assertEqual((softer["100"]["inputs"]["lora_name"], softer["100"]["inputs"]["strength"]), ("film.safetensors", 0.3))
        self.assertEqual(softer["101"]["inputs"]["lora_name"], "grain.safetensors")
        without = render_graph(project, "x", clip(loras=[{"file": "film.safetensors", "on": False}]), "t1", "draft", 3)
        self.assertEqual(without["100"]["inputs"]["lora_name"], "grain.safetensors")
        self.assertNotIn("101", without)

    def test_a_lora_can_join_after_the_first_steps(self):
        project = new_project("x")
        set_project(project, {"loras": [{"file": "skin.safetensors", "start_sigma": 0.7}, {"file": "film.safetensors", "start_sigma": 1}]})
        self.assertEqual(project["loras"][0]["start_sigma"], 0.7)
        # From the first step is the default, so it is not written down.
        self.assertNotIn("start_sigma", project["loras"][1])
        graph = render_graph(project, "x", clip(), "t1", "draft", 3)
        self.assertEqual(graph["100"]["inputs"]["start_sigma"], 0.7)
        self.assertNotIn("start_sigma", graph["101"]["inputs"])
        self.assertEqual(render_models(graph)["loras"], [{"file": "skin.safetensors", "strength": 1.0, "start_sigma": 0.7},
                                                         {"file": "film.safetensors", "strength": 1.0}])
        for bad in (1.5, -0.1, "late", True):
            with self.assertRaises(ValueError):
                set_project(project, {"loras": [{"file": "a.safetensors", "start_sigma": bad}]})

    def test_a_clips_loras_are_checked_and_can_be_cleared(self):
        project = new_project("x")
        made, _ = add_clip(project, {"action": "A keeper walks.", "loras": [{"file": "hero.safetensors", "strength": 0.9}]})
        self.assertEqual((made["loras"][0]["file"], made["loras"][0]["strength"], made["loras"][0]["on"]), ("hero.safetensors", 0.9, True))
        with self.assertRaises(ValueError):
            update_clip(project, made["id"], {"loras": [{"file": "a", "strength": 9}]})
        update_clip(project, made["id"], {"loras": None})
        self.assertNotIn("loras", made)

    def test_a_project_sets_how_strong_the_realism_slider_is_on_finals(self):
        project = new_project("x")
        set_project(project, {"realism": 0.75})
        graph = render_graph(project, "x", clip(), "t1", "final", 3)
        self.assertEqual(graph["95"]["inputs"]["strength"], 0.75)
        # A draft never runs it.
        self.assertNotIn("95", render_graph(project, "x", clip(), "t1", "draft", 3))
        set_project(project, {"realism": 0})
        graph = render_graph(project, "x", clip(), "t1", "final", 3)
        self.assertNotIn("95", graph)
        self.assertEqual(graph["5"]["inputs"]["model"], ["1", 0])
        set_project(project, {"realism": None})
        self.assertEqual(render_graph(project, "x", clip(), "t1", "final", 3)["95"]["inputs"]["strength"], 1.2)
        for bad in (4, -1, "strong", True):
            with self.assertRaises(ValueError):
                set_project(project, {"realism": bad})

    def test_realism_slider_prefers_v2_and_falls_back_to_v1_when_only_v1_is_installed(self):
        v2, v1 = REALISM_LORAS
        only_v1 = HYPERFLOW | {MODELS["latent_upscaler"], v1}
        both = only_v1 | {v2}
        self.assertEqual(finals_status(only_v1), [])
        self.assertEqual(lora_status(only_v1)["file"], v1)
        self.assertTrue(lora_status(only_v1)["installed"])
        self.assertEqual(render_graph(new_project("x"), "x", clip(), "t1", "final", 3, only_v1)["95"]["inputs"]["lora_name"], v1)
        self.assertEqual(lora_status(both)["file"], v2)
        self.assertEqual(render_graph(new_project("x"), "x", clip(), "t1", "final", 3, both)["95"]["inputs"]["lora_name"], v2)


class EncoderTest(unittest.TestCase):
    INT8 = {"qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "minimax_h3_video_vae_int8_convrot.safetensors",
            "minimax_h3_audio_vae_fp32.safetensors"}

    def test_a_render_takes_the_text_encoder_and_vae_that_are_installed(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3, HYPERFLOW | self.INT8)
        self.assertEqual(graph["2"]["inputs"]["clip_name"], "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        self.assertEqual(graph["3"]["inputs"]["vae_name"], "minimax_h3_video_vae_int8_convrot.safetensors")
        self.assertEqual(graph["4"]["inputs"]["vae_name"], "minimax_h3_audio_vae_fp32.safetensors")
        # With the usual files beside them, the usual files win, and another precision is found by its name.
        both = HYPERFLOW | self.INT8 | {MODELS["clip"], MODELS["vae"], "split/qwen3vl_32b_minimax_h3_fp8.safetensors"}
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3, both)
        self.assertEqual((graph["2"]["inputs"]["clip_name"], graph["3"]["inputs"]["vae_name"]), (MODELS["clip"], MODELS["vae"]))
        only = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3, HYPERFLOW | {"split/qwen3vl_32b_minimax_h3_fp8.safetensors"})
        self.assertEqual(only["2"]["inputs"]["clip_name"], "split/qwen3vl_32b_minimax_h3_fp8.safetensors")
        # Nothing known, or nothing installed: the usual names, so the graph says what is missing.
        self.assertEqual(render_graph(new_project("x"), "x", clip(), "t1", "draft", 3)["2"]["inputs"]["clip_name"], MODELS["clip"])
        self.assertEqual(len(encoder_status(HYPERFLOW)["missing"]), 3)
        self.assertEqual(encoder_status(HYPERFLOW | self.INT8)["missing"], [])

    def test_a_project_can_name_its_text_encoder_and_vae(self):
        project = new_project("x")
        both = HYPERFLOW | self.INT8 | {MODELS["clip"], MODELS["vae"]}
        set_project(project, {"text_encoder": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "vae": "minimax_h3_video_vae_int8_convrot.safetensors"})
        job, graph = plan_render(project, "x", add_clip(project, {"action": "A keeper climbs."})[0]["id"], "draft", 3, both)
        self.assertEqual(graph["2"]["inputs"]["clip_name"], "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
        self.assertEqual(graph["3"]["inputs"]["vae_name"], "minimax_h3_video_vae_int8_convrot.safetensors")
        self.assertEqual((job["models"]["text_encoder"], job["models"]["vae"]),
                         ("qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "minimax_h3_video_vae_int8_convrot.safetensors"))
        # A named file this machine lacks gives way to an installed one.
        graph = render_graph(project, "x", clip(), "t1", "draft", 3, HYPERFLOW | {MODELS["clip"], MODELS["vae"]})
        self.assertEqual((graph["2"]["inputs"]["clip_name"], graph["3"]["inputs"]["vae_name"]), (MODELS["clip"], MODELS["vae"]))
        set_project(project, {"text_encoder": None, "vae": None})
        self.assertNotIn("models", project)
        for bad in (3, "", ["a"]):
            with self.assertRaises(ValueError):
                set_project(project, {"vae": bad})

    def test_a_small_text_encoder_renders_through_its_projection(self):
        small = "qwen3vl_4b_int8_convrot.safetensors"
        projections = {"clip_projections:mmh3-4b-ClipProj-v3-mlp.safetensors", "clip_projections:mmh3-4b-ClipProj-v3.1.safetensors",
                       "clip_projections:mmh3-8b-ClipProj-v3.1.safetensors"}
        installed = HYPERFLOW | self.INT8 | {small, "qwen3vl_8b_nvfp4.safetensors", "qwen_3_4b.safetensors"} | projections
        self.assertEqual([small_encoder_size(n) for n in (small, "qwen3_vl_4b_nvfp4_full.safetensors", "qwen3vl_8b_nvfp4.safetensors",
                                                          "qwen_3_4b.safetensors", MODELS["clip"], "p-h3-image_text_encoder_int8_convrot.safetensors")],
                         ["4b", "4b", "8b", None, None, None])
        self.assertEqual(projection_for(small, installed), "mmh3-4b-ClipProj-v3.1.safetensors")
        self.assertEqual(projection_for("qwen3vl_8b_nvfp4.safetensors", installed), "mmh3-8b-ClipProj-v3.1.safetensors")
        self.assertIsNone(projection_for(MODELS["clip"], installed))
        project = new_project("x")
        set_project(project, {"text_encoder": small})
        job, graph = plan_render(project, "x", add_clip(project, {"action": "A keeper climbs."})[0]["id"], "draft", 3, installed)
        self.assertEqual(graph["2"], {"class_type": "H3SmallTextEncoder", "inputs": {
            "clip_name": small, "projection": "mmh3-4b-ClipProj-v3.1.safetensors"}})
        self.assertEqual((job["models"]["text_encoder"], job["models"]["text_projection"]), (small, "mmh3-4b-ClipProj-v3.1.safetensors"))
        # A project can pick another projection that fits; one for the other size gives way.
        self.assertEqual(projections_for(small, installed), ["mmh3-4b-ClipProj-v3.1.safetensors", "mmh3-4b-ClipProj-v3-mlp.safetensors"])
        set_project(project, {"text_projection": "mmh3-4b-ClipProj-v3-mlp.safetensors"})
        self.assertEqual(render_graph(project, "x", clip(), "t1", "draft", 3, installed)["2"]["inputs"]["projection"], "mmh3-4b-ClipProj-v3-mlp.safetensors")
        set_project(project, {"text_projection": "mmh3-8b-ClipProj-v3.1.safetensors"})
        self.assertEqual(render_graph(project, "x", clip(), "t1", "draft", 3, installed)["2"]["inputs"]["projection"], "mmh3-4b-ClipProj-v3.1.safetensors")
        set_project(project, {"text_projection": None})
        self.assertNotIn("projection", project["models"])
        # Without a projection for its size, the project's choice gives way to the 32B.
        graph = render_graph(project, "x", clip(), "t1", "draft", 3, installed - projections)
        self.assertEqual(graph["2"]["class_type"], "CLIPLoader")
        self.assertEqual(graph["2"]["inputs"]["clip_name"], "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")

    def test_a_project_can_read_its_prompts_on_an_encoder_server(self):
        adapter = "unicond-h3-v4.4-6l-dual-seq.safetensors"
        adapters = {"universal_conditioner:" + adapter, "universal_conditioner:unicond-qi21-v3.2-seq.safetensors",
                    "universal_conditioner:mmh3-4b-ClipProj-v3.1.safetensors"}
        installed = HYPERFLOW | self.INT8 | adapters
        # Only the adapters made for H3 are on offer.
        self.assertEqual(conditioners_for(installed), [adapter])
        self.assertEqual(conditioners_for(None), [])
        project = new_project("x")
        set_project(project, {"text_conditioner": adapter})
        job, graph = plan_render(project, "x", add_clip(project, {"action": "A keeper climbs."})[0]["id"], "draft", 3, installed)
        self.assertEqual(graph["2"], {"class_type": "UniCondEncoder", "inputs": {
            "url": "http://127.0.0.1:8000", "model": "", "layer": -1, "adapter": adapter, "profile": "auto"}})
        self.assertEqual((job["models"]["text_encoder"], job["models"]["text_conditioner"]), (adapter, adapter))
        # The server's address is the machine's, never the project's: one a project carries is ignored,
        # so a project from elsewhere cannot send prompts to another server. A final reads its prompt
        # the same way as a draft.
        with self.assertRaises(ValueError):
            set_project(project, {"text_conditioner_url": "http://example.com"})
        project["models"]["conditioner_url"] = "http://example.com"
        here = installed | {"conditioner-url:http://127.0.0.1:9000"}
        for quality in ("draft", "final"):
            node = render_graph(project, "x", clip(), "t1", quality, 3, here)["2"]
            self.assertEqual((node["class_type"], node["inputs"]["url"]), ("UniCondEncoder", "http://127.0.0.1:9000"))
        self.assertEqual(render_graph(project, "x", clip(), "t1", "draft", 3, installed)["2"]["inputs"]["url"], "http://127.0.0.1:8000")
        self.assertNotIn("conditioner_url", project_models(project, here))
        del project["models"]["conditioner_url"]
        # An address is http or https with a host, and nothing else.
        self.assertEqual(clean_conditioner_url(" http://host.name:9000/ "), "http://host.name:9000")
        self.assertIsNone(clean_conditioner_url(""))
        for bad in ("file:///etc/passwd", "ftp://host", "host:9000", "http://", "http://user:secret@host", "http://host:port", "http://a b"):
            with self.assertRaises(ValueError):
                clean_conditioner_url(bad)
        # Without the adapter, or the pack that lists it, the render loads the text encoder file.
        graph = render_graph(project, "x", clip(), "t1", "draft", 3, installed - adapters)
        self.assertEqual(graph["2"]["class_type"], "CLIPLoader")
        self.assertNotIn("conditioner_url", project_models(project, installed - adapters))
        # An adapter for another model is not taken.
        set_project(project, {"text_conditioner": "unicond-qi21-v3.2-seq.safetensors"})
        self.assertEqual(render_graph(project, "x", clip(), "t1", "draft", 3, installed)["2"]["class_type"], "CLIPLoader")
        set_project(project, {"text_conditioner": None})
        self.assertNotIn("models", project)


class ClipModelTest(unittest.TestCase):
    def test_a_clip_renders_on_the_model_it_picks(self):
        project = new_project("x")
        project["profile"] = "hyperflow"
        own, _ = add_clip(project, {"action": "A keeper climbs the stairs.", "profile": "h3"})
        other, _ = add_clip(project, {"action": "The lamp turns."})
        job, graph = plan_render(project, "x", own["id"], "draft", 3)
        self.assertEqual(graph["1"], {"class_type": "UNETLoader", "inputs": {
            "unet_name": PROFILES["h3"]["unet_text"][0], "weight_dtype": "default"}})
        self.assertEqual(graph["12"]["inputs"]["steps"], 10)
        self.assertEqual(graph["11"]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(job["models"]["profile"], "h3")
        job, graph = plan_render(project, "x", other["id"], "draft", 3)
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")
        self.assertEqual(job["models"]["profile"], "hyperflow")

    def test_pi_h3_drafts_on_its_own_sigmas_and_hands_finals_to_hyperflow(self):
        pi = PROFILES["pi_h3"]
        files = set(pi["unet"] + pi["unet_text"]) | {"pi-h3/" + pi["lora"][0]} | FINALS
        project = new_project("x")
        made, _ = add_clip(project, {"action": "A keeper walks to the window.", "profile": "pi_h3"})
        # The LoRA is found in a folder, and loads with ComfyUI's own loader, which applies the tensors it replaces.
        self.assertEqual({row["id"]: row for row in profile_status(files)}["pi_h3"]["missing"], [])
        job, draft = plan_render(project, "x", made["id"], "draft", 3, files | HYPERFLOW)
        self.assertEqual(draft["1"]["inputs"]["unet_name"], pi["unet_text"][0])
        self.assertEqual(draft["94"], {"class_type": "LoraLoaderModelOnly", "inputs": {
            "model": ["1", 0], "lora_name": "pi-h3/" + pi["lora"][0], "strength_model": 1.0}})
        self.assertEqual(draft["5"]["inputs"]["model"], ["94", 0])
        self.assertEqual(draft["12"], {"class_type": "ManualSigmas", "inputs": {"sigmas": pi["sigmas"]}})
        self.assertEqual((job["models"]["profile"], job["models"]["steps"], job["models"]["profile_lora_strength"]), ("pi_h3", 4, 1.0))
        # A final renders on HyperFlow, and says so on the take.
        job, final = plan_render(project, "x", made["id"], "final", 3, files | HYPERFLOW)
        self.assertEqual(final["1"]["class_type"], "H3HyperFlowLoader")
        self.assertEqual(final["12"]["class_type"], "H3HyperFlowSigmas")
        self.assertNotIn("94", final)
        self.assertEqual((job["models"]["profile"], job["models"]["steps"]), ("hyperflow", 6))
        # So does finishing one of its drafts, from that draft's latents.
        clip_ = project_module.find_clip(project, made["id"])
        clip_["takes"] = [{"id": "td", "file": "%s_td_00001_.mp4" % made["id"], "subfolder": "h3take_projects/x/clips",
                           "frames": draft["10"]["inputs"]["length"], "quality": "draft", "seed": 77}]
        clip_["active"] = "td"
        job, finish = plan_render(project, "x", made["id"], "finish", None, files | HYPERFLOW)
        self.assertEqual(finish["15"]["class_type"], "H3LoadTake")
        self.assertEqual(finish["1"]["class_type"], "H3HyperFlowLoader")
        self.assertEqual(job["models"]["profile"], "hyperflow")
        # Without HyperFlow it renders its own final, refining with its last step.
        job, own = plan_render(project, "x", made["id"], "final", 3, files)
        self.assertEqual(own["94"]["class_type"], "LoraLoaderModelOnly")
        self.assertEqual(own["87"], {"class_type": "ManualSigmas", "inputs": {"sigmas": pi["refine_sigmas"]}})
        self.assertEqual(job["models"]["profile"], "pi_h3")
        # A clip with a cast picture goes to the ref2va file.
        add_cast(project, {"name": "Mara", "file": "mara.png"})
        cast, _ = add_clip(project, {"action": "@Mara waves.", "profile": "pi_h3", "cast": [project["cast"][0]["id"]]})
        _, graph = plan_render(project, "x", cast["id"], "draft", 3, files)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], pi["unet"][0])

    def test_lightx2v_gives_each_of_its_two_files_its_own_lora(self):
        lx = PROFILES["lightx2v"]
        base = set(lx["unet"] + lx["unet_text"])
        # Both LoRAs are found in a folder, and the profile is not installed without both.
        files = base | {"lightx2v/" + lx["lora"][0], "lightx2v/" + lx["lora_text"][0]} | FINALS
        rows = {row["id"]: row for row in profile_status(files)}
        self.assertEqual((rows["lightx2v"]["missing"], rows["lightx2v"]["lora"], rows["lightx2v"]["lora_text"]),
                         ([], lx["lora"][0], lx["lora_text"][0]))
        self.assertEqual({row["id"]: row for row in profile_status(base | {lx["lora"][0]})}["lightx2v"]["missing"],
                         [lx["lora_text"][0]])
        project = new_project("x")
        made, _ = add_clip(project, {"action": "A keeper walks to the window.", "profile": "lightx2v"})
        # A prompt-only clip renders on the fl2va file with the fl2v LoRA, through the pack's own node.
        job, draft = plan_render(project, "x", made["id"], "draft", 3, files)
        self.assertEqual(draft["1"]["inputs"]["unet_name"], lx["unet_text"][0])
        self.assertEqual(draft["94"], {"class_type": "H3Lora", "inputs": {
            "model": ["1", 0], "lora_name": "lightx2v/" + lx["lora_text"][0], "strength": 1.0}})
        self.assertEqual(draft["12"]["inputs"]["steps"], lx["steps"]["draft"])
        self.assertEqual((job["models"]["profile"], job["models"]["profile_lora"]), ("lightx2v", "lightx2v/" + lx["lora_text"][0]))
        # Its final refines with the same LoRA, in one step: the fl2v LoRA draws a grid on the turbo tail's low sigmas.
        _, final = plan_render(project, "x", made["id"], "final", 3, files)
        self.assertEqual(final["94"]["inputs"]["lora_name"], "lightx2v/" + lx["lora_text"][0])
        self.assertEqual(final["87"], {"class_type": "ManualSigmas", "inputs": {"sigmas": "0.632, 0.0"}})
        # A clip with a cast picture goes to the ref2va file, with the ref2v LoRA.
        add_cast(project, {"name": "Mara", "file": "mara.png"})
        cast, _ = add_clip(project, {"action": "@Mara waves.", "profile": "lightx2v", "cast": [project["cast"][0]["id"]]})
        job, graph = plan_render(project, "x", cast["id"], "draft", 3, files)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], lx["unet"][0])
        self.assertEqual(graph["94"]["inputs"]["lora_name"], "lightx2v/" + lx["lora"][0])
        self.assertEqual(job["models"]["profile_lora"], "lightx2v/" + lx["lora"][0])
        # Its final refines on the usual turbo tail.
        _, final = plan_render(project, "x", cast["id"], "final", 3, files)
        self.assertEqual(final["87"], {"class_type": "ManualSigmas", "inputs": {"sigmas": REFINE_TAIL}})
        # A checkpoint of the project's own with the turbo built in takes neither.
        project["checkpoints"] = [{"id": "own", "unet": "merged.safetensors", "base": "lightx2v", "lora": False}]
        project_module.find_clip(project, made["id"])["profile"] = "own"
        _, graph = plan_render(project, "x", made["id"], "draft", 3, files | {"merged.safetensors"})
        self.assertNotIn("94", graph)

    def test_a_clips_model_brings_its_own_lora_and_refine_steps(self):
        project = new_project("x")
        graph = render_graph(project, "x", clip(profile="h3_turbo"), "t1", "final", 3)
        self.assertEqual(graph["94"]["inputs"]["lora_name"], PROFILES["h3_turbo"]["lora"][0])
        self.assertEqual(graph["87"]["class_type"], "ManualSigmas")
        # A ref2va-only family renders a prompt-only clip on its ref2va.
        graph = render_graph(project, "x", clip(profile="singularity"), "t1", "draft", 3)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], PROFILES["singularity"]["unet"][0])
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "ref2va")

    def test_a_clip_goes_back_to_the_projects_model(self):
        project = new_project("x")
        project["profile"] = "h3"
        made, _ = add_clip(project, {"action": "A keeper climbs the stairs.", "profile": "hyperflow"})
        apply_op(project, {"op": "update_clip", "clip": made["id"], "fields": {"profile": None}}, {})
        _, graph = plan_render(project, "x", made["id"], "draft", 3)
        self.assertEqual(graph["1"]["class_type"], "UNETLoader")
        with self.assertRaises(ValueError):
            add_clip(project, {"action": "x", "profile": "nope"})
        # A name written by hand that is no profile is passed over.
        self.assertEqual(render_graph(project, "x", clip(profile="nope"), "t1", "draft", 3)["1"]["class_type"], "UNETLoader")


class CheckpointTest(unittest.TestCase):
    def own(self, **extra):
        project = new_project("x")
        set_project(project, {"checkpoints": [dict({"id": "tuned", "title": "Tuned", "unet": "tuned_ref2va.safetensors"}, **extra)],
                              "profile": "tuned"})
        return project

    def test_a_projects_own_checkpoint_renders_on_its_familys_settings(self):
        project = self.own()
        job, graph = plan_render(project, "x", add_clip(project, {"action": "A keeper climbs."})[0]["id"], "final", 3)
        # No fl2va of its own, so a prompt-only clip renders on its ref2va.
        self.assertEqual(graph["1"], {"class_type": "UNETLoader", "inputs": {"unet_name": "tuned_ref2va.safetensors", "weight_dtype": "default"}})
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "ref2va")
        self.assertEqual(graph["12"]["inputs"], {"model": ["5", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0})
        self.assertEqual(graph["11"]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(graph["87"]["inputs"]["step"], 17)
        self.assertEqual((job["models"]["profile"], job["models"]["profile_title"]), ("tuned", "Tuned"))
        self.assertEqual((job["models"]["steps"], job["models"]["sampler"]), (20, "res_multistep"))

    def test_it_takes_its_own_steps_sampler_scheduler_and_text_model(self):
        project = self.own(steps={"draft": 6, "final": 12}, sampler="euler", scheduler="beta", unet_text="tuned_fl2va.safetensors")
        draft = render_graph(project, "x", clip(), "t1", "draft", 3)
        self.assertEqual(draft["1"]["inputs"]["unet_name"], "tuned_fl2va.safetensors")
        self.assertEqual(draft["10"]["inputs"]["checkpoint"], "fl2va")
        self.assertEqual((draft["12"]["inputs"]["steps"], draft["12"]["inputs"]["scheduler"]), (6, "beta"))
        self.assertEqual(draft["11"]["inputs"]["sampler_name"], "euler")
        final = render_graph(project, "x", clip(first={"file": "f.png"}), "t1", "final", 3)
        self.assertEqual(final["1"]["inputs"]["unet_name"], "tuned_ref2va.safetensors")
        # The last three steps are redrawn, as on the family it is based on.
        self.assertEqual((final["12"]["inputs"]["steps"], final["87"]["inputs"]["step"]), (12, 9))

    def test_it_keeps_its_familys_lora_and_loader(self):
        turbo = render_graph(self.own(base="h3_turbo"), "x", clip(), "t1", "final", 3)
        self.assertEqual(turbo["94"]["inputs"]["lora_name"], PROFILES["h3_turbo"]["lora"][0])
        self.assertEqual(turbo["12"]["inputs"]["steps"], 6)
        self.assertEqual(turbo["87"]["class_type"], "ManualSigmas")
        # A HyperFlow file loads as one whatever it is based on, on HyperFlow's own sigmas.
        flash = render_graph(self.own(unet="my_hyperflow_mix.safetensors", base="hyperflow"), "x", clip(), "t1", "draft", 3)
        self.assertEqual(flash["1"]["class_type"], "H3HyperFlowLoader")
        self.assertEqual(flash["12"]["class_type"], "H3HyperFlowSigmas")

    def test_it_can_leave_its_familys_lora_out(self):
        # A checkpoint with its turbo built in: the Turbo family's steps and sampler, without the Turbo LoRA.
        graph = render_graph(self.own(base="h3_turbo", lora=False), "x", clip(), "t1", "draft", 3)
        self.assertNotIn("94", graph)
        self.assertEqual((graph["12"]["inputs"]["steps"], graph["11"]["inputs"]["sampler_name"]), (6, "euler"))
        self.assertIn("94", render_graph(self.own(base="h3_turbo", lora=True), "x", clip(), "t1", "draft", 3))
        with self.assertRaises(ValueError):
            self.own(lora="no")

    def test_it_can_use_a_custom_model_lora_with_strength(self):
        lora_file = "MiniMax-H3\\my_turbo.safetensors"
        for base in ("h3", "h3_turbo", "lightx2v", "pi_h3"):
            with self.subTest(base=base):
                project = self.own(base=base, lora={"file": lora_file, "strength": 0.85})
                made, _ = add_clip(project, {"action": "A keeper climbs."})
                available = {"tuned_ref2va.safetensors", lora_file, "MiniMax-H3\\my_turbo_v2.safetensors"}
                job, graph = plan_render(project, "x", made["id"], "draft", 3, available)
                self.assertEqual(graph["94"], {
                    "class_type": "H3Lora",
                    "inputs": {"model": ["1", 0], "lora_name": lora_file, "strength": 0.85},
                })
                self.assertEqual(job["models"]["profile_lora"], lora_file)
                self.assertEqual(job["models"]["profile_lora_strength"], 0.85)
                if base == "lightx2v":
                    # Prompt-only clip on lightx2v uses the custom LoRA and refine_sigmas, not lora_text / refine_sigmas_text.
                    _, final = plan_render(project, "x", made["id"], "final", 3, available | FINALS)
                    self.assertEqual(final["94"]["inputs"]["lora_name"], lora_file)
                    self.assertEqual(final["87"]["inputs"]["sigmas"], REFINE_TAIL)

        # Forward-slash config matches Windows backslash available entry, and does not fuzzy-match a sibling prefix.
        project = self.own(base="h3", lora={"file": "MiniMax-H3/my_turbo.safetensors", "strength": 0.85})
        made, _ = add_clip(project, {"action": "A keeper climbs."})
        _, matched = plan_render(project, "x", made["id"], "draft", 3, {"tuned_ref2va.safetensors", lora_file})
        self.assertEqual(matched["94"]["inputs"]["lora_name"], lora_file)
        _, sibling_only = plan_render(project, "x", made["id"], "draft", 3, {"tuned_ref2va.safetensors", "MiniMax-H3\\my_turbo_v2.safetensors"})
        self.assertNotIn("94", sibling_only)

        # Zero strength omits node 94, and describe() surfaces the custom LoRA.
        zero = self.own(base="h3", lora={"file": lora_file, "strength": 0})
        self.assertNotIn("94", render_graph(zero, "x", clip(), "t1", "draft", 3))
        summary = describe(self.own(base="h3", lora={"file": lora_file, "strength": 0.85}))
        self.assertEqual(summary["checkpoints"][0]["lora"], {"file": lora_file, "strength": 0.85})

        # Validation defaults omitted strength to 1.0 and rejects bad payloads.
        default_strength = self.own(base="h3", lora={"file": lora_file})
        self.assertEqual(default_strength["checkpoints"][0]["lora"], {"file": lora_file, "strength": 1.0})
        for bad in ({}, {"file": "  "}, {"file": lora_file, "strength": 2.5}, {"file": lora_file, "strength": True},
                    {"file": lora_file, "extra": 1}):
            with self.assertRaises(ValueError):
                self.own(base="h3", lora=bad)

        # Hand-edited malformed lora dict in project JSON does not crash render_graph.
        hand = new_project("x")
        hand["checkpoints"] = [{"id": "tuned", "unet": "tuned_ref2va.safetensors", "base": "h3", "lora": {"file": 123}}]
        hand["profile"] = "tuned"
        self.assertNotIn("94", render_graph(hand, "x", clip(), "t1", "draft", 3))

    def test_the_merged_community_checkpoints_are_built_in(self):
        for name, steps in (("eros", (6, 8)), ("dasiwa_v5", (6, 8)), ("prism_v3", (6, 8)), ("triprism", (6, 8))):
            project = new_project("x")
            set_project(project, {"profile": name})
            draft = render_graph(project, "x", clip(), "t1", "draft", 3)
            final = render_graph(project, "x", clip(), "t1", "final", 3)
            self.assertEqual(draft["1"], {"class_type": "UNETLoader", "inputs": {"unet_name": PROFILES[name]["unet"][0], "weight_dtype": "default"}})
            self.assertEqual((draft["12"]["inputs"]["steps"], final["12"]["inputs"]["steps"]), steps)
            self.assertEqual((draft["11"]["inputs"]["sampler_name"], draft["12"]["inputs"]["scheduler"]), ("euler", "simple"))
            # Their turbo is in the weights, so no family LoRA, and a prompt-only clip renders on the one file.
            self.assertNotIn("94", draft)
            self.assertEqual(draft["10"]["inputs"]["checkpoint"], "ref2va")
            self.assertEqual(final["87"]["class_type"], "ManualSigmas")
        found = {"dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_w4a8.safetensors"}
        self.assertEqual(render_graph(dict(new_project("x"), profile="dasiwa_v5"), "x", clip(), "t1", "draft", 3, found)["1"]["inputs"]["unet_name"],
                         "dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_turbo_w4a8.safetensors")
        triprism_hf = {"Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w6a8_g32.safetensors"}
        self.assertEqual(render_graph(dict(new_project("x"), profile="triprism"), "x", clip(), "t1", "draft", 3, triprism_hf)["1"]["inputs"]["unet_name"],
                         "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w6a8_g32.safetensors")
        # TriPRISM already bakes Realism Slider 1.5, so finals default to a lighter Realism V2 pass (0.5) unless overridden.
        tri_final = render_graph(dict(new_project("x"), profile="triprism"), "x", clip(), "t1", "final", 3)
        self.assertAlmostEqual(tri_final["95"]["inputs"]["strength"], 0.5)
        tri_override = render_graph(dict(new_project("x"), profile="triprism", realism=1.0), "x", clip(), "t1", "final", 3)
        self.assertAlmostEqual(tri_override["95"]["inputs"]["strength"], 1.0)
        # PRISM is also very sharp/textured out of the box, so finals default to a lighter Realism V2 pass (0.5).
        prism_final = render_graph(dict(new_project("x"), profile="prism"), "x", clip(), "t1", "final", 3)
        self.assertAlmostEqual(prism_final["95"]["inputs"]["strength"], 0.5)
        # PRISM v3 TurboFusion bakes 8-step Turbo-Fusion without Realism baked in: single-step 0.632 refine tail and Realism 1.0.
        pv3_final = render_graph(dict(new_project("x"), profile="prism_v3"), "x", clip(), "t1", "final", 3)
        self.assertEqual(pv3_final["87"]["inputs"]["sigmas"], "0.632, 0.0")
        self.assertAlmostEqual(pv3_final["95"]["inputs"]["strength"], 1.0)
        pv3_override = render_graph(dict(new_project("x"), profile="prism_v3", realism=0.5), "x", clip(), "t1", "final", 3)
        self.assertAlmostEqual(pv3_override["95"]["inputs"]["strength"], 0.5)
        pv3_bf16 = "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_TurboFusion8s_pruned_bf16.safetensors"
        self.assertEqual(render_graph(dict(new_project("x"), profile="prism_v3"), "x", clip(), "t1", "draft", 3, {pv3_bf16})["1"]["inputs"]["unet_name"],
                         pv3_bf16)
        pv3_nonturbo = "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors"
        self.assertEqual(profile_status({pv3_nonturbo})[[r["id"] for r in profile_status({pv3_nonturbo})].index("prism_v3")]["available"], False)
        # Singularity v3 is a 20-step hybrid fine-tune with HDR baked in (Realism 0.5); Singularity v2 remains intact.
        v3_project = new_project("x")
        set_project(v3_project, {"profile": "singularity_v3"})
        v3_bf16 = "Minimax-h3_Singularity_ref2va_v3_pruned_bf16.safetensors"
        v3_draft = render_graph(v3_project, "x", clip(), "t1", "draft", 3, {v3_bf16})
        v3_final = render_graph(v3_project, "x", clip(), "t1", "final", 3, FINALS | {v3_bf16})
        self.assertEqual(v3_draft["1"]["inputs"]["unet_name"], v3_bf16)
        self.assertEqual((v3_draft["12"]["inputs"]["steps"], v3_final["12"]["inputs"]["steps"]), (10, 20))
        self.assertEqual((v3_draft["11"]["inputs"]["sampler_name"], v3_draft["12"]["inputs"]["scheduler"]), ("res_multistep", "simple"))
        self.assertEqual(v3_draft["10"]["inputs"]["checkpoint"], "ref2va")
        self.assertEqual(v3_final["87"]["class_type"], "SplitSigmas")
        self.assertEqual(v3_final["87"]["inputs"]["step"], 17)
        self.assertNotIn("94", v3_draft)
        self.assertAlmostEqual(v3_final["95"]["inputs"]["strength"], 0.5)
        v3_override = render_graph(dict(new_project("x"), profile="singularity_v3", realism=1.2), "x", clip(), "t1", "final", 3)
        self.assertAlmostEqual(v3_override["95"]["inputs"]["strength"], 1.2)
        v2_draft = render_graph(dict(new_project("x"), profile="singularity"), "x", clip(), "t1", "draft", 3)
        self.assertEqual(v2_draft["1"]["inputs"]["unet_name"], "Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors")
        # Sulphur 3 is a 20-step res_multistep community fine-tune and falls back to its W4A8 quant.
        s3_project = new_project("x")
        set_project(s3_project, {"profile": "sulphur3"})
        s3_draft = render_graph(s3_project, "x", clip(), "t1", "draft", 3, {"s3_w4a8.safetensors"})
        s3_final = render_graph(s3_project, "x", clip(), "t1", "final", 3, FINALS | {"s3_w4a8.safetensors"})
        self.assertEqual(s3_draft["1"]["inputs"]["unet_name"], "s3_w4a8.safetensors")
        self.assertEqual((s3_draft["12"]["inputs"]["steps"], s3_final["12"]["inputs"]["steps"]), (10, 20))
        self.assertEqual((s3_draft["11"]["inputs"]["sampler_name"], s3_draft["12"]["inputs"]["scheduler"]), ("res_multistep", "simple"))
        self.assertEqual(s3_final["87"]["class_type"], "SplitSigmas")
        self.assertEqual(s3_final["87"]["inputs"]["step"], 17)
        self.assertNotIn("94", s3_draft)
        rows = {row["id"]: row for row in profile_status(set())}
        self.assertEqual((rows["h3_turbo"]["lora"], rows["eros"]["lora"], rows["singularity_v3"]["lora"],
                          rows["prism_v3"]["lora"], rows["triprism"]["lora"], rows["sulphur3"]["lora"]),
                         (PROFILES["h3_turbo"]["lora"][0], None, None, None, None, None))

    def test_one_clip_can_render_on_it(self):
        project = self.own()
        set_project(project, {"profile": "hyperflow"})
        made, _ = add_clip(project, {"action": "A keeper climbs.", "profile": "tuned"})
        job, graph = plan_render(project, "x", made["id"], "draft", 3)
        self.assertEqual(graph["1"]["inputs"]["unet_name"], "tuned_ref2va.safetensors")
        # Once the checkpoint is gone, the clip renders on the project's model again.
        set_project(project, {"checkpoints": []})
        _, graph = plan_render(project, "x", made["id"], "draft", 3)
        self.assertEqual(graph["1"]["class_type"], "H3HyperFlowLoader")
        with self.assertRaises(ValueError):
            add_clip(project, {"action": "x", "profile": "tuned"})

    def test_checkpoints_are_checked_when_they_are_set(self):
        project = new_project("x")
        for bad in ("tuned.safetensors", [{"title": "Tuned"}], [{"unet": "a", "base": "nope"}], [{"unet": "a", "id": "h3"}],
                    [{"unet": "a", "id": "m"}, {"unet": "b", "id": "m"}], [{"unet": "a", "steps": {"draft": 0}}],
                    [{"unet": "a", "steps": {"quick": 4}}], [{"unet": "a", "cfg": 3}], [{"unet": str(n)} for n in range(13)]):
            with self.assertRaises(ValueError):
                set_project(project, {"checkpoints": bad})
        with self.assertRaises(ValueError):
            set_project(project, {"profile": "tuned"})
        # The presets every project shares are checked the same way, with more room.
        self.assertEqual(len(clean_checkpoints([{"unet": str(n)} for n in range(13)], PRESET_LIMIT)), 13)
        set_project(project, {"checkpoints": [{"unet": "mixes/tuned_v2.safetensors"}]})
        row = project["checkpoints"][0]
        self.assertEqual((row["title"], row["base"]), ("tuned_v2", "h3"))
        self.assertTrue(row["id"])
        # A project file written by hand cannot break a render.
        project["checkpoints"] = ["tuned", {"id": "h3", "unet": "x"}, {"id": "mine", "unet": "mine.safetensors", "steps": {"draft": "few"}, "sampler": 3}]
        project["profile"] = "mine"
        graph = render_graph(project, "x", clip(), "t1", "draft", 3)
        self.assertEqual((graph["1"]["inputs"]["unet_name"], graph["12"]["inputs"]["steps"]), ("mine.safetensors", 10))


class CastTest(unittest.TestCase):
    asset = {"file": "a.png", "subfolder": "p/assets"}

    def project(self):
        project = new_project("x")
        project["cast"] = [
            {"id": "a", "name": "Tom", "description": "the keeper", **self.asset},
            {"id": "b", "name": "Sea", "description": "the sea", "file": "b.png", "subfolder": "p/assets"},
        ]
        return project

    def test_a_member_brings_all_its_pictures_to_the_shot(self):
        project = self.project()
        update_cast(project, "a", {"pictures": [{"file": "side.png", "subfolder": "p/assets"}, {"file": "back.png", "subfolder": "p/assets"}]})
        graph = render_graph(project, "x", clip(cast=["a", "b"], action="@Tom looks at @Sea."), "t1", "draft", 3)
        self.assertEqual([graph[str(n)]["inputs"]["file"] for n in (50, 51, 52, 53)],
                         ["p/assets/a.png", "p/assets/side.png", "p/assets/back.png", "p/assets/b.png"])
        self.assertEqual(graph["10"]["inputs"]["ref_images.ref_image_3"], ["53", 0])
        prompt = graph["10"]["inputs"]["prompt"]
        self.assertIn("<Subject 1> is the keeper in <Picture 1>, <Picture 2> and <Picture 3>.", prompt)
        self.assertIn("<Subject 2> is the sea in <Picture 4>.", prompt)

    def test_pictures_are_shared_out_within_what_h3_takes(self):
        project = self.project()
        more = [{"file": "t%s.png" % n, "subfolder": "p/assets"} for n in range(7)]
        update_cast(project, "a", {"pictures": more})
        update_cast(project, "b", {"pictures": more[:3]})
        shot = clip(cast=["a", "b"], first={"file": "f.png"})
        # Eight in all beside the first frame: one each, then one more each in turn.
        self.assertEqual([len(pictures) for _, pictures in cast_pictures(project, shot)], [4, 4])
        graph = render_graph(project, "x", shot, "t1", "draft", 3)
        self.assertIn("57", graph)
        self.assertNotIn("58", graph)
        self.assertIn("<Subject 1> is the keeper in <Picture 2>, <Picture 3>, <Picture 4> and <Picture 5>.", graph["10"]["inputs"]["prompt"])
        with self.assertRaises(ValueError):
            update_cast(project, "a", {"pictures": more + more[:1]})
        with self.assertRaises(ValueError):
            update_cast(project, "a", {"pictures": [{"subfolder": "p"}]})
        update_cast(project, "a", {"pictures": []})
        self.assertEqual(describe(project)["cast"][0]["pictures"], 1)

    def test_a_members_refmod_joins_the_conditioning_of_both_passes(self):
        project = self.project()
        update_cast(project, "a", {"refmod": {"file": "tom_v1", "strength": 0.8}})
        final = render_graph(project, "x", clip(cast=["a"], action="@Tom waits."), "t1", "final", 3)
        self.assertEqual(final["72"]["inputs"]["mod_1"], "tom_v1")
        self.assertEqual((final["72"]["inputs"]["strength_1"], final["72"]["inputs"]["mod_2"]), (0.8, "(none)"))
        self.assertEqual(final["73"]["inputs"]["conditioning"], ["10", 0])
        self.assertEqual(final["13"]["inputs"]["conditioning"], ["73", 0])
        self.assertEqual(final["74"]["inputs"]["conditioning"], ["80", 0])
        self.assertEqual(final["88"]["inputs"]["conditioning"], ["74", 0])
        self.assertEqual(render_models(final)["refmods"], [{"file": "tom_v1", "strength": 0.8}])
        # Only for a clip that chose the member, and only when the pack offers the file.
        self.assertNotIn("72", render_graph(project, "x", clip(cast=["b"]), "t1", "draft", 3))
        self.assertNotIn("72", render_graph(project, "x", clip(cast=["a"]), "t1", "draft", 3, HYPERFLOW))
        self.assertIn("72", render_graph(project, "x", clip(cast=["a"]), "t1", "draft", 3, HYPERFLOW | {"refmod:tom_v1"}))
        self.assertEqual(describe(project)["cast"][0]["refmod"], "tom_v1")

    def test_a_member_that_is_only_a_refmod_renders_from_the_prompt(self):
        project = new_project("x")
        made = add_cast(project, {"name": "Mira", "description": "a tall woman in a red scarf.", "refmod": {"file": "mira"}})
        self.assertEqual(made["refmod"], {"file": "mira", "strength": 1.0})
        graph = render_graph(project, "x", clip(cast=[made["id"]], action="@Mira turns. Then @mira smiles."), "t1", "draft", 3)
        # No picture, so the prompt-only model, with her written out the first time she is named.
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "fl2va")
        self.assertIn("Mira, a tall woman in a red scarf, turns. Then Mira smiles.", graph["10"]["inputs"]["prompt"])
        self.assertEqual(graph["13"]["inputs"]["conditioning"], ["73", 0])
        for bad in ({"strength": 1}, {"file": "v", "strength": 2}, {"file": "v", "copies": 3}, "mira"):
            with self.assertRaises(ValueError):
                update_cast(project, made["id"], {"refmod": bad})
        with self.assertRaises(ValueError):
            update_cast(project, made["id"], {"refmod": None})
        # A project file written by hand cannot break a render.
        made["refmod"] = {"file": "mira", "strength": "strong"}
        self.assertEqual(render_graph(project, "x", clip(cast=[made["id"]]), "t1", "draft", 3)["72"]["inputs"]["strength_1"], 1.0)

    def test_a_clip_only_gets_the_cast_it_chose(self):
        graph = render_graph(self.project(), "x", clip(cast=["b"]), "t1", "draft", 3)
        self.assertEqual(graph["50"]["inputs"]["file"], "p/assets/b.png")
        self.assertEqual(graph["10"]["inputs"]["ref_images.ref_image_0"], ["50", 0])
        self.assertNotIn("51", graph)
        self.assertIn("subject_definitions:", graph["10"]["inputs"]["prompt"])

    def test_at_mention_in_action_auto_links_cast_even_when_clip_cast_is_empty(self):
        project = self.project()
        # Case-insensitive @tom and possessive @Tom's auto-attach Tom and switch to ref2va.
        graph = render_graph(project, "x", clip(cast=[], action="@tom adjusts @Tom's coat."), "t1", "draft", 3)
        self.assertEqual(graph["10"]["inputs"]["checkpoint"], "ref2va")
        self.assertEqual(graph["50"]["inputs"]["file"], "p/assets/a.png")
        self.assertEqual(graph["10"]["inputs"]["ref_images.ref_image_0"], ["50", 0])
        self.assertIn("<Subject 1> adjusts <Subject 1>'s coat.", graph["10"]["inputs"]["prompt"])
        # Partial words (@Tomas) and emails (user@tom.com) must NOT trigger Tom.
        plain = render_graph(project, "x", clip(cast=[], action="@Tomas emails user@tom.com."), "t1", "draft", 3)
        self.assertEqual(plain["10"]["inputs"]["checkpoint"], "fl2va")
        self.assertNotIn("50", plain)
        # Longest name wins without also pulling in a shorter prefix cast member.
        project["cast"].append({"id": "c", "name": "Tom Jr", "description": "younger boy", "file": "c.png", "subfolder": "p/assets"})
        longer = render_graph(project, "x", clip(cast=[], action="@Tom Jr waves."), "t1", "draft", 3)
        self.assertEqual(longer["50"]["inputs"]["file"], "p/assets/c.png")
        self.assertNotIn("51", longer)
        self.assertIn("<Subject 1> waves.", longer["10"]["inputs"]["prompt"])
        # RefMod-only member @-mentioned without clip.cast still wires its RefMod loader.
        ref_only = add_cast(project, {"name": "Mira", "description": "a tall woman.", "refmod": {"file": "mira"}})
        mod_graph = render_graph(project, "x", clip(cast=[], action="@mira smiles."), "t1", "draft", 3)
        self.assertEqual(mod_graph["72"]["inputs"]["mod_1"], "mira")
        self.assertIn("Mira, a tall woman, smiles.", mod_graph["10"]["inputs"]["prompt"])

    def test_no_references_keeps_the_three_field_prompt(self):
        graph = render_graph(self.project(), "x", clip(), "t1", "draft", 3)
        self.assertTrue(graph["10"]["inputs"]["prompt"].startswith("integrated_multimodal_description:"))

    def test_frames_set_the_anchor(self):
        for extra, anchor in (({"first": self.asset}, "start"), ({"last": self.asset}, "end"),
                              ({"first": self.asset, "last": self.asset}, "both"), ({}, "none")):
            graph = render_graph(self.project(), "x", clip(**extra), "t1", "draft", 3)
            self.assertEqual(graph["10"]["inputs"]["anchor"], anchor)
        graph = render_graph(self.project(), "x", clip(first=self.asset), "t1", "draft", 3)
        self.assertEqual(graph["10"]["inputs"]["start_image"], ["40", 0])

    def test_a_held_end_ignores_a_frame_there(self):
        self.assertIsNone(frame_of({"first": self.asset, "link": {"mode": "extend_after"}}, "first"))
        self.assertEqual(frame_of({"last": self.asset, "link": {"mode": "extend_after"}}, "last"), self.asset)
        self.assertIsNone(frame_of({"last": self.asset, "link": {"mode": "extend_before"}}, "last"))
        self.assertIsNone(frame_of({"first": self.asset, "link": {"mode": "bridge"}}, "first"))


class RefmodGraphTest(unittest.TestCase):
    def member(self, **extra):
        project = new_project("x")
        person = add_cast(project, dict({"name": "Old Tom", "description": "a keeper with a white beard",
                                         "file": "tom.png", "subfolder": "h3take_projects/x/assets"}, **extra))
        return project, person

    def test_it_makes_a_refmod_from_every_picture_of_the_member(self):
        project, person = self.member(pictures=[{"file": "side.png", "subfolder": "h3take_projects/x/assets"}])
        name, graph = refmod_graph(project, person["id"])
        self.assertEqual(name, "old_tom")
        extract = graph["2"]["inputs"]
        self.assertEqual(graph["2"]["class_type"], "MiniMaxH3RefModExtract")
        self.assertEqual((extract["name"], extract["mode"], extract["description"], extract["save"]),
                         ("old_tom", "Compressed Reference", "a keeper with a white beard", True))
        self.assertEqual(graph["10"]["inputs"]["file"], "h3take_projects/x/assets/tom.png")
        self.assertEqual(graph["11"]["inputs"]["file"], "h3take_projects/x/assets/side.png")
        self.assertEqual((extract["refs_image.ref_image_0"], extract["refs_image.ref_image_1"]), (["10", 0], ["11", 0]))
        self.assertEqual(extract["vae"], ["1", 0])
        self.assertEqual(graph["1"]["inputs"]["vae_name"], project_models(project)["vae"])

    def test_it_can_keep_the_whole_reference_and_take_a_name(self):
        project, person = self.member()
        name, graph = refmod_graph(project, person["id"], "Tom, at 60!", "whole")
        self.assertEqual(name, "tom_at_60")
        self.assertEqual((graph["2"]["inputs"]["mode"], graph["2"]["inputs"]["extraction_preset"]), ("Full Reference", "identity_encode"))

    def test_it_needs_a_picture_a_name_and_a_known_mode(self):
        project, person = self.member()
        voice = add_cast(project, {"name": "Narrator", "voice": {"file": "v.wav", "subfolder": "a"}})
        with self.assertRaises(ValueError):
            refmod_graph(project, voice["id"])
        with self.assertRaises(ValueError):
            refmod_graph(project, person["id"], "!!!")
        with self.assertRaises(ValueError):
            refmod_graph(project, person["id"], None, "huge")
        with self.assertRaises(KeyError):
            refmod_graph(project, "nobody")


class SoundTest(unittest.TestCase):
    def test_a_sound_sits_on_a_lane_and_never_plays_past_its_file(self):
        project = new_project("x")
        sound = add_sound(project, {"file": "music.mp3", "subfolder": "h3take_projects/x/assets"}, 10.0, {"name": "Theme", "start": 48, "lane": 1})
        self.assertEqual((sound["name"], sound["start"], sound["lane"], sound["offset"], sound["gain"]), ("Theme", 48, 1, 0.0, 1.0))
        # Its whole length, in timeline frames.
        self.assertEqual(sound["frames"], 240)
        update_sound(project, sound["id"], {"offset": 4.0, "frames": 999})
        self.assertEqual(sound["frames"], 144)
        update_sound(project, sound["id"], {"frames": 24, "gain": 1.5})
        self.assertEqual((sound["frames"], sound["gain"]), (24, 1.5))
        self.assertEqual(describe(project)["sounds"], [{"sound": sound["id"], "name": "Theme", "lane": 1, "start": 48, "end": 72,
                                                        "at": "00:02:00", "offset": 4.0, "gain": 1.5}])
        remove_sound(project, sound["id"])
        self.assertEqual(project["sounds"], [])

    def test_a_sounds_fields_are_checked(self):
        project = new_project("x")
        with self.assertRaises(ValueError):
            add_sound(project, {"file": "a.wav"}, 0)
        with self.assertRaises(ValueError):
            add_sound(project, None, 3.0)
        sound = add_sound(project, {"file": "a.wav"}, 3.0)
        for bad in ({"lane": 4}, {"lane": -1}, {"start": -5}, {"start": 1.5}, {"gain": 3}, {"offset": 3.0}, {"offset": -1},
                    {"frames": 0}, {"name": ""}, {"volume": 1}):
            with self.assertRaises(ValueError):
                update_sound(project, sound["id"], bad)
        with self.assertRaises(KeyError):
            update_sound(project, "nope", {"gain": 1})

    def test_agents_add_and_move_a_sound_in_one_batch(self):
        project = new_project("x")
        names = {}
        made = apply_op(project, {"op": "add_sound", "as": "music", "asset": {"file": "m.mp3"}, "seconds": 8.0}, names)
        apply_op(project, {"op": "update_sound", "sound": "$music", "fields": {"start": 12}}, names)
        self.assertEqual(project["sounds"][0]["start"], 12)
        apply_op(project, {"op": "remove_sound", "sound": made["sound"]}, names)
        self.assertEqual(project["sounds"], [])


class LinkTest(unittest.TestCase):
    side = {"file": "a.mp4", "subfolder": "p/clips", "first": 0, "last": 73}

    def test_extend_lengths_start_on_the_shared_boundary(self):
        for seconds in (1, 2.5, 4, 9):
            length = linked_length({"mode": "extend_after", "hold": 39}, seconds)
            self.assertTrue(legal_length(length))
            self.assertEqual((length - 39) % 51, 0)
            self.assertTrue(video_span("extend_before", 39, length, hold_frames=39)["audio_exact"])

    def test_bridge_lengths_put_the_far_hold_on_the_shared_boundary(self):
        for seconds in (1, 2, 4, 8):
            length = linked_length({"mode": "bridge", "hold": 39}, seconds)
            self.assertTrue(legal_length(length))
            self.assertTrue(bridge_spans(39, 39, length)[1]["audio_exact"])

    def test_extending_after_reads_the_tail_the_timeline_shows(self):
        link = {"mode": "extend_after", "hold": 39, "a": dict(self.side, last=60)}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=2), "t1", "draft", 3)
        self.assertEqual(graph["6"]["inputs"], {"file": "p/clips/a.mp4", "first": 21, "last": 60})
        self.assertEqual(graph["10"]["inputs"]["video_mode"], "extend_after")
        self.assertEqual(graph["10"]["inputs"]["source_audio"], ["6", 1])
        self.assertEqual(graph["10"]["inputs"]["audio_hold"], "span")

    def test_extending_before_reads_the_head_the_timeline_shows(self):
        link = {"mode": "extend_before", "hold": 39, "a": dict(self.side, first=10)}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=2), "t1", "draft", 3)
        self.assertEqual((graph["6"]["inputs"]["first"], graph["6"]["inputs"]["last"]), (10, 49))

    def test_a_bridge_ends_on_the_next_clips_first_frame_pinned(self):
        link = {"mode": "bridge", "hold": 39, "arrive": "pin", "a": self.side, "b": dict(self.side, file="b.mp4", first=12)}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=3), "t1", "draft", 3)
        take = graph["10"]["inputs"]
        # The first clip is held as for an extension, and nothing of the next clip is.
        self.assertEqual((take["video_mode"], take["source_video"], take["source_hold"]), ("extend_after", ["6", 0], ["6", 2]))
        self.assertEqual(graph["6"]["inputs"]["first"], 34)
        for name in ("end_video", "end_audio", "end_hold", "mid_images.mid_image_0"):
            self.assertNotIn(name, take)
        # One frame of the next clip, where it is cut, is the take's last frame.
        self.assertEqual(graph["7"]["inputs"], {"file": "p/clips/b.mp4", "first": 12, "last": 13})
        self.assertEqual((take["anchor"], take["end_image"], take["mid_frames"]), ("end", ["7", 0], ""))
        self.assertEqual(take["length"], linked_length(link, 3))
        self.assertEqual((take["length"] - 39) % 51, 0)

    def test_a_bridge_ends_on_a_short_run_of_the_next_clip(self):
        link = {"mode": "bridge", "hold": 39, "arrive": "short", "end_hold": 22, "a": self.side, "b": dict(self.side, file="b.mp4", first=17)}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=6.375), "t1", "draft", 3)
        take = graph["10"]["inputs"]
        self.assertEqual((take["video_mode"], take["end_hold_frames"], take["hold_frames"]), ("bridge", 22, 39))
        # 22 frames of the next clip from where it is cut, picture, sound and latents, and no guide frame.
        self.assertEqual(graph["7"]["inputs"], {"file": "p/clips/b.mp4", "first": 17, "last": 39})
        self.assertEqual((take["end_video"], take["end_audio"], take["end_hold"]), (["7", 0], ["7", 1], ["7", 2]))
        self.assertEqual(take["mid_frames"], "")
        self.assertNotIn("mid_images.mid_image_0", take)
        # The take starts its short hold on the latent's grid.
        self.assertEqual(((take["length"] - 39) % 51, (take["length"] - 22) % 17), (0, 0))
        self.assertEqual(bridge_spans(73, 73, take["length"], end_hold_frames=22)[1]["insert"], take["length"] - 22)

    def test_a_pinned_bridge_is_as_long_as_an_extension(self):
        for seconds in (1, 2.5, 4.25, 9):
            pinned = linked_length({"mode": "bridge", "hold": 39, "arrive": "pin"}, seconds)
            self.assertEqual(pinned, linked_length({"mode": "extend_after", "hold": 39}, seconds))
            self.assertTrue(legal_length(pinned))

    def test_a_bridge_reads_both_clips(self):
        link = {"mode": "bridge", "hold": 39, "a": self.side, "b": dict(self.side, file="b.mp4")}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=3), "t1", "draft", 3)
        self.assertEqual(graph["6"]["inputs"]["first"], 34)
        self.assertEqual(graph["7"]["inputs"], {"file": "p/clips/b.mp4", "first": 0, "last": 39})
        self.assertEqual(graph["10"]["inputs"]["end_video"], ["7", 0])

    def test_a_take_saves_its_first_and_last_frames_as_latents(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "draft", 3)
        self.assertEqual(graph["20"]["class_type"], "H3SaveHold")
        self.assertEqual(graph["20"]["inputs"], {"latent": ["15", 0], "file": "h3take_projects/x/clips/c1_t1.hold.safetensors"})

    def test_a_final_saves_the_latent_it_sampled_before_enlarging(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "final", 3)
        self.assertEqual(graph["20"]["inputs"]["latent"], ["15", 0])

    def test_a_refined_final_saves_the_refined_latent_too(self):
        graph = render_graph(new_project("x"), "x", clip(), "t1", "final", 3)
        self.assertEqual(graph["90"]["class_type"], "SamplerCustomAdvanced")
        self.assertEqual(graph["20"]["inputs"]["final"], ["90", 0])

    def test_the_refine_pass_of_a_linked_final_holds_its_source_too(self):
        link = {"mode": "extend_after", "hold": 39, "a": self.side}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=2), "t1", "final", 3)
        self.assertEqual(graph["80"]["inputs"]["source_hold"], ["6", 2])
        self.assertEqual((graph["80"]["inputs"]["width"], graph["80"]["inputs"]["height"]), (1920, 1088))

    def test_linked_clips_redraw_their_oldest_held_frames_a_little_in_both_passes(self):
        # Frozen held frames are copied as they are and a chain piles up small shifts of colour and texture.
        link = {"mode": "extend_after", "hold": 39, "a": self.side}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=2), "t1", "final", 3)
        self.assertEqual(graph["10"]["inputs"]["context_noise"], project_module.CONTEXT_NOISE)
        self.assertEqual(graph["80"]["inputs"]["context_noise"], project_module.CONTEXT_NOISE)
        self.assertEqual(graph["10"]["inputs"]["audio_feather"], project_module.LINKED_AUDIO_FEATHER)
        self.assertEqual(graph["80"]["inputs"]["audio_feather"], project_module.LINKED_AUDIO_FEATHER)
        # A clip that holds nothing has nothing to redraw.
        self.assertNotIn("context_noise", render_graph(new_project("x"), "x", clip(), "t1", "final", 3)["10"]["inputs"])

    def test_linked_clips_hold_the_saved_latents_of_their_sources(self):
        link = {"mode": "extend_after", "hold": 39, "a": self.side}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=2), "t1", "draft", 3)
        self.assertEqual(graph["10"]["inputs"]["source_hold"], ["6", 2])
        link = {"mode": "bridge", "hold": 39, "a": self.side, "b": dict(self.side, file="b.mp4")}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=3), "t1", "draft", 3)
        self.assertEqual((graph["10"]["inputs"]["source_hold"], graph["10"]["inputs"]["end_hold"]), (["6", 2], ["7", 2]))

    def test_a_bridge_is_guided_onto_its_arrival_frame(self):
        link = {"mode": "bridge", "hold": 39, "a": self.side, "b": dict(self.side, file="b.mp4")}
        graph = render_graph(new_project("x"), "x", clip(link=link, seconds=3), "t1", "draft", 3)
        length = graph["10"]["inputs"]["length"]
        self.assertEqual(graph["10"]["inputs"]["mid_frames"], str(length - 39))
        self.assertEqual(graph["10"]["inputs"]["mid_images.mid_image_0"], ["8", 0])
        self.assertEqual(graph["8"]["inputs"]["image"], ["7", 0])


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.project = new_project("x")
        self.project["clips"] = [clip(id="a", takes=[{"id": "t1", "quality": "draft"}]), clip(id="b", takes=[{"id": "t1", "quality": "draft"}])]

    def filter_of(self, args):
        return args[args.index("-filter_complex") + 1]

    def test_clips_join_in_timeline_order_not_list_order(self):
        self.project["timeline"] = [
            {"clip": "b", "start": 100, "in": 0, "out": 50},
            {"clip": "a", "start": 0, "in": 10, "out": 110},
        ]
        args = export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4")
        self.assertLess(args.index("a.mp4"), args.index("b.mp4"))
        # A smaller, lighter export: half the picture, compressed harder.
        full = re.search(r"crop=(\d+):(\d+)", self.filter_of(args))
        small = export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4", scale=0.5, quality="small")
        self.assertEqual((args[args.index("-crf") + 1], small[small.index("-crf") + 1]), ("16", "23"))
        self.assertIn("crop=%s:%s" % (int(full.group(1)) // 2, int(full.group(2)) // 2), self.filter_of(small))
        for bad in ({"scale": 0.3}, {"quality": "tiny"}):
            with self.assertRaises(ValueError):
                export_command(self.project, {"a": "a.mp4"}, "o.mp4", **bad)
        self.assertIn("trim=start_frame=10:end_frame=110", self.filter_of(args))
        self.assertIn("concat=n=2:v=1:a=1", self.filter_of(args))
        self.assertEqual(args[args.index("-map") + 1], "[k0v]")

    def test_extra_sounds_are_mixed_under_the_cut(self):
        self.project["timeline"] = [{"clip": "a", "start": 0, "in": 0, "out": 96}]
        music = add_sound(self.project, {"file": "m.mp3", "subfolder": "h3take_projects/x/assets"}, 30.0,
                          {"start": 24, "offset": 2.0, "frames": 48, "gain": 0.5})
        late = add_sound(self.project, {"file": "late.wav"}, 5.0, {"start": 200})
        muted = add_sound(self.project, {"file": "muted.wav"}, 5.0, {"gain": 0})
        args = export_command(self.project, {"a": "a.mp4"}, "o.mp4",
                              sound_paths={music["id"]: "m.mp3", late["id"]: "late.wav", muted["id"]: "muted.wav"})
        text = self.filter_of(args)
        # The second input, from two seconds into the file for two seconds, half as loud, one second into the cut.
        self.assertIn("[1:a]atrim=start=2.00000000:end=4.00000000,asetpts=PTS-STARTPTS,volume=0.500,", text)
        self.assertIn("adelay=1000:all=1[s1]", text)
        self.assertIn("[a0]asetnsamples=n=1024:p=0[cut_audio]", text)
        self.assertIn("[cut_audio][s1]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]", text)
        self.assertEqual([args[i + 1] for i, a in enumerate(args) if a == "-map"], ["[v0]", "[mix]"])
        # One that starts after the cut ends, or is silenced, is left out. So is one with no file.
        self.assertNotIn("late.wav", args)
        self.assertNotIn("muted.wav", args)
        self.assertNotIn("amix", self.filter_of(export_command(self.project, {"a": "a.mp4"}, "o.mp4")))

    def test_a_gap_becomes_black_and_silence(self):
        self.project["timeline"] = [{"clip": "a", "start": 24, "in": 0, "out": 24}]
        text = self.filter_of(export_command(self.project, {"a": "a.mp4"}, "o.mp4"))
        self.assertIn("color=c=black", text)
        self.assertIn("anullsrc", text)
        self.assertIn("concat=n=2", text)

    def test_unrendered_clips_are_skipped(self):
        self.project["timeline"] = [{"clip": "a", "start": 0, "in": 0, "out": 24}, {"clip": "b", "start": 24, "in": 0, "out": 24}]
        args = export_command(self.project, {"a": "a.mp4"}, "o.mp4")
        self.assertNotIn("b.mp4", args)

    def test_speed_changes_timing_on_the_timeline_only(self):
        self.assertEqual(item_length({"in": 0, "out": 100, "speed": 2}), 50)
        self.assertEqual(item_length({"in": 0, "out": 100}), 100)
        self.project["timeline"] = [{"clip": "a", "start": 0, "in": 10, "out": 110, "speed": 2}]
        text = self.filter_of(export_command(self.project, {"a": "a.mp4"}, "o.mp4"))
        self.assertIn("trim=start_frame=10:end_frame=110,setpts=(PTS-STARTPTS)/2.00000", text)
        self.assertIn("atempo=2", text.replace("atempo=2.00000", "atempo=2"))

    def test_bad_speeds_are_refused_instead_of_looping(self):
        for bad in (0, -1, float("inf"), float("-inf"), float("nan"), 5, 0.1, "fast"):
            with self.assertRaises(ValueError):
                tempo_chain(bad)
            with self.assertRaises(ValueError):
                item_length({"in": 0, "out": 10, "speed": bad})
        self.project["timeline"] = [{"clip": "a", "start": 0, "in": 0, "out": 48, "speed": -2}]
        with self.assertRaises(ValueError):
            export_command(self.project, {"a": "a.mp4"}, "o.mp4")

    def test_a_clips_volume_is_applied_to_its_own_sound_in_the_export(self):
        self.project["timeline"] = [{"clip": "a", "start": 0, "in": 0, "out": 48, "gain": 0.5},
                                    {"clip": "b", "start": 48, "in": 0, "out": 48}]
        text = self.filter_of(export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4"))
        self.assertEqual(text.count("volume="), 1)
        self.assertIn("[0:a]atrim=start=0.00000:end=2.00000,asetpts=PTS-STARTPTS,volume=0.500,", text)
        self.project["timeline"][0]["gain"] = 1
        self.assertNotIn("volume=", self.filter_of(export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4")))

    def test_a_volume_out_of_range_is_refused(self):
        for bad in (-0.1, 2.5, float("nan"), "loud", True):
            self.project["timeline"] = [{"clip": "a", "start": 0, "in": 0, "out": 48, "gain": bad}]
            with self.assertRaises(ValueError, msg=bad):
                export_command(self.project, {"a": "a.mp4"}, "o.mp4")

    def test_large_speed_changes_chain_atempo(self):
        self.assertEqual(tempo_chain(1), "")
        self.assertEqual(tempo_chain(4), "atempo=2.0,atempo=2.00000")
        self.assertEqual(tempo_chain(0.25), "atempo=0.5,atempo=0.50000")

    def test_a_transition_crossfades_the_overlap(self):
        self.project["timeline"] = [
            {"clip": "a", "start": 0, "in": 0, "out": 48},
            {"clip": "b", "start": 36, "in": 0, "out": 48, "transition": {"type": "black", "frames": 12}},
        ]
        args = export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4")
        text = self.filter_of(args)
        self.assertIn("xfade=transition=fadeblack:duration=0.50000:offset=1.50000", text)
        self.assertIn("acrossfade=d=0.50000", text)
        self.assertNotIn("concat", text)

    def test_the_cut_takes_the_size_of_its_largest_picture(self):
        self.project["timeline"] = [{"clip": "a", "start": 0, "in": 0, "out": 24}, {"clip": "b", "start": 24, "in": 0, "out": 24}]
        text = self.filter_of(export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4"))
        self.assertIn("scale=640:352:", text)
        self.project["clips"][1]["takes"] = [{"id": "t2", "quality": "final", "upscale": 2}]
        text = self.filter_of(export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4"))
        self.assertIn("scale=2688:1536:", text)

    def test_a_recorded_size_must_be_two_numbers_in_range(self):
        self.project["timeline"] = [{"clip": "b", "start": 0, "in": 0, "out": 24}]
        for size in (["1920:1080,drawtext=x", 1080], [1920], [100000, 1080], "1920x1080"):
            self.project["clips"][1]["takes"] = [{"id": "t2", "quality": "final", "size": size}]
            with self.assertRaises(ValueError):
                export_command(self.project, {"b": "b.mp4"}, "o.mp4")

    def test_a_refined_final_sets_the_cut_to_its_size(self):
        self.project["timeline"] = [{"clip": "a", "start": 0, "in": 0, "out": 24}, {"clip": "b", "start": 24, "in": 0, "out": 24}]
        self.project["clips"][1]["takes"] = [{"id": "t2", "quality": "final", "size": [1920, 1088]}]
        text = self.filter_of(export_command(self.project, {"a": "a.mp4", "b": "b.mp4"}, "o.mp4"))
        self.assertIn("scale=1920:1088:", text)

    def test_a_plan_says_what_an_export_will_hold(self):
        project = new_project("x")
        project["clips"] = [
            {"id": "a", "name": "A", "takes": [{"id": "t", "quality": "final", "size": [1920, 1088], "frames": 100}], "active": "t"},
            {"id": "b", "name": "B", "takes": [{"id": "u", "quality": "draft", "size": [640, 352], "frames": 50}], "active": "u"},
            {"id": "c", "name": "C", "takes": [], "active": None},
        ]
        project["timeline"] = [{"id": "1", "clip": "a", "start": 0, "in": 0, "out": 100},
                               {"id": "2", "clip": "b", "start": 120, "in": 0, "out": 50},
                               {"id": "3", "clip": "c", "start": 170, "in": 0, "out": 24}]
        plan = export_plan(project)
        self.assertEqual((plan["width"], plan["height"], plan["frames"]), (1920, 1088, 194))
        self.assertEqual((plan["clips"], plan["drafts"], plan["missing"], plan["gaps"]), (2, 1, 1, 1))
        self.assertEqual((export_plan(project, 0.5)["width"], export_plan(project, 0.5)["height"]), (960, 544))

    def test_nothing_to_export_says_so(self):
        with self.assertRaises(ValueError):
            export_command(self.project, {}, "o.mp4")


class MotionTransferIntegrationTest(unittest.TestCase):
    REPLACE_FILES = HYPERFLOW | FINALS | {
        "sam3-nodes",
        "motion-checkpoints:" + project_module.MOTION_SAM3,
        project_module.MOTION_SWAP_LORA,
        project_module.RELAYVSR_MODEL,
        project_module.RELAYVSR_VAE,
    }
    POSE_FILES = REPLACE_FILES | BASE_TURBO | {
        "motion-nodes",
        project_module.MOTION_DETECTOR,
        "motion-checkpoints:" + project_module.MOTION_POSE,
        "motion-control:" + project_module.MOTION_CONTROL_V2,
    }

    def _project_with_footage(self, frames=230, fmt="9:16"):
        project = new_project("Dance")
        set_project(project, {"format": fmt})
        src_take = {"id": "f1", "file": "eira3.mp4", "subfolder": "h3take_projects/dance/clips",
                    "frames": frames, "quality": "footage", "size": [544, 960]}
        src, item = project_module.add_footage(project, "eira3", src_take)
        # Second clip after footage to confirm placement shifts later items cleanly
        after, after_item = add_clip(project, {"action": "Closing shot."})
        return project, src, item, after_item

    def test_add_motion_transfer_creates_normal_clip_after_source_with_cast_or_image(self):
        project, src, src_item, after_item = self._project_with_footage(230)
        names = {}
        apply_op(project, {"op": "add_cast", "as": "hero", "fields": {
            "name": "Rin", "file": "rin.png", "subfolder": "h3take_projects/dance/assets",
        }}, names)
        res = apply_op(project, {
            "op": "add_motion_transfer", "as": "mt", "clip": src["id"], "item": src_item["id"],
            "in": 0, "out": 230, "motion": {"cast": "$hero", "mode": "replace", "style": "preserve"},
        }, names)
        mc = project_module.find_clip(project, res["clip"])
        mi = next(i for i in project["timeline"] if i["id"] == res["item"])
        self.assertNotEqual(mc.get("kind"), "footage")
        self.assertEqual(mc["cast"], [names["hero"]["cast"]])
        self.assertEqual(mc["motion"]["character"]["file"], "rin.png")
        self.assertEqual(project_module.planned_frames(mc), 230)
        # Placed right after source clip, shifting the following clip down
        self.assertEqual(mi["start"], 230)
        self.assertEqual((mi["in"], mi["out"]), (0, 230))
        self.assertEqual(after_item["start"], 460)
        self.assertIn("motion", describe(project)["clips"][-1])

        # One-off image character works too
        c2, _ = project_module.add_motion_clip(
            project, src["id"], first=10, last=130,
            motion={"character": {"file": "alt.png", "subfolder": "s"}, "mode": "replace"},
            place=False,
        )
        self.assertEqual(project_module.planned_frames(c2), 120)
        self.assertNotIn("cast", c2)

    def test_motion_range_accepts_2_to_30_seconds_and_rejects_outside(self):
        project, src, _, _ = self._project_with_footage(800)
        # 2s (48f) and 30s (720f) succeed
        c_min, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=48, motion={"character": {"file": "a.png"}}, place=False)
        c_max, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=720, motion={"character": {"file": "a.png"}}, place=False)
        self.assertEqual((project_module.planned_frames(c_min), project_module.planned_frames(c_max)), (48, 720))
        for bad_range in ((0, 47), (0, 721), (10, 10), (0, 801)):
            with self.subTest(bad_range=bad_range), self.assertRaises(ValueError):
                project_module.add_motion_clip(
                    project, src["id"], first=bad_range[0], last=bad_range[1],
                    motion={"character": {"file": "a.png"}}, place=False,
                )

    def test_single_window_replace_graph_suppresses_realism_and_guards_cast_pictures(self):
        project, src, _, _ = self._project_with_footage(120)
        hero = add_cast(project, {"name": "Rin", "file": "rin.png", "subfolder": "a"})
        mc, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=120,
            motion={"cast": hero["id"], "mode": "replace", "style": "preserve"},
        )
        # Stylized replace final: Realism Slider ("95") is suppressed, cast_pictures ("50") not duplicated
        job, graph = plan_render(project, "dance", mc["id"], "final", seed=7, available=self.REPLACE_FILES)
        self.assertEqual(graph["238"]["class_type"], "CheckpointLoaderSimple")
        self.assertEqual(graph["239"]["class_type"], "H3IsolateCharacter")
        self.assertEqual(graph["240"]["class_type"], "H3TrackSubjectMask")
        self.assertEqual(graph["230"]["class_type"], "H3Lora")
        self.assertEqual(graph["230"]["inputs"]["strength"], 0.5)
        self.assertEqual(graph["245"]["class_type"], "H3ApplyEditMask")
        self.assertEqual(graph["246"]["class_type"], "H3ApplyEditMask")  # refine mask
        self.assertEqual(graph["250"]["class_type"], "H3CompositeSourcePlate")
        self.assertEqual(graph["10"]["inputs"]["ref_images.ref_image_0"], ["239", 0])
        self.assertNotIn("50", graph)
        self.assertNotIn("95", graph)
        self.assertEqual(job["motion_audio"], {
            "file": "eira3.mp4", "subfolder": "h3take_projects/dance/clips", "in": 0, "out": 120,
        })
        self.assertEqual(job["saved"]["motion"]["mode"], "replace")
        self.assertNotIn("sam3", job["saved"]["motion"])

        # Photoreal replace final keeps Realism Slider ("95") and defaults swap LoRA to 1.0
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "style": "photoreal", "plate": False}})
        _, photo_graph = plan_render(project, "dance", mc["id"], "final", seed=7, available=self.REPLACE_FILES)
        self.assertIn("95", photo_graph)
        self.assertEqual(photo_graph["230"]["inputs"]["strength"], 1.0)
        # plate=False skips H3CompositeSourcePlate ("250") while still locking refine latent via "246"
        self.assertNotIn("250", photo_graph)
        self.assertIn("246", photo_graph)

    def test_multi_window_relay_graph_for_230f_and_30s_clips(self):
        project, src, _, _ = self._project_with_footage(230)
        mc, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=230,
            motion={"character": {"file": "rin.png"}, "mode": "replace", "style": "preserve"},
        )
        job, graph = plan_render(project, "dance", mc["id"], "draft", seed=1, available=self.REPLACE_FILES)
        # Window 0 (124f) + Window 1 (141f, overlap 22f, pure-latent carry from "15")
        self.assertEqual(graph["10"]["inputs"]["length"], 124)
        self.assertEqual(graph["260"]["class_type"], "H3SliceBatch")
        self.assertEqual((graph["260"]["inputs"]["start"], graph["260"]["inputs"]["length"]), (0, 124))
        self.assertEqual(graph["320"]["class_type"], "H3SliceBatch")
        self.assertEqual((graph["320"]["inputs"]["start"], graph["320"]["inputs"]["length"]), (102, 141))
        self.assertEqual(graph["248"]["class_type"], "H3SwapGuard")
        self.assertEqual(graph["324"]["class_type"], "H3ApplyEditMask")
        self.assertEqual(graph["324"]["inputs"]["prev_latent"], ["248", 0])
        self.assertEqual(graph["324"]["inputs"]["overlap_frames"], 22)
        self.assertEqual(graph["329"]["class_type"], "RandomNoise")
        self.assertEqual(graph["329"]["inputs"]["noise_seed"], 2)
        self.assertEqual(graph["326"]["inputs"]["noise"], ["329", 0])
        self.assertEqual(graph["328"]["class_type"], "H3JoinWindow")
        self.assertEqual(graph["328"]["inputs"]["trim_to"], 230)
        # Zero-halo plate runs once on stitched full clip
        self.assertEqual(graph["250"]["inputs"]["generated"], ["328", 0])
        self.assertEqual(graph["18"]["inputs"]["images"], ["250", 0])
        self.assertNotIn("17", graph)
        self.assertNotIn("20", graph)
        self.assertEqual(job["motion_audio"]["out"], 230)

        # Multi-window choreography uses H3Take.carry + H3GatedSDPose + per-window ControlNet
        mc_pose, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=230,
            motion={"character": {"file": "rin.png"}, "mode": "choreography", "strength": 1.1},
        )
        _, pgraph = plan_render(project, "dance", mc_pose["id"], "draft", seed=2, available=self.POSE_FILES)
        self.assertEqual(pgraph["218"]["class_type"], "H3GatedSDPose")
        self.assertEqual(pgraph["221"]["class_type"], "MiniMaxH3FunControlNetApply")
        self.assertEqual(pgraph["322"]["class_type"], "MiniMaxH3FunControlNetApply")
        self.assertEqual(pgraph["323"]["inputs"]["carry"], ["15", 0])
        self.assertEqual(pgraph["323"]["inputs"]["hold_frames"], 22)
        self.assertEqual(pgraph["323"]["inputs"]["align"], "video")

        # Pose reinforcement on HyperFlow Flash uses H3FlashControlNetApply
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "strength": 0.75}})
        _, flash_pose = plan_render(project, "dance", mc["id"], "draft", seed=3, available=self.POSE_FILES)
        self.assertEqual(flash_pose["221"]["class_type"], "H3FlashControlNetApply")
        self.assertEqual(flash_pose["322"]["class_type"], "H3FlashControlNetApply")

    def test_sharp_replace_samples_at_medium_then_relayvsr_2x(self):
        project, src, _, _ = self._project_with_footage(230, fmt="9:16")
        set_project(project, {"sizes": {"final": "sharp"}})
        mc, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=230,
            motion={"character": {"file": "rin.png"}, "mode": "replace", "style": "preserve"},
        )
        job, graph = plan_render(project, "dance", mc["id"], "final", seed=4, available=self.REPLACE_FILES)
        # Samples at medium (544x960) then RelayVSR 2x to refine size (1088x1920)
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (544, 960))
        self.assertEqual(graph["33"]["inputs"]["images"], ["250", 0])
        self.assertEqual(graph["35"]["class_type"], "H3VSRDecode")
        self.assertEqual(graph["35"]["inputs"]["images"], ["250", 0])
        self.assertEqual((graph["35"]["inputs"]["width"], graph["35"]["inputs"]["height"]), (1088, 1920))
        self.assertNotIn("36", graph)
        self.assertEqual(job["size"], [1088, 1920])
        self.assertNotIn("80", graph)

        # Per-clip motion.sharp=True works even when project sizes.final is "full"
        set_project(project, {"sizes": {"final": "full"}})
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "sharp": True}})
        job2, graph2 = plan_render(project, "dance", mc["id"], "final", seed=5, available=self.REPLACE_FILES)
        self.assertEqual((graph2["10"]["inputs"]["width"], graph2["10"]["inputs"]["height"]), (544, 960))
        self.assertEqual(job2["size"], [1088, 1920])
        self.assertEqual(graph2["35"]["class_type"], "H3VSRDecode")
        self.assertEqual((graph2["35"]["inputs"]["width"], graph2["35"]["inputs"]["height"]), (1088, 1920))
        self.assertNotIn("36", graph2)
        self.assertNotIn("80", graph2)

    def test_auto_style_draft_floor_lookahead_and_swap_guard(self):
        # Source video has 342 frames; split is 88..137 (49f -> grid length 56f).
        project, src, _, _ = self._project_with_footage(342, fmt="9:16")
        mc, _ = project_module.add_motion_clip(
            project, src["id"], first=88, last=137,
            motion={"character": {"file": "photo.jpg"}, "mode": "replace"},
        )
        # Default style is auto -> resolves to photoreal (swap_lora 1.0) when detector says photoreal.
        self.assertEqual(mc["motion"]["style"], "auto")
        job, graph = plan_render(project, "dance", mc["id"], "draft", seed=11, available=self.REPLACE_FILES,
                                 detect_style=lambda asset: "photoreal")
        # Replace drafts floor at medium (544x960) and 6 steps on HyperFlow Flash.
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (544, 960))
        self.assertEqual(graph["12"]["inputs"]["steps"], 6)
        self.assertEqual(graph["230"]["inputs"]["strength"], 1.0)
        # Loads 56 real look-ahead frames (88..144) and aligns ref_video_0 via H3SliceBatch so
        # MiniMaxH3ReferenceToVideo never truncates <Video 1> down to 39 frames.
        self.assertEqual((graph["213"]["inputs"]["first"], graph["213"]["inputs"]["last"]), (88, 144))
        self.assertEqual(graph["260"]["class_type"], "H3SliceBatch")
        self.assertEqual((graph["260"]["inputs"]["start"], graph["260"]["inputs"]["length"]), (0, 56))
        self.assertEqual(graph["10"]["inputs"]["ref_videos.ref_video_0"], ["260", 0])
        self.assertEqual(graph["248"]["class_type"], "H3SwapGuard")
        self.assertEqual(graph["16"]["inputs"]["samples"], ["248", 0])
        # Final trim/audio still targets exact split 88..137.
        self.assertEqual((job["motion_audio"]["in"], job["motion_audio"]["out"]), (88, 137))

        # Auto style switches to preserve (swap_lora 0.5, no Realism Slider) for cel-shaded anime.
        _, anime_graph = plan_render(project, "dance", mc["id"], "final", seed=11, available=self.REPLACE_FILES,
                                     detect_style=lambda asset: "preserve")
        self.assertEqual(anime_graph["230"]["inputs"]["strength"], 0.5)
        self.assertNotIn("95", anime_graph)
        self.assertEqual(anime_graph["82"]["inputs"]["samples"], ["248", 0])
        self.assertEqual(anime_graph["246"]["inputs"]["source_video"], ["260", 0])

        # Split at the very end of the source (293..342) clamps load_last to 342 and still pads via 260.
        tail_mc, _ = project_module.add_motion_clip(
            project, src["id"], first=293, last=342,
            motion={"character": {"file": "photo.jpg"}, "mode": "replace"},
        )
        _, tail_graph = plan_render(project, "dance", tail_mc["id"], "draft", seed=12, available=self.REPLACE_FILES)
        self.assertEqual((tail_graph["213"]["inputs"]["first"], tail_graph["213"]["inputs"]["last"]), (293, 342))
        self.assertEqual(tail_graph["260"]["inputs"]["length"], 56)

    def test_cached_segmentation_and_pose_elide_heavy_model_loaders(self):
        project, src, _, _ = self._project_with_footage(230)
        mc, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=120,
            motion={"character": {"file": "photo.jpg"}, "mode": "replace", "plate": False, "strength": 0.75},
        )
        # Cache miss wires SAM3 (238), RT-DETR (215/216), and SDPose (217), plus source_file for saving.
        _, miss = plan_render(project, "dance", mc["id"], "draft", seed=1, available=self.POSE_FILES,
                              check_cache=lambda src_info, ch, m: {"mask": False, "pose": False, "cutout": False})
        for key in ("238", "215", "216", "217"):
            self.assertIn(key, miss)
        self.assertEqual(miss["240"]["inputs"]["source_file"], "h3take_projects/dance/clips/eira3.mp4")
        self.assertEqual(miss["218"]["inputs"]["source_file"], "h3take_projects/dance/clips/eira3.mp4")
        self.assertEqual(miss["239"]["inputs"]["character_file"], "photo.jpg")

        # Full cache hit with plate=False elides SAM3 (238) and RT-DETR/SDPose (215/216/217) completely!
        _, hit = plan_render(project, "dance", mc["id"], "draft", seed=1, available=self.POSE_FILES,
                             check_cache=lambda src_info, ch, m: {"mask": True, "pose": True, "cutout": True})
        for key in ("238", "215", "216", "217"):
            self.assertNotIn(key, hit)
        self.assertIn("240", hit)
        self.assertIn("218", hit)
        self.assertIn("239", hit)
        self.assertNotIn("sam_model", hit["240"]["inputs"])
        self.assertNotIn("model", hit["218"]["inputs"])
        self.assertNotIn("bboxes", hit["218"]["inputs"])

        # With plate=True, SAM3 (238) stays for M_gen on the newly generated clip, while RT-DETR/SDPose are still elided.
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "plate": True}})
        _, plate_hit = plan_render(project, "dance", mc["id"], "draft", seed=1, available=self.POSE_FILES,
                                   check_cache=lambda src_info, ch, m: {"mask": True, "pose": True, "cutout": True})
        self.assertIn("238", plate_hit)
        for key in ("215", "216", "217"):
            self.assertNotIn(key, plate_hit)

    def test_motion_setup_files_and_status_are_pinned_and_grouped(self):
        from h3_editor import fetch

        for entry in project_module.MOTION_SETUP_FILES:
            url = project_module.setup_url(entry)
            self.assertTrue(fetch.allowed(url), url)
            self.assertRegex(url, r"^https://huggingface\.co/[\w.-]+/[\w.-]+/resolve/[0-9a-f]{40}/")
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(entry["bytes"], 0)
            self.assertEqual(entry["needs"][0].rsplit("/", 1)[-1], entry["path"].rsplit("/", 1)[-1])

        empty = project_module.motion_setup_status(set())
        self.assertFalse(empty["ready"])
        self.assertAlmostEqual(empty["groups"]["replace"]["bytes"] / 1e9, 1.90, delta=0.05)
        self.assertAlmostEqual(empty["groups"]["pose"]["bytes"] / 1e9, 6.57, delta=0.05)
        self.assertAlmostEqual(empty["groups"]["sharp"]["bytes"] / 1e9, 5.29, delta=0.05)
        self.assertEqual(project_module.motion_status(set())["default_mode"], "replace")

        only_replace = project_module.motion_setup_status(self.REPLACE_FILES, ["replace"])
        self.assertTrue(only_replace["ready"])
        self.assertEqual(only_replace["missing"], [])
        self.assertEqual(only_replace["bytes"], 0)

        # Subfolder paths (e.g. relayvsr/relayvsr_x2_lightx2v_int8_convrot.safetensors) must count as installed
        sharp_subfolder = {
            "relayvsr/" + project_module.RELAYVSR_MODEL,
            "relayvsr\\" + project_module.RELAYVSR_VAE,
        }
        sharp_status = project_module.motion_setup_status(sharp_subfolder, ["sharp"])
        self.assertTrue(sharp_status["groups"]["sharp"]["installed"])
        self.assertEqual(sharp_status["missing"], [])
        self.assertEqual(sharp_status["bytes"], 0)

        # Keep in Clips (place=False) must NOT touch the timeline
        proj2 = project_module.new_project("SplitTest")
        proj2["clips"] = [{
            "id": "src", "kind": "footage", "name": "dance", "action": "",
            "seconds": 10.0, "takes": [{"id": "t0", "file": "dance.mp4", "subfolder": "s", "frames": 240}], "active": "t0",
        }]
        proj2["timeline"] = [
            {"id": "i1", "clip": "src", "start": 0, "in": 0, "out": 60},
            {"id": "i2", "clip": "src", "start": 60, "in": 60, "out": 120},
            {"id": "i3", "clip": "src", "start": 120, "in": 120, "out": 240},
        ]
        res_clips = project_module.apply_op(proj2, {
            "op": "add_motion_transfer", "clip": "src", "take": "t0", "in": 60, "out": 120,
            "item": "i2", "place": False, "replace_item": False,
            "motion": {"character": {"file": "a.png", "subfolder": "s"}, "mode": "replace"},
        }, {})
        self.assertIsNone(res_clips["item"])
        self.assertEqual([i["id"] for i in proj2["timeline"]], ["i1", "i2", "i3"])
        self.assertEqual([i["clip"] for i in proj2["timeline"]], ["src", "src", "src"])
        self.assertEqual([i["start"] for i in proj2["timeline"]], [0, 60, 120])

        # Replace selected split item in place (replace_item=True) swaps only i2 with zero ripple
        res_rep = project_module.apply_op(proj2, {
            "op": "add_motion_transfer", "clip": "src", "take": "t0", "in": 60, "out": 120,
            "item": "i2", "place": True, "replace_item": True,
            "motion": {"character": {"file": "a.png", "subfolder": "s"}, "mode": "replace"},
        }, {})
        self.assertEqual(res_rep["item"], "i2")
        self.assertEqual([i["id"] for i in proj2["timeline"]], ["i1", "i2", "i3"])
        self.assertEqual([i["clip"] for i in proj2["timeline"]], ["src", res_rep["clip"], "src"])
        self.assertEqual([i["start"] for i in proj2["timeline"]], [0, 60, 120])
        self.assertEqual((proj2["timeline"][1]["in"], proj2["timeline"][1]["out"]), (0, 60))

        with self.assertRaises(ValueError):
            project_module.motion_setup_status(set(), ["unknown_group"])

    def test_realism_presets_f1_f1fast_and_f2_graph_wiring(self):
        files = self.REPLACE_FILES | {"h3-image-sampler"}
        project, src, _, _ = self._project_with_footage(73)
        project["format"] = "9:16"
        project["cast"] = [{
            "id": "p1", "name": "Astrid",
            "file": "astrid_front.png", "subfolder": "h3take_projects/dance/assets",
            "pictures": [{"file": "astrid_34.png", "subfolder": "h3take_projects/dance/assets"}],
        }]

        # F1-Fast (realism_fast): 768x1344 Pass-1 H3ImageSampler + sigma-split swap_lora (0.85, 1.0->0.45)
        # + Realism-V2 capped 0.55 (start_sigma=0.85) + 2nd cast portrait (270) + clean Pass-2 1088x1920 Refine (231, 86, 0.50/0.20/0.0)
        mc, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=73,
            motion={"character": {"file": "astrid_front.png", "subfolder": "h3take_projects/dance/assets"},
                    "cast": "p1", "mode": "replace", "preset": "realism_fast", "style": "photoreal"},
        )
        job, graph = plan_render(project, "dance", mc["id"], "final", seed=42, available=files)
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (768, 1344))
        self.assertEqual(graph["11"]["class_type"], "H3ImageSampler")
        self.assertEqual(graph["11"]["inputs"], {"texture_from": 0.55, "eta": 0.50, "detail": 0.07})
        self.assertEqual(graph["230"]["inputs"]["strength"], 0.85)
        self.assertEqual(graph["230"]["inputs"]["start_sigma"], 1.0)
        self.assertEqual(graph["230"]["inputs"]["end_sigma"], 0.45)
        self.assertEqual(graph["95"]["inputs"]["strength"], 0.55)
        self.assertEqual(graph["95"]["inputs"]["start_sigma"], 0.85)
        self.assertEqual(graph["270"]["class_type"], "H3LoadStill")
        self.assertEqual(graph["10"]["inputs"]["ref_images.ref_image_1"], ["270", 0])
        self.assertIn("<Picture 1> and <Picture 2>", graph["10"]["inputs"]["prompt"])
        # Pass-2 1088x1920 Refine: ZERO swap_lora (reads clean 231), H3ImageSampler (86), 2-step sigmas, SwapGuard -> 82, edit mask 246
        self.assertEqual((graph["80"]["inputs"]["width"], graph["80"]["inputs"]["height"]), (1088, 1920))
        self.assertEqual(graph["231"]["class_type"], "MiniMaxH3SigmaShift")
        self.assertEqual(graph["88"]["inputs"]["model"], ["231", 0])
        self.assertEqual(graph["86"]["class_type"], "H3ImageSampler")
        self.assertEqual(graph["87"]["inputs"]["sigmas"], "0.50, 0.20, 0.0")
        self.assertEqual(graph["82"]["inputs"]["samples"], ["248", 0])
        self.assertEqual(graph["83"]["inputs"]["take"], ["246", 0])
        self.assertEqual(graph["250"]["class_type"], "H3CompositeSourcePlate")
        self.assertEqual(job["size"], [1088, 1920])
        self.assertEqual(job["models"]["sampler"], "H3ImageSampler")

        # F1 Max (realism): 3-step refine sigmas 0.675, 0.385, 0.159, 0.0
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "preset": "realism"}})
        _, f1_graph = plan_render(project, "dance", mc["id"], "final", seed=42, available=files)
        self.assertEqual(f1_graph["87"]["inputs"]["sigmas"], "0.675, 0.385, 0.159, 0.0")
        self.assertEqual(f1_graph["86"]["inputs"], {"texture_from": 0.70, "eta": 0.50, "detail": 0.07})

        # Fallback when h3-image-sampler node is not installed: uses KSamplerSelect(euler) cleanly
        _, fallback_graph = plan_render(project, "dance", mc["id"], "final", seed=42, available=self.REPLACE_FILES)
        self.assertEqual(fallback_graph["11"]["class_type"], "KSamplerSelect")
        self.assertNotIn("86", fallback_graph)

        # F2 (fast_sharp): 768x1344 Pass-1 + RelayVSR 2x (detail=0.85) FIRST, then lossless 1080p plate ("250") AFTER ("35")
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "preset": "fast_sharp", "sharp": True}})
        f2_job, f2_graph = plan_render(project, "dance", mc["id"], "final", seed=42, available=files)
        self.assertEqual((f2_graph["10"]["inputs"]["width"], f2_graph["10"]["inputs"]["height"]), (768, 1344))
        self.assertNotIn("90", f2_graph)
        self.assertEqual(f2_graph["35"]["class_type"], "H3VSRDecode")
        self.assertEqual(f2_graph["35"]["inputs"]["detail"], 0.85)
        self.assertEqual((f2_graph["35"]["inputs"]["width"], f2_graph["35"]["inputs"]["height"]), (1088, 1920))
        self.assertEqual(f2_job["detail"], 0.85)
        self.assertEqual(f2_graph["250"]["inputs"]["generated"], ["35", 0])
        self.assertEqual(f2_graph["18"]["inputs"]["images"], ["250", 0])
        self.assertNotIn("36", f2_graph)

    def test_rescene_m5_m7_and_multi_window_double_latent_carry(self):
        # M5 pure motion transfer requires ZERO optional SAM3 or pose packs — works with HyperFlow + finals alone!
        minimal_files = HYPERFLOW | FINALS | {"h3-image-sampler"}
        status = project_module.motion_status(minimal_files)
        self.assertTrue(status["rescene"])
        self.assertEqual(status["default_mode"], "rescene")

        project, src, _, _ = self._project_with_footage(342)
        project["format"] = "9:16"
        mc, _ = project_module.add_motion_clip(
            project, src["id"], first=0, last=73,
            motion={"character": {"file": "astrid_terrace.png"}, "mode": "rescene",
                    "preset": "realism_fast", "style": "photoreal"},
            action="Wearing a white linen sundress on a sunlit stone terrace.",
        )
        # Single-window M5: unmasked RGB <Video 1>, NO SAM3/mask/SwapGuard/plate/swap_lora, isolate=False, Pass-2 drops ref_video_0
        job, g_m5 = plan_render(project, "dance", mc["id"], "final", seed=7, available=minimal_files)
        self.assertEqual(job["size"], [1088, 1920])
        self.assertEqual(g_m5["10"]["inputs"]["ref_videos.ref_video_0"], ["260", 0])
        self.assertNotIn("mask", g_m5["260"]["inputs"])
        for forbidden in ("230", "238", "239", "240", "245", "246", "248", "250", "221"):
            self.assertNotIn(forbidden, g_m5)
        self.assertNotIn("ref_videos.ref_video_0", g_m5["80"]["inputs"])
        self.assertIn("white linen sundress", g_m5["80"]["inputs"]["prompt"])

        # M7 (rescene + strength=0.75): SDPose(draw_face=True) + Fun ControlNet 2.0 (end_percent=0.80) on Pass-1 ONLY; ZERO ControlNet on Pass-2!
        pose_files = self.POSE_FILES | {"h3-image-sampler"}
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "strength": 0.75}})
        _, g_m7 = plan_render(project, "dance", mc["id"], "final", seed=7, available=pose_files)
        self.assertEqual(g_m7["219"]["inputs"]["draw_face"], True)
        self.assertEqual(g_m7["221"]["inputs"]["strength"], 0.75)
        self.assertEqual(g_m7["221"]["inputs"]["end_percent"], 0.80)
        self.assertEqual(g_m7["9"]["inputs"]["model"], ["221", 0])
        self.assertEqual(g_m7["88"]["inputs"]["model"], ["5", 0])  # Clean pre-ControlNet model on Pass-2!

        # Multi-window double latent carry on full 342f (14.25s) clip: 4 windows (107f, 22f overlap, stride 85)
        update_clip(project, mc["id"], {
            "motion": {**mc["motion"], "strength": 0.0, "source": {**mc["motion"]["source"], "in": 0, "out": 342}},
        })
        long_job, g_long = plan_render(project, "dance", mc["id"], "final", seed=7, available=minimal_files)
        self.assertEqual(long_job["size"], [1088, 1920])
        self.assertEqual(g_long["10"]["inputs"]["length"], 107)

        # motion.quality persists "draft" alongside a realism preset, omits "final", and rejects unknown values
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "quality": "draft"}})
        self.assertEqual(mc["motion"]["quality"], "draft")
        self.assertEqual(mc["motion"]["preset"], "realism_fast")
        draft_job, g_draft = plan_render(project, "dance", mc["id"], "draft", seed=7, available=minimal_files)
        self.assertEqual(draft_job["quality"], "draft")
        self.assertEqual(g_draft["10"]["inputs"]["length"], 124)  # Draft uses 124f windows, not 107f 1088p refine
        update_clip(project, mc["id"], {"motion": {**mc["motion"], "quality": "final"}})
        self.assertNotIn("quality", mc["motion"])
        with self.assertRaises(ValueError):
            update_clip(project, mc["id"], {"motion": {**mc["motion"], "quality": "bogus"}})
        # Window 0 Pass-2 ("80".."91") + Windows 1..3 Pass-1 (340/380/420) & Pass-2 (360/400/440)
        for base in (340, 380, 420):
            self.assertEqual(g_long[str(base + 3)]["inputs"]["hold_frames"], 22)
            self.assertEqual(g_long[str(base + 20)]["inputs"]["hold_frames"], 22)
            self.assertEqual(g_long[str(base + 23)]["class_type"], "H3RefineLatent")
            self.assertEqual(g_long[str(base + 27)]["class_type"], "H3JoinWindow")
            self.assertEqual(g_long[str(base + 27)]["inputs"]["blend_frames"], 6)
        # Window 1 Pass-2 carries Window 0 Pass-2 ("90"); Window 2 carries Window 1 Pass-2 ("365"); Window 3 trims to 342
        self.assertEqual(g_long["360"]["inputs"]["carry"], ["90", 0])
        self.assertEqual(g_long["400"]["inputs"]["carry"], ["365", 0])
        self.assertEqual(g_long["447"]["inputs"]["trim_to"], 342)
        self.assertEqual(g_long["18"]["inputs"]["images"], ["447", 0])


if __name__ == "__main__":
    unittest.main()
