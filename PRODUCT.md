# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

The project site is one hand-written static page with its CSS in `docs/`, no build step, published by GitHub Pages from the `docs/` folder on `main` (the user's choice). The product itself is a ComfyUI custom node pack (Python) with a browser editor in `editor/` (plain HTML, CSS and JS).

## Users

- **ComfyUI users** who already run ComfyUI on their own GPU and want to make short videos with MiniMax H3: ads, teasers, explainers, scenes. They know ComfyUI's model folders and custom nodes and are used to node graphs.
- **Agent builders** (confirmed second audience): people who want an AI agent to make the video. They drive the editor over HTTP and teach the workflow with the `h3-editor` agent skill shipped in the repo.

## Product Purpose

H3 Editor is a timeline video editor for MiniMax H3 that runs inside ComfyUI. You write shots instead of wiring graphs; the editor builds the ComfyUI graph, renders each shot on your own GPU, and lets you cut picture and sound together and export one video. Success is a finished, coherent short video made without leaving ComfyUI.

## Positioning

A shot-based editing timeline built on H3's own picture-and-sound generation, inside the user's ComfyUI: clips are generated from text, cast pictures and voices, and new clips carry on from the real frames and sound of the clips they join (extend, bridge, merge), so cuts do not show. Everything it does is also an HTTP call, with an agent skill that teaches the whole workflow. It needs no other custom node pack.

## Operating Context

- Opened from the ComfyUI sidebar (the page is served at `/h3take/editor`). Projects live in ComfyUI's output folder under `h3take_projects/<project>`.
- Workflow: write a clip, render a draft (small and quick), iterate takes, extend or bridge, render finals for keepers, export.
- Requires about 54 GB of model files (text encoder, video and audio VAE, HyperFlow H3 Flash ref2va and fl2va INT8); optional latent upscaler, Realism Slider LoRA and taeh3 live preview.
- So far tested on one 96 GB GPU only.

## Capabilities and Constraints

- Write shots, not graphs; live moving preview with sound while sampling.
- Cast: pictures and voices, @Name in a shot; narrator as a voice only.
- Join shots: extend forward or back, bridge two clips, merge a join (39 real frames held).
- Edit: trim, split, move, speed, transitions, takes, bins, own footage and pictures, export.
- Drafts small and fast; finals refined at up to 1920 pixels with a realism LoRA.
- Picture to a recorded track.
- HTTP API for every action; `skills/h3-editor` agent skill.
- Formats 16:9, 9:16, 1:1. Checkpoint profiles (HyperFlow default, H3 Turbo, H3, Singularity, DaSiWa).
- Name: H3 Editor. The shot node keeps the name H3 Take; internal ids (`/h3take` routes) are unchanged.
- License GPL-3.0. Repository: github.com/igorls/comfyui-h3-editor (public).
- Published on the Comfy Registry as `h3-editor` under the `igorls` publisher on 2026-11-15; its first versions (0.9.0, 0.9.1) were still pending the registry's review that day.

## Brand Commitments

- The name is H3 Editor, written that way.
- The README voice: plain, direct, second person, short sentences, no hype.
- The project site follows the category standard at the craft of Runway and Raycast: real renders and the real editor carry the page, with no film-prop metaphors (test cards, scripts, darkrooms, contact sheets). The user's choice of 2026-11-15, after rejecting two hands of metaphor directions.

## Evidence on Hand

- `docs/images/editor.jpg`: 2x screenshot of H3 Editor 0.9.1 with the kitchen scene (The pass project), the Face clip selected; captured 2026-11-15. Other UI captures in `docs/images` (Generate menu, Checks list, Write shots dialog).
- The realism showcase: five 1080p HyperFlow H3 Flash renders with the Realism Slider V2 and their exact prompts (`motion/realism-v2-showcase-2/CAPTIONS.md`), web copies in `docs/media/realism`.
- The Skill_trial café teaser itself (three clips, about 9 s, with a narrator), exported from the editor.
- README.md, docs/models.md, docs/nodes.md, skills/h3-editor/SKILL.md and its references/api.md.
- None of these exist and must not be invented: user counts, testimonials, benchmarks against other tools, render-time claims for hardware other than the one tested GPU, pricing.

## Product Principles

- Show the work: real renders and the real interface, not claims.
- Your GPU, your ComfyUI: nothing leaves the user's machine and nothing else needs installing.
- Plain words: the reader is a practitioner, so give exact files, sizes and steps.
- Agents are first-class users, but humans come first on the page.
