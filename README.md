# H3 Editor

[![Release](https://img.shields.io/github/v/release/igorls/comfyui-h3-editor)](https://github.com/igorls/comfyui-h3-editor/releases)
[![Comfy Registry](https://img.shields.io/badge/Comfy_Registry-h3--editor-2563eb)](https://registry.comfy.org/publishers/igorls/nodes/h3-editor)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-%3E%3D0.43-16a34a)](https://github.com/comfyanonymous/ComfyUI)
[![License: GPL-3.0](https://img.shields.io/github/license/igorls/comfyui-h3-editor)](LICENSE)

**A timeline video editor for MiniMax H3, built right inside ComfyUI.**  
Write shots, render picture and synchronized sound on your own GPU, and cut them together — without wiring node graphs by hand.

**[Project site & demo](https://igorls.github.io/comfyui-h3-editor/)** · **[Editor guide](docs/editor-guide.md)** · **[Models & quality](docs/models.md)** · **[Changelog](CHANGELOG.md)** · **[Discussions](https://github.com/igorls/comfyui-h3-editor/discussions)**

![H3 Editor: the clips and cast, the viewer, a clip's shot in the panel on the right, and a four-shot cut with its sound on the timeline](docs/images/editor.jpg)

## What it does

### Direct & edit

- **Write shots, not graphs** — describe the scene and dialogue; preview live video and audio as it samples.
- **Full timeline** — trim, split, speed-ramp, crop/reframe, compare takes side by side, and export MP4 or Transparent WebM.
- **Seamless joins** — extend forward/back, bridge, or merge cuts carrying real frames and audio without clipped speech.
- **Draft to 1088p final** — iterate fast in Draft, Finish draft (or Finish all drafts) up to 1920px, and polish with Fix faces, Edit with prompt, or 2× upscaling.
- **Sound & QA** — mix music and narration with volume curves, catch jump cuts or drift with automatic Checks, and pin frame Notes.

### Cast & motion transfer

- **Consistent cast** — attach up to 8 reference pictures, a voice, or a RefMod per member and share them via the Cast catalog.
- **Automatic `@Name` linking** — type or paste `@Name` (or pick from autocomplete) to link visual cast and voices on the fly.
- **Motion transfer (up to 30 s)** — swap a performer in-scene, move their performance into a new scene, or drive pose choreography with Natural Skin (1088p) presets and exact source audio. ([Guide](docs/motion-transfer.md))

### Game sprites

- **Sprites workspace** — build 4- and 8-direction cycles with Close loop, BiRefNet cutouts, and live Walk preview.
- **Single-frame pose fixer (`F`)** — repair one bad pose via AI latent inpaint, 0-GPU alpha brush, or ±1f nudge without re-rendering.
- **Props & atlases** — generate 4+ MP P-H3-Image props/turnarounds and export Animwright PNG/WebP atlases. ([Guide](docs/sprites.md))

### Models, AI writer & agents

- **Flexible models** — 15 built-in H3 profiles (HyperFlow Flash, MiniMax H3, Turbo, Singularity v2/v3, PRISM/PRISM v3, Sulphur 3, TriPRISM, and more), Hybrid block swap, custom checkpoints, LoRAs, and model patches. ([Models](docs/models.md))
- **Vision AI writer** — draft or rewrite shots from your cast and reference images via local ComfyUI, OpenAI-compatible, Anthropic, Gemini, or Ollama models.
- **Agent-ready API** — automate the entire editor over HTTP with the included skill and zero-dependency Python client. ([Agent skill](skills/h3-editor/SKILL.md))

> [!NOTE]
> Everything above works out of the box with no other custom node packs required (optional integrations exist for RefMods, VOSR2, and custom model patch nodes).

---

## Quick start

### 1. Install

Requires **ComfyUI 0.43+** (with built-in MiniMax H3 support; tested on 0.44).

**From Comfy Registry / ComfyUI-Manager (recommended):**

```bash
comfy node install h3-editor
```

**Or from GitHub** inside ComfyUI's `custom_nodes` folder:

```bash
git clone https://github.com/igorls/comfyui-h3-editor
pip install -r comfyui-h3-editor/requirements.txt
```

On Windows portable builds, run `..\python_embeded\python.exe -m pip install -r comfyui-h3-editor\requirements.txt`. Restart ComfyUI — **H3 Editor** appears in the sidebar.

> [!IMPORTANT]
> Keep only one copy installed (`custom_nodes/h3-editor` *or* `custom_nodes/comfyui-h3-editor`). Deleting the pack folder never removes your work: projects live in ComfyUI's `output/h3take_projects` folder and settings live in `user/h3take`.

### 2. Get the models

Open **H3 Editor** from the ComfyUI sidebar. On a fresh install, **Get the models** opens automatically and downloads the starter HyperFlow H3 Flash set + latent upscaler (~55 GB) into the right folders with sha256 verification and resume support.

> [!TIP]
> Running on 16–24 GB VRAM? Swap in HyperFlow **GGUF** weights (`Q8_0` down to `Q3_K_M`, 7.2–15.2 GB) and a smaller **Qwen3-VL 4B / 8B** text encoder — see [Models and quality](docs/models.md#a-smaller-text-encoder).

<details>
<summary>Manual starter model list (if you prefer placing files yourself)</summary>

**Required (~54 GB):**

- `models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` *(15.7 GB)* — [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`text_encoders/`)
- `models/vae/minimax_h3_video_vae_fp16.safetensors` *(5.2 GB)* — [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`vae/`)
- `models/vae/minimax_h3_audio_vae_fp32.safetensors` *(0.6 GB)* — [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) (`vae/`)
- `models/diffusion_models/hyperflow/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors` *(16.4 GB)* — [VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) (`ref2va_int8_convrot_comfyui/`)
- `models/diffusion_models/hyperflow/minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors` *(16.0 GB)* — [VideoRebirthAI/hyperflow-h3-flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) (`fl2va_int8_convrot_comfyui/`)

**Optional (recommended):**

- `models/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` *(0.7 GB)* — finals up to 1920px ([LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler))
- `models/loras/MMH3-Realism-V2.safetensors` *(71 MB)* — natural skin in finals; requires Civitai sign-in ([Civitai 3041489](https://civitai.com/models/3041489))
- `models/vae_approx/taeh3.safetensors` *(23 MB)* — moving live preview ([OzzyGT/taeh3](https://huggingface.co/OzzyGT/taeh3))

Other precisions, GGUFs, and all 15 built-in checkpoint profiles are documented in [docs/models.md](docs/models.md).

</details>

### 3. Make your first video

1. Open **H3 Editor** from the ComfyUI sidebar and pick your aspect ratio in the **Project** tab.
2. Click **New clip**, describe the shot in **What happens**, and click **Render draft**.
3. Press `Space` to play. Tweak the prompt or cast (`@Name`) and render more takes if needed.
4. Open **Generate → Extend forward** to continue the shot seamlessly, or add more clips on the timeline.
5. Click **Finish draft** (or **Render → Finish all drafts**) on the takes you keep, then **Export** (`output/h3take_projects/<project>/exports`).

---

## Documentation

- **[Editor guide](docs/editor-guide.md)** — clips, takes, comparison, Cast & `@Name`, RefMods, joins, Fix faces, Edit with prompt, sound mixing, Transparent WebM, storage cleanup, and keyboard shortcuts (`?`).
- **[Motion transfer](docs/motion-transfer.md)** — Replace, New scene, and Pose choreography modes, Natural Skin (1088p) / Fast Sharp / Draft presets, 30 s relay windows, and pipeline caching.
- **[Sprites workspace](docs/sprites.md)** — directional animations, Inspect studio, Single-frame pose fixer (`F`), BiRefNet cutouts, P-H3-Image props/plates, atlas export, and offline [sprite test room](editor/sprite-test.html).
- **[Models & quality](docs/models.md)** — all built-in checkpoint profiles, GGUFs, smaller 4B/8B text encoders, LoRAs, model patches, upscalers, and motion transfer weights.
- **[ComfyUI nodes](docs/nodes.md)** — `H3 Take` and companion nodes for building custom ComfyUI workflows directly.
- **[Style transitions](docs/style-timeline.md)** — mid-shot style markers, node wiring, cost, and limits.
- **[For agents](skills/h3-editor/SKILL.md)** — agent skill, zero-dependency `scripts/h3.py` client, and full [HTTP API reference](skills/h3-editor/references/api.md).

---

## Troubleshooting

- **A model says "not installed"** — Check the hint or **Get the models** for the exact filename and folder, place the file, then reload the editor.
- **"ffmpeg is missing" or "GGUF files need the gguf package"** — Install `requirements.txt` (Step 1) into ComfyUI's Python environment and restart ComfyUI.
- **Finals output at 768×1344 or 1344×768** — Add `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` to `models/latent_upscale_models`.
- **Live preview stays a still image** — Add `taeh3.safetensors` to `models/vae_approx`.
- **Out of memory (OOM)** — Lower **Final size** in the Project tab, use HyperFlow **GGUF** weights, switch to a [4B/8B text encoder](docs/models.md#a-smaller-text-encoder), or run finals on Colab via `colab/h3_editor.ipynb`.

---

## Develop

```bash
python -m unittest discover -s tests      # Python unit tests (set PYTHONPATH to ComfyUI for torch/GGUF tests)
node --test tests/editor.test.mjs         # Frontend unit tests (no browser required)
tools/deploy.sh [--restart]               # Copy into local ComfyUI container, test, and reload in place
```

## Credits and license

Licensed under **GNU General Public License v3.0** ([LICENSE](LICENSE)).  
Parts are adapted from `ComfyUI-HyperFlow-Flash`, `ComfyUI-GGUF`, and `ComfyUI-MiniMax-H3-Turbo` under their respective licenses — see [NOTICE](NOTICE). Model weights keep their own licenses.
