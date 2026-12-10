# Sprites Workspace

Switch to **Sprites** beside **Video** in the header to build directional 2D game sprites, looping animations, single-frame fixes, static props, and packed sprite atlases.

## Creating directional animations

1. Pick an existing Cast member or add a reference sheet, and tag each cast photo's view (**front**, **side**, **back**, **left**) in **Edit references** so directional drafts route heading-matched plates automatically.
2. Choose camera angle, canvas (**Square 512×512**, **Portrait 256×384**, or **Landscape 384×256**), clip length (**39**, **56**, or **73 frames**), **4** or **8** directions, and a motion (jog, planted idle, shot prompt, or imported motion guide).
3. Click **Add animation…** to define custom motions (e.g., `Wing stretch`, `Walk`, `Hover`). Tick **Repeating cycle** to cut a named animation at a steady 12 poses/second like the built-in run instead of a one-shot gesture pinned to rest at both ends.
4. Click **New draft** for any direction (prefers installed HyperFlow H3 Flash, then H3 Turbo, skipping audio decode). Use **Preview mirrored** / **Use mirrored** to reuse opposite headings, and **Close loop** to extract a clean mid-stride pose and self-pin frames `0`, `stride`, and `2×stride` for seamless walk/run closure.
5. Click **Finish this take** to refine a draft with the same loop and pivot.

## Inspect studio & Walk preview

- **Inspect mode (default):** Scroll zooms `0.5×–12×` into the cursor pixel, left-drag pans, double-click toggles Fit vs. close-up, and **Auto HD 256** engages automatically at `≥ 2×` zoom.
- **Visual guides:** Toggle **Onion skin** (`O`, with loop-seam wrap indicator), **Pivot & bounds** (`P`), **Pinned heading-matched reference** (`R`), and four surface swatches (Matte, Checker, Dark, Light).
- **Walk mode (`M`):** Focus the floor preview and test directional transitions live with `WASD`, arrow keys, or by holding a point on the ground.

## Single-frame pose fixer (`F`)

Fix one defective pose in a sprite take without re-rendering the whole cycle. Pause on the pose and press `F` (or click **Fix pose**) to open the docked studio bar:

- **AI Fix:** Paint a translucent mask over the defect and enter a short prompt to re-sample only that pose's latent step inside a compact 22-frame window (surrounding frames stay frozen and untouched pixels remain bit-exact).
- **Alpha brush (0-GPU):** Paint **Erase** to remove trapped cutout slivers or **Restore** to recover clipped pixels from the raw source frame instantly.
- **±1f Nudge (0-GPU):** Step to an adjacent 24 fps source frame when a neighboring frame is cleaner.
- **Non-destructive Revert:** Original pose frames back up automatically in `frame_cache/orig/` and revert in one click.

## Cutouts and backdrops

- **BiRefNet + defringing:** When a BiRefNet model is installed in ComfyUI's `background_removal` folder, cutouts combine BiRefNet with `H3DefringeMatte` edge defringing (and also handle dark backdrops without eating black outlines). Otherwise, H3 Editor uses a de-haloed backdrop color key.
- **Edge → Hard:** Produces crisp binary alpha pixels for pixel art.
- **Backdrop (White / Green / Blue):** Switch to Green or Blue on pinned takes (idles, gestures, closed loops) when characters have white or pale details that blend into white.

## Props & turnaround plates (P-H3-Image)

Click **Props & plates…** to generate ≥ 4 MP (`2048×2048`, `1664×2496`, or `2496×1664`) cutouts with P-H3-Image: style-locked static game props (including optional 42° top-canopy framing), pixel-aligned paired state variants (`unlit → lit`), or neutral standing character turnaround plates.

Requires a ComfyUI with the `PH3ImageConditioning` node and:
- `p-h3-image_int8_convrot.safetensors` or `p-h3-image_bf16.safetensors` in `models/diffusion_models` (or `p-h3-image_lora_bf16.safetensors` in `models/loras` on `minimax_h3_ref2va_pruned_int8_convrot.safetensors`)
- `p-h3-image_text_encoder_int8_convrot.safetensors` (or the H3 text encoder) in `models/text_encoders`
- `p-h3-image_vae_bf16.safetensors` in `models/vae`

## Exporting an atlas & offline test room

Click **Export atlas** to download a ZIP containing:
- `sprites.png` and optional `sprites.webp` (**Include WebP**, on by default)
- Animwright-format `sprites.json` (frame rectangles, ground anchor, FPS, take, seed, mirror flags)
- Offline `preview.html`

Each take caches lossless RGBA frames so changing **Export size** (`64`, `128`, `160`, `256 px`, or any even `W×H` in `32..512`), output style, or frame rate (**Original per loop** vs **24 fps**) re-packs without re-decoding video.

To test an atlas offline without ComfyUI, models, or a GPU, open [editor/sprite-test.html](../editor/sprite-test.html) in any browser and click **Open PNG and JSON** (or open the `preview.html` inside any exported ZIP).
