# Motion Transfer

Transfer performance, choreography, and timing from 2–30 seconds of imported footage or a generated clip onto any cast member or uploaded character image, keeping exact source audio.

Open **Motion transfer** from **Generate**, a clip's context menu, or **Takes**.

## Modes

| Mode | Best for | Extra models needed |
|---|---|---|
| **Replace character in scene** | Swapping the performer inside the original footage & background | SAM 3.1 + Character Swap LoRA (zero-halo plate compositing; optional pose reinforcement) |
| **New scene** | Putting a character in a brand-new outfit/environment following the source video's motion | None — works with HyperFlow + finals alone (optional pose lock for conflicting poses) |
| **New scene from pose** | Pose-guided choreography driven by skeleton keypoints | RT-DETR + SDPose + H3 Fun ControlNet Union 2.0 |

- **Style matching (Replace & New scene):** Choose **Auto**, **Match scene lighting (Photoreal)**, or **Keep reference style** (for stylized/anime characters).
- **Zero-halo plate (Replace):** Preserves the real source background cleanly around the replaced performer.

## Render quality presets

| Option | Output | Pipeline |
|---|---|---|
| **Natural Skin · Fast (1088p)** *(default)* | `1088p` | `768p` Pass-1 + Pass-2 1088p matte-skin refine (`107f` double-latent-carry relay windows on long clips) |
| **Natural Skin · Max (1088p)** | `1088p` | Deeper Pass-2 1088p refine for maximum facial and fabric detail |
| **Fast Sharp (768p + RelayVSR 2×)** | `1088p` | `768p` generation upscaled 2× via RelayVSR before lossless 1080p plate composite |
| **Draft (quick preview)** | `544×960` | Fast 6-step single-pass preview (`124f` windows); stays sticky across edits while keeping your final preset ready for **Re-render final** |
| **Classic Final** | Project Final size | Legacy single-pass / standard refine |
| **Classic Sharp (544p + RelayVSR 2×)** | `1088p` | `544p` masked generation upscaled 2× via RelayVSR |

## Long clips (up to 30 seconds)

Clips longer than a single window automatically tile into seamless latent-locked relay windows (`22`-frame overlap) inside one ComfyUI graph so VRAM stays constant. The resulting clip behaves like any normal clip — trim, split, extend, add VFX, or re-render **Draft → Final** from the inspector.

## Motion pipeline tab & caches

Switch to the **Motion** tab in the inspector (or click **Inspect pipeline**) to view each stage (source frames, character cutout, SAM 3.1 mask, pose keypoints, diffusion/refine windows, and plate composite), preview cached masks/poses/cutouts, or clear individual caches. Masks, poses, and cutouts are cached beside the source media and reused automatically across retries and splits.

Missing optional models download from Hugging Face with sha256 verification right inside the Motion transfer dialog. See [models.md#motion-transfer-models](models.md#motion-transfer-models) for manual paths and sizes.
