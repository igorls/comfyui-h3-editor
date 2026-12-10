# Editor Guide

A complete reference for working in H3 Editor's Video workspace. For Motion Transfer see [motion-transfer.md](motion-transfer.md), for game sprites see [sprites.md](sprites.md), and for checkpoints/LoRAs/upscalers see [models.md](models.md).

## Workspace overview

- **Right-hand inspector:** Select any clip to edit its **Shot** (prompt, cast, sound, model), **Takes** (renders and comparisons), and **Timeline** (speed, framing, transitions, style markers). The **Project** tab holds shared look, format, model, LoRAs, and model patches. Press `Esc` to clear selection.
- **Inline help:** Toggle **?** at the right end of the inspector tabs to show explanations under every setting; with it off, they appear as tooltips.
- **Context menus:** Right-click clips (on the timeline or in Clips), VFX clips, sound clips, cast members, or the viewer for quick actions like render, rewrite, extend, split, or capture the current frame as a first frame.
- **Clips panel & bins:** Click a clip to preview it on its own; click the timeline to return to the cut. Organize clips in bins with the folder button and drag clips into them.

## Clips, takes, and finishing

- **Takes:** Every render becomes a take with its own seed, prompt, style markers, and mid-frame guides. Hover a take's thumbnail to scrub it, flip takes with `[` and `]`, reuse a seed for variations, or restore an earlier take's prompt and guides.
- **Cutting between takes:** Expand a clip in **Clips** and drag individual takes onto the timeline (or click **Add as clip**). Each placement is independent, so switching the active take on the original clip leaves existing cuts untouched.
- **Manage takes:** In **Takes → Manage takes**, delete unwanted versions or clear all renders to start fresh with the same prompt and edits. Media files, independent placements, and earlier project revisions remain safe.
- **Compare takes:** In **Takes**, click **Compare takes**, `Ctrl`/`Cmd`-click a second take, or drag it into the viewer to scrub both versions side by side with a split divider (audio plays from take A).
- **Finish draft vs. Render final:** When the active take is a finishable draft, **Finish draft** (or **Finish this part** on split clips) is the primary action — refining the draft's own latents up to **Full**, **Large**, **Medium**, or a custom final size (requires the latent upscaler). **Render final** starts a fresh final from scratch. Under **Final size: Sharp**, finals use a separate video-upscaling path so **Finish draft** stays disabled with a note.
- **Batch renders:** Use the header **Render** menu for **Render all drafts**, **Finish all drafts**, **Render all finals**, or to cancel queued/running renders in the current project. Batch runs group clips by model so checkpoints load once.

## Cast, `@Name` mentions, voices, and RefMods

- **Cast members:** Click **Add** in the Cast panel to add up to 8 reference pictures per character/place (drag-and-drop multi-upload, reorder, in-place replace, zoomable lightbox, and vision-LLM **Describe from pictures**). Double-click any cast tile to open the full Cast dialog.
- **Using `@Name`:** Type `@` in **What happens**, **Who speaks**, **Edit with prompt**, **Write shots**, or **Motion transfer** notes for caret-anchored autocomplete, or type/paste `@Name` directly. Mentioning a visual cast member in **What happens** automatically links their pictures/RefMod to the shot (case-insensitive, word-boundary safe). Write `@Name` in **Who speaks** to use their voice (including voice-only or off-screen narrators without adding them on screen).
- **Cast catalog:** Click **Save** beside **Catalog** to share a cast member (pictures and voice) across projects. Other projects import copies via **Add → From the catalog** and show **Newer in the catalog** with an **Update** action when the catalog entry changes.
- **RefMods (optional):** With `ComfyUI-MiniMaxH3Mod` installed and files in `models/refmods`, choose **Add → Add RefMod** (with `.png`/`.jpg`/`.webp` sidecar previews when present) or attach a RefMod file and strength inside any cast member's **RefMod** section. You can also generate a RefMod from a cast member's pictures via **Make a RefMod from these pictures**. Use **Refresh** after adding new files (or restart ComfyUI if needed). RefMod-only members render on the prompt-only model, so include a text description.

## Joining shots and anchors

- **Extend, bridge, and merge:** Select a clip on the timeline and open **Generate** for **Extend forward**, **Extend back**, **Bridge to next**, **Bridge into its movement**, or **Merge with next**. Extensions and bridges hold real frames and audio from the adjacent clips (`39` frames for un-trimmed joins; exact trimmed cuts are preserved without snapping back onto the 17-frame grid, and linked audio uses a tight 3-tick feather to protect tail dialogue). Removing a linked clip restores the source clip's handover frames cleanly. An empty gap between two rendered clips also shows a `+` button to generate a bridge.
- **First and last frames:** Drop a picture onto **First frame** / **Last frame** in the Shot tab, upload one, or grab the current playhead frame.
- **Mid-frame guides (experimental):** Under **Shot → Mid-frame guides**, pin images to specific zero-based frames inside a shot (via upload or **Use playhead frame**), even before the first render. Note that some checkpoints can pause or jump near a guide.
- **Generate to a recorded voice:** Attach a recorded audio track to a clip to generate picture synced to it; **Extend forward** continues seamlessly along the next slice of the same track.

## Polishing and editing footage

- **Import your own media:** Click **Import** to bring in videos or stills fitted to the project format. Trim, split, extend, bridge, prompt-edit, or motion-transfer them just like generated shots.
- **Edit with prompt:** Available from **Generate**, the context menu, or **Takes** on footage and generated clips. Edits the marked In/Out range or current trim (2–15 seconds) with an optional replacement first frame, saving a full-length alternate take with original audio and untouched frames outside the edit range.
- **Fix faces (wide shots):** On any **Final** or imported **Footage** take, click **Fix faces** (under **Upscale 2x**) with **Light**, **Balanced**, or **Strong** strength. H3 Editor tracks the face at full resolution with OpenCV YuNet, refines a sub-pixel `512 × 512` head-and-shoulders crop with H3 `ref2va` anchored to the clip's Cast portrait (preserving dialogue lip-sync), and composites it back with Lab color matching and feathered blending.
- **Upscale 2x:** Upscale finals or footage using RelayVSR or optional experimental **VOSR2** (`ComfyUI-VOSR2`), keeping original audio as a new take. See [models.md#upscalers](models.md#upscalers).
- **Crop and reframe:** In the clip's **Timeline** tab, choose **Crop and reframe**, drag/zoom the framing box, and **Apply crop** for that placement in both viewer and export.
- **Looks and style markers:** Pick from eight built-in looks in **Project → Style library** or save your own to `user/h3take/looks.json`. To blend looks inside a single shot, place the playhead and press **Style marker** (see [style-timeline.md](style-timeline.md)).
- **AI writer:** Describe a video to draft multiple shots at once, or rewrite a single clip. Vision-capable models receive cast pictures and any reference images you attach. Works with ComfyUI's local model, OpenAI-compatible endpoints, Anthropic, Gemini, or Ollama.
- **Checks and frame notes:** Automatic **Checks** flag jump cuts, internal cuts/freezes, soft clips, and extension drift (including luma/shadow burn drift) directly on the timeline. Press `N` (or **Note**) on any frame or In/Out range to pin boxes/drawings and feedback notes — especially useful when collaborating with an agent.

## Playback, sound, and export

- **Playback:** Toggle **Loop** beside Play to repeat the marked In/Out range (Out is inclusive) or the whole cut. Switch sound lanes between **Waveform** and **Spectrogram** via the **Sound** menu above the timeline.
- **Sound mixing:** Each timeline clip has its own volume (`0%`–`200%`), independent of the viewer preview volume. Click **Add sound** to place music or narration on dedicated lanes, trim ends, set frame fade lengths, and draw **Volume curve** keyframes (e.g., ducking music from `100%` to `25%` under dialogue).
- **Export:** Exports save to ComfyUI's `output/h3take_projects/<project>/exports`. Mark **In** and **Out** to export a range or choose **Whole timeline**.
- **Transparent WebM:** Select **Transparent WebM** in the Export dialog to export straight-alpha VP9 video keyed from a **Flat backdrop** or **Black light plate** (for glowing VFX and sparks).

## Projects and storage

- Projects live under `output/h3take_projects/` and settings under `user/h3take/`.
- Deleting a project moves it to `.trash` (never permanently erased).
- Use the project menu's **Download as zip** (all takes, used takes only, or no renders) and **Open a project zip** to move projects between machines or cloud GPUs.
- Open **Project storage** to inspect and clear unused or all `.hold.safetensors` latent caches (your videos still play and export normally).
- Renders execute on the ComfyUI server, every edit creates a revision, and multiple browsers or agents can work on the same project simultaneously.

## Keyboard shortcuts

Press `?` in the editor at any time to view this list.

| Key | Action |
|---|---|
| `Space` | Play or pause |
| `I`, `O` | Mark In and Out (Out includes the displayed frame) |
| `Left`, `Right` | Step 1 frame (`Shift` for 1 second) |
| `Up`, `Down` | Jump to previous or next edit |
| `Home`, `End` | Jump to start or end |
| `S` | Split at playhead |
| `N` | Add a note on the current frame or In/Out range |
| `Esc` | Clear selection |
| `Tab`, `Enter` | Navigate to and select a clip or sound on the timeline |
| `Delete` | Remove selected clip from timeline, close selected gap, or delete clip/bin in Clips |
| `Shift+Delete` | Ripple-delete clip from timeline |
| `[`, `]` | Flip between takes of the selected clip |
| `,`, `.` | Slip selected clip (`Shift` for 0.5 s); `Alt+drag` slips on timeline |
| `Ctrl+wheel`, `\` | Zoom timeline at pointer / fit whole scene |
| `Ctrl+Z`, `Ctrl+Shift+Z` | Undo / redo |
