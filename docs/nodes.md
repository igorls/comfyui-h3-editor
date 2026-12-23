# The nodes

H3 Editor builds its graphs from ComfyUI's own MiniMax H3 nodes and the nodes
below. You can use them in your own workflows too.

| Node | What it does |
|---|---|
| H3 Take | One shot: the prompt, pinned frames, references, held video or sound |
| H3 Style Guider (experimental) | Cross-encode H3 Take's style markers and blend their predictions across video time; see [style transitions](style-timeline.md) |
| H3 Live Preview | Shows the whole clip moving, with sound, at every sampling step |
| H3 Sprite Motion Guide | Projects a repeating jog at the requested facing and camera pitch into 39 frames for a reference video |
| H3 Sprite Sheet | Extracts a transparent illustrated PNG and a 15-color indexed PNG from a 39-frame take, with a shared 64-pixel cell and pivot |
| H3 Load Clip | Reads frames and sound from a clip in the output folder, and the saved latents of those frames when they start on a multiple of 17 frames |
| H3 Save Hold | Saves a sampled take's latents, picture and sound, beside its video, for clips that extend or bridge it. Connect `final` to save a refine pass's picture too |
| H3 Load Still | Reads a picture from the output folder |
| H3 VOSR2 Video (experimental) | Takes the optional VOSR2 model loader's bundle and a video in the output folder, doubles the picture frame by frame, and saves an MP4 with the original soundtrack |
| H3 VSR Decode | Streams RelayVSR Flash decoding frame by frame directly into one NHWC output buffer, with optional per-frame GPU downscaling for low host-RAM Sharp finals and 2× upscales |
| H3 Load Sound | Reads a sound from the output folder, such as a cast voice |
| H3 LoRA | Applies an H3 LoRA, wherever it can land on the model; see [models](models.md#loras) |
| H3 Refine Latent | Prepares an upscaled H3 latent for a few more steps, keeping held frames and the sound |
| H3 HyperFlow Loader | Loads a HyperFlow H3 Flash checkpoint: a GGUF file in any quantization, or an INT8 safetensors file |
| H3 HyperFlow Sigmas | The 4, 6 or 8-step schedule a HyperFlow checkpoint samples, for euler without CFG |
| H3 Small Text Encoder | A Qwen3-VL 4B or 8B in place of H3's 32B text encoder, through a ClipProj projection; see [models](models.md#a-smaller-text-encoder) |
| H3 Track Subject Mask | Tracks one subject across video frames with SAM 3.1 and returns both a tight raw mask and an exit-safe Euclidean-dilated mask |
| H3 Isolate Character | Segments a character reference still onto a clean white or gray backdrop with SAM 3.1 |
| H3 Gated SDPose Extractor | Runs SDPose only inside detected person boxes and filters partial ghost skeletons, keeping empty exit frames cleanly blank |
| H3 Slice Batch | Slices a frame window from an image and/or mask batch with safe tail padding for windowed relay |
| H3 Apply Edit Mask | Locks source video latents outside a binary `1-4-4-4-4` / `32 px` pooled subject mask, with optional `22`-frame pure-latent carry across relay windows |
| H3 Join Window | Stitches sequential decoded relay windows across their latent-locked overlap with a short midpoint crossfade and optional exact trim |
| H3 Composite Source Plate | Zero-halo, zero-flyaway source plate compositor using asymmetric source/generated union masks (`18 px / 4 px`) and local normalized-convolution illumination matching |
| H3 Flash ControlNet Apply | Adapts MiniMax H3 Fun ControlNet Union (v1 5-block or v2.0 10-block) onto 49-block HyperFlow H3 Flash Ref2VA |

## Templates

ComfyUI's template browser lists two ready workflows under this pack:
*H3 Take - text to video* and *H3 Take - extend a clip*. Open one, write the
shot in H3 Take, and press Run.

Both render on HyperFlow H3 Flash INT8. H3 HyperFlow Loader names the fl2va
file, which takes a prompt and pinned frames, and H3 HyperFlow Sigmas gives it
6 steps. To use reference pictures, choose the ref2va file in the loader and
set `checkpoint` to ref2va on H3 Take. [Models](models.md) lists the files and
where they go.

The template graph loads the model, the text encoder and the two H3 VAEs, sets
`MiniMaxH3SigmaShift` to 12 and 3, passes the model through H3 Live Preview,
connects H3 Take to the guider and sampler, then decodes picture and sound and
saves the video. Each template carries a note with the settings that matter.

## H3 Take

One H3 shot in a graph. Sampling, the checkpoint and `MiniMaxH3SigmaShift` stay
on the graph. The editor builds the same graph for each clip.

| You want | Set |
|---|---|
| A shot from text | `prompt` only |
| Start on a still | `anchor=start`, connect `start_image` |
| End on a still | `anchor=end`, connect `end_image` |
| Both ends | `anchor=both` |
| Stills along the shot | connect `mid_image_*`, list their frames in `mid_frames` |
| A picture the model may use, not a frame it must hit | `ref_image_*` |
| A reference clip, with or without its sound | `ref_video_*`, `ref_video_audio_*` |
| A voice or sound the model may use | `ref_audio_*` |
| Change a clip in place | `video_mode=v2v`, source length equals `length`, set `strength` |
| New frames after the clip | `video_mode=extend_after` |
| New frames before the clip | `video_mode=extend_before` |
| New frames on both sides | `video_mode=extend_both` |
| New frames that lead from one clip into another | `video_mode=bridge`, the first clip as `source_video`, the other as `end_video`, and `end_hold_frames=22`: the take holds 39 frames of the first and a short run of the other, with their sound. Take lengths of 39 + 51k frames fit (141, 192, 243) |
| The same, holding as much of the other clip as of the first | `video_mode=bridge` with `end_hold_frames=0`. H3 tends to cut to a long run of another shot's frames, so use this when the other clip carries on the same movement |
| The same, ending on one frame of the other clip | `video_mode=extend_after`, `anchor=end`, and that frame as `end_image`. The take moves into it, but lands with no movement or sound of the other clip |
| Keep the clip's sound over the held frames | `audio_hold=span`, connect `source_audio` |
| Generate picture to an existing track | `audio_hold=full`, connect `source_audio` |
| New sound on the same picture | `video_mode=v2v`, `strength=hold`, `audio_hold=off` |
| Regenerate one area of a held clip | connect `region`, white regenerates |

### Checkpoint

Set `checkpoint` to match the model on the graph. H3 comes in two kinds, and
they read the prompt differently. `ref2va` takes references. `fl2va` takes a
prompt and pinned frames, and refuses references.

### Prompt labels

The `labels` output lists what each number means in this take.

- Picture 1 is the start pin, when there is one.
- The end pin is the next picture.
- Soft references come after the pins.
- Mid pins are guides and take no picture number.
- Audio numbers count video soundtracks first, then `ref_audio_*`.

A source video is not a picture number.

### Held video

`strength` says how far the held video may move. The generated frames, before
or after that span, are always free.

| Strength | Result |
|---|---|
| `hold` | The source stays |
| `light` | A tint of the prompt, same shot |
| `medium` | The prompt changes what is in the shot; framing and pose stay |
| `heavy` | The prompt leads; the shot is still recognizable |
| `regenerate` | Nothing of the source stays |

These were measured on an earlier H3 checkpoint at 8 steps. Another checkpoint
or step count may need `custom`, which reads the raw mask value from `keep`.
The range is not linear: below about 0.95 the source wins outright.

`extend_after` holds the source's tail at frame 0. `extend_before` holds its
head at the end. `extend_both` holds the middle and leaves at least five new
frames on each side. `align=av` snaps the hold to 39, 90, 141 and so on, so the
audio clock matches. `align=video` only obeys the frame grid.

The node writes the source into the latent and sets a nested noise mask, so
connect its `latent` output to the sampler. `video_feather` softens the edge
where held video meets generated video. `audio_feather` does the same for
sound, where 40 ticks are one second. Source video must be 24 fps.

`context_noise` is for chains of extensions. A take that holds every frame
frozen copies them as they are and adds its own small lean on top, and over a
chain the leans add up: colour, contrast and skin texture creep a little
further with each extension. With `context_noise` the held frames far from the
join are partly redrawn, the mask rising in a straight line from nothing at
the frame that meets the new material to this value at the far end, so the
join itself stays as exact as before. The editor uses 0.95 on every
extension, bridge and merge: on HyperFlow at final size, a head clip and four
extensions came out 4, 16, 28 and 31% harsher than the head without it, and
-3, 3, 6 and 3% with it. 0 holds every frame as it is.

A pin is one still. Passing a clip to those sockets is not video-to-video:
connect the clip as `source_video` and set `video_mode`.

### Known limits

An earlier checkpoint froze for about nine frames around a middle guide.
On HyperFlow H3 Flash INT8, one- and two-guide tests on two short moving shots
reached the stills within one frame while motion continued. The guides also
changed how much the subject moved elsewhere in the shot. Check the approach
and exit around each guide on your own checkpoint. [Test results](editing-render-tests.md)

## Motion transfer and windowed relay

For masked character replacement and pose-guided motion transfer up to 30 seconds:

- **H3 Track Subject Mask** detects the largest subject on frame 0 with SAM 3.1,
  tracks it across the clip, and outputs both the raw binary mask (for plate
  compositing) and a dilated mask (`expand_mask_safe`) that leaves all-zero exit
  frames untouched.
- **H3 Apply Edit Mask** pools pixel masks across H3's `1-4-4-4-4` temporal spans
  and binary `32×32 px` DiT patch cells (`pooled_region_steps`), guaranteeing exact
  token alignment on both standard H3 and HyperFlow Flash. On relay windows after
  window 0, connect `prev_latent` with `overlap_frames=22` (7 latent steps, exact
  `1-4-4-4-4-1-4` boundary) to carry the prior window's latents directly with zero
  VAE re-encode drift.
- **H3 Join Window** stitches consecutive decoded windows across their locked overlap
  (4-frame midpoint crossfade by default) and optionally trims the final batch to the
  exact source frame count (`trim_to`).
- **H3 Composite Source Plate** dilates `source_mask` asymmetrically (`18 px` default
  to cover hair flyaways) unioned with a tight `4 px` generated-subject mask, estimates
  smooth local RGB lighting offsets from the clean background collar outside the union,
  and applies harmonization only to non-character pixels.
- **H3 Flash ControlNet Apply** maps 50-block H3 Fun ControlNet injection indices onto
  49-block HyperFlow Flash (where block 9 was pruned) and supplies standard 8-channel
  `adaln_t_table` embeddings during sampling.
