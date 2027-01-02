# Changelog

## Unreleased

### H3 Open Regen: HDR output (2027-01-02)
New inputs `hdr` (default off) and `hdr_model`, new outputs `hdr_images` and `hdr_info`, all last. With `hdr` off and an SDR
source, `images` is bit-identical to before (tested, also with single values outside 0..1).
- **`hdr_images`:** scene-linear float frames at the output size. An HDR source keeps its own light. An SDR source gets
  generated light where it was clipped, from an HDR LoRA you pick or without weights; the report and `hdr_info` say so.
- **fp32:** with `hdr` on, every VAE encode and decode of this node runs in fp32, whatever `decode_precision` says.
- **EXR:** `save_prefix` writes a labelled sequence. Values beyond half float's +-65504 are counted in the report.
- **H3 HDR Save EXR Sequence:** new optional input `hdr_info`. The pixels decide whether the file is called HDR.

Results change in saved graphs:
- **H3 Open Regen, HDR source with alpha and `fit` pad or crop:** the alpha is now placed like the picture. It was stretched.
- **H3 Open Regen, fast decoder:** when it runs out of VRAM with an HDR source, the fallback decode keeps light above white.
  A VAE that can only give 0..1 is refused before sampling. CrispVAE without its ComfyUI decoder now works with HDR sources.
- **Colour lock on HDR (Open Regen, RefVSR Pro):** the hidden limit at about 29,000x white is gone. Below it nothing changes.

NOT VERIFIED: real weights, GPU, image quality, flicker on footage.

### Teeth from a picture without control over the lips (2027-01-02)
**H3 Identity Fusion**, three new optional inputs at the end: `teeth_positive`, `teeth_mask`, `teeth_on_frames`. The teeth
conditioning gets its own latent and can change only the chosen area and frames; everywhere else the latent is the same as
without it. The decode can still change pixels right next to that area slightly. Not connected = nothing changes. About twice the time per step. UNIT TESTED on CPU with a tiny real H3 model; not
yet compared in a render.

### Colour, grain and haze faults (L9.695, 2027-01-01)
New inputs, both optional and last; the defaults give the same picture as before:
- **H3 Subject Uncrop `plate_light`** (`auto`, `display 0..1`, `scene-linear`): a linear EXR plate without values above 1 was
  blended as ordinary video. `scene-linear` sets it right for the paste, colour lock, haze and skin. Together with a
  `crop_colour` for EXR plates, `display 0..1` is an error.
- **H3 Subject Crop `enlarge_method`** (`bicubic`, `lanczos`): used when `upscale_megapixels` enlarges the picture.

Results change in saved graphs that use these:
- **H3 Detail Match grain, Subject Uncrop skin grain:** the darkest pixels and one band near the top got no grain at all, and
  the grain of every brightness was read half a step off. A brightness that was not measured now takes its neighbour's value.
  Detail Match also takes a colour drift of the crop out before it compares the grain: on an even background a drift of a few
  codes made it add the plate's grain a second time.
- **H3 Plate Restore, colour correction on scene-linear clips:** was fitted through the sRGB curve. Now fitted in light.
- **Subject Uncrop skin, New actor:** the last step could still soften the new texture down to about a tenth in the worst
  case. It now keeps the limit of .82 for the 4-16 px bands; the 2-4 px band still falls lower (.62 in the worst test),
  because the finest band next to it is matched to the plate.
- **Subject Uncrop skin colour:** one shift per shot. It was measured per frame and moved with the actor's mouth. The shift
  grows and falls with the light of the shot (fade, flicker, fire) when plate and crop both show that change. Where only one
  of them changes it stays constant, and a colour error that changes for another reason stays in the picture. New actor:
  every channel is limited to +-3 code values.
- **Subject Uncrop `haze_mode` "follow the plate":** refuses a shot whose new part is another subject (a brown muzzle over a grey
  beard was recoloured) and says so. Fire and softness still work there. Blue or cool haze over the same kind of part is
  followed. A new part of the same hue that is only lighter or darker can not always be told from haze. Limits set on
  synthetic clips, not yet on footage.
- **H3 Film Grain Match on scene-linear clips:** the brightness bands are fixed around a grey card. They were stretched up to the
  brightest pixel, so one glint moved all of them.
- **H3 Reference Colour Match, histogram mode:** the table is interpolated; a gradient no longer breaks into steps.
- **H3 Color QC:** scene-linear input is an error. The numbers were wrong.
- **H3 Latent Colour Anchor:** an error stops the run. It was only logged, and sampling went on without the anchor.

Text only:
- **Colour lock report:** says that the inside of the mask is not measured.
- **H3 Film Grain Match:** the report counts the pixels outside the mask that got grain (the soft edge, `feather_px` 8 by
  default); the tooltip says that 0 leaves them untouched.

### Attention nodes: honest reports (2027-01-01)
- **H3 Accelerator Conflict Guard, H3 Identity Fusion, H3 NegPiP:** warn when core's Model Sparse Attention, or a Model
  Attention Backend placed last, switches Identity Fusion, TARA, NegPiP, TST or the Q/K lock off. Nothing is stopped.
- **H3 Identity Fusion, TARA modes with Model Attention Backend:** no longer runs one full attention pass per block that
  was thrown away. The picture is the same. With NegPiP or TST between the two, their change was lost; it now
  reaches TARA, so that combination does change the picture.
- **H3 Identity Fusion:** the text of `enabled` says that off switches only the identity weighting; the report names what
  is still active and gives the token count with its cost per step. **Reference to Video HiRes** logs the same.

### H3 Prompt Writer: back end of the writer window (L9.693, 2027-01-01)
- 13 routes under `/mmx/h3_writer` for a floating writer window: read the references of an H3 Reference to Video node from
  the graph, prepare them in ComfyUI's queue (only the nodes in front of the references run), write and refine a prompt as
  a small queue job with live text and its own Stop, show which prompt model fits the graphics card. They answer only the
  ComfyUI page on the same machine. Nothing downloads a model. The window itself is not part of this change.
- H3 Prompt Writer: `task` has a new last choice `window job`, new last optional input `window_job`. Both belong to the
  window; the node is unchanged without them.
- Nothing goes to a cloud model through a local address without a yes. Every provider (Ollama, OpenAI-compatible, OpenAI,
  Anthropic, Gemini) at an address in the own network is checked against Ollama's own model list, also for copied models, and
  again right before each request is sent. If the model changed while the job waited, nothing is sent, also when it now runs
  on the server itself and the yes was for another host. The question names what leaves: text, pictures and sounds. Not
  covered: a program that passes requests on without telling (LiteLLM), and a gateway that hides Ollama's model list
  (`/api/tags` answers 401, 403, 404, a web page or no list); both count as the server itself.
- **Changed for the node:** a blank `model_id` skips cloud models, also at Ollama's `/v1` address (MiniMax H3 Prompt Writer
  v2 as well), and stops when there is no other. It also stops with "name the model to use" when an OpenAI-compatible server
  in the own network answers `/api/tags` with HTTP 5xx or 429, or not in time, because nobody can tell then which model is
  local; an answer such as 404 means "not an Ollama" and works as before. A named model is used as before.
- The routes answer only when the browser's address is `localhost`, or a loopback address (DNS
  rebinding). The computer's LAN address does not work, also when `--listen` names it: add 127.0.0.1 to `--listen`. `/status` tells `supports_partial_execution`; `/job/{id}/cancel` takes an optional `prompt_id` and stops only
  its own job, also when a render carries the same prompt id; nodes inside subgraphs (`42:18`) work as the target.
- `models.json` lists 16 Ollama models with size, licence and the Ollama version they need. The memory figures are
  calculated, not measured.

### H3 Prompt Writer: memory, Stop, lip guide (L9.693, 2027-01-01)
- `unload_after` works for Ollama: the model is released after success, an error or Stop, and the report says so. Only a
  model this node loaded is released; when Ollama does not say who loaded it, or another program used it since, it is left
  alone. The prompt text is the same, but the next prompt loads the model again.
- Stop closes a running HTTP request. Cloud metadata addresses are refused as `base_url`.
- New last inputs `video_role`, `trigger_line`, `free_vram_first` (on: ComfyUI's models are unloaded before a local prompt
  model loads, only when the free GPU memory is too small). A blank `model_id` with pictures picks an installed
  vision model when Ollama's first model cannot see.
- Three wordings of "replace only this part" are recognised, and "becomes" no longer fails the template's own audit.
- The writing code moved from the node to `mmx_utils/h3_writer/service.py`.

### HDR and ACES plates (L9.683)
- **H3 HDR Save EXR Sequence:** new last inputs `colour_space` (linear Rec.709, ACEScg, ACES2065-1; converts and tags the
  file) and `undo_aces_view`. An SDR clip that Nuke wrote with ACES "Output - Rec.709" was read as sRGB, which left the HDR
  result about 1 stop too dark in the shadows and 1/3 stop in the midtones; the switch removes that error.
- **H3 HDR Load EXR Sequence:** new last input `colour_space` converts ACES plates to linear Rec.709, and the report warns
  when a file is tagged ACES but loaded as it is. Defaults of both nodes are unchanged.

### Summary 2026-12-17 to 2026-12-22 (from the git log; details in the README "Recent changes" notes)
- **H3 Prompt Writer (L9.468):** optional `prompt_structure` (`brief -> JSON -> prompt`), `clip` input for a
  `core CLIP (connected text encoder)` provider, `audit_conditioning`, new last output `BRIEF_JSON`. Tagged Reference
  to Video warns about references the prompt never names and tags with no reference behind them.
- **H3 Identity Fusion Controller / H3 Quality A/B (L9.450 batch 2):** opt-in pose-weighted multi-reference identity
  (`reference_angles`, `head_pose`, `head_pose_json`, `pose_sharpness_deg`) and a golden regression mode
  (`golden_mode`, `golden_path`, `golden_tolerance_pct`; outputs `golden_pass`, `golden_report`). Experimental.
- **Panels (L9.413, L9.633):** Color QC / Quality A/B Pin A / Diff B panel, storyboard shot-card editor, DCC Bridge
  HUD; Color QC, Quality A/B and DCC Bridge send their results with each run.
- **Stop button (L9.525):** Stop checks in the heavy per-frame / chunk / tile loops (video encode/decode, EXR, OCIO,
  colour match, upscaler and others); writers are released on Stop. Outputs are unchanged when Stop is not pressed.
- **Fixes (L9.608):** cross-check fixes and compatibility defaults (`render_style` swap_lines for saved workflows,
  legacy bicubic, `ref_short_edge` 0 = canvas).
- **H3 Swap Control (L9.601):** new nodes default to `openpose_dots`; saved workflows keep `swap_lines`. Fewer
  partial-frame lip-sync dropouts; the report gives the effective gate.
- **H3 Remake (L9.588, L9.569 review):** `tail_pad`, `ref_short_edge` / Keyframe Until warnings, Bidirectional Join
  `detail_match`; real-GPU fixes (VRAM stage order, any-aspect anchor cover-fit, `pin_anchor`,
  `auto_match_anchor_frame`); native high-res ref_1 detail up to 1024 px on auto `ref_short_edge`.
- **H3 Plate Restore (L9.574):** Subject Crop plate boxes are scaled onto a bigger / smaller original; `crop_box`
  clamps negative origins; a warning when plate and original aspect differ.
- **Layout and HDR (L9.597, L9.594):** sections for Open Regen and V2V Windows; HDR viewer node cache and `max_edge`
  downscale; fixes for node height growth on workflow switch.
- **Front end:** searchable combo picker with hover previews and a parameter info card on every H3 widget card;
  L9.572 defect fixes (socket offset, subgraph links, widget names); `c2c_ui` synced byte-for-byte from
  ComfyUI-CustomNodePacks.
- **New nodes:** H3 RefVSR Pro (TaoMate), H3 Image Edit Pro (Masked Lock + Official Sigmas), H3 Image Prompt
  Director & Enhancer Guard, H3 Image T2I Pro Studio (Grounding + Prompt Boost), H3 Keystone Context Guard
  (Anti-Drift / Late-Lock), H3 Full-Body 2nd-Pass FaceRefine Prep and Stitch. H3 Image Edit Pro gains DiT prompt boost
  and on-manifold structure-lock options; H3 MaskToLatentSpace / SetAVNoiseMask gain `protect_mask` options.

### Fixed (L9.569, 2026-12-16) - this changes results
- **H3 Remake Conditioning (Viggle) squeezed 1:1 / portrait / ultrawide clips onto a 16:9 canvas.** A 2048x2048 or
  1536x1536 plate at short_edge 480 became 832x480 (cover-cropped) and a 1:1 ref_1 was stretched onto it. The canvas
  now keeps the source's own aspect (2048x2048 -> 480x480, 1440x1080 portrait -> 480x640, 2560x1080 -> 1152x480) and
  a pinned ref_1 of another aspect is cover-fit, never stretched. Near-16:9 clips (within 3%: 1920x1080, 1280x720,
  3840x2160, 9:16 portrait) and 16:9 pictures keep Viggle's trained 832x480 / 1280x736 and give the same output as
  before, as does a clip already on its canvas (for example 832x480 at 480). A canvas long side above 4096 (absurd
  aspects only) is scaled down keeping the aspect; short_edge below 480 is reported as outside Viggle's training. The old canvas stays available: new input `canvas_mode` = "viggle_16_9 (legacy)".
- **short_edge 0** on H3 Remake Conditioning and H3 Remake Replace keeps the source / window at its native size on the
  32 grid (short edge capped at 2048, the input's maximum), for H3 Subject Crop windows of unknown size.
- **H3 Remake Replace cut the wrong region when the anchor's resolution differed from the plate** the H3 Subject Crop
  boxes refer to (for example a 2048 anchor with boxes from a 1536 plate). The box is now scaled by anchor / plate
  size; H3 Subject Crop's boxes carry the plate size (`mmx_plate_size`). The report says which scaling was applied.
  Boxes without a plate size (older saves) are used exactly as before, with a report note; a box wholly outside the
  anchor is refused in words.
- **H3 Subject Uncrop pasted plate-pixel boxes unscaled into original_images of another resolution.** When the boxes'
  `mmx_plate_size` differs from original_images, the boxes (and the pasted crop) are scaled to original_images and the
  report says so; boxes without a plate size paste as before.

### Fixed (bug hunt 2026-12-11, L9.447)
- **Seeds:** H3 Director, H3 Director Studio, NG Chunk Sequence, Enhance Prompt, H3 Vision and Detail Match start with a
  fixed seed. Saved workflows keep their stored choice; while a seed row is hidden it does not change after a queue
  (the section chip says "Seed (paused)"; open the section to let it change again).
- **Swap Control** no longer grows to thousands of pixels after undo; new nodes store their shown height in Nodes 2.0.
- **Example workflows:** saved again with real node sizes, so no node lies on another one.
- Clear messages instead of raw errors in H3 Remake Prefix, H3 AI Request, NG Chunk Sampling and NG Resume Chunk.
- 57 checked findings in audio, sampling, crop / mask, file and QC nodes. New refusals: a mask with fewer frames than the
  clip, LoRA output names outside the loras folder, and HDR folders outside the media roots when other machines can
  reach the server. H3 QC Gate no longer counts soft mask edges as outside pixels.

### Fixed (L9.507, 2026-12-11) - this changes results
- **H3 Mask-Aware ControlNet gave a grey, destroyed picture.** Found with the first real H3 renders of this node. Two faults:
  1. `control_video` and `source_video` reached the model with width read as colour, so the hint was stripes. It also
     used over 40 GB of RAM for 22 frames at 768x768. **H3 Region Edit** uses the same code and is fixed too.
  2. Without inpainting, the visibility channel was filled with ones. H3 then drew a flat grey plate with the control on it.
     It is now zero, the same as ComfyUI's own node.
  Depth, HED and landmark lines now give clean video at strength 1. Nodes, inputs and saved workflows are unchanged, but the
  picture is different (it was broken). If you lowered `strength` to hide the fault, set it back to about 1.
- Inpaint mode fills the hole with mid-grey for Union 2.0 files, as ComfyUI does (it used black).
- README: first measured table of what steers a face in H3 (one clip). Face lines bring mouth and jaw, not skin folds.

### Fixed and added (L9.507, 2026-12-10)
- **H3 Swap Control says when the gate hides a found face.** Face Landmarks scores good faces about 0.2, under the 0.3
  gate, so the control was black and only a text report said so. The node now shows a red warning with a one-click fix
  (**Use gate 0.05**), and warns when drawn lines lie outside the mask. Pictures and masks of saved workflows are unchanged.
- **H3 Swap Control**: new scope `lower_face` (last in the list) and `jaw_drop_margin` (last input): the chin and lower
  cheeks may change, with room for the jaw to drop. The node shows what the last run drew.
- **H3 Detail Reinject**: `align` = `none (as before)` / `optical flow` / `landmarks` moves the plate's detail along with
  the face; an open mouth or a covered area keeps the generated picture. `plate_pose` and `generated_pose` are for
  `landmarks`. On two finished H3 renders `optical flow` kept the lips clean and raised the fold match
  of the lower face (0.28 to 0.37, 0.43 to 0.54); `none` could tear the lips.

### Added (L9.512, 2026-12-11)
- **H3 Subject Uncrop: colour lock.** New optional inputs at the end: `colour_lock` (off / match / match + edge), `lock_strength`, `hide_old_subject`, `steady_mask`, `check_view`, `time_smooth`, `ring_gap`, `ring_width`,
  `edge_reach`, `rim_colour_cleanup` (off); new last output `check_view`. Off (the default) runs the code from before, bit for bit. The controls
  only show while the lock is on. Maths in `mmx_utils/seam_lock.py`.

### Changed (D0.48 consolidation slice 11, 2026-12-07)
- **H3 Block Cache (T8) merged into H3 First-Block Cache** as the new mode `t8` (added last; existing presets,
  inputs and defaults unchanged). T8's `residual_diff_threshold`, `cache_device` and `verbose` are new optional
  inputs at the end with T8's defaults; `start_percent`, `end_percent`, `max_consecutive_hits` and `metric_stride`
  are shared (`metric_stride` max raised 16 -> 32 to hold T8 values). Mode `t8` runs the T8 cache unchanged. The
  `model` output keeps slot 0 (a `report` output follows). Saved workflows update on load (web/mmx_legacy_ids.js);
  API prompts naming `MiniMaxH3_BlockCacheT8` run on First-Block Cache mode `t8` (mmx_utils/legacy_ids.py).
  CPU golden: identical hit/miss pattern and bit-identical latents vs the old node on a 45-point settings sweep.

### Fixed (L7.142, 2026-12-07)
- **H3 Block Cache (T8) crashed on every cache hit** with ComfyUI core since 2026-11-10 (FinalLayer gained
  sigma / sample_sigmas / grids). The hit path now calls it the way core does; older cores keep the old call.

### Changed (D0.48 consolidation slice 2, 2026-12-07)
- **H3 Subject Crop (Advanced) merged into H3 Subject Crop.** Its dials are the new modes `tracked (advanced)` and
  `zoomed (advanced)`, and its `mask_threshold` is a new optional input at the end (default 0.1, what Subject Crop
  always used). Outputs are the same five. Saved workflows update on load (web/mmx_legacy_ids.js, every value kept);
  API prompts that still name `MiniMaxH3_SubjectCropAdvanced` run on Subject Crop (mmx_utils/legacy_ids.py).
  Tested bit-identical against the old nodes on CPU. Node count 244 -> 243.

### Fixed (masked replacement audit L8.28, 2026-11-26)
- **H3 Mask Prep / mask-to-token / Identity Fusion put mask frames in the wrong latent step.** The frame grouping
  restarted H3's 1,4,4,4,4 cycle at frame 5. Core counts it from frame 0: 0 | 1-4 | 5-8 | 9-12 | 13-16 | 17 | ...
  As a result, 4 of every 5 latent steps took mask frames that were up to 4 frames off, so a moving subject was
  regenerated in the wrong frames. The grid now matches core exactly (tested against core's own spans).
- **Per-Frame Denoise dropped a spatial noise mask.** The [1,1,T,h,w] mask from Set AV Noise Mask / Hard Keyframes
  was replaced by a whole-frame strength, so the background was regenerated too. It is now multiplied in.
  A mask that does not fit the latent is a plain error. Strength per latent step is now the mean over that step's
  frames on H3's grid.
- **H3 Masked Replace:**
  - A canvas-pixel mask is now reduced on H3's grid (max per latent step and per 32 px token). Before, core shrank
    it trilinearly, so thin strands vanished.
  - Crops shorter than the latent are now refused. Before, they were padded with the template's opening frames,
    with only a warning in the report.
- The pixel-frame count of a latent, used in messages, was wrong above 2 steps. It is now computed on H3's grid.
- Mask To Latent Space's report gives `grow_tokens` in the real pixel size.
- The six character-replacement workflows (`workflows/character_replacement/`) now set H3 Subject Uncrop to `protect = exact outside mask`. They were saved before that setting existed, so they loaded with "feathered box", where the model's background replaced the plate inside the crop box. Every pixel outside the head mask now stays the original, bit-exact.

### Added (2026-11-26)
- `tools/h3_vae_drift.py`: measures the H3 video VAE round trip on your footage. Reports colour shift per channel (red drift), softness, chunk-seam dips and out-of-range values over 1, 3 and 5 rounds, for several VAEs side by side (e.g. the original and H3-MT-VAE), and what colour_lock removes. Run it on a GPU: on a 16 GB CPU box the H3 VAE cannot finish one small encode.
- **H3 Open Regen (Regenerate + IC)** (`MiniMaxH3_OpenRegen`): one node regenerates a draft video. Draft frames and
  fps in; finished frames, soundtrack, refined latent and a report out.
  - `mode` switches between rdh9616's Regenerate recipe and slmonker's 2K IC recipe. Only the chosen recipe's inputs
    are shown.
  - Any size and aspect ratio on the 32 px grid, through `size_by` (megapixels / width / height / scale), `aspect`
    (source, presets, custom) and `fit`. The default keeps the draft's own ratio at about 3.7 MP.
  - The draft is encoded at its own ratio (768p area, nearest 32 px pair).
  - Two upscale passes run above 2K. The refine uses core's own sampler.
  - Decoding uses the core H3 VAE (default) or the fast decoder.
  - `colour_lock` (default on) matches each frame's colour and broad contrast back to the draft. Nothing is clamped.
- The 9 Regenerate STD and 5 Regenerate IC nodes moved to the menu category `MiniMax H3/DEPR`, with names prefixed
  `DEPR ·`. They stay registered, so saved workflows load unchanged.
- Ported from mo-akkakk's ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles 1.7.0 (MIT):
  - **Minimax H3 V2V Temporal Window & Spatial Tiles** (`MiniMaxH3_V2VWindows`): long and high-resolution V2V in
    windows and tiles. `prefix` carry puts the previous window's last frames into the next window, frozen, so the
    hand-off is exact.
  - **Minimax H3 Long Generation** (`MiniMaxH3_LongGeneration`).
  - **Minimax H3 Multi Guide** (`MiniMaxH3_MultiGuide`), with per-guide `until_step`.
  - **Minimax H3 Reference to Video HiRes** (`MiniMaxH3_ReferenceToVideoHiRes`): reference videos given to the model
    at the generation's size.
  - Upstream's own test script runs against the Suite copy (0 failures on core 0.46.3).
  - Suite addition: optional `start_frames` / `start_audio` (plus `vae` / `audio_vae`) on V2V and Long Generation.
    These frames are frozen at the start of the video, kept exactly, and continued from. Use it to extend a previous
    clip or to pin an exact first frame.

### Added (Open Regen: one pipeline, 2026-11-25)
- The H3 Open Regen nodes (rdh9616's Open-H3 Regenerate) now also run slmonker's Open-H3-Regenerate-2K-IC recipe, so
  STD and IC are one pipeline. New inputs, appended at the end with defaults that keep today's results:
  - **LoRA:** `speed_lora` / `speed_strength` and `sharp_lora` / `sharp_strength`, applied in the IC order
    (speed -> LMS Sharp -> `lora_name`). `lora_name` also takes the IC LoRA with Diffusers keys or ComfyUI keys.
  - **Sigmas:** `grid` = IC up3 / up4 / hf8 / custom, plus `custom_sigmas`.
  - **Prepare Draft:** `fps_map` = floor (the IC preprocessing), plus `min_real_frames` (IC: 113).
  - **Refine Latent:** `reference_latent` (the Reference to Video LATENT: the IC target, audio pinned), the
    `audio_mode` option "silence asset file (IC, 124 frames)", and `silence_file`.
- New example `workflows/h3_open_regen_ic_draft_to_2k_unified.json`: the IC draft-to-2K graph built on the Open Regen
  nodes, with Finish Frames.
- The five `MiniMaxH3_OpenRegenIC*` nodes stay registered for saved workflows. Their descriptions now point to the
  Open Regen IC options.
- The shipped STD and HDR example workflows save the new widgets with their default values. Their results are
  unchanged.

### Fixed (L9.290)
- Node panels refill when ComfyUI serves a node from its cache. A re-queue with unchanged inputs used to leave the
  window plan, seam drift, token grid, crop plan, drift curve, box trajectory and every text report empty after a
  page reload or tab switch, because core sends a cached node's result only for output nodes. The 44 non-output
  nodes that show a result now declare core's `has_intermediate_output` flag. Core then resends their last result at
  the end of a run that finishes, without running them again; an unwired node still never runs. The status strip
  says "cached" and then "cached · last result", and it explains when a stopped run left a panel empty. Node ids,
  inputs, outputs and defaults are unchanged. Design: docs/cached_node_panels_design.md.

### Fixed (L9.312)
- H3 Per-Frame Denoise: an incoming noise mask is now multiplied by the per-frame strength once, as its tooltip says.
  It was applied twice (mask x mask x strength), so a 0.5 mask with strength 0.5 gave 0.125 instead of 0.25. Saved
  workflows that feed this node a latent which already has a noise mask now get a weaker mask reduction (higher
  values) than before; without an incoming mask nothing changes.
- H3 Strongest Pose: `gap_fill` now works. A low-confidence gap longer than `gap_fill` frames (between two
  confident detections) keeps the detector's own x/y instead of being interpolated; 0 interpolates every gap. Before,
  every gap was interpolated whatever the value. Only `keypoints_json` changes (for points with score 0 inside such
  gaps); the hints image is unchanged because those points are not drawn.
- H3 Region Mask (painted mode): each frame now uses its own frame of `painted_mask`. Before, the first painted
  frame was applied to every frame. Saved workflows with a multi-frame painted mask change from frame 2 on; a
  single-frame mask behaves as before.
- H3 Region Mask: with no depth wired, `sky` is now the top of the frame and `ground` the bottom (a level, centred
  horizon, as the report says). They were swapped. Saved workflows that use sky or ground mode without depth get the
  opposite half from before; with depth wired nothing changes.
- H3 Track + Crop: `canvas_mode` auto_no_downscale now sizes the square canvas from the largest crop (rounded up
  to 32, 128-1344) and auto_capped_768 does the same but stops at 768, as in H3 Face Track Crop. Both always gave
  768x768 before. Saved workflows that use an auto mode get a different crop size (output frames and transform
  canvas) unless the largest crop rounds to 768.
- H3 Color Round-Trip QC: every frame is now checked, not only the first. `max_error` and `passed` cover the whole
  clip, `error_map` has one frame per input frame, the report names the frame with the largest error, and the
  "clamped to SDR" check reads the peak of the whole clip (a dark first frame in an HDR clip no longer fails it).
  Saved workflows with multi-frame input can now fail where they passed, and `error_map` returns more frames. Each
  extra frame costs one more OCIO round trip on the CPU.
- MiniMax H3 Vision: `REF_IMAGES` is now a list output (one IMAGE per reference), as in the original Promptor node.
  Before, it handed the whole Python list to the next node as a single image, which image nodes cannot use. A node
  wired to it now runs once per reference image unless it takes lists.
- Spectrum H3 Objective Media Capture (Sequential) and Capture Reset: they now re-run when the in-memory capture
  store they act on has changed, and are cached when it has not. Before, a Capture Reset queued again after a new
  capture could be served from cache and release nothing.

## 1.2.0 - 2026-11-23

### Fixed (replacement, round 2 - docs/PLAN_h3_replacement_quality.md s9)
- The six character-replacement workflows put the plate (`<Video 1>`) on the target grid: node 15 migrated in place
  to H3 Image + Reference to Video (same node ids); new `ref_video_fit` choice *target grid for <Video 1>, core canvas
  for the rest* keeps a driving clip on core's canvas (R5).
- H3 Temporal Subject Tracker: `masks` carries accepted masks only (T5); a precomputed track no longer loops at a
  review (T4); `reid_interval` 12 for new nodes and an appended `jump_2d` loss rule, off (T6); refuses a pick made in
  a window that does not start at frame 0 when the Selector gets the new `window_json` (T1).
- H3 Face Mask SAM: the report names rectangle-fallback frames; appended `sam_fallback` hold option (T7).
- H3 Subject Memory: appended `track_json` cuts approved frames to the subject (R3).
- H3 Identity Fusion Controller: stays on for the positive half under batched CFG (R7).
- Anchor Studio / Tracker: frames go to numpy through `.cpu()` (device scan L8.33).

### Added
- **H3 Prompt Writer** node (`MiniMaxH3_H3PromptWriter`, category `MiniMax H3/Prompt`; design
  `docs/PLAN_h3_prompt_writer_node.md`): the H3 Prompt Writer extension's prompt logic (MIT, ported) as a workflow node
  with image / video / image-sequence / audio sockets, eight modes, and any provider - offline template, local Hugging
  Face transformers (any repo id), local GGUF (child process), Ollama, OpenAI-compatible, OpenAI, Anthropic, Gemini.
  Official-format audit plus one repair pass. Prompt, negative and report outputs. Example workflow
  `workflows/h3_prompt_writer_reference.json`.
- Prompt Writer v2: its description points to the new node (no input change; saved workflows load unchanged).
- **Viggle Remake on H3** (category `MiniMax H3/Replace`; design `docs/PLAN_h3_replacement_quality.md`): H3 Remake
  Conditioning (Viggle), H3 Remake Keyframe Until, H3 Remake Noise, H3 Remake Prefix - ported from the reference
  nodes (Apache-2.0, CREDITS.md) - and **H3 Remake Replace**, the adapter from an approved anchor + a plate window to
  Remake conditioning in the window's own framing (zero offset), chunked by the Job Controller (anchor pinned on the
  first window, the accepted context held clean on later ones), with character, face / head and item / prop modes.
  Experimental: not run on H3 weights or the Remake LoRA.
- Workflows `workflows/replace/remake_character_replace.json`, `remake_head_face_replace.json`,
  `remake_item_replace.json` (job-chunked; Plate Restore puts the literal plate back outside the mask).
- `tools/h3_replace_bench.py`: re-entry identity drop and multi-shot identity spread (`--shots`, manifest
  `"cases"`), with the measure named (ArcFace when installed, otherwise masked colour histogram).
- H3 Image + Reference to Video: `image_batches` (appended, default `first image only` = unchanged) - `every image`
  makes each image of a reference batch its own `<Picture N>`; the report now says when images were left out.

### Fixed
- **Zero offset on V2V** (owner order 2026-11-23; `docs/PLAN_h3_zero_offset.md`, bench `tools/h3_zero_offset_bench.py`):
  - Subject Uncrop / Plate Restore / Stitch Back: a decode that the H3 VAE cut to a multiple of 16 is put back at
    core's offset with the margins from the plate instead of being stretched into the box (5.02 px -> 0.0005 px).
    Subject Crop records the crop size in each box (`metadata.mmx_crop_size`) and says so in its report.
  - Lanczos resizes (Subject Crop / Uncrop, Source AV bridge, Motion Context, AV noise mask) run in float: core's went
    through 8-bit PIL (HDR clipped at 1.0, 256 levels; 129.5/255 -> 7/255 on an HDR plate).
  - Mask Prep and Mask To Latent Space reduce masks that are off the 16 px grid on the cells the VAE actually encodes
    (182 / 118 masked cells left "keep" -> 0). On-grid masks are unchanged.
  - Detail Reinject combines the generated low band with the plate's high band (the detail was counted twice: an
    unchanged region came back 8.8/255 different and 0.43 px moved -> 0.025/255, 0 px).
  - Source AV Latent, Masked Replace and the native audio lock pad the soundtrack to whole 1/40 s ticks before the
    audio VAE: core cut up to 12.5 ms off the head (8.3 ms for 121 frames).
  - The OpenCV fast paths of mask dilate / grow move a mask to the CPU before `.numpy()`.
  - Subject Crop: appended optional `bboxes` / `bboxes_first_frame` - crop at given boxes, one plan for a whole job
    (each window planned on its own moved the crop between segments).
  - Face Stitch no longer fades the face out for one missed detection (the old face ghosted through ~9 frames).
  - Temporal Subject Tracker keeps the soft mask edge until the plate-size matte (4K edge error 8.0 -> 2.6 px).
  - Matte Chatter's dropout bridge uses 1 byte per cell instead of 9 (bit-exact).
  - H3 Frame Handles: appended `handles` output + optional `undo_handles` input - a second Frame Handles after the
    model removes exactly the frames and sound the first one added (L8.56). The full-spine and masked-face workflows
    now trim back before Create Video: the delivered clip starts on the plate's first frame.
  - H3 Remake resizes references in float (no 8-bit rounding, HDR above 1.0 kept) (L8.57).
- H3 Subject Memory: the approved anchor (H3 Anchor Approval) is now in its `anchors` output, as Approval promised,
  without routing Approval's bank (R2).
- H3 Identity Fusion Controller: a pixel-frame mask is reduced with H3's own frame groups, so a frame where the head
  enters or leaves is no longer dropped (R6).
- H3 Temporal Subject Tracker: refuses a subject picked on a frame other than 0 instead of putting that mask on frame
  0 and tracking the wrong spot (T1).
- H3 Face Track + Crop: with an identity anchor, a lone face that is not the performer (an extra while the performer
  is out of frame) and a first-frame face below `identity_threshold` are no longer taken; a connected
  `identity_reference` that cannot run (insightface missing) is an error instead of silently ignored; the report
  says whether identity was on (T2, T3).
- Compact-node layout engine: a node removed right after it was created (paste then undo, a script that adds and
  removes) is no longer kept alive by the engine (about 185 KB each, measured in CNP). Same fix as CNP's engine (L9.01).

## 1.1.0 - 2026-11-17

### Added
- **HDR** (owner order A29; category `MiniMax H3/HDR`, 18 nodes; how-to `docs/HDR_HOWTO.md`, workflows
  `workflows/hdr/`):
  - `mmx_utils/hdr_math.py`: the single source of truth for every HDR encode / decode (ported from
    ComfyUI-H3HDR-Test; default `diffhdr_log_16384`), plus sRGB, PQ, gamut (Rec.709 / Rec.2020 / ACEScg), the
    editable VAE bias table, soft-shoulder preview, clip masks and the guided gain-map join.
  - Inference and I/O: HDR Log Encode / Decode, Bias Correct, Gamut Convert, Clip Mask, Gain Map Join, HDR Prompt,
    Tonemap Preview, Load / Save EXR Sequence (half or float, ZIP, never clamped), Save Log 16-bit (PNG / TIFF),
    Save HDR10 (HEVC 10-bit, PQ, BT.2020, mastering metadata), Eval Report.
  - Dataset and training: Fetch Poly Haven, Fetch Hugging Face (size cap), HDRI -> Clips, Make Pairs, Train IC-LoRA
    (ai-toolkit `minimax_h3_ref2va`, SDR as reference video, loss on the target only). They run as background jobs
    with progress, cancel and skip-what-is-done; a jobs panel shows the log and the loss curve.
  - Workflows: (a) SDR -> HDR EXR, (b) + Regenerate 4K gain-map join, (c) dataset build, (d) training, (e) eval.
- **Open-H3 Regenerate STD** (9 nodes) and **Open-H3 Regenerate 2K IC** (5 nodes), two distinct pipelines.
- `__version__`, `pyproject.toml`, this changelog.

### Changed
- H3 Latent Upscale (Model) accepts a plain H3 video latent (from VAE Encode).

### Tested / not tested
- Tested here on synthetic data (CPU): log round trip < 1e-4 relative from 2^-10 to 16384, EXR keeps values > 1 (cv2
  and OpenImageIO), bias table, gamut, PQ / HDR10 tags, gain-map join, job cancel / resume / skip, workflow wiring.
- Not tested here: the real H3 model, the HDR LoRA, a GPU, real downloads, a real training run; picture quality is
  not verified.

### Compatibility
- No existing node was renamed or removed; saved workflows load unchanged. 196 nodes registered.

## 1.0.0 - before 2026-11-16

The Suite as it stood before versioning (164 nodes), unversioned.
