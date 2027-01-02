# ComfyUI-MiniMaxSuite — H3 geometric spine + sampling guards
> **Recent changes (2027-01-02).** **H3 QC**: every check, report and compare node of the Suite in one node. Pick a mode (picture, HDR, sound, before a render, files, job, benchmark) and only its inputs are shown. New: one verdict, one `on_fail` choice (report only / stop the run / block what follows), HDR clips are measured on a view made for measuring, lips are checked per face, and "hdr: range and detail" says whether a clip has real range (an 8-bit picture made brighter with a plain gain or curve does not pass; a gain that differs from pixel to pixel, grain, a resize or a VAE pass hides the 8-bit steps, so such a picture can pass; it cannot tell captured light from generated light). **It is an output node: it runs at every queue together with everything before it, even when nothing is wired to its outputs, so a check can start a whole render. Bypass the node = off.** The node shows the older nodes' panels (chart, colour cards, gate). The 23 older nodes moved to `MiniMax H3/DEPR/QC`, marked deprecated; saved workflows load them as before, and they work as before but for the two cases below. Two of the older nodes are stricter in one case each: H3 Job Commit refuses a `qc_report` that is not a segment verdict, and H3 QC Gate with `diff_max` above 0 stops on a `diff_report` that holds no difference (it passed before). UNIT TESTED on CPU; the lip mode needs Google GNM and was only tested with a stand-in.

> **Recent changes (2026-12-29, L9.685).** **H3 Film Grain Match** and the grain in **H3 Plate Restore** now read the plate's grain on smooth areas only. Texture (stone, hair, cloth) was read as grain, so patches came back too grainy. On three real plates the added grain went from 2.0x, 2.3x and 1.2x the plate's own to 1.7x, 1.5x and 1.1x. Results look slightly less grainy than before; use `strength` to taste.

> **Recent changes (2026-12-29, L9.420).** Small faces. **H3 Face Stitch Back** (and **H3 Stitch Back**): a large crop pasted into a small face is now filtered as it shrinks, so its fine detail no longer comes back several times too strong and shimmers; an edit lands within 0.05 px. **H3 Face Track + Crop**: the crop no longer lags behind a moving face at the first and last frames, and a face larger than the canvas is shrunk without aliasing. **H3 Face Stitch Back** has a new last output, `paste_mask`, for H3 Film Grain Match's `mask`.

> **Recent changes (2026-12-29, L9.485).** **H3 Face Track + Crop**: the built-in YuNet face detector now ships with the pack (OpenCV Zoo, MIT, 230 KB), so the node works on a fresh install without a file in `models/`. Clearer messages when `stitch_json`, `bridge_info` or a metrics input is wired to the wrong output, when RAFT cannot be downloaded, and when an HDR dataset job fails.

> **Recent changes (2026-12-29, L9.683).** HDR with ACES plates. **H3 HDR Save EXR Sequence**: new `colour_space` (converts to ACEScg / ACES2065-1 and tags the file) and `undo_aces_view` (for SDR clips Nuke wrote as ACES "Output - Rec.709"; without it the result is about 1 stop too dark in the shadows). **H3 HDR Load EXR Sequence**: new `colour_space` converts ACES plates to linear Rec.709. Defaults are unchanged. On one real shot the median error against the ACES plate went from -1.04 to +0.01 stops in the shadows and from -0.36 to -0.02 in the midtones.
> **Recent changes (2026-12-23, L9.645).** **H3 Subject Crop**: with `bboxes` connected you can now crop a 1-frame reference image while `masks` carries the whole clip; the mask frame at `bboxes_first_frame` is used (a 1-frame mask is used for every frame). Without `bboxes` the frame counts must still match. UNIT TESTED.
> **Recent changes (2026-12-23, L9.468).** **H3 Prompt Writer** also sends its report and `BRIEF_JSON` to the node as UI data (resent on a cache hit), so the node can show them after a run. Outputs are unchanged. UNIT TESTED.
> **Recent changes (2026-12-22, L9.468 round 3).** **H3 Image + Reference to Video**: new optional input (appended last) `reference_strength` (default 1.0 = unchanged: nothing is written, outputs are byte-identical to the previous main in 5 CPU probe setups). EXPERIMENTAL: below 1.0 it sets core's `minimax_visual_cond_noise_aug` (aug = 0.999 x strength), which mixes noise into the visual condition latents so the references steer less. It is GLOBAL: first/last-frame keyframes are weakened too and get a lower timestep label (max(t, aug)); it can only weaken, never boost. A later **H3 Split Upscale** with temporal anchors overrides it on the chunks after the first and warns, naming both nodes. Not GPU A/B tested; no image-quality claim.

> **Recent changes (2026-12-22, L9.468 round 2).** Opt-in additions; outputs at default settings are unchanged (72 seeded CPU cases give byte-identical outputs vs the previous main). **H3 Prompt Writer**: new optional inputs (appended last) `prompt_structure` (`direct (as before)` / `brief -> JSON -> prompt`: the brief is first split into JSON with subjects, `<Picture N>` bindings, timed action beats, camera, light / colour, sound and NegPiP negatives, then the prompt is written from it), `clip` (for the new provider `core CLIP (connected text encoder)`: the H3 text encoder you already loaded writes the prompt, no extra download; without a CLIP it tells you what to connect) and `audit_conditioning` (warns when the prompt names pictures but no reference latent is attached because no VAE is connected). New output appended last: `BRIEF_JSON`. **Tagged Reference to Video**: the report now warns about references the prompt never names and `<Picture N>` tags with no reference behind them; nothing sent changes. Brief check (CPU, template + mocked model): every brief element found in the prompt with `brief -> JSON -> prompt` (1.0 vs 0.82 direct). No image-quality claim: not GPU A/B tested.

> **Recent changes (2026-12-22, L9.450 batch 2).** Two opt-in, experimental additions; outputs at default settings are unchanged (seeded CPU runs give identical tensors and reports). **H3 Identity Fusion Controller**: new optional inputs (appended last) `reference_angles` (tag each identity picture, e.g. `front, 3/4, profile`), `head_pose` (POSE_KEYPOINT) or `head_pose_json` (per-frame yaw/pitch in degrees) and `pose_sharpness_deg` (default 30) weight each latent frame toward the identity picture whose angle matches the head pose, keeping the total identity weight about the same. **H3 Quality A/B**: new optional `golden_mode` (`off` / `record golden` / `compare to golden`), `golden_path` (a .json under the output folder; recording never overwrites) and `golden_tolerance_pct` (default 5), and two new outputs appended last, `golden_pass` and `golden_report`, for regression checks against a stored golden run. No image-quality claim: not GPU A/B tested.

> **Recent changes (2026-12-22, L9.413 + L9.633).** New panels (front end by Neon): H3 Color QC, Color Round-Trip QC and Quality A/B get a Pin A / Diff B metric panel; Script Split, Multishot Sampler and the Directors get a shot-card storyboard editor; DCC Bridge gets a HUD with Blender/Houdini/Maya/Nuke presets and AOV chips. Color QC, Quality A/B and DCC Bridge now send their metrics, verdict and load report with each run, so these panels fill by themselves without pasting JSON. Node outputs are unchanged.

> **Recent changes (2026-12-22, L9.525 rounds 3-6).** The Stop button now also interrupts the video encode/decode and movie-assembly loops, the latent upscaler (per time chunk and tile), EXR read/write, OCIO batches, colour match, gain-map join, dithering, plate restore and the lean VAE attention layer (per latent frame), plus other measured slow loops. On Stop, half-written movies are removed and ffmpeg/video writers are closed. Outputs are unchanged when Stop is not pressed (seeded CPU runs give identical tensors). Full test suite on CPU: 0 new failures.

> **Recent changes (2026-12-21, L9.525 follow-up).** The Stop button now also interrupts 41 more heavy loops in 28 files, including loops whose work sits in a helper (face detection, detail match, pixel repair, film grain, previews) and the video/image loaders that caught Stop by mistake. The per-file Stop helper looks up ComfyUI once and caches it (under 1 µs per call). Outputs are unchanged: every changed file equals the previous code minus the inserted checks, and seeded CPU runs give identical tensors. Full test suite: 0 new failures.

> **Recent changes (2026-12-21, L9.525).** The Stop button now interrupts 54 more heavy per-frame, chunk, tile and segment loops in 38 files (one check per iteration, about 1 µs). Outputs are unchanged: every changed file equals the previous code minus the inserted checks, and seeded CPU runs give identical tensors. Full test suite: 0 new failures.

> **Recent changes (2026-12-21, L9.608 follow-up).** Saved-workflow defaults restored. H3 Swap Control: `render_style` defaults to `swap_lines` again for saved and API workflows; new nodes added in the UI still start on `openpose_dots`. H3 Remake Conditioning: on the Viggle 16:9 canvas the source is resized with bicubic again, matching the reference exactly; other aspect ratios keep 32-bit float Lanczos. `ref_short_edge` 0 again encodes the pictures at the canvas short edge; set a value such as 2048 to keep native detail.

> **Recent changes (2026-12-21, L9.608).** Cross-check fixes on the Remake, Swap Control and H3 image nodes. Keystone Context Guard and Full-Body Face Refine Prep/Stitch now register, and any node spec that fails to load is named in the load errors. Remake: Join `detail_match` reads the anchor frame and keeps HDR; a pinned plate-sized anchor without bboxes again stops with "connect its bboxes"; VRAM is freed with core `free_memory` instead of unloading every model; the "anchor differs strongly" warning looks only outside the edit mask. Swap Control applies its 0.05 fallback gate only to frames that fail `confidence_gate`. H3 Image T2I / Edit Pro: the text scale is applied once (it compounded over 24 blocks), the differential release takes effect, the edit region is re-detected on a new run, resizers keep HDR (float Lanczos). Default outputs of T2I Pro and Edit Pro change; not GPU A/B verified.

> **Recent changes (2026-12-21, L9.597 + L9.594).** Open Regen and V2V Windows group their always-visible settings into sections (layout only; inputs unchanged). The HDR viewer cache now keeps its own copy of the frame (a frame of a long IMAGE batch no longer keeps the whole batch in memory), and Log Decode, Gain Map Join and Tonemap Preview all publish their frame under the same `latest` / `node:<id>` keys.

> **Recent changes (2026-12-21, L9.588).** **H3 Remake: tail padding and reference-size warnings.** `tail_pad` (appended last on Remake Conditioning and Remake Replace; default `repeat` = the old behaviour) chooses how a clip shorter than the window is filled. Conditioning now warns in its report when `ref_short_edge` is smaller than the canvas short edge (the reference would be upscaled), and Keyframe Until warns when its schedule never reaches the sampler steps. Warnings are text only; outputs at default settings are unchanged. Join keeps the existing `detail_match`.

> **Recent changes (2026-11-29).** Example workflows corrected (TrackCrop widget order, HybridExtract edge margin). Shared Vue-rebind and video-probe code synced from the canonical copy. Full test suite green.

GPL-3.0 node pack (see `LICENSE`) for MiniMax H3 production workflows (V3 `io.ComfyNode` API).

> **Recent changes (2026-11-30).** New **H3 Frame-Count Schedule** (MiniMax H3/Sampling): steps and shift_video from the clip length for base / turbo / refine, plus a megapixel budget check. The values are the Varanasi R&D doc's starting points, not measured; the node only outputs numbers.

> **Recent changes (2026-12-17, L9.574).** **H3 Plate Restore scales Subject Crop boxes** to `original_images` when it is another resolution than the plate Subject Crop ran on (same rule as Subject Uncrop), and the report warns when the plate and `original_images` have different aspect ratios. Same size or no plate size: output unchanged. Full test suite on Linux: 0 new failures.

> **Recent changes (2026-12-17, L9.569).** **H3 Remake works at any resolution and aspect ratio**: the new `canvas_mode` input (last, default `preserve_aspect`) keeps the source aspect instead of forcing the Viggle 16:9 canvas; clips within 3% of 16:9 keep the legacy Viggle canvas, and `viggle_16_9 (legacy)` restores the old behaviour. `short_edge` 0 means native size (long side capped at 4096). An anchor image larger than the video is no longer misread: Subject Crop boxes carry their plate size and are scaled to the anchor, and a box wholly outside raises a clear error instead of being guessed. Subject Uncrop scales the boxes the same way. Full test suite on Linux: 0 new failures, 43 fixed.

> **Recent changes (2026-12-17, L9.564).** **Subject Crop skin pass**: HDR plates keep values above 1.0 (the ceiling follows the plate, so SDR plates stay clamped against Lanczos ringing); `skin_strength` 0 returns the frame unchanged and skips RAFT, pyramids and grain; the plate is staged on the GPU one box at a time with a CPU fallback on out-of-memory, and the retry returns on the input device; the colour-lock path also warns when frame counts differ. Full test suite on Linux: 0 new failures, 5 fixed.

## Nodes

Full list with every setting explained: [`NODE_REFERENCE.md`](NODE_REFERENCE.md).

Every node shows its stage, its run status and H3 errors in plain English. That status follows the node inside (nested) subgraphs too: the server names such a node `outer:inner`, and the root graph alone never finds it.

| Node | Role |
|------|------|
| **H3 Frame Handles** (N7) | Editorial head/tail handles + H3/WAN/LTX2 grid padding; audio resync |
| **H3 Track + Crop** (N1) | TV/L1 crop planner; `crops` + `H3_TRANSFORM` |
| **H3 Control Hints** (N3) | Crop-space canny / passthrough hints (feed core's Apply MiniMax H3 Fun ControlNet, or H3 Mask-Aware ControlNet below) |
| **H3 Mask Prep** (N2) | Video-side latent mask |
| **H3 Masked Replace** (N4) | Inject crops + `noise_mask` NestedTensor (lipsync via audio lock) |
| **H3 Stitch Back** (N5) | Inverse affine paste; exterior = literal plate |
| **H3 Detail Reinject** (N6) | Plate texture transfer inside mask |
| **H3 Protected Layer Guard** (P10) | Fail if protected DiT blocks / FinalLayer paths are patched |
| **H3 Accelerator Conflict** (P11) | Fail on incompatible cache stacks; passes MODEL through |
| **H3 Legal Scheduler** (P3) | Validate sigma schedule; rejects SplitSigmas |
| **H3 Sigma Shift (Ratio Locked)** (P1) | ModelSamplingAV with video/audio ratio lock (default 4 = 12/3) |
| **H3 Per-Frame Denoise** (P6) | Face-size-driven per-frame noise_mask strength |
| **H3 First-Block Cache**, mode `t8` (P9) | Former H3 Block Cache (T8): dual-metric F1B0 block cache; `cache_device` default `cpu`. Old T8 nodes and API prompts migrate automatically (D0.48 slice 11) |
| **H3 Sigma Inspector** (P2) | Read-only σ table report (no JS plot in this slice) |
| **H3 OCIO Bridge** (I1) | Scene-linear ↔ display via OCIO (HDR-safe, no clamp) |
| **H3 Color Round-Trip QC** (W4) | Display round-trip error probe with HDR gate |
| **H3 Strongest Pose** (N8) | ViTPose-H plate detect → crop warp pose hints. The YOLO + ViTPose ONNX code ships in the pack (`mmx_vendor/wap_pose`); WanAnimatePreprocessV2 is not needed. Weights: `models/detection/vitpose_h_wholebody_model.onnx` (+ `yolov10m.onnx`) |
| **H3 Temporal Depth** (N9) | Depth hints (passthrough default) + optional normals. Model backends download weights only with `allow_download` (last input, off by default) |
| **H3 Drift QC** (N11) | Exterior-only RAFT drift gate |
| **H3 Region Mask** (N10) | Depth-horizon or painted region MASK for N2 spine |
| **H3 Family Presets** (N12) | Six-section prompt (#14) + style DNA (#16) |
| **H3 Edit Validator** (N13) | Pre-flight gate (#8) — mask_required, grid, drift |
| **H3 DCC Bridge** (N14) | External EXR sim ingest (no solver) |
| **H3 Pose Puppeteer** (N15) | Driving pose → motion hints; rig_type pose_only = clean pose for Apply MiniMax H3 Fun ControlNet (other rigs blend the pose over the character plate, no retarget) |
| **H3 HDR Roundtrip** (N16) | OCIO view↔scene with HDR tag propagation |
| **H3 Hybrid HDR LoRA** | Apply extracted HDR LoRA to Ref2VA (constant strength, or sigma-scheduled in one run: experimental) |
| **H3 Hybrid HDR Extract** | Extract LoRA from Ref2VA/FL2VA/Singularity triple on GPU box |
| **H3 QC** | All checks, reports and comparisons in one node, by mode. Runs at every queue; bypass = off |
| **H3 Color QC** | Hasler-Süsstrunk + luma DR + texture/flicker for Hybrid A/B |

N1 is a **planner**, not a detector — wire `subject_mask` and/or `bboxes_json`.

## Long video without loading it whole: H3 Media Probe + H3 Frame Window Reader (A20 Phase 1)

The first media nodes of the A20 plan.

- **H3 Media Probe** reads a video's frame count, frame rate (constant or variable), size, rotation, colour tags and
  audio without decoding the pictures, and hands on a lazy handle.
  - Connect core **Load Video**: upload and file choice stay core's, and its trim and crop are honoured.
  - Or connect a `C2C_VIDEO` handle from CustomNodePacks' Load Video (C2C).
- **H3 Frame Window Reader** decodes only a window: `start`, `count`, plus `lookbehind` / `lookahead` handles for a
  tracker.
  - It checks free memory first; a window that does not fit fails in words, with the count that would.
  - `window_json` (contract `h3.frame_window` v1) gives every row's source frame and exact presentation time,
    variable frame rate included, and which rows are the window itself (`core_slice`; `core_start` / `core_count`).
  - `audio` (2026-11-02) is the sound of exactly the frames it read, handles included. A job window's held head
    frames get silence first. With `step` > 1 it is silence (every Nth frame has no single stretch of sound). Feed it
    to Source AV Latent so the generation hears the plate's own sound, or, for lip sync, the new one.

```
Load Video ──VIDEO──► H3 Media Probe ──media──► H3 Frame Window Reader ──images──► …
                                                                    └─window_json─► (frame map for later stages)
```

**H3 Timeline Mapper** builds the frame ledger (contract `h3.frame_ledger` v1): which source frame every output frame
shows after trim, reverse and frame-rate conversion, numbered from `offset`, plus a planner's segments (each with
its own padding, overlap, context and accepted range). It moves no pixels: images, masks and audio read the same
map, so a reverse or a retime applies to every frame-indexed signal at once. Its `report` shows the first and last
rows and any gap or overlap between accepted ranges.

**H3 Shot Boundary Analyzer** finds the shots: hard cuts with a confidence, dips to black / white when asked, a
minimum shot length, manual add / remove, and a contact sheet of every shot's first frame (`shots_json`, contract
`h3.shot_manifest` v1; with `window_json` the shots are also given in source frames). It uses PySceneDetect when
installed and the dependency-free colour-histogram detector otherwise (the manifest says which). Latent context
should not cross a cut: the manifest says so for later stages.

**H3 Sequence Auditor** checks an image sequence before anything renders from it: missing frames, identical
frames, unreadable or empty files and frames of another size, against an expected range and size. It reads only
file headers (OpenImageIO, else PIL), decodes a few frames for a contact sheet, and gives `valid_ranges` in
`manifest_json` (contract `h3.sequence_manifest` v1) plus a plain report. Give it a pattern (`shot.####.exr`,
`%04d`, `@@@@`, `$F4`), a folder, or one frame of the sequence.

**H3 Segment Writer** + **H3 Sequence Assembler**: a long job never holds the whole video.
- Each run writes its segment as one file (`seg_00012.mp4` + a `.json` note) in a job folder inside ComfyUI's
  output folder. Codecs: h264, ProRes 422 HQ 10-bit or FFV1 lossless; BT.709-tagged; written through a
  `.partial` name, so a crash never leaves half a file.
- The assembler joins the segments in number order by remuxing: no decoding, no re-encoding, one packet in
  memory. A missing segment number stops it unless `allow_gaps`.

**H3 Media Conform** conforms the lazy handle and stays lazy (nothing is decoded):
- a source range;
- a constant frame rate, judged on the file's real timestamps so variable-rate clips come out right. An image
  sequence is timed by its frame NUMBERS, so a gap in the numbers is time that passed and later frames do not slip
  early;
- a size: fit / fill (centre crop) / exact, optionally a multiple of N.
Its `ledger_json` names the source frame of every output frame. Colour tags pass through unchanged; colour and
HDR conversion is a later stage.

**A new soundtrack (`audio`, 2026-11-02, for lip sync).** Connect a sound and it replaces the plate's own sound.
- It starts at the first kept frame and lasts exactly as long as the kept frames. A longer sound is cut, a shorter
  one is padded with silence, and the report says which.
- The video is copied packet for packet (no re-encode) into `output/h3_media/`, with the new sound beside it. Every
  frame window and a job's final movie then carry the new sound.
- The same plate and sound reuse the copy.
- It works for video files only; an image sequence must become a video first.

**H3 Proxy Manager** writes a smaller copy of the lazy video and hands it back as a lazy handle.
- Sizes: 1/2, 1/4, 1/8 or custom. Codecs: h264, ProRes 10-bit or FFV1 lossless. The selection's audio can be kept.
- It writes into `<job_dir>/proxies/` inside the output folder.
- Proxies are cached: the same source (file, selection, crop, size, layer) with the same settings is reused, never
  re-encoded. A changed source makes a new proxy.
- Its `source_map` takes proxy frames and coordinates back to the source.

**H3 Sequence Diff** compares two versions frame by frame.
- Methods: pixel difference, block SSIM, or multi-scale SSIM on luma. Multi-scale SSIM is a structural measure, not a
  learned perceptual metric.
- It can compare inside a mask, and can pair frames by their frame maps (the same source frame number).
- It streams both inputs in chunks.
- Outputs: heatmaps of the worst frames, a numeric report, the changed intervals (in frame numbers) and a flicker
  graph.

**H3 Review Package** writes a review folder:
- `review.html`, self-contained: an A/B wipe per frame, difference heatmaps, QC markers and notes. All text is
  escaped;
- a contact sheet with frame numbers and timecode;
- an A | B side-by-side movie;
- a manifest with a sha256 for every file.

**H3 Shot Publisher** publishes rendered media into `publish/<show>/<seq>/<shot>/<task>/v###/`.
- Each version is reserved atomically, so two publishes never share one.
- Stage: wip / review / final. `require_qc = pass` refuses without a passing QC.
- It never overwrites another version, and verifies every copy by sha256.
- Every path stays inside ComfyUI's output folder.

They run on this pack's own copy of the C2C shared engine (`mmx_vendor/c2c_core`, Apache-2.0, kept byte-identical to
CustomNodePacks' by a sync check; see `mmx_vendor/VENDORED.md`). CustomNodePacks is not needed.

With CustomNodePacks installed, its **Load Video (C2C)** also loads stills, EXRs (any layer) and image / EXR
sequences (2026-11-01). Its `video` output plugs straight into H3 Media Probe (`c2c_video`) or H3 Frame Window
Reader (`media`):
- a single still becomes a one-frame source;
- a sequence keeps its own frame numbers (Load Video's `frame_map`).

This was checked live on core 0.39 with frontend 1.53.10.

## One click runs a whole job: H3 Task Spec -> Segment Planner -> Job Controller -> QC Gate -> Job Commit (2026-11-01)

A long H3 job is planned once and then runs by itself. You no longer queue every segment.

- **H3 Task Spec** says what the job is:
  - the task (edit a plate, or generate);
  - the frame range;
  - the segment length on the H3 grid (17k + 5);
  - the context frames each segment continues from, the cross-fade and the tracking handles;
  - seed, retries, the approval policy, auto-continue and the delivery codec.

  It fingerprints the plate, the prompt and the references, so changing one later redoes only the segments that
  used it.
- **H3 Compatibility Validator** checks it before anything runs: the 17k + 5 grid, sizes in multiples of 32, 24 fps,
  the range inside the plate, and the context length. The reasons are given in words.
- **H3 Segment Planner** splits the range into segments. Continuation context, cross-fade, tracking handles and grid
  padding stay separate. The accepted ranges tile the range exactly, and the planner checks this.
- **H3 Job Controller** opens the job (on disk under `output/h3_jobs/<job>/`) and hands each run its next segment:
  the plate window, the seed and the context frames. It also applies your actions: pause, resume, cancel, approve or
  reject a held segment, retry a segment with a new seed, roll back, generate an alternate take of an accepted segment (kept beside the chosen one), choose another take (only the segments after it are redone).
  - Its `context_latent` comes from the previous segment only when that segment generated nothing past its accepted
    end. With a blend tail (or grid padding), the latent's last steps would be out of step with the accepted
    frames. In that case the pixel context is used and the status says so (2026-11-03).
- **H3 Face Track Crop / Face Mask SAM** place the face's paste mask and SAM prompts where the face is in its crop.
  This holds even near a frame edge, where the crop box cannot stay centred on the face (fixed 2026-11-03).
- Fixed 2026-11-05:
  - **H3 Task Spec / Shot Planner**: a 23.976 (29.97, 59.94 ...) shot plan matches a 23.976 plate. The planner
    stored 2997/125 while the plate reports 24000/1001, so the plan was refused.
  - **H3 Face Stitch**: the feather width is worked out per frame (it changed only every 32 frames or so, at
    memory-sized chunk boundaries). A plate of another size than the crops' transform is refused with a message.
  - **Detail Tone Lock**: a refined batch with another number of frames than the source is refused (it silently
    used refined frame 0 everywhere). One refined frame still applies to all.
  - **Prepare Continuation**: an overlap as long as the new segment is refused (nothing new would be generated).
  - **Load Context Latent / H3 Reference Bank**: on a server reachable from other machines (`--listen`), files must
    be inside the C2C media roots, as for C2C Load Video. A local server reads any path, as before.
- **H3 QC Gate** judges the segment:
  - frame count;
  - finite values;
  - no black frames;
  - not frozen;
  - it continues the accepted frames;
  - optionally its difference from the source;
  - optionally its scene's colour (with H3 Subject Memory, below).
- **H3 Job Commit** records the result, by the QC verdict and the approval policy:
  - **accept**: the frames are kept as 16-bit PNGs numbered by global frame;
  - **retry**: with a new seed, up to `max_retries`;
  - **hold for review**.

  When every segment is accepted it assembles the movie from the chosen takes. With auto-continue it queues the next
  run itself, through ComfyUI's own `/prompt`. It stops when the job is paused, cancelled, waiting for review or
  complete, after `max_auto_runs` runs in a chain, or when `H3_AUTO_CONTINUE=0`. The queued runs report to the
  browser tab that clicked, so you see every segment's progress, previews and status there.
- The job file keeps every state change, each segment's attempts (seed, QC, outputs with sha256), the takes and the
  retry history.
  - A run that dies mid-segment is retried on the next click.
  - An assembly that dies is finished on the next click.
  - A rejected segment is never used as continuation context.

### Job status over HTTP (read only, 2026-12-08)

Two routes show the jobs under `output/h3_jobs`: `GET /mmx/h3/jobs` lists them newest first, and `GET /mmx/h3/jobs/{name}` shows one job: state, segments, last accepted segment, lock, retries, QC summary and outputs (id, sha256, size). Opening a job never writes to it. Paths are shown relative to the job folder and secret-looking values are replaced with `<redacted>`. Add `?since=<token>` to get `{"unchanged": true}` when nothing changed. Only requests from this machine are answered; set `MMX_H3_DASHBOARD_REMOTE=1` to allow others. The **H3 Jobs** sidebar tab shows them: job list, status, stage and segment timelines. It never reads your graph. When the server saves a job it sends a small `mmx.h3.job` event, and an open tab refreshes that job at once with one request. Polling is now only a fallback: a running job that has sent no event for 10 s is checked every 3 s, any other job every 8 s, and nothing is requested while the tab is closed. Click a segment bar to see its attempts (seed, QC verdict and score, reason), takes, retry history and plan settings. **Job details** shows the reference bank, the job configuration and crash recoveries. Server side of actions (L9.99, 2026-12-16): `POST /mmx/h3/jobs/{name}/action` pauses, resumes, starts, cancels, approves or rejects a held segment, redoes a segment, picks a take or an alternate. A stale page gets HTTP 409 with a plain-English reason, and the job is never written by two writers at once. `GET .../frame` and `GET .../ref/{i}` serve thumbnails 48-960 px wide (at most 2 decoded at once), and `GET /mmx/h3/resources` reports GPU and RAM. The same local-only rule applies. The tab's buttons and the Job Controller panel that use these routes arrive with the front-end update.

## Long generative video: shots, references, subject memory (2026-11-01)

The same job, generated from prompts with no source plate, in shots. It still runs from one click.

- **H3 Shot Planner** turns a prompt timeline into shots, one shot per line:

  ```
  4 | a lighthouse keeper climbs the spiral stairs at dusk | cut
  3 | she reaches the lamp room and looks out to sea | continue
  4 | a storm rolls in over the dark water | dissolve 12
  ```

  - `seconds | prompt | transition` is the format.
  - The transition is the one INTO the shot:
    - **cut** (the default) starts a new scene, and no continuation context crosses it;
    - **continue** keeps the take going with a new prompt;
    - **dissolve N** cross-fades N frames with the end of the previous shot.
  - JSON with the same fields works too.
  - Bad lines are refused, naming the line.
- **H3 Task Spec** takes the plan on `shot_plan`. The shots set the length (leave `count` at 0). Each segment gets
  its shot's prompt, with the Task Spec's `prompt` as a prefix shared by every shot. The Job Controller's new
  `prompt` output carries it to your text encoder.
- **Editing a shot.** Change a shot's prompt and run again: only that shot's segments are generated again, plus
  any `continue` shots that follow it. Shots after a cut or a dissolve are kept.
- **A dissolve needs room.** The last segment of the shot before a dissolve keeps generating past the shot's end,
  and those frames are kept as its tail. The assembly cross-fades them with the new shot's first frames, linearly.
  The extra frames come from that segment's grid padding; if it has too little, the plan says so.
  - The same tail now makes `blend` work. Earlier, blend frames were generated and then dropped.
- **H3 Reference Bank** keeps the job's reference images, each with a role:
  - the roles are identity, face, head, hair, body, outfit, footwear, props, expression, performance, scene,
    lighting, camera and style;
  - exact duplicates (the same pixels) and near duplicates (a 64-bit difference hash within 6 bits) are marked;
  - each image is saved once under `output/h3_refs/<name>/`, and banks chain to add more;
  - `fingerprint` goes to the Task Spec's `references`, `gallery` shows every entry with its marks, and
    `identity` gives the identity / face / head images for the model's reference inputs.
- **H3 Subject Memory** shows what the subject looks like so far. It is rebuilt from the job on every run, so a
  rejected generation can never be in it.
  - Identity comes from the bank.
  - Approved frames come from accepted segments of the current scene, nearest first. After a cut it starts over
    with the bank alone.
  - The scene's colour baseline goes to the QC Gate. The QC Gate's optional `memory` input checks each segment
    against its scene's look (`colour_drift_max`, mean-colour CIE76 delta E, 12 by default, 0 = off). The first
    segment of each scene has no baseline, so it is not checked there. The default of 12 is a first guess, not yet
    measured on real H3 output.
  - With no bank and no accepted frames, `anchors` stops the node that uses it with a sentence saying so. It never
    feeds a black frame.

Live check, one click on the CPU testbed: a 2 s / 3 s / 2 s job (cut, continue, dissolve 6), 168 frames. The movie's
frame numbers run in order, the shot colour changes exactly at the cuts, and the dissolve frames are the expected
mixes. It passes in the classic renderer, in Nodes 2.0 and inside a subgraph. A CPU stand-in replaced the sampler,
so the check shows the job logic, not image quality.

## Attribute transfer on a plate as a job: blood, dirt, wounds, makeup (2026-11-01)

The first benchmark of Revision 3 (the PRB Blood Chunk workflow) is an edit of a whole plate. The job engine now
does that properly. Workflow `workflows/tasks/15_attribute_transfer_job.json` puts it together.

- **Held frames before a fresh segment.** H3 Task Spec `hold_head` (8 in the PRB workflow's AV handles): a segment
  that does not continue from accepted frames first generates that many copies of its first plate frame, then
  drops them. The sound starts that many frames earlier, with silence, so picture and sound stay together.
- **Windows that fit the model.** The Job Controller's `window` is exactly the segment's model length (17k + 5).
  Held frames come first. Grid padding at the end is the plate's own next frames while it has them, then the last
  one repeated. H3 Source AV Latent takes every segment without refusing the last one.
- **A matte cut exactly like the plate.** The Job Controller takes an optional `matte` (a mask clip of the same
  length and size) and gives `matte_window`: the same frames, the same held frames. A matte of another size, or
  shorter than the plate, is refused in words.
- **A driving performance cut the same way (2026-11-02).** `driving` (any size, at least as long as the plate) gives
  `driving_window`, so performance transfer takes the driving clip's matching frames in every segment.
- **Accepted latents handed on.**
  - H3 Job Commit takes the sampler's `latent` and keeps it with the accepted frames.
  - The Job Controller's `context_latent` gives the next segment the latent of the take it continues from, for H3
    Motion Context. A rejected attempt is never handed on.
  - This replaces saving and loading context latents by file path.
- **The plate's sound.** H3 Task Spec records where the plate's sound for the job's frames is, and the assembled
  movie carries it. The assembly checks that the sound lasts as long as the picture (within one frame) and records
  the result in the job.
- **QC for edits.** H3 QC Gate gains `plate` and `mask`.
  - Outside the mask (grown by `protect_px`) the result must stay the plate within `background_max` (2/255). The
    frames that changed are listed by their global numbers.
  - Mask area jumps and dropouts are flagged: a warning, or a failure with `strict_masks`.
  - The black / frozen checks now look only at the frames the job keeps, so held frames and padding no longer count
    as frozen.
- **Workflow 15** is workflow 06's masked-edit chain inside the job. It runs on core Load Video -> H3 Media Probe,
  so it works without other packs.
  - The GPU stage (crop, Image + Reference to Video with the look-dev picture, Source AV Latent, Motion Context
    with `context_latent`, sampler, decode, Subject Uncrop exact outside mask) is one native subgraph. Open it to
    edit.
  - Not run on H3 weights yet.

Live check on the CPU testbed: the shipped workflow with a stand-in in place of the GPU subgraph, on a 70-frame plate
with sound. It passes in the classic renderer, Nodes 2.0, inside a subgraph, after an interrupted run, and on a
second plate of another length and size. See the C2C workspace, evidence L9.76.

### Character swap groundwork: a seam check and the finishing algorithms (2026-11-01, in progress)

- **H3 QC Gate `seam_ratio_max`** (1.5; 0 = off). With a plate and continuation, it compares the step from the
  previous accepted frame into the segment with the steps around it. It also compares that with the plate's own
  ratio at the same place, so real motion or a flash in the plate is not mistaken for a generation seam.
- `mmx_utils/body_double.py` ports the finishing steps of open-source-higgsfield's Body Double (Apache-2.0; see
  CREDITS):
  - follow-camera crop plan;
  - colour-histogram re-identification;
  - mesh-warp alignment;
  - cast matte;
  - mask dropout bridging;
  - background colour match;
  - temporal deflicker.

  The nodes built on them are listed below.
- The limits (seam 1.5x, the 9x5 alignment knots) are the reference's values for another model. They are
  parameters, not yet measured on H3 output.
- **H3 Plate Restore: `register` = `mesh (experimental)`.** Instead of one shift, each frame gets a smooth warp
  fitted on the background around the edit, smoothed over time, for generations that squeeze or drift unevenly.
- **H3 Plate Restore: `cast_matte`** (off by default; `cast_reach`). The composite also covers where the new
  character reaches past the edit mask (bigger hair, a wider costume), and only next to the edit.
- **H3 Track + Crop: `planner_mode` = `follow_camera (smooth zoom)`** (`min_crop`, `follow_radius`). A crop with the
  canvas's aspect follows the subject smoothly. It zooms out when the pose opens up (arms raised, a jump) and never
  cuts the subject: the reference's smoothed centre could lag a fast subject out of frame, so each frame's crop is
  also kept around that frame's box.
- **H3 Temporal Deflicker** (new). Removes frame-to-frame boil in regions that hold still and leaves moving regions
  alone (`motion_low` / `motion_high` set the ramp); an optional mask limits it to the regenerated area. The first
  and last frames pass through unchanged.
- **H3 Temporal Matte Chatter Corrector** (new). When a segmenter loses the hair, a sleeve or the whole subject for a
  few frames, each lost frame would paste the plate back over the new character, which reads as flicker. A pixel
  stays covered while the mask covered it within `window` frames before AND after it; a subject that really leaves
  stays uncovered. With the crop `bboxes` it judges in plate space, where the set holds still while a follow-cam
  crop moves.
  - It adds only the bridged pixels. Frames without a dropout come out unchanged: no soft fringe, no growth.
  - `bridge_take_ends` (off by default) also closes a dropout at the very start or end of the take. Use it only for a
    subject that holds still: a moving subject's next `window` frames of path would be painted into the first frames.
  - It closes a dropout where the subject was both before and after it. For a subject that crosses the frame during
    the dropout, that is the overlap of the two silhouettes, not the whole subject.

### Choosing and following the person to replace (2026-11-02)

Detection and tracking are ComfyUI's own SAM 3 / 3.1 (core 0.39 or newer): load the SAM 3.1 checkpoint with core
**Load Checkpoint**, encode the text `person:20` with its CLIP, and run core **SAM3 Detect** with `individual_masks`
on. The `:20` matters: core's SAM 3 text encoder reads `word:N` as "up to N objects", and plain `person` returns only
the single most likely person, so there would be nothing to choose from.
The three nodes below decide who is who. None of them changes the person silently: when the numbers do not settle
it, they stop and show the candidates.

- **H3 Multi-Subject Selector** (new). Picks the person from SAM3 Detect's candidates and gives them a stable
  subject id.
  - `auto` ranks the candidates by size, by colour similarity to `reference_images`, and by `position_preference`.
  - When the best two are closer than `ambiguity_margin`, it stops. The `gallery` shows the candidates, each with
    its `#` number; set `selection` = `index` and pick one.
  - `subject_lock` (a `subject` from an earlier run) keeps that person and their id.
- **H3 Subject Re-Identification** (new). Finds the person again among new detections: after a cut, an occlusion
  or a lost track.
  - Score = colour similarity to the subject's memory − `motion_weight` × how far they moved (a fraction of the
    width).
  - It stops when the score is under `min_confidence`, or a second candidate is within `margin` (two look-alikes).
    `confirmation` = `pick index` confirms one by hand.
  - Appearance means body and clothing colours. No face model is used.
- **H3 Temporal Subject Tracker** (new). Tracks the person through a clip of any length, as a job.
  - It reads `media` (H3 Media Probe) one `window` at a time, tracks with core SAM 3, and queues the next run
    itself.
  - **A loss is:** the mask vanishes; it shrinks under `area_ratio` (35%) of its recent size; or it jumps sideways
    more than `jump` (15% of the width).
  - **Optional checks:**
    - backward tracking (`validate_backward`);
    - a colour check every `reid_interval` frames (catches a tracker that moved to someone else).
  - **On a loss** it re-identifies the person and goes on. Up to `max_gap` frames may pass with nobody matching
    (occluded, off frame); those frames get an empty mask.
  - **Otherwise the job waits for review.** Its `preview` shows the candidates. Set `review` to:
    - `continue with candidate` and `review_pick`;
    - `end the track here`;
    - `track again`.
  - State and masks are kept in `output/h3_jobs/<job>/track/`. A crash or a restart resumes where it stopped.
  - Changing a setting starts a new track; the old one is kept.
  - `backend` = `masks input` checks a finished track from any other tracker for the same losses.
  - When the track is done, `matte` is the person's matte at the plate's size, as a lazy handle. Connect it to H3
    Job Controller's `matte`; each segment reads only its own frames. While the track runs, the job waits without an
    error. While the track waits for review, it stops with that message.

### The anchor and the props (2026-11-02)

The anchor is the take's first frame repainted with the new character. Every later segment is judged against it.
Make the candidates with your own H3 image path (any number, as one batch); these nodes check and keep them.

- **H3 Anchor Studio** (new). A contact sheet of the source frame and every candidate, numbered. For each candidate:
  - the new character's mask: the person standing where the performer stands, found by core SAM 3 (or given);
  - "NO PERSON" when there is none;
  - colour match to the source subject and to the references;
  - a difference map against the source.

  Colour match compares clothing and body colours; it is not a face comparison.
- **H3 Anchor Approval** (new). `decision` = `approve` or `reject` candidate `#`.
  - The decision is kept in the H3 job (`job`).
  - The approved anchor joins the Reference Bank as identity, so H3 Subject Memory and every segment use it.
  - A rejected candidate is never used.
  - On later runs, `decision` = `review` returns the approved anchor of that source frame. Until one is approved,
    the nodes that need it wait without an error, and `status` says what to do.
- **H3 Prop Consistency Checker** (new). Stops a take when the references, the anchor or the prompt give the new
  character a prop (a hat, a bag, a phone) that the performer does not hold. The video model takes props from the
  source performance, so such a prop pops in and out.
  - A prop the performer already holds is allowed in the anchor.
  - `locked_props` are always allowed.
  - `policy` = `warn` only reports.
  - Props are found by core SAM 3 from their names; it needs the SAM 3 checkpoint's MODEL and CLIP.

**Task workflow 16 (`workflows/tasks/16_character_swap_job.json`)** chains all of this in front of the job engine.
From one click it picks and tracks the person, takes the approved anchor as the new character's picture, checks the
props, then regenerates only the tracked person, segment by segment. The plate's sound is kept. Until a step is
done, the steps after it wait without an error.

Checked on a CPU, with the real SAM 3.1 and a stand-in for the H3 stage:
- 48 frames with a hard cut;
- the person lost at the cut and found again;
- the job completed in 6 automatic runs, one spoiled segment redone;
- outside the person, the plate unchanged.

The H3 stage itself has not been run on H3 weights yet.

**Task workflows 17-26 (Task Mode, 2026-11-02).** The same chain for other targets, each shipped as ONE task node
whose widgets are its controls. Opening the node gives the editable graph, in stage groups from media to QC.

| Workflow | Task | Target word |
|---|---|---|
| 17 | Wardrobe Transfer | `jacket:10` |
| 18 | Prop Replacement | `phone:10` |
| 19 | Object Replacement | `car:10` |
| 20 | Background Replacement | `person:20`, matte inverted so QC protects the person |
| 21 | Body Swap | `person:20` (workflow 16 as one node) |
| 22 | Face Swap | `face:20`, on workflow 11's chain (Identity Fusion, exact uncrop), anchor-approved |
| 23 | Head Swap | `head:20` (face and hair), the same chain |
| 24 | Lip Sync Director | `face:20`. H3 Media Conform puts the NEW soundtrack on the plate; the identity stays (the plate's first frame) |
| 25 | Expression / Performance Transfer | `face:20`. A driving clip (`<Video 2>`), cut like the plate for every segment by the Job Controller's `driving`; the identity stays |
| 26 | Multi-Shot Continuity Director | source-free: a timeline of shots (cuts, dissolves), one character kept by Reference Bank + Subject Memory, colour continuity checked by the QC Gate |

In 22-25 the generation hears each window's own sound (H3 Frame Window Reader's `audio`).

- The target word is just the SAM 3 text: any garment, prop or object can be named.
- The task node's controls: `target`, `prompt`, `selection` / `index`, `review` / `review_pick`, `decision` /
  `candidate`, `props` / `locked_props`.
- Its outputs: job, track, anchor and prop statuses, the gallery, the track preview and the anchor sheet.

### Fixed 2026-12-14: file routes stay inside the input folder (L9.111 audit)
- Director routes `/minimax_director_get_audio`, `/minimax_director/probe_video` and `/minimax_director_check_file`
  answer the ComfyUI page on this machine only (other machines: open ComfyUI through an SSH tunnel). A file name that
  resolves outside ComfyUI's `input` folder gets 403. Files inside `input` give the same answers as before.
- `/minimax_director_upload_chunk`: a missing or wrong field gives 400 instead of a server error. A chunk out of
  order gives 409 and the expected chunk number; a retried chunk replaces its first copy instead of being added twice.
- HDR job log and Cancel (`/mmx/hdr/jobs/{id}/log`, `/cancel`) answer the ComfyUI page on this machine only.
- HDR dataset mp4 writer: any error stops ffmpeg and removes the `.tmp` file. HDR10 writer: Stop in ComfyUI ends
  the write and removes the partial file; an ffmpeg that hangs after the last frame gives a clear error after 600 s.

### Fixed 2026-12-14: saved workflows after the Remake / Swap Control update
- H3 Swap Control: new `render_style` (Drawing section) defaults to `swap_lines`, so saved workflows draw the same
  pixels as before; choose `openpose_dots` for dot face landmarks.
- H3 Remake Replace: `short_edge` default stays 480; values up to 2048 are allowed.

### Fixed 2026-12-11: bug hunt (L9.447)
- 57 checked fixes in audio, sampling, crop / mask, file and QC nodes; each has a test. New refusals: a mask with fewer
  frames than the clip, LoRA output names outside the loras folder, HDR folders outside the media roots when other
  machines can reach the server.
- Six nodes (H3 Director, H3 Director Studio, NG Chunk Sequence, Enhance Prompt, H3 Vision, Detail Match) start with a
  fixed seed. A seed hidden in a closed section does not change on Queue; its chip says "Seed (paused)".
- H3 Swap Control no longer grows after undo; example workflows were saved again with measured node sizes.
- Plain messages instead of raw errors in H3 Remake Prefix, H3 AI Request, NG Chunk Sampling and NG Resume Chunk.

### Fixed 2026-12-10: panels stay inside their node in Nodes 2.0 (L9.493)

- In Nodes 2.0 the chart and preview panels (Sigma Inspector, HDR Train IC-LoRA, Tone Compensate, Pose Puppeteer,
  Subject Crop, Drift QC and the other house panels) kept their content height instead of the row height. After a
  resize, inside a subgraph or after a reload they covered the controls above them and the status strip, and ran up
  to 76 px past the bottom of the node. The panel now fills its row exactly. The classic canvas is unchanged.
- **Tone Compensate**: the seam-drift header no longer shows a lone "—" (it looked like a button) before the first
  run.
- **H3 Director Output**: the node is tall enough for its note and settings (the text ran 82 px past the bottom
  edge); longer text scrolls inside the panel.

### Fixed 2026-12-09: clear messages, Esc, node sizes (L9.493)

- **H3 AI Suggestion**, **H3 Job Commit** and **H3 QC Gate** no longer stop with a raw `JSONDecodeError` / `KeyError`
  when their JSON input is empty, typed by hand or incomplete. The message names the input and says what to connect.
- **H3 HDR Dataset · Fetch Hugging Face** checks `repo_id` (owner/name) before it starts the job; the message has no
  traceback.
- **H3 Face Track Crop** says that the `ultralytics` package is missing and how to install it.
- **H3 Studio**: Esc closes the Settings dialog, wherever the keyboard focus is (it closed only on Done).
- **H3 AI Loader**: the node is tall enough for its panel (the panel ran 16 px past the bottom edge).
- **H3 Guide**: the guide's pictures cannot be dragged onto the canvas any more (that sent the picture's URL to
  ComfyUI's image upload, which answered HTTP 500).

### Fixed 2026-11-23: no pixel offset on V2V

Measured with `tools/h3_zero_offset_bench.py` (odd-sized synthetic plates, the real nodes, the VAE replaced by a
stand-in with core's geometry); details and numbers in `docs/PLAN_h3_zero_offset.md`.

- **The H3 VAE's silent crop is undone.** Core's VAE cuts each side of a frame to a multiple of 16. A crop that was
  not on that grid (Subject Crop with `divisible_by` 8, a full odd-sized frame, an off-grid Track + Crop canvas) came
  back smaller and was stretched into the box: up to 5 px off. Subject Uncrop, Plate Restore and Stitch Back now put
  it back where the VAE took it from, with the cut edges from the plate (0.0005 px).
- **Float resizing.** Lanczos resizes no longer go through 8-bit images: HDR values above 1.0 and 10/16-bit levels
  survive the crop round trip.
- **Masks on the right cells.** Mask Prep and Mask To Latent Space use the same cells as the VAE for frames off the
  16 px grid, so no masked pixel is left un-regenerated.
- **Detail Reinject** returns an unchanged region unchanged (it used to double the plate's detail).
- **Detail Reinject can follow the face** (`align`, default `none (as before)`, needs OpenCV). Use it when the
  generated jaw or head is not exactly where the plate's is: the plate's folds and skin detail are moved onto the
  generated face, and an open mouth or a covered area keeps the generated picture. Same actor only.
  - `optical flow`: the best choice, nothing extra to connect.
  - `landmarks`: uses the face points instead. Connect `plate_pose` and `generated_pose`, each from Face Landmarks run on
    those frames.

  On two source clips moved 1 to 8 frames, the fold match was 0.97-0.99 with `optical flow`, 0.95-0.99 with
  `landmarks` and 0.55-0.92 at the same pixel. Leave it on `none` when nothing moved (the same pixel is then slightly better).
  On two finished H3 renders (one clip, same actor): `optical flow` raised the fold match of the lower face from 0.28 to
  0.37 and from 0.43 to 0.54 with clean lips. `none` scored higher (0.40 and 0.72) but tore or doubled the lips where
  the mouth was a few pixels off, so look at the mouth before you choose it.
- **Sound in sync.** The kept soundtrack is no longer encoded up to 12.5 ms early.
- Outside the edit, every chain returns the plate bit-exact (measured 0/255 before and after).
- **One crop for a whole job.** H3 Subject Crop has two new optional inputs, `bboxes` and `bboxes_first_frame`: wire
  the boxes of a Subject Crop run on the whole clip and every window is cut at exactly the same place.
- **Frame Handles trim back.** Wire a second H3 Frame Handles after the model with `undo_handles` from the first
  one's new `handles` output: the frames and sound added for the 17k+5 grid are removed exactly, so the delivered clip
  starts on the plate's first frame. The full-spine and masked-face workflows do this now.
- **Face Stitch** keeps the new face through a single missed detection; the **Temporal Subject Tracker** matte keeps a
  smooth edge at 4K; **Matte Chatter** needs a ninth of the memory.

### Fixed 2026-11-23: removed nodes no longer stay in memory

The compact-node layout engine kept a node alive when it was removed right after being created (paste then undo, or a
script that adds and removes nodes), about 185 KB each. The Suite now carries the same fix as CustomNodePacks.

### Fixed 2026-11-01: H3 Plate Restore did not paste the edit back

H3 Plate Restore handed one frame's mask to a blend written for a batch, which read the mask's first three columns
as the alpha.

- **Square crops:** the output kept the plate where the regenerated subject should have been (measured: alpha 1.0,
  output = the plate).
- **Other crops:** it stopped with a size error.
- **Affected workflows:** `h3_plate_fidelity_PRB.json` and task workflow 07 were affected. Run them again.

Its colour fit was also made stable. On a low-colour ring (a grey set) the plain fit had many answers, picked
differently on CPU and GPU. It now leans gently toward "no colour change", gives the same result on both, and leaves
a well-coloured ring's fit as it was.

### Convert to Subgraph no longer re-wires nodes with autogrow inputs

ComfyUI's front end has a fault on 1.53.10, 1.55.14 and 1.57.0, with core nodes alone. Converting a node that has
growing input groups (H3 Image + Reference to Video, core MiniMax H3 Reference to Video and others) into a subgraph
puts its links on the wrong inputs. Measured: a reference video arrived on an AUDIO input, and `width`'s link on
`length`.

`web/subgraph_autogrow_fix.js` puts every link back on the input it was on, through the front end's own connect
calls, and removes the empty slots the mistake grew. Nodes that were not affected are not touched.

## Fixes 2026-10-24: nodes that did less than they said

- **QC gates now gate.** H3 Audio Quality Gate, H3 Color Round-Trip QC and H3 Edit Validator run even with nothing
  after them, show their verdict on the node, and pass the checked audio, image or prompt through. Put one before
  your Save and set `on_fail = stop the run`: a failed check stops the queue before anything is saved. Their pass/fail
  output fed nothing before, and they did not run unless something was wired after them.
- **Stitch Continuation checks the overlap.** Prepare Continuation stores the overlap it actually used (after grid
  snapping) in the latent; a different `overlap_frames` on Stitch now stops the run instead of joining at the wrong
  place.
- **AV Bridge takes the clips' frame rates** (`start_fps`, `end_fps`) and converts each clip to 24 fps on the
  constant-frame-rate grid (upstream's conversion); Assemble converts the same way.
- **Legal Scheduler measures the schedule.** With the model connected, it works out which scheduler and denoise
  produced the sigmas and checks those. The widgets were taken at their word before.
- **Latent Upscale (Model) sizes by `scale` or `megapixels`** too (`size_by`), keeping the latent's aspect, and only
  the widgets of the chosen mode are shown.
- **Tone Compensate shows its drift curve** (R, G, B over the overlap frames). The measurement was sent to a panel
  that did not exist.
- **Turbo LoRA works on every install:** the time-embedding grid it needs now ships with the pack (Apache-2.0,
  ComfyUI-MiniMax-H3-Turbo by Larryvrh; see CREDITS). **Hybrid Extract finds ComfyUI-GGUF** in ComfyUI's custom-nodes
  folders under any folder name.
- **Tagged Reference to Video** says when no VAE / audio VAE is connected (the references then reach the text encoder
  only). **Strongest Pose** passthrough reports the real share of frames with a hint, not a flat 1.0.
- **Dual-Clock Shim is deprecated:** every supported core has native ModelSamplingAV. It still loads in saved
  workflows.
- **OCIO nodes list the views of every display** (OCIO Bridge, HDR Round-Trip, Color Round-Trip QC). They showed the
  first display's only, and a view the chosen display lacks is now refused with the ones it has.
- **Region Mask maps crop-space depth through the crop** instead of stretching it over the plate, so the horizon
  lands where it is when the crop is not the full frame.
- **Control Hints / Pose Puppeteer** name their consumer (core's Apply MiniMax H3 Fun ControlNet, or H3 Mask-Aware
  ControlNet). They said no consumer existed.
- **Promptor settings moved out of the pack:** `user/default/minimax_suite/promptor_config.json`. The old in-pack
  `config.json` is tracked by git; an edited copy is moved over once. API keys can come from environment variables:
  set a provider's `api_key_env` to the variable name, write `api_key` as `env:NAME`, or leave it empty for
  `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GEMINI_API_KEY`.
- **H3 Temporal Depth runs real depth models.** Depth Anything V2 / 3, Depth Pro, DepthCrafter and DVD now run
  through ComfyUI-CustomNodePacks' depth runners when that pack is installed. Before, DepthCrafter and DVD always
  stopped with an error and nothing else was offered. Without CustomNodePacks they say what is missing. Any depth node
  works too: wire core's "Run Depth Anything 3" into `passthrough_hints`. With nothing wired, `passthrough` is a
  luminance proxy, and the report now says so. `temporal = align (experimental)` puts the frames on one depth scale
  over the `window` (which did nothing before). Measured: it removes 98 % of per-frame scale / offset flicker on
  synthetic jitter, but it did not help a clean pan, so it is off by default. `normals` carries zeros when off,
  instead of nothing.
- **H3 Context Windows plans what H3 Context Window Sampling does.** Its defaults are now the sampler's (141 / 39). A
  new `overlap_frames` output goes with `window_frames` into the sampler. A test checks that both nodes cut the same
  windows.

## Masked replacement without a spatial offset (A16)

When the sampler starts from the SOURCE video latent (masked editing) and references are attached, every stream that
shows the same shot as the output - the source, a pose or depth video of it, a guide frame - has to be on the output's
own token grid. ComfyUI's Reference to Video sizes reference videos to its 768-short-edge canvas; H3 gives each token
the coordinate of its top-left edge, so a reference with bigger tokens reaches the model half a token up and left of
its content: **-14 px** for a 1440x1440 crop with its 768x768 reference, 7-18 px for a 1344x1536 crop (measured with
ComfyUI's own layout code; the effect on real outputs still needs a GPU run).

- **H3 Geometry Report** (new): wire the positive conditioning and the latent the sampler gets. It lists every
  reference and guide with its size, token grid and the offset in pixels (also in plate pixels with the crop boxes),
  flags guides that are not on the output grid, audio that does not match the frame count, and says what the noise mask
  keeps once ComfyUI has pooled it onto tokens. Shapes only, instant.
- **H3 Image + Reference to Video**: new `ref_video_fit` = `target grid (zero offset)` puts reference videos on the
  output grid (cover-crop if the aspect differs; costs more reference tokens). Default `core canvas` is unchanged. Its
  report now states the offset. Fixed: on ComfyUI 0.39 this node refused every run (its canvas constant was 16 where
  ComfyUI's is 32).
- **H3 Source AV Latent** (new): the source frames + sound as the masked joint latent, without the H3 VAE's silent
  centre-crop of off-grid sizes (refused, or padded and recorded), with the frame count checked (17k+5), the mask reduced
  on H3's own (1,4,4,4,4) frame grouping (a pixel mask given to the sampler is resampled linearly in time: measured one
  latent row early at half strength) and the sound kept / regenerated / following the mask per 1/40 s.

- **H3 Subject Uncrop** `protect` (appended; default unchanged): `exact outside mask` keeps every pixel outside the
  crop mask bit-exact (the feather runs inside the mask edge), `soft mask edge` blends by the mask's own values,
  `whole crop` replaces the box. A `report` / `ledger_json` say per frame what was kept exactly, blended and replaced
  and the largest change measured where the original was kept (0 = bit-exact).
- **H3 Subject Uncrop** `colour_lock` (appended, off by default; L9.512): `match` learns the colour difference between
  the generated crop and the plate from unchanged pixels around the mask and removes it; `match + edge` also
  evens out what is left at the mask edge. Robust to new shadows, bounce light and smoke in the ring, steady over time,
  reset at cuts; pixels outside the mask stay bit-exact in the protecting modes and values above 1 survive.
  `hide_old_subject` (on with the lock, `exact outside mask` only) shortens the feather where it would show the OLD
  subject through the new one; it changes no colour. On two real H3 renders (feather 16) that was the main cause of a dark
  or coloured rim: 47 % and 34 % of the old picture on average 2-14 px inside the mask, 11 % and 7 % with the lock. That is
  an average: the outermost 2-6 px still hold about 20 % (62-72 % with the long feather), and the first 2 px about half,
  because the edge itself stays 2 px soft. The price: a little more of the generated background shows right inside the
  mask edge (its difference from the plate there goes from 0.9 to 1.3 and 0.8 to 1.1, Oklab x100).
  **Wide feathers.** `feather` is the depth of the blend INSIDE the mask, so 32 or 48 without this control mixes the old
  subject far into the new one (at 48: 59-60 % of it 18-24 px deep, and an arm or a neck narrower than 2x the feather
  never becomes fully new). With `hide_old_subject` = 1 that is 2 % or less from 18 px on, but 17-20 % is left 6-12 px
  deep at 32 and 48 against about 10 % at 16. A wide feather is for hiding a background seam; for a replaced subject 8-16
  is the better choice. Where H3 drew past the mask (a sleeve, a coat hem) the subject is cut at the mask edge and the
  old one can still show faintly in the first 12-20 px: grow the mask and render again. `rim_colour_cleanup` (off) takes out a thin coloured halo whose colour is found
  nowhere else near it; a real trim that exists only on the rim fades too. Bounce light still ends at the mask edge:
  outside it the plate stays exact. `steady_mask` calms a mask whose edge jumps (it may then move the mask edge). `check_view` shows before |
  after, the colour change or the ring used, and the report gives the numbers and warns when H3 drew past the mask -
  that needs a larger mask and a new render, no composite can fix it.
- **H3 Subject Uncrop** `skin` (appended, **experimental**, `Off` by default = old output bit for bit; L9.515):
  measured on one real plate, H3's finest skin band (2-4 px) has the plate's energy but barely changes from frame to
  frame, and the 4-32 px bands come out 8-13 % stronger. `Same actor (keep plate skin)` puts the plate's own fine
  skin texture back (warped onto the new face, eyes and mouth left alone with `protect_mouth_eyes`); `New actor
  (match plate grain)` only matches the texture strength. Both add fresh grain per frame (`fresh_grain`, `grain_seed`)
  and can move the skin colour to the plate's (`skin_colour`, one value per shot, red-green change limited to +-3 code values, for a new actor every channel);
  `skin_strength` mixes the result. No image-quality A/B on a full render yet: treat it as experimental.
- **H3 Drift QC** placement (appended inputs `source_subject_mask`, `output_subject_mask`, `bboxes`; output
  `placement_json`): where the new subject sits against the old one - centre and box-edge shift per frame, in plate
  pixels with the crop boxes.

- **H3 Mask-Aware ControlNet** (appended): `control_region` (where this control may steer, multiplied with the
  sampler's denoise mask), `schedule` (constant / fade out / fade in / smooth fade out over the sigma window) and
  `crop_bboxes` (a plate-sized control / source / mask gets the source's own crop instead of ComfyUI's cover-crop).
  A gate that cannot be built is now an error instead of a silent fall back to ungated control. What can run together
  in one pass, and what wins when constraints disagree: `docs/h3_mask_control_matrix.md`.
  Its panel now ends with **Last run**: how many generated rows the gate fully controlled, held back or blended in
  the run that just sampled. The gate is only known once sampling starts, and this count used to be computed and
  never shown (2026-10-24).
- **MiniMax H3 Preview Override** shows the animated preview on the node. With the default target (`node`) it sent
  its frames to a panel that did not exist, and also hid ComfyUI's own preview, so nothing appeared at all. The
  panel shows the step, frame count, playback rate and what each preview cost (2026-10-24).

Caching fixed for 36 nodes: their `fingerprint_inputs` read linked tensors (or used their id()), which ComfyUI never passes (they arrive as
None), so ComfyUI stored NaN and the node - and everything after it, the sampler included - ran again on every queue.
Measured live with classic caching: H3 Motion Context Trim re-ran every time before, is cached after.

2026-11-15: **H3 Text Encoder Unload** was the last NaN fingerprint (on purpose, for its unload side effect), so the
sampler after it ran again on every queue. Its fingerprint now reports whether an encoder it released is loaded
again: an unchanged graph caches, and the unload still runs whenever the encoder is back in memory. **H3 Control
Hints** now warns in its report when the plate and the transform have different frame counts (it makes the shorter
length, as before), and the multishot samplers free the encoder through ComfyUI's model management.
Also 2026-11-15: the Director's HTTP routes were mounted twice (one package imported under two names); now once.
Task workflows 15-21 pass the plate window's own sound to Source AV Latent, and character_replacement 2 and 3 no
longer carry an empty Mask-Aware ControlNet `schedule` value that made ComfyUI refuse the run.
The Director's open-folder route now answers only the ComfyUI page on this machine; Turbo LoRA and Hybrid HDR name
a missing LoRA file plainly; the All-in-One Director no longer disappears when the other Director nodes cannot load.
The status line under every Suite node now says "ran in N s" after a run (it stayed at "running…" on nodes without a
preview), and an interrupt marks only the node that was running.

### One node: H3 Region Edit (plate + mask + ControlNet)

**H3 Region Edit** does a masked edit steered by a ControlNet in one node. Connect the plate, the mask (1 =
regenerate) and, optionally, the H3 Fun ControlNet and its control video. It outputs the patched `model` and the
`latent`; feed them to the sampler.
- Inside the mask the ControlNet steers what is regenerated. Outside it the latent keeps the plate and the ControlNet
  adds nothing, so the two never fight. (Core's ControlNet adds to every video row, also the ones the latent holds.)
- `hint`: the control video, inpainting from the plate, or both; *auto* picks the control video when one is
  connected.
- `controlnet_where = everywhere` gives core's behaviour, for comparison.
- It is H3 Source AV Latent + H3 Mask-Aware ControlNet in one node; both remain for finer control.

## Long video: H3 Continuation (A16)

**H3 Continuation Next** (before the sampler) and **H3 Continuation Commit** (after the decoders) make a film of any
length one segment per queue. Queue the same graph again and again: each run continues where the last accepted segment
ended, and a crash, a restart of ComfyUI or a closed browser loses nothing. Design and reasoning:
`docs/h3_continuation_design.md`.

- The context is the previous segment's last frames AS THE START OF THE NEW CLIP: their exact latent tokens (picture
  rows and sound ticks), pinned by the denoise mask. No extra tokens, no position tricks; Commit checks the pinned head
  came back bit-exact and refuses the segment if a node in between dropped the mask.
- `overlap_frames` 39 (default; exactly 65 sound ticks), 22, 56 or 5.
- Nothing lost, nothing doubled: frames are numbered on one global timeline (`frame_000001.png` ...), sound is cut on
  global time (one WAV per segment, total exact to the sample). A segment's sound starts on H3's 25 ms tick grid,
  within 16.7 ms of its picture for 124-frame segments, and the error never adds up from segment to segment.
- Session on disk (`output/h3_continuation/<session>/`): `session.json` written atomically after every change, the
  stored tails with SHA-256 (a damaged tail is refused, not used), statuses running / awaiting approval / accepted /
  failed / rejected. A segment left running by a crash is marked failed and its interval is generated again.
- Drift is measured on every segment: colour against segment 0 (Lab), sharpness ratio, seam jump against the clip's
  usual frame change, frozen frames. `approval` = accept unless drift (default), accept, or always ask; a held
  segment waits in `pending/` until `decision` accepts or rejects it (rejected = the same interval again).
- The overlap is decoded again in every new segment. Commit compares it with the frames already accepted (PSNR in
  dB, mean and worst frame) to show any seam the VAE adds when it decodes the same tokens in a new clip. The report
  ends with the worst value of every measure so far. The overlap PSNR is reported, not used to hold a segment.
- Positions: H3 starts every pass's timeline at its own origin, and no RoPE offset is applied. Continuity comes from
  the pinned tail (reasoning from core's source: `docs/h3_continuation_design.md`, "Temporal positions").
  `H3 Context Windows` prints each window's 40 Hz start for reference only.
- Guides inside the pinned head are dropped (those frames are fixed); guides later in the segment stay. Guides use
  the segment's own frame numbers, so the same guide applies to every segment.
- Long inputs are cut per segment by Next itself (only that segment's frames are decoded from Load Video):
  `source_video` + `source_mask` = edit a long plate segment by segment (the plate is kept where the mask is black;
  `segment_source` / `segment_mask` feed core's Image Composite Masked for an exact composite before Commit),
  `control_video` -> `segment_control` for H3 Mask-Aware ControlNet, `soundtrack` with `sound = keep the soundtrack` =
  the picture follows a fixed long soundtrack (music, dialogue). `sound` can also keep the plate's own sound or
  regenerate it only where the mask covers a frame. The session ends with the plate / soundtrack and says so.
- Frames are taken by index from the file's own first frame: core's time-based trim returns frame 84 for 85 on a file
  whose first frame is 2 frames late; Next does not. A 23.976 fps plate is taken frame for frame (reported); other
  rates are refused. Cropping a long plate (H3 Subject Crop) happens before, as its own stage.

Checked: 30 segments without a model (every frame once and in order, every sound sample in place), and live through a
real ComfyUI server (core 0.39, frontend 1.53.10) over 10 queues - accept, hold, refuse while held, reject, a crash
mid-queue, an unchanged re-queue (runs the next segment, never served from the cache), accept a held segment - and
inside a subgraph in both renderers. A 300-frame plate with a mask video, edited live in 4 segments through Load
Video and Image Composite Masked: every frame outside the mask is the plate's own pixel, generated pixels appear on
exactly the masked frames, and the session ends at frame 300. Picture and sound quality of long runs need the GPU and
H3 weights: not measured.

The older **H3 Motion Context** nodes stay for saved workflows (manual Save / Load by clip index; their audio context
starts before the clip by default and ends 8.3 ms after the video context). **H3 Motion Context Chain** never chained
anything and is now deprecated: hidden from the search, it says to use H3 Continuation.

### Whole clip in one pass: H3 Context Window Sampling (experimental)

**H3 Context Window Sampling** patches the model so every denoising step splits the clip into overlapping time
windows, runs the model once per window and cross-fades the predictions. Unlike H3 Continuation (one segment per
queue), the whole clip stays in one sampling pass; attention runs per window, so its cost grows with the window, not
with the clip. Design: `docs/h3_context_window_executor_design.md`.

- Windows start on 17-frame cycles and are legal H3 lengths (`window_frames` snapped to 17k + 5, `overlap_frames` to
  17m + 5); the last window is cut at the clip's end. A clip no longer than one window runs untouched.
- The sound is cut at the same moments, both channels. With the defaults (141 / 39: stride 102 frames) every edge
  falls on H3's 25 ms tick grid exactly; other settings are within half a tick and the report says so.
- `positions`: `global` (default) - each window keeps the clip's own time positions, so it predicts what the whole
  clip would there (no offset, D0.26). `local (experimental)` lays every window out as a clip of its own and
  re-indexes the keyframes inside it, for A/B tests.
- Video and sound denoise masks and core's H3 Fun ControlNet hint (encoded once) are cut per window; a ControlNet in
  the conditioning and block / step caches are refused with a sentence. Combines with H3 Tiled Diffusion (windows
  in time, tiles in space). Kill switch: `MMX_CONTEXT_WINDOWS=off`.

Checked on core's real H3 model and sampler with tiny random weights: one window is bit-identical to the plain model;
three windows run through core's sampler with masked rows kept exactly; global and local positions reach the model
(different outputs); with Tiled Diffusion every window runs every tile. A frame-local stand-in model comes back
exactly (nothing lost, doubled, reordered or shifted). Picture and sound quality over long clips need the GPU and H3
weights: not measured.

## Character replacement: room for the new head

H3 has no face or expression input: identity comes from `<Picture N>` references, structure and expression only
from pixels it sees (the kept plate, a reference video, or the Fun ControlNet's control video). Every geometric
signal of a crop -> mask -> regenerate -> uncrop replacement comes from the ORIGINAL performer, so the new head can
be no bigger than the room the crop and the mask leave. Measured with MVEx / H3 Subject Crop `combined`
`crop_scale` 1.2, mask expand 40 px, 32 px tokens (`docs/research/l820_minimax_character_replacement.md` in the
C2C workspace): a head 1.3x the original has 86 % of its area in the regenerated region, 1.5x only 67 % - the model
has to draw it smaller.

**Head Size Mode** on **H3 Subject Crop** (every mode, including tracked / zoomed (advanced)) (owner decision 2026-10-13) makes the
room explicit:
- `head_size_mode`: **match character proportions** (default) - room for the new character's own head-to-body ratio,
  anchored at the chin; or **keep original composition** - the original performer's head size and position.
- `head_scale`: new head / original head; 0 = measure it from `original_pose` and `reference_pose` (any
  POSE_KEYPOINT: DWPose, SDPose, controlnet_aux) as reference face-width/shoulder-width over the original's, so
  resolution and framing cancel. Without poses it is 1 and the report says why.
- `head_room_masks` (new output): the subject mask plus the target head, padded by 10 % of the head height - feed it
  to the latent mask and to **H3 Subject Uncrop**'s `cropped_masks`, so the regenerated and the composited region
  match. The head is scaled uniformly about the chin, never stretched.
With nothing connected and `head_scale` 0 the crops are bit-identical to before. When a pose / depth control runs
next to a latent mask, use **H3 Mask-Aware ControlNet** instead of the core apply (core adds the control to the kept
plate too).
**H3 Swap Control** draws the jaw, brows, eyes, pupils, nose and mouth of the original performance as lines, and makes
the matching mask (`drive_jaw` / `drive_mouth` leave a group out). First H3 renders: see the table below.
- **Wired to CustomNodePacks' Face Landmarks with default settings it draws no face.** That node scores good faces
  about 0.2, under the 0.3 `confidence_gate`. The node now says so in red after a run and offers **Use gate 0.05** (one
  click, then run again). Or set `strength_pose_confidence_mode` = `detector style` on Face Landmarks. Your gate is
  never changed for you, so saved workflows give the same pictures as before.
- `swap_scope` = `lower_face` (new): mouth, chin, jaw and lower cheeks may change, with room below the chin for the jaw
  to drop (`jaw_drop_margin`, 0.25 of the eye-to-chin distance).

**What H3 can and cannot take from face landmarks**

- H3 has no landmark or face input. Points do nothing until **H3 Swap Control** draws them as lines and the lines go
  through **H3 Mask-Aware ControlNet** (the H3 Fun ControlNet model).
- Lines carry **shape only**: head turn, chin height, mouth opening, where the eyes look.
- Lines do **not** carry skin folds, cheeks, pores or the small textures that move when a person talks. Those can only
  come from the filmed picture: a source latent with partial denoise, or **H3 Detail Reinject** (same actor).
- A mask decides what may move. With `lips` the chin is locked, so the jaw cannot drop. Use `lower_face` for speech.
- The mouth must be large enough: H3 works in 32 x 32 px blocks. Crop the face closer when the mouth is under about
  5 blocks (160 px) wide.
- **Measured on H3** (2026-12-11): one talking clip, 124 frames at 768 x 768, sound kept, H3 hybrid int8, Union 2.0 at
  strength 1. "Off" is how far the face points are from the filmed ones. Mouth, jaw and fold columns: 1 = moves exactly
  as filmed, 0 = unrelated. Folds are the small skin movements of the lower face.

  | What steers the face | Off | Mouth | Jaw | Folds | Seeds |
  |---|---|---|---|---|---|
  | No control, sound only | 45.8 px | 0.88 | 0.74 | 0.12 | 3 |
  | Black control (no line drawn) | 39.6 px | 0.83 | 0.76 | 0.16 | 1 |
  | Face lines (H3 Swap Control) | 5.9 px | 0.92 | 0.92 | 0.28 | 1 |
  | HED edges | 5.2 px | 0.92 | 0.91 | 0.31 | 1 |
  | Depth | 7.8 px | 0.90 | 0.90 | 0.27 | 1 |
  | Filmed latent, denoise 0.50, `lower_face` mask | 2.3 px | 0.91 | 0.96 | 0.44 | 3 |
  | Filmed latent, denoise 0.50, `lips` mask | 1.4 px | 0.97 | 1.00 | 0.73 | 3 |
  | H3's VAE alone (the ceiling) | 0.6 px | 1.00 | 1.00 | 0.88 | 1 |

  So the lines do steer mouth and jaw, about as well as HED or depth. They bring little of the folds: for the same actor
  keep the filmed latent and mask `lower_face` (or `lips` when the jaw may stay as filmed). One clip only, and one seed
  for each control: read it as a direction, not a guarantee. No visual vote has been made.
  More seeds for the controls: NOT RUN.

### Six character-replacement workflows

`workflows/character_replacement/` holds one ready-to-load graph per task: replace keeping the composition, keep
identity and change the pose, keep the pose and change the look, transfer an expression, replace a masked subject,
and replace across a whole take. Each carries its guide as a note on the canvas, and the full step-by-step guide is
[`docs/character_replacement.md`](docs/character_replacement.md) (inputs, mask and reference requirements, Head Size
Mode, starting settings, and the GPU A/B to run before trusting the result). **H3 Family Presets** has six matching
families that write a fixed, structured prompt per task. `<Video 1>` is always the cropped plate. The `head_size_mode`
there must match the one on H3 Subject Crop. **MiniMax H3 Prompt Preview & Edit** now shows that prompt after a run;
typing in it turns `use_edited_text` on, so your edit is what runs next. Optional and experimental: `face_closeup_reference` names a tight face crop of the character, wired as `ref_image_1`, as `<Picture 2>`, the authority for facial identity. The graphs are checked in both renderers and
by the server's validation, but **not yet run on H3 weights**; the settings are the official r2v template's, not tuned.

### Measuring a replacement: `tools/h3_replace_bench.py`

Answers the question for character replacement: does the result keep the source performance while the identity
changes? Run it with ComfyUI's Python. Nothing is downloaded.

- `score --plate P --output O --mask M [--performance D] [--reference R]` measures:
  - face performance against the source (or the driving clip for expression transfer): mouth, eyes, gaze and head
    pose, each as Pearson r and MAE, plus mouth open/close event F1 and a frozen-expression flag;
  - background preservation outside the mask (PSNR), leakage at the mask edge, excess flicker inside the mask, and
    colour drift;
  - identity, as ArcFace cosine, only where insightface and its `buffalo_l` model are already installed.
- Face landmarks come from mediapipe FaceMesh, whose models ship inside the mediapipe package. A frame without a
  face is excluded and counted, never guessed.
- `run --manifest bench.json --server …` queues each workflow of a matrix (e.g. the A12 T0–T7 set) one at a time. It
  times each run from ComfyUI's own timestamps, records peak GPU memory with `nvidia-smi` (whole GPU, over idle) and
  scores the newest output.
- `report results/*.json` prints one table.

Checked on a real face clip with a known head roll: an identical output scores r = 1 on every signal; the same clip
4 frames late drops mouth r to 0.31 and event F1 to 0.38. No H3 output has been scored yet; that is the owner's GPU
run.

## Replacement through Viggle Remake: character, head / face, item (experimental, 2026-11-23)

Viggle Remake (two LoRAs on H3) re-renders a clip from a painted keyframe, which is exactly what H3 Anchor Studio and
Anchor Approval produce. Five nodes in `MiniMax H3/Replace`:

| Node | What it does |
|---|---|
| H3 Remake Conditioning (Viggle) | Remake's own conditioning, ported faithfully: the source clip as `<Video 1>` (text-only labels), pictures as `<Picture N>`, optional pins (keyframes), the source soundtrack held clean |
| H3 Remake Keyframe Until | drops the pinned keyframes once sigma < `keyframe_until` (0.9) |
| H3 Remake Noise | the reference script's noise order (same seed, same video) |
| H3 Remake Prefix | the previous take's frames open the render, held clean |
| **H3 Remake Replace** | approved anchor + this segment's plate window -> all of the above, in the **window's own framing** (a stretch, never a crop: `<Video 1>` lands token-for-token on the output, the result maps back onto the plate). First window: the anchor is pinned. Later windows: the Job Controller's accepted context (17, 34 ... frames) opens the render. Modes character / face / head / item / prop; extra identity pictures (every image of a batch, 4 at most); returns the edit mask and boxes for **H3 Plate Restore**. `hold_outside_mask` (experimental, off) also holds the plate outside the mask in the latent. |

Load the Remake LoRA with core **Load LoRA (Bypass, Model Only)**. Workflows: `workflows/replace/` (character,
head / face, item). Audit and design: `docs/PLAN_h3_replacement_quality.md`. **Not run on H3 weights or the LoRA here:
image quality is NOT VERIFIED** - score it against the spine with `tools/h3_replace_bench.py` (now also re-entry
identity drop and multi-shot spread).

**2-stage upscale on H3 Remake Conditioning (experimental, 2026-12-14).** Two optional inputs at the end:
`stage1_latent` (the sampled latent of a first, lower `short_edge` pass with the same frames) and `stage2_method`
(bilinear / bicubic / area / nearest-exact). Connected, the latent output is that video resized onto this node's
canvas (noise mask 1, soundtrack still held clean) for a second sampler at denoise < 1. `keyframe_mode = standard`
only. Not connected, the outputs are bit-identical to before. Image quality is NOT VERIFIED (no A/B yet). In
bidirectional mode the nodes now report each pass (backward, forward, seam join) to ComfyUI's progress bar and as a
`mmx.remake.stage` event, and Stop is checked between passes.

Fixed on the way (identity side): H3 Image + Reference to Video can use every image of a reference batch
(`image_batches`); H3 Subject Memory now carries the approved anchor; Identity Fusion keeps a one-frame head entry;
the Tracker refuses a pick made after frame 0; Face Track + Crop no longer jumps to a lone extra when an identity
reference is connected, and a reference it cannot use is an error.

Round 2 (2026-11-23): the six character-replacement workflows put the plate on the target grid (node 15 is now H3
Image + Reference to Video, same ids; old saved copies still load); the Tracker outputs accepted masks only, no longer
loops at a review on a precomputed track, checks appearance every 12 frames on new nodes and has an optional 2-D jump
rule; the Selector takes `window_json` so a later pick is caught; Face Mask SAM names its rectangle-fallback frames
(optional hold); Subject Memory can cut approved frames to the subject (`track_json`); Identity Fusion stays on under
batched CFG. Details: `docs/PLAN_h3_replacement_quality.md` section 9.

## H3 Identity Fusion Controller (experimental)

RefMod and the reference size decide **what** reference goes in. This node decides **where**, **when** and **how
strongly** the generated video looks at the character pictures (`<Picture N>`). The cropped plate (`<Video 1>`)
stays the authority for the performance.

- **Where.** Identity attention only inside the replacement region (`replacement_mask`, the latent mask of
  `head_room_masks`), so none on the background or on another person. It is eased on mouth and eye rows
  (`expression_mask`), where the plate's own performance is strengthened instead. It is off on an occluder in front
  of the face (`occluder_mask`).
- **When.** A block range and a step window. The expression easing starts later (`expression_from`), because
  mouth and eye shape are fine detail.
- **How.** A multiplier per token row on the attention that goes to the identity pictures. It is applied as an
  exact bias on padded attention channels: no dense mask, no extra model pass, no reserved DiT block. NegPiP, Block
  Cache and Spectrum keep working. An optional asymmetric mode keeps the references from reading the noisy video.

Wire it after the model loader (after H3 Mask-Aware ControlNet if you use one) and before the sampling guards. Its
`positive` comes from Reference to Video. **Not A/B-tested on H3 weights**: it is run T5 of the benchmark in
`docs/character_replacement.md`. Measure it with `tools/h3_replace_bench.py` before you rely on it. Tested on CPU:
the bias equals a dense-mask attention to 1e-5, and through core's own H3 attention module to 1e-4.

**Reference guidance (experimental, opt-in, 2026-12-07).** Three optional inputs at the end: `reference_guidance`
(default 0 = off, nothing installed, saved workflows unchanged), `guidance_start_percent`, `guidance_end_percent`.
Above 0 the model output becomes v + w * (v with references - v without references); keyframes / the I2V first frame
stay in both passes. Works at cfg 1 and independently of `enabled`; costs one extra model pass per step inside the
window. Not A/B-tested on H3 weights: no quality claim. High values may copy the reference's pose or background.

## H3 Prompt Writer (node, 2026-11-23)

A workflow node that writes a MiniMax H3 prompt in the official format, looking at what you connect. It replaces the
floating window of the H3 Prompt Writer extension (MIT, ported; see CREDITS.md). Prompt Writer v2 below is unchanged.

- **Modes:** T2VA, I2VA (first frame), FL2VA (first and last frame), L2VA (last frame), Reference, and three
  fixed-task reference modes: V2V edit, Replacement (the plate keeps composition, motion and sound; the pictures give
  only the new subject's look) and Continuation.
- **Inputs:** `images`, `images_2`, `images_3` (every batch item is the next `<Picture N>`), `video` (`<Video 1>`),
  `video_frames` (an IMAGE sequence, the next `<Video N>`), `audio` (`<Audio 1>`). A video reaches the model as one
  ordered contact sheet (`video_samples` frames), never every frame. In V2V edit / Replacement / Continuation the
  plate's own sound becomes an audio reference (`keep_plate_audio`).
- **Providers:** `template (no LLM)` (offline, deterministic, passes the format audit), `huggingface transformers
  (local)` with any repo id you type (Qwen3-VL, Gemma 4, community models such as `Jackrong/Qwopus3.5-4B-v3`) or a
  local folder, with device / dtype / 8-bit / 4-bit and `trust_remote_code` (off by default); `gguf llama.cpp
  (local)` (run in a child process, so a llama.cpp crash cannot take ComfyUI down); Ollama; any OpenAI-compatible
  server; the OpenAI, Anthropic and Gemini APIs. `model_preset` lists tested models; `model_id` wins.
- **Media per model:** what a model can take is checked before the call. A model that cannot see images or hear audio
  stops with a sentence naming the input and the way out (`media_to_model`: send all, images and video only, labels
  only).
- **Quality checks:** the written prompt is audited against the official format (sections and order, instruction
  line, task label, `[Shot 1]`, timestamps, speaker IDs, reference tags); one repair pass fixes objective failures.
- **Outputs:** `prompt`, `negative` (yours, or a short default) and `report` (provider, model, download, guide source,
  references and what was sent, audit, repair, tokens, time).
- **Downloads:** never at import. A missing local model is downloaded into `models/LLM/` only when the node runs, with
  progress text, and only if `downloads` allows it and the C2C setting "Never download models" is off
  (`C2C_NO_DOWNLOADS=1` and `MMX_PROMPT_WRITER_OFFLINE=1` also stop it).
- **Keys:** the same rules as Prompt Writer v2: the key comes from the environment variable you name, is sent only to
  localhost, its own service or `MMX_PROMPT_WRITER_HOSTS`, and never appears in the workflow, outputs or report. Type
  the variable's NAME. Text that is no variable name (a pasted key) is never repeated; the report then tells you to
  clear the box, save the workflow again and replace the key.
- **Guides:** the official MiniMax guides are not shipped (licence, see CREDITS.md). Put
  `VIDEO_PROMPT_WRITING_GUIDE_base_en.md` and `VIDEO_PROMPT_WRITING_GUIDE_ref_en.md` in `models/LLM/h3_prompt_guides/`,
  or let a run fetch them (pinned revision, SHA-256 checked); without them a built-in format summary is used and the
  report says so.
- Example: `workflows/h3_prompt_writer_reference.json`. Design: `docs/PLAN_h3_prompt_writer_node.md`.
- Tested here: unit tests on CPU (template for all modes, audit and repair, provider payloads on recorded HTTP, key
  rules, download gate, a tiny random transformers model). Not tested here: real cloud APIs, large local models, prompt
  quality on real H3 renders.

**Judge adherence (2026-12-07).** Optional `task` combo (`write prompt` default = as before; `judge adherence`), with
inputs `judge_frames` (IMAGE), `judge_prompt` (blank = brief) and `judge_samples` (default 8). A vision model rates
each clause of the prompt against frames sampled from the clip (present / partial / absent) and suggests a repaired
prompt. New outputs `judge_json` and `adherence_score` (0..1; -1 = NOT RUN: no frames, unparseable reply, or
writing). The node never loops; re-queue with the repair yourself. New preset **Qwen4 35B-A3B** is capability-gated:
it runs only when the installed transformers has `qwen4_moe` (checked at run time, never at import); otherwise the
node says so. Not tested here on real renders or the Qwen4 weights.

## MiniMax H3 Prompt Writer v2

Writes the structured H3 prompt for any H3 Family Presets task from a plain-language brief. It plans 8 fields (scene
and style, performance to preserve, identity to transfer, face motion, body and camera, mask region, temporal rules,
negative rules) and writes them into H3's six sections. The reference roles come from the task's template, so a model
cannot rebind `<Video 1>` or invent a `<Picture 3>`.

- **`template (no LLM)`** (default): deterministic, offline, no model. Replacement tasks state the plate's performance
  (expressions, mouth, head, body, timing) as the authority, plus the mask and consistency rules.
- **LLM backends**: Ollama, any OpenAI-compatible server (llama-server, LM Studio, vLLM), or the OpenAI / Anthropic /
  Gemini APIs. They refine the descriptive fields over HTTP only. **No model runtime is loaded inside ComfyUI.** The
  llama.cpp-based writer died with an *illegal instruction* when its prebuilt wheel met a CPU without AVX-512, and
  that kills the whole ComfyUI process. To use llama.cpp, run `llama-server` and pick `openai-compatible server`. `python tools/llama_cpp_probe.py [--model x.gguf]`, run with ComfyUI's Python, checks whether a llama-cpp-python install would hit that crash on this CPU, safely in a child process.
- Each backend is checked before the request: is it reachable, is the model present, is the key set. Transient errors
  (429 / 5xx / network) are retried. On any failure the node falls back to the template, or stops if `on_failure`
  says so. The report names the backend used, the time taken, which fields came from the model, and every repair.
- API keys are read from an environment variable that you name (`api_key_env`), are sent only in request headers,
  and never appear in the workflow, the outputs or the report. `MMX_PROMPT_WRITER_OFFLINE=1` forces the template
  everywhere.
- The server settings appear only when an LLM backend is selected. The Promptor LLM director still covers free-form
  prompts.
- The Promptor's Gemini provider also sends its key only in the `x-goog-api-key` header (until 2026-10-15 it put
  the key in the request URL, where a connection error could carry it into the error text and the log). Any
  error text it returns is cleaned of the key.

## Example workflows: full spine and masked face are complete (2026-11-18)

`h3_full_spine_pipeline.json` and `h3_masked_face_pipeline.json` used to be wiring skeletons. They are now complete
graphs: video in, H3 loaders, sampler, the generated crops stitched back onto the plate, and video out with audio.
The masked-face graph also feeds Control Hints into core's H3 Fun ControlNet. Pick your own model files. Details
are in `workflows/README.md`. Neither graph has been run end to end without H3 weights.

## Sigma Inspector: save the plot (2026-11-18)

The **H3 Sigma Inspector** plot now has **Save PNG** and **Save JSON** buttons next to Copy CSV. The PNG includes a
legend and the shifts used, so the file makes sense on its own. The JSON holds the shifts and every step. The plot
also comes back when you run an unchanged graph again: before, a re-run served from the cache left it empty.

## Color QC: per-frame trends and a JSON output (2026-11-18)

**H3 Color QC** now also measures, frame by frame:
- colourfulness, with its lowest and highest values and the trend over the clip;
- colour drift from one frame to the next, naming the frame with the biggest jump;
- chroma and luma histograms;
- a banding estimate (a heuristic, not a perceptual model);
- the colour difference to the reference (deltaE in Oklab), frame by frame when the reference is a clip of the same length.

All of it goes to the new `metrics_json` output, added after the existing outputs so saved workflows keep their links.
It also uses far less memory: a 49-frame 1080p clip with a reference peaked at 0.5 GB of extra RAM instead of 6.2 GB,
with the same scores.

## Panels inside subgraphs and readable errors (2026-11-18)

- With the Suite installed on its own, every node panel now stays live after **Convert to Subgraph** in Nodes 2.0.
  Before, the subgraph showed a dead copy of the panel. With the C2C Custom Node Packs also installed, only one copy of
  this fix runs.
- When a node fails, the plain-English error in the strip at the bottom of the node now wraps to up to three lines
  instead of being cut to a few words. Hovering shows the same message plus the original error line, not the raw
  traceback. The node grows to fit the message and shrinks back on the next run.

## Security: where the Prompt Writer may send your API keys (2026-11-18)

The Prompt Writer reads a provider key from the environment variable you name. A key from the environment is now
sent only to this machine (localhost), the key's own service (Anthropic / OpenAI / Gemini), or hosts you list in
`MMX_PROMPT_WRITER_HOSTS` (comma-separated; the Director's `MINIMAX_DIRECTOR_VLM_HOSTS` counts too), and the
variable must look like a key (`*_API_KEY`, `*_KEY`, `*_TOKEN`). Before, a shared workflow could name any variable
and send it to any server. If a key is held back, the node's log says why.

## Compact nodes: only the controls that matter (2026-11-18)

Every Suite node now shows only the controls that apply to its current settings and wiring, in collapsible sections
(e.g. Latent Upscale (Model) hides the model controls for plain resizing; Identity Fusion folds its expression
controls). Hidden controls keep their values and still run; the node resizes to fit in both renderers and inside
subgraphs. Saved workflows load unchanged. The Suite carries its own copy of the layout engine, so it works without
CustomNodePacks; with both installed, one engine runs.

## HDR inside the Suite: SDR -> HDR EXR, 4K join, dataset and training (v1.1.0, 2026-11-17)

18 nodes in **MiniMax H3/HDR** (search "H3 HDR"). Step-by-step: [`docs/HDR_HOWTO.md`](docs/HDR_HOWTO.md); five
example workflows in [`workflows/hdr/`](workflows/hdr/README_hdr.md); changes: [`CHANGELOG.md`](CHANGELOG.md).

- Values are scene-linear Rec.709, 1.0 = diffuse white; the model sees HDR through `diffhdr_log_16384`. All curve math
  lives in one file, `mmx_utils/hdr_math.py`. Nothing clamps after Log Decode; only the log signal is held to 0..1.
- (a) SDR clip -> HDR IC-LoRA (the SDR clip as `<Video 1>`) -> Log Decode -> Bias Correct -> half-float EXR.
  (b) the same + Regenerate STD at 4K -> Gain Map Join (HDR light from the draft, detail from the 4K picture).
  (c) dataset: Poly Haven / Hugging Face HDRIs -> camera-move clips -> SDR / log-HDR pairs. (d) training with
  ai-toolkit (`minimax_h3_ref2va`, loss on the HDR target only) as a background job with a log and loss curve.
  (e) eval: error in stops per brightness band.
- Downloads and training run in the background, show progress, can be cancelled and skip what is already done.
- Tested on synthetic data on CPU (curve round trip < 1e-4 relative up to 16384x white, EXR keeps values > 1, HDR10
  tags, job cancel / resume). **Not tested here**: the real H3 model, the HDR LoRA, a GPU, real downloads or a real
  training run, so picture quality is not verified.

## Real HDR from H3 (experimental, 2026-11-11)

HDR preview route (2026-12-14): `POST /c2c/hdr/tonemap_preview` turns a float EXR from ComfyUI's `input/` or
`output/` folder into an 8-bit PNG (exposure, gamma, view transform sRGB / Rec709 / ACES-filmic / none) with the
source min / max and the clipped-pixel percentage in response headers. It answers the ComfyUI page on this machine
only; paths outside those two folders are refused.

H3 was trained on SDR video, so it emits SDR. Pushing that through an inverse log curve gives a valid 16-bit file
with the highlights still clipped. The proven route to real HDR is a LoRA that teaches the model to work in a log
code (Lightricks' LumiVid / LTX SDR-to-HDR IC-LoRA). The plan, the research and the owner / developer work split are
in the workspace's `docs/research/l9178_minimax_hdr_rnd.md`. Shipped so far:

- **`tools/h3_vae_log_probe.py`.** Measures which log code (ACEScct, ARRI LogC3, LogC4) the H3 video VAE carries
  best, on your own HDR footage. For each code it reports clipping before and after the VAE, the error below and
  above diffuse white (how much highlight detail comes back), per-stop error, colour drift in shadows and highlights,
  frame-to-frame flicker and fake-HDR footroom, next to what the colour curve alone would lose. It ends with PASS,
  FAIL or NOT VERIFIED per code (the thresholds are provisional until real runs set them). The report also names the
  H3 checkpoint, VAE and ComfyUI version, and says whether the input had alpha (the H3 VAE cannot carry it). Run it
  on the GPU box:

      python tools/h3_vae_log_probe.py --comfy <ComfyUI> --vae <h3 vae .safetensors> --model <h3 checkpoint>           --full-hash --input shot.####.exr --fps 24 --out p.json

  Not run on real H3 weights yet: no curve is chosen until it is.

- **H3 HDR Roundtrip `code_space`** (appended input, default off = unchanged).
  - `to_view` encodes ACEScg scene-linear into the chosen log code.
  - `to_scene` decodes generated log frames back to ACEScg, and flags fake HDR (pixels below the curve's black code).
  - Save Video (C2C) writes the result as 16-bit LogC3 DPX or half-float EXR.
- **`tools/h3_hdr_dataset.py`** builds the training set from Poly Haven HDRIs (CC0) and your ACEScg EXR plates:
  - Track B targets: log-coded 17n+5 clips, dithered 8-bit FFV1;
  - Track C inputs: degraded SDR renderings, with a held-out tone curve;
  - a parent-disjoint train / val / test split (`--test-parents` holds out whole cameras or shots), checked when the
    build ends, and `manifest.json` with each clip's source and target identity, frame range, frame rate, colour
    spaces, exposure, precision and provenance (`--teacher-sequence` marks LTX-generated reference footage);
  - a precision audit of the target path. An 8-bit level is about 0.07 stops (about 5 %) at mid grey in ACEScct or
    LogC4, so a 16-bit lossless copy of every target is kept by default until `--vae-probe` (a probe report from
    the real H3 VAE) shows that 8-bit is precise enough.
- **Training ([docs/training/h3_hdr/](docs/training/h3_hdr/README.md)).** ai-toolkit (MIT) pinned to one commit,
  with two configs:
  - Goal A: H3 generates in a log code.
  - Goal B: SDR-conditioned reconstruction, from side-by-side SDR / log pairs.

  `tools/h3_train.py` does the rest:
  - checks a config against the pinned trainer (only the video-path block layers are adapted; no audio, no invented
    losses, H3's frame grid, train split only);
  - launches the training with a seed and a run manifest (commit, config / dataset / model hashes, pip freeze);
  - checks the exported LoRA.

  No adapter has been trained yet: that needs the GPU box.
- **`tools/h3_hdr_qc.py`** is the checkpoint report. It checks:
  - the fake-HDR footroom;
  - stops above white;
  - exposure and highlight flicker;
  - against a reference: PU21-PSNR, per-stop error and shadow colour drift.
  It prints PASS / CHECK lines against the acceptance targets, and ends with one HDR verdict (below).
- **`tools/h3_hdr_deliver.py`** takes decoded frames to the finished files. The steps, in order:
  1. the log code is interpreted, giving scene-linear ACEScg;
  2. exposure is applied;
  3. alpha is kept or composited over a plate;
  4. HDR QC runs;
  5. the outputs are written:
     - **EXR**: half float, ACEScg chromaticities, alpha;
     - **DPX**: any log curve, 10 / 16-bit, transfer "Logarithmic";
     - **HLG**: BT.2100, 10-bit 4:4:4 HEVC, BT.2020 / ARIB STD-B67 tags; diffuse white at 75 %, so HLG holds about
       1.9 stops above white and the report says what was clipped;
  6. every file is read back and checked, and `<name>.delivery.json` is saved beside them.

  **The HDR verdict** is PASS only when highlight information above diffuse white is measured. A 16-bit file or an
  EXR alone never passes. The QC fails or flags:
  - an 8-bit picture stored in a deeper file;
  - highlights clipped at one level;
  - a smooth boost with no highlight detail;
  - negative light;
  - exposure flicker or pumping, highlight flicker, chroma instability, jumps between frames;
  - gamut excursions;
  - broken alpha;
  - misalignment with the reference.

  Tested on synthetic frames: a textured HDR scene PASSES; the same scene as an expanded 8-bit SDR FAILS. It is
  still a command-line tool; a ComfyUI node for it is waiting on the owner's go-ahead.
- The curves and camera gamuts are NukeMax's (vendored, `mmx_vendor/hdr_curves`). They match OpenColorIO's ACES
  configs, including CAT02 for ARRI / Sony gamuts.

Not run on H3 weights or a GPU yet: NOT VERIFIED.

## H3 Hybrid HDR (Singularity colour without FL2VA damage)

Method: for matched checkpoints, `D = FL−Ref`, `Δ = Sing−Ref`, `a = clamp(⟨Δ,D⟩/⟨D,D⟩,0,1)`, `H = Δ−a·D`; compress `H` per layer to rank‑r LoRA.

This is a **checkpoint-delta experiment**. `H` keeps whatever else differs between the checkpoints (training,
pruning), so it is not proof that H3 learned HDR.

Safeguards:
- **Same variant:** the three checkpoints must be the same H3 variant (block count, hidden size, pruned or full).
  At apply time the LoRA is checked against the model the same way, and refused when under 90 % of its layers match.
- **Global layers are a visible switch:** layers outside every block (`include_global_parameters`, CLI
  `--exclude-global`) are applied or skipped by choice; the report counts matched, global, skipped and applied
  layers.
- **Safe output:** the file is written only when every factor is finite, and atomically (a failed run leaves an
  older file untouched). It carries its provenance (source hashes, variant, rank, blocks) inside, plus a
  `.report.json` beside it with per-layer SVD figures.

**Memory:** the source weights are read one at a time, but the extracted factors stay in RAM until the file is
written:
- up to about 0.6 / 1.2 / 2.4 GB at rank 64 / 128 / 256 on full H3;
- plus about 5.5 GB while the largest layer is processed.

These figures were measured at 1/8 and 1/4 scale and extrapolated to full size.

**Extract** (once, on GPU box):

```bash
python tools/h3_hybrid_extract.py \
  --ref ref2va.safetensors --fl fl2va.safetensors --sing singularity.safetensors \
  --out models/loras/h3_hybrid_hdr.safetensors --rank 64 --blocks 25-49 --report hybrid_report
```

Or use node **MiniMaxH3_HybridExtract** in ComfyUI.

**Apply**: wire **MiniMaxH3_HybridHDR** on a Ref2VA MODEL before sampling (`strength` 0.5–1.0, blocks 25–49 default).

**Late-step HDR**, two ways:
- **Two-stage** (with the default `mode` = constant merge): sample the early steps with plain Ref2VA, then continue
  with the HybridHDR MODEL via `KSamplerAdvanced` start/end steps or `SamplerCustomAdvanced`. Do **not** use
  SplitSigmas on H3.
- **One run** (`mode` = scheduled, experimental). The LoRA is installed once, and its strength follows the sampling
  sigma: off above `start_sigma`, rising over `ramp_in`, falling over `ramp_out`, off below `end_sigma`, with a
  linear / smoothstep / cosine shape.
  - `apply_to` = `text + visual rows` keeps the adapter off H3's audio rows. Audio can still shift a little,
    because it attends to the adapted video.
  - Tested on core 0.39's patcher with a small stand-in model: strength 0 = no change; constant = the merge; the
    window and ramps are exact; re-applying does not stack; an interrupted step leaves the model as it was.
  - **Not yet run on real H3**: use the two-stage way for work you rely on.

`include_global_parameters` (default on, as before): LoRA layers outside every DiT block (embeddings, refiner,
output heads) are applied whatever the block range. Turn it off to apply only blocks `block_start`-`block_end`. The
report lists matched, global, skipped and applied layers.

**A/B workflow**: `workflows/h3_hybrid_hdr_ab.json` — Ref2VA vs Singularity vs HybridHDR @0.5/1.0 into **MiniMaxH3_ColorQC**.

See `docs/PLAN_h3_hybrid_hdr.md` for limits and report interpretation.

## Masks, keyframes and long-take repair (ported 2026-10-22)

These nodes are ported from community H3 packs; CREDITS.md has the sources and licences.

- **H3 Set AV Noise Mask / H3 Clear AV Noise Mask** set or remove the denoise masks of an H3 AV latent, one per
  stream (video and audio).
  - Core's Set Latent Noise Mask writes one tensor, which H3 reads as video only, so protected audio gets
    regenerated.
  - Here the frame mask is snapped to H3's own grid: latent steps of 1 or 4 frames and 32 px tokens.
  - `video_lock` keeps every frame, so only the sound is re-sampled; `audio_lock` keeps the sound.
- **H3 Hard Keyframes (protected stills)** writes still images into the latent at chosen frames and protects them,
  where core's Add Guide only suggests them. Single-frame positions are 1, 18, 35, 52, ... Anywhere else protects the
  4-frame latent step the frame falls in.
- **H3 Blend Latents By Frames, H3 Keyframe Mask, H3 Mask Levels** fix the "photocopy" drift of long chained shots:
  run a short refine pass (denoise about 0.5) on the new segment, then blend it back in by frames. For example,
  `0:0, 22:0, 44:1` keeps the frames that join the previous segment and fades to the refined detail by frame 44.
- **H3 Context Taper Noise (frames / latent)**, experimental: tapered noise on the carried context of a Motion
  Context chain. H3 then keeps the motion but stops copying the old colour, which matters in character-swap chains.
  Validated upstream, not yet on these workflows. It is not for H3 Continuation, whose pinned head must come back
  unchanged.

## Bridges, frozen endings and seams (ported 2026-10-22)

- **H3 AV Bridge / H3 AV Bridge Assemble** generate the MIDDLE between two existing clips.
  - The end of clip A and the start of clip B are encoded into the target and protected, picture and sound.
  - Only the middle is generated, so it starts exactly where A ends and lands exactly where B begins.
  - Kept frames are a shared video / audio boundary: 39, 90, 141 ... (39 + 51k).
  - Assemble joins A + middle + B with the sound cut on exact sample boundaries.
- **H3 Continuation Commit `freeze_tail`**: H3 often ends a clip by freezing on its last image (FL2VA), and a frozen
  tail carried into the next segment carries the freeze on.
  - `report` measures it.
  - `cut before it` shortens the segment to the longest 17k+5 length that ends before the freeze, so the next
    segment continues from moving frames. Frames and sound stay exact (tested).
- **H3 Seam Correction** works on the decoded film.
  - It finds the seams between segments and removes their exposure / colour steps (affine or MKL).
  - Options: motion jolts (optical-flow warp + blend at the seam) and single flash frames.
  - Real shot cuts are left alone when PySceneDetect is installed (`pip install scenedetect`). Without it, every
    exposure step counts as a seam, and the report says so.
- **Refining only the sound:** H3 Set AV Noise Mask with `video_lock` on, then a sampler at denoise 0.4-0.6. The
  picture stays as it is, and the sound is re-sampled around the original.

## Tagged references: write @tags in the prompt (ported 2026-10-23)

- **H3 Tagged Picture / Video / Audio** register references under @tags. Chain them in the order you want them
  numbered. A video can carry its soundtrack, with its own tag (blank: `@<tag>_audio`).
- **H3 Tagged Reference to Video** is core's MiniMax H3 Reference to Video driven by those tags.
  - Only the references the prompt mentions are sent to H3.
  - Each @tag is replaced by the label core gives it: pictures first, then each video (its soundtrack's
    `<Audio N>` just before its `<Video N>`), then standalone audio.
  - Example: `<Subject 1> has the face of @hero_face and moves like @performance.` becomes
    `<Subject 1> has the face of <Picture 1> and moves like <Video 1>.`
  - `compliance`: strict stops on an unknown @tag or more than 9 pictures / 3 videos / 3 audios; soft turns those
    into warnings; disabled leaves the @tags as written.
  - The `compiled_prompt` and `report` outputs show what was sent.

## High resolution: tiled diffusion and the 3D latent upscaler (ported 2026-10-22)

Design: `docs/h3_tiled_sampling_design.md`. Both nodes are experimental until measured on a GPU.

- **H3 Latent Upscale (Model)** resizes the video half of an H3 latent to a new pixel size; the audio half passes
  through untouched.
  - `method = model` uses the trained H3 3D latent upscaler. Put `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`
    (or `_bf16`) from [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)
    (Apache-2.0) into `models/latent_upscale_models`. Pickle files (`.pth`) are refused.
  - The other methods interpolate without a model, like core's Upscale Latent.
  - The whole clip runs in one pass. `chunk_latent_steps` trades memory for an approximate result: the network's
    normalisation sees the whole clip.
  - Then re-sample at low denoise to add detail, with conditioning made for the new size.
  - **Any aspect ratio (2026-11-14).** The network is fully convolutional, so the output shape is limited only by
    H3's 32 px grid and by memory, never by 16:9.
    - `aspect` takes `source` (default) or a preset: 1:1, 5:4, 4:5, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 1.85:1, 2:1,
      2.39:1, 21:9. Or `custom` plus `custom_ratio` (e.g. `2.39:1`, up to 8:1). It applies with `size_by = scale`
      or `megapixels`; with `width / height` the box sets the ratio.
    - `fit` decides how the picture fills the new shape:
      - `auto` (default) is exact when the ratios match; otherwise it stretches, exactly as before 2026-11-14, and
        the report carries a WARNING naming contain / crop / pad;
      - `contain`: the whole picture, at a smaller output;
      - `crop`: fill the shape and cut at `anchor`;
      - `pad`: the whole picture, with a padded border. The border is marked in the noise mask, so the next sampler
        pass generates it;
      - `stretch`: an explicit distortion.
    - The report lists the requested size and ratio, the legal size, the actual ratio and how far it is off.
    - The node shows only the inputs that apply: `aspect` with scale / megapixels, `custom_ratio` for a custom
      aspect, `anchor` for crop / pad, `pad_fill` for pad. Hidden values are kept.
    - The report warns above the 4x scale the network was trained for, and when a plain (non-AV) noise mask had
      to be dropped. `crop` counts the picture's size before cutting against the 33 MP limit.
    - It also takes a plain H3 video latent (straight from VAE Encode, no audio) and returns the same kind.
    - Saved workflows give the same size and result as before. A box whose ratio differs from the clip used to be
      stretched silently; it still is under `auto`, but the report now says so.
    - Shapes are tested for every ratio, from portrait, square and landscape sources, through interpolation and the
      network's architecture. A run with the trained checkpoint on a GPU is not verified yet.
- **H3 Tiled Diffusion** patches the model so every denoising step runs tile by tile and the predictions are blended.
  - All tiles share the same sigmas and noise, so no overlap is frozen and no seam is repaired afterwards.
  - Each tile keeps its global frame positions, so it predicts what the full frame would there.
  - Masks and core's Apply MiniMax H3 Fun ControlNet are split per tile; the audio is whole in every tile.
  - Use it with any H3 sampler, or with H3 Split Upscale with `spatial_split_param` unconnected.
  - It costs more time than one full-frame call (the report gives the factor) and bounds memory to one tile.
  - Not with a block cache (First Block Cache, T8) or the Mask-Aware ControlNet: the node says so and stops.
  - Kill switch: `MMX_TILED_DIFFUSION=off`.
- **H3 TST Attention (experimental)** is a training-free correction against temporal flicker and small faces that
  break up (Spectral Transport Homeostasis, [arXiv 2609.08505](https://arxiv.org/abs/2609.08505)).
  - For every video attention call it measures, per head, whether the frames over-mix or fragment, and scales the
    video queries to pull them back; strongest in deep layers and early steps.
  - `tau` 0 passes the model through (the A/B baseline); 0.1-0.3 is the usual range.
  - Put it after other attention patches. One summary line per sampling run in the console shows how many calls it
    corrected and by how much. Kill switch: `MMX_TST=off`.
  - Upstream calls its effect limited; it is unmeasured on H3 here.

- **H3 Split Upscale** (samples each tile to completion, then stitches):
  - Odd latent sizes (720p has 45 latent rows, 2160p 135) are now sampled on the DiT's 2x2 patch grid: the last
    tile no longer starts on an odd row, and an odd-sized edge tile is padded by repeating its edge, with the pad
    frozen. Before, H3 padded such tiles circularly, so a tile's top row shared a patch with its bottom row.
  - New options on H3 Spatial Split Params (advanced, off by default, so saved workflows behave as before):
    `brightness_match` (per frame), `dynamic_fade` (narrowing / widening over the steps), `overlap_blend`
    (linear / smoothstep / midpoint), `masked_area_noise`, and equal tiles with `grid_rows` / `grid_cols`.
  - A Fun ControlNet on the model (core's Apply MiniMax H3 Fun ControlNet) now follows the split: each tile and chunk
    gets only its own part of the control video, mask and source video. It used to be refused whenever the run was
    split. The H3 Mask-Aware ControlNet is still refused for split runs (its gate is built for the whole frame).

## H3 Open Regen: one node for Regenerate and IC (2026-11-26)

**H3 Open Regen (Regenerate + IC)** regenerates a draft video in one node.
- **Inputs:** the base model (FL2VA for Regenerate, Ref2VA for IC), the H3 text encoder, the video and audio VAEs, the
  draft's frames and fps, and a prompt.
- **Outputs:** finished frames at 24 fps, the soundtrack cut to them, the refined latent, and a report.

What you set:
- **`mode`:** *Regenerate (rdh9616)* (merged LoRA + Sharp curve branches, `start_sigma` 0.8) or *IC (2K IC)* (IC LoRA
  after HyperFlow and LMS Sharp, Reference to Video with the draft as `<Video 1>`, SigmaShift 12 / 3, up3 / up4 / hf8).
  Only the chosen recipe's settings are shown.
- **Size:**
  - `size_by` megapixels keeps the chosen `aspect` (default: the draft's own ratio) at that pixel count. 3.69 is
    2560x1440.
  - `size_by` width / height gives an exact size; `fit` decides contain, crop, pad or stretch.
  - Everything snaps to H3's 32 px grid. Above 2K the latent upscaler runs two passes.
- **Decoding:** the core H3 VAE (default, best fidelity) or NVIDIA's fast decoder.
- **Colour:** `colour_lock` (default 1.0) puts each frame's colour and broad contrast back to the draft's, keeping the
  new detail and clamping nothing. `colour_method` local also fixes regional drift.
- **HDR (`hdr`, off by default):** set it to `auto` and use the `hdr_images` output: scene-linear float frames at the
  output size, for H3 HDR Save EXR Sequence. `images` stays what it was: an SDR picture for an SDR source.
  - An HDR source keeps its own light (label `measured`).
  - An SDR source gets light above white only where it was clipped, and that light is generated: by an HDR LoRA you pick
    (`hdr_lora`, experimental, not yet checked with real weights), or without weights by smooth growth.
  - How much light: codes from .957 upward count gradually, white counts fully, and nearby frames are averaged where the
    picture is the same. So a sky that wobbles between 8-bit codes 250 and 252 changes by at most .08 stops per frame
    (synthetic test), and one hot pixel does nothing. A clip that never reaches white gets no added light. If it does reach
    white somewhere, an even area at .97 elsewhere also gets some (.7 stops without weights).
  - ACES view: its exact way back is steep near white. Codes 250 and 252 alone lie .4 stops apart, so 8-bit noise in a
    nearly white sky stays visible there.
  - `hdr_info` and the report say which of these it is. If nothing is above white they say NOT HDR.
  - Linear (EXR) source: set `input_space` to `linear_hdr` if little or nothing in it is above 1.0. `auto` then reads it as an
    SDR picture and the midtones come out wrong by up to 3 stops. With `hdr` on, the report starts with a warning when a few
    pixels are above 1.0, or when all values are exact 16-bit floats. A dark linear clip that was resized or graded in
    between can not be recognised.
  - Single pixels above 1.0 in a source read as SDR are cut to white when the clip is resized to the draft canvas. A source
    that already has that size keeps them. The report says which happened.
  - RAM from the decode on, beside the source, measured in output-size float32 clips (124 frames, CPU stand-in VAE, without
    the VAE's own work memory; the same for stretch, pad and crop): `full frames` 2.1; `EXR only` 1.3 for an SDR source, 1.6
    for an HDR source. One clip is 5.1 GiB at 2K and 11.6 GiB at 4K. An SDR source also keeps one copy at draft size.
    RAM and disk are checked before the first large copy. With `hdr` on, an HDR source is coded frame by frame (.2 source
    clips extra before the encode, instead of 5.8); with `hdr` off it works as before.
  - `save_prefix` and the EXR writer are checked before sampling. Stop or an error after sampling keeps the finished latent.
  - While `hdr` is on, every VAE encode and decode runs in fp32, whatever `decode_precision` says; the report confirms it, or
    warns when a VAE can not (quantized weights, or out of memory in fp32: then it decodes at the VAE's own precision). So `images` can differ by rounding from a run with `hdr` off.
  - API: `"hdr": "auto"` is enough, its settings are optional. An unknown word is an error.

The older 14 Regenerate STD / IC nodes are under **MiniMax H3 / DEPR** and still load saved workflows.

**Status:**
- UNIT TESTED on CPU with stand-in models.
- The node's sampling path INTEGRATION TESTED on a real tiny H3 model (core 0.46.3).
- NOT VERIFIED with real weights, on a GPU, or for image quality.

## Temporal windows, prefix carry, Multi Guide, Reference to Video HiRes (mo-akkakk, 2026-11-26)

Ported from mo-akkakk's MIT pack (see CREDITS.md):
- **V2V Temporal Window & Spatial Tiles:** long or high-resolution V2V. `carry_mode` prefix starts each window with
  the previous window's last frames, frozen and kept exactly.
- **Long Generation:** long text-to-video and image-to-video with a prompt timeline.
- **Multi Guide:** many guide frames in one node, each with `frame_idx` and `until_step`.
- **Reference to Video HiRes:** reference videos given to the model at the generation's size.

Upstream's own tests pass against the Suite copy (real core H3 model and samplers, CPU).

**Added by the Suite: `start_frames` / `start_audio`** (V2V and Long Generation, optional, at the end of the inputs).
Frames you give here are frozen at the very start of the video. They are kept exactly as encoded, not generated
again, and the video continues from them. This uses the same mechanism as the prefix carry between windows.
- **Extend a clip:** feed the last 22 or 39 frames of a previous clip (and its audio) to continue it with no seam.
- **Pin a first frame:** feed one image to make it frame 0 exactly.
- 1-4 images use the first image only; 5 or more use the largest 17k+5 clip.
- Frames at another size are centre-cropped to the generation size; frames already at that size are not touched.
- Needs `vae`, plus `audio_vae` for the audio.

**Status:** UNIT TESTED on a tiny real H3 on the CPU. The frozen tokens come out within 5e-07 of the encoded latent in
windows, own_tile tiles, sync tiles and a single pass. NOT VERIFIED with real weights or on a GPU.

**Added 2026-12-14: `tile_shift`** (V2V, last input, experimental, `tile_carry` = sync only). `off` (default, unchanged):
tile overlaps are feather-averaged every step. `spot` (SpotDiffusion, arXiv 2407.15507): each step every pixel comes
from exactly one tile, and the seam moves across the overlap from step to step. No extra model calls.
**Status:** UNIT TESTED on CPU (weights sum to 1 on every cell; `off` is bit-identical to the default). Seam quality
NOT VERIFIED: no GPU A/B has been run yet.

## Regenerate STD (Open-H3): a draft to 1080p / 2K / 4K (ported 2026-11-16)

Ported from [rdh9616/ComfyUI-Open-H3-Regenerate](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate) @ `46ff778`
(Apache-2.0; NVIDIA's fast decoder Apache-2.0), rebuilt on core 0.39 and the Suite's own pieces: the 3D latent
upscaler engine, the 17k+5 helpers and the AV noise-mask layout. It regenerates a low-resolution draft (an H3 draft or
another model's video) with NVIDIA's refine recipe: the draft is upscaled in latent space, re-noised to sigma 0.8
(or the 0.909375 release grid) and refined in 3 Euler steps at CFG 1 with one merged LoRA. Menu: MiniMax H3 /
Regenerate STD. **Status: IMPLEMENTED and UNIT TESTED on the CPU with tiny tensors; NOT VERIFIED with real weights,
on a GPU, or for image quality.**

| Node | What it does |
|---|---|
| H3 Open Regen · LoRA | merged refiner + LightX2V FL2VA Turbo + LMS Sharp LoRA (Diffusers keys mapped to ComfyUI's H3), plus the 50 Sharp AdaLN curve branches; `report` says the mapped modules, the curve mode and whether the curve table is the reference one |
| H3 Open Regen · Sigmas | 3 steps 0.909375 / 0.857 / 0.667, 2 steps 0.7 / 0.494, or the shift-6 grid from `start_sigma` |
| H3 Open Regen · Prepare Draft | 24 fps (nearest frame), max_frames, cover-scale + centre crop to 768p / 576p / keep, pad to 17k+5 frames; `frame_count` = the real frames |
| H3 Open Regen · Latent Upscale | the Suite's upscaler to 768p / 1080p / 2K / 4K (computed 1088 / 2176 rows; 4K = two passes via 2K); video or AV latent in, same kind out |
| H3 Open Regen · Refine Latent | AV latent: the video regenerates, the audio stream (encoded silence, the draft's audio or the latent's own) is held clean |
| H3 Open Regen · Fast VAE Decode | NVIDIA's fast decoder (24 layers, no tiling), strict load, falls back to the connected H3 VAE when VRAM is short |
| H3 Open Regen · Finish Frames | drops the padding, crops 1088 -> 1080 / 2176 -> 2160, cuts the soundtrack to frame_count / 24 s |
| H3 Open Regen · Save / Load Refined Latent | the refined latent is written to `output/open_h3_latents/` before decoding, so a failed decode never costs the refine; files from upstream load too |

Workflows in `workflows/`: `h3_open_regen_std_draft_video_to_2k.json` (Load Video -> Prepare Draft -> VAE Encode ->
Latent Upscale -> Refine Latent -> sampler (FL2VA -> Open Regen LoRA -> BlockSparseAttention) -> Save -> Fast VAE
Decode -> Finish -> Create Video 24 fps), `h3_open_regen_std_prompt_to_2k.json` (a 768p FL2VA + Turbo draft; its AV
latent goes straight to the upscaler; the Turbo LoRA stays on the draft branch) and
`h3_open_regen_std_decode_saved_latent.json` (resume after a failed decode).

**IC in the same nodes (2026-11-25).** The Open Regen nodes also run slmonker's Open-H3-Regenerate-2K-IC recipe, so
you need no separate IC nodes. In the IC recipe, the draft is `<Video 1>` of a core **MiniMax H3 Reference to
Video** pass, and an IC LoRA rebuilds it on the Ref2VA model. Set the nodes like this:
- **Prepare Draft:** `fps_map` floor, `min_real_frames` 113, max_frames 124.
- **LoRA:** `speed_lora` HyperFlow 8-step, `sharp_lora` LMS Sharp r64, `lora_name` the IC LoRA (Diffusers or ComfyUI
  keys), `curve_name` none.
- **Sigmas:** `grid` IC up3 (or up4 / hf8 / custom).
- **Refine Latent:** `reference_latent` = the Reference to Video LATENT. Its width / height / length must equal the
  upscale target, e.g. 2560 x 1440 x 124.

Example: `workflows/h3_open_regen_ic_draft_to_2k_unified.json`. The default inputs keep the standard Regenerate
recipe. The older `H3 Open Regen IC ·` nodes still load for saved workflows. **Status: IMPLEMENTED and UNIT TESTED
(CPU, tiny tensors, also against core 0.46.0); NOT VERIFIED with real weights or on a GPU.**

Temporal rules: 24 fps everywhere; clips are 17k+5 frames (latent 5k+2 steps, audio 40 Hz); `frame_count` travels
from Prepare Draft to Save and Finish so the padding is always trimmed; the model never hears the source audio (it is
pinned); the output soundtrack is the source's (or the draft's decoded audio), cut from t = 0. The source must start
at t = 0.

Models (file names from upstream; **every source UNVERIFIED, nothing is downloaded, no weights are shipped**; weights
keep their own licences, mostly the MiniMax H3 Community License, which the code licence does not cover):

| File | Folder | Claimed source (UNVERIFIED) |
|---|---|---|
| `open_h3_regenerate_2k_lora.safetensors`, `sharp_curve_branches.safetensors` | loras | HF Efficient-Large-Model/Open-H3-Regenerate-2K |
| `fast_h3_vae_noncausal_24l.safetensors` | vae | same repo, `vae_fast/` |
| `minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` (or `_fp16`) | latent_upscale_models | same repo or LBH-123-AI |
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors`; `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (curve table only) | diffusion_models | Comfy-Org/MiniMax-H3 |
| H3 text encoder, `minimax_h3_video_vae_fp16`, `minimax_h3_audio_vae_fp32` | text_encoders / vae | Comfy-Org/MiniMax-H3 |
| draft only: `minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16` | loras | LightX2V |

Choices made for the owner's open questions (easy to change: constants at the top of `mmx_nodes/open_regen.py`):
start_sigma default 0 (release grid) with 0.8 in the workflows; upscaler `.safetensors` only (pickle files are not
listed); the fast decoder is ported and loaded strictly; upstream's Video-to-Prompt node is not ported (use H3 Prompt
Writer / H3 Vision); the LoRA RAM copy is bf16 by default (fp32 under advanced); core 0.39 only; upstream node ids
are not registered as aliases, so upstream workflows need re-wiring. Changed from upstream: the LoRA cache copies
every tensor off the file's memory map (upstream kept the file locked on Windows), the upscaler device follows
ComfyUI (CUDA / ROCm / XPU), and the draft audio is resampled with core's `comfy.audio` (no torchaudio).
Limits: 4K is two upscaler passes; upstream's quality figures (fast decoder PSNR, before / after) are unevidenced
here.

## Regenerate 2K IC (Open-H3): a draft as `<Video 1>` to 2560x1440 (ported 2026-11-16)

A separate pipeline from Regenerate STD. Ported from slmonker's ComfyUI-OpenH3Regenerate2KIC @ `a85bd96` (Apache-2.0;
it follows the NVlabs/Sana `sol-engine` Open-H3-Regenerate-2K-IC work). The draft rides as the `<Video 1>` reference
of core's MiniMax H3 Reference to Video (Ref2VA) while an in-context (IC) LoRA regenerates it at 2560x1440. Menu:
MiniMax H3 / Regenerate IC. **Status: IMPLEMENTED and UNIT TESTED on the CPU with tiny tensors; NOT VERIFIED with
real weights, on a GPU, or for image quality.**

| Node | What it does |
|---|---|
| H3 Open Regen IC · Prepare Draft | 24 fps by floor mapping, at least 113 real frames, 124..362 frames on 17k+5; outputs `frame_count` and `real_frames` |
| H3 Open Regen IC · Official Prompt | the upstream task prompt word for word, plus your caption |
| H3 Open Regen IC · Sigma Grid | up3 (0.834942 / 0.696852 / 0.468753 / 0), up4, hf8, or a checked custom list; use with Sigma Shift 12 / 3 |
| H3 Open Regen IC · Compose Target Latent | puts the upscaled video into core's Ref2VA latent with the audio pinned; silence is encoded with the audio VAE at run time (an optional asset you place in `models/h3_assets` works for 124 frames) - never zeros pretending to be silence |
| H3 Open Regen IC · LoRA Chain | fixed order speed LoRA (HyperFlow 8-step; DMAD 4-step accepted) -> LMS Sharp -> IC LoRA; the official IC LoRA file is converted at load time, a ComfyUI-keyed one is used as is |

Use the Suite's H3 Latent Upscale (Model) for the one-pass upscale to 2560x1440 (core 0.39 has no
LatentUpscaleWithModel). Models (file names from upstream; **every source UNVERIFIED, nothing is downloaded, no
weights are shipped**): the Ref2VA bf16 model (or the hybrid FL2VA/Ref2VA one), the IC LoRA, HyperFlow 8-step, LMS
Sharp r64, the bf16 latent upscaler (`.safetensors` only).

Example workflows (2026-11-17): `workflows/h3_open_regen_ic_draft_to_2k.json` (HyperFlow 8-step chain) and
`workflows/h3_open_regen_ic_t2va_to_2k.json` (DMAD 4-step chain). Load Video -> Prepare Draft -> VAE Encode ->
Latent Upscale (Model) to 2560x1440; Official Prompt -> Reference to Video with the draft as `ref_video_0` at the
same 2560 x 1440 x 124; Compose Target Latent; Ref2VA -> LoRA Chain -> Sigma Shift 12 / 3; up3 sigmas, Euler, CFG 1,
seed 42; VAE Decode -> Create Video with the draft's audio. Model widgets hold file names only. Checked by the wiring
test (types, links, widget values) - not run with real weights.

## Sigma Presets (official templates)

**Sigma Presets** gives the sigma schedule, sampler, cfg and steps of a model as ComfyUI's official workflow
templates ship them, with a graph and a how-to.
- Models: MiniMax H3 Ref2VA / FL2VA (both with their turbo LoRAs) and FastH3; Wan 2.1, Wan 2.2 (lightx2v), Wan
  Animate 2; Flux.1 dev / schnell, Flux.2 dev / Klein; SDXL, SDXL Turbo, SD 1.5, SD 3.5; LTX-2 / 2.3 / 2.5 (each
  stage); HunyuanVideo 1 / 1.5; Qwen-Image; Z-Image / Turbo; Chroma; HiDream.
- Each preset names the template it comes from (comfyui-workflow-templates-json 0.1.104), the model's trained shift
  from core, and any speed LoRA or distilled model its step count needs.
- The curves are computed by ComfyUI's own scheduler code; connect your model to use its own shift. For H3 the graph
  also draws the audio clock.
- Outputs: `sigmas`, `sampler` (for SamplerCustom / SamplerCustomAdvanced), `cfg`, `steps`, the `graph` and the
  `how_to` text.

## Dual-clock shim (P4 — not shipped)

On ComfyUI core `180060c` and later, `ModelSamplingAV` is native (`comfy/model_sampling.py`). A dual-clock sampler shim is a no-op — use core **MiniMaxH3SigmaShift** or our **MiniMaxH3_SigmaShiftLocked** for ratio-locked shifts.

## Workflow

**Task workflows** (A16): 14 ready-to-load graphs in `workflows/tasks/`, one per task:
- text / image to video, reference to video with guides, reference image editing;
- masked character replacement (zero offset, bit-exact outside the mask), masked ControlNet, exact protected edits;
- stable high-resolution crops;
- long-form continuation (from text, editing a long plate, following a long soundtrack);
- face / head replacement, whole-frame object / background edits, tiled enhancement;
- latent persistence.

Each graph carries a guide note (models, variants, inputs, controls, output, limits) and titled stage groups.
They are built in ComfyUI's own front end and validated by the server, but not run on H3 weights:
`workflows/tasks/README.md`.

Older pipelines: `workflows/h3_masked_face_pipeline.json` and `workflows/README.md` (runtime untested without H3
weights).

Recommended sampling chain after N4:

`N4` → `P10 ProtectedLayerGuard` → `P11 AcceleratorConflict` → `P1 SigmaShiftLocked` → `P3 LegalScheduler` → sampler

## Tests

The test suite stays on the developer's machine and is not in this repository (owner rule 2026-10-23). Where it
exists locally:

```bash
cd ComfyUI-MiniMaxSuite
python run_tests.py
```

One test file per `mmx_nodes/` and `mmx_utils/` module. CPU-only; no weights required. CI boots ComfyUI with this
pack and fails on an import failure, no registered node or a traceback from the pack (`.github/c2c_boot_check.py`).

## Fix 2026-12-10: settings read fresh, video tags that are not UTF-8

- C2C settings: two quick saves of the settings file that carry the same file time are both picked up, instead of the first one sticking.
- Video reading: a file whose title or other tags are not UTF-8 loads instead of failing, also with PyAV 19. ProRes colour tags are kept on PyAV 19.

## Shared editor window and text size (2026-12-11)

- The shared C2C interface files are up to date with ComfyUI-CustomNodePacks (this pack keeps its own Nodes 2.0 row fix in `node_panel.js`): the smallest labels are 11 px instead of 10 px (chart ticks, help badge, chips).
- The shared editor window can now belong to a node: Cancel puts the old values back, Save is one undo step, and a node deleted while the window is open is reported instead of written. No node of this pack uses that yet. Saved workflows are unchanged.
- The bundled pose models (`mmx_vendor/wap_pose`) match ComfyUI-WanAnimatePreprocessV2 again: they can report which ONNX provider was used. The result is the same.

## Renamed / merged nodes

These old node ids were merged into another node. Saved workflows (and API prompts) that use the old id load as the
new node with the same settings; nothing has to be rebuilt by hand. The table is `web/mmx_legacy_ids.json`.

| Old node id (old name) | Now | How the old settings map |
|---|---|---|
| `MiniMaxH3_SubjectCropAdvanced` (H3 Subject Crop (Advanced)) | `MiniMaxH3_SubjectCrop` (H3 Subject Crop) | `mode` tracked / zoomed becomes `tracked (advanced)` / `zoomed (advanced)`; same settings, same result (D0.48 slice 2) |
| `MiniMaxH3_BlockCacheT8` (H3 Block Cache (T8)) | `MiniMaxH3_FirstBlockCache` (H3 First-Block Cache) | `mode` = `t8`; same settings, same result; a report output is added after `model` (D0.48 slice 11) |

## Licence

Ported utilities carry upstream licence headers and `# PORTED FROM:` provenance lines.

## Accessibility update (2026-11-18)

The sliders, number boxes, drop-downs, colour pickers and switches in this pack's node panels now carry their row
label, so screen readers announce them by name. Typing 0 into a number box whose range starts below zero keeps 0
(it used to jump to the minimum).

## Auto-continue switch in Settings (2026-11-18)

Whether long H3 jobs (H3 Job Controller, Subject Track) may queue their next run by themselves is now a setting:
*Settings > C2C > MiniMax > Jobs* (default on, as before; each node's own `auto_continue` option must also be on).
`H3_AUTO_CONTINUE=0` still switches it off when set. Works without CustomNodePacks installed.

## Drop-downs fit the panel (2026-11-23)

A drop-down in this pack's node panels with a long option (an OCIO view name, a long file name) no longer runs
past the node edge: it shrinks to the panel and ends the text with "...". The full name is still in the list.

## A tooltip on every socket (2026-11-23)

Every input and output of every Suite node (202 nodes) now has a tooltip that says what it does: units, what 0 and
the extremes do, which mode it applies to, and H3 limits such as 17k+5 frames and multiples of 32. Hover a socket or a
widget to read it. Node ids, inputs, defaults and behaviour are unchanged, so saved workflows load as before.

## Seven node fixes (2026-11-23)

Per-Frame Denoise, Strongest Pose gap fill, Region Mask (painted masks per frame; sky / ground without depth), Track +
Crop auto canvas, Color Round-Trip QC (every frame), Vision REF_IMAGES (a list again) and the capture / reset nodes now
do what their descriptions say. Saved workflows load unchanged; CHANGELOG.md says how each result changes.

## Readable in light and dark themes (2026-11-23)

Node panels from this pack were checked in both renderers, light and dark themes, two display scales and three zoom
levels. Dim text, badges and chips now reach the WCAG contrast of 4.5:1, and the C2C colours apply wherever a panel is
shown. Saved workflows are unchanged.

## Node panels after a cached run (2026-11-23)

When you queue again with unchanged inputs (after a reload or switching tabs), ComfyUI serves the nodes from its cache
and used to leave their panels empty. Now the panels show their last result again without re-running anything, and the
status line says "cached - last result". If the run stops before the end, it says so; the next queue brings it back.

## H3 Subject Crop absorbs H3 Subject Crop (Advanced) (2026-12-07)

H3 Subject Crop (Advanced) is now part of H3 Subject Crop. Pick the mode `tracked (advanced)` or `zoomed (advanced)`;
the controls and defaults are the same as on the old node. A new last input, `mask_threshold` (default 0.1, the value
Subject Crop always used), is also available. Saved workflows (subgraphs too) and API prompts that use the old node
are converted automatically when they load, with the same values and the same outputs (bit-identical in tests).

## H3 image: JSON prompting and empty-image conditioning (2026-12-07)

- **H3 Prompt Writer `output_format`** (optional, default `text`): `json (H3 image)` makes the writer return a
  structured JSON prompt (schema `c2c.h3_prompt.v1`), validated and repaired (code fences, trailing commas,
  surrounding text). Old saved workflows keep every value; `text` returns exactly the old prompt.
- **H3 Text to Image Prepare, experimental:** `empty_image_conditioning` (off by default) with
  `empty_image_start_percent` / `empty_image_end_percent` (0.0 / 0.25) adds black-image tokens to the conditioning
  for that part of sampling, then text only. Ported from kijai's KJNodes (GPL-3.0, credited in CREDITS.md).
  Off = identical conditioning to before. No quality claim yet: a GPU A/B has not been run.

## Shared C2C interface files synced (2026-12-12)

- Nodes 2.0: C2C panels fill their row, a new node keeps the height it is shown with, and the ? help button sits in the node header instead of over the first control (shared files match ComfyUI-CustomNodePacks, L9.516). Saved workflows are unchanged.

## Fix 2026-12-14: Cancel stops long per-frame loops (L9.525)

The ComfyUI Cancel/Stop button now interrupts the per-frame loops in `mmx_nodes/stitch_back.py`, `mmx_utils/colour_lock.py`, `mmx_utils/drift_qc.py`, `mmx_utils/interrupt_check.py`, `mmx_utils/plate_restore.py`, `mmx_utils/seam_correction.py`, `mmx_utils/seam_lock.py`, `mmx_utils/vitpose_plate.py`
(each loop now runs ComfyUI's interrupt check once per frame).
Outputs are unchanged: measured bit-identical against the previous code.

## Fix 2026-12-24: four review fixes (L9.650)

- Continuation join keeps SDR frames in 0..1 again; MaskAwareControlNet lip boost 1.0 is truly off; IdentityFusion lip steering resets its state each run; DifferentialDenoise dual clock accepts a 4-D mask with a different batch. Defaults unchanged.

## Fix 2026-12-24: digit-named movies load as video (L9.651)

- The shared video core now loads a movie whose name ends in digits (for example `SC_78_xxx_crp_3164.mov`) as a video instead of an image sequence that OpenImageIO cannot read. Image sequences still group. Defaults unchanged.
- (L9.648, 2026-12-25) MiniMaxH3_DriftQC now releases its RAFT flow model after use, so it no longer keeps about 1.4 GB of VRAM (measured 1396 MB -> 32 MB on an RTX PRO 6000). Outputs are bit-identical; inputs and defaults are unchanged. HARDWARE VERIFIED.
- (L9.649, 2026-12-25) H3 Anchor Studio and Swap Control return tiny placeholders for unconnected outputs. Connected outputs are bit-identical, inputs are unchanged, and wiring a new output re-runs the node. UNIT TESTED.
- (L9.661, 2026-12-27) Review fixes in 33 Python files: Block Cache T8 runs again on core H3; Differential Denoise works with tiles and context windows; stacked turbo LoRAs unload cleanly; HDR is decided once per clip, so one overshooting pixel no longer changes colour, detail or grain; HDR crops blend in linear light and highlights above 1.0 are kept; Sequence Diff counts NaN and Inf frames as different. All node schemas are unchanged. UNIT TESTED on CPU; real H3 weights and CUDA NOT RUN.
- (L9.666, 2026-12-27) H3 Identity Fusion: new last input `long_clip_boost` (default on = same result as before). When `identity_inside` is above 1, long clips raised it by up to 4x without saying so; the log now shows the value used, and switching the input off uses your value exactly. UNIT TESTED on CPU; real H3 weights NOT RUN.
- (L9.664, 2026-12-27) The Stop button now ends seven more long loops (CrispVAE decode, HDR re-expand, GNM lip proxy face tracking and lip check), and 16 inputs and outputs that had no tooltip now have one (Image T2I Pro, RefVSR Pro, Keystone Guard, Full Body Face Refine). Results and inputs are unchanged. UNIT TESTED on CPU; real H3 weights NOT RUN.
- (L9.664, 2026-12-27) Four example workflows (masked face, full spine, HDR A and B) now list every current output and setting; they run the same as before. The Color QC, DCC Bridge and Quality A/B panels fill again when ComfyUI serves the node from its cache.
- (L9.664, 2026-12-27) Workflow Doctor checks H3 Remake nodes saved by the current version again; it skipped them since the node gained `silent_audio_mode`, so a wrong frame count was not reported.
- (L9.668, 2026-12-27) H3 HDR Gain Map Join: new `hybrid_mode` choice `model_light` (default unchanged). Where the SDR picture is close to clipping, light and colour come from the HDR draft; everything else stays the picture, and 8-bit steps are smoothed. With a perfect draft and known true light it was within 0.01 stops (synthetic test); on a real fire shot the green patches of `dual_end_32bit_creative` were gone. A person number that is in no frame of a pose now stops the run with a clear message.
- (L9.669, 2026-12-27) Neon's stabilising branch is merged (Python part). HDR `dual_end_32bit_creative`: light error in a clipped synthetic fire with a perfect draft falls from 4.6 to 0.08 stops, and the new smoothing acts only where light is rebuilt (before this correction it removed 94 % of skin texture in the same picture). Reference clips and restored clips share one HDR curve. The mouth opening is measured correctly on turned heads. Region Edit `audio_mode` starts at `keep` again.
- (L9.671, 2026-12-27) Reference pictures and videos in Tagged Reference to Video, Reference to Video HiRes and Open Regen (IC) keep full precision but stay in the 0..1 range the model knows. Since L9.669 sharp edges could reach the model as -0.33..1.37. Director stills got the same guard.
- (L9.668, 2026-12-28) H3 HDR Gain Map Join: new optional last input `source` for `model_light`: the original camera clip an edited video was made from. Where both show the same thing, the result takes the source's colour, light and pixels; only the new part (hair, face, object) comes from the edited video, on the source's own clean background. Channels the source still holds are kept and only clipped ones are rebuilt. On one real 34-frame shot the colour difference outside the new part went from 6.9 to 0.0 of 255 and the compression blocks there were gone. Flames the edited video drew differently over the new part stay as drawn. Without `source` nothing changes.
- **2027-01-02 (L9.703)** Groundwork for generating a plate and refining every face in one run: `mmx_utils/plate_faces.py` finds small faces in large frames by tiles, keeps face ids through a shot, picks each face's crop size, pastes back without changing any other pixel and refuses a partial denoise. No node uses it yet. CPU tested only; lookalikes still need a confirmation or an identity model.
- **2027-01-02 (L9.525)** Stop now also works while H3 NegPiP encodes its terms, while the HDR dataset draws orbit frames and while a subject's look is measured over many frames. Results are the same.
- **2027-01-02 (L9.701)** H3 Prompt Writer window, Python side for the next screens (the screens themselves are not in yet): rule checks with fixes, saved versions with a word diff, several variants side by side, a judge that looks at a finished clip, sections, a Sequence of clips, Music 3 captions and lyrics, and media tools (crop, trim, take a frame, audio, collage). Media tools run on the CPU beside a render, always write a new file and never change the source; Stop ends them at the next frame. CPU tested only: not yet run in a browser, in a running ComfyUI or with a real model.
- **2027-01-02 H3 Context Window Sampling: `warm_up_frames` (experimental, L9.680):** new last input, default 0 (off, same numbers as before). The first frames of every later window then only give the model context and the picture comes from the window before, followed by a short fade. For lips or motion that go soft where a window starts. Must be shorter than the overlap. UNIT TESTED, not yet compared in a full-size render.
- **2027-01-02 H3 Context Window Sampling: `reference_videos` (experimental, L9.680):** new last input, default as before. `cut to each window` gives every window only its own part of the reference videos, and counts time from the window's start; pictures stay whole. Before, each window still carried the whole reference videos. Made for long video replacements that drift back to the face of the source video near the end. In a small test (294 frames at 416x512, one step, one seed) two windows of 209 frames kept the new face stronger to the last frame than one pass did. A full-size render has not been compared yet.
- **2027-01-02 H3 Identity Fusion: `teeth_positive`, `teeth_mask`, `teeth_on_frames` (experimental, L9.680):** three new last inputs, off when not connected. A second conditioning with a teeth picture gets its own latent and can only change the cells inside the mask and frames you allow, so its picture cannot open or close the lips elsewhere. The latent outside is bit-identical to the render without it (CPU, tiny H3); the decode can change pixels right next to the area slightly. About twice the time per step, and more graphics memory when it has more reference pictures. UNIT TESTED, not yet run on real weights.
- **2027-01-02 H3 Sigma Shift (Ratio Locked): `picture_moments` (experimental, L9.680):** new last input, text, default empty (off, nothing changes). It says which frame of `<Video 1>` each reference picture shows, for example `120, 120, 45`. H3 puts the pictures about one frame before frame 0 of the video, and further from the end of the clip the longer it gets. In one face replacement frame 0 kept the picture's closed mouth, and a 294-frame clip lost the new face in its last third while 209 frames did not. Cause read from core's code; UNIT TESTED, not yet compared in a render. Result of the first real render (294 frames): it did NOT stop a long clip from drifting back to the face of the source video, so do not use it for that.
- **2027-01-02 (L9.701)** H3 Prompt Writer window, after an independent review: a playlist (m3u, HLS, DASH, concat) is refused whatever its name says, because FFmpeg would read the files it points to, also outside ComfyUI's folders. A workflow with several Image to Video nodes can be written for again. A failed first or last frame no longer stops a prompt made from the references. An API key with a stray line end is cleaned and can no longer reach the log.
- **2027-01-02 (L9.701)** H3 Prompt Writer: the judge moved out of the node into `mmx_utils/h3_writer/judging.py`, so the window can use it later. Same inputs, same results (192 CPU cases compared with the code before).
- **2027-01-02 (L9.701)** H3 Prompt Writer window, Python side: the template and the OpenAI, Anthropic and Gemini APIs can write while a render runs (`allow_now`). Every other server waits in ComfyUI's queue, because it can be on the same GPU. A prompt model that should stay in memory is released anyway when another render is waiting. The nodes are unchanged.
- **2027-01-02 (L9.701)** H3 Prompt Writer window, Python side: `POST /capture/files` writes from pictures, videos and sounds picked in ComfyUI's input, output or temp folder, without a Reference to Video node. MiniMax H3 Image to Video is a target too, and `first_frame` / `last_frame` are the pictures of the modes I2VA, FL2VA and L2VA. Picked EXR files are shown to the prompt model tone-mapped; the picture H3 gets is not touched.
- **2027-01-02 (L9.701)** H3 Prompt Writer window, Python side: `GET /keys` says which of the three usual key variables are set (true or false only), a job also returns the brief JSON, and the preview says when the final text will differ from it. Guide messages in reports no longer contain a folder path.
- **2027-01-02 (L9.701)** H3 Prompt Writer and Prompt Writer v2: a key pasted into `api_key_env` is no longer repeated in errors, reports or logs, and the report says what to do. The writer window's routes refuse requests from other web pages themselves, also with `--enable-cors-header`.
- **2027-01-02 (L9.701)** H3 Prompt Writer window, Python side: `GET /mmx/h3_writer/options` lists every choice, limit and start value together with the value the H3 Prompt Writer node uses for it, so copied settings are always valid. New options: plate sound, prompt structure, JSON output, own system prompt, official guides. The preview never downloads.
- **2027-01-02 (L9.701)** H3 Prompt Writer window: a workflow without a Reference to Video node can now get a prompt too (for example CLIP Text Encode).
- **2027-01-02** H3 Image + Reference to Video: new optional `use_on_frames` (for example `5-42, 52-85`, or `not 5-42`) uses a prompt and its references only on those frames. Empty = unchanged.
- **2027-01-01 Grain and haze on a dark camera EXR (L9.695):** `MiniMaxH3_FilmGrainMatch` has a new last input `plate_light`: with `scene-linear`, a dark EXR without bright lamps keeps its grain in every tone (before, brighter tones got a tenth of it). In `H3 Subject Uncrop`, `haze_floor` now works on such an EXR, and `stronger towards the middle` refuses a fit when H3 redrew the hair, because the contrast it found was far too low. **This can change a saved workflow that used such a fit:** the report says so and names `steady fit` and `haze_floor` instead.
- **2027-01-01 EXR windows from Load Video, and Stop in HDR matching (L9.700):** a clip loaded in CustomNodePacks with `exr_window` or `exr_alpha` is now read the same way here; before, its picture was stretched over the frame. The Stop button also works inside seven loops of the SDR to HDR match, which matters on long 4K clips.
- **2027-01-01 H3 long jobs keep light above white (L9.700):** `H3 Task Spec` has a new `frame_store`: half-float EXR keeps values above 1 and below 0 between the segments of a job, for context, cross-fades and delivery (16-bit PNG, the default, cuts them and now says how many pixels). The new `deliver_codec` `exr` delivers an EXR sequence with WAV and a checksum list, in a chosen colour space (`exr_colour_space`). Frames changed after they were committed are refused. Also fixed: frames of an older plan could get into the movie when a segment was rendered again with fewer frames. Tested with a fake sampler on the CPU, not yet with a real 4K job. A plain H3 decode ends at 1; light above white needs the H3 HDR nodes before the Commit.
- **2027-01-01 HDR that matches the SDR picture exactly (L9.695, experimental):** `MiniMaxH3_HDRGainMapJoin` has two new modes. `match_sdr_scene` gives linear light for comp that looks exactly like the input through the same view; `match_sdr_display` keeps the brightness of the SDR screen and lets only highlights grow. An H3 HDR render adds light only inside blown pixels. On a real ACES shot the light is within 0.016 stops (median) of the camera EXR. Old modes are unchanged. Known limit: small green patches can appear at the edges of blown flames. How to: docs/HDR_HOWTO.md section 7.
- **2027-01-01 H3 Review Package for linear plates (L9.700):** linear clips can be shown through the sRGB or ACES view, the page shows the clip's timecode, and a bad-frame list (text and Nuke) names frames that fail QC, differ most, or hold NaN or Inf pixels. Defaults give the same pictures as before.
- **2027-01-01 H3 Subject Uncrop: haze that no longer fails on some takes (L9.695):** `haze_mode` has a fourth choice, `towards the middle, steady fit`. On one hazy beard shot the older choice was refused on 2 of 7 takes because their dark hair alone cannot tell contrast from haze, and left a dark ring; this one works on all. New last option `haze_floor_mode` = `keep texture`: blacks come up without lifting beard tones that already fit (error beside the edge 1.5 -> 0.3 of 255). Defaults give the old picture bit for bit.
- **2027-01-01 Colour, grain and haze faults fixed (L9.695):** two new optional inputs, both unchanged by default: H3 Subject Uncrop `plate_light` (say `scene-linear` for a dark EXR plate, which `auto` takes for ordinary video; an EXR choice in `crop_colour` now always counts as light, so a dark EXR plate is blended right) and H3 Subject Crop `enlarge_method` (`lanczos` for `upscale_megapixels`). **Saved graphs give another result when they use:** H3 Detail Match grain; Subject Uncrop `skin`, or `haze_mode` `follow the plate` on a new subject (now refused); H3 Plate Restore colour on HDR; H3 Film Grain Match on HDR; H3 Reference Colour Match `histogram`. H3 Color QC now refuses HDR, and an error in H3 Latent Colour Anchor stops the run. Details: CHANGELOG.
- **2027-01-01 Warnings show on the node (L9.700):** about 150 nodes wrote "not applied", "refused" or "WARNING" only into their report socket, which nobody sees when it is not connected. Those lines now appear on the node itself, also when the node is served from the cache. Outputs are unchanged, and nodes without a warning show nothing new.
- **2027-01-01 H3 Subject Uncrop: motion blur for the new part (L9.695):** new option `motion_blur` (default 0 = as before; 0.5 = a 180 degree shutter). H3 paints fast lips and jaws too sharp: on a talking close-up with a jaw moving up to 26 pixels a frame, the plate loses 27 % of its fine detail on the fast frames and the generated mouth 12 %. Each place is now smeared by its own speed and direction in scene-linear light; a nose or teeth that stand still stay bit-exact. Checked against a simulated open shutter: 85 to 92 % of the error gone. 141 crops of 700x600 take 12 seconds on a CPU.
- **2027-01-01 H3 Subject Uncrop: blacks of the new part match the plate's haze (L9.695):** new option `haze_floor` (default 0 = as before). Through haze nothing looks fully black, but H3 paints an open mouth or a nostril clean and dark, and `haze_match` cannot learn from content that is new. The node now reads the darkest tone of the plate around the new part and lifts only tones near or below it, smoothly over time and never across a cut. Measured on a hazy close-up (six frames, R/G/B of 255): plate black 29/40/44, new part 8/17/25 as generated, 19/29/36 after `haze_mode` `stronger towards the middle`, 27/38/43 with `haze_floor` 1 on top. SDR and scene-linear EXR.
- **2027-01-01 A/B quality gate for files and whole clip sets (L9.422):** `MiniMaxH3_QualityAB` thresholds also take a relative limit (`max_worse_pct`), a per-metric `direction` and your own numeric metrics (PSNR, SSIM, dE). `python mmx_utils/quality_ab.py A.json B.json` compares two metrics files or suites without torch and returns 0 (pass), 1 (fail) or 2 (bad input). `tools/quality_ab_seed_pack.py` builds a synthetic test pack; the default limits give the expected call in 93 of 104 cases, the misses are mostly the banding guard firing on strong contrast changes. Defaults and node outputs are unchanged.
- **2027-01-01 H3 Prompt Writer window: Stop no longer shows a red "Failed" (L9.693):** stopping a job from the writer window now ends its queue entry normally. ComfyUI's own Stop button works as before.
- **2027-01-01 Attention nodes report honestly (L9.694):** H3 Accelerator Conflict Guard, H3 Identity Fusion and H3 NegPiP now warn when core's Model Sparse Attention, or a Model Attention Backend placed last, switches them off. TARA modes with Model Attention Backend no longer run a full attention pass that was thrown away; the picture is the same, except that NegPiP or TST placed between the two now takes effect (it was lost before). H3 Identity Fusion says what is still active when `enabled` is off, and reports the token count and cost per step.
- **2027-01-01 H3 Prompt Writer gives the GPU back, asks before a cloud model, and is ready for a writer window (L9.693):** What behaves differently in existing workflows: (1) With Ollama, the model is released right after writing, also after an error or Stop (`unload_after`, on). Before, it stayed for minutes and overlapped the render; the next prompt now loads it again. A model another program had loaded is left alone. (2) `free_vram_first` (new last input, on): ComfyUI's models are unloaded before a local prompt model loads, only when the free GPU memory is too small; the next render loads them again. (3) A blank `model_id` skips Ollama's cloud models, also when one was copied to another name or is reached through Ollama's `/v1` address, and stops with a message when there is no other. A cloud model you name in `model_id` works as before. New: Stop ends a running Ollama or API request within a second. `video_role` = `lip guide on the plate`: lips and timing from `<Video 1>`, look from the pictures; the format audit checks it. `trigger_line`: a LoRA trigger as the first line. "The mouth becomes the ape mouth", "lips from `<Video 1>`, look from `<Picture 1>`" and "give the man the mouth of `<Picture 1>`" are understood as replacing a part. Routes under `/mmx/h3_writer` for a floating writer window (not included yet): they read the references of an H3 Reference to Video node, also inside subgraphs, prepare them in ComfyUI's queue, write or refine a prompt with live text and Stop, and tell which Ollama model fits your graphics card. They ask before anything goes to a model outside this machine, answer only ComfyUI's page on the same machine under `localhost` or a loopback address (use an SSH tunnel from another one; the LAN address does not work, also when `--listen` names it), and never download a model. Tested on CPU with a stand-in Ollama and light stand-ins for the H3 nodes; not yet with a real model or a real render.
- **2026-12-31 H3 AV Bridge Assemble: `output` = loop (L9.689):** makes one clip play in an endless circle. Connect the same clip to both sides of H3 AV Bridge and of Assemble; the bridge generates the way back to the first frame and Assemble leaves out the second copy, picture and sound cut on the same boundary. It stops with a plain message when the two clips do not start alike. New last input, default unchanged. The assembly is tested; a loop has not been rendered with H3 yet. Idea from kentskooking's ComfyUI-MiniMaxH3-Experiment (MIT).
- **2026-12-31 H3 Sigma Shift (Ratio Locked): `picture_timing` (experimental, L9.689):** new last input, in frames, default 0 (off). It moves the generated picture in time against the reference video, keyframes and sound by parts of a frame, without changing the frame count. Reason: in our test shot the lips in five H3 renders ran about 0.45 frame ahead of the plate, while the reference, the nodes and the H3 video VAE were on time. The effect on lips has not been compared in a render yet. Ported and extended from kentskooking's ComfyUI-MiniMaxH3-Experiment (MIT).
- **2026-12-31 H3 Subject Uncrop: haze that grows towards the middle of a new part (L9.680):** `haze_mode` has a third choice, `stronger towards the middle`. H3 keeps the plate's haze near the mask edge and loses it deeper in, so a new face in a hazy beard got a dark, contrasty patch. The node now learns the haze, its contrast and how it grows inwards from the shot itself, one curve per shot (no flicker), also for scene-linear EXR plates, and leaves a part alone when the change is not haze. New last input `painted_masks`: wire the mask the sampler painted in. Off by default; old workflows are unchanged. Measured on one shot (12 frames spread over it): wide tone error in the beard 5.5 -> 2.1 of 255, darkest tones 15 -> 5 of 255 too dark. The `qk_motion_lock` tooltip of H3 Identity Fusion now says what the values really do.
- **2026-12-31 Local LLM servers work behind a proxy; no false "motion only" failure (L9.680):** H3 Prompt Writer and Promptor now talk to Ollama and other servers on this machine directly, even when `http_proxy` / `ALL_PROXY` is set without `NO_PROXY`. Other addresses still use the proxy. In the Replacement and video-edit modes, a brief such as "that area gives only the movement" no longer makes the format audit fail `<Video 1>` for supplying light and background.
- **2026-12-31 H3 Prompt Writer describes only what the crop shows (L9.680):** in Replacement mode the LLM is now told to name shot size, clothing, props and body parts only as the frames of `<Video 1>` show them. A full-shot description on a face crop made H3 draw a small whole body inside the mask in the first four frames; the same render with a crop-only prompt starts correctly. Lip accuracy is a separate matter and changed little. The offline template still copies the brief as written.
- **2026-12-31 H3 Subject Uncrop `haze_match` no longer tints a new part of another colour (L9.680):** on normal video, "one value per shot" could take a brown muzzle in place of a dark beard for haze and paint it grey-blue. When the two parts do not share the same content it now leaves the colours alone and says so in the report. Clips where the haze can be told are unchanged. `follow the plate` is not covered by this check.
- **2026-12-31 H3 Prompt Writer writes replacements that are in place from the first frame (L9.680):** the Replacement mode (template, LLM request and format audit) now says so in the summary and in `[Shot 1]`, uses the official `<Subject N>` labels and retention markers, takes mouth and performance only from `<Video 1>`, and flags wording that shows a change on screen. Its texts and the audit of all reference modes therefore differ from before; the base modes are unchanged. Ollama: thinking is switched off and a context size is requested, and an empty reply is explained. The cut-down MiniMax H3 32B text encoder is refused as a writer (it cannot write text). New last inputs for the judge, off by default: `judge_passes`, `judge_with_references`. Checked with scripted replies only, not with a real LLM or render.
- **2026-12-31 H3 Subject Uncrop: colour lock and haze work together, and scene-linear HDR is supported (L9.680):** with `colour_lock` on, the lock runs first and the haze is learned from the corrected crop. On scene-linear plates `haze_match` now works (it refuses when it cannot tell haze from a different subject), and `follow the plate`, `steady_mask`, scene cuts and `rim_colour_cleanup` no longer clip light above 1. `match + edge` no longer glows around flames at the mask edge. Boxes over the picture edge no longer crash. Default settings are bit-identical; results with these options on can change. Known limit: on HDR, `follow the plate` can read a new part of a clearly different colour as haze. Checked on synthetic clips only.
- **2026-12-30 Silent videos no longer cause waveform errors (L9.680):** asking for the waveform of a video without sound now answers "no audio" instead of an error (HTTP 400) in the browser console.
- **2026-12-30 H3 QC Gate keeps its report on a cached run (L9.680):** when nothing changed and ComfyUI reuses the result, the node now shows its report again instead of staying empty. Results are unchanged.
- **2026-12-30 H3 Source AV Latent: a silent soundtrack counts as silent (L9.680):** `regenerate_if_silent` now also frees the sound when the wired track is empty. Before, H3 was told that nobody speaks, which works against moving lips. Other audio modes are unchanged.
- **2026-12-30 Identity Fusion says when the mouth boost cannot act (L9.680):** `mouth_cfg_boost` and the automatic raise of `live_lip_qc` need a sampler cfg above 1. At cfg 1 the node now warns and its report says so. The help text of `closed_lip_lock` now says what it really does. Results are unchanged.
- **2026-12-30 H3 QC Gate warns when a part was hardly replaced (L9.680):** new last input `edit_change_warn` (off by default; 0.016 in the face and head jobs). The job goes on, and H3 Job Commit's status says which segment to compare with the plate. On one real shot two weak swaps measured 2.0 and 2.3 of 255 inside the mask, a good one 8.0.
- **2026-12-30 Face and head jobs, first real renders (L9.680):** notes in workflows 11, 22 and 23 now say which new-face picture to use for lip sync (lips slightly parted, never a closed-mouth one; r 0.86 on one shot) and report the first H3 render of jobs 22 and 23 honestly: motion follows the plate, the new face is still too weak.
- **2026-12-29 Replaced parts follow drifting haze, smoke and fire (L9.686):** H3 Subject Uncrop has three new last inputs, off by default: `haze_mode` (follow the plate: haze measured on every frame), `fire_in_front` (flames of the plate stay in front of the new part) and `match_softness` (as soft as the plate in smoke). On a 34-frame fire shot the tone error against a finished hand-made composite fell from 11.7 to 8.3 of 255. On a face with a known answer the error is 0.7 of 255 (0.9 with one value per shot), and a new mouth stays sharp. Works best when the new part is about as dark as the old one. Draw the mask over the old AND the new part with some room (feather 32): on that shot the error is then 7.0 in the hair and 6.0 around it. It also pastes an ordinary clip into a linear ACES EXR plate (`crop_colour`), with the plate exact outside the mask. Workflows: `workflows/h3_match_plate_haze_fire.json` and `..._exr.json`.
- **2026-12-29 Shared video reader and writer updated from CustomNodePacks:** joining ffv1 chunks of different bit depth now stops with a clear message, and EXR-in-MOV can be read as float (off unless `C2C_VIDEO_FLOAT_DECODE=1`).
- **2026-12-29 Attribute, character, wardrobe, prop, object, background and body jobs pass QC and keep more of the plate (L9.680):** jobs 15-21 edited the mask plus 10 % of the subject's height all round, and H3 QC Gate then rejected every segment. They now edit the tracked mask plus 14 px (background replacement: 4 px, so the person stays the plate's own). If the new item is clearly larger than the old one, raise `expand` on "Edit and paste mask" and `protect_px` on the QC Gate. Checked on the CPU with a stand-in for H3; not rendered with H3 yet.
- **2026-12-29 Face, head, lip-sync and performance jobs change only the face again (L9.680):** jobs 22-25 and workflow 11 used the mask with head room, 10 % of the head height larger (103 px on a 2048 px plate), and then grew it by 14 px. They now use the tracked mask plus 14 px, as in the measured recipe. In a test with a real track the pasted area reached 114 px past the face before.
- **2026-12-29 QC no longer rejects every face, head, lip-sync and performance job (L9.680):** these jobs paste past the tracked mask, but H3 QC Gate allowed 4 plate pixels, so each segment failed, was made again up to twice and then waited for review. H3 QC Gate has a new optional last input `paste_ledger` (from H3 Subject Uncrop) and jobs 22-25 use it. Without it the gate works as before.
- **2026-12-29 Face and head swap jobs send the new face the way the shot is cut (L9.680):** in jobs 22 and 23 H3 got the whole anchor frame as `<Picture 1>`, so the new face was a small part of it. It is now cut tight like the shot, and `haze_match` is on so the haze of the plate comes back. Turn `haze_match` down if the new hair or skin really is darker. Not yet rendered with H3.
- **2026-12-29 Haze stays in the replaced part (L9.680):** H3 Subject Uncrop has `haze_match` (0 = off, 1 = full). H3 leaves out the haze of the plate, so a new mouth or face looked darker and too colourful, with a visible edge. The node learns the missing haze just inside the mask edge and adds it before pasting. On a clip with a known answer the colour error fell from 4.4 to 0.1 of 255 steps. Off by default; not for scene-linear HDR.
- **2026-12-28 More models in H3 Prompt Writer (L9.468):** `model_preset` adds Qwen3-VL 30B-A3B and 32B (62 / 67 GB downloads, large GPU) and the official Qwen3-VL 2B and 4B GGUF files. All Apache-2.0. Nothing downloads until you allow it. These four have not been run here yet.
- **2026-12-28 H3 Job Controller warns about a driving clip at another frame rate (L9.672):** performance transfer matches the driving clip to the plate frame for frame, so a 30 fps performance on a 24 fps plate played slow without a word. The status now says so and how to fix it (H3 Media Conform). The frames are cut as before.
- **2026-12-28 H3 Source AV Latent warns about 25 / 30 / 50 / 60 fps sound (L9.672):** when the sound is as long as the frames at one of these rates, the report says how far it will be from the mouth and what to do. The latent is unchanged.
- **2026-12-28 Sound stays on the mouth with 25 / 30 fps footage (L9.672):** H3 always counts 24 frames per second, so at 25 fps the sound it heard was about 5 frames off by the end of a 124-frame segment (25 frames at 30 fps). H3 Frame Window Reader has a new optional `sound_clock`; `H3 24 fps` stretches the sound to the frames, for the generation only. The edit jobs 15-25 use it; the finished movie keeps the plate's own sound. 24 fps footage is unchanged. Checked with tests, not yet with a render.
- **2026-12-28 One crop for a whole job (L9.672):** jobs longer than one segment cropped every segment on its own, so with a moving head the second segment stopped with "A latent cannot be resized", or continued from a picture in the wrong place. H3 Subject Crop has a new optional input `clip_matte`; the face, head, lip sync, performance, body, wardrobe, prop and object jobs (17-19, 21-25) now use it. In your own saved copies, connect the Temporal Subject Tracker's `matte` to it. Checked with tests, not yet with a render.
- **2026-12-28 H3 Identity Fusion says when a setting is not used (L9.672):** `identity_on_expression` and `plate_on_expression` only work with an `expression_mask` (mouth / eyes). Without one the node ignored them silently; the report now says so. Rendering is unchanged.
- **2026-12-28 Half speed in H3 Frame Handles (L9.672):** new optional `repeat_frames` (default 1 = off). 2 shows every frame twice, so H3 places fast mouth movement on the right frame more often: on one 92-frame shot (one seed, no LoRA, no ControlNet) the mouth timing match rose from r 0.930 to 0.944 and the actor's closed-mouth frames kept closed from 44 to 46 of 47. H3 then works on twice as many frames (time and memory). Wire `handles` to `undo_handles` of a second Frame Handles to get normal speed back. Also new, experimental: `handle_side` = `split (1 head, rest tail)`, meant to keep the first plate frame clear of frozen handle frames.
- (L9.672, 2026-12-28) H3 Identity Fusion, for replacing a mouth, face or head: new last inputs `performance_video` (which reference video gives the lip timing; until now always <Video 1>, the original plate) and `other_videos_on_expression` (turn the original plate down on the replaced area). Defaults change nothing. Fixed: with an open and a closed picture plus `lip_motion_json`, closed-lip frames no longer weaken the closed picture; `reference_guidance` no longer amplifies the plate's own mouth when an expression mask is used; the tara modes now warn when frame counts do not match instead of switching off silently; RoPE alignment never treats a picture as a video. UNIT TESTED on CPU, including a tiny real H3 model.
- (L9.681, 2026-12-29) H3 HDR Gain Map Join has a new `hybrid_mode`: `model_light_plate_colour`. Fire, lamps and sky keep the picture's shape and colour and take only their extra brightness from the HDR draft, so flames no longer turn red or get dark holes. Measured on one fire shot: 0 % holes (was 15.6 %), peak +2.0 EV, colour difference to the plate in the flames 10 of 255 (was 37). The 4K HDR workflow uses it. The other modes are unchanged.
- (L9.680, 2026-12-28) Face swap, head swap, performance transfer and workflow 11 now run H3 at half speed with a tight crop, a slightly larger edit and paste mask and the `beta` schedule, the recipe that kept lip movement best in our test (built from single nodes; these job files are not rendered yet). Lip sync job 24 gets the crop, mask and schedule. H3 Frame Window Reader can continue from the previous segment's accepted frames at any speed. H3 Sigma Shift (Ratio Locked) has an optional `step_signal: fp32 (exact)` for the full bf16 checkpoint (experimental).
- (L7.153, 2026-12-28) New node H3 Director (all jobs): one node with a job choice for the four Directors - project plan, timeline to sampler, finished video, finished video (all-in-one). The four old Directors stay and work as before. Experimental.
- (L10.13, 2026-12-28) New [`NODE_REFERENCE.md`](NODE_REFERENCE.md): every one of the 257 nodes with its settings, defaults and outputs. The last 121 inputs without a description, all on the Director nodes, now have one, and 13 technical nodes say what they do. Inputs, defaults and results are unchanged.
- (L9.672, 2026-12-28) H3 Frame Handles, `repeat_frames` 2-4 with `split (1 head, rest tail)` and few handle frames: the first frame of the plate no longer shares an H3 latent frame with the frozen handle. The head frame is shown once and the left-out copies go to the end, so the length is the same; mask and audio move with it, and the undo pass gives back the original frames and sound. Settings that already lined up (9 or more handles at 2x) and `repeat_frames` 1 are unchanged. Not checked in a render yet.
- (L7.28, 2026-12-28) H3 Region Mask and H3 Drift QC stopped with an error on clips with an alpha channel. They now use the colour. RGB results are unchanged.
