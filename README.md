# ComfyUI-MiniMaxSuite — H3 geometric spine + sampling guards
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

MiniMaxSuite registers **234 nodes**. Every node's parameters, defaults and tooltips are in [NODE_REFERENCE.md](NODE_REFERENCE.md), generated from the code, so it cannot drift. This list is generated from the same registration (`tools/c2c_readme_nodes.py` in the C2C workspace).

### 🐺 C2C/🎞️ MiniMax H3/Audio

| Node | id | What it does |
|---|---|---|
| H3 Audio Transcript | [`MiniMaxH3_AudioTranscript`](NODE_REFERENCE.md#minimaxh3_audiotranscript) | Transcribes one source audio clip locally with official Whisper, using CUDA Smart Swap and first-use model download, then returns structured context plus the effective transcript. |
| H3 Audio Trim Start | [`MiniMaxH3_AudioTrimStart`](NODE_REFERENCE.md#minimaxh3_audiotrimstart) | Trim N seconds off the FRONT of an audio clip. |
| H3 Native Exact-Audio Lock | [`MiniMaxH3_NativeAudioLock`](NODE_REFERENCE.md#minimaxh3_nativeaudiolock) | Encodes exact user audio into H3's target AV latent, fixes the audio stream at its clean timestep, and masks sampling so H3 denoises only video while jointly attending to the song. |
| H3 Reference Audio (stereo guard) | [`MiniMaxH3_ReferenceAudio`](NODE_REFERENCE.md#minimaxh3_referenceaudio) | Force a reference audio clip to stereo 32 kHz before Ref2VA. |

### 🐺 C2C/🎞️ MiniMax H3/Authoring

| Node | id | What it does |
|---|---|---|
| H3 Edit Validator | [`MiniMaxH3_EditValidator`](NODE_REFERENCE.md#minimaxh3_editvalidator) | Pre-flight gate (#8): validates six-section prompt, pipeline_notes, optional region_mask and drift_report. |
| H3 Family Presets | [`MiniMaxH3_FamilyPresets`](NODE_REFERENCE.md#minimaxh3_familypresets) | Emit catalog #14 six-section prompt shape and #16 style DNA fields. |

### 🐺 C2C/🎞️ MiniMax H3/Bridge

| Node | id | What it does |
|---|---|---|
| H3 DCC Bridge | [`MiniMaxH3_DCCBridge`](NODE_REFERENCE.md#minimaxh3_dccbridge) | Ingest externally-rendered EXR sim frames via OpenImageIO. |

### 🐺 C2C/🎞️ MiniMax H3/Color

| Node | id | What it does |
|---|---|---|
| H3 Color Round-Trip QC | [`MiniMaxH3_ColorRoundTripQC`](NODE_REFERENCE.md#minimaxh3_colorroundtripqc) | Encode a probe through scene-linear → display → scene-linear and report error. |
| H3 HDR Roundtrip | [`MiniMaxH3_HDRRoundtrip`](NODE_REFERENCE.md#minimaxh3_hdrroundtrip) | Scene-linear ↔ view via OCIO with HDR tag propagation. |
| H3 OCIO Bridge | [`MiniMaxH3_OCIOBridge`](NODE_REFERENCE.md#minimaxh3_ociobridge) | Scene-linear ↔ display via OpenColorIO. |

### 🐺 C2C/🎞️ MiniMax H3/Conditioning

| Node | id | What it does |
|---|---|---|
| H3 Identity Fusion Controller (experimental) | [`MiniMaxH3_IdentityFusion`](NODE_REFERENCE.md#minimaxh3_identityfusion) | Where, when and how the character's identity enters H3: identity attention only inside the replacement region, eased on mouth / eye rows (the plate's performance strengthened there), off on occluders, in chosen blocks and steps. |
| H3 Image + Reference to Video | [`MiniMaxH3_ImageAndReferenceToVideo`](NODE_REFERENCE.md#minimaxh3_imageandreferencetovideo) | Keyframes AND references in one conditioning. |
| H3 Mask-Aware ControlNet | [`MiniMaxH3_MaskAwareControlNet`](NODE_REFERENCE.md#minimaxh3_maskawarecontrolnet) | H3 Fun ControlNet-Union that works alongside a latent noise mask. |
| H3 Region Edit (plate + mask + ControlNet) | [`MiniMaxH3_RegionEdit`](NODE_REFERENCE.md#minimaxh3_regionedit) | One node for a masked edit steered by a ControlNet. |
| H3 Tagged Audio | [`MiniMaxH3_TaggedAudio`](NODE_REFERENCE.md#minimaxh3_taggedaudio) | Register a standalone voice / music / sound reference under an @tag. |
| H3 Tagged Picture | [`MiniMaxH3_TaggedPicture`](NODE_REFERENCE.md#minimaxh3_taggedpicture) | Register one reference picture under an @tag. |
| H3 Tagged Reference to Video | [`MiniMaxH3_TaggedReferenceToVideo`](NODE_REFERENCE.md#minimaxh3_taggedreferencetovideo) | Core MiniMax H3 Reference to Video, driven by @tags. |
| H3 Tagged Video | [`MiniMaxH3_TaggedVideo`](NODE_REFERENCE.md#minimaxh3_taggedvideo) | Register one reference video (24 fps frames) and, optionally, its soundtrack under @tags. |
| MiniMax H3 NegPiP (negative prompt in prompt) | [`MiniMaxH3_NegPiP`](NODE_REFERENCE.md#minimaxh3_negpip) | Negative prompting for H3 that rides in the SAME forward pass as the prompt, so it costs no extra step time the way CFG does. |

### 🐺 C2C/🎞️ MiniMax H3/Continuation

| Node | id | What it does |
|---|---|---|
| H3 Tail From Latent | [`MiniMaxH3_TailFromLatent`](NODE_REFERENCE.md#minimaxh3_tailfromlatent) | Decode an H3 AV latent and return its TAIL - the last N seconds of picture with the matching audio - so the next clip can continue from it instead of restarting. |

### 🐺 C2C/🎞️ MiniMax H3/Control

| Node | id | What it does |
|---|---|---|
| H3 Pose Puppeteer | [`MiniMaxH3_PosePuppeteer`](NODE_REFERENCE.md#minimaxh3_posepuppeteer) | Package N8 driving pose as motion_hints + motion_text (#61), sized to the character plate. |
| H3 Region Mask | [`MiniMaxH3_RegionMask`](NODE_REFERENCE.md#minimaxh3_regionmask) | Produces a pixel-space region MASK for the N2→N4→N5 spine (R18). |
| H3 Strongest Pose | [`MiniMaxH3_StrongestPose`](NODE_REFERENCE.md#minimaxh3_strongestpose) | Detect pose in PLATE space (ViTPose-H wholebody when available), then warp hints to crop space via the N1 H3_TRANSFORM — never detect in crop space (INVARIANT 10). |
| H3 Swap Control (face / head / body / lips) | [`MiniMaxH3_SwapControl`](NODE_REFERENCE.md#minimaxh3_swapcontrol) | Turn a dupe's detected pose into the control video that drives a swap on H3. |
| H3 Temporal Depth | [`MiniMaxH3_TemporalDepth`](NODE_REFERENCE.md#minimaxh3_temporaldepth) | Depth hints in crop space: plate depth from a backend, warped through the N1 transform. |

### 🐺 C2C/🎞️ MiniMax H3/Crop

| Node | id | What it does |
|---|---|---|
| H3 Subject Crop | [`MiniMaxH3_SubjectCrop`](NODE_REFERENCE.md#minimaxh3_subjectcrop) | Crops a region around the masked subject from every frame, sized so the whole batch stacks into one tensor. |
| H3 Subject Uncrop | [`MiniMaxH3_SubjectUncrop`](NODE_REFERENCE.md#minimaxh3_subjectuncrop) | Pastes processed crops back into the original frames with a feathered border, optionally confined by a mask. |

### 🐺 C2C/🎞️ MiniMax H3/DEPR/Regenerate IC

| Node | id | What it does |
|---|---|---|
| DEPR · H3 Open Regen IC · Compose Target Latent | [`MiniMaxH3_OpenRegenICComposeLatent`](NODE_REFERENCE.md#minimaxh3_openregeniccomposelatent) | Target AV latent for the IC refine: the upscaled draft video (must equal the Ref2VA width/height/length, 2560x1440x124 by default) + silence pinned by noise mask 0. |
| DEPR · H3 Open Regen IC · LoRA Chain (speed → LMS Sharp → IC) | [`MiniMaxH3_OpenRegenICLoRAChain`](NODE_REFERENCE.md#minimaxh3_openregeniclorachain) | The IC refine adapters in the documented order, fixed in code: speed (HyperFlow 8-step; DMAD 4-step accepted) -> LMS Sharp r64 -> Open-H3 IC. |
| DEPR · H3 Open Regen IC · Official Prompt | [`MiniMaxH3_OpenRegenICPrompt`](NODE_REFERENCE.md#minimaxh3_openregenicprompt) | The verbatim IC TASK prompt + 'Scene description: <caption>'. |
| DEPR · H3 Open Regen IC · Prepare Draft (17k+5 / 24 fps) | [`MiniMaxH3_OpenRegenICPrepareDraft`](NODE_REFERENCE.md#minimaxh3_openregenicpreparedraft) | IC draft preparation (port of OpenH3ICDraft): resample to 24 fps with FLOOR (STD uses round), repeat the last frame up to frame_count, cover or stretch to the draft canvas, fit the soundtrack. |
| DEPR · H3 Open Regen IC · Sigma Grid | [`MiniMaxH3_OpenRegenICSigmas`](NODE_REFERENCE.md#minimaxh3_openregenicsigmas) | Fixed IC grids: up3 (3 steps, default), up4, hf8. |

### 🐺 C2C/🎞️ MiniMax H3/DEPR/Regenerate STD

| Node | id | What it does |
|---|---|---|
| DEPR · H3 Open Regen · Fast VAE Decode | [`MiniMaxH3_OpenRegenFastVAEDecode`](NODE_REFERENCE.md#minimaxh3_openregenfastvaedecode) | NVIDIA's fast H3 VAE decoder (StreamRender-H3): the released decoder pruned to 24 layers and distilled, whole 5-latent blocks with window attention, no tiling (plain PyTorch SDPA). |
| DEPR · H3 Open Regen · Finish Frames | [`MiniMaxH3_OpenRegenFinish`](NODE_REFERENCE.md#minimaxh3_openregenfinish) | Keeps the real frames (drops the 17k+5 padding), crops the latent-grid overhang (1088 -> 1080, 2176 -> 2160 rows; columns for portrait) and cuts the soundtrack to frame_count / 24 s from t = 0. |
| DEPR · H3 Open Regen · Latent Upscale | [`MiniMaxH3_OpenRegenUpscale`](NODE_REFERENCE.md#minimaxh3_openregenupscale) | The trained H3 3D latent upscaler (the Suite's engine) straight onto the regenerate target grid, no decode / re-encode. |
| DEPR · H3 Open Regen · Load Refined Latent | [`MiniMaxH3_OpenRegenLoadLatent`](NODE_REFERENCE.md#minimaxh3_openregenloadlatent) | Loads a latent saved by Save Refined Latent (or by upstream Open-H3 Regenerate) from output/open_h3_latents/, with its frame count and soundtrack (silence when none was stored). |
| DEPR · H3 Open Regen · LoRA (refiner + Turbo + Sharp) | [`MiniMaxH3_OpenRegenLoRA`](NODE_REFERENCE.md#minimaxh3_openregenlora) | Applies NVIDIA's merged Open-H3-Regenerate-2K LoRA (refiner + LightX2V FL2VA Turbo + LMS Sharp, Diffusers keys converted to ComfyUI's H3 keys) and LMS Sharp's 50 AdaLN curve branches to an H3 FL2VA model. |
| DEPR · H3 Open Regen · Prepare Draft | [`MiniMaxH3_OpenRegenPrepareDraft`](NODE_REFERENCE.md#minimaxh3_openregenpreparedraft) | Resamples the draft to 24 fps, cuts it to max_frames, cover-scales (bilinear) and centre-crops it to 768p / 576p (or keeps it on a 32 px grid) and holds the last frame up to H3's 17k+5 frames (121 -> 124 = 37 latent steps). |
| DEPR · H3 Open Regen · Refine Latent | [`MiniMaxH3_OpenRegenRefineLatent`](NODE_REFERENCE.md#minimaxh3_openregenrefinelatent) | H3 audio + video latent for the refine: the upscaled video is re-noised by the sampler (start sigma 0.909 or 0.8), the audio stream is masked out and stays clean. |
| DEPR · H3 Open Regen · Save Refined Latent | [`MiniMaxH3_OpenRegenSaveLatent`](NODE_REFERENCE.md#minimaxh3_openregensavelatent) | Saves the refined latent (+ frame count and soundtrack) to output/open_h3_latents/ and passes it on. |
| DEPR · H3 Open Regen · Sigmas | [`MiniMaxH3_OpenRegenSigmas`](NODE_REFERENCE.md#minimaxh3_openregensigmas) | The refine's Euler sigmas (CFG 1): 3 steps 0.909375 / 0.857 / 0.667 (NVIDIA release), 2 steps 0.7 / 0.494, or the shift-6 grid from start_sigma. |

### 🐺 C2C/🎞️ MiniMax H3/Decode

| Node | id | What it does |
|---|---|---|
| H3 Tiled VAE Decode (Stream) | [`MiniMaxH3_TiledVAEDecodeStream`](NODE_REFERENCE.md#minimaxh3_tiledvaedecodestream) | Decodes a very large H3 image or video latent tile by tile with Hann-feathered overlaps, so VRAM holds one tile and host RAM one band of rows. |

### 🐺 C2C/🎞️ MiniMax H3/Diagnostics

| Node | id | What it does |
|---|---|---|
| H3 Geometry Report | [`MiniMaxH3_GeometryReport`](NODE_REFERENCE.md#minimaxh3_geometryreport) | Before sampling: where each reference, guide and mask lands on H3's token grid. |

### 🐺 C2C/🎞️ MiniMax H3/Director

| Node | id | What it does |
|---|---|---|
| H3 Director (All-in-One, chunked) | [`MiniMaxH3_DirectorAllInOne`](NODE_REFERENCE.md#minimaxh3_directorallinone) | Runs the whole H3 pipeline internally and hands back finished frames and audio. |
| MiniMax H3 Director | [`MiniMaxH3_Director`](NODE_REFERENCE.md#minimaxh3_director) | Visual timeline for MiniMax H3. |
| MiniMax H3 Enhance Prompt | [`MiniMaxH3_EnhancePrompt`](NODE_REFERENCE.md#minimaxh3_enhanceprompt) | Turns a one-line idea plus reference images into a MiniMax-H3 prompt, using a local vision model (Ollama / LM Studio / OpenAI-compatible). |
| MiniMax H3 Preview Override | [`MiniMaxH3_PreviewOverride`](NODE_REFERENCE.md#minimaxh3_previewoverride) | Live preview of the whole shot while it denoises, shown on this node. |
| MiniMax H3 Retake Stitch | [`MiniMaxH3_RetakeStitch`](NODE_REFERENCE.md#minimaxh3_retakestitch) | Splices a Retake Mode result back into its base video: base head + the generated range + base tail, video and audio, all on H3's 24 fps grid. |
| MiniMax H3 Save Last Frame | [`MiniMaxH3_SaveLastFrame`](NODE_REFERENCE.md#minimaxh3_savelastframe) | Saves the LAST frame of an image batch as a PNG, whatever the length, and passes the whole batch through unchanged. |

### 🐺 C2C/🎞️ MiniMax H3/Director/NG

| Node | id | What it does |
|---|---|---|
| H3 AI Loader | [`NGAIProvider`](NODE_REFERENCE.md#ngaiprovider) | Connect a generative CLIP loader, local model server or compatible API. |
| H3 Context Audio | [`NGContextAudio`](NODE_REFERENCE.md#ngcontextaudio) | A sound: a character's voice, a song to keep exactly (lock) or copy, a music style. |
| H3 Context Connector | [`NGContextConnector`](NODE_REFERENCE.md#ngcontextconnector) | Collect H3 models, encoders, VAEs and reusable Context nodes for the Director. |
| H3 Context Image | [`NGContextImage`](NODE_REFERENCE.md#ngcontextimage) | A picture and what it means: a character, an outfit, a place, a first frame. |
| H3 Context Text (Style & Rules) | [`NGContextText`](NODE_REFERENCE.md#ngcontexttext) | A note that applies to the whole video: style, camera rules, world. |
| H3 Context Video | [`NGContextVideo`](NODE_REFERENCE.md#ngcontextvideo) | A video reference, a Canny/Pose/Depth control video, or an Inpaint source with a mask on the Control lane. |
| H3 Guide | [`NGGuide`](NODE_REFERENCE.md#ngguide) | The H3 Director's guide with pictures, chapter by chapter. |
| H3 Live Preview | [`NGH3Preview`](NODE_REFERENCE.md#ngh3preview) | TAEHV preview of the complete H3 shot while sampling. |
| H3 Storyboard | [`NGStoryboard`](NODE_REFERENCE.md#ngstoryboard) | Lay out a storyboard: numbered panels with pictures, cut-out figures and text layers, a time, a title and a caption each. |

### 🐺 C2C/🎞️ MiniMax H3/Director/NG/Custom loop

| Node | id | What it does |
|---|---|---|
| NG Chunk Planner | [`NGDirector`](NODE_REFERENCE.md#ngdirector) | Plans a video of any length as chunks of H3 runs. |

### 🐺 C2C/🎞️ MiniMax H3/Director/NG/Technical

| Node | id | What it does |
|---|---|---|
| H3 AI Encoder Check | [`NGAICheckEncoder`](NODE_REFERENCE.md#ngaicheckencoder) |  |
| H3 AI Media | [`NGAIReadMedia`](NODE_REFERENCE.md#ngaireadmedia) |  |
| H3 AI Request | [`NGAIRequest`](NODE_REFERENCE.md#ngairequest) |  |
| H3 AI Suggestion | [`NGAIResult`](NODE_REFERENCE.md#ngairesult) |  |
| NG Still Collect | [`NGStillCollect`](NODE_REFERENCE.md#ngstillcollect) |  |
| NG Still Latent | [`NGStillLatent`](NODE_REFERENCE.md#ngstilllatent) |  |

### 🐺 C2C/🎞️ MiniMax H3/Face

| Node | id | What it does |
|---|---|---|
| H3 Face Mask (SAM) | [`MiniMaxH3_FaceMaskSAM`](NODE_REFERENCE.md#minimaxh3_facemasksam) | Per-frame SAM face masks on the stabilised crops, temporally smoothed. |
| H3 Face Stitch Back | [`MiniMaxH3_FaceStitch`](NODE_REFERENCE.md#minimaxh3_facestitch) | Composite H3-refined face crops back into the source frames. |
| H3 Face Track + Crop | [`MiniMaxH3_FaceTrackCrop`](NODE_REFERENCE.md#minimaxh3_facetrackcrop) | Per-frame face track -> smoothed, normalised crop -> constant-size batch for H3, plus the transform needed to paste the result back. |
| H3 Face Transform Info | [`MiniMaxH3_FaceTransformInfo`](NODE_REFERENCE.md#minimaxh3_facetransforminfo) | Print the per-frame transform - sanity-check tracking before spending GPU time. |
| H3 Inject Video Latent (img2img) | [`MiniMaxH3_InjectVideoLatent`](NODE_REFERENCE.md#minimaxh3_injectvideolatent) | Encode real frames into the video stream of an H3 joint AV latent. |

### 🐺 C2C/🎞️ MiniMax H3/Face Refine

| Node | id | What it does |
|---|---|---|
| H3 Full-Body 2nd-Pass FaceRefine Prep | [`MiniMaxH3_FullBodyFaceRefinePrep`](NODE_REFERENCE.md#minimaxh3_fullbodyfacerefineprep) | Tracks & extracts a jitter-free high-res square face clip from a wide/full-body MiniMax H3 video (100% frame-accurate lip-sync timing preserved). |
| H3 Full-Body 2nd-Pass FaceRefine Stitch (Rust Zero-Bleed) | [`MiniMaxH3_FullBodyFaceRefineStitch`](NODE_REFERENCE.md#minimaxh3_fullbodyfacerefinestitch) | Composites the 2nd-pass refined face video seamlessly back onto the wide/full-body H3 video via Rust 32-bit float strictly inward EDT feather + outer-ring CIE-Lab color match + 6-level Laplacian pyramid + cinema grain restore (0.00000000 outside-mask bleed!). |

### 🐺 C2C/🎞️ MiniMax H3/Finish

| Node | id | What it does |
|---|---|---|
| H3 Detail Match (measured sharpness + plate grain) | [`MiniMaxH3_DetailMatch`](NODE_REFERENCE.md#minimaxh3_detailmatch) | Restore the plate's measured sharpness and grain on decoded crops BEFORE Plate Restore composites them back. |
| H3 Film Grain Match | [`MiniMaxH3_FilmGrainMatch`](NODE_REFERENCE.md#minimaxh3_filmgrainmatch) | Measures the camera grain of the plate OUTSIDE the mask (size and strength per brightness band, luma and colour grain separately) and adds the grain the generated image is missing INSIDE the mask, so H3 patches stop looking plastic. |
| H3 Pixel Repair (snow · specks · colour blotches) | [`MiniMaxH3_PixelRepair`](NODE_REFERENCE.md#minimaxh3_pixelrepair) | Clean impulse snow and local chroma blotches after colour matching. |
| H3 Plate Restore (offset · colour · clean plate) | [`MiniMaxH3_PlateRestore`](NODE_REFERENCE.md#minimaxh3_platerestore) | Paste decoded crops back onto the plate with sub-pixel registration, linear-light colour matching on the preserved ring, and a composite that keeps literal plate pixels everywhere the edit mask is off. |
| H3 Reference Colour Match (identity tone vs <Picture 1>) | [`MiniMaxH3_ReferenceColorMatch`](NODE_REFERENCE.md#minimaxh3_referencecolormatch) | Hold the regenerated subject's colour to the reference still (<Picture 1>) in Oklab chroma after Plate Restore. |
| H3 Temporal Deflicker | [`MiniMaxH3_TemporalDeflicker`](NODE_REFERENCE.md#minimaxh3_temporaldeflicker) | Removes the fine frame-to-frame boil of a generated sequence where nothing moves (fine detail the three-frame median does not share), and leaves real motion alone: where the difference is coherent - an arm, an ear moving faster than its own width - the filter fades out. |
| H3 Temporal Matte Chatter Corrector | [`MiniMaxH3_TemporalMatteChatterCorrector`](NODE_REFERENCE.md#minimaxh3_temporalmattechattercorrector) | Closes short dropouts in a mask sequence: a pixel stays covered while the mask covered it within 'window' frames before AND after, so a segmenter losing the hair, a sleeve or the whole subject for a few frames no longer pastes the plate back over the new cast (it reads as flicker). |

### 🐺 C2C/🎞️ MiniMax H3/HDR

| Node | id | What it does |
|---|---|---|
| H3 HDR Dataset · Fetch Hugging Face | [`MiniMaxH3_HDRFetchHuggingFace`](NODE_REFERENCE.md#minimaxh3_hdrfetchhuggingface) | Downloads the files of a Hugging Face repo that match the allow patterns (snapshot download). |
| H3 HDR Dataset · Fetch Poly Haven | [`MiniMaxH3_HDRFetchPolyHaven`](NODE_REFERENCE.md#minimaxh3_hdrfetchpolyhaven) | Downloads CC0 HDRIs from Poly Haven (public API api.polyhaven.com) into a folder: most downloaded first, resumable (.part files continue), size + md5 checked, files already there are skipped. |
| H3 HDR Dataset · HDRI -> Clips | [`MiniMaxH3_HDRHDRIToClips`](NODE_REFERENCE.md#minimaxh3_hdrhdritoclips) | Renders camera moves (pan / tilt / push-in, seeded) through each equirect HDRI (.hdr / .exr) into EXR (half) frame folders at the H3 draft size, scene-linear Rec.709 with 1.0 = diffuse white (exposure: the clip's median becomes 18 % grey). |
| H3 HDR Dataset · Make Pairs | [`MiniMaxH3_HDRMakePairs`](NODE_REFERENCE.md#minimaxh3_hdrmakepairs) | EXR clips -> the HDR IC-LoRA training set ai-toolkit reads: control/<clip>.mp4 = SDR reference (random exposure shift, half hard clip / half soft roll-off, a share left unclipped, sRGB 8-bit h264 crf 16-28) and targets/<clip>.mp4 = the same frames in diffhdr_log_16384 as lossless RGB (8-bit codes), |
| H3 HDR · Bias Correct | [`MiniMaxH3_HDRBiasCorrect`](NODE_REFERENCE.md#minimaxh3_hdrbiascorrect) | Undoes the H3 VAE's known exposure bias: every pixel is multiplied by 2^(-bias(luma) x strength), the bias looked up in an editable 'luma: stops' table (log-luma interpolation). |
| H3 HDR · Clip Mask | [`MiniMaxH3_HDRClipMask`](NODE_REFERENCE.md#minimaxh3_hdrclipmask) | Where the SDR source is clipped: over = any channel at or above 'over'; under = luma at or below 'under'. |
| H3 HDR · Eval Report | [`MiniMaxH3_HDREvalReport`](NODE_REFERENCE.md#minimaxh3_hdrevalreport) | Decoded HDR vs ground truth: luminance error in stops per brightness band (mean, p99, bias), worst channel, 8-bit rounding baseline and code-domain PSNR (the H3HDR-Test report). |
| H3 HDR · Gain Map Join | [`MiniMaxH3_HDRGainMapJoin`](NODE_REFERENCE.md#minimaxh3_hdrgainmapjoin) | Draft-resolution linear HDR + the Regenerate 4K SDR output -> 4K linear HDR: gain = hdr / max(downscale(regen_linear), eps), upsampled to 4K with a guided filter on the 4K luma, times the 4K linear picture. |
| H3 HDR · Gamut Convert | [`MiniMaxH3_HDRGamutConvert`](NODE_REFERENCE.md#minimaxh3_hdrgamutconvert) | Linear RGB 3x3 matrix between Rec.709, Rec.2020 and ACEScg (AP1). |
| H3 HDR · Load EXR Sequence | [`MiniMaxH3_HDRLoadEXRSequence`](NODE_REFERENCE.md#minimaxh3_hdrloadexrsequence) | Loads a folder of EXR frames (natural sort) as float IMAGE frames - no clamp, values above 1 kept. |
| H3 HDR · Log Decode | [`MiniMaxH3_HDRLogDecode`](NODE_REFERENCE.md#minimaxh3_hdrlogdecode) | Log code values (the H3 VAE decode of a log-HDR generation) -> scene-linear HDR, 1.0 = diffuse white. |
| H3 HDR · Log Encode | [`MiniMaxH3_HDRLogEncode`](NODE_REFERENCE.md#minimaxh3_hdrlogencode) | Scene-linear HDR (1.0 = diffuse white) -> log code values 0..1 that H3's VAE can carry. |
| H3 HDR · Prompt | [`MiniMaxH3_HDRPrompt`](NODE_REFERENCE.md#minimaxh3_hdrprompt) | Builds the HDR caption / inference prompt from three fields and a template ({scene}, {lighting}, {camera}). |
| H3 HDR · Save EXR Sequence | [`MiniMaxH3_HDRSaveEXRSequence`](NODE_REFERENCE.md#minimaxh3_hdrsaveexrsequence) | Saves linear HDR frames as an OpenEXR sequence (half or float32, ZIP) in a new folder under ComfyUI's output folder. |
| H3 HDR · Save HDR10 Video | [`MiniMaxH3_HDRSaveHDR10`](NODE_REFERENCE.md#minimaxh3_hdrsavehdr10) | Linear Rec.709 HDR -> Rec.2020 -> nits (1.0 = paper white) -> PQ -> 10-bit HEVC .mp4 with HDR10 metadata (ffmpeg / libx265). |
| H3 HDR · Save Log 16-bit | [`MiniMaxH3_HDRSaveLog16`](NODE_REFERENCE.md#minimaxh3_hdrsavelog16) | Saves the LOG image (code values 0..1) as a 16-bit PNG or TIFF sequence - compact, lossless at 16 bits, decodes back to linear with Log Decode. |
| H3 HDR · Tonemap Preview | [`MiniMaxH3_HDRTonemapPreview`](NODE_REFERENCE.md#minimaxh3_hdrtonemappreview) | Display-only sRGB view of linear HDR: exposure, then a soft shoulder that rolls highlights off instead of clipping them. |
| H3 HDR · Train IC-LoRA | [`MiniMaxH3_HDRTrainICLoRA`](NODE_REFERENCE.md#minimaxh3_hdrtrainiclora) | Trains the HDR in-context LoRA with ai-toolkit (ostris, MIT; run as a separate program): SDR clip = <Video 1> reference, log-HDR clip = target, loss on the target only, LoRA on qkv_proj / out_proj / fc1 / fc2. |

### 🐺 C2C/🎞️ MiniMax H3/Image

| Node | id | What it does |
|---|---|---|
| H3 Detail Tone Lock | [`MiniMaxH3_DetailToneLock`](NODE_REFERENCE.md#minimaxh3_detailtonelock) | After a detail-refinement pass, restore the source's broad lighting and colour while keeping sharpened micro-detail. |
| H3 Image Exact Frame Decode | [`MiniMaxH3_ImageDecode`](NODE_REFERENCE.md#minimaxh3_imagedecode) | Decode the requested temporal frame profile from a sampled H3 latent. |
| H3 Image Prepare (combined) | [`MiniMaxH3_ImagePrepare`](NODE_REFERENCE.md#minimaxh3_imageprepare) | Prepare T2I, I2I, or REF2VA conditioning plus an empty H3 AV latent for still-image sampling. |
| H3 Image Resolution | [`MiniMaxH3_ImageResolution`](NODE_REFERENCE.md#minimaxh3_imageresolution) | Calculate a custom H3 canvas on the 32-pixel grid with an optional native-area cap. |
| H3 Image Resolution Preset | [`MiniMaxH3_ImageResolutionPreset`](NODE_REFERENCE.md#minimaxh3_imageresolutionpreset) | Preset megapixel targets for still generation on H3's 32-pixel grid. |
| H3 Image Sampling Preset | [`MiniMaxH3_ImageSamplingPreset`](NODE_REFERENCE.md#minimaxh3_imagesamplingpreset) | Documented still-image sampling recipes. |
| H3 Image Single Output | [`MiniMaxH3_ImageFrameSelector`](NODE_REFERENCE.md#minimaxh3_imageframeselector) | Select one decoded still by index or quality metric. |
| H3 Image to Image Prepare | [`MiniMaxH3_ImageToImagePrepare`](NODE_REFERENCE.md#minimaxh3_imagetoimageprepare) | Multi-frame FL2VA anchor or one-frame REF2VA-conditioned image editing. |
| H3 Reference Edit Prepare | [`MiniMaxH3_ReferenceEditPrepare`](NODE_REFERENCE.md#minimaxh3_referenceeditprepare) | REF2VA editing with up to nine ordered references. |
| H3 Text to Image Prepare | [`MiniMaxH3_TextToImagePrepare`](NODE_REFERENCE.md#minimaxh3_texttoimageprepare) | FL2VA text-to-image conditioning and empty H3 latent for still generation. |

### 🐺 C2C/🎞️ MiniMax H3/Image Edit Pro

| Node | id | What it does |
|---|---|---|
| H3 Image Edit Pro (Masked Lock + Official Sigmas) | [`MiniMaxH3_ImageEditPro`](NODE_REFERENCE.md#minimaxh3_imageeditpro) | Dedicated MiniMax-H3-Image editing node with official 6-step / 2-step pDMD schedules, zero-drift latent Edit Lock + Differential Diffusion (with or without mask), and masked FreSca high-frequency pore/groom detail boost. |
| H3 Image Prompt Director & Enhancer Guard | [`MiniMaxH3_ImagePromptDirector`](NODE_REFERENCE.md#minimaxh3_imagepromptdirector) | Forces MiniMax-H3-Image (and any LLM prompt enhancer) to obey your exact edit or T2I instructions. |
| H3 Image T2I Pro Studio (Grounding + Prompt Boost) | [`MiniMaxH3_ImageT2IPro`](NODE_REFERENCE.md#minimaxh3_imaget2ipro) | Native MiniMax-H3-Image Text-to-Image studio up to 16MP: fixes washed-out/ignored T2I prompts via Virtual Vision Grounding + DiT text-token attention boost, official 6/8/2-step schedules, 3-stage LCM grain-cleanup split sigmas, and FreSca micro-detail scaling. |

### 🐺 C2C/🎞️ MiniMax H3/Job

| Node | id | What it does |
|---|---|---|
| H3 Compatibility Validator | [`MiniMaxH3_CompatibilityValidator`](NODE_REFERENCE.md#minimaxh3_compatibilityvalidator) | Checks a task spec against its inputs before anything runs: the 17k + 5 grid, sizes in multiples of 32, 24 fps, the frame range inside the media, the context length. |
| H3 Job Commit | [`MiniMaxH3_JobCommit`](NODE_REFERENCE.md#minimaxh3_jobcommit) | Records the segment: accepted (its frames kept, numbered by global frame), retried with a new seed, or held for review - by the QC verdict and the approval policy, or your decision. |
| H3 Job Controller | [`MiniMaxH3_JobController`](NODE_REFERENCE.md#minimaxh3_jobcontroller) | Opens (or creates) the job, applies an action, and hands THIS run the next segment: its source window, seed and ranges. |
| H3 QC Gate | [`MiniMaxH3_QCGate`](NODE_REFERENCE.md#minimaxh3_qcgate) | Judges the generated segment: frame count, finite values, no black frames, not frozen, continues the accepted frames at the context, optionally the difference from the source (an H3 Sequence Diff report). |
| H3 Reference Bank | [`MiniMaxH3_ReferenceBank`](NODE_REFERENCE.md#minimaxh3_referencebank) | Keeps a job's reference images with their roles (identity, face, outfit, scene, lighting ...), marks exact and near duplicates, and saves each once. |
| H3 Segment Planner | [`MiniMaxH3_SegmentPlanner`](NODE_REFERENCE.md#minimaxh3_segmentplanner) | Splits the job's range into H3 segments. |
| H3 Shot Planner | [`MiniMaxH3_ShotPlanner`](NODE_REFERENCE.md#minimaxh3_shotplanner) | A prompt timeline -> the shots of a long job. |
| H3 Subject Memory | [`MiniMaxH3_SubjectMemory`](NODE_REFERENCE.md#minimaxh3_subjectmemory) | What the subject looks like so far, rebuilt from the job on every run: the bank's identity images plus approved frames from ACCEPTED segments of the current scene (never a rejected one; a cut starts over). |
| H3 Task Spec | [`MiniMaxH3_TaskSpec`](NODE_REFERENCE.md#minimaxh3_taskspec) | What a job does: the task, the frame range, segment length / context / blend / tracking handles, seed, retries, the QC and approval policy, auto-continue. |

### 🐺 C2C/🎞️ MiniMax H3/Latent

| Node | id | What it does |
|---|---|---|
| H3 Source AV Latent | [`MiniMaxH3_SourceAVLatent`](NODE_REFERENCE.md#minimaxh3_sourceavlatent) | Encode the source frames and their sound into the joint picture + sound latent H3 edits, with the edit mask on H3's own grid. |

### 🐺 C2C/🎞️ MiniMax H3/Long

| Node | id | What it does |
|---|---|---|
| H3 AV Bridge (generate between two clips) | [`MiniMaxH3_AVBridge`](NODE_REFERENCE.md#minimaxh3_avbridge) | Generate the middle between two existing clips: the end of clip A and the start of clip B are encoded into the target and protected (picture and sound), only the middle is generated - so it starts exactly where A ends and lands exactly where B begins. |
| H3 AV Bridge Assemble | [`MiniMaxH3_AVBridgeAssemble`](NODE_REFERENCE.md#minimaxh3_avbridgeassemble) | Clip A + the generated middle + clip B, picture and sound: the bridge's two kept contexts are dropped (the clips themselves are used there) and the sound is cut on the picture's absolute sample boundaries, so nothing drifts. |
| H3 Blend Latents By Frames | [`MiniMaxH3_BlendLatentsByFrames`](NODE_REFERENCE.md#minimaxh3_blendlatentsbyframes) | Blend two latents of the same segment frame by frame: keyframes give latent 2's weight per pixel frame (0 = all latent 1, 1 = all latent 2), e.g. |
| H3 Context Taper Noise (frames, experimental) | [`MiniMaxH3_ContextTaperNoise`](NODE_REFERENCE.md#minimaxh3_contexttapernoise) | Blocky chroma noise on the tail of the previous clip before it reaches Motion Context's context_frames, ramping down towards the seam, so H3 keeps the motion but stops copying the old colour (character-swap chains). |
| H3 Context Taper Noise (latent, experimental) | [`MiniMaxH3_ContextLatentTaperNoise`](NODE_REFERENCE.md#minimaxh3_contextlatenttapernoise) | Gaussian noise on the last latent steps of the previous clip's AV latent, ramping down towards the seam, for Motion Context's context_latent (which wins over context_frames). |
| H3 Context Window Sampling (experimental) | [`MiniMaxH3_ContextWindowSampling`](NODE_REFERENCE.md#minimaxh3_contextwindowsampling) | Experimental. |
| H3 Context Windows (long / infinite length) | [`MiniMaxH3_ContextWindows`](NODE_REFERENCE.md#minimaxh3_contextwindows) | Plan a long clip as overlapping H3 passes. |
| H3 Continuation Commit | [`MiniMaxH3_ContinuationCommit`](NODE_REFERENCE.md#minimaxh3_continuationcommit) | Finish a segment started by H3 Continuation Next: check the pinned head came back unchanged, keep only the new frames and sound (cut on the video's global time, so sound never drifts), store the new tail, measure drift against the first segment, and accept the segment, hold it for your approval, or |
| H3 Continuation Next | [`MiniMaxH3_ContinuationNext`](NODE_REFERENCE.md#minimaxh3_continuationnext) | Start the next segment of a long H3 video. |
| H3 Merge AV | [`MiniMaxH3_MergeAV`](NODE_REFERENCE.md#minimaxh3_mergeav) | Blend one AV latent toward another, picture and sound independently. |
| H3 Pack AV | [`MiniMaxH3_PackAV`](NODE_REFERENCE.md#minimaxh3_packav) | Combine a separate video latent and audio latent into the single joint AV latent H3 samples. |
| H3 Prepare Continuation | [`MiniMaxH3_PrepareContinuation`](NODE_REFERENCE.md#minimaxh3_preparecontinuation) | Build the NEXT segment's latent with the previous segment's tail pinned at its start, so the model continues a shot instead of starting a new one. |
| H3 Seam Correction | [`MiniMaxH3_SeamCorrection`](NODE_REFERENCE.md#minimaxh3_seamcorrection) | Find the seams of a long video made of H3 segments and remove their exposure / colour steps (affine or MKL colour transfer per segment), optionally the motion jolts (optical-flow warp + blend at the seam) and single flash frames. |
| H3 Split AV | [`MiniMaxH3_SplitAV`](NODE_REFERENCE.md#minimaxh3_splitav) | Take a joint AV latent apart into its video and audio streams. |
| H3 Stitch Continuation | [`MiniMaxH3_StitchContinuation`](NODE_REFERENCE.md#minimaxh3_stitchcontinuation) | Join a sampled continuation onto the previous segment along their shared overlap, without shifting time. |
| H3 Tone Compensate (seam brightness) | [`MiniMaxH3_ToneCompensate`](NODE_REFERENCE.md#minimaxh3_tonecompensate) | Remove the brightness step where two chained H3 segments meet. |

### 🐺 C2C/🎞️ MiniMax H3/Long Video

| Node | id | What it does |
|---|---|---|
| H3 Keystone Context Guard (Anti-Drift / Late-Lock) | [`MiniMaxH3_KeystoneContextGuard`](NODE_REFERENCE.md#minimaxh3_keystonecontextguard) | Stops cumulative color shift, brightness decay, and blur across long chained MiniMax H3 clips. |

### 🐺 C2C/🎞️ MiniMax H3/Mask

| Node | id | What it does |
|---|---|---|
| H3 Audio Mask Debug | [`MiniMaxH3_AudioMaskDebug`](NODE_REFERENCE.md#minimaxh3_audiomaskdebug) | Report which audio time ranges the latent's noise mask keeps (0.0) and generates (1.0). |
| H3 Audio Mask To Latent | [`MiniMaxH3_AudioMaskToLatent`](NODE_REFERENCE.md#minimaxh3_audiomasktolatent) | Regenerate the selected audio time ranges and keep the rest. |
| H3 Latent Mask To Mask | [`MiniMaxH3_LatentMaskToMask`](NODE_REFERENCE.md#minimaxh3_latentmasktomask) | Expands a latent-resolution mask back to pixel resolution for visualization or testing. |
| H3 Mask Cleanup | [`MiniMaxH3_MaskCleanup`](NODE_REFERENCE.md#minimaxh3_maskcleanup) | Removes specks and brief flickering blobs from a video mask batch while keeping the real subject, including its soft edges. |
| H3 Mask To Latent Space | [`MiniMaxH3_MaskToLatentSpace`](NODE_REFERENCE.md#minimaxh3_masktolatentspace) | Reduces a pixel-space mask batch to latent resolution using the VAE's spatial and temporal compression, aligned to causal video VAE frame grouping and to the model's token grid (2x2 latent pixels for MiniMax H3). |

### 🐺 C2C/🎞️ MiniMax H3/Masking

| Node | id | What it does |
|---|---|---|
| H3 Clear AV Noise Mask | [`MiniMaxH3_ClearAVNoiseMask`](NODE_REFERENCE.md#minimaxh3_clearavnoisemask) | Remove the whole denoise mask (both streams) from an H3 AV latent; the samples are unchanged. |
| H3 Hard Keyframes (protected stills) | [`MiniMaxH3_HardKeyframes`](NODE_REFERENCE.md#minimaxh3_hardkeyframes) | Write still images into the target latent at chosen frames and protect those latent steps from denoising, for frames that must appear as given (core's Add Guide only suggests them). |
| H3 Keyframe Mask | [`MiniMaxH3_KeyframeMask`](NODE_REFERENCE.md#minimaxh3_keyframemask) | A mask whose value changes over time, from frame:value keyframes (e.g. |
| H3 Mask Levels | [`MiniMaxH3_MaskLevels`](NODE_REFERENCE.md#minimaxh3_masklevels) | Output levels for a mask: black becomes black_level, white becomes white_level, gamma bends the middle. |
| H3 Set AV Noise Mask | [`MiniMaxH3_SetAVNoiseMask`](NODE_REFERENCE.md#minimaxh3_setavnoisemask) | Set the video and/or audio denoise masks of an H3 AV latent (white = generate, black = keep, grey = partial). |

### 🐺 C2C/🎞️ MiniMax H3/Media

| Node | id | What it does |
|---|---|---|
| H3 Frame Window Reader | [`MiniMaxH3_FrameWindow`](NODE_REFERENCE.md#minimaxh3_framewindow) | Decodes only a window of a long video - start, count, plus tracking handles before and after - checked against free memory first. |
| H3 Media Conform | [`MiniMaxH3_MediaConform`](NODE_REFERENCE.md#minimaxh3_mediaconform) | Conforms a lazy video to a source range, a constant frame rate (variable-rate clips are judged on their real timestamps) and a size (fit / fill / exact, optionally a multiple of N) - still lazy, nothing decoded. |
| H3 Media Probe | [`MiniMaxH3_MediaProbe`](NODE_REFERENCE.md#minimaxh3_mediaprobe) | Reads a video's streams, frame count, frame rate (constant or variable), size, rotation, colour tags and audio WITHOUT decoding the pictures, and hands on a lazy handle for H3 Frame Window Reader. |
| H3 Proxy Manager | [`MiniMaxH3_ProxyManager`](NODE_REFERENCE.md#minimaxh3_proxymanager) | Writes a smaller proxy of a lazy video (1/2, 1/4, 1/8 or custom; h264 / ProRes / FFV1; audio kept or not) into a job folder and returns it as a lazy handle. |
| H3 Review Package | [`MiniMaxH3_ReviewPackage`](NODE_REFERENCE.md#minimaxh3_reviewpackage) | Writes a review folder: review.html (A/B wipe per frame, difference heatmaps, QC markers, notes), a contact sheet, an A / B movie and a JSON manifest with checksums. |
| H3 Segment Writer | [`MiniMaxH3_SegmentWriter`](NODE_REFERENCE.md#minimaxh3_segmentwriter) | Writes this run's frames as ONE segment file (seg_00012.mp4 + a .json note) in a job folder inside ComfyUI's output folder, without keeping them. |
| H3 Sequence Assembler | [`MiniMaxH3_SequenceAssembler`](NODE_REFERENCE.md#minimaxh3_sequenceassembler) | Joins the segment files of a job folder (seg_00000, seg_00001, ...) into one video by remuxing - no decoding, no re-encoding, nothing held in memory. |
| H3 Sequence Auditor | [`MiniMaxH3_SequenceAuditor`](NODE_REFERENCE.md#minimaxh3_sequenceauditor) | Checks an image sequence before anything renders from it: missing frames, duplicates, unreadable or empty files and frames of another size, against an expected range and size. |
| H3 Sequence Diff | [`MiniMaxH3_SequenceDiff`](NODE_REFERENCE.md#minimaxh3_sequencediff) | Compares two versions frame by frame (pixel, SSIM or multi-scale SSIM on luma), inside a mask if given, aligned by their frame maps if given. |
| H3 Shot Boundary Analyzer | [`MiniMaxH3_ShotBoundaries`](NODE_REFERENCE.md#minimaxh3_shotboundaries) | Finds the shots of a clip: hard cuts with a confidence (and dips to black / white if asked), a minimum shot length, manual add / remove, and a contact sheet of every shot's first frame. |
| H3 Shot Publisher | [`MiniMaxH3_ShotPublisher`](NODE_REFERENCE.md#minimaxh3_shotpublisher) | Publishes rendered media into <output>/<publish_root>/<show>/<seq>/<shot>/<task>/v###/ with a reserved version, a stage, optional required QC, verified checksums and a manifest. |
| H3 Timeline Mapper | [`MiniMaxH3_TimelineMapper`](NODE_REFERENCE.md#minimaxh3_timelinemapper) | Builds the frame ledger: which source frame every output frame shows, after trim, reverse and frame-rate conversion, numbered from 'offset'. |

### 🐺 C2C/🎞️ MiniMax H3/Motion

| Node | id | What it does |
|---|---|---|
| H3 Motion Context | [`MiniMaxH3_MotionContext`](NODE_REFERENCE.md#minimaxh3_motioncontext) | Pin a run of consecutive frames from a previous clip as never-denoised conditioning rows. |
| H3 Motion Context Chain | [`MiniMaxH3_MotionContextChain`](NODE_REFERENCE.md#minimaxh3_motioncontextchain) | Deprecated: replaced by H3 Continuation Next + Commit (long video in segments, resumable, state on disk). |
| H3 Motion Context Load Latent | [`MiniMaxH3_MotionContextLoadLatent`](NODE_REFERENCE.md#minimaxh3_motioncontextloadlatent) | Load a latent saved by H3 Motion Context Save Latent, for the context_latent input only. |
| H3 Motion Context Save Latent | [`MiniMaxH3_MotionContextSaveLatent`](NODE_REFERENCE.md#minimaxh3_motioncontextsavelatent) | Save the sampler's AV latent so the next run's Motion Context node can pin audio from it via the matching Load node. |
| H3 Motion Context Seam Probe | [`MiniMaxH3_MotionContextSeamProbe`](NODE_REFERENCE.md#minimaxh3_motioncontextseamprobe) | Measure a chain join in the graph: does clip B continue clip A's audio, and does the level step at the cut. |
| H3 Motion Context Trim | [`MiniMaxH3_MotionContextTrim`](NODE_REFERENCE.md#minimaxh3_motioncontexttrim) | Remove the leading pinned frames from a decoded H3 clip, trimming picture and sound by the same duration. |

### 🐺 C2C/🎞️ MiniMax H3/Prompt

| Node | id | What it does |
|---|---|---|
| H3 Prompt Writer | [`MiniMaxH3_H3PromptWriter`](NODE_REFERENCE.md#minimaxh3_h3promptwriter) | Writes a MiniMax H3 prompt in the official format for the chosen mode, looking at the connected pictures, video and audio. |
| MiniMax H3 Prompt Composer | [`MiniMaxH3_PromptComposer`](NODE_REFERENCE.md#minimaxh3_promptcomposer) | Write an H3 prompt by hand. |
| MiniMax H3 Prompt Preview & Edit | [`MiniMaxH3_PromptEditor`](NODE_REFERENCE.md#minimaxh3_prompteditor) | Shows the prompt that reaches H3 and lets you edit it: a wired PROMPT wins until you edit the text (use_edited_text). |
| MiniMax H3 Prompt Writer v2 | [`MiniMaxH3_PromptWriter`](NODE_REFERENCE.md#minimaxh3_promptwriter) | Writes the structured H3 prompt for a task from a plain-language brief. |
| MiniMax H3 Promptor | [`MiniMaxH3_Promptor`](NODE_REFERENCE.md#minimaxh3_promptor) | Two-stage director pipeline for MiniMax H3 structured prompts. |
| MiniMax H3 Vision | [`MiniMaxH3_Vision`](NODE_REFERENCE.md#minimaxh3_vision) | Multimodal vision analysis for H3 prompt pipelines. |

### 🐺 C2C/🎞️ MiniMax H3/QC

| Node | id | What it does |
|---|---|---|
| H3 Color QC | [`MiniMaxH3_ColorQC`](NODE_REFERENCE.md#minimaxh3_colorqc) | Score a decoded clip for Hybrid HDR A/B: Hasler-Süsstrunk colourfulness (display sRGB 0-255), linear luma DR, clipped highlight fraction, headroom, texture energy, temporal flicker, and optional Oklab distance to a reference. |
| H3 Drift QC | [`MiniMaxH3_DriftQC`](NODE_REFERENCE.md#minimaxh3_driftqc) | Measure pixel displacement OUTSIDE the edit mask only (RAFT-small, CPU). |
| H3 Quality A/B | [`MiniMaxH3_QualityAB`](NODE_REFERENCE.md#minimaxh3_qualityab) | A/B Quality Metric Lab: compares two H3 Color QC metrics_json outputs (A = baseline, B = candidate). |

### 🐺 C2C/🎞️ MiniMax H3/Regenerate

| Node | id | What it does |
|---|---|---|
| H3 Open Regen (Regenerate + IC) | [`MiniMaxH3_OpenRegen`](NODE_REFERENCE.md#minimaxh3_openregen) | Regenerates a draft video at any size and aspect ratio in one node: Open-H3 Regenerate (rdh9616) or Regenerate 2K IC (slmonker). |

### 🐺 C2C/🎞️ MiniMax H3/Replace

| Node | id | What it does |
|---|---|---|
| H3 Bidirectional Join (Viggle) | [`MiniMaxH3_BidirectionalJoin`](NODE_REFERENCE.md#minimaxh3_bidirectionaljoin) | Joins backward and forward passes emitted by H3 Remake Replace / H3 Remake Conditioning when keyframe_mode='bidirectional': un-pads both passes, un-reverses the backward pass, blends the shared anchor frame, and restores the exact original frame count and order. |
| H3 Remake Conditioning (Viggle) | [`MiniMaxH3_RemakeConditioning`](NODE_REFERENCE.md#minimaxh3_remakeconditioning) | Viggle Remake's conditioning, ported faithfully: the source clip as <Video 1> (text-only labels), each image as <Picture N> and, with pins, also a keyframe at that output frame; the source soundtrack held clean. |
| H3 Remake Keyframe Until | [`MiniMaxH3_RemakeKeyframeUntil`](NODE_REFERENCE.md#minimaxh3_remakekeyframeuntil) | Drops Remake's pinned keyframes once sigma falls below keyframe_until (0.9 = the last two of six forwards); the references alone remain. |
| H3 Remake Noise | [`MiniMaxH3_RemakeNoise`](NODE_REFERENCE.md#minimaxh3_remakenoise) | Draws the starting noise in Remake's reference order (refs and keyframes first, then the target), so a seed gives the same video as the reference script. |
| H3 Remake Prefix | [`MiniMaxH3_RemakePrefix`](NODE_REFERENCE.md#minimaxh3_remakeprefix) | A hop: the previous take's frames open this render, their latents clean with noise_mask 0 - never stepped, they come out unchanged, like the held soundtrack. |
| H3 Remake Replace (anchor -> plate window) | [`MiniMaxH3_RemakeReplace`](NODE_REFERENCE.md#minimaxh3_remakereplace) | Replace a character, a head / face or an item through Viggle Remake: the approved anchor (H3 Anchor Approval) and this segment's plate window become Remake conditioning in the window's own framing, so <Video 1> sits token-for-token on the output and the result maps back onto the plate. |

### 🐺 C2C/🎞️ MiniMax H3/Sampling

| Node | id | What it does |
|---|---|---|
| H3 Accelerator Conflict Guard | [`MiniMaxH3_AcceleratorConflict`](NODE_REFERENCE.md#minimaxh3_acceleratorconflict) | Fail loud before sampling if incompatible H3 accelerators are stacked (EasyCache + Block Cache, Spectrum + Block Cache, another node on a cached block). |
| H3 Audio Quality Gate | [`MiniMaxH3_AudioQualityGate`](NODE_REFERENCE.md#minimaxh3_audioqualitygate) | Post-sampling QC on the decoded audio stream: mel L1 vs reference, spectral-centroid drift (EasyCache muffled-bass signature), and RMS. |
| H3 Differential Denoise (soft edge) | [`MiniMaxH3_DifferentialDenoise`](NODE_REFERENCE.md#minimaxh3_differentialdenoise) | Differential diffusion whose PER-STEP masks keep a soft edge instead of the usual hard binary threshold. |
| H3 Dual-Clock Shim | [`MiniMaxH3_DualClockShim`](NODE_REFERENCE.md#minimaxh3_dualclockshim) | Detect whether this MODEL uses ComfyUI's native ModelSamplingAV (single coupled video/audio σ schedule). |
| H3 First-Block Cache | [`MiniMaxH3_FirstBlockCache`](NODE_REFERENCE.md#minimaxh3_firstblockcache) | Skip the transformer stack on steps where block 0 says almost nothing changed, reusing the previous step's result for blocks 1..N. |
| H3 Frame-Count Schedule | [`MiniMaxH3_FrameCountSchedule`](NODE_REFERENCE.md#minimaxh3_framecountschedule) | Steps and shift_video from the clip length (turbo / base / refine), plus a megapixel budget check. |
| H3 Hybrid HDR Extract | [`MiniMaxH3_HybridExtract`](NODE_REFERENCE.md#minimaxh3_hybridextract) | Extract the Hybrid HDR LoRA from matched Ref2VA / FL2VA / Singularity checkpoints (a checkpoint-delta experiment: the residual is not proven to be HDR-only). |
| H3 Hybrid HDR LoRA | [`MiniMaxH3_HybridHDR`](NODE_REFERENCE.md#minimaxh3_hybridhdr) | Apply the extracted Hybrid HDR LoRA (a checkpoint-delta experiment, not proven HDR-specific) to a Ref2VA MODEL. |
| H3 Latent Colour Anchor (stop red drift) | [`MiniMaxH3_LatentColorAnchor`](NODE_REFERENCE.md#minimaxh3_latentcoloranchor) | Patches the sampler to remove temporal colour drift every step, before it compounds into the red/blush segments seen on ref2va (Comfy-Org #55). |
| H3 Latent Upscale (Model) | [`MiniMaxH3_LatentUpscaleModel`](NODE_REFERENCE.md#minimaxh3_latentupscalemodel) | Resize the video half of an H3 AV latent to a new pixel size, with the trained H3 3D latent upscaler (LBH-123-AI, models/latent_upscale_models, .safetensors only) or plain interpolation. |
| H3 Legal Scheduler | [`MiniMaxH3_LegalScheduler`](NODE_REFERENCE.md#minimaxh3_legalscheduler) | Validate a sigma schedule for H3 sampling. |
| H3 Multishot Sampler (one node) | [`MiniMaxH3_MultishotSampler`](NODE_REFERENCE.md#minimaxh3_multishotsampler) | Parse a multishot script, sample each shot with frame chaining, seam-trim, and optional exact-audio lock per shot. |
| H3 Multishot Sampler + Memory (long form) | [`MiniMaxH3_MultishotMemorySampler`](NODE_REFERENCE.md#minimaxh3_multishotmemorysampler) | Long-form multishot with a memory bank: persistent identity anchor plus recent shot-end frames for the encoder, while keyframes always continue from the latest frame for smooth seams. |
| H3 Per-Frame Denoise | [`MiniMaxH3_PerFrameDenoise`](NODE_REFERENCE.md#minimaxh3_perframedenoise) | Scale denoise per latent frame inversely to face size (small face → stronger). |
| H3 Protected Layer Guard | [`MiniMaxH3_ProtectedLayerGuard`](NODE_REFERENCE.md#minimaxh3_protectedlayerguard) | Refuse sampling if patches_replace hijacks protected DiT blocks (block 0, last block, Union injection blocks 10/20/30/40) or FinalLayer / norm_out / proj_out / audio_proj_out. |
| H3 Shot List | [`MiniMaxH3_ScriptSplit`](NODE_REFERENCE.md#minimaxh3_scriptsplit) | Split a multishot script into per-shot prompt strings. |
| H3 Sigma Inspector | [`MiniMaxH3_SigmaInspector`](NODE_REFERENCE.md#minimaxh3_sigmainspector) | Read-only debug table: per-step sigma_v, sigma_a, analytic dσa/dσv (shift-invariant), finite-difference dσa/dσv (what the sampler steps), and carry factor σv/σa. |
| H3 Sigma Shift (Ratio Locked) | [`MiniMaxH3_SigmaShiftLocked`](NODE_REFERENCE.md#minimaxh3_sigmashiftlocked) | Patch ModelSamplingAV with a coherent video/audio shift pair. |
| H3 Spatial Split Params | [`MiniMaxH3_SpatialSplitParams`](NODE_REFERENCE.md#minimaxh3_spatialsplitparams) | Spatial tiling for Split Upscale: tile size, overlap, fade and seam-denoise cap. |
| H3 Split Upscale | [`MiniMaxH3_SplitUpscale`](NODE_REFERENCE.md#minimaxh3_splitupscale) | Re-sample a MiniMax H3 AV latent tile by tile, in time and/or space, with frozen overlap bands, colour matching and optional seam repolish. |
| H3 Temporal Split Params | [`MiniMaxH3_TemporalSplitParams`](NODE_REFERENCE.md#minimaxh3_temporalsplitparams) | Temporal chunking on H3's native grid (5-frame head + 17-frame cycles). |
| H3 Text Encoder Unload | [`MiniMaxH3_TextEncoderUnload`](NODE_REFERENCE.md#minimaxh3_textencoderunload) | Free the text encoder from VRAM after conditioning and before sampling. |
| H3 Tiled Diffusion (experimental) | [`MiniMaxH3_TiledDiffusion`](NODE_REFERENCE.md#minimaxh3_tileddiffusion) | Experimental. |
| H3 TST Attention (experimental) | [`MiniMaxH3_TSTAttention`](NODE_REFERENCE.md#minimaxh3_tstattention) | Experimental, unmeasured on H3 here. |
| H3 Turbo LoRA | [`MiniMaxH3_TurboLoRA`](NODE_REFERENCE.md#minimaxh3_turbolora) | Apply the MiniMax-H3 Turbo LoRA. |
| H3 Turbo Sampler (4-step) | [`MiniMaxH3_TurboSampler`](NODE_REFERENCE.md#minimaxh3_turbosampler) | 4-step sampler for the MiniMax-H3 Turbo LoRA. |
| Sigma Presets (official templates) | [`MiniMaxH3_SigmaPresets`](NODE_REFERENCE.md#minimaxh3_sigmapresets) | The sigma schedule, sampler and cfg for a model - MiniMax H3 (+ turbo and FastH3), Wan 2.1 / 2.2 / Animate, Flux.1 / Flux.2, SDXL, SD 1.5, SD 3.5, LTX-2 / 2.3 / 2.5, HunyuanVideo, Qwen-Image, Z-Image, Chroma, HiDream - as ComfyUI's official workflow templates ship them, with a graph and a how-to. |

### 🐺 C2C/🎞️ MiniMax H3/Spectrum

| Node | id | What it does |
|---|---|---|
| Spectrum Apply MiniMax H3 | [`MiniMaxH3_SpectrumApply`](NODE_REFERENCE.md#minimaxh3_spectrumapply) | Install Spectrum H3 spectral forecasting on a native MiniMax-H3 model. |
| Spectrum H3 Objective Media Capture (Sequential - Bounded) | [`MiniMaxH3_ObjectiveSequentialCapture`](NODE_REFERENCE.md#minimaxh3_objectivesequentialcapture) | Recommended objective benchmark workflow. |
| Spectrum H3 Objective Media Capture Reset | [`MiniMaxH3_ObjectiveCaptureReset`](NODE_REFERENCE.md#minimaxh3_objectivecapturereset) | Optional helper to release incomplete sequential objective-media analysis captures from CPU RAM. |
| Spectrum H3 Objective Media Stage (One-Shot / Full Media) | [`MiniMaxH3_ObjectiveMediaStage`](NODE_REFERENCE.md#minimaxh3_objectivemediastage) | One-shot three-branch helper only: moves one decoded result to CPU. |
| Spectrum H3 Objective Quality Compare (One-Shot / Full Media) | [`MiniMaxH3_ObjectiveQualityCompare`](NODE_REFERENCE.md#minimaxh3_objectivequalitycompare) | One-shot full-reference decoded-media comparison requiring native R, legacy A, and candidate B in the same execution. |
| Spectrum H3 Objective Quality Compare (Staged One-Shot / Full Media) | [`MiniMaxH3_ObjectiveStagedQualityCompare`](NODE_REFERENCE.md#minimaxh3_objectivestagedqualitycompare) | One-shot CPU-staged comparison. |

### 🐺 C2C/🎞️ MiniMax H3/Spine

| Node | id | What it does |
|---|---|---|
| H3 Control Hints | [`MiniMaxH3_ControlHints`](NODE_REFERENCE.md#minimaxh3_controlhints) | Produce control hints in CROP space using the exact H3_TRANSFORM from Track + Crop (same affine_crop_batch as N1 — never re-detect). |
| H3 Detail Reinject | [`MiniMaxH3_DetailReinject`](NODE_REFERENCE.md#minimaxh3_detailreinject) | Transfer plate micro-texture onto the regenerated region so the texture seam dies even when geometry is perfect. |
| H3 Frame Handles | [`MiniMaxH3_FrameHandles`](NODE_REFERENCE.md#minimaxh3_framehandles) | Add or trim editorial handles and land frame count on a model grid. |
| H3 Frame Range Mask | [`MiniMaxH3_FrameRangeMask`](NODE_REFERENCE.md#minimaxh3_framerangemask) | Build a video MASK straight from a frame list - selected frames are fully masked, the rest empty. |
| H3 Mask Prep | [`MiniMaxH3_MaskPrep`](NODE_REFERENCE.md#minimaxh3_maskprep) | Clean a pixel mask and reduce it to H3 video-latent resolution with max-reduction on the 16x VAE grid, 2x2 DiT token patches, and the (1,4,4,4,4) temporal cycle. |
| H3 Masked Replace | [`MiniMaxH3_MaskedReplace`](NODE_REFERENCE.md#minimaxh3_maskedreplace) | Two sequential steps on an H3 AV latent: 1) Inject encoded plate crops into the VIDEO stream (audio intact). |
| H3 Stitch Back | [`MiniMaxH3_StitchBack`](NODE_REFERENCE.md#minimaxh3_stitchback) | Paste crops back using the exact H3_TRANSFORM from Track + Crop. |
| H3 Track + Crop | [`MiniMaxH3_TrackCrop`](NODE_REFERENCE.md#minimaxh3_trackcrop) | Plan a stable per-frame crop path and emit sub-pixel warped crops plus an H3_TRANSFORM spine for stitch-back. |

### 🐺 C2C/🎞️ MiniMax H3/Subject

| Node | id | What it does |
|---|---|---|
| H3 Anchor Approval | [`MiniMaxH3_AnchorApproval`](NODE_REFERENCE.md#minimaxh3_anchorapproval) | Approve or reject an anchor candidate (H3 Anchor Studio's '#'). |
| H3 Anchor Studio | [`MiniMaxH3_AnchorStudio`](NODE_REFERENCE.md#minimaxh3_anchorstudio) | Compares anchor candidates (the take's first frame repainted with the new character, made by your H3 image path) with the source frame: a contact sheet with each candidate's numbers, the new character's mask in each (the person standing where the performer stands, found by core SAM 3), its colour ma |
| H3 Multi-Subject Selector | [`MiniMaxH3_MultiSubjectSelector`](NODE_REFERENCE.md#minimaxh3_multisubjectselector) | Picks the person to replace from core SAM 3 Detect's candidates and gives them a stable subject id. |
| H3 Prop Consistency Checker | [`MiniMaxH3_PropConsistencyChecker`](NODE_REFERENCE.md#minimaxh3_propconsistencychecker) | Stops a take whose references (or anchor, or prompt) give the new character a prop the performer does not hold in the source - a hat, a bag, a phone. |
| H3 Subject Re-Identification | [`MiniMaxH3_SubjectReIdentification`](NODE_REFERENCE.md#minimaxh3_subjectreidentification) | Finds the tracked person again among new detections (after a cut, an occlusion, a lost track). |
| H3 Temporal Subject Tracker | [`MiniMaxH3_TemporalSubjectTracker`](NODE_REFERENCE.md#minimaxh3_temporalsubjecttracker) | Tracks one person through a clip of any length with core SAM 3, a window per run, and queues the next run itself. |

### 🐺 C2C/🎞️ MiniMax H3/Temporal Windows

| Node | id | What it does |
|---|---|---|
| Minimax H3 Long Generation | [`MiniMaxH3_LongGeneration`](NODE_REFERENCE.md#minimaxh3_longgeneration) | For text-to-video, image-to-video and first/last-frame generation (no reference video). |
| Minimax H3 Multi Guide | [`MiniMaxH3_MultiGuide`](NODE_REFERENCE.md#minimaxh3_multiguide) | Add Guide for MiniMax H3, for many guides in one node. |
| Minimax H3 V2V Temporal Window & Spatial Tiles | [`MiniMaxH3_V2VWindows`](NODE_REFERENCE.md#minimaxh3_v2vwindows) | Put after the model, and route the CLIP through it into Reference to Video. |

### 🐺 C2C/🎞️ MiniMax H3/Upscale

| Node | id | What it does |
|---|---|---|
| H3 RefVSR Pro (TaoMate) | [`MiniMaxH3_RefVSR`](NODE_REFERENCE.md#minimaxh3_refvsr) | Production VFX video super-resolution powered by TaoMate-RefVSR (MiniMax H3 Ref2VA). |

### 🐺 C2C/🎞️ MiniMax H3/Utils

| Node | id | What it does |
|---|---|---|
| H3 VRAM Budget Planner | [`MiniMaxH3_VRAMBudgetPlanner`](NODE_REFERENCE.md#minimaxh3_vrambudgetplanner) | Estimates whether an H3 job (size, frames, precision) fits the GPU before sampling, and recommends a Tiled Diffusion tile and a Context Window length that should. |

### 🐺 C2C/🎞️ MiniMax H3/model/conditioning/minimax

| Node | id | What it does |
|---|---|---|
| Minimax H3 Reference to Video HiRes | [`MiniMaxH3_ReferenceToVideoHiRes`](NODE_REFERENCE.md#minimaxh3_referencetovideohires) | MiniMax H3 Reference to Video with one extra setting, ref_video_size. |

## Node details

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
  and can move the skin colour to the plate's (`skin_colour`, red-green change clamped to +-3 code values);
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
  localhost, its own service or `MMX_PROMPT_WRITER_HOSTS`, and never appears in the workflow, outputs or report.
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
