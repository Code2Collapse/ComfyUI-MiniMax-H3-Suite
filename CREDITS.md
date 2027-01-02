# Credits

## Comfyui_Minimax_h3_latent_Upscaler (split / tiled upscaler)

- **Source:** [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) by LBH-123-AI
- **Licence:** MIT
- **Ported into this pack:** `mmx_utils/split_upscale.py`, `mmx_nodes/split_upscale.py` — direct port of the split/tiled upsampler. The learned 3D latent upscaler came later through the MMH3 port (H3 Latent Upscale (Model), see below); its weights are not shipped.

## OpenCV Zoo YuNet (face detector file)

- **Source:** [opencv_zoo / face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) by Shiqi Yu
- **Licence:** MIT (`THIRD_PARTY_LICENSES/opencv_zoo-YuNet-LICENSE.txt`)
- **Shipped in this pack (2026-12-29):** `mmx_utils/face_detection_yunet_2023mar.onnx`, unchanged (232,589 bytes, SHA-256
  `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`), used by H3 Face Track + Crop.

## ComfyUI-MiniMax-H3-Turbo (turbo time-embedding grid)

- **Source:** [ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo) by Larryvrh, v1.2.3
- **Licence:** Apache-2.0 (declared in its pyproject.toml and README; it ships no licence file, so
  `THIRD_PARTY_LICENSES/ComfyUI-MiniMax-H3-Turbo-LICENSE.txt` carries the standard text).
- **Shipped in this pack (2026-10-24):** `mmx_utils/h3_silu_temb_grid.safetensors`, unchanged: `silu(time_embedder(t))`
  on a 1025-point grid, read by `mmx_utils/turbo_lora.py`. Before, the file was found only on the development
  machine, so the turbo path failed on every other install.

## ComfyUI-MiniMax-H3-Image-Studio (still-image generation)

- **Source:** [ComfyUI-MiniMax-H3-Image-Studio](https://github.com/) (upstream vendored at `third_party/ComfyUI-MiniMax-H3-Image-Studio`)
- **Licence:** Unlicense (public domain)
- **Ported into this pack:** `mmx_utils/image_studio.py`, `mmx_nodes/image_studio.py` — H3 video model used as a still-image generator via short frame packets, decode, and frame selection. `H3SamplingSettings` and `H3WorkflowNote` were not ported (see overlap notes in pack docs). Temporal grid helpers `decoded_frames_for_latent_t` / `latent_t_for_frame_count` live in `mmx_utils/h3_grid.py`.

## MiniMax-H3-NativeAudio-MusicVideo-Workflow (native audio lock + multishot)

- **Source:** vendored at `third_party/MiniMax-H3-NativeAudio-MusicVideo-Workflow` — sub-packs `ComfyUI-H3-NativeAudioLock` and `ComfyUI-H3-Multishot` (not `ComfyUI-Spectrum-MiniMax-H3`, already ported as `MiniMaxH3_SpectrumApply`)
- **Licence:** licence not stated by upstream (no LICENSE file, no SPDX header, no README statement) — ported at the repository owner's direction, 2026-09-21
- **Ported into this pack:** `mmx_utils/native_audio.py`, `mmx_utils/multishot.py`, `mmx_nodes/native_audio.py`, `mmx_nodes/multishot.py` — exact-audio lock (video-only denoise via nested noise mask), reference-audio stereo guard, multishot script split and chained samplers. `apply_gguf_arch_patch.py`, `h3_interior_patch.py`, loader-any wrappers, and `H3Keyframes` were not ported (see overlap notes in pack docs).


## ComfyUI-MiniMaxH3-Director (storyboard Director)

- **Source:** ComfyUI-MiniMaxH3-Director by CGlide (vendored at `third_party/ComfyUI-MiniMaxH3-Director`)
- **Licence:** **GPL-3.0**, declared in its LICENSE and README badge. This pack has been GPL-3.0 since its initial commit, so the licences agree and no relicensing was needed.
- **Ported into this pack:** `mmx_nodes/director/` — `MiniMaxH3_Director`, `MiniMaxH3_PreviewOverride`, `MiniMaxH3_RetakeStitch`, `MiniMaxH3_EnhancePrompt`, `MiniMaxH3_SaveLastFrame`. Their offline suites came too, as `tests/test_director_plan.py` (305 checks) and `tests/test_director_nodes.py` (50).
- **Not ported:** the canvas timeline front-end in `js/`. It is itself a fork of the LTX Director's canvas editor, and this workspace already has a better one — WanDirector's seven-track DOM timeline. A second canvas implementation would be the weaker of the two and would have to be maintained beside it. The Director works without it: an empty `timeline_data` falls back to `global_prompt`.
- **Also not registered:** `MiniMaxH3_DirectorChain`, exactly as upstream leaves it — the backend works, there is no usable way to give it a timeline.
- **Updated to upstream 1.0.1 (commit 6664d75, 2026-11-30, owner decision):** the backend above was merged from 0.2.2 to 1.0.1 (node ids, inputs and outputs unchanged; Director gains `prepend_text` at the end); upstream's `ng/` package (the NG* nodes and `/ng/*` routes) is in `mmx_nodes/director/ng/`; the Studio front-end in `web/ng/` and the guide in `web/guide/`; example workflows 1–9 in `workflows/director_studio/` with their media in `example_media/`. Changed from upstream for safety: stored and server-environment API keys are sent only to trusted hosts, key / preset / import routes answer only a browser on the ComfyUI machine, and file routes stay inside ComfyUI's input / output folders. Not taken: the 0.2.2 → 1.0.1 PreviewOverride schema change (it would break saved workflows), the legacy canvas timeline, and the "Legacy" example workflow (it uses upstream's renamed `*CS` ids).
- **Changed here:** node ids namespaced from the upstream `*CS` names, so installing the original alongside is a visible duplicate rather than a silent collision; and the eight HTTP routes now register through a guard instead of a bare decorator. Upstream's decorator is evaluated at import time against `PromptServer.instance`, which only exists once the server is up — so importing the module before that raised AttributeError and took all five nodes out of `/object_info`. Upstream's own test harness documents working around this by faking a server; that workaround is no longer needed.

## MiniMaxH3-Director / "Muse Minimax Director" (all-in-one chunked Director)

- **Source:** MiniMaxH3-Director (vendored at `third_party/MiniMaxH3-Director`)
- **Licence:** MIT, per the upstream README badge (no LICENSE file in the repository).
- **Ported into this pack:** `mmx_nodes/director/allinone.py` — `MiniMaxH3_DirectorAllInOne`. Kept alongside the other Director rather than instead of it: that one returns conditioning and a latent to wire into a sampler, this one runs the whole pipeline internally and **chunks**, so a video longer than H3's reliable ~15s per call is split with each continuation chunk seeded from the previous chunk's own last frames and last seconds of audio.
- **Changed here:** a `prompt` input was **added**. Upstream has no prompt socket at all — every word comes from `timeline_data`, written by its own canvas timeline, which is not ported. Without it the node would generate from an empty prompt. PyAV and the HTTP route are now imported and registered defensively for the same reason as above.
- **Registration:** it is a classic-API node, and this pack registers through the V3 `comfy_entrypoint`. It is adapted by `mmx_nodes/director/v1_adapter.py` rather than registered alongside, because ComfyUI's loader takes the V1 branch and **returns** if a pack exports `NODE_CLASS_MAPPINGS` — so exporting one mapping to register one node would have silently unregistered the other ninety-seven. `tests/test_v1_adapter.py` pins that, including a check that the pack root never grows such an export.


## comfyui-deno-custom-nodes (targeted text-encoder unload)

- **Source:** Deno Custom Nodes (vendored at `third_party/comfyui-deno-custom-nodes`)
- **Licence:** **GPL-3.0-only**, declared in its README and pyproject classifiers. This pack is GPL-3.0, so the licences agree.
- **Ported into this pack:** `mmx_utils/encoder_unload.py`, `mmx_nodes/encoder_unload.py` — `MiniMaxH3_TextEncoderUnload`. Taken because it matters more on H3 than anywhere else: the encoder is Qwen3-VL-32B, used once at the start and then resident for the whole sample, and a general "free memory" would unload the diffusion model that is about to run.
- **Not ported from that pack:** the LTX-specific nodes (this is not an LTX pack), the service-API nodes, the two RTX nodes (they need NVIDIA's Video Effects SDK, a separate Windows-only install), and its Image/Video Compare nodes — those have four modes against the sixteen in `ComfyUI-CustomNodePacks`' own `video_comparer` (scopes, false colour, bit-depth crush, audio waveform/spectrogram/loudness, synced player), so porting them would have been a downgrade. Recorded here so it is not re-audited.

## ComfyUI-MiniMaxH3-FirstBlockCache + ComfyUI_H3FBC (first-block residual caching)

- **Sources:** both vendored at `third_party/` — `ComfyUI-MiniMaxH3-FirstBlockCache` and `ComfyUI_H3FBC`. Two independent implementations of the same idea.
- **Licence:** neither states one (no LICENSE file, no SPDX header, no README statement) — ported at the repository owner's direction, 2026-09-21.
- **Ported into this pack:** `mmx_utils/first_block_cache.py`, `mmx_nodes/first_block_cache.py` — `MiniMaxH3_FirstBlockCache`. **Merged, not chosen between**: each had something the other lacked and neither alone is safe for H3 video. FirstBlockCache contributed the temporal guard, the sigma window, per-uuid branch contexts, accelerator-conflict detection and the run statistics; H3FBC contributed warmup steps, metric stride and OOM tolerance.
- **Why the merge mattered:** the plain metric averages over the whole latent, so on a 124-frame clip one frame can change completely while the mean stays under threshold — that step caches and the frame freezes while the rest of the shot moves. The temporal guard decides on the worst frame instead. Neither pack's defaults caught this alone.

## ComfyUI-MiniMaxH3DualClockSampler / ComfyUI-MiniMaxH3-Cache (assessed, not ported)

- **Sources:** vendored at `third_party/`.
- **Not ported, with reasons** so this is not re-audited: the dual-clock sampler is already covered by `MiniMaxH3_TurboSampler` (legacy dual-clock Euler) plus `MiniMaxH3_DualClockShim`, which detects ComfyUI's native `ModelSamplingAV` and passes MODEL through when it is present. `ComfyUI-MiniMaxH3-Cache` is superseded by `MiniMaxH3_BlockCacheT8` and `MiniMaxH3_FirstBlockCache`, which between them cover both caching strategies with conflict detection neither original had.

## scikit-image — masked normalised cross-correlation (Padfield 2012)

- **Source:** scikit-image 0.26, `skimage/registration/_masked_phase_cross_correlation.py`.
  Algorithm: D. Padfield, "Masked Object Registration in the Fourier Domain", IEEE
  Transactions on Image Processing 21(5), 2012.
- **Licence:** BSD-3-Clause.
- **Ported into this pack:** `mmx_utils/registration.py` (torch, no scikit-image import at
  runtime — it is not a dependency of this pack). Used by `MiniMaxH3_PlateRestore` for the
  INTEGER part of the offset; the sub-pixel part is a masked Lucas–Kanade refinement
  written here, using the same bilinear warp that later applies the correction so the
  estimate and the correction agree.
- **Why a port and not the plain phase correlation:** the evidence is a ring around the
  edit, not the whole frame. Zeroing outside the ring and phase-correlating biases the peak
  toward zero shift; Padfield's formulation normalises by the actual overlap at each lag.

## Oklab — Björn Ottosson

- **Source:** https://bottosson.github.io/posts/oklab/ (matrices and pipeline).
- **Licence:** public domain / MIT, as published by the author.
- **Ported into this pack:** `mmx_utils/color_space.py`, alongside the exact sRGB transfer
  function. No clamp on the linear side: values above 1.0 survive.

## MaskVidExperiments (MVEx) — drozbay (ported code)

- **Source:** https://github.com/drozbay/MaskVidExperiments (rev c32ed8c, 2026-09-11, the upstream HEAD on
  2026-10-21).
- **Licence:** GPL-3.0, the same as this suite. Copied with attribution, as the owner authorised.
- **Ported:** `mmx_nodes/subject_crop.py` and `mmx_utils/subject_crop_planner.py` (Subject Crop / Uncrop and the crop
  planner), `mmx_nodes/mask_cleanup.py`, `mmx_nodes/mask_to_latent.py` and `mmx_nodes/audio_mask.py`. Each carries a
  `# PORTED FROM:` header. `mmx_utils/crop_planner_tv.py` is a textbook formulation, not derived from MVEx.

## NKD Basic Tools — Nekodificador (behaviour reference)

- **Source:** https://github.com/Nekodificador/ComfyUI-NKD-Basic-Tools (`nkd_av_latent.py`, rev 227b9c2).
- **Licence:** MIT.
- **Used for:** behaviour only - how a masked joint AV latent is assembled for H3 (both VAE encodes, the audio length
  rule, keep / regenerate / follow-mask audio). `MiniMaxH3_SourceAVLatent` is an original implementation; no code
  was copied. It differs on purpose: it refuses or records off-grid sizes instead of letting the VAE centre-crop
  them, and reduces the mask on H3's own frame grouping.

## H3 Composer scaffolds — 1038lab (Comfyui-Minimax-H3-Promptor)

- **Source:** https://github.com/1038lab/Comfyui-Minimax-H3-Promptor `web/js/prompt_composer.js` TEMPLATES (rev bdbde80).
- **Licence:** GPL-3.0 (same as this pack).
- **Ported into this pack:** the eight mode scaffolds in `mmx_nodes/promptor.py` (`COMPOSER_TEMPLATES`).

## Ports of 2026-10-22 (owner: "port all relevant nodes of MiniMax H3")

The decisions for every pack in both reference folders are in the work area's
`docs/research/minimax_port_plan.md`. The licence texts of the MIT sources are in `THIRD_PARTY_LICENSES/`.

### ComfyUI-H3-Context-Noise: beijinren

- **Source:** https://github.com/beijinren/ComfyUI-H3-Context-Noise (rev 7e55312).
- **Licence:** MIT, Copyright (c) 2026 beijinren.
- **Upstream sources:** the palette, the 36x64 grid and `alpha_for` come from MacroSony's
  https://github.com/MacroSony/minimax-h3-chained-character-swap (MIT, Copyright (c) 2026 MacroSony).
- **Ported:** `mmx_utils/context_taper.py` and `mmx_nodes/context_taper_noise.py`, as H3 Context Taper Noise
  (frames, latent).
- **Changed:** V3 nodes. Behaviour unchanged.

### ComfyUI-H3-Motion-Context-MultiRef: seitanism (keyframe nodes by Reithan)

- **Source:** https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef (rev 361624f).
- **Licence:** GPL-3.0.
- **Ported:** `mmx_nodes/av_noise_mask.py`, as H3 Set / Clear AV Noise Mask and H3 Hard Keyframes (from
  `MiniMaxH3CustomKeyframesMasked`).
- **Changed:**
  - The frame mask is reduced on H3's own grid, not by trilinear resampling.
  - Keyframes come as one image batch plus a list of positions, so no custom front end is needed.
  - Video and audio lock switches were added.
  - The pre-#15375 shim was dropped; the nodes need native nested AV masks.
- **Not ported:** the soft Custom Keyframes node, because core's Add Guide does the same.
- **Also ported (L8.47):** `mmx_utils/h3_bridge.py` and `mmx_nodes/av_bridge.py`, as H3 AV Bridge and H3 AV Bridge
  Assemble. Their sources are `h3_masked_bridge.py`, `h3_audio_grid.py`, `MiniMaxH3AssembleBridgeAudio` and the audio
  helpers. Here the frames and the sound are assembled in one node, and the clips are resized to the decoded canvas
  when they differ.

### H3-LongTakeNoCuts: xyzDist

- **Source:** https://github.com/xyzDist/H3-LongTakeNoCuts (rev 556085d).
- **Licence:** MIT, Copyright (c) 2026 xyzDist.
- **Ported:** `mmx_nodes/latent_blend_frames.py`, as H3 Blend Latents By Frames, H3 Keyframe Mask and H3 Mask Levels.
- **Changed:**
  - Keyframes map onto H3's real latent steps, and the frame count comes from the latent.
  - Masks are reduced on H3's grid.
- **Not ported:** H3 Video Lock. Set AV Noise Mask's `video_lock` does the same thing with core's nested mask
  layout.

### Herrgotts-H3-Infinite-Continuation-Suite: HerrgottMargott

- **Source:** https://github.com/HerrgottMargott/Herrgotts-H3-Infinite-Continuation-Suite (rev 4b1edd6).
- **Licence:** GPL-3.0.
- **Ported:** `mmx_utils/freeze_tail.py`. This is the stable-tail consensus freeze detector (`analyze_freeze_tail`)
  with its calibrated defaults.
- **Used by:** H3 Continuation Commit's `freeze_tail` option. It reports a frozen FL2VA ending, or cuts the segment
  back to the longest legal 5 + 17k length before the freeze.
- **Not ported:** the upstream continuation nodes and their phase snapping. The suite's H3 Continuation already does
  that part.

### ComfyUI_MinimaxH3_AutoContext: supElement

- **Source:** https://github.com/supElement/ComfyUI_MinimaxH3_AutoContext (rev bfa7ac3).
- **Licence:** Apache-2.0. The text is in `THIRD_PARTY_LICENSES/ComfyUI_MinimaxH3_AutoContext-LICENSE.txt`.
- **Ported:** `mmx_utils/seam_correction.py` (the engine, kept as it is) and `mmx_nodes/seam_correction.py`, as H3 Seam
  Correction.
- **Changed:**
  - PySceneDetect is optional and imported lazily.
  - The report is in English.
  - The `cut_detection` switch is exposed (upstream reads it but never offers it).
- **Also ported (L8.50):** `mmx_utils/tst_attention.py` + `mmx_nodes/tst_attention.py`, as H3 TST Attention
  (experimental), from `h3_tst_patch.py`. Method: Spectral Transport Homeostasis, "Temporal State Transport in Video
  Generation: Diagnosing and Correcting Spectral Imbalance", arXiv 2609.08505 (ICML 2026). Added: a kill switch
  (`MMX_TST=off`) and one summary line per sampling run; the query layout and video-row position are tested against
  core 0.39's own H3 attention module.
- **Not yet ported:** the face-fix chain and the auto-context sampler.

### Comfyui-MMH3-UltimateUpscale: bbaudio-2025 (L8.37)

- **Source:** https://github.com/bbaudio-2025/Comfyui-MMH3-UltimateUpscale (rev 0a8d5ee).
- **Licence:** MIT, Copyright (c) 2026 bbaudio-2025. The text is in
  `THIRD_PARTY_LICENSES/Comfyui-MMH3-UltimateUpscale-LICENSE.txt`.
- **Upstream sources:** MMH3 Tiled Diffusion follows shiimizu/ComfyUI-TiledDiffusion (MultiDiffusion / Mixture of
  Diffusers). Its H3 3D latent upscaler is the inference code of LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (MIT,
  Copyright (c) 2026 LBH-123-AI; text in `THIRD_PARTY_LICENSES/Comfyui_Minimax_h3_latent_Upscaler-LICENSE.txt`). The
  checkpoints are huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler (Apache-2.0); they are not shipped.
- **Ported:** `mmx_utils/tiled_diffusion.py` + `mmx_nodes/tiled_diffusion.py`, as H3 Tiled Diffusion (experimental);
  `mmx_utils/h3_latent_upscaler.py` + `mmx_nodes/latent_upscale_model.py`, as H3 Latent Upscale (Model).
- **Changed** (design: `docs/h3_tiled_sampling_design.md`):
  - Tile starts are always even. Upstream put the last tile on an odd latent row for odd sizes (720p), off the DiT
    patch grid.
  - Tile predictions are summed in fp32; positive and negative keep their own tile plan.
  - Video denoise masks are cropped per tile (upstream refused them).
  - Core's H3 Fun ControlNet (a model patch) gets its own crop of the hint per tile. Upstream only checked the old
    ControlNet field, so on core the whole control video was squashed into every tile.
  - Block / step caches and the Mask-Aware ControlNet are refused with a sentence; a single tile calls the model
    untouched; kill switch `MMX_TILED_DIFFUSION=off`; trapezoid weights (the LTX-Enhanced rule) next to gaussian and
    uniform.
  - The latent upscaler is one node that returns the upscaled latent, with optional cross-faded temporal chunks;
    the normalisation values are the weights repo's `config.json`.
- **Not ported:** MMH3 Ultimate Upscale itself and its temporal / spatial / Fun ControlNet / inpaint param nodes. H3
  Split Upscale (the LBH port above) already does the temporal + spatial split; Tiled Diffusion replaces the spatial
  split; the Fun ControlNet param nodes target a ControlNet API core did not merge (core loads the H3 Fun ControlNet
  as a model patch). The LTX 2.5 nodes belong to the LTX-Enhanced pack.
- **Also ported (L8.51), into H3 Split Upscale / H3 Spatial Split Params:** the even-size sampling of odd edge tiles
  (here the pad repeats the edge instead of zeros, and tile starts are kept even too), the per-step dynamic fade, the
  per-frame brightness match, equal tiles (on the 2-cell grid), the overlap blend shape and masked-area noise.
- **Also ported (L9.197), into H3 Split Upscale:** the per-tile / per-chunk Fun ControlNet idea (`_chunk_fun_control`,
  `_tile_fun_control`, `_build_fun_net`), rewritten in `mmx_utils/fun_control_tiles.py` for core's model-patch
  ControlNet: each tile and chunk samples on a model clone whose core Fun control patch carries only its window of the
  control video, mask and source (pixels mapped through core's own centre-crop fit). Subclassed patches (the
  Mask-Aware ControlNet) are refused, not rebuilt.

### ComfyUI-MiniMaxH3-Context-Loop: ethanfel (NikoDemon80) (L8.48)

- **Source:** https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop (rev 43afeff).
- **Licence:** GPL-3.0, Copyright (C) 2026 NikoDemon80.
- **Ported (backend only):** `mmx_utils/tagged_refs.py` + `mmx_nodes/tagged_refs.py`, as H3 Tagged Picture / Video /
  Audio and H3 Tagged Reference to Video: the tag grammar, strict / soft / disabled compliance, the native numbering
  and H3's 9 / 3 / 3 capacity.
- **Changed:**
  - The prompt alone activates a reference; there are no scenes or Plan (the suite's H3 Continuation runs segments).
  - Numbering follows the order of the chain. Upstream sorts each kind by tag name, although its tooltips promise
    chain order.
  - Tagged Reference to Video calls core's MiniMax H3 Reference to Video; the labels are tested against core's own
    presentation order.
- **Not ported:** the Scene Prompt Editor @ tray, Project Asset Carousel and Plan Studio front end (their UI is never
  ported), Qwen-only `#anchors`, the reference cache, the external RefMod backend, sequential / source-timeline modes
  that need Context-Loop's scene state, and the fingerprint lineage.

## ComfyUI-MiniMax-H3-LongMedia (continuation latent ops)

- **Source:** [vizart-vj/ComfyUI-MiniMax-H3-LongMedia](https://github.com/vizart-vj/ComfyUI-MiniMax-H3-LongMedia)
- **Licence:** Apache-2.0. The licence text and the upstream's own third-party notice are in
  `THIRD_PARTY_LICENSES/ComfyUI-MiniMax-H3-LongMedia-LICENSE.txt` and `...-THIRD_PARTY_NOTICE.md` (added 2026-10-31;
  the local reference copy lacked the file, so the A20 Phase 0 licence review read it from GitHub).
- **Ported into this pack:** `mmx_nodes/continuation.py`, `mmx_utils/av_latent_ops.py`.

## comfyui-minimax-h3-blockcache-T8 (dual-metric block cache)

- **Source:** [T8mars/comfyui-minimax-h3-blockcache-T8](https://github.com/T8mars/comfyui-minimax-h3-blockcache-T8)
- **Licence:** Apache-2.0 (`THIRD_PARTY_LICENSES/comfyui-minimax-h3-blockcache-T8-LICENSE.txt`, added 2026-10-31).
- **Ported into this pack:** `mmx_utils/h3_block_cache.py` (H3 Block Cache T8).

## C2C shared core (vendored)

- **Source:** ComfyUI-CustomNodePacks `c2c_core/` (Code2Collapse, same author), copied byte for byte into
  `mmx_vendor/c2c_core/` and kept equal by a sync check (`mmx_vendor/VENDORED.md`).
- **Licence:** Apache-2.0 (`THIRD_PARTY_LICENSES/c2c_core-LICENSE.txt`).
- **Used by:** H3 Media Probe, H3 Frame Window Reader.

## WanAnimatePreprocessV2 ONNX pose stack (vendored)

- **Source:** [ComfyUI-WanAnimatePreprocessV2](https://github.com/Code2Collapse/ComfyUI-WanAnimatePreprocessV2)
  `models/onnx_models.py`, `pose_utils/pose2d_utils.py` and `pose_utils/human_visualization.py` (Alibaba Wan team;
  modified by kijai and Code2Collapse),
  copied byte for byte into `mmx_vendor/wap_pose/` and kept equal by a sync check (`mmx_vendor/VENDORED.md`).
- **Licence:** Apache-2.0 (`THIRD_PARTY_LICENSES/ComfyUI-WanAnimatePreprocessV2-LICENSE.txt`); Apache-2.0 code may
  be included in this GPL-3.0 pack.
- **Used by:** N8 StrongestPose (YOLO person box + ViTPose wholebody keypoints). Before (ledger L9.73), N8 imported
  these files from an installed WanAnimatePreprocessV2 and had no detector without it.

## open-source-higgsfield / Body Double (character swap finishing)

- **Source:** [open-source-higgsfield](https://github.com/lucataco/open-source-higgsfield) by lucataco, commit 864c8de
  (2026-10-30), cloned read-only at `third_party/open-source-higgsfield`.
- **Licence:** Apache-2.0. Its LICENSE and NOTICE are in `THIRD_PARTY_LICENSES/open-source-higgsfield-*`.
  Apache-2.0 code may be included in this GPL-3.0 pack.
- **Ported into this pack (2026-11-01, L9.78):** `mmx_utils/body_double.py`, a port of the model-independent steps
  of `bodydouble/media.py` and `bodydouble/qc.py`, moved from 8-bit PIL frames to float images:
  - follow-camera crop plan;
  - colour-histogram re-identification;
  - mesh-warp alignment;
  - cast matte;
  - plate-space mask dropout bridging;
  - background colour transforms;
  - temporal deflicker;
  - seam ratio;
  - background luma.

  H3 Job QC Gate's source-relative seam check uses its seam ratio.
- **Ported 2026-11-02 (L9.78 slice 3):** `mmx_utils/subject_track.py`, from `bodydouble/runner.py` (`detect`,
  `track`, `_reacquire`):
  - the largest-person pick;
  - the track-loss rule (no mask, area under 35% of the recent median, centre jump over 15% of the width);
  - the re-acquire score (colour similarity − 0.5 × centre distance).

  Changed here: a low or ambiguous score goes to review instead of being taken.
- **Ported 2026-11-02 (L9.78 slice 4):** `mmx_utils/anchors.py`, from `bodydouble/runner.py`:
  - from `refs()`: the anchor's person is the detection overlapping the performer;
  - from `check_props()`: the prop rule (near the person, under a tenth of their size, mostly new pixels; source-held
    props allowed in the anchor; prompt names count).

  Added here: locked props and a warn-only policy.
- **Not carried over, on purpose:** its SCAIL-2 / FLUX Klein graphs and its model constraints (81-frame segments,
  4n+1 padding). The 9x5 knot layout and the QC limits are kept as parameters, not as H3 rules.

## ComfyUI-H3-FaceRefine (face refine helpers)

- **Source:** [ComfyUI-H3-FaceRefine](https://github.com/Carasibana/ComfyUI-H3-FaceRefine) by Carasibana
- **Licence:** MIT (`THIRD_PARTY_LICENSES/ComfyUI-H3-FaceRefine-LICENSE.txt`)
- **Ported into this pack:** `mmx_utils/face_refine.py`, `affine_transform.py`, `feather_composite.py`,
  `keypoint_spine.py`, `per_frame_denoise.py` (helpers; each file keeps its MIT header). Attribution added 2026-11-07
  (A24 licence audit R11).

## nuke-nodes-comfyui (OCIO / DCC colour helpers)

- **Source:** [nuke-nodes-comfyui](https://github.com/sumitchatterjee13/nuke-nodes-comfyui) by Sumit Chatterjee
- **Licence:** MIT (`THIRD_PARTY_LICENSES/nuke-nodes-comfyui-LICENSE.txt`)
- **Ported into this pack:** `mmx_utils/ocio_config.py`, `ocio_bridge.py`, `dcc_bridge.py`, `oiio_bitdepth.py`,
  `color_roundtrip_qc.py`. Attribution added 2026-11-07 (A24 licence audit R11).

## ComfyUI-MiniMaxH3-ToneCompensate (seam tone compensation)

- **Source:** [ComfyUI-MiniMaxH3-ToneCompensate](https://github.com/rkfg/ComfyUI-MiniMaxH3-ToneCompensate) by rkfg
- **Licence:** MIT (`THIRD_PARTY_LICENSES/ComfyUI-MiniMaxH3-ToneCompensate-LICENSE.txt`)
- **Ported into this pack:** `mmx_utils/tone_compensate.py`. Attribution added 2026-11-07 (A24 licence audit R11).

## NukeMax log curves and camera gamuts (vendored, HDR)

- **Source:** ComfyUI-NukeMaxNodes `nukemax/nodes/ocio_color/_curves.py` and `_primaries.py` (Code2Collapse, same
  author; `_curves.py` itself ported from [ComfyUI-OCIO](https://github.com/SlavaSexton/ComfyUI-OCIO) by Slava Sexton,
  Apache-2.0 per its GitHub LICENSE), copied byte for byte into `mmx_vendor/hdr_curves/` and kept equal by a sync check
  (`mmx_vendor/VENDORED.md`).
- **Licence:** GPL-3.0 (NukeMax, same as this pack); the ComfyUI-OCIO part Apache-2.0, which may be included.
- **Used by:** `mmx_utils/hdr_log.py`: H3 HDR Roundtrip `code_space` mode and `tools/h3_vae_log_probe.py` (L9.178).

## PU21 perceptual encoding (constants)

- **Source:** [gfxdisp/pu21](https://github.com/gfxdisp/pu21) `matlab/pu21_encoder.m` (Mantiuk & Azimi, 2021): the
  'banding_glare' parameters, the 0.005-10000 cd/m2 range and the PSNR peak of 256, re-implemented in NumPy in
  `mmx_utils/hdr_log.py`.
- **Licence:** BSD-3-Clause, (c) 2021 Graphics and Displays group, University of Cambridge
  (`THIRD_PARTY_LICENSES/pu21-LICENSE.txt`).
- **Used by:** the HDR quality numbers of `tools/h3_vae_log_probe.py` (PU21-PSNR).

## ComfyUI-AV-Handles (frame-grid helpers)

- **Source:** [pizurny/ComfyUI-AV-Handles](https://github.com/pizurny/ComfyUI-AV-Handles) `utils/wan_utils.py`, by Adam Pizurny.
- **Licence:** MIT (`THIRD_PARTY_LICENSES/ComfyUI-AV-Handles-LICENSE.txt`, copied from the upstream repository; the
  workspace clone lacked the file its pyproject names).
- **Ported into this pack:** `mmx_utils/wan_ltx_grid.py` (WAN / LTX-2 frame-grid padding), used by the frame-handle
  logic in `mmx_utils/frame_handles.py`.

## ComfyUI_MiniMax_H3_Extender (tail from latent)

- **Source:** [tritant/ComfyUI_MiniMax_H3_Extender](https://github.com/tritant/ComfyUI_MiniMax_H3_Extender).
- **Licence:** Apache-2.0 (`THIRD_PARTY_LICENSES/ComfyUI_MiniMax_H3_Extender-LICENSE.txt`), which may be included in
  this GPL-3.0 pack.
- **Ported into this pack:** `mmx_nodes/tail_from_latent.py` (H3 Tail From Latent). Changed here: the audio length is
  derived from the final, grid-aligned frame count.

## ComfyUi-MiniMax-H3-Image-And-Reference-To-Video (keyframes + references)

- **Source:** [BigStationW/ComfyUi-MiniMax-H3-Image-And-Reference-To-Video](https://github.com/BigStationW/ComfyUi-MiniMax-H3-Image-And-Reference-To-Video).
- **Licence:** **none declared.** The repository has no licence file, and its pyproject names a LICENSE file that
  does not exist (checked 2026-11-11). Without a licence, copying is not granted, so this port is an open question
  for the pack owner (ledger L8.15): ask the author for a licence or permission, or rewrite the node clean-room on
  the stock `comfy_extras.nodes_minimax_h3` helpers.
- **Ported into this pack:** `mmx_nodes/image_and_reference.py` (H3 Image + Reference to Video). Our own additions:
  the arithmetic in `mmx_utils/reference_prep.py` (17k+5 snapping, soundtrack pairing by number, reference-order
  check).

## ComfyUI-Open-H3-Regenerate (Regenerate STD: draft -> 1080p / 2K / 4K)

- **Source:** [rdh9616/ComfyUI-Open-H3-Regenerate](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate) @ `46ff778`
  by rdh9616 (vendored read-only at `third_party/ComfyUI-Open-H3-Regenerate`).
- **Licence:** Apache-2.0, Copyright 2026 rdh9616. Apache-2.0 code may be distributed inside this GPL-3.0 pack
  (permissive -> copyleft). Licence text: `THIRD_PARTY_LICENSES/ComfyUI-Open-H3-Regenerate-LICENSE.txt`; upstream
  NOTICE, kept verbatim as Apache-2.0 section 4(d) requires: `THIRD_PARTY_LICENSES/ComfyUI-Open-H3-Regenerate-NOTICE.txt`.
- **Ported into this pack:** `mmx_utils/open_regen_core.py` (sigma grids, frame maths, key map, curve maths),
  `mmx_nodes/open_regen.py` (nine nodes `MiniMaxH3_OpenRegen*`, category `MiniMax H3/Regenerate STD`).
- **Change notice (Apache-2.0 section 4(b)):** Modified by Code2Collapse, 2026-11: V3 schema, Suite upscaler engine,
  comfy.audio resample, mmap-safe cache. Distributed as part of a GPL-3.0 work. Every ported file says so in its header.
- **Not ported:** `OpenH3VideoToPrompt` / `llm_prompt.py` (an LLM server path with a key read from the Windows
  registry; the Suite's Prompt Writer / Vision cover it). Upstream node ids are not registered as aliases.

## NVIDIA fast H3 VAE decoder (StreamRender-H3)

- **Source:** NVlabs/Sana, branch `sol-engine`, `models/Open-H3-Regenerate-2K/open_h3/fast_vae/decoder.py`, as
  vendored by ComfyUI-Open-H3-Regenerate (`fast_vae_decoder.py`, `fast_vae_lean.py`).
- **Licence:** Apache-2.0, Copyright NVIDIA Corporation (see the upstream NOTICE above).
- **Shipped in this pack:** `mmx_utils/fast_h3_vae/decoder.py` (unchanged code, NVIDIA header lines kept verbatim) and
  `mmx_utils/fast_h3_vae/lean.py` (only its decoder import changed). Code only: the weights
  (`fast_h3_vae_noncausal_24l.safetensors`) are not shipped and keep their own licence.
- **Model weights used by the pipeline are not included.** The refiner LoRA and fast decoder weights (MiniMax H3
  Community License), LightX2V FL2VA Turbo, LMS Sharp (Alissonerdx) and the H3 latent upscaler (LBH-123-AI) keep their
  own licences; the code licence does not cover them.

## ComfyUI-MiniMaxH3-Prompt-Writer (H3 Prompt Writer as a node)

- **Source:** ComfyUI-MiniMaxH3-Prompt-Writer, extension 0.4.8 (vendored read-only at
  `third_party/ComfyUI-MiniMaxH3-Prompt-Writer`), by the "H3 Prompt Writer contributors".
- **Licence:** MIT (its LICENSE; copy in `THIRD_PARTY_LICENSES/ComfyUI-MiniMaxH3-Prompt-Writer-LICENSE.txt`).
  MIT code may be included in this GPL-3.0 work; the MIT notice is kept.
- **Ported into this pack (2026-11-23):** `mmx_utils/h3_writer/` - the mode system wrappers (`system_prompts.py`),
  the reference-tag policy (`references.py`), the official-format audit (`audit.py`), the repair pass
  (`repair.py`), the generate / audit / repair flow (`pipeline.py`), the per-reference binding texts and the final
  grounding contracts (`assembly.py`, `modes.py`), the contact-sheet layout and frame positions (`media.py`), the
  guide revision pins and shared-rule excerpt (`guides.py`), the GGUF entries of its model catalog (`models.json`).
  2027-01-01: the refine request (`assembly.py` `_refine_text`), from its revision 0748cea.
  2027-01-02: Sequence (`sequence.py`, `sequence_check.py`), Music 3 (`music.py`, `studio_texts.py`), the sheet layouts of
  its media composer (`collage.py`), parts of its video editor (`edit_videos.py`).
  Every ported file starts with a `# PORTED FROM:` header. Node: `MiniMaxH3_H3PromptWriter` ("H3 Prompt Writer").
- **Changed here:** a workflow node with IMAGE / VIDEO / IMAGE-sequence / AUDIO sockets instead of a floating window
  and a media session store; three added modes (V2V edit, Replacement, Continuation); a base-mode audit; local
  Hugging Face transformers (any repo id) beside GGUF (in a child process), Ollama, OpenAI-compatible and cloud APIs;
  keys through the Suite's existing `llm_http` rules.
- **Not ported:** the floating window and every other `web/` file, its HTTP routes (the routes in
  `mmx_utils/h3_writer/routes.py` and `studio_routes.py` are our own), the standalone app.
- **Not shipped: the two official MiniMax prompt-writing guides.** They are MiniMax "Documentation" under the MiniMax
  H3 Community License (territory limits, NOTICE and agreement-copy duties). The node reads them from
  `models/LLM/h3_prompt_guides/` or fetches them there at the pinned revision (SHA-256 checked) when the user's run
  may download; otherwise it uses a short format summary written for this pack. Owner decision pending on bundling.

## Code2Collapse's own packs

`# PORTED FROM:` headers that name ComfyUI-WanNodeExperiments or ComfyUI-CustomNodePacks point at the same
owner's packs. That code needs no third-party credit. Shared CNP code is carried as the vendored C2C core (above).

- **Open-H3 Regenerate 2K IC nodes** (`mmx_nodes/open_regen_ic.py`, `mmx_utils/open_regen_ic.py`): ported from
  slmonker/ComfyUI-OpenH3Regenerate2KIC @ a85bd96 (Apache-2.0, author slmonker; `nodes.py`,
  `tools/convert_ic_lora.py`). Follows the NVlabs/Sana `sol-engine` Open-H3-Regenerate-2K-IC work. Modified by
  Code2Collapse, 2026-11: V3 schema, run-time silence option, asset length check, LoRA chain node, appended outputs.
  Distributed as part of a GPL-3.0 work. The silence asset and all weights are not bundled; they stay under the
  MiniMax-H3 Community License. Since 2026-11-25 the same IC recipe (floor fps map, 113-frame minimum, speed -> LMS
  Sharp -> IC LoRA order, up3 / up4 / hf8 grids, Ref2VA target with pinned silence) is also available as options on the
  rdh9616-derived nodes in `mmx_nodes/open_regen.py`, reusing the helpers in `mmx_utils/open_regen_ic.py`.

## ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles (mo-akkakk) - ported 2026-11-26

- **Source:** [mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles](https://github.com/mo-akkakk/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles)
  @ `2dae4c4` (1.7.0), by Mohamed (mo-akkakk).
- **Licence:** MIT (permissive -> GPL-3.0). Text: `THIRD_PARTY_LICENSES/ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles-LICENSE.txt`.
- **Ported:**
  - `h3_windows.py`, `h3_guides.py` and `h3_refs.py`, unchanged apart from a header, in `mmx_nodes/temporal_windows/`.
  - The node classes, with Suite ids `MiniMaxH3_V2VWindows`, `MiniMaxH3_LongGeneration`, `MiniMaxH3_MultiGuide` and
    `MiniMaxH3_ReferenceToVideoHiRes`, Suite category and added tooltips.
  - The two front-end helpers as `web/mmx_tw_*.js`, with the Suite ids and unique extension names.
  - Upstream's test script as `tests/run_temporal_windows_upstream.py`.
- **Not ported:** the 1.4.0 "OLD" node, which upstream keeps only for its own saved workflows.

## ComfyUI-Olm-Open-H3-Regenerate-2K (o-l-l-i) - read only

- Source-available under a custom licence that forbids redistribution (only its `upscaler.py` is MIT).
- No code from it is in this pack. It was read for comparison only.

## Zero-offset references (ideas, no code copied, 2026-11-23)

- **ComfyUI-Viggle-Remake** (Apache-2.0): padding the soundtrack to whole 800-sample latent frames before the audio
  VAE so core's centre crop cannot shift it (`docs/PLAN_h3_zero_offset.md`, Z5). Re-implemented in
  `mmx_utils/h3_geometry.py::pad_waveform_to_audio_hop`.
- **ComfyUI-MiniMaxH3-TemporalWindow-SpatialTiles** by mo-akkakk (MIT): its `carry_mode = "prefix"` was compared with
  H3 Continuation's tail pinning; same mechanism, nothing ported.
- **NKD Basic Tools** (`nkd_frequency.py`, MIT): Detail Reinject's combine was corrected to its split / combine
  semantics (low band of one image + high band of the other).

## ComfyUI-Viggle-Remake (Viggle Remake reference nodes) - ported 2026-11-23

- **Source:** the reference ComfyUI nodes for Viggle Remake (two rank-256 LoRAs on MiniMax H3), local copy
  `third_party/ComfyUI-Viggle-Remake/nodes.py` (no git metadata in that copy; upstream URL not recorded there).
- **Licence:** Apache-2.0 (SPDX header of `nodes.py`; the copy ships no licence file, so
  `THIRD_PARTY_LICENSES/ComfyUI-Viggle-Remake-LICENSE.txt` carries the standard text). Apache-2.0 -> GPL-3.0.
- **Ported:** `mmx_utils/remake.py` (stamps, canvas, pins, audio padding, prefix rows, keyframe release) and
  `mmx_nodes/remake.py` as H3 Remake Conditioning (Viggle), H3 Remake Keyframe Until, H3 Remake Noise and H3 Remake
  Prefix. Behaviour unchanged (tests compare every conditioning tensor with the reference nodes on stand-in models);
  V3 nodes, errors in words instead of asserts, a `report` output added.
- **Original (GPL-3.0):** H3 Remake Replace, the anchor -> plate window adapter (docs/PLAN_h3_replacement_quality.md).
- The Remake LoRA weights are not shipped and fall under the MiniMax H3 Community License (Viggle's derivative).

## ComfyUI-KJNodes ("text with empty image" H3 conditioning)

- **Source:** [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) by kijai, `nodes/minimax_nodes.py`
  (`MiniMaxH3PromptWeight`, mode "text with empty image"), commit a3e7a0e
- **Licence:** GPL-3.0 (same as this pack)
- **Ported into this pack (L9.470, experimental):** `mmx_utils/empty_image_cond.py`, used by the opt-in
  `empty_image_conditioning` input of H3 Text to Image Prepare (default off). The per-token prompt weights were not ported.

## ComfyUI-AusBoss (idea: colour drift learned from the pixels an edit kept)

- **Source:** [ComfyUI-AusBoss](https://github.com/ausboss/ComfyUI-AusBoss) by ausboss, `nodes/_color_helpers.py`
  (`_kept_fit`), commit 234bc7b
- **Licence:** MIT, Copyright (c) 2026 ausboss
- **Used in this pack (L9.512):** the idea only, in `mmx_utils/seam_lock.py` (the colour lock of H3 Subject Uncrop). The
  fit, time handling, edge membrane and edge clean-up are original code.

## ComfyUI-H3HDR-Test (HDR round-trip maths)

- **Source:** ComfyUI-H3HDR-Test `hdr_math.py` (Code2Collapse, same author as this pack; a private test pack with no
  licence file), ported on the owner's order (A29, 2026-11-16).
- **Licence:** the owner's own code, published here under this pack's GPL-3.0.
- **Ported into this pack:** `mmx_utils/hdr_math.py` (the part below its "ported" banner is unchanged).

## ComfyUI-AusBoss and ComfyUI-Pixaroma (shared C2C UI kit, `web/c2c_ui/`)

- **Source:** [ComfyUI-AusBoss](https://github.com/ausboss/ComfyUI-AusBoss) by ausboss (`js/shared/`) and
  [ComfyUI-Pixaroma](https://github.com/pixaroma/ComfyUI-Pixaroma) by pixaroma (`js/shared/nodes2.mjs`).
- **Licence:** MIT, Copyright (c) 2026 ausboss (`web/c2c_ui/LICENSE-AUSBOSS.txt`); MIT, pixaroma
  (`web/c2c_ui/LICENSE-PIXAROMA.txt`). Both texts are shipped beside the files.
- **Used in this pack:** AusBoss: `web/c2c_ui/widget_card_core.js`, `widget_card.js`, `scrub_input.js`, `help_card.js`,
  `brush_core.js` (widget cards, scrub inputs, help badges, brush helpers). Pixaroma: `web/c2c_ui/nodes2.js` (Nodes 2.0
  renderer detection / resize helpers). `web/c2c_ui/` is synced from ComfyUI-CustomNodePacks.
