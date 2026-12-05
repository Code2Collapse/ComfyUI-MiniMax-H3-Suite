# MiniMax H3 parity matrix (L8.09, ORDERS A16 / phase 8d)

Date: 2026-12-05. Suite commit at time of writing: e29a8cd (branch c2c/total-2026-10-05).
Legend for the **Source** column:
- `V-core` = verified by reading the installed core at `D:/PROJECT/_c2c_testbed/ComfyUI-0463` (`comfyui_version.py` = 0.46.3), file named in the row.
- `V-gh` = verified on GitHub with `gh search repos` / `gh api repos/<r>/license` on 2026-12-05 (licence = GitHub SPDX field).
- `V-src` = verified by reading this repo's source (`mmx_nodes/`, `mmx_utils/`).
- `NOT VERIFIED` = stated from a description only; nothing was run. No row in this file was executed: it is a static parity map (no testbed server was started).

## 1. Native core H3 nodes (local model) vs Suite

| # | Core node_id (display) | Core file | Suite counterpart / relation | Source |
|---|---|---|---|---|
| C1 | EmptyMiniMaxH3LatentAV (Empty MiniMax H3 AV Latent) | comfy_extras/nodes_minimax_h3.py:110 | Used as-is; Suite adds SourceAVLatent, PackAV/SplitAV/MergeAV, AVBridge | V-core, V-src |
| C2 | MiniMaxH3ImageToVideo | nodes_minimax_h3.py:132 | ImageAndReferenceToVideo combines I2V + reference | V-core, V-src |
| C3 | MiniMaxH3AddGuide | nodes_minimax_h3.py:182 | Called directly by director/ng adapters (scene_guides.py) and temporal_windows; MultiGuide, HardKeyframes extend it | V-core, V-src |
| C4 | MiniMaxH3ReferenceToVideo | nodes_minimax_h3.py:259 | TaggedReferenceToVideo, ReferenceBank, ImageAndReferenceToVideo | V-core, V-src |
| C5 | MiniMaxH3SigmaShift (ModelSamplingMiniMaxH3) | nodes_minimax_h3.py:383 | SigmaShiftLocked (P1), SigmaPresets, LegalScheduler (P3) | V-core, V-src |
| C6 | MiniMaxH3FunControlNetApply | nodes_minimax_h3.py:595 | Called by NGControlVideo / adapters/control.py; MaskAwareControlNet, ControlHints feed it; split_upscale handles its block patches | V-core, V-src |
| C7 | MiniMaxH3LatentUpscaleWithModel | nodes_minimax_h3.py:640 | **Overlap**: Suite MiniMaxH3_LatentUpscaleModel + OpenRegenUpscale | V-core, V-src |
| C8 | MiniMaxH3ImageConditioning | nodes_minimax_h3.py:711 | **Interop verified (L8.59)**: TextToImagePrepare / ImageToImagePrepare / ReferenceEditPrepare outputs (image_prompt -> prompt, fitted_source -> image_1, same width/height, same VAE) feed this core node unchanged; core `minimax_refs` blocks use the same keys as the Suite REF2VA path; no Suite change needed. Not merged: core latent is a plain 1-frame tensor, Suite h3_latent is the AV NestedTensor packet | V-core, V-test (local tests/test_image_studio_core_interop.py, CPU fakes, 12 passed; docs/evidence/L8.59/interop.log) |
| C9 | PH3ImageConditioning (p-h3-image Conditioning) | nodes_minimax_h3.py:749 | **Interop verified (L8.59)**: same Prepare outputs feed it (AV NestedTensor latent, same layout as Suite h3_latent); no Suite wrapper (p-h3-image is a separate checkpoint, needs ModelSamplingMiniMaxH3 1.0/1.0) | V-core, V-test (as C8) |
| C10 | MiniMaxMusic3TextEncode | comfy_extras/nodes_minimax_music.py:10 | **Gap**: no Suite Music3 support (out of H3 video scope) | V-core |
| C11 | EmptyMiniMaxMusic3LatentAudio | nodes_minimax_music.py:44 | **Gap**: as C10 | V-core |
| C12 | CLIPLoader type `minimax` (H3 Qwen3-VL / Music3) | nodes.py:1021 | Used as-is; TextEncoderUnload frees it | V-core |
| C13 | TAE preview `taeh3` | nodes.py:777 | Used as-is (latent preview) | V-core |

## 2. Core MiniMax API (paid cloud) nodes vs Suite

All in `comfy_api_nodes/nodes_minimax.py` (V-core). The Suite never calls paid APIs (A17 cost gate); local equivalents listed.

| # | Core node_id | Line | Suite local counterpart | Source |
|---|---|---|---|---|
| A1 | MinimaxTextToVideoNode | 135 | — (local T2V = core sampler graph) | V-core |
| A2 | MinimaxImageToVideoNode | 197 | C2 + director | V-core |
| A3 | MinimaxSubjectToVideoNode | 264 | TaggedReferenceToVideo, SubjectMemory | V-core, V-src |
| A4 | MinimaxHailuoVideoNode (Hailuo 02) | 328 | — | V-core |
| A5 | MinimaxHailuo03TextToVideoNode | 654 | — | V-core |
| A6 | MinimaxHailuo03FirstLastFrameNode | 754 | HardKeyframes / AddGuide at last frame | V-core, V-src |
| A7 | MinimaxHailuo03ReferenceNode | 988 | C4 | V-core |
| A8 | MinimaxHailuo03ContextIRNode (prompt enhancer) | 1255 | EnhancePrompt, PromptWriter, H3PromptWriter, Promptor | V-core, V-src |
| A9 | MinimaxHailuo03RegenerateNode (to 2K) | 1542 | OpenRegen family (local regen/upscale) | V-core, V-src |
| A10 | MinimaxHailuo03MaxRecastNode | 1861 | Remake*, MaskedReplace, RegionEdit | V-core, V-src |
| A11 | MinimaxHailuo03MaxExtendVideoNode | 2021 | MotionContext*, ContinuationNext/Commit, LongGeneration | V-core, V-src |
| A12 | MinimaxHailuo03MaxReframeVideoNode | 2110 | **Gap**: no local reframe/outpaint-to-aspect node | V-core, V-src |
| A13 | MinimaxHailuo03MaxInsertVideoNode | 2192 | MaskedReplace / RegionEdit (partial) | V-core, V-src |
| A14 | MinimaxHailuo03MaxLipSyncNode | 2391 | NativeAudioLock, ReferenceAudio (partial; no dedicated lipsync) | V-core, V-src |
| A15 | MinimaxHailuo03MaxCameraControlNode | 2485 | **Gap**: no camera-control node | V-core, V-src |
| A16 | MinimaxH3ImageNode | 2658 | image_studio (local) | V-core, V-src |

## 3. Community H3 packs (GitHub, 2026-12-05)

Stars/updated as returned by `gh search repos`. Licence = GitHub SPDX field; NOASSERTION = custom/unrecognised LICENSE file, text not read (NOT VERIFIED).
Suite licence is GPL-3.0: code may come IN from MIT/Apache/GPL-3.0; AGPL/NOASSERTION/none need owner review before any port.

| # | Repo | Licence | Stars | Feature | Suite counterpart | Port to Suite? | Source |
|---|---|---|---|---|---|---|---|
| G1 | AIMixer/ComfyUI_MiniMaxH3_Director | Apache-2.0 | 3000 | multi-segment director | Director, NGDirector, DirectorChain | allowed | V-gh |
| G2 | huangserva/ComfyUI_MiniMaxH3_Director | Apache-2.0 | 1636 | director workflow | as G1 | allowed | V-gh |
| G3 | NikoDemon80/ComfyUI-H3-Motion-Context | GPL-3.0 | 1474 | clip chaining, motion + audio continue | MotionContext* (A16 rebuild) | allowed | V-gh |
| G4 | T8mars/comfyui-minimax-h3-audio-T8 | NOASSERTION | 1312 | audio, sol attention, TRT VAE | NativeAudioLock, AudioQualityGate | owner review | V-gh (licence text NOT VERIFIED) |
| G5 | nkxx188/ComfyUI-MiniMaxH3-Easy | MIT | 944 | compact T2V/I2V/FLF workflow | FamilyPresets, workflows/ | allowed | V-gh |
| G6 | LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler | MIT | 880 | neural 24-ch latent upscaler (skip VAE) | LatentUpscaleModel, C7 | allowed | V-gh |
| G7 | Songssx/ComfyUI-MiniMaxH3-TimelineDirector | GPL-3.0 | 803 | reference-media timeline | NGDirectorStudio, TimelineMapper | allowed | V-gh |
| G8 | pixelaigc/ComfyUI-MiniMax-H3-Workflow | none | 761 | workflow JSON only | workflows/ | no (no licence) | V-gh |
| G9 | xmarre/ComfyUI-Spectrum-MiniMax-H3 | GPL-3.0 | 731 | Spectrum acceleration | SpectrumApply (already ported, `# PORTED FROM` header) | done | V-gh, V-src |
| G10 | Luisacaotica/ComfyUI-MiniMaxH3Mod | MIT | 655 | no-training RefMod reference adapters | ReferenceBank, IdentityFusion | allowed | V-gh |
| G11 | Larryvrh/ComfyUI-MiniMax-H3-Turbo | Apache-2.0 | 639 | turbo | TurboLoRA, TurboSampler | allowed | V-gh (feature NOT VERIFIED: no description) |
| G12 | T8mars/comfyui-minimax-h3-prompt-enhancer-T8 | NOASSERTION | 433 | prompt enhancer, local Qwen | PromptWriter, EnhancePrompt | owner review | V-gh (licence text NOT VERIFIED) |
| G13 | tritant/ComfyUI_MiniMax_H3_Extender | Apache-2.0 | 395 | chains clips with motion context | MotionContextChain | allowed | V-gh |
| G14 | LeonQ8/ComfyUI-ALLinONE-MinimaxH3 | GPL-3.0 | 376 | all-in-one T2V/T2I/I2V/R2V/mask/audio | DirectorAllInOne | allowed | V-gh |
| G15 | seesee75-commits/ComfyUI-MiniMaxH3-Director | GPL-3.0 | 371 | timeline editor, FLF | NGDirectorStudio | allowed | V-gh |
| G16 | ethanfel/ComfyUI-MiniMax-H3-Guide | GPL-3.0 | 366 | guided prompt prep | PromptComposer | allowed | V-gh |
| G17 | matlowai/ComfyUI-MAINodes | NOASSERTION | 267 | contact-sheet diffusion, colour carry, drift, extend | DriftQC, LatentColorAnchor | owner review | V-gh (licence text NOT VERIFIED) |
| G18 | T8mars/comfyui-minimax-h3-blockcache-T8 | Apache-2.0 | 148 | block cache | BlockCacheT8 (P9, Apache port) | done | V-gh, V-src |
| G19 | duckyshell/ComfyUI-MiniMaxH3-FirstBlockCache | MIT | 115 | first-block cache | FirstBlockCache | done (own impl) | V-gh, V-src |
| G20 | qiukaihui/comfyui-auto-drama | MIT | 83 | short-drama pipeline | ShotPlanner, ScriptSplit | allowed | V-gh |
| G21 | r34vtraining/Longshot_Studio | none | 61 | studio UI | NGDirectorStudio | no (no licence) | V-gh |
| G22 | rwashy/H3-V100 | GPL-3.0 | 39 | SM70 inference optimisations | — (hardware-specific) | allowed | V-gh |
| G23 | hako-mikan/comfyui-minimax-h3-negpip | AGPL-3.0 | 21 | NegPiP | NegPiP (own impl, cites the method; no code port) | **no** (AGPL -> GPL not allowed) | V-gh, V-src |
| G24 | luqidaxia/dgxspark_comfyui_minimax_h3 | MIT | 20 | DGX Spark setup | — | n/a | V-gh |
| G25 | BiggerFishy/comfyui-minimax-h3-studio | none | 17 | inpaint / character replacement workflow | MaskedReplace, character_swap | no (no licence) | V-gh |
| G26 | alisson-anjos/TARA-H3 | GPL-3.0 | 1 | temporally aligned reference attention | TSTAttention (different method) | allowed | V-gh |

Search queries used: "comfyui minimax h3", "comfyui-minimax", "minimax h3 comfyui nodes" ("comfyui hailuo" returned 0). Packs not surfaced by these queries are not covered.

## 4. P11 accelerator conflict rules (current, V-src `mmx_utils/sampling_guard.py`)

| Stack A | Stack B | Rule now |
|---|---|---|
| Spectrum binding (`spectrum_h3_binding`) | Block Cache T8 | error |
| EasyCache | Block Cache T8 | error |
| EasyCache | LazyCache | error |
| First-Block Cache (`minimax_h3_first_block_cache`) | EasyCache / LazyCache / Spectrum | error |
| duplicate dit patches | — | error |
| community FBC (G19), community Spectrum (G9 original), T8 block cache (G18 original), T8 sol attention (G4), torch.compile / SageAttention | any cache | **no rule** (their option keys NOT VERIFIED) -> gap L8 item |

## 5. Counts

- Core local H3/Music3 rows: 13 (11 node classes + loader type + TAE). Core API rows: 16. Community rows: 26. P11 rule rows: 6.
- Suite registered node_ids (grep `node_id="` outside tests/): 256.
- Gaps filed as ledger items: see section 6.

## 6. Gaps filed (not implemented here)

L8.59 C8/C9 image-conditioning interop; L8.60 C7/G6 latent-upscaler dedupe+benchmark; L8.61 A12 reframe; L8.62 A15 camera control; L8.63 P11 third-party stack rules; L8.64 NOASSERTION licence review (G4/G12/G17).
