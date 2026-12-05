# GPU validation checklist (MiniMax H3 Suite)

Ledger L8.13. This kit lists every open GPU-only claim for the Suite (status DONE-UNVERIFIED or NEEDS_OWNER in
`docs/C2C_LEDGER.json`, workspace root, on 2026-12-05). Each claim has a workflow, the numbers to read and a pass
range. The owner runs it on a GPU box with the real H3 weights and sends back one JSON file (section 4).

Nothing here has run on a GPU. Each pass range is a **proposed acceptance rule** relative to the same-seed baseline.
None is a measured expectation. Adjust the thresholds once the first baseline exists.

Node ids were checked on 2026-12-05 against the Suite's `node_id=` declarations (`mmx_nodes/`) and core ComfyUI
0.46.3 (`D:/PROJECT/_c2c_testbed/ComfyUI-0463`: `nodes.py`, `comfy_extras/`).

## 1. Common setup

- Core ComfyUI >= 0.46.3 (record `comfyui_version` in the results). Suite at the commit you pulled (record the SHA).
- Weights, as named in `workflows/character_replacement/*.json`: `minimax/minimax_h3_ref2va_bf16.safetensors` (UNET),
  `qwen3vl_32b_minimax_h3_bf16.safetensors` (CLIP type `minimax`), `MiniMax/minimax_h3_video_vae_fp16.safetensors`,
  `MiniMax/minimax_h3_audio_vae_fp32.safetensors`. Rename the file fields in the JSON files if yours differ.
- Fixed for every A/B: seed 123, 1344x768, 124 frames, 20 steps, `res_multistep`, `simple`, `MiniMaxH3SigmaShift` 12 / 3.
  Change exactly one factor per run. For turbo checkpoints use the turbo step count on **both** arms.
- Accelerators off (no Block Cache, First Block Cache, Spectrum, EasyCache), unless the claim tests them.

### Example API prompts (`docs/gpu_validation/`)

These are API-format prompts for `POST /prompt` (`{"prompt": <file contents>}`) or a script. They are not UI
workflows. Validation: each file loads with `json`, every `class_type` exists in the Suite or in core 0.46.3, and every
link points to a node in the same file. They have **not been executed** (no H3 weights on the testbed).

| File | Arm | Extra node |
|---|---|---|
| `baseline_t2va.api.json` | baseline (cfg 1, `BasicGuider`) | none |
| `negpip.api.json` | C1 NegPiP | `MiniMaxH3_NegPiP` (model + conditioning) |
| `tst_attention.api.json` | C2 TST | `MiniMaxH3_TSTAttention` tau 0.2 |
| `slg.api.json` | C3 SLG | core `SkipLayerGuidanceDiT` double 7,8,9 |
| `scheduled_lora.api.json` | C6 scheduled LoRA | `MiniMaxH3_HybridHDR` mode `scheduled (experimental)` |

Every file ends in `VAEDecode` -> `MiniMaxH3_ColorQC` -> core `SaveText` (format `json`). This writes
`output/gpu_validation/<arm>_metrics_*.json`, the `metrics_json` that section 3 reads. The audio goes through
`VAEDecodeAudio` -> `CreateVideo` -> `SaveVideo`. `SaveVideo.format` is a DynamicCombo in 0.46.3. If `/prompt` rejects
`"format": "auto"`, open the file in the UI once and re-export it in API format.

## 2. Metrics (from `MiniMaxH3_ColorQC` -> `metrics_json`)

Top level (`mmx_utils/color_qc.py` `ColorQCMetrics`): `colourfulness`, `colourfulness_band`, `luma_p1`, `luma_p50`,
`luma_p99`, `clipped_fraction`, `headroom`, `dynamic_range_stops`, `texture_energy`, `temporal_flicker`,
`oklab_mean_dist`, `oklab_std_dist` (these two only with `reference` wired).
Under `extra`: `colourfulness_slope_per_frame`, `oklab_drift_mean`, `oklab_drift_max`, `oklab_drift_max_at_frame`,
`banding_edges_per_10k_px`, and, with a reference, `delta_e_ok_mean`, `delta_e_ok_max`, `delta_e_ok_max_at_frame`.

Default pass rules (B = same-seed baseline, X = arm). Each claim below lists only the rules that apply to it.

| Rule | Condition |
|---|---|
| R-flicker | X.temporal_flicker <= 1.10 x B.temporal_flicker |
| R-drift | X.extra.oklab_drift_max <= B.extra.oklab_drift_max + 0.005 |
| R-colour | abs(X.colourfulness - B.colourfulness) <= 0.10 x B.colourfulness, and the `colourfulness_band` is unchanged |
| R-clip | X.clipped_fraction <= B.clipped_fraction + 0.002 |
| R-band | X.extra.banding_edges_per_10k_px <= B.extra.banding_edges_per_10k_px + 0.5 |
| R-texture | X.texture_energy >= 0.95 x B.texture_energy |
| R-deltaE | (reference wired) X.extra.delta_e_ok_mean < B.extra.delta_e_ok_mean |
| R-eye | blind side-by-side: the claimed improvement is visible, with no new artefact (owner's verdict, write it in `notes`) |

The audio arms also wire `MiniMaxH3_AudioQualityGate` (reference = the baseline audio, generated = the arm's audio).
R-audio: `passed` is true.

## 3. Claims

Count: **18 claims** (C1-C18). The "Runnable now" column tells which ones need code that is not built yet.

### C1 - NegPiP on H3 (L8.10 A2 / L7.14 #3; also L8.26 compatibility)
Built, never GPU A/B'd. Workflow: `baseline_t2va` vs `negpip` (terms `blurry, plastic skin, extra fingers`, strength
1.0, standalone). Add a third arm at strength 2.0. Pass: R-eye (the negative terms visibly reduced), R-flicker, R-colour,
R-texture. Fail signature: a global washed-out or desaturated look (`colourfulness_band` drops).

### C2 - TST attention (L8.50)
Workflow: `baseline_t2va` (= tau 0) vs `tst_attention` at tau 0.2, then at tau 0.3 (edit `inputs.tau`). Also copy the
node's `report` summary line for each run. Pass: R-eye, R-texture, R-flicker, R-drift. Ship the default only if tau 0.2
or 0.3 passes all four.

### C3 - SLG on H3 turbo cfg 1 (L8.67)
Turbo checkpoint, cfg 1. Workflow: `baseline_t2va` vs `slg` (core `SkipLayerGuidanceDiT`, double_layers `7, 8, 9`,
single_layers empty, scale 3.0, 0.01-0.15). Second arm: scale 1.5. Pass: R-eye (structure or hands improved),
R-flicker, R-clip, R-colour. Conflict check (the second half of L8.67): run once with the Suite Block Cache on block 8.
Record whether `MiniMaxH3_AcceleratorConflict` warns. Its conflict table has no SLG row yet, so silence there is the
known gap, not a pass.

### C4 - Per-modality audio/video guidance (L8.66) - NOT RUNNABLE
No node exists yet (the item is TODO). Now: run `baseline_t2va` at cfg 1 and once with `CFGGuider` cfg 3.0 (negative =
an empty `CLIPTextEncode`) and keep both. These two give the video and audio baselines for the later per-modality arms.
Pass rule for the future node: R-audio + R-flicker + R-eye on the lip sync.

### C5 - Qwen3-VL layer mix (L8.68) - NOT RUNNABLE
No node or experiment code exists. The text encoder is truncated at layer 50. Now: only the baseline metrics are needed
(reuse C1's baseline). Future arms: blend a in {0.1, 0.2}, RMS-matched. Pass: R-eye prompt adherence, R-colour, R-texture.

### C6 - Scheduled LoRA strength (L9.210)
LoRA: `h3_hybrid_hdr.safetensors` (from `MiniMaxH3_HybridExtract`, see `workflows/h3_hybrid_hdr_ab.json`). Arms:
`MiniMaxH3_HybridHDR` mode `constant merge`, strength 1.0 (A). `scheduled_lora` with 1.0 -> 0.0 linear (B). Strength 0 (C).
Pass: C has the same metrics as the base model (|delta| < 1e-3 on every top-level number; zero = base). B lies between
A and C on `dynamic_range_stops` and `headroom`. R-flicker on B.

### C7 - Identity Fusion Controller (L8.26)
Workflow: the T0-T5 matrix in `docs/character_replacement.md` (section "A/B"). Score it with
`tools/h3_replace_bench.py run --manifest bench.json` (ComfyUI's Python). Pass: T5 beats the best of T0-T4 on the bench
identity score inside the mask, with no rise in leakage outside it. Also R-flicker on the ColorQC of the T5 output.

### C8 - Six character-replacement workflows (L8.20, L8.21, L8.30, L9.352)
Workflows: `workflows/character_replacement/1_...json` to `6_...json`, unchanged. Score each with
`h3_replace_bench.py score --plate --output --mask [--reference] --json <id>.json`. Pass: the bench `identity`
`cosine_mean` is at least the T0 value. ColorQC with the plate as `reference` gives `delta_e_ok_mean` near 0 for
`exact outside mask` (ColorQC measures the whole frame, so judge it against the mask area). R-eye on head size,
position, identity and expression. The bench has no head-size metric.
L8.30 (the unified node) is built only after these pass.

### C9 - Masked replacement and scene preservation (L8.28)
Workflow: `workflows/tasks/04_masked_character_replacement.json` and `06_masked_edit_exact_composite.json`. Wire the
plate into ColorQC's `reference` input. Pass: R-deltaE outside the mask (expect a near-zero `delta_e_ok_mean` for
`exact outside mask`), R-flicker, R-eye on the soft edges.

### C10 - H3 video VAE colour / red drift / softness / seams (L8.17)
Workflow: core `LoadVideo` -> `GetVideoComponents` -> `VAEEncode` (H3 video VAE) -> `VAEDecode`, with
`MiniMaxH3_ColorQC` (reference = source frames). Then repeat with `MiniMaxH3_TiledVAEDecodeStream` and with
`MiniMaxH3_LatentColorAnchor`. Pass: `delta_e_ok_mean` <= 2.0 on the plain round trip (proposed). The anchor arm
satisfies R-deltaE against the plain round trip. `oklab_drift_max` shows no upward trend. The tiled arm has no visible seams (R-eye).

### C11 - H3 VAE log-code probe (L9.207, L9.195 step 1)
Command, not a workflow: `python tools/h3_vae_log_probe.py --input <shot> --vae <h3 video vae> --comfy <ComfyUI dir>
--out probe_<shot>.json`, on 3-5 real HDR shots. Pass: the report gives one verdict per code space. Attach the JSON files.

### C12 - HDR Track A (L9.183)
Workflow: `workflows/h3_hdr_trackA_ltx_to_logc3_dpx16.json` (needs the gated LTX-2.5 HDR IC-LoRA). Pass:
`tools/h3_hdr_qc.py` on the output shows negative-light footroom > 0 and the expected LogC3 range. R-eye in a viewer.

### C13 - HDR Track C IC-LoRA inference (L9.184)
Workflow: `workflows/h3_hdr_trackC_ic_lora.json` after training (L9.209). Pass: as C12, plus R-flicker.

### C14 - All-aspect latent upscale (L9.236)
Workflow: `MiniMaxH3_LatentUpscaleModel` at aspect 16:9, 9:16, 1:1 and 2.39:1 (fit `pad`), on a trained upscale
checkpoint. Pass: output size = planner size, no stretch (circles stay circles, R-eye). The pad region matches `pad_fill`.

### C15 - Remake replace (L8.54)
Workflows: `workflows/replace/remake_character_replace.json`, `remake_head_face_replace.json`,
`remake_item_replace.json` (`MiniMaxH3_RemakeReplace`). Pass: as C8.

### C16 - Offset experiment pack (L8.40, L9.435 G1-G6)
Workflows: the 8 single-factor variants listed in the L8.40 note, and the G1-G6 plan in
`docs/research/h3tw_zero_offset_plan_2026-12-03.md` (workspace root). Pass: zero visible plate offset (R-eye on a difference overlay) and
ColorQC R-deltaE outside the mask. Answer the L9.435 questions (base checkpoint, turbo, Cache pack) in `notes`.

### C17 - Multi-GPU tile parallel, sharding, benchmark (L9.215, L9.216, L9.217) - needs >= 2 GPUs
Use the CNP benchmark harness (CNP 8b886be). Pass: parallel == serial within 1e-3 max abs. Record per-GPU VRAM,
step time and scaling efficiency.

### C18 - 2K/4K chain matrix (L7.77)
H3 decode at 2560x1440 and 3840x2160: tiled, batched, both, neither. Record peak RAM, peak VRAM and time. Pass:
exactness against the untiled run (max abs <= 1/255) wherever the untiled run fits.

## 4. How to run and report

1. Pull the Suite. Copy `docs/gpu_validation/*.json` and fix the weight file names.
2. Run each arm: `POST /prompt` (or load in the UI). Keep seed 123. After each run, collect
   `output/gpu_validation/*_metrics_*.json` and the videos.
3. Fill one results file per session (template below) and send it back, with the videos of failed or doubtful arms.
   The agent then sets each ledger item DONE (with the results file as evidence) or files a fix.

```json
{
  "kit": "MiniMaxSuite docs/GPU_VALIDATION_CHECKLIST.md",
  "suite_sha": "",
  "comfyui_version": "",
  "frontend_version": "",
  "gpu": "", "vram_gb": 0, "driver": "", "torch": "",
  "weights": {"unet": "", "clip": "", "video_vae": "", "audio_vae": "", "turbo": false},
  "runs": [
    {
      "claim": "C1",
      "ledger": "L8.10",
      "arm": "negpip strength 1.0",
      "baseline_arm": "baseline_t2va",
      "seed": 123, "steps": 20, "cfg": 1.0, "width": 1344, "height": 768, "frames": 124,
      "seconds": 0.0, "peak_vram_gb": 0.0,
      "metrics_json_path": "output/gpu_validation/negpip_metrics_00001_.json",
      "metrics": {"temporal_flicker": null, "colourfulness": null, "colourfulness_band": "", "texture_energy": null,
                  "clipped_fraction": null, "oklab_drift_max": null, "delta_e_ok_mean": null,
                  "banding_edges_per_10k_px": null},
      "audio_gate_passed": null,
      "rules": {"R-flicker": null, "R-colour": null, "R-texture": null, "R-eye": null},
      "verdict": "PASS | FAIL | UNCLEAR",
      "notes": ""
    }
  ]
}
```

Rules: `null` = not measured; never type in an estimate. One run object per arm, including the baselines.
