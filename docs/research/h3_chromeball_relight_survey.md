# H3 relight driven by a chrome / grey ball — survey (L8.49, ORDERS s11.6)

Status: RESEARCH ONLY. No code. Nothing here was run on H3; every "feasibility" line is an assessment, NOT VERIFIED.
Date: 2026-12-05. Licence of this repo: GPL-3.0 (permissive code may flow in; copyleft never flows out).

## 1. Problem statement

Owner ask (ORDERS s11.6): a MiniMax-Suite relight "driven by the chromeball at the latent / conditioning level".
Two sub-problems:

1. **Probe -> lighting representation.** Get an HDR environment map (or a compact SH/dir-light description) from either
   (a) a real chrome + grey ball captured on set, or (b) a chrome ball *hallucinated* into the plate (DiffusionLight).
2. **Lighting representation -> H3 conditioning.** Make the H3 video DiT render the plate under that light without
   destroying identity / geometry / temporal coherence.

Step 1 is mostly classical image processing (CPU-verifiable). Step 2 is where every published method needs either a
fine-tuned relighting model or a training-free fusion scheme; none targets H3.

## 2. Verified sources

Verification = fetched on 2026-12-05 (arXiv via export.arxiv.org abs `citation_title`; GitHub via `gh api repos/...`
licence field; HF via `huggingface.co/api/models`). "Licence" = what the API reported, not a legal reading.

### 2.1 Light-probe / environment-map estimation

| Ref | Title (as fetched) | Code | Licence (as found) |
|---|---|---|---|
| arXiv 2312.09168 | DiffusionLight: Light Probes for Free by Painting a Chrome Ball | github DiffusionLight/DiffusionLight; HF DiffusionLight/DiffusionLight | MIT (GH), mit (HF card) |
| arXiv 2507.01305 | DiffusionLight-Turbo: Accelerated Light Probes for Free via Single-Pass Chrome Ball Inpainting | github DiffusionLight/DiffusionLight-Turbo | MIT |
| arXiv 2207.14811 | StyleLight: HDR Panorama Generation for Lighting Estimation and Editing | github Wanggcong/StyleLight | MIT |

Notes: DiffusionLight inpaints a chrome ball with an SDXL inpaint model + LoRA, does multi-exposure ball generation
and fuses to HDR, then unwraps the ball to an equirect map. The unwrap + exposure-bracket merge are pure geometry /
arithmetic (CPU). Turbo replaces the iterative median-of-samples with a single-pass LoRA ("Exposure LoRA" + "Turbo
LoRA"). Model weights depend on the SDXL base licence (not re-checked here: owner decision if weights are bundled).

### 2.2 Image relighting (diffusion)

| Ref | Title (as fetched) | Code | Licence |
|---|---|---|---|
| (paper, ICLR 2025) IC-Light | arXiv id **UNVERIFIED** (not fetched) | github lllyasviel/IC-Light; HF lllyasviel/ic-light | Apache-2.0 (GH); HF card licence: none reported |
| — | ComfyUI ports | github kijai/ComfyUI-IC-Light, huchenlei/ComfyUI-IC-Light-Native | Apache-2.0, Apache-2.0 |
| arXiv 2406.07520 | Neural Gaffer: Relighting Any Object via Diffusion | github Haian-Jin/Neural_Gaffer | MIT |
| arXiv 2402.11929 | DiLightNet: Fine-grained Lighting Control for Diffusion-based Image Generation | github iamNCJ/DiLightNet | MIT |
| arXiv 2505.09608 | LightLab: Controlling Light Sources in Images with Diffusion Models | none found/checked | — |

Neural Gaffer is the closest image-level analogue of the ask: it conditions a diffusion model on an **HDR environment
map** (LDR + log-normalised HDR rotated into camera space) concatenated in latent space. DiLightNet conditions on
"radiance hints" (renders of a proxy shape under the target light with several BRDFs) — i.e. a rendered grey/chrome
ball is literally a radiance hint.

### 2.3 Video relighting

| Ref | Title (as fetched) | Code | Licence |
|---|---|---|---|
| arXiv 2502.08590 | Light-A-Video: Training-free Video Relighting via Progressive Light Fusion | github bcmi/Light-A-Video | Apache-2.0 |
| arXiv 2501.16330 | RelightVid: Temporal-Consistent Diffusion Model for Video Relighting | github Aleafy/RelightVid | **no licence reported** (all rights reserved by default) |
| arXiv 2506.18904 | TC-Light: Temporally Coherent Generative Rendering for Realistic World Transfer | github Linketic/TC-Light | Apache-2.0 |
| arXiv 2501.18590 | DiffusionRenderer: Neural Inverse and Forward Rendering with Video Diffusion Models | github nv-tlabs/diffusion-renderer; github nv-tlabs/cosmos-transfer1-diffusion-renderer (the `cosmos1-diffusion-renderer` URL redirects here) | NOASSERTION (custom, not read); Apache-2.0 |
| arXiv 2506.15673 | UniRelight: Learning Joint Decomposition and Synthesis for Video Relighting | none checked | — |
| HF nvidia/Cosmos-1.0-Diffusion-7B-Video2World | (base model used by the Cosmos renderer) | — | "other" (NVIDIA Open Model Licence family; not read) |

Key mechanisms:
- **Light-A-Video** (training-free): per-frame IC-Light relight -> "Consistent Light Attention" in the image model ->
  "Progressive Light Fusion": during the video model's denoising the predicted x0 is blended toward the relit
  appearance with a weight that decays over steps. This is *exactly* a latent-level hook any DiT sampler can host.
- **TC-Light**: two-stage post-optimisation (global exposure/appearance embedding, then a unique-video-tensor
  refinement) on top of a per-frame relighter. The stage-1 exposure alignment is cheap and model-agnostic.
- **DiffusionRenderer / UniRelight**: fine-tuned video DiT (Cosmos) that takes G-buffers (albedo, normal, depth,
  roughness, metallic) + an **environment map encoded as latent tokens** (LDR, log-HDR and direction maps through the
  VAE). This is the "right" architecture for env-map-conditioned video relighting, but it requires training H3.
- **RelightVid**: IC-Light extended with temporal layers; licence missing -> cannot be ported.

## 3. How the pieces map onto the existing H3 stack

Existing Suite hooks that a relight path would reuse (from `mmx_nodes/`, origin/main 47ee41f): `control_hints.py`,
`depth_hints.py`, `mask_aware_control.py` (control-video paths), `tagged_refs.py` / `image_and_reference.py`
(reference frames), `latent_color_anchor.py`, `reference_color_match.py`, `tone_compensate.py` (latent/pixel colour
pulls), `differential_denoise.py` / `per_frame_denoise.py` (partial re-noise), `hdr_*` (scene-linear round trip,
OCIO bridge). H3 has no environment-map input and no relight fine-tune; there is no ControlNet path for H3 (memory:
"ControlNet-Union has no ComfyUI path").

## 4. Ranked approaches

Columns: CPU = parts verifiable on the CPU testbed; GPU = needs real weights; Lic = compatible with GPL-3.0 inflow;
Node = needs a NEW node (owner decision) or extends an existing one.

| Rank | Approach | CPU-verifiable | GPU-only | Lic | Node |
|---|---|---|---|---|---|
| **1** | **Probe pipeline + Light-A-Video-style progressive x0 fusion in the H3 sampler.** Real or DiffusionLight ball -> equirect HDR -> per-frame relit target (IC-Light, or a cheap analytic shading pass from SH-of-probe x depth/normal hints) -> during H3 sampling blend predicted x0 toward the encoded target with a step-decaying weight, masked to the subject. | ball unwrap, exposure merge, SH projection, fusion schedule maths, mask/latent plumbing (unit tests with tiny tensors) | relit quality, temporal stability, identity | MIT / Apache-2.0: OK | Fusion can extend `latent_color_anchor` / `differential_denoise` (no new node); the probe unwrap is a NEW node -> owner decision |
| 2 | **Analytic-only relight hint** (no relight model): SH lighting from the grey ball x normals (from existing depth hints) -> shading ratio image -> applied to plate -> fed as H3 reference/control frame + low-denoise pass. | all maths CPU | how much H3 respects it | none ported | extends `depth_hints`/`tone_compensate` possible |
| 3 | **TC-Light stage-1 exposure/appearance alignment** as a post pass after any relight to kill flicker. | fully CPU (optimisation on small embeddings) | final look | Apache-2.0 OK | extends `drift_qc`/`tone_compensate` or new |
| 4 | **Env-map-as-latent-tokens (DiffusionRenderer/Neural Gaffer style) via an H3 LoRA.** Encode LDR + log-HDR + direction maps with the H3 VAE, concat as extra conditioning; train a relight LoRA on synthetic renders. | data pipeline, token plumbing | training + all quality | Cosmos renderer code Apache-2.0; base Cosmos weights NOT reusable for H3 anyway | NEW training node + dataset (owner decision; large GPU cost) |
| 5 | Port RelightVid / LightLab / UniRelight | — | — | RelightVid has no licence; others no code checked | rejected for now |

## 5. Top recommendation

Rank 1, in slices: (a) **Chrome/grey-ball probe slice** — ball detection/crop (manual circle first), mirror-ball ->
equirect unwrap, bracket merge to scene-linear HDR via the existing OCIO/HDR helpers, SH9 projection; all
CPU-unit-testable with synthetic rendered balls (ground truth known). (b) **Fusion slice** — Light-A-Video's
progressive light fusion re-implemented clean-room against the paper (Apache code may also be ported with
attribution) as an option on an existing H3 latent node; CPU tests check schedule/mask maths only. (c) GPU A/B on a
real plate before any quality claim; ships "experimental" (standing order 6).

DiffusionLight(-Turbo) is the fallback when no ball was shot: it runs on SDXL, not H3, so it is a separate
model download (permission needed) and probably belongs in CNP/OmniScale rather than MiniMax-Suite.

## 6. Owner questions

1. New node(s) allowed? Minimum is one "Light Probe (chrome/grey ball)" node; fusion can live in an existing node.
2. Which pack hosts probe capture / DiffusionLight: MiniMax-Suite (GPL) or CNP (Apache)? Code licences (MIT/Apache)
   allow either; putting it in CNP keeps it reusable by Wan/LTX.
3. Per-frame relighter for the fusion target: IC-Light (SD1.5-based, weights download) or analytic SH shading only?
4. Is an H3 relight LoRA (rank 4) in scope at all, given it needs a synthetic dataset and GPU training time?
5. Do you shoot real chrome + grey balls on your plates (then DiffusionLight is optional)?

## 7. Citation tally

Verified (fetched): 11 arXiv IDs, 13 GitHub repos, 3 HF repos = 27.
UNVERIFIED: 1 (IC-Light paper arXiv id — not cited by number).
Discarded during verification: github Kai-46/RelightVid (404); the official repo is Aleafy/RelightVid.
