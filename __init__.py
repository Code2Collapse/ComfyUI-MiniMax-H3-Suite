"""ComfyUI-MiniMaxSuite — H3 geometric spine + sampling guards (N1–N7, P1–P11)."""


from __future__ import annotations

__version__ = "1.2.0"   # 1.2.0: H3 Prompt Writer node, Viggle Remake replacement, zero-offset V2V; see CHANGELOG.md

from pathlib import Path

# ComfyUI imports its own top-level `utils` package and `nodes.py` before custom
# nodes load, so package dirs named `utils/`/`nodes/` here would shadow-collide in
# sys.modules and register ZERO nodes while looking healthy. They were renamed to
# mmx_utils/ and mmx_nodes/ once, in 2026-08.
#
# This used to RENAME those directories on every import. Mutating the filesystem as
# a side effect of an import is not acceptable in a plugin ComfyUI loads at startup:
# it fails on read-only installs, and it silently moves a directory someone may have
# created deliberately. Detect and refuse instead — the migration is long done, so
# reaching this means something is genuinely wrong.
_PKG = Path(__file__).resolve().parent
for _legacy in ("utils", "nodes"):
    if (_PKG / _legacy).is_dir():
        raise RuntimeError(
            f"ComfyUI-MiniMaxSuite: found a legacy '{_legacy}/' directory at {_PKG / _legacy}. "
            f"It collides with ComfyUI's own top-level '{_legacy}' and will stop this pack "
            f"from registering any nodes. Rename it to 'mmx_{_legacy}' and update imports."
        )

import logging
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

_LOG = logging.getLogger(__name__)
_LOAD_ERRORS: list[str] = []

_NODE_SPECS: tuple[tuple[str, str], ...] = (
    (".mmx_nodes.track_crop", "MiniMaxH3_TrackCrop"),
    (".mmx_nodes.mask_prep", "MiniMaxH3_MaskPrep"),
    (".mmx_nodes.stitch_back", "MiniMaxH3_StitchBack"),
    (".mmx_nodes.control_hints", "MiniMaxH3_ControlHints"),
    (".mmx_nodes.mask_aware_control", "MiniMaxH3_MaskAwareControlNet"),
    (".mmx_nodes.identity_fusion", "MiniMaxH3_IdentityFusion"),
    (".mmx_nodes.negpip", "MiniMaxH3_NegPiP"),
    (".mmx_nodes.swap_control", "MiniMaxH3_SwapControl"),
    (".mmx_nodes.masked_replace", "MiniMaxH3_MaskedReplace"),
    (".mmx_nodes.detail_reinject", "MiniMaxH3_DetailReinject"),
    (".mmx_nodes.frame_handles", "MiniMaxH3_FrameHandles"),
    (".mmx_nodes.protected_layer_guard", "MiniMaxH3_ProtectedLayerGuard"),
    (".mmx_nodes.accelerator_conflict", "MiniMaxH3_AcceleratorConflict"),
    (".mmx_nodes.legal_scheduler", "MiniMaxH3_LegalScheduler"),
    (".mmx_nodes.frame_count_schedule", "MiniMaxH3_FrameCountSchedule"),
    (".mmx_nodes.sigma_shift_locked", "MiniMaxH3_SigmaShiftLocked"),
    (".mmx_nodes.dual_clock_shim", "MiniMaxH3_DualClockShim"),
    (".mmx_nodes.per_frame_denoise", "MiniMaxH3_PerFrameDenoise"),
    (".mmx_nodes.first_block_cache", "MiniMaxH3_FirstBlockCache"),
    (".mmx_nodes.image_and_reference", "MiniMaxH3_ImageAndReferenceToVideo"),
    (".mmx_nodes.geometry_report", "MiniMaxH3_GeometryReport"),
    (".mmx_nodes.source_av_latent", "MiniMaxH3_SourceAVLatent"),
    (".mmx_nodes.h3_continuation", "MiniMaxH3_ContinuationNext"),
    (".mmx_nodes.h3_continuation", "MiniMaxH3_ContinuationCommit"),
    (".mmx_nodes.tail_from_latent", "MiniMaxH3_TailFromLatent"),
    (".mmx_nodes.encoder_unload", "MiniMaxH3_TextEncoderUnload"),
    (".mmx_nodes.audio_transcript", "MiniMaxH3_AudioTranscript"),
    # Director (ported from ComfyUI-MiniMaxH3-Director, GPL-3.0). One
    # subpackage, five nodes; MiniMaxH3_DirectorChain is deliberately not
    # registered - see mmx_nodes/director/__init__.py.
    (".mmx_nodes.director", "MiniMaxH3_Director"),
    (".mmx_nodes.director", "MiniMaxH3_PreviewOverride"),
    (".mmx_nodes.director", "MiniMaxH3_RetakeStitch"),
    (".mmx_nodes.director", "MiniMaxH3_EnhancePrompt"),
    (".mmx_nodes.director", "MiniMaxH3_SaveLastFrame"),
    (".mmx_nodes.sigma_inspector", "MiniMaxH3_SigmaInspector"),
    (".mmx_nodes.differential_denoise", "MiniMaxH3_DifferentialDenoise"),
    (".mmx_nodes.frame_range_mask", "MiniMaxH3_FrameRangeMask"),
    (".mmx_nodes.context_windows", "MiniMaxH3_ContextWindows"),
    (".mmx_nodes.tone_compensate", "MiniMaxH3_ToneCompensate"),
    (".mmx_nodes.continuation", "MiniMaxH3_PrepareContinuation"),
    (".mmx_nodes.continuation", "MiniMaxH3_StitchContinuation"),
    (".mmx_nodes.continuation", "MiniMaxH3_PackAV"),
    (".mmx_nodes.continuation", "MiniMaxH3_SplitAV"),
    (".mmx_nodes.continuation", "MiniMaxH3_MergeAV"),
    (".mmx_nodes.turbo_lora", "MiniMaxH3_TurboLoRA"),
    (".mmx_nodes.hybrid_hdr", "MiniMaxH3_HybridHDR"),
    (".mmx_nodes.hybrid_extract", "MiniMaxH3_HybridExtract"),
    (".mmx_nodes.color_qc", "MiniMaxH3_ColorQC"),
    (".mmx_nodes.turbo_sampler", "MiniMaxH3_TurboSampler"),
    (".mmx_nodes.audio_quality_gate", "MiniMaxH3_AudioQualityGate"),
    (".mmx_nodes.ocio_bridge", "MiniMaxH3_OCIOBridge"),
    (".mmx_nodes.color_roundtrip_qc", "MiniMaxH3_ColorRoundTripQC"),
    (".mmx_nodes.pose_hints", "MiniMaxH3_StrongestPose"),
    (".mmx_nodes.depth_hints", "MiniMaxH3_TemporalDepth"),
    (".mmx_nodes.drift_qc", "MiniMaxH3_DriftQC"),
    (".mmx_nodes.region_mask", "MiniMaxH3_RegionMask"),
    (".mmx_nodes.family_presets", "MiniMaxH3_FamilyPresets"),
    (".mmx_nodes.edit_validator", "MiniMaxH3_EditValidator"),
    (".mmx_nodes.dcc_bridge", "MiniMaxH3_DCCBridge"),
    (".mmx_nodes.puppeteer", "MiniMaxH3_PosePuppeteer"),
    (".mmx_nodes.hdr_roundtrip", "MiniMaxH3_HDRRoundtrip"),
    (".mmx_nodes.mask_cleanup", "MiniMaxH3_MaskCleanup"),
    (".mmx_nodes.subject_crop", "MiniMaxH3_SubjectCrop"),
    (".mmx_nodes.subject_crop", "MiniMaxH3_SubjectUncrop"),
    (".mmx_nodes.plate_restore", "MiniMaxH3_PlateRestore"),
    (".mmx_nodes.latent_color_anchor", "MiniMaxH3_LatentColorAnchor"),
    (".mmx_nodes.detail_match", "MiniMaxH3_DetailMatch"),
    (".mmx_nodes.reference_color_match", "MiniMaxH3_ReferenceColorMatch"),
    (".mmx_nodes.pixel_repair", "MiniMaxH3_PixelRepair"),
    (".mmx_nodes.mask_to_latent", "MiniMaxH3_MaskToLatentSpace"),
    (".mmx_nodes.mask_to_latent", "MiniMaxH3_LatentMaskToMask"),
    (".mmx_nodes.audio_mask", "MiniMaxH3_AudioMaskToLatent"),
    (".mmx_nodes.audio_mask", "MiniMaxH3_AudioMaskDebug"),
    (".mmx_nodes.face_refine", "MiniMaxH3_FaceTrackCrop"),
    (".mmx_nodes.face_refine", "MiniMaxH3_FaceStitch"),
    (".mmx_nodes.face_refine", "MiniMaxH3_InjectVideoLatent"),
    (".mmx_nodes.face_refine", "MiniMaxH3_FaceMaskSAM"),
    (".mmx_nodes.face_refine", "MiniMaxH3_FaceTransformInfo"),
    (".mmx_nodes.motion_context", "MiniMaxH3_MotionContext"),
    (".mmx_nodes.motion_context", "MiniMaxH3_MotionContextTrim"),
    (".mmx_nodes.motion_context", "MiniMaxH3_MotionContextSaveLatent"),
    (".mmx_nodes.motion_context", "MiniMaxH3_MotionContextLoadLatent"),
    (".mmx_nodes.motion_context", "MiniMaxH3_MotionContextChain"),
    (".mmx_nodes.motion_context", "MiniMaxH3_MotionContextSeamProbe"),
    (".mmx_nodes.spectrum", "MiniMaxH3_SpectrumApply"),
    (".mmx_nodes.spectrum", "MiniMaxH3_ObjectiveMediaStage"),
    (".mmx_nodes.spectrum", "MiniMaxH3_ObjectiveQualityCompare"),
    (".mmx_nodes.spectrum", "MiniMaxH3_ObjectiveStagedQualityCompare"),
    (".mmx_nodes.spectrum", "MiniMaxH3_ObjectiveSequentialCapture"),
    (".mmx_nodes.spectrum", "MiniMaxH3_ObjectiveCaptureReset"),
    (".mmx_nodes.promptor", "MiniMaxH3_Promptor"),
    (".mmx_nodes.promptor", "MiniMaxH3_Vision"),
    (".mmx_nodes.promptor", "MiniMaxH3_PromptEditor"),
    (".mmx_nodes.promptor", "MiniMaxH3_PromptComposer"),
    (".mmx_nodes.prompt_writer", "MiniMaxH3_PromptWriter"),
    (".mmx_nodes.split_upscale", "MiniMaxH3_SplitUpscale"),
    (".mmx_nodes.split_upscale", "MiniMaxH3_SpatialSplitParams"),
    (".mmx_nodes.split_upscale", "MiniMaxH3_TemporalSplitParams"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ImageResolution"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ImageResolutionPreset"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ImagePrepare"),
    (".mmx_nodes.image_studio", "MiniMaxH3_TextToImagePrepare"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ImageToImagePrepare"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ReferenceEditPrepare"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ImageDecode"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ImageFrameSelector"),
    (".mmx_nodes.image_studio", "MiniMaxH3_ImageSamplingPreset"),
    (".mmx_nodes.image_studio", "MiniMaxH3_DetailToneLock"),
    (".mmx_nodes.h3_image_edit_pro", "MiniMaxH3_ImageEditPro"),
    (".mmx_nodes.h3_image_prompt_director", "MiniMaxH3_ImagePromptDirector"),
    (".mmx_nodes.h3_image_t2i_pro", "MiniMaxH3_ImageT2IPro"),
    (".mmx_nodes.h3_keystone_guard", "MiniMaxH3_KeystoneContextGuard"),
    (".mmx_nodes.h3_fullbody_face_refine", "MiniMaxH3_FullBodyFaceRefinePrep"),
    (".mmx_nodes.h3_fullbody_face_refine", "MiniMaxH3_FullBodyFaceRefineStitch"),
    (".mmx_nodes.native_audio", "MiniMaxH3_NativeAudioLock"),
    (".mmx_nodes.native_audio", "MiniMaxH3_ReferenceAudio"),
    (".mmx_nodes.native_audio", "MiniMaxH3_AudioTrimStart"),
    (".mmx_nodes.multishot", "MiniMaxH3_ScriptSplit"),
    (".mmx_nodes.multishot", "MiniMaxH3_MultishotSampler"),
    (".mmx_nodes.multishot", "MiniMaxH3_MultishotMemorySampler"),
)

# Ports added from 2026-10-22 on (owner: port every relevant H3 node, docs/research/minimax_port_plan.md in the work
# area). One row per node, resolved by import, so a module with several nodes needs no hand-written branch below.
_PORTED_SPECS: tuple[tuple[str, str], ...] = (
    (".mmx_nodes.context_taper_noise", "MiniMaxH3_ContextTaperNoise"),
    (".mmx_nodes.context_taper_noise", "MiniMaxH3_ContextLatentTaperNoise"),
    (".mmx_nodes.av_noise_mask", "MiniMaxH3_SetAVNoiseMask"),
    (".mmx_nodes.av_noise_mask", "MiniMaxH3_ClearAVNoiseMask"),
    (".mmx_nodes.av_noise_mask", "MiniMaxH3_HardKeyframes"),
    (".mmx_nodes.latent_blend_frames", "MiniMaxH3_BlendLatentsByFrames"),
    (".mmx_nodes.latent_blend_frames", "MiniMaxH3_KeyframeMask"),
    (".mmx_nodes.latent_blend_frames", "MiniMaxH3_MaskLevels"),
    (".mmx_nodes.av_bridge", "MiniMaxH3_AVBridge"),
    (".mmx_nodes.av_bridge", "MiniMaxH3_AVBridgeAssemble"),
    (".mmx_nodes.seam_correction", "MiniMaxH3_SeamCorrection"),
    (".mmx_nodes.tiled_diffusion", "MiniMaxH3_TiledDiffusion"),
    (".mmx_nodes.latent_upscale_model", "MiniMaxH3_LatentUpscaleModel"),
    (".mmx_nodes.tiled_vae_decode_stream", "MiniMaxH3_TiledVAEDecodeStream"),
    (".mmx_nodes.vram_budget_planner", "MiniMaxH3_VRAMBudgetPlanner"),
    (".mmx_nodes.film_grain_match", "MiniMaxH3_FilmGrainMatch"),
    (".mmx_nodes.quality_ab", "MiniMaxH3_QualityAB"),
    (".mmx_nodes.tagged_refs", "MiniMaxH3_TaggedPicture"),
    (".mmx_nodes.tagged_refs", "MiniMaxH3_TaggedVideo"),
    (".mmx_nodes.tagged_refs", "MiniMaxH3_TaggedAudio"),
    (".mmx_nodes.tagged_refs", "MiniMaxH3_TaggedReferenceToVideo"),
    (".mmx_nodes.tst_attention", "MiniMaxH3_TSTAttention"),
    (".mmx_nodes.region_edit", "MiniMaxH3_RegionEdit"),
    (".mmx_nodes.sigma_presets", "MiniMaxH3_SigmaPresets"),
    (".mmx_nodes.context_executor", "MiniMaxH3_ContextWindowSampling"),
    # owner A20 Phase 1 slice 1 (L9.74): lazy media on the vendored C2C core (mmx_vendor/c2c_core, L9.73)
    (".mmx_nodes.media_window", "MiniMaxH3_MediaProbe"),
    (".mmx_nodes.media_window", "MiniMaxH3_FrameWindow"),
    (".mmx_nodes.timeline_mapper", "MiniMaxH3_TimelineMapper"),
    (".mmx_nodes.shot_boundaries", "MiniMaxH3_ShotBoundaries"),
    (".mmx_nodes.sequence_auditor", "MiniMaxH3_SequenceAuditor"),
    (".mmx_nodes.segment_io", "MiniMaxH3_SegmentWriter"),
    (".mmx_nodes.segment_io", "MiniMaxH3_SequenceAssembler"),
    (".mmx_nodes.media_conform", "MiniMaxH3_MediaConform"),
    (".mmx_nodes.proxy_manager", "MiniMaxH3_ProxyManager"),
    (".mmx_nodes.sequence_diff", "MiniMaxH3_SequenceDiff"),
    (".mmx_nodes.review_package", "MiniMaxH3_ReviewPackage"),
    (".mmx_nodes.shot_publisher", "MiniMaxH3_ShotPublisher"),
    # owner A21 P1 / A20 Phase 2 (L9.75): the job engine (mmx_utils/h3_job.py) - one click runs a whole job
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_TaskSpec"),
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_CompatibilityValidator"),
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_SegmentPlanner"),
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_JobController"),
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_QCGate"),
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_JobCommit"),
    # owner A21 / A20 Phase 4 (L9.77): long generative video - shots, references, subject continuity
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_ShotPlanner"),
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_ReferenceBank"),
    (".mmx_nodes.h3_job_nodes", "MiniMaxH3_SubjectMemory"),
    # owner A21 / A20 Phase 5 (L9.78): character swap / body double finishing
    (".mmx_nodes.character_swap", "MiniMaxH3_TemporalDeflicker"),
    (".mmx_nodes.character_swap", "MiniMaxH3_TemporalMatteChatterCorrector"),
    (".mmx_nodes.subject_track", "MiniMaxH3_MultiSubjectSelector"),
    (".mmx_nodes.subject_track", "MiniMaxH3_SubjectReIdentification"),
    (".mmx_nodes.subject_track", "MiniMaxH3_TemporalSubjectTracker"),
    (".mmx_nodes.anchor_studio", "MiniMaxH3_AnchorStudio"),
    (".mmx_nodes.anchor_studio", "MiniMaxH3_AnchorApproval"),
    # Micro-Detail, Frequency-Decoupled Guidance, Shift-Aware DetailDaemon, Native TaoMate-RefVSR & CrispVAE
    (".mmx_nodes.fdg_detail_daemon", "MiniMaxH3_FDG"),
    (".mmx_nodes.fdg_detail_daemon", "MiniMaxH3_DetailDaemon"),
    (".mmx_nodes.micro_detail_lock", "MiniMaxH3_MicroDetailLock"),
    (".mmx_nodes.taomate_refvsr_native", "MiniMaxH3_TaoMateLatentUpscaler"),
    (".mmx_nodes.taomate_refvsr_native", "MiniMaxH3_TaoMateAdapter"),
    (".mmx_nodes.crisp_vae", "MiniMaxH3_LoadCrispVAE"),
    (".mmx_nodes.ref_motion_proxy", "MiniMaxH3_RefMotionProxy"),
    (".mmx_nodes.anchor_studio", "MiniMaxH3_PropConsistencyChecker"),
    # H3-REGEN-STD-001 (spec docs/research/H3_REGEN_STD_spec.md): Open-H3 Regenerate, standard pipeline
    # (ported from rdh9616/ComfyUI-Open-H3-Regenerate, Apache-2.0)
    (".mmx_nodes.temporal_windows", "MiniMaxH3_V2VWindows"),   # mo-akkakk (MIT), 2026-11-26
    (".mmx_nodes.temporal_windows", "MiniMaxH3_LongGeneration"),   # mo-akkakk (MIT), 2026-11-26
    (".mmx_nodes.temporal_windows", "MiniMaxH3_MultiGuide"),   # mo-akkakk (MIT), 2026-11-26
    (".mmx_nodes.temporal_windows", "MiniMaxH3_ReferenceToVideoHiRes"),   # mo-akkakk (MIT), 2026-11-26
    (".mmx_nodes.open_regen_all", "MiniMaxH3_OpenRegen"),   # 2026-11-25: one node, Regenerate + IC
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenLoRA"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenSigmas"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenPrepareDraft"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenUpscale"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenRefineLatent"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenFastVAEDecode"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenFinish"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenSaveLatent"),
    (".mmx_nodes.open_regen", "MiniMaxH3_OpenRegenLoadLatent"),
    # H3-REGEN-IC-001 (spec docs/research/H3_REGEN_IC_spec.md): Open-H3 Regenerate 2K IC, a DISTINCT pipeline
    # (ported from slmonker's 2K IC pack, Apache-2.0; see CREDITS.md)
    (".mmx_nodes.open_regen_ic", "MiniMaxH3_OpenRegenICPrepareDraft"),
    (".mmx_nodes.open_regen_ic", "MiniMaxH3_OpenRegenICPrompt"),
    (".mmx_nodes.open_regen_ic", "MiniMaxH3_OpenRegenICSigmas"),
    (".mmx_nodes.open_regen_ic", "MiniMaxH3_OpenRegenICComposeLatent"),
    (".mmx_nodes.open_regen_ic", "MiniMaxH3_OpenRegenICLoRAChain"),
    # owner A29 (2026-11-16): HDR inference + I/O
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRLogEncode"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRLogDecode"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRBiasCorrect"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRGamutConvert"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRClipMask"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRGainMapJoin"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRPrompt"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRTonemapPreview"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRLoadEXRSequence"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRSaveEXRSequence"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRSaveLog16"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDRSaveHDR10"),
    (".mmx_nodes.hdr_a29_nodes", "MiniMaxH3_HDREvalReport"),
    # owner A29 (2026-11-16): HDR dataset + training (background jobs)
    (".mmx_nodes.hdr_a29_dataset_nodes", "MiniMaxH3_HDRFetchPolyHaven"),
    (".mmx_nodes.hdr_a29_dataset_nodes", "MiniMaxH3_HDRFetchHuggingFace"),
    (".mmx_nodes.hdr_a29_dataset_nodes", "MiniMaxH3_HDRHDRIToClips"),
    (".mmx_nodes.hdr_a29_dataset_nodes", "MiniMaxH3_HDRMakePairs"),
    (".mmx_nodes.hdr_a29_train_node", "MiniMaxH3_HDRTrainICLoRA"),
    # owner 2026-11-23: H3 Prompt Writer as a node (ported from third_party/ComfyUI-MiniMaxH3-Prompt-Writer, MIT)
    (".mmx_nodes.h3_prompt_writer", "MiniMaxH3_H3PromptWriter"),
    # owner 2026-11-23: Viggle Remake port + the anchor -> plate window adapter (docs/PLAN_h3_replacement_quality.md)
    (".mmx_nodes.remake", "MiniMaxH3_RemakeConditioning"),
    (".mmx_nodes.remake", "MiniMaxH3_RemakeKeyframeUntil"),
    (".mmx_nodes.remake", "MiniMaxH3_RemakeNoise"),
    (".mmx_nodes.remake", "MiniMaxH3_RemakePrefix"),
    (".mmx_nodes.remake", "MiniMaxH3_RemakeReplace"),
    (".mmx_nodes.remake", "MiniMaxH3_BidirectionalJoin"),
    # TaoMate-RefVSR Pro wrapper (resolution, aspect ratio, IMAGE/VIDEO I/O, 32-bit float finishing)
    (".mmx_nodes.refvsr_pro", "MiniMaxH3_RefVSR"),
    # every check, report and compare node in one (the older QC nodes stay registered for saved workflows)
    (".mmx_nodes.h3_qc", "MiniMaxH3_QC"),
)


def _load_nodes() -> list[type[io.ComfyNode]]:
    nodes: list[type[io.ComfyNode]] = []
    for mod_path, cls_name in _NODE_SPECS:
        try:
            if mod_path.endswith("track_crop"):
                from .mmx_nodes.track_crop import MiniMaxH3_TrackCrop

                nodes.append(MiniMaxH3_TrackCrop)
            elif mod_path.endswith("mask_prep"):
                from .mmx_nodes.mask_prep import MiniMaxH3_MaskPrep

                nodes.append(MiniMaxH3_MaskPrep)
            elif mod_path.endswith("stitch_back"):
                from .mmx_nodes.stitch_back import MiniMaxH3_StitchBack

                nodes.append(MiniMaxH3_StitchBack)
            elif mod_path.endswith("control_hints"):
                from .mmx_nodes.control_hints import MiniMaxH3_ControlHints

                nodes.append(MiniMaxH3_ControlHints)
            elif mod_path.endswith("identity_fusion"):
                from .mmx_nodes.identity_fusion import MiniMaxH3_IdentityFusion

                nodes.append(MiniMaxH3_IdentityFusion)
            elif mod_path.endswith("mask_aware_control"):
                from .mmx_nodes.mask_aware_control import MiniMaxH3_MaskAwareControlNet

                nodes.append(MiniMaxH3_MaskAwareControlNet)
            elif mod_path.endswith("negpip"):
                from .mmx_nodes.negpip import MiniMaxH3_NegPiP

                nodes.append(MiniMaxH3_NegPiP)
            elif mod_path.endswith("swap_control"):
                from .mmx_nodes.swap_control import MiniMaxH3_SwapControl

                nodes.append(MiniMaxH3_SwapControl)
            elif mod_path.endswith("masked_replace"):
                from .mmx_nodes.masked_replace import MiniMaxH3_MaskedReplace

                nodes.append(MiniMaxH3_MaskedReplace)
            elif mod_path.endswith("detail_reinject"):
                from .mmx_nodes.detail_reinject import MiniMaxH3_DetailReinject

                nodes.append(MiniMaxH3_DetailReinject)
            elif mod_path.endswith("frame_handles"):
                from .mmx_nodes.frame_handles import MiniMaxH3_FrameHandles

                nodes.append(MiniMaxH3_FrameHandles)
            elif mod_path.endswith("protected_layer_guard"):
                from .mmx_nodes.protected_layer_guard import MiniMaxH3_ProtectedLayerGuard

                nodes.append(MiniMaxH3_ProtectedLayerGuard)
            elif mod_path.endswith("accelerator_conflict"):
                from .mmx_nodes.accelerator_conflict import MiniMaxH3_AcceleratorConflict

                nodes.append(MiniMaxH3_AcceleratorConflict)
            elif mod_path.endswith("legal_scheduler"):
                from .mmx_nodes.legal_scheduler import MiniMaxH3_LegalScheduler

                nodes.append(MiniMaxH3_LegalScheduler)
            elif mod_path.endswith("frame_count_schedule"):
                from .mmx_nodes.frame_count_schedule import MiniMaxH3_FrameCountSchedule

                nodes.append(MiniMaxH3_FrameCountSchedule)
            elif mod_path.endswith("sigma_shift_locked"):
                from .mmx_nodes.sigma_shift_locked import MiniMaxH3_SigmaShiftLocked

                nodes.append(MiniMaxH3_SigmaShiftLocked)
            elif mod_path.endswith("dual_clock_shim"):
                from .mmx_nodes.dual_clock_shim import MiniMaxH3_DualClockShim

                nodes.append(MiniMaxH3_DualClockShim)
            elif mod_path.endswith("per_frame_denoise"):
                from .mmx_nodes.per_frame_denoise import MiniMaxH3_PerFrameDenoise

                nodes.append(MiniMaxH3_PerFrameDenoise)
            elif mod_path.endswith(".director") and cls_name == "MiniMaxH3_Director":
                # Five nodes from one subpackage. Guarded on the first
                # cls_name so the extend runs ONCE - the pack's own pattern
                # for multi-node modules (see native_audio, multishot). The
                # other four rows fall through and match nothing, which is
                # what keeps the table readable as a list of every node.
                from .mmx_nodes.director import director_nodes

                nodes.extend(director_nodes())
            elif mod_path.endswith("audio_transcript"):
                from .mmx_nodes.audio_transcript import MiniMaxH3_AudioTranscript

                if MiniMaxH3_AudioTranscript is not None:
                    nodes.append(MiniMaxH3_AudioTranscript)
            elif mod_path.endswith("encoder_unload"):
                from .mmx_nodes.encoder_unload import MiniMaxH3_TextEncoderUnload

                nodes.append(MiniMaxH3_TextEncoderUnload)
            elif mod_path.endswith("tail_from_latent"):
                from .mmx_nodes.tail_from_latent import MiniMaxH3_TailFromLatent

                nodes.append(MiniMaxH3_TailFromLatent)
            elif mod_path.endswith("geometry_report"):
                from .mmx_nodes.geometry_report import MiniMaxH3_GeometryReport

                nodes.append(MiniMaxH3_GeometryReport)
            elif mod_path.endswith("h3_continuation") and cls_name == "MiniMaxH3_ContinuationNext":
                from .mmx_nodes.h3_continuation import MiniMaxH3_ContinuationNext

                nodes.append(MiniMaxH3_ContinuationNext)
            elif mod_path.endswith("h3_continuation") and cls_name == "MiniMaxH3_ContinuationCommit":
                from .mmx_nodes.h3_continuation import MiniMaxH3_ContinuationCommit

                nodes.append(MiniMaxH3_ContinuationCommit)
            elif mod_path.endswith("source_av_latent"):
                from .mmx_nodes.source_av_latent import MiniMaxH3_SourceAVLatent

                nodes.append(MiniMaxH3_SourceAVLatent)
            elif mod_path.endswith("image_and_reference"):
                from .mmx_nodes.image_and_reference import (
                    MiniMaxH3_ImageAndReferenceToVideo,
                )

                nodes.append(MiniMaxH3_ImageAndReferenceToVideo)
            elif mod_path.endswith("first_block_cache"):
                # Before the block_cache branch on purpose: this dispatcher
                # matches with endswith(), and "first_block_cache" ends with
                # "block_cache". Reordered, this node silently resolves to the
                # T8 cache and registers under the wrong class.
                from .mmx_nodes.first_block_cache import MiniMaxH3_FirstBlockCache

                nodes.append(MiniMaxH3_FirstBlockCache)
            elif mod_path.endswith("sigma_inspector"):
                from .mmx_nodes.sigma_inspector import MiniMaxH3_SigmaInspector

                nodes.append(MiniMaxH3_SigmaInspector)
            elif mod_path.endswith("differential_denoise"):
                from .mmx_nodes.differential_denoise import MiniMaxH3_DifferentialDenoise

                nodes.append(MiniMaxH3_DifferentialDenoise)
            elif mod_path.endswith("frame_range_mask"):
                from .mmx_nodes.frame_range_mask import MiniMaxH3_FrameRangeMask

                nodes.append(MiniMaxH3_FrameRangeMask)
            elif mod_path.endswith("context_windows"):
                from .mmx_nodes.context_windows import MiniMaxH3_ContextWindows

                nodes.append(MiniMaxH3_ContextWindows)
            elif mod_path.endswith("tone_compensate"):
                from .mmx_nodes.tone_compensate import MiniMaxH3_ToneCompensate

                nodes.append(MiniMaxH3_ToneCompensate)
            elif mod_path.endswith("continuation") and cls_name == "MiniMaxH3_PrepareContinuation":
                from .mmx_nodes.continuation import (
                    MiniMaxH3_MergeAV,
                    MiniMaxH3_PackAV,
                    MiniMaxH3_PrepareContinuation,
                    MiniMaxH3_SplitAV,
                    MiniMaxH3_StitchContinuation,
                )

                nodes.extend([
                    MiniMaxH3_PrepareContinuation,
                    MiniMaxH3_StitchContinuation,
                    MiniMaxH3_PackAV,
                    MiniMaxH3_SplitAV,
                    MiniMaxH3_MergeAV,
                ])
            elif mod_path.endswith("turbo_lora"):
                from .mmx_nodes.turbo_lora import MiniMaxH3_TurboLoRA

                nodes.append(MiniMaxH3_TurboLoRA)
            elif mod_path.endswith("hybrid_hdr"):
                from .mmx_nodes.hybrid_hdr import MiniMaxH3_HybridHDR

                nodes.append(MiniMaxH3_HybridHDR)
            elif mod_path.endswith("hybrid_extract"):
                from .mmx_nodes.hybrid_extract import MiniMaxH3_HybridExtract

                nodes.append(MiniMaxH3_HybridExtract)
            elif mod_path.endswith("color_qc") and cls_name == "MiniMaxH3_ColorQC":
                from .mmx_nodes.color_qc import MiniMaxH3_ColorQC

                nodes.append(MiniMaxH3_ColorQC)
            elif mod_path.endswith("turbo_sampler"):
                from .mmx_nodes.turbo_sampler import MiniMaxH3_TurboSampler

                nodes.append(MiniMaxH3_TurboSampler)
            elif mod_path.endswith("audio_quality_gate"):
                from .mmx_nodes.audio_quality_gate import MiniMaxH3_AudioQualityGate

                nodes.append(MiniMaxH3_AudioQualityGate)
            elif mod_path.endswith("ocio_bridge"):
                from .mmx_nodes.ocio_bridge import MiniMaxH3_OCIOBridge

                nodes.append(MiniMaxH3_OCIOBridge)
            elif mod_path.endswith("color_roundtrip_qc"):
                from .mmx_nodes.color_roundtrip_qc import MiniMaxH3_ColorRoundTripQC

                nodes.append(MiniMaxH3_ColorRoundTripQC)
            elif mod_path.endswith("pose_hints"):
                from .mmx_nodes.pose_hints import MiniMaxH3_StrongestPose

                nodes.append(MiniMaxH3_StrongestPose)
            elif mod_path.endswith("depth_hints"):
                from .mmx_nodes.depth_hints import MiniMaxH3_TemporalDepth

                nodes.append(MiniMaxH3_TemporalDepth)
            elif mod_path.endswith("drift_qc"):
                from .mmx_nodes.drift_qc import MiniMaxH3_DriftQC

                nodes.append(MiniMaxH3_DriftQC)
            elif mod_path.endswith("region_mask"):
                from .mmx_nodes.region_mask import MiniMaxH3_RegionMask

                nodes.append(MiniMaxH3_RegionMask)
            elif mod_path.endswith("family_presets"):
                from .mmx_nodes.family_presets import MiniMaxH3_FamilyPresets

                nodes.append(MiniMaxH3_FamilyPresets)
            elif mod_path.endswith("edit_validator"):
                from .mmx_nodes.edit_validator import MiniMaxH3_EditValidator

                nodes.append(MiniMaxH3_EditValidator)
            elif mod_path.endswith("dcc_bridge"):
                from .mmx_nodes.dcc_bridge import MiniMaxH3_DCCBridge

                nodes.append(MiniMaxH3_DCCBridge)
            elif mod_path.endswith("puppeteer"):
                from .mmx_nodes.puppeteer import MiniMaxH3_PosePuppeteer

                nodes.append(MiniMaxH3_PosePuppeteer)
            elif mod_path.endswith("hdr_roundtrip"):
                from .mmx_nodes.hdr_roundtrip import MiniMaxH3_HDRRoundtrip

                nodes.append(MiniMaxH3_HDRRoundtrip)
            elif mod_path.endswith("mask_cleanup"):
                from .mmx_nodes.mask_cleanup import MiniMaxH3_MaskCleanup

                nodes.append(MiniMaxH3_MaskCleanup)
            elif mod_path.endswith("subject_crop") and cls_name == "MiniMaxH3_SubjectCrop":
                from .mmx_nodes.subject_crop import MiniMaxH3_SubjectCrop

                nodes.append(MiniMaxH3_SubjectCrop)
            elif mod_path.endswith("subject_crop") and cls_name == "MiniMaxH3_SubjectUncrop":
                from .mmx_nodes.subject_crop import MiniMaxH3_SubjectUncrop

                nodes.append(MiniMaxH3_SubjectUncrop)
            elif mod_path.endswith("plate_restore"):
                from .mmx_nodes.plate_restore import MiniMaxH3_PlateRestore

                nodes.append(MiniMaxH3_PlateRestore)
            elif mod_path.endswith("latent_color_anchor"):
                from .mmx_nodes.latent_color_anchor import MiniMaxH3_LatentColorAnchor

                nodes.append(MiniMaxH3_LatentColorAnchor)
            elif mod_path.endswith("detail_match"):
                from .mmx_nodes.detail_match import MiniMaxH3_DetailMatch

                nodes.append(MiniMaxH3_DetailMatch)
            elif mod_path.endswith("reference_color_match"):
                from .mmx_nodes.reference_color_match import MiniMaxH3_ReferenceColorMatch

                nodes.append(MiniMaxH3_ReferenceColorMatch)
            elif mod_path.endswith("pixel_repair"):
                from .mmx_nodes.pixel_repair import MiniMaxH3_PixelRepair

                nodes.append(MiniMaxH3_PixelRepair)
            elif mod_path.endswith("mask_to_latent") and cls_name == "MiniMaxH3_MaskToLatentSpace":
                from .mmx_nodes.mask_to_latent import MiniMaxH3_MaskToLatentSpace

                nodes.append(MiniMaxH3_MaskToLatentSpace)
            elif mod_path.endswith("mask_to_latent") and cls_name == "MiniMaxH3_LatentMaskToMask":
                from .mmx_nodes.mask_to_latent import MiniMaxH3_LatentMaskToMask

                nodes.append(MiniMaxH3_LatentMaskToMask)
            elif mod_path.endswith("audio_mask") and cls_name == "MiniMaxH3_AudioMaskToLatent":
                from .mmx_nodes.audio_mask import MiniMaxH3_AudioMaskToLatent

                nodes.append(MiniMaxH3_AudioMaskToLatent)
            elif mod_path.endswith("audio_mask") and cls_name == "MiniMaxH3_AudioMaskDebug":
                from .mmx_nodes.audio_mask import MiniMaxH3_AudioMaskDebug

                nodes.append(MiniMaxH3_AudioMaskDebug)
            elif mod_path.endswith("face_refine") and cls_name == "MiniMaxH3_FaceTrackCrop":
                from .mmx_nodes.face_refine import MiniMaxH3_FaceTrackCrop

                nodes.append(MiniMaxH3_FaceTrackCrop)
            elif mod_path.endswith("face_refine") and cls_name == "MiniMaxH3_FaceStitch":
                from .mmx_nodes.face_refine import MiniMaxH3_FaceStitch

                nodes.append(MiniMaxH3_FaceStitch)
            elif mod_path.endswith("face_refine") and cls_name == "MiniMaxH3_InjectVideoLatent":
                from .mmx_nodes.face_refine import MiniMaxH3_InjectVideoLatent

                nodes.append(MiniMaxH3_InjectVideoLatent)
            elif mod_path.endswith("face_refine") and cls_name == "MiniMaxH3_FaceMaskSAM":
                from .mmx_nodes.face_refine import MiniMaxH3_FaceMaskSAM

                nodes.append(MiniMaxH3_FaceMaskSAM)
            elif mod_path.endswith("face_refine") and cls_name == "MiniMaxH3_FaceTransformInfo":
                from .mmx_nodes.face_refine import MiniMaxH3_FaceTransformInfo

                nodes.append(MiniMaxH3_FaceTransformInfo)
            elif mod_path.endswith("motion_context") and cls_name == "MiniMaxH3_MotionContext":
                from .mmx_nodes.motion_context import MiniMaxH3_MotionContext

                nodes.append(MiniMaxH3_MotionContext)
            elif mod_path.endswith("motion_context") and cls_name == "MiniMaxH3_MotionContextTrim":
                from .mmx_nodes.motion_context import MiniMaxH3_MotionContextTrim

                nodes.append(MiniMaxH3_MotionContextTrim)
            elif mod_path.endswith("motion_context") and cls_name == "MiniMaxH3_MotionContextSaveLatent":
                from .mmx_nodes.motion_context import MiniMaxH3_MotionContextSaveLatent

                nodes.append(MiniMaxH3_MotionContextSaveLatent)
            elif mod_path.endswith("motion_context") and cls_name == "MiniMaxH3_MotionContextLoadLatent":
                from .mmx_nodes.motion_context import MiniMaxH3_MotionContextLoadLatent

                nodes.append(MiniMaxH3_MotionContextLoadLatent)
            elif mod_path.endswith("motion_context") and cls_name == "MiniMaxH3_MotionContextChain":
                from .mmx_nodes.motion_context import MiniMaxH3_MotionContextChain

                nodes.append(MiniMaxH3_MotionContextChain)
            elif mod_path.endswith("motion_context") and cls_name == "MiniMaxH3_MotionContextSeamProbe":
                from .mmx_nodes.motion_context import MiniMaxH3_MotionContextSeamProbe

                nodes.append(MiniMaxH3_MotionContextSeamProbe)
            elif mod_path.endswith("spectrum") and cls_name == "MiniMaxH3_SpectrumApply":
                from .mmx_nodes.spectrum import MiniMaxH3_SpectrumApply

                nodes.append(MiniMaxH3_SpectrumApply)
            elif mod_path.endswith("spectrum") and cls_name == "MiniMaxH3_ObjectiveMediaStage":
                from .mmx_nodes.spectrum import MiniMaxH3_ObjectiveMediaStage

                nodes.append(MiniMaxH3_ObjectiveMediaStage)
            elif mod_path.endswith("spectrum") and cls_name == "MiniMaxH3_ObjectiveQualityCompare":
                from .mmx_nodes.spectrum import MiniMaxH3_ObjectiveQualityCompare

                nodes.append(MiniMaxH3_ObjectiveQualityCompare)
            elif mod_path.endswith("spectrum") and cls_name == "MiniMaxH3_ObjectiveStagedQualityCompare":
                from .mmx_nodes.spectrum import MiniMaxH3_ObjectiveStagedQualityCompare

                nodes.append(MiniMaxH3_ObjectiveStagedQualityCompare)
            elif mod_path.endswith("spectrum") and cls_name == "MiniMaxH3_ObjectiveSequentialCapture":
                from .mmx_nodes.spectrum import MiniMaxH3_ObjectiveSequentialCapture

                nodes.append(MiniMaxH3_ObjectiveSequentialCapture)
            elif mod_path.endswith("spectrum") and cls_name == "MiniMaxH3_ObjectiveCaptureReset":
                from .mmx_nodes.spectrum import MiniMaxH3_ObjectiveCaptureReset

                nodes.append(MiniMaxH3_ObjectiveCaptureReset)
            elif mod_path.endswith("promptor") and cls_name == "MiniMaxH3_Promptor":
                from .mmx_nodes.promptor import MiniMaxH3_Promptor

                nodes.append(MiniMaxH3_Promptor)
            elif mod_path.endswith("promptor") and cls_name == "MiniMaxH3_Vision":
                from .mmx_nodes.promptor import MiniMaxH3_Vision

                nodes.append(MiniMaxH3_Vision)
            elif mod_path.endswith("promptor") and cls_name == "MiniMaxH3_PromptEditor":
                from .mmx_nodes.promptor import MiniMaxH3_PromptEditor

                nodes.append(MiniMaxH3_PromptEditor)
            elif mod_path.endswith("promptor") and cls_name == "MiniMaxH3_PromptComposer":
                from .mmx_nodes.promptor import MiniMaxH3_PromptComposer

                nodes.append(MiniMaxH3_PromptComposer)
            elif mod_path.endswith("split_upscale") and cls_name == "MiniMaxH3_SplitUpscale":
                from .mmx_nodes.split_upscale import MiniMaxH3_SplitUpscale

                nodes.append(MiniMaxH3_SplitUpscale)
            elif mod_path.endswith("split_upscale") and cls_name == "MiniMaxH3_SpatialSplitParams":
                from .mmx_nodes.split_upscale import MiniMaxH3_SpatialSplitParams

                nodes.append(MiniMaxH3_SpatialSplitParams)
            elif mod_path.endswith("split_upscale") and cls_name == "MiniMaxH3_TemporalSplitParams":
                from .mmx_nodes.split_upscale import MiniMaxH3_TemporalSplitParams

                nodes.append(MiniMaxH3_TemporalSplitParams)
            elif mod_path.endswith("image_studio") and cls_name == "MiniMaxH3_ImageResolution":
                from .mmx_nodes.image_studio import (
                    MiniMaxH3_DetailToneLock,
                    MiniMaxH3_ImageDecode,
                    MiniMaxH3_ImageFrameSelector,
                    MiniMaxH3_ImagePrepare,
                    MiniMaxH3_ImageResolution,
                    MiniMaxH3_ImageResolutionPreset,
                    MiniMaxH3_ImageSamplingPreset,
                    MiniMaxH3_ImageToImagePrepare,
                    MiniMaxH3_ReferenceEditPrepare,
                    MiniMaxH3_TextToImagePrepare,
                )

                nodes.extend([
                    MiniMaxH3_ImageResolution,
                    MiniMaxH3_ImageResolutionPreset,
                    MiniMaxH3_ImagePrepare,
                    MiniMaxH3_TextToImagePrepare,
                    MiniMaxH3_ImageToImagePrepare,
                    MiniMaxH3_ReferenceEditPrepare,
                    MiniMaxH3_ImageDecode,
                    MiniMaxH3_ImageFrameSelector,
                    MiniMaxH3_ImageSamplingPreset,
                    MiniMaxH3_DetailToneLock,
                ])
            elif mod_path.endswith("h3_image_edit_pro"):
                from .mmx_nodes.h3_image_edit_pro import MiniMaxH3_ImageEditPro

                nodes.append(MiniMaxH3_ImageEditPro)
            elif mod_path.endswith("h3_image_prompt_director"):
                from .mmx_nodes.h3_image_prompt_director import MiniMaxH3_ImagePromptDirector

                nodes.append(MiniMaxH3_ImagePromptDirector)
            elif mod_path.endswith("h3_image_t2i_pro"):
                from .mmx_nodes.h3_image_t2i_pro import MiniMaxH3_ImageT2IPro

                nodes.append(MiniMaxH3_ImageT2IPro)
            elif mod_path.endswith("h3_keystone_guard"):
                from .mmx_nodes.h3_keystone_guard import MiniMaxH3_KeystoneContextGuard

                nodes.append(MiniMaxH3_KeystoneContextGuard)
            elif mod_path.endswith("h3_fullbody_face_refine") and cls_name == "MiniMaxH3_FullBodyFaceRefinePrep":
                from .mmx_nodes.h3_fullbody_face_refine import MiniMaxH3_FullBodyFaceRefinePrep

                nodes.append(MiniMaxH3_FullBodyFaceRefinePrep)
            elif mod_path.endswith("h3_fullbody_face_refine") and cls_name == "MiniMaxH3_FullBodyFaceRefineStitch":
                from .mmx_nodes.h3_fullbody_face_refine import MiniMaxH3_FullBodyFaceRefineStitch

                nodes.append(MiniMaxH3_FullBodyFaceRefineStitch)
            elif mod_path.endswith("prompt_writer"):
                from .mmx_nodes.prompt_writer import MiniMaxH3_PromptWriter

                nodes.append(MiniMaxH3_PromptWriter)
            elif mod_path.endswith("native_audio") and cls_name == "MiniMaxH3_NativeAudioLock":
                from .mmx_nodes.native_audio import (
                    MiniMaxH3_AudioTrimStart,
                    MiniMaxH3_NativeAudioLock,
                    MiniMaxH3_ReferenceAudio,
                )

                nodes.extend([
                    MiniMaxH3_NativeAudioLock,
                    MiniMaxH3_ReferenceAudio,
                    MiniMaxH3_AudioTrimStart,
                ])
            elif mod_path.endswith("multishot") and cls_name == "MiniMaxH3_ScriptSplit":
                from .mmx_nodes.multishot import (
                    MiniMaxH3_MultishotMemorySampler,
                    MiniMaxH3_MultishotSampler,
                    MiniMaxH3_ScriptSplit,
                )

                nodes.extend([
                    MiniMaxH3_ScriptSplit,
                    MiniMaxH3_MultishotSampler,
                    MiniMaxH3_MultishotMemorySampler,
                ])
        except Exception as exc:
            msg = f"ComfyUI-MiniMaxSuite: failed to import {cls_name}: {exc}"
            _LOAD_ERRORS.append(msg)
            _LOG.error(msg)
    # L9.608 X52: a spec with no loader branch above used to fall through silently (no node, no log). Name it.
    _loaded = {getattr(c, "__name__", "") for c in nodes}
    for c in nodes:
        try:
            _loaded.add(c.define_schema().node_id)
        except Exception:  # noqa: BLE001 - a schema error is reported by ComfyUI itself; this is only a name check
            pass
    for _mod, _cls in _NODE_SPECS:
        if _cls not in _loaded and not any(_cls in e for e in _LOAD_ERRORS):
            msg = f"ComfyUI-MiniMaxSuite: {_cls} ({_mod}) is listed in _NODE_SPECS but has no loader branch"
            _LOAD_ERRORS.append(msg)
            _LOG.error(msg)
    import importlib

    for mod_path, cls_name in _PORTED_SPECS:
        try:
            nodes.append(getattr(importlib.import_module(mod_path, __package__), cls_name))
        except Exception as exc:
            msg = f"ComfyUI-MiniMaxSuite: failed to import {cls_name}: {exc}"
            _LOAD_ERRORS.append(msg)
            _LOG.error(msg)
    return nodes


class MiniMaxH3Extension(ComfyExtension):
    @override
    async def on_load(self) -> None:
        # A28: GET /mmx/node_status for the layout engine's c2c_show_if_status (web/mmx_node_layout.js). Guarded: a
        # route must never cost the nodes.
        try:
            from server import PromptServer

            from .mmx_utils.node_status import register_routes

            register_routes(getattr(PromptServer, "instance", None))
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("node status route not registered: %s", exc)
        # L9.99: read-only H3 task dashboard routes GET /mmx/h3/jobs[/{name}] (mmx_utils/h3_dashboard.py). Guarded.
        try:
            from server import PromptServer

            from .mmx_utils.h3_dashboard import register_routes as _h3_dash_routes

            _h3_dash_routes(getattr(PromptServer, "instance", None))
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("H3 dashboard routes not registered: %s", exc)
        # D0.48: API prompts that still name a merged-away node id run on its successor (web/mmx_legacy_ids.js does
        # the same to saved workflows on load). Guarded like the route above.
        try:
            from server import PromptServer

            from .mmx_utils.legacy_ids import register_on_prompt

            register_on_prompt(getattr(PromptServer, "instance", None))
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("legacy node id migration not registered: %s", exc)
        # L9.83 S8: H3 rules for CNP's Workflow Doctor (mmx_utils/doctor_rules.py). Registers only when CNP's
        # workflow_doctor module is loaded; without CNP this is a no-op. Guarded: rules must never cost the nodes.
        try:
            from .mmx_utils.doctor_rules import register as _doctor_register

            _doctor_register()
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("H3 Workflow Doctor rules not registered: %s", exc)

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        nodes = _load_nodes()
        try:
            from .mmx_utils.exec_notices import attach

            attach(nodes)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("on-node warnings not installed: %s", exc)
        # One menu root for every Code2Collapse pack: "🐺 C2C/<pack>/<family>"
        # (see _c2c_menu.py). V3 categories come from define_schema, so it is
        # wrapped there. Guarded: a menu placement must never cost the nodes.
        try:
            from ._c2c_menu import rebrand_v3

            rebrand_v3(nodes, "\U0001F39E\uFE0F MiniMax H3", strip=("MiniMax H3",))
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("C2C menu root not applied: %s", exc)
        return nodes


async def comfy_entrypoint() -> MiniMaxH3Extension:
    return MiniMaxH3Extension()


WEB_DIRECTORY = "web"

__all__ = ["comfy_entrypoint", "MiniMaxH3Extension", "WEB_DIRECTORY"]
