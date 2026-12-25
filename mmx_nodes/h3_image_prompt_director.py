"""MiniMax H3 Image Prompt Director & Anti-Hijack Enhancer Guard.

Solves the #1 frustration with MiniMax-H3-Image:
- Generic LLM prompt enhancers rewrite your request into creative fiction, inventing
  unsolicited lighting, wardrobe, camera angles, or dropping <Picture 1>/<Picture 2> tags.
- MiniMax-H3-Image runs at CFG=1.0, so standard negative prompts are ignored unless
  translated into concrete positive visual exclusion constraints.

This node provides TWO rock-solid modes:
1. `strict_director (zero LLM drift)`: Deterministically compiles your short instruction +
   role bindings + preservation locks + VFX Look-Dev spec into H3-Image's exact high-obedience
   edit/T2I grammar (zero hallucination, 0.001s).
2. `guard_and_clamp_enhancer`: Outputs a hard-shackled `enhancer_system_prompt` and
   `enhancer_user_brief` for Qwen3.5-9B / TextGenerate / H3 Prompt Writer, AND audits/repairs
   any `external_enhanced_prompt` wired back in — stripping hallucinated lighting/camera/style
   overrides, restoring missing <Picture N> tags, putting your literal instruction first, and
   re-locking all immutable zones!
"""
from __future__ import annotations

import re
from comfy_api.latest import io

CATEGORY = "MiniMax H3/Image Edit Pro"

TASK_MODES = [
    "Surgical Local Edit (Masked Region Only)",
    "Creature / Face / Anatomy Swap (<Picture 2> -> <Picture 1>)",
    "Object / Prop / Element Insert (<Picture 2> -> <Picture 1>)",
    "Object Removal / Clean Plate Reconstruction",
    "Relight / Color Grade / Atmosphere Change Only",
    "Pose / Camera / Layout Recompose (Keep Identity)",
    "Text-to-Image Hero Cinema Still (No Input Plate)",
]

PIC2_ROLES = [
    "none (single image / T2I)",
    "anatomy_and_texture_only (NO color/lighting leak)",
    "object_or_prop_insert (match plate lighting)",
    "wardrobe_or_outfit_only (keep face & pose)",
    "lighting_and_color_grade_only (keep scene geometry)",
    "style_and_medium_reference_only",
    "full_subject_identity_reference",
]

VFX_LOOKDEV_PRESETS = [
    "off (natural faithful match)",
    "film_creature_prosthetic (8K pores / SSS / cavity AO / groom)",
    "photoreal_cinema_plate (35mm optical MTF / natural skin / grain)",
    "studio_product_pbr (crisp specular / micro-surface / clean edges)",
    "editorial_fashion_raw (high-res skin grain / true fabrics)",
]

# Clause-level patterns that external LLM prompt enhancers notoriously hallucinate when lighting/camera are locked
_HALLUCINATED_LIGHTING_RE = re.compile(
    r"\b("
    r"golden\s+hour|warm\s+(?:golden\s+|amber\s+|orange\s+)?sunlight|sunlight|sunset|sunrise|"
    r"warm\s+amber|neon\s+(?:rim\s+)?light(?:ing|s)?|neon[- ]lit|cyberpunk\s+lighting|"
    r"dramatic\s+rim\s+light(?:ing)?|rim\s+lighting|studio\s+softbox|volumetric\s+god\s+rays|"
    r"teal\s+and\s+orange|harsh\s+backlighting|moody\s+chiaroscuro|warm\s+golden\s+light|"
    r"bright\s+daylight|overcast\s+sky|ethereal\s+glow|sunbeams|lens\s+flare|bokeh\s+lights|"
    r"vibrant\s+color\s+grading|bathed\s+in\s+\w+\s+light"
    r")\b",
    re.IGNORECASE,
)

_HALLUCINATED_CAMERA_RE = re.compile(
    r"\b("
    r"low[- ]angle\s+shot|high[- ]angle\s+shot|dutch\s+angle|bird'?s[- ]eye\s+view|worm'?s[- ]eye\s+view|"
    r"wide[- ]angle\s+lens|fisheye\s+lens|telephoto\s+compression|extreme\s+close[- ]up|full[- ]body\s+shot|"
    r"over[- ]the[- ]shoulder|profile\s+view|side\s+profile|three[- ]quarter\s+view|looking\s+away|"
    r"turned\s+head|dynamic\s+camera\s+tilt"
    r")\b",
    re.IGNORECASE,
)

_HALLUCINATED_STYLE_RE = re.compile(
    r"\b("
    r"oil\s+painting|watercolor|digital\s+illustration|concept\s+art|3d\s+render|unreal\s+engine|"
    r"octane\s+render|hyper[- ]?stylized|anime\s+style|painterly\s+brushstrokes|vintage\s+sepia|"
    r"black\s+and\s+white\s+filter|film\s+noir\s+monochrome"
    r")\b",
    re.IGNORECASE,
)

_AVOID_TRANSLATIONS = {
    "teeth": "lips kept fully closed and sealed with teeth, gums, and mouth interior completely hidden",
    "open mouth": "mouth kept tightly closed and sealed",
    "plastic": "natural biological epidermal surface with zero waxy silicone or plastic sheen",
    "blurry": "resolved crisply at the plate's exact native optical sharpness with zero mushy blur",
    "smooth": "richly textured with realistic pores, fine creases, and natural micro-detail",
    "cartoon": "strictly photographic live-action cinema plate realism with zero CGI or illustration look",
    "cgi": "indistinguishable from real in-camera live-action cinema photography",
    "seam": "completely invisible seamless anatomical and tonal transition with zero edge halo or mask seam",
    "shift": "exact pixel-locked spatial alignment matching <Picture 1>'s original geometry with zero shift",
    "orange": "strictly preserving <Picture 1>'s authentic white balance and skin color temperature with zero warm orange cast",
    # L9.608 X68: this field FORBIDS things, so "beard" means no beard (keeping it is keep_facial_hair_drape).
    "beard": "clean-shaven skin with no beard, stubble, or facial hair",
}
# L9.608 X68: whole words (plus plural / -ed / -ing), so "seamless" is not "seam" and "unshifted" is not "shift".
_AVOID_PATTERNS = {key: re.compile(r"\b" + re.escape(key) + r"(?:s|es|ed|ing)?\b") for key in _AVOID_TRANSLATIONS}


def _translate_avoid_to_positive(avoid_text: str) -> str:
    """Convert negative / do-not-change items into positive visual anchors H3-Image (CFG=1.0) obeys."""
    items = [x.strip() for x in re.split(r"[,;\n]+", avoid_text or "") if x.strip()]
    if not items:
        return ""
    clauses = []
    for it in items:
        low = it.lower()
        matched = None
        for key, positive_rule in _AVOID_TRANSLATIONS.items():
            if _AVOID_PATTERNS[key].search(low):
                matched = positive_rule
                break
        if matched:
            clauses.append(matched)
        else:
            clauses.append(f"completely free of {it}")
    return "Strict exclusion rules: " + "; ".join(clauses) + "."


def _build_preservation_locks(
    is_t2i: bool,
    lock_lighting: bool,
    lock_identity: bool,
    lock_pose: bool,
    lock_background: bool,
    lock_wardrobe: bool,
    keep_facial_hair: bool,
) -> list[str]:
    if is_t2i:
        return []
    locks = []
    if lock_lighting:
        locks.append(
            "Take 100% of lighting direction, shadow softness, shadow color temperature, exposure, white balance, "
            "color grading, optical lens focus, and film grain exclusively from <Picture 1>."
        )
    if lock_identity:
        locks.append(
            "Preserve the subject's exact facial identity, eyes, gaze, eyelids, eyebrows, forehead markings, ears, "
            "and expression outside the edited zone pixel-for-pixel as in <Picture 1>."
        )
    if lock_pose:
        locks.append(
            "Preserve <Picture 1>'s exact 3D head pose, yaw/pitch/roll angle, camera perspective, focal length, "
            "and subject alignment with zero shift, twist, or reframing."
        )
    if lock_wardrobe:
        locks.append(
            "Keep all wardrobe, jewelry, ornaments, accessories, hair silhouette, and body pose strictly identical to <Picture 1>."
        )
    if keep_facial_hair:
        locks.append(
            "Preserve the exact beard, moustache, and facial-hair density, length, color, and grooming from <Picture 1>, "
            "draping individual hair strands naturally over any reshaped surface."
        )
    if lock_background:
        locks.append(
            "Keep the entire background, environment, framing, depth of field, and every pixel outside the edit zone "
            "100% unchanged from <Picture 1>."
        )
    return locks


def _lookdev_clause(preset: str, is_t2i: bool) -> str:
    if preset.startswith("film_creature"):
        return (
            "Render feature-film hero creature look-dev micro-detail: razor-sharp silhouette fidelity, visible "
            "epidermal pores, cross-hatched dermal wrinkle grain, deep cavity occlusion inside folds and creases, "
            "dual-lobe specular breakup, subtle multi-scatter subsurface scattering warmth along thin nostril and "
            "lip shadow terminators, and individually resolved multi-layered groom strands."
        )
    if preset.startswith("photoreal_cinema"):
        return (
            "Render authentic 35mm live-action cinema plate photography with calibrated natural skin micro-texture, "
            "physically accurate shadow roll-off, matched optical lens MTF sharpness, and organic sensor grain."
        )
    if preset.startswith("studio_product"):
        return (
            "Render physically calibrated PBR materials with crisp material separation, micro-surface roughness "
            "variation, accurate Fresnel rim reflections, subtle cavity occlusion, and tack-sharp edges."
        )
    if preset.startswith("editorial_fashion"):
        return (
            "Render raw medium-format photographic detail with genuine natural skin pores, unretouched fabric "
            "weave, crisp flyaway hair strands, and true-to-life dynamic range."
        )
    return ""


def _pic2_contract(pic2_role: str) -> str:
    if pic2_role.startswith("anatomy_and_texture"):
        return (
            "Use <Picture 2> STRICTLY as the anatomical geometry and surface micro-texture reference ONLY — "
            "replicate <Picture 2>'s exact structural proportions, ridges, folds, and dermal texture, oriented "
            "to <Picture 1>'s exact 3D pose; take ZERO color grade, ZERO lighting, ZERO background, and ZERO "
            "camera angle from <Picture 2>."
        )
    if pic2_role.startswith("object_or_prop"):
        return (
            "Insert the exact object/element from <Picture 2> with faithful shape, material, and fine detail, "
            "re-lit and color-matched seamlessly into <Picture 1>'s exact lighting direction, shadows, and lens focus."
        )
    if pic2_role.startswith("wardrobe"):
        return (
            "Transfer ONLY the garment/wardrobe design, fabric weave, and tailoring from <Picture 2> onto the "
            "subject in <Picture 1>, draped naturally on <Picture 1>'s exact body pose under <Picture 1>'s lighting."
        )
    if pic2_role.startswith("lighting"):
        return (
            "Transfer ONLY the lighting direction, color palette, and atmospheric mood from <Picture 2> onto "
            "<Picture 1>, keeping 100% of <Picture 1>'s subject geometry, identity, wardrobe, and composition locked."
        )
    if pic2_role.startswith("style"):
        return (
            "Apply ONLY the visual medium and stylistic treatment from <Picture 2> while keeping <Picture 1>'s "
            "subject layout, pose, and scene structure intact."
        )
    if pic2_role.startswith("full_subject"):
        return (
            "Maintain the exact identity, facial geometry, and distinctive features of the subject in <Picture 2> "
            "integrated seamlessly into <Picture 1>'s scene, lighting, and perspective."
        )
    return ""


def _audit_and_clamp_enhanced(
    enhanced: str,
    user_instruction: str,
    is_t2i: bool,
    has_pic2: bool,
    lock_lighting: bool,
    lock_pose: bool,
    lock_background: bool,
) -> tuple[str, list[str]]:
    """Strip hallucinated lighting/camera/style overrides and repair broken <Picture N> tags."""
    notes = []
    text = (enhanced or "").strip()
    if not text:
        return "", notes

    # Strip markdown fences or conversational preamble from LLM enhancers
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    text = re.sub(r"^(?:Here is the (?:enhanced|rewritten) prompt:\s*|Prompt:\s*)", "", text, flags=re.IGNORECASE).strip()
    # Unwrap accidental JSON wrapper {"prompt": "..."}
    if text.startswith("{") and text.endswith("}"):
        m = re.search(r'"(?:prompt|enhanced_prompt|caption|edit_prompt)"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        if m:
            text = m.group(1).replace('\\"', '"').replace("\\n", " ").strip()
            notes.append("unwrapped JSON enhancer wrapper")

    user_low = (user_instruction or "").lower()

    # Clause/sentence-level filtering: drop entire hallucinated clauses instead of leaving orphan fragments!
    def _drop_hallucinated_clauses(src_text: str, pattern: re.Pattern, tag: str) -> str:
        clauses = re.split(r"(?<=[.!?;])\s+", src_text)
        kept = []
        dropped_terms = []
        for cl in clauses:
            hits = [h for h in pattern.findall(cl) if h.lower() not in user_low]
            if hits:
                dropped_terms.extend(hits)
            else:
                kept.append(cl)
        if dropped_terms:
            joined = " ".join(kept).strip()
            # Safety guard: never allow aggressive regex filtering to wipe > 70% of the prompt.
            if len(src_text) > 0 and len(joined) < 0.30 * len(src_text):
                notes.append(f"kept {tag} text (filter would have wiped >70% of prompt)")
                return src_text
            notes.append(f"dropped {tag} clause(s) containing: {', '.join(sorted(set(dropped_terms))[:6])}")
            return joined
        return src_text

    if not is_t2i and lock_lighting:
        text = _drop_hallucinated_clauses(text, _HALLUCINATED_LIGHTING_RE, "hallucinated lighting")

    if not is_t2i and lock_pose:
        text = _drop_hallucinated_clauses(text, _HALLUCINATED_CAMERA_RE, "hallucinated camera/pose")

    if not is_t2i and lock_lighting and lock_background:
        text = _drop_hallucinated_clauses(text, _HALLUCINATED_STYLE_RE, "hallucinated medium/style")

    # Normalize broken picture tags (<image1>, Picture 1, [Picture 1]) -> exact <Picture 1>
    if not is_t2i:
        fixed_tags = re.sub(r"<\s*image\s*(\d+)\s*>", r"<Picture \1>", text, flags=re.IGNORECASE)
        fixed_tags = re.sub(r"(?<!<)\bPicture\s*(\d+)\b(?!>)", r"<Picture \1>", fixed_tags, flags=re.IGNORECASE)
        if fixed_tags != text:
            text = fixed_tags
            notes.append("normalized Picture tags to <Picture N>")
        if "<Picture 1>" not in text:
            text = "Edit <Picture 1>. " + text
            notes.append("restored missing <Picture 1> binding")
        if has_pic2 and "<Picture 2>" not in text:
            notes.append("warning: enhancer dropped <Picture 2> (restored via role contract)")

    # Clean up double spaces / punctuation left by stripping
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r",\s*,+", ",", text).strip()
    return text, notes


class MiniMaxH3_ImagePromptDirector(io.ComfyNode):
    """Surgical T2I/I2I Prompt Director & Anti-Hijack Enhancer Guard for MiniMax-H3-Image."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3_ImagePromptDirector",
            display_name="H3 Image Prompt Director & Enhancer Guard",
            category=CATEGORY,
            description=(
                "Forces MiniMax-H3-Image (and any LLM prompt enhancer) to obey your exact edit or T2I "
                "instructions. Compiles strict <Picture N> role contracts, immutable preservation locks, "
                "CFG=1.0 positive exclusion rules, and strips hallucinated lighting/camera/style drift "
                "from external prompt enhancers."
            ),
            inputs=[
                io.String.Input(
                    "user_instruction",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    tooltip="Write plainly what you want changed or generated (highest priority — never overwritten).",
                ),
                io.Combo.Input(
                    "task_mode",
                    options=TASK_MODES,
                    default=TASK_MODES[0],
                    tooltip="Sets the exact H3-Image edit or T2I framing contract.",
                ),
                io.Combo.Input(
                    "pic2_role",
                    options=PIC2_ROLES,
                    default=PIC2_ROLES[0],
                    tooltip="Strict role contract for <Picture 2> so its lighting/color/background never leaks into <Picture 1>.",
                ),
                io.String.Input(
                    "edit_zone_description",
                    default="",
                    multiline=False,
                    tooltip="Optional exact target region (e.g. 'nose, philtrum, lips, and muzzle area' or 'red coffee cup on table').",
                ),
                io.String.Input(
                    "do_not_change_or_avoid",
                    default="",
                    multiline=True,
                    tooltip="Comma-separated things to forbid or avoid (e.g. 'teeth, plastic skin, warm orange cast, shifted eyes'). Automatically compiled into CFG=1.0 positive visual exclusion rules!",
                ),
                io.Combo.Input(
                    "vfx_lookdev_preset",
                    options=VFX_LOOKDEV_PRESETS,
                    default=VFX_LOOKDEV_PRESETS[0],
                    tooltip="Injects calibrated VFX 3D/Look-Dev surface & optical quality instructions (no spammy buzzwords).",
                ),
                io.Boolean.Input("lock_lighting_and_color", default=True,
                                 tooltip="Lock 100% of lighting direction, shadows, white balance & grade to <Picture 1> (and strip lighting hallucinations from enhancers)."),
                io.Boolean.Input("lock_identity_and_eyes", default=True,
                                 tooltip="Lock eyes, gaze, brows, forehead marks & facial identity outside edit zone to <Picture 1>."),
                io.Boolean.Input("lock_pose_and_camera", default=True,
                                 tooltip="Lock 3D head yaw, body pose, focal length & camera angle to <Picture 1> (and strip camera hallucinations from enhancers)."),
                io.Boolean.Input("lock_background_and_framing", default=True,
                                 tooltip="Lock background, environment & framing 100% to <Picture 1>."),
                io.Boolean.Input("lock_wardrobe_and_hair", default=True,
                                 tooltip="Lock wardrobe, ornaments, jewelry & hair silhouette to <Picture 1>."),
                io.Boolean.Input("keep_facial_hair_drape", default=False,
                                 tooltip="Preserve original beard/moustache density and naturally drape hair strands over reshaped facial geometry."),
                io.String.Input(
                    "external_enhanced_prompt",
                    default="",
                    multiline=True,
                    optional=True,
                    force_input=True,
                    tooltip="Optional output from Qwen3.5 / TextGenerate / H3 Prompt Writer. Audited, stripped of unsolicited lighting/camera/style drift, and re-locked to your user_instruction!",
                ),
                io.Combo.Input(
                    "enhancer_blend_mode",
                    options=[
                        "user_first_plus_guarded_enhancer",
                        "guarded_enhancer_with_locks",
                        "strict_director_ignore_enhancer",
                    ],
                    default="user_first_plus_guarded_enhancer",
                    optional=True,
                    tooltip="How to combine external_enhanced_prompt (if connected) with your literal user_instruction.",
                ),
            ],
            outputs=[
                io.String.Output("final_prompt", tooltip="Production-grade obedient prompt -> wire directly to MiniMaxH3_ImageEditPro or MiniMaxH3_ImageT2IPro."),
                io.String.Output("enhancer_system_prompt", tooltip="Anti-hallucination system prompt -> wire to TextGenerate / Qwen3.5-9B if you want LLM expansion without prompt hijack."),
                io.String.Output("enhancer_user_brief", tooltip="Structured user brief -> wire to TextGenerate / Qwen3.5-9B prompt input."),
                io.String.Output("audit_report", tooltip="Shows every active lock, picture contract, and any hallucinations stripped from external_enhanced_prompt."),
            ],
        )

    @classmethod
    def execute(
        cls,
        user_instruction: str,
        task_mode: str,
        pic2_role: str,
        edit_zone_description: str,
        do_not_change_or_avoid: str,
        vfx_lookdev_preset: str,
        lock_lighting_and_color: bool,
        lock_identity_and_eyes: bool,
        lock_pose_and_camera: bool,
        lock_background_and_framing: bool,
        lock_wardrobe_and_hair: bool,
        keep_facial_hair_drape: bool,
        external_enhanced_prompt: str = "",
        enhancer_blend_mode: str = "user_first_plus_guarded_enhancer",
    ) -> io.NodeOutput:
        is_t2i = task_mode.startswith("Text-to-Image")
        has_pic2 = (not is_t2i) and (not pic2_role.startswith("none"))
        raw_inst = (user_instruction or "").strip()
        zone = (edit_zone_description or "").strip()

        # Normalize user's own <image1> -> <Picture 1> tags
        if not is_t2i and raw_inst:
            raw_inst = re.sub(r"<\s*image\s*(\d+)\s*>", r"<Picture \1>", raw_inst, flags=re.IGNORECASE)

        # Auto-release contradictory preservation locks when the task explicitly modifies that axis.
        eff_lock_lighting = lock_lighting_and_color and not task_mode.startswith("Relight")
        eff_lock_pose = lock_pose_and_camera and not task_mode.startswith("Pose / Camera")
        eff_lock_background = lock_background_and_framing and not task_mode.startswith("Object Removal")
        locks = _build_preservation_locks(
            is_t2i=is_t2i,
            lock_lighting=eff_lock_lighting,
            lock_identity=lock_identity_and_eyes,
            lock_pose=eff_lock_pose,
            lock_background=eff_lock_background,
            lock_wardrobe=lock_wardrobe_and_hair,
            keep_facial_hair=keep_facial_hair_drape,
        )
        p2_rule = _pic2_contract(pic2_role) if has_pic2 else ""
        ld_rule = _lookdev_clause(vfx_lookdev_preset, is_t2i)
        avoid_rule = _translate_avoid_to_positive(do_not_change_or_avoid)

        # Build opening task frame
        if is_t2i:
            lead = raw_inst if raw_inst else "A crisp, photorealistic cinema still frame."
        else:
            zone_txt = f" strictly inside the {zone}" if zone else ""
            if task_mode.startswith("Object Removal"):
                lead = f"Edit <Picture 1>{zone_txt} to cleanly remove the unwanted element and reconstruct a seamless, natural background matching surrounding textures and perspective. {raw_inst}".strip()
            elif task_mode.startswith("Relight"):
                lead = f"Edit <Picture 1> to change ONLY the lighting, shadows, and atmospheric color grade while keeping every subject, object, pose, and detail 100% locked in position. {raw_inst}".strip()
            elif task_mode.startswith("Pose / Camera"):
                lead = f"Edit <Picture 1> to recompose the pose/camera framing as instructed while strictly preserving the subject's identity and key features. {raw_inst}".strip()
            elif task_mode.startswith("Creature / Face"):
                lead = f"Edit <Picture 1>{zone_txt} to perform a feature-film prosthetic-grade anatomical replacement: {raw_inst}".strip()
            elif task_mode.startswith("Object / Prop"):
                lead = f"Edit <Picture 1>{zone_txt} to seamlessly integrate the requested element into the live-action plate: {raw_inst}".strip()
            else:
                lead = f"Edit <Picture 1>{zone_txt}: {raw_inst}".strip()

        # Audit & clamp external enhancer output if wired
        ext_clean, audit_notes = _audit_and_clamp_enhanced(
            enhanced=external_enhanced_prompt,
            user_instruction=raw_inst,
            is_t2i=is_t2i,
            has_pic2=has_pic2,
            lock_lighting=eff_lock_lighting,
            lock_pose=eff_lock_pose,
            lock_background=eff_lock_background,
        )

        # Assemble final high-obedience prompt
        parts: list[str] = []
        if ext_clean and enhancer_blend_mode != "strict_director_ignore_enhancer":
            if enhancer_blend_mode == "user_first_plus_guarded_enhancer":
                parts.append(lead)
                parts.append("Fine visual detail specification: " + ext_clean)
            else:
                parts.append(ext_clean)
        else:
            parts.append(lead)

        if p2_rule:
            parts.append(p2_rule)
        if ld_rule:
            parts.append(ld_rule)
        if avoid_rule:
            parts.append(avoid_rule)
        if locks:
            parts.append(" ".join(locks))

        final_prompt = " ".join(p.strip() for p in parts if p and p.strip())

        # Build hard-shackled LLM enhancer system prompt & user brief (for optional Qwen3.5-9B / TextGenerate)
        if is_t2i:
            enh_sys = (
                "You are a disciplined cinema director and VFX look-dev prompt writer for MiniMax-H3-Image. "
                "Expand the user's brief into ONE tight, concrete, photographic paragraph (120-220 words). "
                "STRICT RULES: (1) Obey every subject, action, framing, lighting, and material in the user brief literally — "
                "NEVER substitute the subject, change the mood, or invent contradictory objects. "
                "(2) Describe physical materials, optical lens rendering, shadow falloff, and surface micro-detail in plain prose. "
                "(3) Output ONLY the final prompt text — no markdown, no JSON, no preamble, no buzzword spam."
            )
        else:
            locked_summary = []
            if lock_lighting_and_color:
                locked_summary.append("lighting direction, shadow color, exposure, white balance, and color grade")
            if lock_identity_and_eyes:
                locked_summary.append("subject identity, eyes, gaze, brows, and expression outside the edit zone")
            if lock_pose_and_camera:
                locked_summary.append("3D head pose, body pose, camera angle, focal length, and perspective")
            if lock_wardrobe_and_hair:
                locked_summary.append("wardrobe, ornaments, jewelry, and hair silhouette")
            if lock_background_and_framing:
                locked_summary.append("background, environment, and framing")
            enh_sys = (
                "You are a strict VFX supervisor writing an image-edit brief for MiniMax-H3-Image. "
                "Expand ONLY the physical geometry, surface texture, and material integration INSIDE the requested edit zone "
                "into ONE precise paragraph (120-200 words). "
                "IRONCLAD ANTI-HALLUCINATION RULES:\n"
                "1. Always refer to the base plate as <Picture 1>"
                + (" and the reference image as <Picture 2>" if has_pic2 else "")
                + ".\n"
                "2. NEVER invent, alter, or re-describe these LOCKED attributes: "
                + (", ".join(locked_summary) if locked_summary else "anything not explicitly asked to change")
                + ".\n"
                "3. NEVER invent new times of day, golden hour light, studio lights, camera angles, or art styles.\n"
                "4. Express every constraint positively (MiniMax-H3-Image runs at CFG=1.0).\n"
                "5. Output ONLY the final prompt paragraph — no headers, no JSON, no markdown."
            )

        enh_user = f"TASK: {task_mode}\nEDIT ZONE: {zone or 'as specified'}\nUSER INSTRUCTION: {raw_inst}"
        if p2_rule:
            enh_user += f"\nPICTURE 2 RULE: {p2_rule}"
        if do_not_change_or_avoid.strip():
            enh_user += f"\nSTRICTLY AVOID: {do_not_change_or_avoid.strip()}"

        report_lines = [
            f"Mode: {task_mode} | Pic2Role: {pic2_role} | LookDev: {vfx_lookdev_preset}",
            f"Active Locks ({len(locks)}): "
            + ", ".join(
                k for k, v in [
                    ("Lighting/Color", lock_lighting_and_color),
                    ("Identity/Eyes", lock_identity_and_eyes),
                    ("Pose/Camera", lock_pose_and_camera),
                    ("Background", lock_background_and_framing),
                    ("Wardrobe/Hair", lock_wardrobe_and_hair),
                    ("FacialHairDrape", keep_facial_hair_drape),
                ] if v and not is_t2i
            ),
            f"Final prompt length: {len(final_prompt)} chars (~{len(final_prompt.split())} words)",
        ]
        if external_enhanced_prompt.strip():
            report_lines.append(
                "Enhancer Guard: " + ("; ".join(audit_notes) if audit_notes else "clean (zero hallucinations detected)")
            )
        else:
            report_lines.append("Enhancer Guard: deterministic strict mode (no external enhancer connected)")

        return io.NodeOutput(final_prompt, enh_sys, enh_user, "\n".join(report_lines))


NODE_LIST = [MiniMaxH3_ImagePromptDirector]
