"""A/B Quality Metric Lab seed pack (L9.422 W1.1): 8 synthetic images + 8 short synthetic videos, generated
deterministically (numpy PCG64, fixed seeds, no downloads), measured with H3 Color QC, and A/B-tested against known
treatments so the lab's pass / fail calls can be checked against what each treatment is known to do.

    python tools/quality_ab_seed_pack.py --out <dir>            # pack + suites + A/B tables, exit 0
    python tools/quality_ab_seed_pack.py --out <dir> --strict   # exit 1 when any call differs from the expectation

Writes under <dir>:
    pack/<item>/f000.png ...      the base clips (8-bit sRGB PNG; images = 1 frame, videos = 12 frames, 128x96)
    manifest.json                 sha256 of every PNG (byte-level determinism check)
    suite_A.json                  ColorQC metrics of every base clip (c2c_metrics_suite)
    suite_B_<treatment>.json      ColorQC metrics of every treated clip
    ab_<treatment>.md / .json     the suite A/B table and verdict per treatment (mmx_utils.quality_ab)
    ab_table.md / ab_table.json   one row per item x treatment: expected call, observed call, match

Every clip is measured from its 8-bit quantised pixels (exactly what the PNGs hold), on CPU in float32.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

W, H, VIDEO_FRAMES = 128, 96, 12
IMAGES = ("img_gradient", "img_colour_bars", "img_texture", "img_skin", "img_sky", "img_high_key", "img_low_key",
          "img_checker")
VIDEOS = ("vid_pan", "vid_fade", "vid_orbit", "vid_noise_motion", "vid_skin_breathe", "vid_sky_drift",
          "vid_bars_scroll", "vid_flash_free")
ITEMS = IMAGES + VIDEOS

# treatment -> (expected call, guard metric(s) expected to fail, applies to videos only); clip / crush expectations
# are then corrected per clip by the pixel oracle (see expectation())
TREATMENTS: dict[str, tuple[str, tuple[str, ...], bool]] = {
    "identity": ("pass", (), False),
    "saturate_1p25": ("richer", (), False),
    "desaturate_0p6": ("pass_not_richer", (), False),
    "highlight_gain_2p0": ("fail", ("clipped_fraction",), False),
    "shadow_crush_0p3": ("fail", ("shadow_clipped_fraction",), False),
    "quantize_4bit": ("fail", ("banding_edges_per_10k_px", "banding_flatness_ratio"), False),
    "flicker_8pct": ("fail", ("temporal_flicker", "temporal_flicker_dL_mean"), True),
}


def _grid():
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    return x / (W - 1), y / (H - 1)


def _base_frame(kind: str, t: float, rng: np.random.Generator) -> np.ndarray:
    """One float64 [H, W, 3] frame in 0..1; t in 0..1 is the clip time (images use t = 0)."""
    x, y = _grid()
    if kind == "gradient":
        img = np.stack([x, 0.3 + 0.4 * y, 1.0 - x], -1)
    elif kind == "colour_bars":
        bars = np.array([[0.75, 0.75, 0.75], [0.75, 0.75, 0.1], [0.1, 0.75, 0.75], [0.1, 0.75, 0.1],
                         [0.75, 0.1, 0.75], [0.75, 0.1, 0.1], [0.1, 0.1, 0.75], [0.15, 0.15, 0.15]])
        idx = (((x + t) % 1.0) * 8).astype(int).clip(0, 7)
        img = bars[idx]
    elif kind == "texture":
        img = 0.35 + 0.3 * np.stack([np.sin(9 * x + 3 * t), np.cos(7 * y), np.sin(5 * (x + y))], -1)
    elif kind == "skin":
        r = np.hypot(x - 0.5 - 0.05 * np.sin(2 * np.pi * t), y - 0.5)
        skin = np.array([0.80, 0.58, 0.46]) * (1.0 - 0.04 * np.sin(2 * np.pi * t))
        bg = np.array([0.22, 0.28, 0.35])
        m = np.clip((0.33 - r) / 0.04, 0, 1)[..., None]
        img = m * skin * (0.85 + 0.15 * (1 - r))[..., None] + (1 - m) * bg
    elif kind == "sky":
        top, horizon = np.array([0.18, 0.36, 0.78]), np.array([0.72, 0.82, 0.92])
        yy = np.clip(y + 0.05 * t, 0, 1)[..., None]
        img = top * (1 - yy) + horizon * yy
    elif kind == "high_key":
        img = 0.72 + 0.18 * np.stack([x, y, 0.5 * (x + y)], -1)
    elif kind == "low_key":
        img = 0.04 + 0.16 * np.stack([x, 0.6 * y, 1 - x], -1)
    elif kind == "checker":
        c = ((np.floor(x * 8) + np.floor(y * 6)) % 2)[..., None]
        img = c * np.array([0.85, 0.3, 0.2]) + (1 - c) * np.array([0.15, 0.4, 0.8])
    elif kind == "fade":
        img = np.stack([x, y, 0.5 * np.ones_like(x)], -1) * (0.35 + 0.6 * t)
    elif kind == "orbit":
        cx, cy = 0.5 + 0.3 * np.cos(2 * np.pi * t), 0.5 + 0.3 * np.sin(2 * np.pi * t)
        m = np.clip((0.15 - np.hypot(x - cx, y - cy)) / 0.03, 0, 1)[..., None]
        img = m * np.array([0.9, 0.7, 0.1]) + (1 - m) * np.stack([0.2 + 0.2 * y, 0.2 * x + 0.1, 0.4 - 0.2 * y], -1)
    elif kind == "flash_free":
        img = np.stack([0.5 + 0.3 * np.sin(4 * x + t), 0.45 + 0.2 * y, 0.4 + 0.25 * np.cos(3 * y)], -1)
    else:
        raise ValueError(kind)
    img = img + 0.03 * rng.standard_normal((H, W, 1))     # mild film grain keeps the banding heuristic honest
    return np.clip(img, 0.0, 1.0)


_VIDEO_KIND = {"vid_pan": "texture", "vid_fade": "fade", "vid_orbit": "orbit", "vid_noise_motion": "texture",
               "vid_skin_breathe": "skin", "vid_sky_drift": "sky", "vid_bars_scroll": "colour_bars",
               "vid_flash_free": "flash_free"}


def _seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


def _q8(clip: np.ndarray) -> np.ndarray:
    """Quantise to 8-bit and back: the measured clip is exactly what the PNGs hold."""
    return (np.clip(clip, 0, 1) * 255.0 + 0.5).astype(np.uint8).astype(np.float32) / 255.0


def make_clip(name: str) -> np.ndarray:
    """float32 [T, H, W, 3] for one seed item (8-bit quantised values)."""
    rng = np.random.default_rng(_seed(name))
    if name in IMAGES:
        return _q8(_base_frame(name[4:], 0.0, rng)[None])
    if name not in _VIDEO_KIND:
        raise ValueError(f"unknown seed item {name!r}")
    kind = _VIDEO_KIND[name]
    frames = []
    for i in range(VIDEO_FRAMES):
        t = i / VIDEO_FRAMES
        if name == "vid_pan":
            frames.append(np.roll(_base_frame(kind, 0.0, rng), 3 * i, axis=1))
        else:
            frames.append(_base_frame(kind, t, rng))
    return _q8(np.stack(frames))


def apply_treatment(clip: np.ndarray, treatment: str) -> np.ndarray:
    """Deterministic, known-effect edits on a float32 [T, H, W, 3] clip; result is 8-bit quantised."""
    c = clip.astype(np.float64)
    grey = c.mean(-1, keepdims=True)
    if treatment == "identity":
        out = c
    elif treatment == "saturate_1p25":
        out = grey + 1.25 * (c - grey)
    elif treatment == "desaturate_0p6":
        out = grey + 0.6 * (c - grey)
    elif treatment == "highlight_gain_2p0":
        out = c * 2.0
    elif treatment == "shadow_crush_0p3":
        out = (c - 0.3) / 0.7
    elif treatment == "quantize_4bit":
        out = np.round(c * 15.0) / 15.0
    elif treatment == "flicker_8pct":
        gains = np.where(np.arange(c.shape[0]) % 2 == 0, 1.08, 0.92).reshape(-1, 1, 1, 1)
        out = c * gains
    else:
        raise ValueError(f"unknown treatment {treatment!r}")
    return _q8(out)


def measure(clip: np.ndarray) -> dict:
    import torch
    from mmx_utils.color_qc import measure_color_qc

    torch.manual_seed(0)
    metrics, _ = measure_color_qc(torch.from_numpy(np.ascontiguousarray(clip, dtype=np.float32)))
    return json.loads(json.dumps(asdict(metrics)))


def pixel_oracle(base: np.ndarray, treated: np.ndarray) -> dict:
    """Ground truth from the pixels alone (no Color QC): the fraction of pixels newly clipped (max RGB >= 0.995) and
    newly crushed (Rec.709 display luma < 0.01) by the treatment."""
    def hi(c):
        return c.max(-1) >= 0.995

    def lo(c):
        return (0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]) < 0.01

    return {"newly_clipped": float(np.mean(hi(treated) & ~hi(base))),
            "newly_crushed": float(np.mean(lo(treated) & ~lo(base)))}


# a treatment only 'must' break a guard when the pixels say it did (gate defaults: 0.002 of the frame)
ORACLE_GATE = 0.002


def expectation(treatment: str, oracle: dict) -> tuple[str, tuple[str, ...]]:
    """(expected call, guards expected to fail). Clip / crush expectations follow the pixel oracle: a 2x gain on a
    low-key frame clips nothing, so the expected call there is 'pass'; saturation that clips is expected to fail."""
    expected, guards, _ = TREATMENTS[treatment]
    if treatment == "highlight_gain_2p0" and oracle["newly_clipped"] <= ORACLE_GATE:
        return "pass", ()
    if treatment == "shadow_crush_0p3" and oracle["newly_crushed"] <= ORACLE_GATE:
        return "pass", ()
    if treatment == "saturate_1p25":
        if oracle["newly_clipped"] > ORACLE_GATE:
            return "fail", ("clipped_fraction",)
        if oracle["newly_crushed"] > ORACLE_GATE:
            return "fail", ("shadow_clipped_fraction",)
    return expected, guards


def observed_call(item_result: dict) -> str:
    if not item_result["pass"]:
        return "fail"
    return "richer" if item_result["richer"] else "pass"


def matches(expected: str, observed: str, gate_failures: list[str], expected_guards: tuple[str, ...]) -> bool:
    if expected == "pass":
        return observed in ("pass", "richer") and not gate_failures
    if expected == "pass_not_richer":
        return observed == "pass"
    if expected == "richer":
        return observed == "richer"
    return observed == "fail" and (not expected_guards or any(g in gate_failures for g in expected_guards))


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")


def run(out: Path, thresholds: str | None = None) -> dict:
    from PIL import Image
    from mmx_utils.quality_ab import compare_suite, make_suite, suite_to_markdown

    out.mkdir(parents=True, exist_ok=True)
    clips = {n: make_clip(n) for n in ITEMS}
    manifest = {}
    for n, clip in clips.items():
        d = out / "pack" / n
        d.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(clip):
            f = d / f"f{i:03d}.png"
            Image.fromarray((fr * 255.0 + 0.5).astype(np.uint8)).save(f, optimize=False)
            manifest[f"{n}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    _dump(out / "manifest.json", {"items": list(ITEMS), "size": [W, H], "video_frames": VIDEO_FRAMES,
                                  "sha256": manifest})
    suite_a = make_suite({n: measure(c) for n, c in clips.items()})
    _dump(out / "suite_A.json", suite_a)
    rows = []
    for tname, (_expected, _guards, videos_only) in TREATMENTS.items():
        names = [n for n in ITEMS if not videos_only or n in VIDEOS]
        treated = {n: apply_treatment(clips[n], tname) for n in names}
        oracles = {n: pixel_oracle(clips[n], treated[n]) for n in names}
        suite_b = make_suite({n: measure(treated[n]) for n in names})
        _dump(out / f"suite_B_{tname}.json", suite_b)
        items_a = {n: suite_a["items"][n] for n in names}
        res = compare_suite(items_a, suite_b["items"], thresholds)
        _dump(out / f"ab_{tname}.json", res)
        (out / f"ab_{tname}.md").write_text(suite_to_markdown(res, "base", tname) + "\n", encoding="utf-8",
                                            newline="\n")
        for x in res["items"]:
            obs = observed_call(x)
            exp, exp_guards = expectation(tname, oracles[x["name"]])
            rows.append({"item": x["name"], "treatment": tname, "expected": exp, "observed": obs,
                         "gate_failures": x["gate_failures"], "expected_guards": list(exp_guards),
                         "oracle": oracles[x["name"]],
                         "match": matches(exp, obs, x["gate_failures"], exp_guards)})
    n_match = sum(r["match"] for r in rows)
    table = {"rows": rows, "comparisons": len(rows), "matches": n_match, "mismatches": len(rows) - n_match,
             "per_treatment": {t: {"n": sum(r["treatment"] == t for r in rows),
                                   "match": sum(r["match"] for r in rows if r["treatment"] == t)}
                               for t in TREATMENTS}}
    _dump(out / "ab_table.json", table)
    md = ["| item | treatment | expected | observed | gate failures | match |", "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['item']} | {r['treatment']} | {r['expected']} | {r['observed']} | "
                  f"{', '.join(r['gate_failures']) or '-'} | {'yes' if r['match'] else '**NO**'} |")
    md += ["", f"**{n_match}/{len(rows)} calls match the known treatment effect.**", "",
           "| treatment | comparisons | match |", "|---|---:|---:|"]
    md += [f"| {t} | {v['n']} | {v['match']} |" for t, v in table["per_treatment"].items()]
    (out / "ab_table.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    return table


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="output folder (created)")
    ap.add_argument("--thresholds", default="", help="JSON string or path (see mmx_utils.quality_ab)")
    ap.add_argument("--strict", action="store_true", help="exit 1 when any call differs from the expectation")
    args = ap.parse_args(argv)
    from mmx_utils.quality_ab import read_thresholds_arg

    try:
        table = run(args.out, read_thresholds_arg(args.thresholds))
    except (ValueError, OSError) as exc:
        print(f"quality_ab_seed_pack: {exc}", file=sys.stderr)
        return 2
    print(f"{table['matches']}/{table['comparisons']} calls match; tables in {args.out}")
    return 1 if args.strict and table["mismatches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
