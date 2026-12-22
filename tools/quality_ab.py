"""A/B Quality Metric Lab CLI (L9.422): H3 Color QC metrics over two folders of frames + the A/B table.

    python tools/quality_ab.py --a renders/seed42_base --b renders/seed42_hdr --out evidence/ab_seed42
    python tools/quality_ab.py --a A --b B --thresholds '{"max_worse": {"clipped_fraction": 0.001}}' --out ab

Each folder is one clip: its images (png / jpg / jpeg / webp / bmp / tif / tiff), sorted by name, are the frames
(RGB 8-bit or 16-bit, alpha dropped). Writes <out>.md (table + verdict) and <out>.json ({a, b, verdict}) and prints
the table. Deterministic: same frames -> byte-identical outputs (CPU float32, sorted keys). Exit code 0 = PASS,
1 = FAIL (a guard metric got worse beyond its threshold), 2 = bad input.

--a / --b may also be metrics .json files (L9.422 W1.1): a ColorQC metrics_json, a recorded golden, or a
{"c2c_metrics_suite": 1, "items": {...}} suite (both sides suites -> one row per item). JSON-only A/B needs no torch:
python mmx_utils/quality_ab.py A.json B.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def load_frames(folder: Path):
    import numpy as np
    import torch
    from PIL import Image

    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"no images ({', '.join(sorted(IMAGE_EXTS))}) in {folder}")
    frames, size = [], None
    for f in files:
        with Image.open(f) as im:
            if im.mode in ("I;16", "I;16B", "I;16L", "I"):
                arr = np.asarray(im, dtype=np.float32) / 65535.0
                arr = np.repeat(arr[..., None], 3, axis=-1)
            else:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        if size is None:
            size = arr.shape
        elif arr.shape != size:
            raise ValueError(f"{f.name}: size {arr.shape[1]}x{arr.shape[0]} differs from the first frame "
                             f"{size[1]}x{size[0]}")
        frames.append(torch.from_numpy(np.ascontiguousarray(arr)))
    return torch.stack(frames), [f.name for f in files]


def measure_folder(folder: Path) -> dict:
    import torch
    from mmx_utils.color_qc import measure_color_qc

    torch.manual_seed(0)
    frames, _names = load_frames(folder)
    metrics, _report = measure_color_qc(frames)
    return json.loads(json.dumps(asdict(metrics)))


def load_side(path: Path) -> tuple[str, dict]:
    """L9.422 W1.1: a folder is measured (ColorQC); a .json file is read as metrics ('single') or a suite."""
    if path.is_file() and path.suffix.lower() == ".json":
        from mmx_utils.quality_ab import load_metrics_file

        return load_metrics_file(str(path))
    if not path.is_dir():
        raise ValueError(f"{path}: not a folder of frames or a .json metrics file")
    return "single", measure_folder(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, type=Path, help="folder of frames for render A (baseline), or a metrics "
                    ".json file (ColorQC metrics_json / golden / c2c_metrics_suite)")
    ap.add_argument("--b", required=True, type=Path, help="folder of frames for render B (candidate), or a metrics "
                    ".json file")
    ap.add_argument("--thresholds", default="", help="JSON string or path to a JSON file (see H3 Quality A/B)")
    ap.add_argument("--out", type=Path, help="output stem: writes <out>.md and <out>.json")
    args = ap.parse_args(argv)

    from mmx_utils.quality_ab import compare, compare_suite, suite_to_markdown, to_markdown

    try:
        th = args.thresholds
        if th and Path(th).is_file():
            th = Path(th).read_text(encoding="utf-8")
        ka, ma = load_side(args.a)
        kb, mb = load_side(args.b)
        if ka != kb:
            raise ValueError(f"--a is a {ka} and --b is a {kb}; both must be single clips or both suites")
        result = compare_suite(ma, mb, th or None) if ka == "suite" else compare(ma, mb, th or None)
    except (ValueError, OSError) as exc:
        print(f"quality_ab: {exc}", file=sys.stderr)
        return 2
    name_a = (args.a.stem if args.a.is_file() else args.a.name) or "A"
    name_b = (args.b.stem if args.b.is_file() else args.b.name) or "B"
    table = (suite_to_markdown(result, name_a, name_b) if ka == "suite" else to_markdown(result, name_a, name_b))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Path(str(args.out) + ".md").write_text(table + "\n", encoding="utf-8", newline="\n")
        Path(str(args.out) + ".json").write_text(
            json.dumps({"a": ma, "b": mb, "verdict": result}, sort_keys=True, indent=1) + "\n",
            encoding="utf-8", newline="\n")
    sys.stdout.buffer.write((table + "\n").encode("utf-8"))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
