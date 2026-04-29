"""
Optional QA: check RGBA images before feeding them into TRELLIS.2.

Checks foreground coverage, alpha channel presence, and approximate foreground aspect.

Example:
    python qa_check.py --img_dir rgba_images --out qa/rgba_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from dataset_io import iter_image_files


def check_image(img_path: Path) -> dict:
    img = Image.open(img_path).convert("RGBA")
    w, h = img.size
    alpha = np.array(img)[:, :, 3]

    fg_pixels = (alpha > 10).sum()
    total_pixels = alpha.size
    coverage = fg_pixels / total_pixels

    rows = np.any(alpha > 10, axis=1)
    cols = np.any(alpha > 10, axis=0)
    if rows.any():
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        bb_h = rmax - rmin
        bb_w = cmax - cmin
        aspect = bb_h / max(bb_w, 1)
    else:
        aspect = 0.0

    issues = []
    if coverage < 0.05:
        issues.append("fg_too_small")
    if coverage > 0.95:
        issues.append("fg_too_large_may_be_bad_removal")
    if aspect > 3.0 or aspect < 0.2:
        issues.append("extreme_aspect_ratio")

    return {
        "id": img_path.stem,
        "path": str(img_path),
        "coverage": round(float(coverage), 4),
        "aspect": round(float(aspect), 3),
        "w": w,
        "h": h,
        "issues": issues,
        "ok": len(issues) == 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", default="rgba_images")
    parser.add_argument("--out", default="qa_report.json")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--no_recursive", action="store_true")
    args = parser.parse_args()

    imgs = iter_image_files(args.img_dir, recursive=not args.no_recursive)[args.start:args.end]
    print(f"Checking {len(imgs)} images ...")

    report = []
    flagged = []
    for img_path in imgs:
        result = check_image(img_path)
        report.append(result)
        if not result["ok"]:
            flagged.append(result["id"])
            print(f"  FLAGGED {result['id']}: {result['issues']} (cov={result['coverage']:.2f})")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    flagged_path = out_path.parent / "flagged.txt"
    flagged_path.write_text("\n".join(flagged), encoding="utf-8")

    ok_count = sum(1 for row in report if row["ok"])
    print(f"\n{ok_count}/{len(report)} passed | {len(flagged)} flagged -> {flagged_path}")


if __name__ == "__main__":
    main()
