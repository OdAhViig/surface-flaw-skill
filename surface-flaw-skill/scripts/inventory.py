#!/usr/bin/env python3
"""Stage 1: discover groups/views, measure basic quality, emit a machine-readable manifest.

This script is deterministic and offline; it does not call any external service.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_CONFIG: dict[str, Any] = {
    # All thresholds are starting values and must be calibrated later.
    "resolution": {"pass_min_side": 512, "conditional_min_side": 256},
    "blur": {"pass_lap_var": 20.0, "conditional_lap_var": 8.0},
    "exposure": {"pass_clip": 0.05, "conditional_clip": 0.15},
    "foreground": {"pass_min_ratio": 0.005, "pass_max_ratio": 0.95},
    "group": {"min_views": 2, "max_views": 5},
}


def load_image(path: Path) -> np.ndarray | None:
    """Read an image, falling back to np.fromfile for non-ASCII paths."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except (OSError, ValueError):
            return None
    return img


def tier_from_flags(flags: list[str]) -> str:
    # Group flags may be prefixed with "view-01/", so match the marker anywhere.
    if any("fail:" in f for f in flags):
        return "fail"
    if any("conditional:" in f for f in flags):
        return "conditional"
    return "pass"


def analyze_view(path: Path, rel_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "view": path.stem,
        "path": str(path.relative_to(rel_root)),
        "file_size_bytes": path.stat().st_size,
        "read_ok": False,
        "quality": {"tier": "fail", "flags": []},
        "metrics": {},
    }
    img = load_image(path)
    if img is None:
        record["quality"]["flags"] = ["fail:read_error"]
        return record

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    total = gray.size

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = max(4, min(h, w) // 100)
    border = np.concatenate(
        [
            lab[:band, :, :].reshape(-1, 3),
            lab[-band:, :, :].reshape(-1, 3),
            lab[:, :band, :].reshape(-1, 3),
            lab[:, -band:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    border_median = np.median(border, axis=0)
    dist = np.linalg.norm(lab - border_median, axis=2)
    fg_mask = dist > 25.0
    fg_pixels = int(np.count_nonzero(fg_mask))
    fg_ratio = float(fg_pixels / total)

    # Quality metrics are measured on the object, not on the white background.
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if fg_pixels >= 100:
        lap_var = float(lap[fg_mask].var())
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mean = float(cv2.magnitude(grad_x, grad_y)[fg_mask].mean())
        fg_gray = gray[fg_mask]
        clip_low = float(np.count_nonzero(fg_gray <= 5) / fg_pixels)
        clip_high = float(np.count_nonzero(fg_gray >= 250) / fg_pixels)
        ys, xs = np.nonzero(fg_mask)
        fg_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    else:
        lap_var = 0.0
        grad_mean = 0.0
        clip_low = 0.0
        clip_high = 0.0
        fg_bbox = None

    flags: list[str] = []
    min_side = min(h, w)
    res_cfg = config["resolution"]
    if min_side < res_cfg["conditional_min_side"]:
        flags.append(f"fail:low_resolution:{min_side}px")
    elif min_side < res_cfg["pass_min_side"]:
        flags.append(f"conditional:low_resolution:{min_side}px")

    blur_cfg = config["blur"]
    if lap_var < blur_cfg["conditional_lap_var"]:
        flags.append(f"fail:blur:{lap_var:.1f}")
    elif lap_var < blur_cfg["pass_lap_var"]:
        flags.append(f"conditional:blur:{lap_var:.1f}")

    exp_cfg = config["exposure"]
    worst_clip = max(clip_low, clip_high)
    if worst_clip > exp_cfg["conditional_clip"]:
        flags.append(f"fail:exposure_clip:{worst_clip:.3f}")
    elif worst_clip > exp_cfg["pass_clip"]:
        flags.append(f"conditional:exposure_clip:{worst_clip:.3f}")

    fg_cfg = config["foreground"]
    if fg_pixels < 100:
        flags.append("fail:foreground_missing")
    elif fg_pixels < 1000:
        flags.append(f"conditional:foreground_small:{fg_pixels}")
    if not (fg_cfg["pass_min_ratio"] <= fg_ratio <= fg_cfg["pass_max_ratio"]):
        flags.append(f"conditional:foreground_ratio:{fg_ratio:.4f}")

    record.update(
        {
            "read_ok": True,
            "quality": {"tier": tier_from_flags(flags), "flags": flags},
            "metrics": {
                "width": w,
                "height": h,
                "min_side": min_side,
                "megapixels": round(w * h / 1e6, 3),
                "laplacian_variance": round(lap_var, 2),
                "clip_low_ratio": round(clip_low, 5),
                "clip_high_ratio": round(clip_high, 5),
                "border_lab_median": [round(float(v), 2) for v in border_median],
                "foreground_ratio": round(fg_ratio, 5),
                "foreground_pixels": fg_pixels,
                "foreground_bbox": fg_bbox,
                "gradient_mean": round(grad_mean, 3),
            },
        }
    )
    return record


def summarize_group(views: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    flags: list[str] = []
    if len(views) < config["group"]["min_views"]:
        flags.append(f"conditional:few_views:{len(views)}")
    if len(views) > config["group"]["max_views"]:
        flags.append(f"conditional:many_views:{len(views)}")
    for v in views:
        for f in v["quality"]["flags"]:
            flags.append(f"{v['view']}/{f}")
    return {"tier": tier_from_flags(flags), "flags": flags}


def parse_groups(raw: str | None) -> set[str] | None:
    if not raw:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory image groups and basic quality metrics.")
    parser.add_argument("--input", default="images", help="root directory containing item-pXX folders")
    parser.add_argument("--out", default="runs/inventory.json", help="output JSON path")
    parser.add_argument("--groups", default=None, help="comma-separated group ids, e.g. item-p17,item-p19")
    parser.add_argument("--config", default=None, help="optional JSON file overriding default thresholds")
    args = parser.parse_args()

    input_root = Path(args.input).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    if not input_root.is_dir():
        print(f"error: input directory not found: {input_root}", file=sys.stderr)
        return 2

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        for section, values in override.items():
            config.setdefault(section, {}).update(values)

    wanted = parse_groups(args.groups)
    groups: list[dict[str, Any]] = []
    for group_dir in sorted(input_root.iterdir()):
        if not group_dir.is_dir():
            continue
        if wanted is not None and group_dir.name not in wanted:
            continue
        view_paths = sorted(
            p for p in group_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if not view_paths:
            continue
        views = [analyze_view(p, input_root, config) for p in view_paths]
        groups.append(
            {
                "group_id": group_dir.name,
                "view_count": len(views),
                "quality": summarize_group(views, config),
                "views": views,
            }
        )

    if wanted is not None:
        missing = sorted(wanted - {g["group_id"] for g in groups})
        if missing:
            print(f"warning: requested groups not found: {', '.join(missing)}", file=sys.stderr)

    if not groups:
        print(f"error: no image groups found under {input_root}", file=sys.stderr)
        return 1

    tier_counts = {"pass": 0, "conditional": 0, "fail": 0}
    view_counts = {"pass": 0, "conditional": 0, "fail": 0}
    for g in groups:
        tier_counts[g["quality"]["tier"]] += 1
        for v in g["views"]:
            view_counts[v["quality"]["tier"]] += 1

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "config": config,
        "summary": {
            "groups": len(groups),
            "views": sum(g["view_count"] for g in groups),
            "group_tiers": tier_counts,
            "view_tiers": view_counts,
        },
        "groups": groups,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"groups={result['summary']['groups']} views={result['summary']['views']} "
        f"groups(pass/cond/fail)={tier_counts['pass']}/{tier_counts['conditional']}/{tier_counts['fail']} "
        f"views(pass/cond/fail)={view_counts['pass']}/{view_counts['conditional']}/{view_counts['fail']}"
    )
    for g in groups:
        if g["quality"]["tier"] != "pass":
            print(f"  {g['group_id']}: {g['quality']['tier']} {'; '.join(g['quality']['flags'])}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
