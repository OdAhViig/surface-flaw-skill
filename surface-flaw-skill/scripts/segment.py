#!/usr/bin/env python3
"""Stage 2: estimate the object mask and basic mask QA.

Baseline method: chroma-weighted Lab distance from the border background,
Otsu threshold, morphology, largest connected component, hole filling.
Deterministic and offline; no external calls.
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
from scipy import ndimage

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_CONFIG: dict[str, Any] = {
    # All thresholds are starting values and must be calibrated later.
    "lab_distance": {
        "chroma_weight": 2.0,
        "scale": 2.0,
        "min_threshold": 24.0,
        # Hysteresis keeps the strong (coloured / shaded) regions as seeds and
        # grows them into connected weak regions, so a white body next to a
        # white background joins the object instead of being dropped (p10's mask
        # went from the red cap only to the whole body, D 135 -> 260).
        # Measured on the 30 groups (2026-12-05) and NOT enabled: masks grow by a
        # median of +7.2% (42 views > 15%), the 8% D boundary band grows with
        # them, and the result is 791 candidates (-4 truth points, 39.23% recall
        # vs 662 / 41.44%). Correct-looking masks are not automatically better
        # for the detector; the flag stays so the experiment is repeatable.
        "hysteresis": {"enabled": False, "low_ratio": 0.45},
    },
    "morphology": {"close_kernel": 9, "open_kernel": 5},
    "mask_qa": {
        "min_area_ratio": 0.002,
        "solidity_conditional": 0.75,
        "extra_component_ratio": 0.10,
        "extra_component_max_gap_ratio": 0.03,
        "specular_area_ratio_conditional": 0.02,
    },
    # Components merged into the object mask. near + non-background + this area
    # floor; background gradients are rejected by near/chroma, not by area.
    "mask_components": {"merge_area_ratio": 0.01, "merge_chroma_delta": 3.0},
    "render": {"overlay_max_side": 1200, "tint": 0.45},
}


def load_image(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except (OSError, ValueError):
            return None
    return img


def tier_from_flags(flags: list[str]) -> str:
    if any("fail:" in f for f in flags):
        return "fail"
    if any("conditional:" in f for f in flags):
        return "conditional"
    return "pass"


def segment_image(img: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a boolean object mask and QA metrics. Coordinates are original-image."""
    h, w = img.shape[:2]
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
    bg_median = np.median(border, axis=0)
    diff = lab - bg_median
    cw = float(config["lab_distance"]["chroma_weight"])
    dist = np.sqrt(diff[..., 0] ** 2 + cw * diff[..., 1] ** 2 + cw * diff[..., 2] ** 2)
    dist8 = np.clip(dist * float(config["lab_distance"]["scale"]), 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(float(otsu), float(config["lab_distance"]["min_threshold"]))

    raw = (dist8 > threshold).astype(np.uint8) * 255
    # Hysteresis: a white part on a white background differs from it only by
    # shading, so the Otsu threshold keeps the coloured cap and drops the body
    # (p10's mask covered only the red cap). Grow the strong regions into
    # connected weak regions instead of lowering the threshold globally, which
    # would also pull in background gradient everywhere.
    hyst = config["lab_distance"].get("hysteresis") or {}
    if hyst.get("enabled"):
        low = max(1.0, threshold * float(hyst.get("low_ratio", 0.45)))
        weak = (dist8 > low).astype(np.uint8)
        n_weak, weak_labels = cv2.connectedComponents(weak, 8)
        seeded = np.unique(weak_labels[raw > 0])
        seeded = seeded[seeded > 0]
        if seeded.size and n_weak > 1:
            grown = np.isin(weak_labels, seeded).astype(np.uint8) * 255
            raw = grown
    ck = int(config["morphology"]["close_kernel"])
    ok = int(config["morphology"]["open_kernel"])
    if ck > 0:
        raw = cv2.morphologyEx(
            raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
        )
    if ok > 0:
        raw = cv2.morphologyEx(
            raw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
        )

    n, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
    metrics: dict[str, Any] = {
        "otsu_threshold": round(float(otsu), 2),
        "threshold_used": round(threshold, 2),
        "components": max(0, n - 1),
        "extra_components": 0,
        "far_components": 0,
        "background_like_components": 0,
        "merged_components": 0,
        "merged_area_ratio": 0.0,
        "area_px": 0,
        "area_ratio": 0.0,
        "equivalent_diameter_px": 0.0,
        "bbox": None,
        "solidity": 0.0,
        "touches_border": False,
        "specular_unmasked_ratio": 0.0,
    }
    if n <= 1:
        metrics["touches_border"] = False
        return np.zeros((h, w), dtype=bool), metrics

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    largest_area = int(areas.max())
    mask = labels == largest_idx
    max_gap = max(1, int(float(config["mask_qa"]["extra_component_max_gap_ratio"]) * min(h, w)))
    near_largest = cv2.dilate(
        mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max_gap + 1, 2 * max_gap + 1))
    ) > 0
    bg_chroma = float(np.sqrt(2.0 * (bg_median[1] - 128.0) ** 2 + 2.0 * (bg_median[2] - 128.0) ** 2))
    extra = 0
    far = 0
    background_like = 0
    mergeable: list[int] = []
    merge_area_ratio = float(config["mask_components"]["merge_area_ratio"])
    merge_chroma_delta = float(config["mask_components"]["merge_chroma_delta"])
    for j in range(1, n):
        if j == largest_idx:
            continue
        area_j = int(stats[j, cv2.CC_STAT_AREA])
        comp_mask = labels == j
        near = bool(np.any(comp_mask & near_largest))
        comp_lab = lab[comp_mask]
        comp_med = np.median(comp_lab, axis=0)
        comp_chroma = float(
            np.sqrt(2.0 * (comp_med[1] - 128.0) ** 2 + 2.0 * (comp_med[2] - 128.0) ** 2)
        )
        # QA counters keep their original semantics (large components only).
        if area_j >= float(config["mask_qa"]["extra_component_ratio"]) * largest_area:
            if not near:
                far += 1
            elif comp_chroma <= bg_chroma + 3.0:
                background_like += 1
            else:
                extra += 1
        # Merge decision: nearby, non-background, above the area floor. This is
        # the same near/chroma evidence the QA counters use, applied to the mask
        # instead of only reporting it.
        if (
            near
            and comp_chroma > bg_chroma + merge_chroma_delta
            and area_j >= merge_area_ratio * largest_area
        ):
            mergeable.append(j)
    metrics["extra_components"] = extra
    metrics["far_components"] = far
    metrics["background_like_components"] = background_like
    metrics["merged_components"] = len(mergeable)
    metrics["merged_area_ratio"] = round(
        float(sum(int(stats[j, cv2.CC_STAT_AREA]) for j in mergeable) / max(largest_area, 1)),
        5,
    )
    metrics["components"] = int(n - 1)

    if mergeable:
        mask = mask | np.isin(labels, mergeable)
    mask = ndimage.binary_fill_holes(mask)
    area = int(mask.sum())
    # After merging, the mask may hold several disconnected components. Bounding
    # box and solidity must describe all of them, not just the largest contour,
    # because `area` above already includes the merged components.
    ys, xs = np.nonzero(mask)
    if ys.size:
        x, y = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max()) - x + 1, int(ys.max()) - y + 1
        points = np.column_stack((xs, ys)).astype(np.int32)
        hull = cv2.convexHull(points)
        hull_area = max(float(cv2.contourArea(hull)), 1.0)
        metrics.update(
            {
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "solidity": round(area / hull_area, 4),
                "touches_border": bool(x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1),
            }
        )

    # Specular / colored-metal gaps: bright, saturated pixels inside the mask bbox
    # that the Lab-distance mask missed. This flags objects with mirrors/highlights.
    bbox = metrics["bbox"]
    if bbox is not None:
        x, y, bw, bh = bbox
        sub = img[y : y + bh, x : x + bw]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        bright_colorful = (hsv[..., 2] >= 245) & (hsv[..., 1] >= 40)
        sub_mask = mask[y : y + bh, x : x + bw]
        denom = max(int(sub_mask.sum()), 1)
        metrics["specular_unmasked_ratio"] = round(
            float(np.count_nonzero(bright_colorful & ~sub_mask) / denom), 5
        )

    metrics["area_px"] = area
    metrics["area_ratio"] = round(area / float(h * w), 5)
    metrics["equivalent_diameter_px"] = round(float(np.sqrt(4.0 * area / np.pi)), 2)
    return mask, metrics


def render_overlay(
    img: np.ndarray, mask: np.ndarray, bbox: list[int] | None, config: dict[str, Any]
) -> np.ndarray:
    out = img.copy()
    tint = float(config["render"]["tint"])
    overlay = out.copy()
    overlay[mask] = (0, 0, 255)
    out[mask] = cv2.addWeighted(out, 1.0 - tint, overlay, tint, 0)[mask]
    if bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), max(2, min(img.shape[:2]) // 400))
    max_side = int(config["render"]["overlay_max_side"])
    scale = min(1.0, max_side / max(out.shape[:2]))
    if scale < 1.0:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return out


def make_sheet(overlays: list[Path], out_path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    if not overlays:
        return
    thumb = 420
    label = 28
    cols = len(overlays)
    sheet = Image.new("RGB", (thumb * cols, thumb + label), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for i, path in enumerate(overlays):
        im = Image.open(path).convert("RGB")
        im.thumbnail((thumb, thumb))
        x = i * thumb + (thumb - im.width) // 2
        y = (thumb - im.height) // 2
        sheet.paste(im, (x, y))
        draw.text((i * thumb + 6, thumb + 4), path.stem, fill="black", font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate object masks and mask QA.")
    parser.add_argument("--input", default="images", help="root directory containing item-pXX folders")
    parser.add_argument("--out", default="runs/segment", help="output directory")
    parser.add_argument("--groups", default=None, help="comma-separated group ids")
    parser.add_argument("--config", default=None, help="optional JSON file overriding default thresholds")
    args = parser.parse_args()

    input_root = Path(args.input).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve()
    if not input_root.is_dir():
        print(f"error: input directory not found: {input_root}", file=sys.stderr)
        return 2

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        for section, values in override.items():
            config.setdefault(section, {}).update(values)

    wanted = {s.strip() for s in args.groups.split(",") if s.strip()} if args.groups else None
    groups_out: list[dict[str, Any]] = []
    for group_dir in sorted(input_root.iterdir()):
        if not group_dir.is_dir():
            continue
        if wanted is not None and group_dir.name not in wanted:
            continue
        views = sorted(p for p in group_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not views:
            continue
        group_out_dir = out_root / group_dir.name
        group_out_dir.mkdir(parents=True, exist_ok=True)
        view_records: list[dict[str, Any]] = []
        overlay_paths: list[Path] = []
        for path in views:
            img = load_image(path)
            if img is None:
                view_records.append(
                    {
                        "view": path.stem,
                        "image_path": str(path.relative_to(input_root)),
                        "mask_path": None,
                        "overlay_path": None,
                        "quality": {"tier": "fail", "flags": ["fail:read_error"]},
                        "object": {},
                    }
                )
                continue
            mask, metrics = segment_image(img, config)
            flags: list[str] = []
            if metrics["area_px"] == 0:
                flags.append("fail:empty_mask")
            elif metrics["area_ratio"] < float(config["mask_qa"]["min_area_ratio"]):
                flags.append(f"fail:mask_too_small:{metrics['area_ratio']}")
            if metrics["solidity"] and metrics["solidity"] < float(
                config["mask_qa"]["solidity_conditional"]
            ):
                flags.append(f"conditional:low_solidity:{metrics['solidity']}")
            if metrics["specular_unmasked_ratio"] > float(
                config["mask_qa"]["specular_area_ratio_conditional"]
            ):
                flags.append(
                    f"conditional:specular_gap:{metrics['specular_unmasked_ratio']}"
                )
            tier = tier_from_flags(flags)

            mask_path = group_out_dir / f"{path.stem}-mask.png"
            cv2.imwrite(str(mask_path), (mask.astype(np.uint8) * 255))
            overlay = render_overlay(img, mask, metrics["bbox"], config)
            overlay_path = group_out_dir / f"{path.stem}-overlay.jpg"
            cv2.imwrite(str(overlay_path), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
            overlay_paths.append(overlay_path)

            view_records.append(
                {
                    "view": path.stem,
                    "image_path": str(path.relative_to(input_root)),
                    "mask_path": str(mask_path.relative_to(out_root)),
                    "overlay_path": str(overlay_path.relative_to(out_root)),
                    "quality": {"tier": tier, "flags": flags},
                    "object": {k: v for k, v in metrics.items() if k not in {"otsu_threshold", "threshold_used"}},
                }
            )

        make_sheet(overlay_paths, group_out_dir / "sheet.jpg")
        tier_counts = {"pass": 0, "conditional": 0, "fail": 0}
        for v in view_records:
            tier_counts[v["quality"]["tier"]] += 1
        groups_out.append(
            {
                "group_id": group_dir.name,
                "view_count": len(view_records),
                "quality": {
                    "tier": "fail" if tier_counts["fail"] else ("conditional" if tier_counts["conditional"] else "pass"),
                    "view_tiers": tier_counts,
                },
                "views": view_records,
            }
        )

    if not groups_out:
        print(f"error: no image groups found under {input_root}", file=sys.stderr)
        return 1

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "config": config,
        "groups": groups_out,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "segment.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    for g in groups_out:
        print(f"{g['group_id']}: {g['quality']['tier']} {g['quality']['view_tiers']}")
        for v in g["views"]:
            if v["quality"]["tier"] != "pass":
                print(f"  {v['view']}: {v['quality']['tier']} {'; '.join(v['quality']['flags'])}")
    print(f"wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
