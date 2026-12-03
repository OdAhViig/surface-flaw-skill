#!/usr/bin/env python3
"""Stage 3: generate CV defect candidates (line + blob) from segment masks.

Deterministic and offline. Candidates are hints for the host agent,
not final decisions. Coordinates are original-image coordinates.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

DEFAULT_CONFIG: dict[str, Any] = {
    "boundary_band_ratio": 0.08,
    "boundary_band_min": 8,
    "boundary_band_max": 80,
    "line": {
        # Both morphologies use the same kernel bank and per-channel threshold.
        # A dark scratch on a light part needs blackhat; a light scratch on a
        # dark part needs tophat. Each channel thresholds on its own response
        # distribution, so a strong channel cannot mask a weak one.
        #
        # Tightened for dense scratches (2026-12-05, 30 groups): 99.3 -> 98.5
        # covers 19 more truth points and loses 6 (net 62 -> 75 of 181, recall
        # 34.25% -> 41.44%) for +29 candidates (633 -> 662). The geometry limits
        # below are raised at the same time so the extra low-contrast pixels
        # survive only as narrow, elongated components; dedup merges fragments
        # more aggressively instead of emitting every piece.
        "morphs": ["blackhat", "tophat"],
        "kernel_lengths": [21, 41],
        "kernel_thickness": 3,
        "angle_step": 15,
        "threshold_percentile": 98.5,
        "min_area": 80,
        "min_major_length": 30,
        "max_minor_length": 12,
        "min_eccentricity": 0.85,
        # Boundary-band admission, measured and rejected on the 30 groups: with
        # `apply_full_mask` the 3 plate groups gained 23 truth points but 16 of
        # the 26 gains came from components whose bbox was 0.34-1.08 D^2 (a
        # 1500-1750 px "line" spanning the plate), i.e. the metric gain was an
        # artifact. With sane geometry caps (len <= 0.5 D, area <= 0.15 D^2) the
        # honest gain collapses to ~5 points for +111 candidates. Left off; the
        # flag exists so the experiment can be repeated without re-editing code.
        "apply_full_mask": False,
        "band_threshold_percentile": None,
    },
    "blob": {
        "kernel_sizes": [11, 19, 29, 39],
        "threshold_percentile": 99.5,
        "min_score": 30.0,
        "min_area": 30,
        "max_area": 3000,
        "max_aspect": 3.0,
        "min_circularity": 0.40,
        "min_solidity": 0.60,
    },
    "dedup": {
        "line_line_iou": 0.20,
        "line_containment": 0.55,
        "blob_line_iou": 0.35,
        "blob_line_containment": 0.65,
        "blob_blob_iou": 0.50,
    },
    # Absolute limits below are tuned for ~600 px objects. A 30 px line is 5% of
    # a 600 px part but 22% of a 133 px part, so on small parts the same numbers
    # keep almost nothing. Each limit is clamped down by object scale and never
    # grows above the absolute value, so large-part behaviour is unchanged.
    # Measured on the 30-group set (2026-12-05): with `enabled: true` the run went
    # from 633 to 812 candidates (+179) and 61 to 77 clean views with candidates,
    # while covering exactly the same 62/181 truth points. Small parts fail at
    # segmentation, not at the area limit, so this stays off until their masks are
    # fixed; the code path is kept for that follow-up.
    "scale": {
        "enabled": False,
        "line_area_ratio": 0.00017,
        "line_area_floor": 8,
        "line_major_ratio": 0.05,
        "line_major_floor": 6,
        "line_minor_ratio": 0.03,
        "line_minor_floor": 5,
        "blob_area_ratio": 0.0003,
        "blob_area_floor": 6,
    },
    # ROI Hough support near the object silhouette is what makes a rim win over a
    # faint scratch. Suppress a thin band around the mask before measuring lines.
    "line_measure": {
        "boundary_suppress": True,
        "band_ratio": 0.01,
        "band_min": 4,
        "band_max": 12,
    },
    "crop": {"margin_ratio": 0.35, "margin_min": 12, "margin_max": 80, "size": 320},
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


def iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def skeleton_path_length(skel: np.ndarray) -> float:
    """Longest path through an 8-connected skeleton, in pixel units.

    A plain pixel count inflates length on thick/noisy ridges (branches and
    diagonal stair-steps). The longest path is a stable proxy for a scratch.
    """
    import heapq

    coords = np.argwhere(skel)
    if coords.size == 0:
        return 0.0
    index = {tuple(p): i for i, p in enumerate(coords.tolist())}
    neighbors: list[list[tuple[int, float]]] = [[] for _ in range(len(coords))]
    for (r, c), i in index.items():
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                j = index.get((r + dr, c + dc))
                if j is not None:
                    neighbors[i].append((j, math.sqrt(2.0) if dr and dc else 1.0))

    def farthest(start: int) -> tuple[int, float]:
        dist = {start: 0.0}
        heap = [(0.0, start)]
        best_node, best_dist = start, 0.0
        while heap:
            d, node = heapq.heappop(heap)
            if d > dist.get(node, float("inf")):
                continue
            if d > best_dist:
                best_node, best_dist = node, d
            for nxt, weight in neighbors[node]:
                nd = d + weight
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    heapq.heappush(heap, (nd, nxt))
        return best_node, best_dist

    start_node = next((i for i, n in enumerate(neighbors) if len(n) == 1), 0)
    a, _ = farthest(start_node)
    _, length = farthest(a)
    return float(length)


def line_kernel(length: int, thickness: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.uint8)
    cv2.line(k, (0, length // 2), (length - 1, length // 2), 1, thickness)
    m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    return cv2.warpAffine(k, m, (length, length), flags=cv2.INTER_NEAREST, borderValue=0)


def mask_pca_angle(mask: np.ndarray) -> float:
    """Angle of the object's major axis in OpenCV convention (degrees, mod 180)."""
    binary = (mask > 0).astype(np.uint8)
    moments = cv2.moments(binary, binaryImage=True)
    if moments["m00"] == 0:
        return 0.0
    mu20 = moments["mu20"] / moments["m00"]
    mu02 = moments["mu02"] / moments["m00"]
    mu11 = moments["mu11"] / moments["m00"]
    angle = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    return math.degrees(angle) % 180.0


def boundary_band(object_d: float, fallback_side: int, config: dict[str, Any]) -> int:
    # Scale the excluded rim with object size, not image size: large metal plates
    # have thick rolled edges whose black-hat response dwarfs real scratches.
    base = object_d if object_d > 0 else float(fallback_side)
    band = int(round(float(config["boundary_band_ratio"]) * base))
    return int(np.clip(band, config["boundary_band_min"], config["boundary_band_max"]))


def scale_area(
    absolute: float, ratio_key: str, floor_key: str, object_d: float, config: dict[str, Any]
) -> float:
    """Object-relative area limit, capped at the absolute (large-object) value."""
    scale = config.get("scale") or {}
    if not scale.get("enabled", False) or object_d <= 0:
        return float(absolute)
    return float(
        max(float(scale[floor_key]), min(float(absolute), float(scale[ratio_key]) * object_d**2))
    )


def scale_length(
    absolute: float, ratio_key: str, floor_key: str, object_d: float, config: dict[str, Any]
) -> float:
    """Object-relative length limit, capped at the absolute (large-object) value."""
    scale = config.get("scale") or {}
    if not scale.get("enabled", False) or object_d <= 0:
        return float(absolute)
    value = float(scale[ratio_key]) * object_d
    return float(max(float(scale[floor_key]), min(float(absolute), value)))


LINE_MORPHS = {
    "blackhat": (cv2.MORPH_BLACKHAT, "dark"),
    "tophat": (cv2.MORPH_TOPHAT, "bright"),
}


def line_response(gray: np.ndarray, config: dict[str, Any], morph_name: str) -> np.ndarray:
    """Max line-morphology response over the kernel bank for one polarity."""
    morph, _ = LINE_MORPHS[morph_name]
    cfg = config["line"]
    response = np.zeros_like(gray, dtype=np.float32)
    for length in cfg["kernel_lengths"]:
        for angle in range(0, 180, cfg["angle_step"]):
            kernel = line_kernel(int(length), int(cfg["kernel_thickness"]), angle)
            response = np.maximum(
                response, cv2.morphologyEx(gray, morph, kernel).astype(np.float32)
            )
    return response


def line_channel_candidates(
    gray: np.ndarray,
    erode_mask: np.ndarray,
    offset: tuple[int, int],
    mask_angle_deg: float,
    config: dict[str, Any],
    morph_name: str,
    object_d: float = 0.0,
    apply_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """One line polarity channel. The threshold is per-channel so a strong
    blackhat response cannot raise the bar above a weak tophat scratch."""
    _, polarity = LINE_MORPHS[morph_name]
    cfg = config["line"]
    line_min_area = scale_area(
        cfg["min_area"], "line_area_ratio", "line_area_floor", object_d, config
    )
    line_min_major = scale_length(
        cfg["min_major_length"], "line_major_ratio", "line_major_floor", object_d, config
    )
    line_max_minor = scale_length(
        cfg["max_minor_length"], "line_minor_ratio", "line_minor_floor", object_d, config
    )
    response = line_response(gray, config, morph_name)
    valid = response[erode_mask]
    if valid.size == 0:
        return []
    threshold = float(np.percentile(valid, cfg["threshold_percentile"]))
    # The boundary band is excluded from thresholding because rolled edges would
    # inflate the percentile. With `apply_full_mask`, band pixels can still become
    # candidates: `band_threshold_percentile: null` reuses the interior threshold
    # (lenient; measured to add many rim candidates for +23 plate points), a
    # number uses a stricter threshold computed from the band itself (no points
    # gained in the pilot, so it is not the default).
    if cfg.get("apply_full_mask") and apply_mask is not None:
        band = apply_mask & ~erode_mask
        band_pct = cfg.get("band_threshold_percentile")
        if band_pct is None:
            band_threshold = threshold
        else:
            band_valid = response[band]
            band_threshold = (
                float(np.percentile(band_valid, float(band_pct))) if band_valid.size else np.inf
            )
        binary = ((response > threshold) & erode_mask) | ((response > band_threshold) & band)
    else:
        binary = (response > threshold) & erode_mask
    labels = label(binary, connectivity=2)
    out: list[dict[str, Any]] = []
    for prop in regionprops(labels):
        if prop.area < line_min_area or prop.axis_major_length < line_min_major:
            continue
        if prop.axis_minor_length > line_max_minor:
            continue
        if prop.eccentricity < cfg["min_eccentricity"]:
            continue
        comp = labels == prop.label
        skel = skeletonize(comp)
        skel_len = skeleton_path_length(skel)
        if skel_len == 0:
            continue
        r0, c0, r1, c1 = prop.bbox
        x = int(offset[0] + c0)
        y = int(offset[1] + r0)
        w = int(c1 - c0)
        h = int(r1 - r0)
        # skimage orientation: CCW angle from the row axis; convert to the
        # OpenCV (x-axis, y-down) convention, then make it relative to the body.
        line_abs_deg = (90.0 - math.degrees(prop.orientation)) % 180.0
        out.append(
            {
                "source": f"line_{morph_name}_{polarity}",
                "polarity": polarity,
                "bbox": [x, y, w, h],
                "score": round(float(response[comp].max()), 4),
                "area_px": int(prop.area),
                "skeleton_length_px": round(skel_len, 1),
                "width_px": round(float(prop.area / max(skel_len, 1.0)), 2),
                "equivalent_diameter_px": round(float(math.sqrt(4.0 * prop.area / math.pi)), 2),
                "angle_abs_deg": round(line_abs_deg, 1),
                "angle_rel_deg": round((line_abs_deg - mask_angle_deg) % 180.0, 1),
            }
        )
    return out


def line_candidates(
    gray: np.ndarray,
    erode_mask: np.ndarray,
    offset: tuple[int, int],
    mask_angle_deg: float,
    config: dict[str, Any],
    object_d: float = 0.0,
    apply_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Run every configured line morphology and return the union.

    Dedup across polarities happens later in `dedup`: one physical line often
    has both a dark and a bright edge, and only the stronger response should
    survive.
    """
    out: list[dict[str, Any]] = []
    for morph_name in config["line"].get("morphs", ["blackhat"]):
        if morph_name not in LINE_MORPHS:
            raise ValueError(f"unknown line morphology: {morph_name}")
        out.extend(
            line_channel_candidates(
                gray, erode_mask, offset, mask_angle_deg, config, morph_name, object_d, apply_mask
            )
        )
    return out


def blob_candidates(
    gray: np.ndarray,
    erode_mask: np.ndarray,
    offset: tuple[int, int],
    config: dict[str, Any],
    object_d: float = 0.0,
) -> list[dict[str, Any]]:
    cfg = config["blob"]
    blob_min_area = scale_area(
        cfg["min_area"], "blob_area_ratio", "blob_area_floor", object_d, config
    )
    out: list[dict[str, Any]] = []
    for kind, morph, polarity in (
        ("tophat", cv2.MORPH_TOPHAT, "bright"),
        ("blackhat", cv2.MORPH_BLACKHAT, "dark"),
    ):
        response = np.zeros_like(gray, dtype=np.float32)
        for size in cfg["kernel_sizes"]:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(size), int(size)))
            response = np.maximum(response, cv2.morphologyEx(gray, morph, kernel).astype(np.float32))
        valid = response[erode_mask]
        if valid.size == 0:
            continue
        threshold = float(np.percentile(valid, cfg["threshold_percentile"]))
        binary = (response > threshold) & erode_mask
        labels = label(binary, connectivity=2)
        for prop in regionprops(labels):
            if prop.area < blob_min_area or prop.area > cfg["max_area"]:
                continue
            if prop.solidity < cfg["min_solidity"]:
                continue
            perimeter = float(prop.perimeter)
            circularity = (
                4.0 * math.pi * prop.area / (perimeter * perimeter) if perimeter > 0 else 0.0
            )
            if circularity < cfg["min_circularity"]:
                continue
            r0, c0, r1, c1 = prop.bbox
            w = int(c1 - c0)
            h = int(r1 - r0)
            if max(w, h) / max(1, min(w, h)) > cfg["max_aspect"]:
                continue
            score = float(response[labels == prop.label].max())
            if score < cfg["min_score"]:
                continue
            comp = labels == prop.label
            skel_len = skeleton_path_length(skeletonize(comp))
            x = int(offset[0] + c0)
            y = int(offset[1] + r0)
            out.append(
                {
                    "source": f"blob_{kind}_{polarity}",
                    "polarity": polarity,
                    "bbox": [x, y, w, h],
                    "score": round(score, 4),
                    "area_px": int(prop.area),
                    "skeleton_length_px": round(skel_len, 1),
                    "width_px": round(float(prop.area / max(skel_len, 1.0)), 2),
                    "equivalent_diameter_px": round(float(math.sqrt(4.0 * prop.area / math.pi)), 2),
                    "circularity": round(circularity, 3),
                    "angle_abs_deg": None,
                    "angle_rel_deg": None,
                }
            )
    return out


def containment(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    smaller = min(aw * ah, bw * bh)
    return float(inter / smaller) if smaller > 0 else 0.0


def dedup(candidates: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    cfg = config["dedup"]
    lines = sorted(
        [c for c in candidates if c["source"].startswith("line_")],
        key=lambda c: c["score"],
        reverse=True,
    )
    kept_lines: list[dict[str, Any]] = []
    for line in lines:
        if any(
            iou(line["bbox"], other["bbox"]) >= cfg["line_line_iou"]
            or containment(line["bbox"], other["bbox"]) >= cfg["line_containment"]
            for other in kept_lines
        ):
            continue
        kept_lines.append(line)

    blobs = sorted(
        [c for c in candidates if c["source"].startswith("blob_")],
        key=lambda c: c["score"],
        reverse=True,
    )
    kept_blobs: list[dict[str, Any]] = []
    for blob in blobs:
        if any(
            iou(blob["bbox"], line["bbox"]) >= cfg["blob_line_iou"]
            or containment(blob["bbox"], line["bbox"]) >= cfg["blob_line_containment"]
            for line in kept_lines
        ):
            continue
        if any(iou(blob["bbox"], other["bbox"]) >= cfg["blob_blob_iou"] for other in kept_blobs):
            continue
        kept_blobs.append(blob)
    return kept_lines + kept_blobs


def crop_candidate(
    img: np.ndarray, bbox: list[int], out_path: Path, config: dict[str, Any]
) -> None:
    h, w = img.shape[:2]
    x, y, bw, bh = bbox
    margin = int(round(float(config["crop"]["margin_ratio"]) * max(bw, bh)))
    margin = int(np.clip(margin, config["crop"]["margin_min"], config["crop"]["margin_max"]))
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(w, x + bw + margin), min(h, y + bh + margin)
    crop = img[y0:y1, x0:x1].copy()
    cv2.rectangle(crop, (x - x0, y - y0), (x - x0 + bw, y - y0 + bh), (0, 255, 0), 2)
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    pad_top = (side - ch) // 2
    pad_bottom = side - ch - pad_top
    pad_left = (side - cw) // 2
    pad_right = side - cw - pad_left
    crop = cv2.copyMakeBorder(
        crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    size = int(config["crop"]["size"])
    if side != size:
        interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
        crop = cv2.resize(crop, (size, size), interpolation=interp)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])


def make_sheet(
    context_path: Path, candidates: list[dict[str, Any]], crop_root: Path, out_path: Path
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    cols, tile, label = 4, 160, 22
    rows = max(1, math.ceil(len(candidates) / cols))
    context_size = 380
    sheet_w = max(context_size, cols * tile)
    sheet_h = context_size + label + rows * (tile + label)
    sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    if context_path.exists():
        ctx = Image.open(context_path).convert("RGB")
        ctx.thumbnail((context_size, context_size))
        sheet.paste(ctx, ((sheet_w - ctx.width) // 2, 0))
        draw.text(((sheet_w - ctx.width) // 2 + 4, context_size + 2), "context", fill="black", font=font)
    for i, c in enumerate(candidates):
        col = i % cols
        row = i // cols
        x = col * tile
        y = context_size + label + row * (tile + label)
        tile_path = crop_root / c["crop_path"]
        if tile_path.exists():
            im = Image.open(tile_path).convert("RGB")
            im.thumbnail((tile, tile))
            sheet.paste(im, (x + (tile - im.width) // 2, y))
        draw.text((x + 4, y + tile + 2), c.get("label", c["candidate_id"]), fill="black", font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=90)


def build_questions(groups: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    questions: list[dict[str, Any]] = []
    views: list[dict[str, Any]] = []
    for group in groups:
        for view in group["views"]:
            candidates = view.get("candidates", [])
            view_questions = []
            for c in candidates:
                q = {
                    "candidate_id": c["candidate_id"],
                    "label": c["label"],
                    "group_id": group["group_id"],
                    "view": view["view"],
                    "image": view.get("image_path"),
                    "sheet": f"{group['group_id']}/{view['view']}-sheet.jpg",
                    "crop": c["crop_path"],
                    "bbox": c["bbox"],
                    "source": c["source"],
                    "type_hint": c["type_hint"],
                    "polarity": c["polarity"],
                    "score": c["score"],
                    "measure": c["measure"],
                }
                questions.append(q)
                view_questions.append(c["candidate_id"])
            views.append(
                {
                    "group_id": group["group_id"],
                    "view": view["view"],
                    "image": view.get("image_path"),
                    "sheet": f"{group['group_id']}/{view['view']}-sheet.jpg",
                    "candidate_ids": view_questions,
                }
            )
    return {
        "instructions": (
            "Read each view sheet (context image plus numbered candidate crops). "
            "For every candidate_id, decide whether it is a real surface defect or a normal "
            "object feature (reflection, edge, seam, texture, blur). Judge from the crop, "
            "not from type_hint. Write every judgment to judgments.json; do not omit or add "
            "candidate ids. Use confidence 0..1; if uncertain, use a low confidence rather "
            "than guessing high."
        ),
        "allowed": {
            "is_defect": [True, False],
            "type": [
                "scratch",
                "scuff",
                "crack",
                "chip",
                "missing_material",
                "dent",
                "contamination",
                "other",
                "none",
            ],
            "reason_if_not_defect": ["reflection", "edge", "seam", "texture", "blur", "other"],
            "confidence": "number in [0, 1]",
        },
        "answer_file": str(out_root / "judgments.json"),
        "answer_schema": {
            "judgments": [
                {
                    "candidate_id": "<id>",
                    "is_defect": True,
                    "type": "scratch",
                    "confidence": 0.8,
                    "reason": "",
                    "evidence": "short free-text note",
                }
            ]
        },
        "views": views,
        "questions": questions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CV defect candidates from masks.")
    parser.add_argument("--input", default="images", help="root directory containing item-pXX folders")
    parser.add_argument("--segment", default="runs/segment", help="directory containing segment.json")
    parser.add_argument("--out", default="runs/candidates", help="output directory")
    parser.add_argument("--groups", default=None, help="comma-separated group ids")
    parser.add_argument("--config", default=None, help="optional JSON file overriding default thresholds")
    args = parser.parse_args()

    input_root = Path(args.input).expanduser().resolve()
    segment_root = Path(args.segment).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve()
    segment_json = segment_root / "segment.json"
    if not segment_json.exists():
        print(f"error: missing {segment_json}", file=sys.stderr)
        return 2
    segment = json.loads(segment_json.read_text(encoding="utf-8-sig"))

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        for section, values in override.items():
            if isinstance(values, dict):
                config.setdefault(section, {}).update(values)
            else:
                config[section] = values

    wanted = {s.strip() for s in args.groups.split(",") if s.strip()} if args.groups else None
    groups_out: list[dict[str, Any]] = []
    for group in segment["groups"]:
        group_id = group["group_id"]
        if wanted is not None and group_id not in wanted:
            continue
        group_out_dir = out_root / group_id
        group_out_dir.mkdir(parents=True, exist_ok=True)
        views_out: list[dict[str, Any]] = []
        for view in group["views"]:
            view_id = view["view"]
            image_path = input_root / view["image_path"]
            mask_path = segment_root / view["mask_path"] if view.get("mask_path") else None
            if mask_path is None or not mask_path.exists():
                views_out.append(
                    {"view": view_id, "quality": {"tier": "fail", "flags": ["fail:missing_mask"]}, "candidates": []}
                )
                continue
            img = load_image(image_path)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                views_out.append(
                    {"view": view_id, "quality": {"tier": "fail", "flags": ["fail:read_error"]}, "candidates": []}
                )
                continue

            m = mask > 0
            ys, xs = np.nonzero(m)
            if ys.size == 0:
                views_out.append(
                    {"view": view_id, "quality": {"tier": "fail", "flags": ["fail:empty_mask"]}, "candidates": []}
                )
                continue
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            pad = 30
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(img.shape[1], x1 + pad), min(img.shape[0], y1 + pad)
            roi = img[y0:y1, x0:x1]
            mroi = m[y0:y1, x0:x1]
            try:
                object_d = float(view.get("object", {}).get("equivalent_diameter_px", 0.0))
            except (TypeError, ValueError):
                object_d = 0.0
            band = boundary_band(object_d, min(roi.shape[:2]), config)
            erode_mask = (
                cv2.erode(
                    mroi.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1)),
                )
                > 0
            )
            if not np.any(erode_mask):
                views_out.append(
                    {"view": view_id, "quality": {"tier": "fail", "flags": ["fail:mask_too_thin"]}, "candidates": []}
                )
                continue
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            mask_angle_deg = mask_pca_angle(m)
            lines = line_candidates(gray, erode_mask, (x0, y0), mask_angle_deg, config, object_d, mroi)
            blobs = blob_candidates(gray, erode_mask, (x0, y0), config, object_d)
            candidates = dedup(lines + blobs, config)
            candidates.sort(key=lambda c: (c["source"].split("_")[0], -c["score"]))

            for idx, c in enumerate(candidates, start=1):
                c["label"] = f"{view_id}-c{idx}"
                c["candidate_id"] = f"{group_id}-{c['label']}"
                c["view"] = view_id
                c["group_id"] = group_id
                c["crop_path"] = str(
                    (group_out_dir / view_id / f"c{idx}.jpg").relative_to(out_root)
                )
                crop_candidate(img, c["bbox"], out_root / c["crop_path"], config)
                c["type_hint"] = "line" if c["source"].startswith("line_") else "blob"
                c["measure"] = {
                    "area_px": c["area_px"],
                    "skeleton_length_px": c["skeleton_length_px"],
                    "width_px": c["width_px"],
                    "equivalent_diameter_px": c["equivalent_diameter_px"],
                    "size_ratio_line": round(c["skeleton_length_px"] / object_d, 5) if object_d else None,
                    "size_ratio_blob": round(c["equivalent_diameter_px"] / object_d, 5) if object_d else None,
                    "min_defect_px": c["area_px"],
                }
            views_out.append(
                {
                    "view": view_id,
                    "image_path": view.get("image_path"),
                    "quality": {"tier": "pass" if candidates else "conditional", "flags": [] if candidates else ["no_candidates"]},
                    "candidate_count": len(candidates),
                    "candidates": candidates,
                }
            )
            make_sheet(
                segment_root / group_id / f"{view_id}-overlay.jpg",
                candidates,
                out_root,
                group_out_dir / f"{view_id}-sheet.jpg",
            )

        groups_out.append(
            {
                "group_id": group_id,
                "views": views_out,
                "candidate_count": sum(v.get("candidate_count", 0) for v in views_out),
            }
        )

    if not groups_out:
        print(f"error: no groups selected", file=sys.stderr)
        return 1
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "segment_root": str(segment_root),
        "config": config,
        "groups": groups_out,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / "candidates.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    questions_path = out_root / "questions.json"
    questions_path.write_text(
        json.dumps(build_questions(groups_out, out_root), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for group in groups_out:
        print(f"{group['group_id']}: candidates={group['candidate_count']}")
        for view in group["views"]:
            print(f"  {view['view']}: {view.get('candidate_count', 0)} {view['quality']['flags']}")
    print(f"wrote {json_path}")
    print(f"wrote {questions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
