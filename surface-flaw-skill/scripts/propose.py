#!/usr/bin/env python3
"""Merge host-agent proposals into an existing candidate run.

The deterministic stages can miss low-contrast defects. The host agent scans the
original views and writes a rough box for every defect that has no candidate.
This script measures each proposal inside its ROI (line morphology + Hough for
`type_hint: line`, Otsu brightness segmentation for `type_hint: blob`) and
appends a candidate with `source: agent_proposal` and `provenance: agent`.
Base candidate ids are preserved; proposals use a -pN suffix, so judgments
already written for base candidates stay valid.

Usage:
  python3 surface-flaw-skill/scripts/propose.py \
    --input images --segment runs/segment \
    --candidates runs/candidates/candidates.json \
    --proposals runs/candidates/agent_proposals.json \
    --out runs/candidates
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

from candidates import (
    DEFAULT_CONFIG,
    LINE_MORPHS,
    build_questions,
    crop_candidate,
    iou,
    line_response,
    load_image,
    make_sheet,
)

LINE_TYPES = {"scratch", "scuff", "crack"}
BLOB_TYPES = {"chip", "missing_material", "dent", "contamination", "other", "blob"}


def interior_mask(mask: np.ndarray, object_d: float, config: dict[str, Any]) -> np.ndarray:
    """Mask minus a thin band at the silhouette.

    ROI Hough ranks by length, and a part outline is long and perfectly
    supported, so a faint scratch next to a rim loses to it. Suppressing the
    outermost band leaves the scratch as the longest supported line. The band is
    thin on purpose (1% of D, 4-12 px): defects that sit on the rim are blob-type
    and are measured by `measure_blob`, not here.
    """
    cfg = config.get("line_measure") or {}
    if not cfg.get("boundary_suppress", True):
        return np.ones_like(mask, dtype=bool)
    if object_d and object_d > 0:
        band = int(round(float(cfg.get("band_ratio", 0.01)) * object_d))
        band = max(int(cfg.get("band_min", 4)), min(int(cfg.get("band_max", 12)), band))
    else:
        band = int(cfg.get("band_min", 4))
    dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    return dist > float(band)


# Blob proposals are measured by brightness-difference segmentation inside the
# proposal ROI. Ratios are relative to the ROI area, so a component that fills
# the whole ROI (e.g. the background) is rejected. The object mask is preferred,
# but the ROI is always kept as a fallback gate: a missing-material void is often
# excluded from the mask itself, so the void may only be measurable against the
# ROI. Between components that both contain the box center, the mask gate wins.
BLOB_MEASURE_DEFAULTS: dict[str, Any] = {
    "min_area_ratio": 0.005,
    "max_area_ratio": 0.50,
    "mask_dilate_ratio": 0.05,
    "min_contrast": 5.0,
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalize_type(value: str | None) -> str:
    value = (value or "line").strip().lower().replace("-", "_")
    if value in LINE_TYPES or value == "line":
        return "line"
    if value in BLOB_TYPES:
        return "blob"
    raise ValueError(f"unsupported type_hint: {value!r}")


def _corridor(binary: np.ndarray, resp: np.ndarray, p: tuple[float, float], q: tuple[float, float]):
    length = math.hypot(q[0] - p[0], q[1] - p[1])
    angle = math.atan2(q[1] - p[1], q[0] - p[0])
    nx, ny = -math.sin(angle), math.cos(angle)
    count = 0
    score = 0.0
    steps = max(2, int(length))
    for t in np.linspace(0.0, 1.0, steps):
        cx = p[0] + (q[0] - p[0]) * t
        cy = p[1] + (q[1] - p[1]) * t
        for off in (-2, -1, 0, 1, 2):
            xx = int(round(cx + nx * off))
            yy = int(round(cy + ny * off))
            if 0 <= yy < binary.shape[0] and 0 <= xx < binary.shape[1]:
                if binary[yy, xx]:
                    count += 1
                score = max(score, float(resp[yy, xx]))
    return count, score, length, math.degrees(angle) % 180.0


def measure_line(
    gray: np.ndarray,
    mask: np.ndarray,
    bbox: list[int],
    config: dict[str, Any],
    object_d: float = 0.0,
) -> dict[str, Any] | None:
    """Find the best supported line segment inside the proposal ROI.

    Returns measured geometry in original-image coordinates, or None when the
    ROI has no supported line (the caller then emits a box-only candidate).
    """
    x, y, w, h = bbox
    pad = max(20, int(round(0.25 * max(w, h))))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(gray.shape[1], x + w + pad)
    y1 = min(gray.shape[0], y + h + pad)
    roi = gray[y0:y1, x0:x1]
    roi_mask = mask[y0:y1, x0:x1] > 0
    if not np.any(roi_mask):
        return None

    roi_interior = interior_mask(mask, object_d, config)[y0:y1, x0:x1]
    line_mask = roi_mask & roi_interior
    if int(line_mask.sum()) < 200:
        # Nearly all of this ROI is rim (thin part or small object): fall back to
        # the full mask rather than refusing to measure.
        line_mask = roi_mask

    best: tuple[tuple[float, float], dict[str, Any]] | None = None
    for morph_name in ("tophat", "blackhat"):
        response = line_response(roi, config, morph_name)
        valid = response[line_mask]
        if valid.size == 0:
            continue
        for pct in (98.0, 98.5, 99.0, 99.3):
            threshold = float(np.percentile(valid, pct))
            binary = ((response > threshold) & line_mask).astype(np.uint8) * 255
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            lines = cv2.HoughLinesP(
                binary,
                1,
                np.pi / 180.0,
                threshold=8,
                minLineLength=25,
                maxLineGap=45,
            )
            if lines is None:
                continue
            for line in lines[:, 0]:
                p = (float(line[0]), float(line[1]))
                q = (float(line[2]), float(line[3]))
                length = math.hypot(q[0] - p[0], q[1] - p[1])
                if length < 25:
                    continue
                n = 30
                xs = np.linspace(p[0], q[0], n)
                ys = np.linspace(p[1], q[1], n)
                support = float(
                    (
                        binary[
                            np.clip(ys.astype(int), 0, binary.shape[0] - 1),
                            np.clip(xs.astype(int), 0, binary.shape[1] - 1),
                        ]
                        > 0
                    ).mean()
                )
                if support < 0.25:
                    continue
                area, score, length, angle = _corridor(binary, response, p, q)
                width = area / max(length, 1.0)
                if width > 6.0 or area == 0:
                    continue
                mx = (p[0] + q[0]) / 2.0 + x0
                my = (p[1] + q[1]) / 2.0 + y0
                # Prefer a segment whose midpoint is inside the agent's box, but
                # keep a supported segment in the margin as a fallback. Support
                # is already gated above; ranking by length*support favors short
                # solid edges (rims, seams) over a long fragmented scratch.
                inside = x <= mx <= x + w and y <= my <= y + h
                rank = (1.0 if inside else 0.0, length)
                sx0 = int(max(0, min(p[0], q[0]) + x0)) - 6
                sy0 = int(max(0, min(p[1], q[1]) + y0)) - 6
                sx1 = int(min(gray.shape[1], max(p[0], q[0]) + x0)) + 6
                sy1 = int(min(gray.shape[0], max(p[1], q[1]) + y0)) + 6
                sx0, sy0 = max(0, sx0), max(0, sy0)
                candidate = {
                    "bbox": [sx0, sy0, sx1 - sx0, sy1 - sy0],
                    "polarity": LINE_MORPHS[morph_name][1],
                    "source": "agent_proposal",
                    "score": round(score, 4),
                    "area_px": int(area),
                    "skeleton_length_px": round(length, 1),
                    "width_px": round(width, 2),
                    "equivalent_diameter_px": round(math.sqrt(4.0 * area / math.pi), 2),
                    "angle_abs_deg": round(angle, 1),
                    "type_hint": "line",
                    "measure_status": "roi_hough",
                }
                if best is None or rank > best[0]:
                    best = (rank, candidate)
    return best[1] if best else None


def _blob_search_gates(
    roi_mask: np.ndarray, roi_shape: tuple[int, int], config: dict[str, Any]
) -> list[tuple[str, np.ndarray]]:
    """Return (gate_name, usable_pixels) pairs, most specific first.

    The object mask is the preferred gate, but the ROI is always appended as a
    fallback. A missing-material void is often excluded from the background-
    difference mask, so it may only be measurable against the ROI; containing
    the box center still outranks the gate, and the mask wins ties through
    ``gate_rank`` in ``measure_blob``.
    """
    gates: list[tuple[str, np.ndarray]] = []
    if np.any(roi_mask):
        side = max(1, int(round(float(config["mask_dilate_ratio"]) * max(roi_shape))))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * side + 1, 2 * side + 1))
        dilated = cv2.dilate(roi_mask.astype(np.uint8), kernel) > 0
        gates.append(("mask", dilated))
    gates.append(("roi", np.ones(roi_shape, dtype=bool)))
    return gates


def measure_blob(
    gray: np.ndarray,
    mask: np.ndarray,
    bbox: list[int],
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Segment the defect blob inside the proposal ROI by Otsu brightness split.

    The agent box only localizes the flaw; the measured geometry comes from the
    connected component that contains (or is closest to) the box center. Areas
    outside ``min_area_ratio``..``max_area_ratio`` of the ROI are discarded so a
    background segment cannot be reported as a blob. Returns original-image
    coordinates, or None when the ROI has no valid component (box-only fallback).
    """
    cfg = dict(BLOB_MEASURE_DEFAULTS)
    cfg.update(config.get("blob_measure") or {})

    x, y, w, h = bbox
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None
    roi_mask = mask[y0:y1, x0:x1] > 0
    roi_area = float(roi.size)
    min_area = float(cfg["min_area_ratio"]) * roi_area
    max_area = float(cfg["max_area_ratio"]) * roi_area

    threshold, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = roi < threshold
    if not dark.any():
        # Otsu returns the lower level itself on a two-level ROI, so "<" selects
        # nothing. Include the threshold value to keep the dark class measurable.
        dark = roi <= threshold
    binaries = (
        ("dark", dark),
        ("bright", roi > threshold),
    )
    center = (roi.shape[0] / 2.0, roi.shape[1] / 2.0)  # (row, col) in ROI coordinates

    best: tuple[tuple[Any, ...], str, str, np.ndarray, float] | None = None
    for gate_name, gate in _blob_search_gates(roi_mask, roi.shape, cfg):
        gate_values = roi[gate]
        if gate_values.size == 0:
            continue
        background = float(np.median(gate_values))
        for polarity, binary in binaries:
            labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
                (binary & gate).astype(np.uint8), connectivity=8
            )
            for index in range(1, labels_count):
                area = float(stats[index, cv2.CC_STAT_AREA])
                if area < min_area or area > max_area:
                    continue
                comp = labels == index
                comp_values = roi[comp]
                contrast = abs(float(np.mean(comp_values)) - background)
                if contrast < float(cfg["min_contrast"]):
                    continue
                cy, cx = center
                ri, ci = int(round(cy)), int(round(cx))
                contains = bool(
                    0 <= ri < comp.shape[0] and 0 <= ci < comp.shape[1] and comp[ri, ci]
                )
                if contains:
                    distance = 0.0
                else:
                    comp_rows, comp_cols = np.nonzero(comp)
                    distance = float(
                        np.min(np.hypot(comp_rows - cy, comp_cols - cx))
                    )
                gate_rank = 0 if gate_name == "mask" else 1
                rank = (0 if contains else 1, gate_rank, distance, -area)
                if best is None or rank < best[0]:
                    best = (rank, gate_name, polarity, comp, contrast)

    if best is None:
        return None
    _, gate_name, polarity, comp, contrast = best
    comp_rows, comp_cols = np.nonzero(comp)
    bx0, bx1 = int(comp_cols.min()), int(comp_cols.max()) + 1
    by0, by1 = int(comp_rows.min()), int(comp_rows.max()) + 1
    area = int(comp.sum())
    comp_w, comp_h = bx1 - bx0, by1 - by0
    equivalent_diameter = math.sqrt(4.0 * area / math.pi)
    return {
        "bbox": [x0 + bx0, y0 + by0, comp_w, comp_h],
        "polarity": polarity,
        "source": "agent_proposal",
        "score": round(float(contrast), 4),
        "area_px": area,
        "skeleton_length_px": round(float(max(comp_w, comp_h)), 1),
        "width_px": round(float(area) / max(comp_w, comp_h, 1), 2),
        "equivalent_diameter_px": round(equivalent_diameter, 2),
        "angle_abs_deg": None,
        "type_hint": "blob",
        "measure_status": "roi_blob",
        "blob_method": "gray_otsu",
        "mask_gate": gate_name,
    }


def box_only(bbox: list[int], type_hint: str) -> dict[str, Any]:
    x, y, w, h = bbox
    length = float(max(w, h))
    return {
        "bbox": [x, y, w, h],
        "polarity": None,
        "source": "agent_proposal",
        "score": 0.0,
        "area_px": 0,
        "skeleton_length_px": round(length, 1),
        "width_px": 0.0,
        "equivalent_diameter_px": 0.0,
        "angle_abs_deg": None,
        "type_hint": type_hint,
        "measure_status": "box_only",
    }


def add_measure(candidate: dict[str, Any], object_d: float) -> None:
    length = float(candidate["skeleton_length_px"])
    area = int(candidate["area_px"])
    ed = float(candidate["equivalent_diameter_px"])
    candidate["measure"] = {
        "area_px": area,
        "skeleton_length_px": round(length, 1),
        "width_px": round(float(candidate["width_px"]), 2),
        "equivalent_diameter_px": round(ed, 2),
        "size_ratio_line": round(length / object_d, 5) if object_d else None,
        "size_ratio_blob": round(ed / object_d, 5) if object_d else None,
        "min_defect_px": area,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure host-agent proposals and merge them into a candidate run.")
    parser.add_argument("--input", default="images", help="root directory containing item-pXX folders")
    parser.add_argument("--segment", default="runs/segment", help="segment run directory")
    parser.add_argument("--candidates", default="runs/candidates/candidates.json")
    parser.add_argument("--proposals", required=True, help="agent_proposals.json")
    parser.add_argument("--out", default=None, help="candidate output directory (default: candidates.json parent)")
    parser.add_argument("--dedup-iou", type=float, default=0.50, help="skip a proposal already covered at this IoU")
    parser.add_argument("--config", default=None, help="optional JSON overriding candidate thresholds")
    args = parser.parse_args()

    candidates_path = Path(args.candidates).expanduser().resolve()
    if not candidates_path.exists():
        print(f"error: missing {candidates_path}", file=sys.stderr)
        return 2
    out_root = Path(args.out).expanduser().resolve() if args.out else candidates_path.parent
    segment_root = Path(args.segment).expanduser().resolve()
    proposals_path = Path(args.proposals).expanduser().resolve()
    if not proposals_path.exists():
        print(f"error: missing {proposals_path}", file=sys.stderr)
        return 2

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        override = load_json(Path(args.config))
        for section, values in override.items():
            if isinstance(values, dict):
                config.setdefault(section, {}).update(values)
            else:
                config[section] = values

    run = load_json(candidates_path)
    proposal_doc = load_json(proposals_path)
    proposals = proposal_doc.get("proposals")
    if not isinstance(proposals, list):
        print("error: proposals file must contain a 'proposals' list", file=sys.stderr)
        return 2
    segment = load_json(segment_root / "segment.json")
    segment_groups = {g["group_id"]: g for g in segment.get("groups", [])}

    added: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    box_only_items: list[dict[str, Any]] = []
    touched_views: set[tuple[str, str]] = set()

    for proposal in proposals:
        try:
            group_id = str(proposal["group_id"])
            view_id = str(proposal["view"])
            bbox_raw = proposal["bbox"]
            bbox = [int(v) for v in bbox_raw]
            if len(bbox) != 4:
                raise ValueError("bbox must be [x, y, w, h]")
            type_hint = normalize_type(proposal.get("type_hint") or proposal.get("type"))
        except (KeyError, TypeError, ValueError) as exc:
            print(f"error: invalid proposal {proposal!r}: {exc}", file=sys.stderr)
            return 2

        group = next((g for g in run["groups"] if g["group_id"] == group_id), None)
        if group is None:
            print(f"error: group not in candidate run: {group_id}", file=sys.stderr)
            return 2
        view = next((v for v in group["views"] if v["view"] == view_id), None)
        if view is None:
            print(f"error: view not in candidate run: {group_id}/{view_id}", file=sys.stderr)
            return 2
        seg_group = segment_groups.get(group_id) or {}
        seg_view = next((v for v in seg_group.get("views", []) if v["view"] == view_id), None)
        if seg_view is None or not seg_view.get("mask_path"):
            print(f"error: no mask for {group_id}/{view_id}", file=sys.stderr)
            return 2

        image_path = view.get("image_path") or seg_view.get("image_path")
        img = load_image(Path(args.input).expanduser().resolve() / image_path) if image_path else None
        mask = cv2.imread(str(segment_root / seg_view["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            print(f"error: cannot read image or mask for {group_id}/{view_id}", file=sys.stderr)
            return 2
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        object_d = float(seg_view.get("object", {}).get("equivalent_diameter_px", 0.0) or 0.0)
        x, y, w, h = bbox
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > img.shape[1] or y + h > img.shape[0]:
            print(
                f"error: proposal bbox {bbox} outside {group_id}/{view_id} "
                f"({img.shape[1]}x{img.shape[0]}); use original-image pixels",
                file=sys.stderr,
            )
            return 2

        existing = view.get("candidates", [])
        covered_input = [c for c in existing if iou(c["bbox"], bbox) >= args.dedup_iou]
        if covered_input:
            skipped.append(
                {
                    "group_id": group_id,
                    "view": view_id,
                    "bbox": bbox,
                    "reason": "proposal_covered_by_existing_candidate",
                    "candidate_id": covered_input[0]["candidate_id"],
                }
            )
            continue

        if type_hint == "line":
            measured = measure_line(gray, mask, bbox, config, object_d)
        else:
            measured = measure_blob(gray, mask, bbox, config)
        if measured is None:
            measured = box_only(bbox, type_hint)
            box_only_items.append({"group_id": group_id, "view": view_id, "bbox": bbox})
        measured["view"] = view_id
        measured["group_id"] = group_id
        measured["provenance"] = "agent"
        measured["evidence"] = str(proposal.get("evidence") or "")
        measured["proposal_bbox"] = bbox
        add_measure(measured, object_d)

        existing = view.get("candidates", [])
        covered = [
            c for c in existing
            if iou(c["bbox"], measured["bbox"]) >= args.dedup_iou
        ]
        if covered:
            skipped.append(
                {
                    "group_id": group_id,
                    "view": view_id,
                    "bbox": bbox,
                    "reason": "covered_by_existing_candidate",
                    "candidate_id": covered[0]["candidate_id"],
                }
            )
            continue

        idx = 1
        while any(c["candidate_id"] == f"{group_id}-{view_id}-p{idx}" for c in existing):
            idx += 1
        measured["label"] = f"{view_id}-p{idx}"
        measured["candidate_id"] = f"{group_id}-{view_id}-p{idx}"
        measured["proposal_id"] = measured["candidate_id"]
        measured["crop_path"] = f"{group_id}/{view_id}/p{idx}.jpg"
        crop_candidate(img, measured["bbox"], out_root / measured["crop_path"], config)
        existing.append(measured)
        view["candidates"] = existing
        view["candidate_count"] = len(existing)
        view["quality"] = {"tier": "pass", "flags": []}
        touched_views.add((group_id, view_id))
        added.append(
            {
                "group_id": group_id,
                "view": view_id,
                "candidate_id": measured["candidate_id"],
                "measure_status": measured["measure_status"],
                "bbox": measured["bbox"],
                "area_px": measured["area_px"],
                "skeleton_length_px": measured["skeleton_length_px"],
                "size_ratio_line": measured["measure"]["size_ratio_line"],
                "size_ratio_blob": measured["measure"]["size_ratio_blob"],
            }
        )

    for group in run["groups"]:
        group["candidate_count"] = sum(v.get("candidate_count", 0) for v in group["views"])

    for group_id, view_id in sorted(touched_views):
        group = next(g for g in run["groups"] if g["group_id"] == group_id)
        view = next(v for v in group["views"] if v["view"] == view_id)
        make_sheet(
            segment_root / group_id / f"{view_id}-overlay.jpg",
            view.get("candidates", []),
            out_root,
            out_root / group_id / f"{view_id}-sheet.jpg",
        )

    run["proposals_merged_at"] = datetime.now(timezone.utc).isoformat()
    run["proposal_source"] = str(proposals_path)
    run["proposal_summary"] = {
        "added": len(added),
        "skipped": len(skipped),
        "box_only": len(box_only_items),
    }
    candidates_path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "questions.json").write_text(
        json.dumps(build_questions(run["groups"], out_root), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_root / "proposals_report.json").write_text(
        json.dumps(
            {
                "added": added,
                "skipped": skipped,
                "box_only": box_only_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    for item in added:
        ratio = (
            item["size_ratio_blob"]
            if item["measure_status"] == "roi_blob"
            else item["size_ratio_line"]
        )
        print(
            f"added {item['candidate_id']} {item['measure_status']} "
            f"area={item['area_px']} len={item['skeleton_length_px']} ratio={ratio}"
        )
    for item in skipped:
        print(f"skipped {item['group_id']}/{item['view']} {item['reason']} -> {item['candidate_id']}")
    print(f"proposals: added={len(added)} skipped={len(skipped)} box_only={len(box_only_items)}")
    print(f"wrote {candidates_path}")
    print(f"wrote {out_root / 'questions.json'}")
    print(f"wrote {out_root / 'proposals_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
