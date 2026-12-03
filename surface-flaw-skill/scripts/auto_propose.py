#!/usr/bin/env python3
"""Script-side auto proposals for low-contrast line defects.

The default line threshold can miss faint scratches (e.g. item-p11): their
response fluctuates around the global percentile and breaks into fragments.
This stage is on by default in pipeline.py and scans each view's object surface
with a local z-score (CFAR) of the same blackhat/tophat line response, takes a
few seed ROIs, and measures each seed with the ROI Hough from propose.py.
Existing -cN candidates and judgments are untouched; new candidates use -aN
ids, source=auto_proposal, provenance=script.

Views with object D below --min-d are skipped: on very small parts, part edges
and pins dominate the seeds and the added candidates are mostly false.
Views with D below --small-d use a smaller z-window and lower threshold, which
keeps faint lines on small-but-measurable parts in scope.

Usage:
  python3 surface-flaw-skill/scripts/auto_propose.py \
    --input images --segment runs/segment \
    --candidates runs/candidates/candidates.json --out runs/candidates
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from candidates import (
    DEFAULT_CONFIG,
    boundary_band,
    build_questions,
    crop_candidate,
    line_response,
    load_image,
    make_sheet,
)
from propose import add_measure, measure_line


def overlap_min(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(1, min(aw * ah, bw * bh))


def build_erode(img: np.ndarray, mask: np.ndarray, object_d: float, config: dict):
    m = mask > 0
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = 30
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(img.shape[1], x1 + pad), min(img.shape[0], y1 + pad)
    roi = img[y0:y1, x0:x1]
    mroi = m[y0:y1, x0:x1]
    band = boundary_band(object_d, min(roi.shape[:2]), config)
    erode = cv2.erode(
        mroi.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1)),
    ) > 0
    return roi, mroi, erode, (x0, y0)


def local_z_response(gray: np.ndarray, erode: np.ndarray, window: int, config: dict) -> np.ndarray:
    """Local z-score of the line response, restricted to the eroded object."""
    zm = np.zeros_like(gray, dtype=np.float32)
    valid = erode.astype(np.float32)
    n = cv2.boxFilter(valid, -1, (window, window), normalize=False, borderType=cv2.BORDER_REFLECT)
    for morph in ("blackhat", "tophat"):
        resp = line_response(gray, config, morph)
        s = cv2.boxFilter(resp * valid, -1, (window, window), normalize=False, borderType=cv2.BORDER_REFLECT)
        s2 = cv2.boxFilter(resp * resp * valid, -1, (window, window), normalize=False, borderType=cv2.BORDER_REFLECT)
        mean = s / np.maximum(n, 1)
        var = s2 / np.maximum(n, 1) - mean * mean
        z = (resp - mean) / np.sqrt(np.maximum(var, 1.0))
        z[~erode] = 0
        zm = np.maximum(zm, z.astype(np.float32))
    return zm


def find_seeds(
    zm: np.ndarray,
    offset: tuple[int, int],
    object_d: float,
    seed_ratio: float,
    max_seeds: int,
    z_threshold: float,
    sigma: float,
) -> list[tuple[int, int, int, float]]:
    sm = cv2.GaussianBlur(zm, (0, 0), sigma)
    size = int(np.clip(seed_ratio * object_d, 60, 120))
    dil = cv2.dilate(sm, np.ones((size, size), np.uint8))
    pts = np.argwhere((sm >= dil - 1e-6) & (sm > z_threshold))
    pts = sorted(pts, key=lambda p: -sm[p[0], p[1]])[:max_seeds]
    out = []
    for y, x in pts:
        out.append((int(x + offset[0]), int(y + offset[1]), size, float(sm[y, x])))
    return out


def grow_measure(
    gray: np.ndarray,
    mask: np.ndarray,
    bbox: list[int],
    config: dict,
    steps: int,
    factor: float,
    object_d: float = 0.0,
) -> dict | None:
    best = measure_line(gray, mask, bbox, config, object_d)
    if best is None:
        return None
    for _ in range(steps):
        x, y, w, h = best["bbox"]
        gx, gy = int(w * factor), int(h * factor)
        nx, ny = max(0, x - gx), max(0, y - gy)
        nb = [nx, ny, min(gray.shape[1] - nx, w + 2 * gx), min(gray.shape[0] - ny, h + 2 * gy)]
        m = measure_line(gray, mask, nb, config, object_d)
        if (
            m is None
            or m["skeleton_length_px"] <= best["skeleton_length_px"]
            or overlap_min(m["bbox"], best["bbox"]) < 0.3
        ):
            break
        best = m
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description="Add script-side -aN line candidates to an existing run.")
    ap.add_argument("--input", default="images")
    ap.add_argument("--segment", default="runs/segment")
    ap.add_argument("--candidates", default="runs/candidates/candidates.json")
    ap.add_argument("--out", default=None, help="output directory (default: candidates.json parent)")
    ap.add_argument("--groups", default=None)
    ap.add_argument("--config", default=None, help="optional JSON overriding candidate thresholds")
    ap.add_argument("--z-window", type=int, default=101)
    ap.add_argument("--seed-ratio", type=float, default=0.12)
    ap.add_argument("--max-seeds", type=int, default=10, help="max seeds per view")
    ap.add_argument("--z-threshold", type=float, default=2.0)
    ap.add_argument("--sigma", type=float, default=8.0)
    ap.add_argument("--small-d", type=float, default=350.0)
    ap.add_argument("--small-z-window", type=int, default=51)
    ap.add_argument("--small-sigma", type=float, default=4.0)
    ap.add_argument("--small-z-threshold", type=float, default=1.5)
    ap.add_argument("--min-d", type=float, default=200.0, help="skip views with object D below this")
    ap.add_argument("--grow-steps", type=int, default=3)
    ap.add_argument("--grow-factor", type=float, default=0.5)
    ap.add_argument("--min-length-ratio", type=float, default=0.10, help="reject measured lines shorter than this fraction of D")
    ap.add_argument("--max-length-ratio", type=float, default=0.90, help="reject runaway lines longer than this fraction of D")
    ap.add_argument("--measure-erode", action="store_true", default=True)
    ap.add_argument("--no-measure-erode", dest="measure_erode", action="store_false")
    ap.add_argument("--dedup-overlap", type=float, default=0.50)
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args()

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
        for section, values in override.items():
            if isinstance(values, dict):
                config.setdefault(section, {}).update(values)
            else:
                config[section] = values
    in_root = Path(args.input).expanduser().resolve()
    seg_root = Path(args.segment).expanduser().resolve()
    cand_path = Path(args.candidates).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve() if args.out else cand_path.parent
    out_root.mkdir(parents=True, exist_ok=True)

    run = json.loads(cand_path.read_text(encoding="utf-8-sig"))
    seg = json.loads((seg_root / "segment.json").read_text(encoding="utf-8-sig"))
    seg_views = {
        (g["group_id"], v["view"]): v
        for g in seg["groups"]
        for v in g["views"]
    }
    wanted = {s.strip() for s in args.groups.split(",") if s.strip()} if args.groups else None

    report = {"params": vars(args), "groups": []}
    added_total = 0
    measured_total = 0
    seed_total = 0
    touched = set()
    tiny_skipped = 0

    for group in run["groups"]:
        gid = group["group_id"]
        if wanted and gid not in wanted:
            continue
        greport = {"group_id": gid, "views": [], "added": 0}
        for view in group["views"]:
            vid = view["view"]
            sv = seg_views.get((gid, vid))
            if sv is None:
                continue
            existing = view.setdefault("candidates", [])
            image_path = in_root / (view.get("image_path") or sv.get("image_path"))
            mask_path = seg_root / sv["mask_path"]
            img = load_image(image_path)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                greport["views"].append({"view": vid, "error": "read_error"})
                continue
            object_d = float(sv.get("object", {}).get("equivalent_diameter_px", 0.0) or 0.0)
            if object_d <= 0:
                greport["views"].append({"view": vid, "error": "no_object_d"})
                continue
            if object_d < args.min_d:
                tiny_skipped += 1
                greport["views"].append(
                    {"view": vid, "skipped": "tiny_object", "object_d": round(object_d, 1)}
                )
                continue
            built = build_erode(img, mask, object_d, config)
            if built is None:
                greport["views"].append({"view": vid, "error": "empty_mask"})
                continue
            roi, mroi, erode, offset = built
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            small = object_d < args.small_d
            z_window = args.small_z_window if small else args.z_window
            sigma = args.small_sigma if small else args.sigma
            z_threshold = args.small_z_threshold if small else args.z_threshold
            zm = local_z_response(gray_roi, erode, z_window, config)
            seeds = find_seeds(
                zm, offset, object_d, args.seed_ratio, args.max_seeds, z_threshold, sigma
            )
            gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            band = boundary_band(object_d, min(roi.shape[:2]), config)
            if args.measure_erode:
                dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
                measure_mask = dist > float(band)
            else:
                measure_mask = mask > 0
            min_len = max(30.0, args.min_length_ratio * object_d)
            max_len = args.max_length_ratio * object_d
            added = []
            seeds_used = 0
            measured = 0
            for sx, sy, size, score in seeds:
                seeds_used += 1
                bx = int(sx - size / 2)
                by = int(sy - size / 2)
                bw = min(size, img.shape[1] - max(0, bx))
                bh = min(size, img.shape[0] - max(0, by))
                bx, by = max(0, bx), max(0, by)
                if bw <= 5 or bh <= 5:
                    continue
                m = grow_measure(
                    gray_full,
                    measure_mask,
                    [bx, by, bw, bh],
                    config,
                    args.grow_steps,
                    args.grow_factor,
                    object_d,
                )
                if m is None:
                    continue
                measured += 1
                if m["skeleton_length_px"] < min_len or m["skeleton_length_px"] > max_len:
                    continue
                if any(overlap_min(m["bbox"], c["bbox"]) >= args.dedup_overlap for c in existing):
                    continue
                if any(overlap_min(m["bbox"], c["bbox"]) >= args.dedup_overlap for c in added):
                    continue
                idx = 1
                while any(c["candidate_id"] == f"{gid}-{vid}-a{idx}" for c in existing + added):
                    idx += 1
                m["view"] = vid
                m["group_id"] = gid
                m["provenance"] = "script"
                m["source"] = "auto_proposal"
                m["type_hint"] = "line"
                m["auto"] = {
                    "seed_bbox": [bx, by, bw, bh],
                    "seed_score": round(score, 3),
                    "z_window": z_window,
                    "z_threshold": z_threshold,
                    "seed_ratio": args.seed_ratio,
                }
                add_measure(m, object_d)
                m["label"] = f"{vid}-a{idx}"
                m["candidate_id"] = f"{gid}-{vid}-a{idx}"
                m["crop_path"] = f"{gid}/{vid}/a{idx}.jpg"
                crop_candidate(img, m["bbox"], out_root / m["crop_path"], config)
                added.append(m)
                existing.append(m)
                touched.add((gid, vid))
            view["candidate_count"] = len(existing)
            added_total += len(added)
            measured_total += measured
            seed_total += seeds_used
            greport["views"].append(
                {
                    "view": vid,
                    "existing": len(existing) - len(added),
                    "seeds": seeds_used,
                    "measured": measured,
                    "added": len(added),
                    "added_candidates": [
                        {
                            "candidate_id": c["candidate_id"],
                            "bbox": c["bbox"],
                            "skeleton_length_px": c["skeleton_length_px"],
                            "width_px": c["width_px"],
                            "size_ratio_line": c["measure"]["size_ratio_line"],
                            "polarity": c["polarity"],
                            "seed_score": c["auto"]["seed_score"],
                            "seed_bbox": c["auto"]["seed_bbox"],
                        }
                        for c in added
                    ],
                }
            )
            if added and not args.no_sheets:
                # Regenerate the standard view sheet so questions.json points at
                # a sheet that includes the -aN candidates.
                make_sheet(
                    seg_root / sv["overlay_path"],
                    existing,
                    out_root,
                    out_root / gid / f"{vid}-sheet.jpg",
                )
        group["candidate_count"] = sum(v.get("candidate_count", 0) for v in group["views"])
        greport["added"] = sum(v.get("added", 0) for v in greport["views"])
        report["groups"].append(greport)

    report["summary"] = {
        "groups": len(report["groups"]),
        "views": sum(len(g["views"]) for g in report["groups"]),
        "tiny_object_skipped": tiny_skipped,
        "seeds": seed_total,
        "measured": measured_total,
        "added": added_total,
        "views_with_additions": len(touched),
    }
    (out_root / "candidates.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "questions.json").write_text(
        json.dumps(build_questions(run["groups"], out_root), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / "auto_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
