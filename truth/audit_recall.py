#!/usr/bin/env python3
"""Compare view-level truth against candidates and report whole-defect misses.

A defect is *covered* when its point lies inside at least one candidate bbox
(optionally expanded by --margin). A view is a *whole miss* when none of its
defect points is covered, i.e. the pipeline produced no candidate touching the
defect. Clean views with candidates are listed separately as potential false
positives; this script does not score candidate-level precision.

Usage:
  python truth/audit_recall.py \
    --truth truth/views_truth.json \
    --candidates runs/full30_rel/candidates.json \
    --segment runs/full30/segment/segment.json \
    --out runs/truth_audit
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELS = {"clean", "defect", "unsure"}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_rows(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    run = load_json(path)
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for group in run["groups"]:
        for view in group["views"]:
            rows[(group["group_id"], view["view"])] = list(view.get("candidates", []))
    return rows


def segment_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    seg = load_json(path)
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for group in seg["groups"]:
        for view in group["views"]:
            rows[(group["group_id"], view["view"])] = view
    return rows


def source_kind(candidate_id: str) -> str:
    suffix = str(candidate_id).rsplit("-", 1)[-1]
    if suffix.startswith("c"):
        return "base"
    if suffix.startswith("a"):
        return "auto"
    if suffix.startswith("p"):
        return "proposal"
    return "other"


def channel_of(candidate: dict[str, Any]) -> str:
    """Detection channel that produced a candidate (`line_blackhat_dark`, ...).

    `candidates.json` records the real channel in `source`; fall back to the id
    prefix for older runs that predate the field.
    """
    source = candidate.get("source")
    if source:
        return str(source)
    return source_kind(candidate.get("candidate_id", ""))


def bbox_ok(bbox: Any) -> bool:
    return (
        isinstance(bbox, (list, tuple))
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) for v in bbox)
    )


def contains(bbox: list[int], point: list[float], margin: float) -> bool:
    x, y, w, h = bbox
    px, py = point
    return x - margin <= px <= x + w + margin and y - margin <= py <= y + h + margin


def distance_to_bbox(bbox: list[int], point: list[float]) -> float:
    x, y, w, h = bbox
    px, py = point
    dx = max(x - px, 0.0, px - (x + w))
    dy = max(y - py, 0.0, py - (y + h))
    return math.hypot(dx, dy)


def d_bucket(d: float | None) -> str:
    if d is None:
        return "unknown"
    if d < 200:
        return "<200"
    if d < 400:
        return "200-400"
    if d < 800:
        return "400-800"
    return ">=800"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit whole-defect misses against candidates")
    parser.add_argument("--truth", default=str(HERE / "views_truth.json"))
    parser.add_argument("--candidates", default=str(ROOT / "runs/full30_rel/candidates.json"))
    parser.add_argument("--segment", default=str(ROOT / "runs/full30/segment/segment.json"))
    parser.add_argument("--out", default=str(ROOT / "runs/truth_audit"))
    parser.add_argument("--margin", type=float, default=0.0, help="expand candidate bbox by this many px")
    parser.add_argument("--require-complete", action="store_true", help="exit non-zero on unlabeled/invalid views")
    args = parser.parse_args()

    truth_path = Path(args.truth)
    if not truth_path.exists():
        raise SystemExit(f"error: missing truth file {truth_path}; label views.csv or export from review.html first")
    truth_doc = load_json(truth_path)
    views = truth_doc.get("views") if isinstance(truth_doc, dict) else truth_doc
    if not isinstance(views, list):
        raise SystemExit("error: truth file must contain a views list")

    candidates = candidate_rows(Path(args.candidates))
    segments = segment_rows(Path(args.segment))

    unlabeled: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    whole_miss: list[dict[str, Any]] = []
    missed_defects: list[dict[str, Any]] = []
    clean_with_candidates: list[dict[str, Any]] = []
    by_group: dict[str, dict[str, int]] = defaultdict(lambda: {"defect_views": 0, "defects": 0, "covered": 0, "missed": 0, "whole_miss_views": 0})
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"defects": 0, "covered": 0, "missed": 0})
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"defect_views": 0, "defects": 0, "covered": 0, "missed": 0, "whole_miss_views": 0})
    # Which detection channel covers each truth point. Needed to attribute a
    # recall change to a specific channel (contract: recall stage §5.3).
    by_channel: dict[str, dict[str, int]] = defaultdict(lambda: {"covered_points": 0, "unique_points": 0})
    per_view_counts: dict[str, int] = {}

    counts = {"views": 0, "labeled": 0, "clean": 0, "defect": 0, "unsure": 0, "unlabeled": 0, "invalid": 0}
    seen: set[tuple[str, str]] = set()
    for view in views:
        counts["views"] += 1
        group_id = str(view.get("group_id"))
        view_id = str(view.get("view"))
        label = view.get("label")
        key = (group_id, view_id)
        if key in seen:
            counts["invalid"] += 1
            invalid.append({"group_id": group_id, "view": view_id, "reason": "duplicate view"})
            continue
        seen.add(key)
        if label is None or label == "":
            counts["unlabeled"] += 1
            unlabeled.append({"group_id": group_id, "view": view_id})
            continue
        if label not in LABELS:
            counts["invalid"] += 1
            invalid.append({"group_id": group_id, "view": view_id, "reason": f"bad label {label!r}"})
            continue
        defects = view.get("defects") or []
        if label == "clean" and defects:
            counts["invalid"] += 1
            invalid.append({"group_id": group_id, "view": view_id, "reason": "clean label with defects"})
            continue
        if label == "defect" and not defects:
            counts["invalid"] += 1
            invalid.append({"group_id": group_id, "view": view_id, "reason": "defect label with no point"})
            continue

        counts["labeled"] += 1
        counts[label] += 1

        seg = segments.get((group_id, view_id), {})
        object_d = (seg.get("object") or {}).get("equivalent_diameter_px")
        bucket = d_bucket(object_d)
        cands = [c for c in candidates.get((group_id, view_id), []) if bbox_ok(c.get("bbox"))]
        per_view_counts[f"{group_id}/{view_id}"] = len(cands)

        if label == "unsure":
            continue

        if label == "clean":
            if cands:
                clean_with_candidates.append(
                    {
                        "group_id": group_id,
                        "view": view_id,
                        "object_d": object_d,
                        "candidates": [
                            {
                                "candidate_id": c.get("candidate_id"),
                                "source": source_kind(c.get("candidate_id", "")),
                                "bbox": c.get("bbox"),
                            }
                            for c in cands
                        ],
                    }
                )
            continue

        by_group[group_id]["defect_views"] += 1
        by_bucket[bucket]["defect_views"] += 1
        view_covered_any = False
        view_missed = 0
        valid_points = 0
        for defect in defects:
            kind = str(defect.get("type") or "other")
            point = defect.get("point")
            if not point or len(point) != 2:
                counts["invalid"] += 1
                invalid.append({"group_id": group_id, "view": view_id, "reason": f"bad defect point {point!r}"})
                continue
            try:
                point = [float(point[0]), float(point[1])]
            except (TypeError, ValueError):
                counts["invalid"] += 1
                invalid.append({"group_id": group_id, "view": view_id, "reason": f"bad defect point {point!r}"})
                continue
            valid_points += 1
            by_type[kind]["defects"] += 1
            by_group[group_id]["defects"] += 1
            by_bucket[bucket]["defects"] += 1
            hits = [c for c in cands if contains(c.get("bbox") or [0, 0, 0, 0], point, args.margin)]
            if hits:
                view_covered_any = True
                by_type[kind]["covered"] += 1
                by_group[group_id]["covered"] += 1
                by_bucket[bucket]["covered"] += 1
                channels = sorted({channel_of(c) for c in hits})
                for channel in channels:
                    by_channel[channel]["covered_points"] += 1
                if len(channels) == 1:
                    by_channel[channels[0]]["unique_points"] += 1
            else:
                view_missed += 1
                nearest = min(
                    (
                        {
                            "candidate_id": c.get("candidate_id"),
                            "source": source_kind(c.get("candidate_id", "")),
                            "distance_px": round(distance_to_bbox(c.get("bbox") or [0, 0, 0, 0], point), 2),
                        }
                        for c in cands
                    ),
                    key=lambda item: item["distance_px"],
                    default=None,
                )
                missed_defects.append(
                    {
                        "group_id": group_id,
                        "view": view_id,
                        "object_d": object_d,
                        "type": kind,
                        "point": point,
                        "severity": defect.get("severity"),
                        "candidate_count": len(cands),
                        "nearest_candidate": nearest,
                    }
                )
                by_type[kind]["missed"] += 1
                by_group[group_id]["missed"] += 1
                by_bucket[bucket]["missed"] += 1
        if not view_covered_any and valid_points:
            whole_miss.append(
                {
                    "group_id": group_id,
                    "view": view_id,
                    "image_path": seg.get("image_path") or view.get("image_path"),
                    "object_d": object_d,
                    "candidate_count": len(cands),
                    "defects": defects,
                    "missed_points": view_missed,
                }
            )
            by_group[group_id]["whole_miss_views"] += 1
            by_bucket[bucket]["whole_miss_views"] += 1

    defects_total = sum(v["defects"] for v in by_type.values())
    defects_covered = sum(v["covered"] for v in by_type.values())
    recall = (defects_covered / defects_total) if defects_total else None

    summary = {
        **counts,
        "defect_views": counts["defect"],
        "defect_points": defects_total,
        "defect_points_covered": defects_covered,
        "defect_points_missed": len(missed_defects),
        "point_recall": round(recall, 4) if recall is not None else None,
        "whole_miss_views": len(whole_miss),
        "clean_views_with_candidates": len(clean_with_candidates),
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "truth": str(truth_path),
        "candidates": str(args.candidates),
        "segment": str(args.segment),
        "margin_px": args.margin,
        "summary": summary,
        "whole_miss_views": whole_miss,
        "missed_defects": missed_defects,
        "unlabeled_views": unlabeled,
        "invalid_views": invalid,
        "clean_views_with_candidates": clean_with_candidates,
        "by_group": [{"group_id": k, **v} for k, v in sorted(by_group.items())],
        "by_type": [{"type": k, **v} for k, v in sorted(by_type.items())],
        "by_d_bucket": [{"bucket": k, **v} for k, v in sorted(by_bucket.items())],
        "by_channel": [
            {"channel": k, **v}
            for k, v in sorted(by_channel.items(), key=lambda item: (-item[1]["covered_points"], item[0]))
        ],
        "per_view_counts": [
            {"view": k, "candidate_count": v} for k, v in sorted(per_view_counts.items())
        ],
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 整条漏检审计报告",
        "",
        f"- 真值文件：`{args.truth}`",
        f"- 候选文件：`{args.candidates}`",
        "- 候选口径：脚本链路（`-cN`/`-aN`）；`-pN` agent 回退提案不在本轮候选集内",
        f"- bbox 容差：{args.margin}px",
        f"- 视角：{counts['labeled']}/{counts['views']} 已标注（{counts['unlabeled']} 未标，{counts['invalid']} 无效）",
        f"- 有缺陷视角：{counts['defect']}；缺陷点：{defects_total}（覆盖 {defects_covered}，未覆盖 {len(missed_defects)}）",
        f"- 点召回：{report['summary']['point_recall']}",
        f"- **整条漏检视角：{len(whole_miss)}**",
        f"- 干净视角但有候选（潜在误报）：{len(clean_with_candidates)}",
    ]
    if whole_miss:
        lines += ["", "## 整条漏检视角", ""]
        lines.append(
            md_table(
                ["组", "视角", "D", "候选数", "缺陷点"],
                [[m["group_id"], m["view"], m["object_d"], m["candidate_count"], len(m["defects"])] for m in whole_miss],
            )
        )
    if missed_defects:
        lines += ["", "## 未覆盖缺陷点", ""]
        lines.append(
            md_table(
                ["组", "视角", "类型", "点", "候选数", "最近候选"],
                [
                    [
                        m["group_id"],
                        m["view"],
                        m["type"],
                        f"{m['point'][0]},{m['point'][1]}",
                        m["candidate_count"],
                        (m["nearest_candidate"] or {}).get("candidate_id"),
                    ]
                    for m in missed_defects
                ],
            )
        )
    if by_type:
        lines += ["", "## 按缺陷类型", ""]
        lines.append(
            md_table(
                ["类型", "缺陷点", "覆盖", "未覆盖", "点召回"],
                [
                    [k, v["defects"], v["covered"], v["missed"], round(v["covered"] / v["defects"], 4) if v["defects"] else None]
                    for k, v in sorted(by_type.items())
                ],
            )
        )
    if by_bucket:
        lines += ["", "## 按 D 桶", ""]
        lines.append(
            md_table(
                ["D 桶", "有缺陷视角", "缺陷点", "未覆盖", "整条漏检视角"],
                [[k, v["defect_views"], v["defects"], v["missed"], v["whole_miss_views"]] for k, v in sorted(by_bucket.items())],
            )
        )
    if by_channel:
        lines += ["", "## 按通道归因（哪个通道覆盖了真值点）", ""]
        lines.append(
            md_table(
                ["通道", "覆盖缺陷点", "独占覆盖"],
                [
                    [k, v["covered_points"], v["unique_points"]]
                    for k, v in sorted(
                        by_channel.items(), key=lambda item: (-item[1]["covered_points"], item[0])
                    )
                ],
            )
        )
    zero_views = sorted(k for k, v in per_view_counts.items() if v == 0)
    lines += [
        "",
        "## 每视角候选数",
        "",
        f"- 有候选的视角：{len(per_view_counts) - len(zero_views)}/{len(per_view_counts)}",
        f"- 候选为 0 的视角：{len(zero_views)}（明细见 report.json `per_view_counts`）",
    ]
    if unlabeled:
        lines += ["", "## 未标注视角", "", "```"]
        lines += [f"{v['group_id']}/{v['view']}" for v in unlabeled]
        lines.append("```")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"labeled {counts['labeled']}/{counts['views']} views; defect points {defects_total}, missed {len(missed_defects)}")
    print(f"whole-miss views: {len(whole_miss)}; clean views with candidates: {len(clean_with_candidates)}")
    print(f"wrote {out_dir / 'report.json'}")
    print(f"wrote {out_dir / 'report.md'}")

    if args.require_complete and (counts["unlabeled"] or counts["invalid"]):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
