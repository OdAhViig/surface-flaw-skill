#!/usr/bin/env python3
"""Score a blind agent-only detection run against human truth and script candidates.

The agent never sees this file, the manifest, the truth, or the candidate list;
it runs in a separate directory with opaque image names. Run this after the
agent session finishes.

Usage:
  python truth/score_blind_eval.py \
    --agent ~/blind-eval-2026-12-03/results/agent_boxes.json \
    --manifest runs/blind_eval_2026-12-03/manifest.json \
    --truth truth/views_truth.json \
    --candidates runs/full30_rel/candidates.json \
    --out runs/blind_eval_2026-12-03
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


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def bbox_ok(bbox: Any) -> bool:
    return (
        isinstance(bbox, (list, tuple))
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) for v in bbox)
    )


def contains(bbox: list[float], point: list[float], margin: float = 0.0) -> bool:
    x, y, w, h = bbox
    px, py = point
    return x - margin <= px <= x + w + margin and y - margin <= py <= y + h + margin


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def pct(k: int, n: int) -> str:
    return f"{k}/{n} = {k / n:.1%}" if n else "0/0 = n/a"


def fmt_ci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    if lo is None:
        return "n/a"
    return f"[{lo:.1%}, {hi:.1%}]"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def candidate_map(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    run = load_json(path)
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for group in run["groups"]:
        for view in group["views"]:
            rows[(group["group_id"], view["view"])] = list(view.get("candidates", []))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Score a blind agent-only detection run")
    ap.add_argument("--agent", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "runs/blind_eval_2026-12-03/manifest.json"))
    ap.add_argument("--truth", default=str(ROOT / "truth/views_truth.json"))
    ap.add_argument("--candidates", default=str(ROOT / "runs/full30_rel/candidates.json"))
    ap.add_argument("--out", default=str(ROOT / "runs/blind_eval_2026-12-03"))
    args = ap.parse_args()

    manifest = load_json(Path(args.manifest))
    agent_doc = load_json(Path(args.agent))
    truth = {
        (v["group_id"], v["view"]): v
        for v in load_json(Path(args.truth))["views"]
    }
    cands = candidate_map(Path(args.candidates))

    if isinstance(agent_doc, list):
        agent_views = agent_doc
    else:
        agent_views = agent_doc.get("views", [])
    agent = {str(v.get("view_id")): v for v in agent_views}

    rows = []
    missing = []
    for entry in manifest["views"]:
        vid = entry["view_id"]
        key = (entry["group_id"], entry["view"])
        human = truth.get(key, {})
        truth_points = [
            [float(p[0]), float(p[1])]
            for p in [d.get("point") for d in (human.get("defects") or [])]
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        script_cands = [c for c in cands.get(key, []) if bbox_ok(c.get("bbox"))]
        a = agent.get(vid)
        if a is None:
            missing.append(vid)
            verdict = None
            boxes = []
        else:
            verdict = a.get("verdict")
            boxes = [b.get("bbox") for b in (a.get("boxes") or []) if bbox_ok(b.get("bbox"))]

        def covered(points: list[list[float]], source_boxes: list[list[float]], margin: float) -> int:
            return sum(
                1 for p in points if any(contains(b, p, margin) for b in source_boxes)
            )

        script_covered = covered(truth_points, [c["bbox"] for c in script_cands], 0.0)
        agent_covered = covered(truth_points, boxes, 0.0)
        agent_covered_15 = covered(truth_points, boxes, 15.0)
        rows.append(
            {
                "view_id": vid,
                "group_id": entry["group_id"],
                "view": entry["view"],
                "split": entry["split"],
                "truth_label": entry["truth_label"],
                "truth_points": truth_points,
                "agent_verdict": verdict,
                "agent_boxes": boxes,
                "agent_box_count": len(boxes),
                "script_candidate_count": len(script_cands),
                "script_points_covered": script_covered,
                "agent_points_covered": agent_covered,
                "agent_points_covered_15": agent_covered_15,
                "agent_whole_covered": bool(truth_points) and agent_covered == len(truth_points),
                "script_whole_covered": bool(truth_points) and script_covered == len(truth_points),
            }
        )

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)

    def rates(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        defect_verdicts = sum(1 for r in subset if r["agent_verdict"] == "defect")
        clean_verdicts = sum(1 for r in subset if r["agent_verdict"] == "clean")
        unsure = sum(1 for r in subset if r["agent_verdict"] == "unsure")
        points = sum(len(r["truth_points"]) for r in subset)
        agent_cov = sum(r["agent_points_covered"] for r in subset)
        agent_cov15 = sum(r["agent_points_covered_15"] for r in subset)
        script_cov = sum(r["script_points_covered"] for r in subset)
        whole = sum(1 for r in subset if r["agent_whole_covered"])
        script_whole = sum(1 for r in subset if r["script_whole_covered"])
        return {
            "n": n,
            "defect_verdicts": defect_verdicts,
            "clean_verdicts": clean_verdicts,
            "unsure": unsure,
            "points": points,
            "agent_points_covered": agent_cov,
            "agent_points_covered_15": agent_cov15,
            "script_points_covered": script_cov,
            "agent_whole_covered": whole,
            "script_whole_covered": script_whole,
        }

    summary = {split: rates(subset) for split, subset in sorted(by_split.items())}
    decided = [r for r in rows if r["agent_verdict"] in {"defect", "clean"}]
    agree = sum(
        1
        for r in decided
        if (r["agent_verdict"] == "defect") == (r["truth_label"] == "defect")
    )
    clean_rows = by_split.get("control_clean", [])
    clean_n = len(clean_rows)
    clean_fp = sum(1 for r in clean_rows if r["agent_verdict"] == "defect")
    clean_script_fp = sum(1 for r in clean_rows if r["script_candidate_count"] > 0)
    miss_rows = by_split.get("miss", [])
    miss_n = len(miss_rows)
    miss_whole = sum(1 for r in miss_rows if r["agent_whole_covered"])
    miss_defect_verdicts = sum(1 for r in miss_rows if r["agent_verdict"] == "defect")

    if miss_n:
        if miss_whole / miss_n >= 0.50 and (clean_n == 0 or clean_fp / clean_n <= 0.20):
            evidence = "promising"
        elif miss_whole / miss_n < 0.25 or (clean_n and clean_fp / clean_n > 0.40):
            evidence = "no_case"
        else:
            evidence = "inconclusive"
    else:
        evidence = "invalid"

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "agent": str(args.agent),
        "manifest": str(args.manifest),
        "truth": str(args.truth),
        "candidates": str(args.candidates),
        "sample_seed": manifest.get("seed"),
        "counts": manifest.get("counts"),
        "missing_views": missing,
        "summary": summary,
        "view_level_agreement": {
            "decided": len(decided),
            "agreed": agree,
            "rate": round(agree / len(decided), 4) if decided else None,
        },
        "primary": {
            "miss_views": miss_n,
            "miss_whole_covered": miss_whole,
            "miss_whole_recall": round(miss_whole / miss_n, 4) if miss_n else None,
            "miss_whole_recall_ci95": wilson(miss_whole, miss_n),
            "miss_defect_verdicts": miss_defect_verdicts,
            "clean_controls": clean_n,
            "clean_false_positive": clean_fp,
            "clean_false_positive_rate": round(clean_fp / clean_n, 4) if clean_n else None,
            "clean_false_positive_ci95": wilson(clean_fp, clean_n),
            "script_clean_has_candidate": clean_script_fp,
            "evidence_status": evidence,
        },
        "rows": rows,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# 盲法对照实验报告（agent-only vs 脚本链路）",
        "",
        f"- agent 输出：`{args.agent}`",
        f"- 样本种子：{manifest.get('seed')}；样本：{manifest.get('counts')}",
        f"- 人工真值：`{args.truth}`；脚本候选：`{args.candidates}`",
        f"- 缺失视角：{len(missing)}",
        "",
        "## 预注册主指标（22 个脚本漏检视角 + 干净对照）",
        "",
        f"- agent 整条覆盖（22 漏检视角）：{pct(miss_whole, miss_n)}，95% CI {fmt_ci(miss_whole, miss_n)}",
        f"- agent 判为有缺陷（22 漏检视角）：{pct(miss_defect_verdicts, miss_n)}",
        f"- agent 干净对照误报：{pct(clean_fp, clean_n)}，95% CI {fmt_ci(clean_fp, clean_n)}",
        f"- 脚本候选在干净对照上的出现率（参考）：{pct(clean_script_fp, clean_n)}",
        f"- 视角级一致率（排除 unsure）：{pct(agree, len(decided))}",
        f"- **预注册判定：{evidence}**",
        "",
        "## 分拆结果",
        "",
    ]
    table_rows = []
    for split in ("miss", "control_covered", "control_clean"):
        if split not in summary:
            continue
        s = summary[split]
        table_rows.append(
            [
                split,
                s["n"],
                f"{s['defect_verdicts']}/{s['clean_verdicts']}/{s['unsure']}",
                pct(s["agent_whole_covered"], s["n"]) if s["points"] else "n/a",
                pct(s["agent_points_covered"], s["points"]),
                pct(s["agent_points_covered_15"], s["points"]),
                pct(s["script_points_covered"], s["points"]),
            ]
        )
    lines.append(
        md_table(
            ["split", "n", "agent D/C/U", "agent 整条覆盖", "agent 点覆盖", "agent 点覆盖+15px", "脚本点覆盖"],
            table_rows,
        )
    )

    disagree = [
        r
        for r in rows
        if r["agent_verdict"] in {"defect", "clean"}
        and (r["agent_verdict"] == "defect") != (r["truth_label"] == "defect")
    ]
    if disagree:
        lines += ["", "## 与人工真值不一致（待人工裁决）", ""]
        dr = []
        for r in disagree:
            dr.append(
                [
                    r["view_id"],
                    r["group_id"],
                    r["view"],
                    r["split"],
                    r["truth_label"],
                    r["agent_verdict"],
                    len(r["agent_boxes"]),
                    r["agent_points_covered"],
                    len(r["truth_points"]),
                ]
            )
        lines.append(
            md_table(
                ["view", "组", "视角", "split", "人工", "agent", "box 数", "agent 覆盖点", "人工点数"],
                dr,
            )
        )
    if missing:
        lines += ["", "## 缺失视角", "", "```", *missing, "```"]

    lines += [
        "",
        "## 读法",
        "",
        "- 这是**一次**运行，受模型版本、提示、温度影响，不是稳定基准。",
        "- 人工真值是目视标注、非像素级；不一致项需人工裁决后才能定性。",
        "- 主指标只衡量「点是否落在 agent 粗框内」；粗框偏紧会低估 agent，偏松会高估。",
        "- `control_clean` 没有缺陷点，「整条覆盖」显示 n/a；干净对照只看误报率。",
        "- 判定阈值在 `truth/blind_eval_protocol.md` 预注册，结果出来后不得改阈值。",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {out_dir / 'report.json'}")
    print(f"wrote {out_dir / 'report.md'}")
    print(f"evidence: {evidence}; miss whole {miss_whole}/{miss_n}, clean FP {clean_fp}/{clean_n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
