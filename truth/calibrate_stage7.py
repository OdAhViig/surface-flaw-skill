#!/usr/bin/env python3
"""阶段 7 校准：N_min / r1 的 PR 曲线与阈值记录。

按 truth/calibration_protocol.md 的预注册口径实现：
- 候选级 precision/recall，点-in-box、margin 0（主口径）；
- 命中候选用真值类型基准，未命中用 type_hint 基准；混合类型取较大 ratio；
- r 从 0 到 20%、步长 0.5pp，N_min=25 固定；N_min 5–100 在 r=5% 与 r1* 各扫一次；
- 无拐点规则优先于平票规则；r1_90 取保留 90% 最大召回的最大 r；
- S1–S6 敏感性、group-level bootstrap。

只读输入，不修改候选、真值或 DEFAULT_CONFIG。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EPS = 1e-12
LINE_TYPES = {"scratch", "scuff", "crack"}
BLOB_TYPES = {"missing_material", "contamination", "dent", "chip"}
ALL_TYPES = LINE_TYPES | BLOB_TYPES
SPARSE_TYPES = ["missing_material", "contamination", "dent", "scuff"]
DENSE_GROUPS = {"item-p17", "item-p27", "item-p19"}
D_BUCKETS = [
    ("D<200", lambda d: d < 200),
    ("200<=D<400", lambda d: 200 <= d < 400),
    ("400<=D<800", lambda d: 400 <= d < 800),
    ("D>=800", lambda d: d >= 800),
]


# ---------------------------------------------------------------- basic utils


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def point_in_bbox(bbox, point, margin=0):
    x, y, w, h = bbox
    px, py = point
    return x - margin <= px <= x + w + margin and y - margin <= py <= y + h + margin


def basis_of_type(type_name: str) -> str:
    return "line" if type_name in LINE_TYPES else "blob"


def d_bucket(d: float) -> str:
    for name, pred in D_BUCKETS:
        if pred(d):
            return name
    return "D>=800"


def source_kind(cd: dict) -> str:
    return "auto" if cd.get("source") == "auto_proposal" else "base"


def find_record(records, r):
    for rec in records:
        if abs(rec["r"] - r) < 1e-9:
            return rec
    raise KeyError(f"no record at r={r}")


def pct(values, q):
    if not values:
        return None
    vals = sorted(values)
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    frac = k - lo
    return vals[lo] + (vals[hi] - vals[lo]) * frac


def fmt_pct(x):
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


def fmt3(x):
    return "n/a" if x is None else f"{x:.3f}"


# ---------------------------------------------------------------- build records


def build_records(truth_views, cand_doc, seg_d, margin=0, truth_basis=True):
    """把真值、候选、D 组装成按视角的记录。

    ratio 口径：
    - 命中真值点且 truth_basis=True：按各命中点的真值类型取基准；多类型取最大 ratio。
    - 未命中，或 truth_basis=False：按候选 type_hint 取基准。
    """
    records = []
    for group in cand_doc["groups"]:
        gid = group["group_id"]
        for view in group["views"]:
            vid = view["view"]
            key = (gid, vid)
            tv = truth_views.get(key)
            if tv is None:
                raise KeyError(f"truth missing for {key}")
            points = [
                {"type": d["type"], "point": list(d["point"])}
                for d in (tv.get("defects") or [])
            ]
            cands = []
            for cd in view["candidates"]:
                m = cd.get("measure") or {}
                for field in ("min_defect_px", "size_ratio_line", "size_ratio_blob"):
                    if m.get(field) is None:
                        raise ValueError(f"{cd['candidate_id']}: measure.{field} missing")
                hits = tuple(
                    i
                    for i, p in enumerate(points)
                    if point_in_bbox(cd["bbox"], p["point"], margin)
                )
                if truth_basis and hits:
                    opts = []
                    for i in hits:
                        b = basis_of_type(points[i]["type"])
                        ratio = m["size_ratio_line"] if b == "line" else m["size_ratio_blob"]
                        opts.append((float(ratio), b))
                    # 平票取 line，仅为结果确定；协议只规定取较大 ratio。
                    ratio, basis = max(opts, key=lambda x: (x[0], x[1]))
                else:
                    basis = cd.get("type_hint")
                    if basis not in ("line", "blob"):
                        raise ValueError(
                            f"{cd['candidate_id']}: bad type_hint {basis!r}"
                        )
                    ratio = float(
                        m["size_ratio_line"] if basis == "line" else m["size_ratio_blob"]
                    )
                cands.append(
                    {
                        "id": cd["candidate_id"],
                        "source": source_kind(cd),
                        "min_px": float(m["min_defect_px"]),
                        "ratio": float(ratio),
                        "ratio_line": float(m["size_ratio_line"]),
                        "ratio_blob": float(m["size_ratio_blob"]),
                        "basis": basis,
                        "type_hint": cd.get("type_hint"),
                        "hits": hits,
                        "bbox": list(cd["bbox"]),
                        "bbox_area": float(cd["bbox"][2] * cd["bbox"][3]),
                    }
                )
            if key not in seg_d:
                raise KeyError(f"segment missing for {key}")
            records.append(
                {
                    "gid": gid,
                    "vid": vid,
                    "label": tv["label"],
                    "D": float(seg_d[key]),
                    "points": points,
                    "cands": cands,
                }
            )
    return records


def build_s6_records(run_dirs, truth_views, margin=0):
    """S6：只保留有模型判定的候选，judged_pos 作为正候选前置条件。"""
    records = []
    warnings = []
    seen_views = set()
    for run_dir in run_dirs:
        cand_doc = load_json(run_dir / "candidates.json")
        judg_doc = load_json(run_dir / "judgments.json")
        jmap = {j["candidate_id"]: j for j in judg_doc["judgments"]}
        for group in cand_doc["groups"]:
            gid = group["group_id"]
            for view in group["views"]:
                vid = view["view"]
                key = (gid, vid)
                if key in seen_views:
                    continue
                seen_views.add(key)
                tv = truth_views.get(key)
                if tv is None:
                    warnings.append(f"truth missing for {key}; skipped")
                    continue
                points = [
                    {"type": d["type"], "point": list(d["point"])}
                    for d in (tv.get("defects") or [])
                ]
                cands = []
                for cd in view["candidates"]:
                    j = jmap.get(cd["candidate_id"])
                    if j is None:
                        continue
                    m = cd.get("measure") or {}
                    if any(m.get(k) is None for k in ("min_defect_px", "size_ratio_line", "size_ratio_blob")):
                        warnings.append(f"{cd['candidate_id']}: measure missing; skipped")
                        continue
                    hits = tuple(
                        i
                        for i, p in enumerate(points)
                        if point_in_bbox(cd["bbox"], p["point"], margin)
                    )
                    if hits:
                        opts = []
                        for i in hits:
                            b = basis_of_type(points[i]["type"])
                            ratio = m["size_ratio_line"] if b == "line" else m["size_ratio_blob"]
                            opts.append((float(ratio), b))
                        ratio, basis = max(opts, key=lambda x: (x[0], x[1]))
                    else:
                        basis = cd.get("type_hint")
                        if basis not in ("line", "blob"):
                            label = str(cd.get("label", ""))
                            basis = "line" if "line" in label else "blob"
                            warnings.append(
                                f"{cd['candidate_id']}: type_hint missing; inferred {basis}"
                            )
                        ratio = float(
                            m["size_ratio_line"] if basis == "line" else m["size_ratio_blob"]
                        )
                    cands.append(
                        {
                            "id": cd["candidate_id"],
                            "source": source_kind(cd),
                            "min_px": float(m["min_defect_px"]),
                            "ratio": float(ratio),
                            "ratio_line": float(m["size_ratio_line"]),
                            "ratio_blob": float(m["size_ratio_blob"]),
                            "basis": basis,
                            "type_hint": cd.get("type_hint"),
                            "hits": hits,
                            "bbox": list(cd["bbox"]),
                            "bbox_area": float(cd["bbox"][2] * cd["bbox"][3]),
                            "judged_pos": bool(j.get("is_defect"))
                            and float(j.get("confidence", 0)) >= 0.5,
                        }
                    )
                records.append(
                    {
                        "gid": gid,
                        "vid": vid,
                        "label": tv["label"],
                        "D": 0.0,
                        "points": points,
                        "cands": cands,
                    }
                )
    return records, warnings


# ---------------------------------------------------------------- evaluation


def evaluate(records, r, n_min=25, include_unsure=False, restrict_groups=None,
             require_judged_pos=False):
    tp = fp = covered_total = total_points = whole_miss = 0
    clean_pos = clean_base = clean_auto = unsure_pos = 0
    by_type = {t: {"total": 0, "covered": 0} for t in ALL_TYPES}
    by_basis = {"line": {"tp": 0, "fp": 0}, "blob": {"tp": 0, "fp": 0}}
    by_source = {"base": {"tp": 0, "fp": 0}, "auto": {"tp": 0, "fp": 0}}
    by_D = {name: {"total": 0, "covered": 0} for name, _ in D_BUCKETS}

    for view in records:
        if restrict_groups is not None and view["gid"] not in restrict_groups:
            continue
        if view["label"] == "unsure" and not include_unsure:
            continue
        total_points += len(view["points"])
        covered = [False] * len(view["points"])
        positives = []
        for cd in view["cands"]:
            if require_judged_pos and not cd.get("judged_pos"):
                continue
            if cd["min_px"] < n_min - EPS:
                continue
            if cd["ratio"] < r - EPS:
                continue
            positives.append(cd)
            if cd["hits"]:
                tp += 1
                by_basis[cd["basis"]]["tp"] += 1
                by_source[cd["source"]]["tp"] += 1
                for i in cd["hits"]:
                    covered[i] = True
            else:
                fp += 1
                by_basis[cd["basis"]]["fp"] += 1
                by_source[cd["source"]]["fp"] += 1

        if view["label"] == "clean":
            for cd in positives:
                clean_pos += 1
                if cd["source"] == "base":
                    clean_base += 1
                else:
                    clean_auto += 1
        elif view["label"] == "unsure":
            unsure_pos += len(positives)

        if view["label"] == "defect" and view["points"] and not any(covered):
            whole_miss += 1

        for i, p in enumerate(view["points"]):
            by_type[p["type"]]["total"] += 1
            bucket = d_bucket(view["D"])
            by_D[bucket]["total"] += 1
            if covered[i]:
                covered_total += 1
                by_type[p["type"]]["covered"] += 1
                by_D[bucket]["covered"] += 1

    n_positive = tp + fp
    precision = tp / n_positive if n_positive else 0.0
    recall = covered_total / total_points if total_points else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "r": r,
        "n_min": n_min,
        "tp": tp,
        "fp": fp,
        "fn": total_points - covered_total,
        "covered": covered_total,
        "total_points": total_points,
        "n_positive": n_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "clean_pos": clean_pos,
        "clean_pos_base": clean_base,
        "clean_pos_auto": clean_auto,
        "unsure_pos": unsure_pos,
        "whole_miss": whole_miss,
        "by_type": by_type,
        "by_basis": by_basis,
        "by_source": by_source,
        "by_D": by_D,
    }


def sweep(records, n_min=25, include_unsure=False, restrict_groups=None,
          require_judged_pos=False):
    return [
        evaluate(
            records,
            i * 0.005,
            n_min=n_min,
            include_unsure=include_unsure,
            restrict_groups=restrict_groups,
            require_judged_pos=require_judged_pos,
        )
        for i in range(41)
    ]


# ---------------------------------------------------------------- selection


def select(records, sparse_check=True):
    r5 = find_record(records, 0.05)
    max_rec = max(records, key=lambda x: (x["f1"], x["r"]))
    max_f1 = max_rec["f1"]
    # 协议第 68 行还有「曲线在 [0,20%] 内平缓」的第二条件；该条件未量化，
    # 本轮只用第一条件，偏差见 truth/calibration_protocol.md 的「事后勘误」。
    no_knee = max_f1 <= r5["f1"] + 0.01 + EPS

    if no_knee:
        r_star = 0.05
        mode = "no_stable_knee"
    else:
        near = [x for x in records if x["f1"] >= max_f1 - 0.01 - EPS]
        r_star = max(x["r"] for x in near)
        mode = "knee"

    rec_star = find_record(records, r_star)
    guardrail = []
    guardrail_override = False
    for t in SPARSE_TYPES:
        cov5 = r5["by_type"].get(t, {}).get("covered", 0)
        covs = rec_star["by_type"].get(t, {}).get("covered", 0)
        guardrail.append(
            {
                "type": t,
                "total": r5["by_type"].get(t, {}).get("total", 0),
                "covered_at_5": cov5,
                "covered_at_rstar": covs,
                "zero_baseline": cov5 == 0,
            }
        )
        if sparse_check and covs < cov5:
            guardrail_override = True

    if guardrail_override:
        r_star = 0.05
        rec_star = r5
        mode = "guardrail_override"

    max_recall = max(x["recall"] for x in records)
    target = 0.9 * max_recall
    eligible = [x for x in records if x["recall"] >= target - EPS]
    r90 = max(eligible, key=lambda x: x["r"]) if eligible else r5
    r90_rec = find_record(records, r90["r"])

    return {
        "mode": mode,
        "no_stable_knee": no_knee,
        "max_f1": max_f1,
        "flat_peak_r": max_rec["r"],
        "f1_at_5": r5["f1"],
        "r1_star": r_star,
        "r1_star_metrics": slim(rec_star),
        "guardrail": guardrail,
        "guardrail_override": guardrail_override,
        "r1_90": r90["r"],
        "r1_90_metrics": slim(r90_rec),
        "max_recall": max_recall,
    }


def slim(rec):
    keys = [
        "r", "tp", "fp", "fn", "covered", "total_points", "precision",
        "recall", "f1", "clean_pos", "clean_pos_base", "clean_pos_auto",
        "whole_miss",
    ]
    return {k: rec[k] for k in keys}


def per_type_split(records):
    out = {}
    for basis, type_set in (("line", LINE_TYPES), ("blob", BLOB_TYPES)):
        series = []
        for rec in records:
            total = sum(rec["by_type"].get(t, {}).get("total", 0) for t in type_set)
            covered = sum(rec["by_type"].get(t, {}).get("covered", 0) for t in type_set)
            tp = rec["by_basis"].get(basis, {}).get("tp", 0)
            fp = rec["by_basis"].get(basis, {}).get("fp", 0)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = covered / total if total else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0
                else 0.0
            )
            series.append(
                {
                    "r": rec["r"],
                    "covered": covered,
                    "total_points": total,
                    "tp": tp,
                    "fp": fp,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            )
        # best_r 是分类型 F1 最高点，不是 no-knee r1*；仅用于判断是否分类型推荐。
        best = max(series, key=lambda x: (x["f1"], x["r"]))
        out[basis] = {
            "total_points": series[0]["total_points"],
            "covered_at_0": series[0]["covered"],
            "best_f1": best["f1"],
            "best_r": best["r"],
            "series": series,
        }
    eligible = (
        out["line"]["covered_at_0"] >= 20 and out["blob"]["covered_at_0"] >= 20
    )
    diff = abs(out["line"]["best_r"] - out["blob"]["best_r"])
    suggest = bool(eligible and diff >= 0.02)
    out["decision"] = {
        "eligible": eligible,
        "knee_diff_pp": 100.0 * diff,
        "suggest_split": suggest,
        "reason": (
            "blob 覆盖点不足 20，维持单一 r1"
            if not eligible
            else ("拐点差 >=2pp" if suggest else "拐点差 <2pp，维持单一 r1")
        ),
    }
    return out


# ---------------------------------------------------------------- sensitivity S2


def sweep_one_to_one(records, n_min=25):
    """S2：一对一贪心匹配。点在文件顺序上选未用候选中 bbox 面积最小者。"""
    matches = []
    for view in records:
        if view["label"] == "unsure":
            continue
        used = set()
        by_point = {}
        for pi, point in enumerate(view["points"]):
            covering = [
                cd
                for cd in view["cands"]
                if cd["min_px"] >= n_min - EPS and pi in cd["hits"] and cd["id"] not in used
            ]
            if not covering:
                continue
            chosen = min(covering, key=lambda cd: (cd["bbox_area"], cd["id"]))
            used.add(chosen["id"])
            basis = basis_of_type(point["type"])
            ratio = chosen["ratio_line"] if basis == "line" else chosen["ratio_blob"]
            by_point[pi] = (chosen, ratio)
        matches.append((view, by_point, used))

    out = []
    for i in range(41):
        r = i * 0.005
        tp = fp = covered = total_points = 0
        for view, by_point, used in matches:
            total_points += len(view["points"])
            covered_flags = [False] * len(view["points"])
            matched_positive = set()
            for pi, (cd, ratio) in by_point.items():
                if ratio >= r - EPS:
                    covered_flags[pi] = True
                    matched_positive.add(cd["id"])
            covered += sum(covered_flags)
            for cd in view["cands"]:
                if cd["min_px"] < n_min - EPS or cd["ratio"] < r - EPS:
                    continue
                if cd["id"] in matched_positive:
                    tp += 1
                else:
                    fp += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = covered / total_points if total_points else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
        out.append(
            {
                "r": r,
                "tp": tp,
                "fp": fp,
                "fn": total_points - covered,
                "covered": covered,
                "total_points": total_points,
                "n_positive": tp + fp,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "clean_pos": 0,
                "clean_pos_base": 0,
                "clean_pos_auto": 0,
                "whole_miss": 0,
                "by_type": {},
                "by_basis": {},
                "by_D": {},
            }
        )
    return out


# ---------------------------------------------------------------- bootstrap


def per_group_counts(records, r, n_min=25):
    groups = sorted({v["gid"] for v in records})
    stats = {g: {"tp": 0, "fp": 0, "covered": 0, "points": 0} for g in groups}
    for view in records:
        if view["label"] == "unsure":
            continue
        g = stats[view["gid"]]
        g["points"] += len(view["points"])
        covered = [False] * len(view["points"])
        for cd in view["cands"]:
            if cd["min_px"] < n_min - EPS or cd["ratio"] < r - EPS:
                continue
            if cd["hits"]:
                g["tp"] += 1
                for i in cd["hits"]:
                    covered[i] = True
            else:
                g["fp"] += 1
        g["covered"] += sum(covered)
    return stats


def bootstrap(records, r_values, n_boot=1000, seed=20261203):
    groups = sorted({v["gid"] for v in records})
    counts = {r: per_group_counts(records, r) for r in r_values}
    rng = random.Random(seed)
    samples = [
        [rng.choice(groups) for _ in range(len(groups))] for _ in range(n_boot)
    ]
    out = {}
    for r in r_values:
        p_vals, r_vals, f_vals = [], [], []
        for sample in samples:
            tp = sum(counts[r][g]["tp"] for g in sample)
            fp = sum(counts[r][g]["fp"] for g in sample)
            cov = sum(counts[r][g]["covered"] for g in sample)
            total = sum(counts[r][g]["points"] for g in sample)
            if total == 0:
                continue
            p = tp / (tp + fp) if tp + fp else 0.0
            rec = cov / total
            f1 = 2 * p * rec / (p + rec) if p + rec > 0 else 0.0
            p_vals.append(p)
            r_vals.append(rec)
            f_vals.append(f1)
        out[f"{r:.3f}"] = {
            "n_boot": len(f_vals),
            "precision": [pct(p_vals, 0.025), pct(p_vals, 0.975)],
            "recall": [pct(r_vals, 0.025), pct(r_vals, 0.975)],
            "f1": [pct(f_vals, 0.025), pct(f_vals, 0.975)],
        }
    return out


# ---------------------------------------------------------------- boundary


def boundary_points(records, n_min=25):
    out = []
    covered_count = 0
    for view in records:
        if view["label"] == "unsure":
            continue
        for pi, point in enumerate(view["points"]):
            covering = [
                cd
                for cd in view["cands"]
                if cd["min_px"] >= n_min - EPS and pi in cd["hits"]
            ]
            if not covering:
                continue
            covered_count += 1
            compatible = basis_of_type(point["type"])
            multi = len(covering) >= 2
            incompatible = all(cd["type_hint"] != compatible for cd in covering)
            if multi or incompatible:
                out.append(
                    {
                        "group_id": view["gid"],
                        "view": view["vid"],
                        "type": point["type"],
                        "point": point["point"],
                        "covering": [
                            {
                                "candidate_id": cd["id"],
                                "type_hint": cd["type_hint"],
                                "ratio": round(cd["ratio"], 4),
                                "source": cd["source"],
                            }
                            for cd in covering
                        ],
                        "multi_covered": multi,
                        "type_incompatible": incompatible,
                    }
                )
    return covered_count, out


# ---------------------------------------------------------------- outputs


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})


def write_stop(out_dir, checks, boundary_count, boundary_payload):
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# 阶段 7 校准：停止", "", "停止条件触发，未写正式曲线。", "", "## 校验", ""]
    for k, v in checks.items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", f"- 边界点：{boundary_count}", ""]
    (out_dir / "STOP.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "matching.json").write_text(
        json.dumps(boundary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="阶段 7 校准：N_min / r1")
    root = Path(__file__).resolve().parent.parent
    ap.add_argument("--truth", default=str(root / "truth/views_truth.json"))
    ap.add_argument("--candidates", default=str(root / "runs/full30_rel/candidates.json"))
    ap.add_argument("--segment", default=str(root / "runs/full30/segment/segment.json"))
    ap.add_argument("--out", default=str(root / "runs/stage7_calibration"))
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args(argv)

    truth = load_json(Path(args.truth))
    cand_doc = load_json(Path(args.candidates))
    seg_doc = load_json(Path(args.segment))

    truth_views = {(v["group_id"], v["view"]): v for v in truth["views"]}
    seg_d = {
        (g["group_id"], v["view"]): float(v["object"]["equivalent_diameter_px"])
        for g in seg_doc["groups"]
        for v in g["views"]
    }
    records = build_records(truth_views, cand_doc, seg_d, margin=0, truth_basis=True)

    # ---- validation / stop conditions
    labels = Counter(v["label"] for v in records)
    n_cands = sum(len(v["cands"]) for v in records)
    n_points = sum(len(v["points"]) for v in records)
    auto = sum(1 for v in records for cd in v["cands"] if cd["source"] == "auto")
    base = n_cands - auto
    hints = Counter(cd["type_hint"] for v in records for cd in v["cands"])
    covered0, boundary = boundary_points(records, n_min=25)
    dense_group_points = sum(
        1
        for v in records
        if v["label"] != "unsure" and v["gid"] in DENSE_GROUPS
        for _ in v["points"]
    )
    d800_points = sum(
        1
        for v in records
        if v["label"] != "unsure" and v["D"] >= 800
        for _ in v["points"]
    )
    checks = {
        "candidates": n_cands,
        "views": len(records),
        "points": n_points,
        "labels": dict(labels),
        "base": base,
        "auto": auto,
        "type_hint": dict(hints),
        "segment_views": len(seg_d),
        "covered_at_r0_nmin25": covered0,
        "boundary_points": len(boundary),
        "boundary_ratio": round(len(boundary) / covered0, 4) if covered0 else None,
        "dense_group_points": dense_group_points,
        "d800_points": d800_points,
    }
    expected = {
        "candidates": 636,
        "views": 135,
        "points": 181,
        "labels": {"clean": 78, "defect": 48, "unsure": 9},
        "base": 508,
        "auto": 128,
        "type_hint": {"line": 361, "blob": 275},
        "segment_views": 135,
        "covered_at_r0_nmin25": 60,
    }
    out_dir = Path(args.out)
    mismatches = {k: (checks[k], v) for k, v in expected.items() if checks[k] != v}
    too_many_boundary = covered0 > 0 and len(boundary) > 0.10 * covered0
    if mismatches or too_many_boundary:
        payload = {
            "validation": checks,
            "mismatches": mismatches,
            "boundary": boundary,
            "stop": "input mismatch" if mismatches else "boundary >10%",
        }
        write_stop(out_dir, checks, len(boundary), payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2

    # ---- main sweep and selection
    main_curve = sweep(records, n_min=25)
    selection = select(main_curve, sparse_check=True)
    r_star = selection["r1_star"]
    r90 = selection["r1_90"]

    nmin_rows = []
    for r in sorted({0.05, r_star}):
        for nm in range(5, 101, 5):
            nmin_rows.append(evaluate(records, r, n_min=nm))

    boot_rs = sorted({0.03, 0.05, r_star, r90})
    boot = bootstrap(records, boot_rs, n_boot=args.boot, seed=args.seed)

    per_type = per_type_split(main_curve)

    # ---- sensitivities
    sens = {}
    sens["S1_type_hint_basis"] = summarize(
        sweep(build_records(truth_views, cand_doc, seg_d, margin=0, truth_basis=False)),
        sparse_check=False,
    )
    sens["S3_margin15"] = summarize(
        sweep(build_records(truth_views, cand_doc, seg_d, margin=15, truth_basis=True)),
        sparse_check=False,
    )
    sens["S4_unsure_as_clean"] = summarize(
        sweep(records, include_unsure=True), sparse_check=False
    )
    non_dense = {v["gid"] for v in records} - DENSE_GROUPS
    sens["S5_non_dense"] = summarize(
        sweep(records, restrict_groups=non_dense), sparse_check=False
    )
    sens["S2_one_to_one"] = summarize(sweep_one_to_one(records), sparse_check=False)

    s6_records, s6_warnings = build_s6_records(
        [
            root / "runs/samples4/candidates",
            root / "runs/holdout6_recheck/candidates",
        ],
        truth_views,
    )
    sens["S6_judged_subset"] = summarize(
        sweep(s6_records, require_judged_pos=True), sparse_check=False
    )
    sens["S6_judged_subset"]["n_points"] = sum(len(v["points"]) for v in s6_records)
    sens["S6_judged_subset"]["n_candidates"] = sum(len(v["cands"]) for v in s6_records)
    sens["S6_judged_subset"]["n_groups"] = len({v["gid"] for v in s6_records})
    sens["S6_judged_subset"]["warnings"] = s6_warnings[:10]

    # ---- write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    pr_fields = [
        "r", "tp", "fp", "fn", "covered", "total_points", "precision",
        "recall", "f1", "clean_pos", "clean_pos_base", "clean_pos_auto",
        "whole_miss",
    ]
    write_csv(out_dir / "pr_curve.csv", main_curve, pr_fields)
    nmin_fields = [
        "r", "n_min", "tp", "fp", "fn", "covered", "total_points",
        "precision", "recall", "f1", "clean_pos", "whole_miss",
    ]
    write_csv(out_dir / "nmin_curve.csv", nmin_rows, nmin_fields)

    matches = []
    for view in records:
        if view["label"] == "unsure":
            continue
        for cd in view["cands"]:
            if not cd["hits"]:
                continue
            matches.append(
                {
                    "group_id": view["gid"],
                    "view": view["vid"],
                    "candidate_id": cd["id"],
                    "source": cd["source"],
                    "type_hint": cd["type_hint"],
                    "basis": cd["basis"],
                    "min_defect_px": cd["min_px"],
                    "ratio": round(cd["ratio"], 6),
                    "points": [
                        {
                            "index": i,
                            "type": view["points"][i]["type"],
                            "point": view["points"][i]["point"],
                        }
                        for i in cd["hits"]
                    ],
                }
            )

    matching_payload = {
        "matching_rule": (
            "point-in-box margin=0; hit uses truth type basis; "
            "mixed types use larger ratio"
        ),
        "covered_count": covered0,
        "boundary_count": len(boundary),
        "boundary_ratio": round(len(boundary) / covered0, 4) if covered0 else None,
        "matched_candidates": len(matches),
        "matches": matches,
        "points": boundary,
    }
    (out_dir / "matching.json").write_text(
        json.dumps(matching_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    record = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "inputs": {
            "truth": args.truth,
            "candidates": args.candidates,
            "segment": args.segment,
        },
        "validation": checks,
        "selection": selection,
        "main_curve": main_curve,
        "nmin_curve": nmin_rows,
        "bootstrap": boot,
        "sensitivities": sens,
        "per_type": per_type,
        "boundary": matching_payload,
    }
    (out_dir / "threshold_record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        render_report(
            checks, main_curve, selection, nmin_rows, boot, sens, per_type, boundary,
            s6_warnings,
        ),
        encoding="utf-8",
    )

    print(f"wrote {out_dir}/report.md")
    print(
        f"r1*={selection['r1_star']:.3f} mode={selection['mode']} "
        f"maxF1={selection['max_f1']:.3f}@{selection['flat_peak_r']:.3f} "
        f"r1_90={selection['r1_90']:.3f}"
    )
    return 0


def summarize(records, sparse_check=True):
    sel = select(records, sparse_check=sparse_check)
    r5 = slim(find_record(records, 0.05))
    rstar = sel["r1_star_metrics"]
    r90 = sel["r1_90_metrics"]
    return {
        "selection": {
            "mode": sel["mode"],
            "r1_star": sel["r1_star"],
            "flat_peak_r": sel["flat_peak_r"],
            "max_f1": sel["max_f1"],
            "f1_at_5": sel["f1_at_5"],
            "r1_90": sel["r1_90"],
        },
        "at_5": r5,
        "at_rstar": rstar,
        "at_r90": r90,
    }


def render_report(checks, main_curve, selection, nmin_rows, boot, sens, per_type,
                  boundary, s6_warnings):
    lines = []
    lines += [
        "# 阶段 7 校准报告（N_min / r1）",
        "",
        f"生成时间：{datetime.now(timezone.utc).isoformat()}",
        "",
        "输入与口径见 `truth/calibration_protocol.md`；本报告只写推荐值，不改 `DEFAULT_CONFIG`。",
        "",
        "## 输入校验",
        "",
        "| 项 | 实际 | 期望 |",
        "|---|---|---|",
        f"| 候选 | {checks['candidates']} | 636 |",
        f"| 视角 | {checks['views']} | 135 |",
        f"| 真值点 | {checks['points']} | 181 |",
        f"| 标签 | {checks['labels']} | clean 78 / defect 48 / unsure 9 |",
        f"| base / auto | {checks['base']} / {checks['auto']} | 508 / 128 |",
        f"| type_hint | {checks['type_hint']} | line 361 / blob 275 |",
        f"| r=0、N_min=25 覆盖点 | {checks['covered_at_r0_nmin25']} | 60 |",
        f"| 边界点 | {checks['boundary_points']} ({checks['boundary_ratio']:.1%}) | <=10% |",
        "",
        "停止条件：未触发。",
        "",
        "## 主曲线（N_min=25）",
        "",
        "| r1 | 覆盖点 | recall | TP | FP | precision | F1 | 干净视角正候选 | 整条漏检视角 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    show_rs = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.055, 0.06, 0.07, 0.08, 0.10, 0.15, 0.20]
    for r in show_rs:
        rec = find_record(main_curve, r)
        lines.append(
            f"| {r:.1%} | {rec['covered']} | {fmt_pct(rec['recall'])} | {rec['tp']} | "
            f"{rec['fp']} | {fmt3(rec['precision'])} | {fmt3(rec['f1'])} | "
            f"{rec['clean_pos']} | {rec['whole_miss']} |"
        )
    r5rec = find_record(main_curve, 0.05)
    lines += [
        "",
        "完整 0–20%、步长 0.5pp 的曲线见 `pr_curve.csv`。",
        f"- 5% 按来源：base TP {r5rec['by_source']['base']['tp']}、FP {r5rec['by_source']['base']['fp']}；"
        f"auto TP {r5rec['by_source']['auto']['tp']}、FP {r5rec['by_source']['auto']['fp']}。",
        "",
        "## 选择结果",
        "",
        f"- 最大 F1：**{selection['max_f1']:.3f}**，在 r={selection['flat_peak_r']:.1%}。",
        f"- F1@5%：{selection['f1_at_5']:.3f}；差值 {selection['max_f1'] - selection['f1_at_5']:+.3f}。",
        f"- 无稳定拐点：**{'是' if selection['no_stable_knee'] else '否'}**（最大 F1 是否 <= F1@5% + 0.01）。",
        f"- 结论：`r1* = {selection['r1_star']:.1%}`，模式 `{selection['mode']}`。",
        f"- 召回优先参考 `r1_90 = {selection['r1_90']:.1%}`（最大召回 {selection['max_recall']:.1%} 的 90%）。",
        f"- `r1_90` 指标：覆盖 {selection['r1_90_metrics']['covered']}、TP {selection['r1_90_metrics']['tp']}、"
        f"FP {selection['r1_90_metrics']['fp']}、precision {fmt3(selection['r1_90_metrics']['precision'])}、"
        f"recall {fmt_pct(selection['r1_90_metrics']['recall'])}、F1 {fmt3(selection['r1_90_metrics']['f1'])}。",
        "",
        "### 稀疏类别护栏（非回归口径）",
        "",
        "| 类型 | 总数 | r=5% 覆盖 | r1* 覆盖 | 5% 基线为 0 |",
        "|---|---|---|---|---|",
    ]
    for row in selection["guardrail"]:
        lines.append(
            f"| {row['type']} | {row['total']} | {row['covered_at_5']} | "
            f"{row['covered_at_rstar']} | {'是' if row['zero_baseline'] else '否'} |"
        )
    lines += [
        "",
        "零覆盖类别（`missing_material`、`contamination`）在 margin 0/15 下均无候选覆盖，"
        "该护栏对它们不构成保护；这是候选生成问题，不属于阈值校准范围。",
        "",
        "### 分类型推荐",
        "",
        f"- line：覆盖点 {per_type['line']['covered_at_0']}，最大 F1 {per_type['line']['best_f1']:.3f} @ {per_type['line']['best_r']:.1%}。",
        f"- blob：覆盖点 {per_type['blob']['covered_at_0']}，最大 F1 {per_type['blob']['best_f1']:.3f} @ {per_type['blob']['best_r']:.1%}。",
        f"- 结论：{per_type['decision']['reason']}；建议分类型：**{'是' if per_type['decision']['suggest_split'] else '否'}**。",
        "",
        "## N_min 扫描",
        "",
        "`r1*` 与 5% 下的完整扫描见 `nmin_curve.csv`；两者重合时只保留一组。"
        "下表取 20/25/40/60/80/100px。",
        "",
        "| r1 | N_min | 覆盖点 | TP | FP | precision | recall | F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in nmin_rows:
        if row["n_min"] in {20, 25, 40, 60, 80, 100}:
            lines.append(
                f"| {row['r']:.1%} | {row['n_min']} | {row['covered']} | {row['tp']} | "
                f"{row['fp']} | {fmt3(row['precision'])} | {fmt_pct(row['recall'])} | "
                f"{fmt3(row['f1'])} |"
            )
    lines += ["", "### N_min 观察", ""]
    for r_val in sorted({row["r"] for row in nmin_rows}):
        curve = [row for row in nmin_rows if abs(row["r"] - r_val) < 1e-9]
        at25 = next(row for row in curve if row["n_min"] == 25)
        peak = max(curve, key=lambda x: (x["f1"], x["n_min"]))
        upper = max(row["n_min"] for row in curve)
        shape = (
            f"最高点在扫描上界 {upper}px，未见内部拐点"
            if peak["n_min"] == upper
            else f"最高点在 {peak['n_min']}px，不是扫描上界"
        )
        lines.append(
            f"- r={r_val:.1%}：F1 从 {fmt3(at25['f1'])}（25px，覆盖 {at25['covered']}）"
            f"到 {fmt3(peak['f1'])}（{peak['n_min']}px，覆盖 {peak['covered']}）；{shape}。"
        )
    lines += [
        "- 本轮不据此改 `N_min`：5–100px 的扫描不足以确定平台；"
        "要把 `N_min` 纳入推荐，需另立预注册把范围扩到 100–200 并固定选择规则。",
        "- 本轮维持 `min_defect_px=25`；N_min 只作观察记录。",
        "",
        "## Bootstrap（按组重采样，95% CI）",
        "",
        "| r1 | precision CI | recall CI | F1 CI |",
        "|---|---|---|---|",
    ]
    for key, val in boot.items():
        pi = val["precision"]
        ri = val["recall"]
        fi = val["f1"]
        lines.append(
            f"| {float(key):.1%} | [{fmt3(pi[0])}, {fmt3(pi[1])}] | "
            f"[{fmt_pct(ri[0])}, {fmt_pct(ri[1])}] | [{fmt3(fi[0])}, {fmt3(fi[1])}] |"
        )
    lines += [
        "",
        "## 敏感性",
        "",
        "| 方案 | r1* | r1_90 | 5% 覆盖点 | 5% FP | 5% precision | 5% recall | 5% F1 | r1* 覆盖点 | r1* F1 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, data in sens.items():
        a5 = data["at_5"]
        ar = data["at_rstar"]
        lines.append(
            f"| {name} | {data['selection']['r1_star']:.1%} | "
            f"{data['selection']['r1_90']:.1%} | {a5['covered']} | {a5['fp']} | "
            f"{fmt3(a5['precision'])} | {fmt_pct(a5['recall'])} | {fmt3(a5['f1'])} | "
            f"{ar['covered']} | {fmt3(ar['f1'])} |"
        )
    lines += [
        "",
        f"S2 为一对一贪心匹配；S6 只含 {sens['S6_judged_subset']['n_groups']} 组 "
        f"{sens['S6_judged_subset']['n_points']} 点 / "
        f"{sens['S6_judged_subset']['n_candidates']} 条模型判定，"
        "分母是该子集的真值点，存在选择偏倚；候选来自各自运行、measure 与 636 基线可能不同，只作敏感性。",
        f"S5 的非密集子集只有 {sens['S5_non_dense']['at_5']['total_points']} 个真值点"
        f"（5% 时覆盖 {sens['S5_non_dense']['at_5']['covered']} 个），其 r1*="
        f"{fmt_pct(sens['S5_non_dense']['selection']['r1_star'])} 是极小样本形状，"
        "不作为推荐；S6 的 5% F1 也不能与主口径直接比较。",
        f"S3 的 margin 15 覆盖 {sens['S3_margin15']['at_5']['covered']} 点"
        f"（主口径 {selection['r1_star_metrics']['covered']}），"
        f"F1 {fmt3(sens['S3_margin15']['at_5']['f1'])}"
        f"（主口径 {fmt3(selection['r1_star_metrics']['f1'])}），说明点-in-box 对匹配容差敏感；"
        "主口径仍按 margin 0。",
    ]
    if s6_warnings:
        lines += ["", "S6 警告（前 10 条）：" + "; ".join(s6_warnings[:10])]
    lines += [
        "",
        "## 匹配边界点",
        "",
        f"共 {len(boundary)} 个（覆盖点 {checks['covered_at_r0_nmin25']} 的 "
        f"{checks['boundary_ratio']:.1%}，未超过 10% 停止线）。",
        "",
        "完整候选↔点匹配（含非边界点）见 `matching.json` 的 `matches` 字段；下表只列边界点。",
        "",
        "| 组/视角 | 类型 | 覆盖候选数 | 边界原因 |",
        "|---|---|---|---|",
    ]
    for b in boundary:
        reasons = []
        if b["multi_covered"]:
            reasons.append("多候选")
        if b["type_incompatible"]:
            reasons.append("类型不兼容")
        lines.append(
            f"| {b['group_id']}/{b['view']} | {b['type']} | {len(b['covering'])} | "
            f"{' + '.join(reasons)} |"
        )
    nm_peak = max(nmin_rows, key=lambda x: (x["f1"], x["n_min"]))
    nm_upper = max(x["n_min"] for x in nmin_rows)
    nm_summary = (
        f"N_min 在 5–100px 扫描的最高点在 {nm_upper}px（上界），暂不改"
        if nm_peak["n_min"] == nm_upper
        else f"N_min 在 5–100px 扫描的最高点在 {nm_peak['n_min']}px，暂不改"
    )
    lines += [
        "",
        "## 局限",
        "",
        "- **in-sample**：校准与审计共用冻结真值 v1，PR 是样本内记录，不是留出集性能。",
        f"- {checks['points']} 点中 {checks['d800_points']} 点在 D>=800，"
        f"{checks['dense_group_points']} 点来自 p17/p27/p19；池化曲线被密集划痕组主导，"
        "稀疏类别与 S5 非密集子集必须同时看。",
        "- 命中候选的尺寸基准使用真值类型（oracle type），不校准类型判定；S1 给 type_hint 基准敏感性。",
        "- 主口径 FP 包含宿主 agent 可能拒绝的反光/接缝候选，precision 是下界；recall 是给定候选集的条件召回。",
        "- 多候选/混合类型使用较大 ratio；一个正候选会覆盖它命中的全部点，点-in-box 会高估「测到」的精度。",
        "- confidence 门槛与参考分没有 30 组真值，不校准。",
        "",
        "## 结论",
        "",
        f"本轮推荐 `r1 = {selection['r1_star']:.1%}`（{selection['mode']}），"
        f"`min_defect_px` 维持 25；{nm_summary}。",
        "不修改 `DEFAULT_CONFIG`；新默认值属后续版本动作，需单独记录并跑阶段 9 回归。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
