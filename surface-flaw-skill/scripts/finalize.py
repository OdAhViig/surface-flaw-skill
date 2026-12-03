#!/usr/bin/env python3
"""Stage 5/6: consume host-agent judgments and emit the final per-group report.

The script never judges semantics itself. It validates judgments.json, applies
the size/confidence thresholds, and writes the output contract. Missing
judgments are an error unless --allow-missing is set.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

LINE_TYPES = {"scratch", "scuff", "crack"}
BLOB_TYPES = {"chip", "missing_material", "dent", "contamination", "other"}
DEFECT_TYPES = LINE_TYPES | BLOB_TYPES

# Cross-view matching parameters. Starting values copied from the C6 experiment
# (runs/analysis/pose_match2.py); not calibrated against ground truth.
DEFAULT_MATCH_CONFIG: dict[str, Any] = {
    "pos_max": 0.12,
    "angle_max_deg": 25.0,
    "ratio_max": 2.0,
    "margin_factor": 2.0,
    "weights": {"angle": 0.35, "ratio": 0.08, "type_mismatch": 0.25},
}
DECISION_ACTIONS = {"merge", "split", "keep", "reject"}

DEFAULT_CONFIG: dict[str, Any] = {
    "min_defect_px": 25,
    "r1": 0.05,
    # Per-basis override. Both default to `r1`, so behaviour is unchanged unless
    # an experiment explicitly lowers one channel (e.g. blob 3% for small chips).
    "r1_by_basis": {"line": 0.05, "blob": 0.05},
    "min_confidence": 0.50,
    "score": {
        "anchors": [[0.0, 0.0], [0.05, 0.5], [0.15, 0.8], [0.30, 0.95], [0.50, 1.0]],
        "weights": {
            "scratch": 1.0,
            "scuff": 1.0,
            "crack": 1.0,
            "chip": 1.0,
            "missing_material": 1.0,
            "dent": 1.0,
            "contamination": 0.8,
            "other": 0.7,
        },
    },
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalize_type(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    aliases = {
        "line": "scratch",
        "scrape": "scratch",
        "hole": "dent",
        "pit": "dent",
        "ding": "dent",
        "missing material": "missing_material",
        "missing-material": "missing_material",
        "contam": "contamination",
        "none": "none",
    }
    return aliases.get(value, value)


def measured_type(judged_type: str, type_hint: str) -> str:
    if judged_type in LINE_TYPES or judged_type in BLOB_TYPES:
        return "line" if judged_type in LINE_TYPES else "blob"
    return "line" if type_hint == "line" else "blob"


def build_defect(
    candidate: dict[str, Any],
    judgment: dict[str, Any],
    defect_id: str,
    view_count: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    judged_type = normalize_type(judgment.get("type"))
    basis = measured_type(judged_type, candidate.get("type_hint", "blob"))
    measure = candidate["measure"]
    min_px = float(measure.get("min_defect_px") or measure.get("area_px") or 0)
    ratio = measure.get("size_ratio_line") if basis == "line" else measure.get("size_ratio_blob")
    confidence = float(judgment.get("confidence", 0.0))
    r1 = float((config.get("r1_by_basis") or {}).get(basis, config["r1"]))

    tier_reason = "size_at_or_above_r1"
    if min_px < float(config["min_defect_px"]):
        tier = "unjudgeable"
        tier_reason = "below_min_defect_px"
    elif ratio is None:
        tier = "unjudgeable"
        tier_reason = "no_object_scale"
    elif float(ratio) < r1:
        tier = "below_threshold"
        tier_reason = "size_below_r1"
    elif confidence < float(config["min_confidence"]):
        tier = "below_threshold"
        tier_reason = "low_confidence"
    else:
        tier = "confirmed"

    out_measure: dict[str, Any] = {
        "area_px": measure.get("area_px"),
        "size_ratio": round(float(ratio), 5) if ratio is not None else None,
        "size_ratio_basis": "skeleton_length/D" if basis == "line" else "equivalent_diameter/D",
        "size_ratio_min": round(r1, 5),
        "min_defect_px": measure.get("min_defect_px", measure.get("area_px")),
    }
    if basis == "line":
        out_measure["skeleton_length_px"] = measure.get("skeleton_length_px")
        out_measure["width_px"] = measure.get("width_px")
    else:
        out_measure["equivalent_diameter_px"] = measure.get("equivalent_diameter_px")

    return {
        "id": defect_id,
        "type": judged_type if judged_type != "none" else "other",
        "tier": tier,
        "tier_reason": tier_reason,
        "bbox": candidate["bbox"],
        "measure": out_measure,
        "confidence": round(confidence, 3),
        "evidence_views": [candidate["view"]],
        "present_in": f"1/{view_count}",
        "severity": None,
        "candidate_id": candidate["candidate_id"],
    }


def g_ratio(ratio: float, anchors: list[list[float]]) -> float:
    points = sorted((float(x), float(y)) for x, y in anchors)
    if ratio <= points[0][0]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if ratio <= x1:
            if x1 <= x0:
                return y1
            t = (ratio - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return points[-1][1]


def add_derived_score(report: dict[str, Any], config: dict[str, Any]) -> None:
    score_cfg = config["score"]
    terms = []
    product = 1.0
    for defect in report["defects"]:
        if defect["tier"] == "unjudgeable":
            continue
        ratio = defect["measure"].get("size_ratio")
        if ratio is None:
            continue
        g = g_ratio(float(ratio), score_cfg["anchors"])
        weight = float(score_cfg["weights"].get(defect["type"], 1.0))
        confidence = float(defect.get("confidence", 0.0))
        try:
            k_s, n_s = str(defect["present_in"]).split("/")
            k, n = int(k_s), max(1, int(n_s))
        except (ValueError, AttributeError):
            k, n = 1, 1
        v_present = 0.6 + 0.4 * (k - 1) / max(1, n - 1)
        s = weight * g * (0.5 + 0.5 * confidence) * v_present
        s = min(1.0, max(0.0, s))
        product *= 1.0 - s
        terms.append(
            {
                "defect_id": defect["id"],
                "g_ratio": round(g, 4),
                "weight": weight,
                "confidence": confidence,
                "v_present": round(v_present, 4),
                "s": round(s, 4),
            }
        )
    report["derived_score"] = {
        "value": round(1.0 - product, 4),
        "terms": terms,
        "disclaimer": "Reference only; weights and anchors are uncalibrated and not an evaluator score.",
    }


def mask_stats(mask_path: Path) -> dict[str, Any] | None:
    """Object centroid, equivalent diameter and major-axis angle (OpenCV convention)."""
    import cv2

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    binary = (mask > 0).astype(np.uint8)
    moments = cv2.moments(binary, binaryImage=True)
    if moments["m00"] == 0:
        return None
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    mu20 = moments["mu20"] / moments["m00"]
    mu02 = moments["mu02"] / moments["m00"]
    mu11 = moments["mu11"] / moments["m00"]
    angle = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    area = float(moments["m00"])
    return {
        "centroid": [float(cx), float(cy)],
        "D": math.sqrt(4.0 * area / math.pi),
        "angle_deg": math.degrees(angle) % 180.0,
    }


def undo_rotation(theta_deg: float, vector: np.ndarray) -> np.ndarray:
    """Rotate an image vector by -theta (undo the object's clockwise rotation)."""
    t = math.radians(theta_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([vector[0] * c + vector[1] * s, -vector[0] * s + vector[1] * c])


def angle_diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def same_face(label_a: dict[str, Any], label_b: dict[str, Any]) -> bool:
    faces_a = set(label_a.get("visible_faces") or [])
    faces_b = set(label_b.get("visible_faces") or [])
    if faces_a and faces_b and (faces_a & faces_b):
        return True
    return bool(
        label_a.get("same_face_as_reference") and label_b.get("same_face_as_reference")
    )


def validate_pose(candidates: dict[str, Any], pose: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for group in candidates["groups"]:
        gid = group["group_id"]
        pose_group = pose.get(gid)
        if not pose_group:
            errors.append(f"{gid}: no pose labels")
            continue
        labels = pose_group.get("views") or {}
        for view in group["views"]:
            vid = view["view"]
            label = labels.get(vid)
            if not label:
                errors.append(f"{gid}/{vid}: missing pose label")
                continue
            if label.get("relative_angle_deg") is None:
                errors.append(f"{gid}/{vid}: relative_angle_deg is null")
            if not label.get("visible_faces"):
                errors.append(f"{gid}/{vid}: visible_faces is empty")
    return errors


def build_nodes(
    group: dict[str, Any],
    seg_group: dict[str, Any],
    pose_group: dict[str, Any],
    segment_root: Path,
    match_cfg: dict[str, Any],
    judgments: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    seg_views = {v["view"]: v for v in seg_group.get("views", [])}
    labels = pose_group.get("views") or {}
    nodes: dict[str, dict[str, Any]] = {}
    excluded: list[dict[str, str]] = []
    for view in group["views"]:
        vid = view["view"]
        seg_view = seg_views.get(vid)
        if not seg_view or not seg_view.get("mask_path"):
            reason = "segment view or mask_path missing"
            print(f"warning: {group['group_id']}/{vid}: {reason}; view excluded from cross-view matching", file=sys.stderr)
            excluded.append({"view": vid, "reason": reason})
            continue
        stats = mask_stats(segment_root / seg_view["mask_path"])
        if stats is None:
            reason = "cannot read mask"
            print(f"warning: {group['group_id']}/{vid}: {reason}; view excluded from cross-view matching", file=sys.stderr)
            excluded.append({"view": vid, "reason": reason})
            continue
        label = labels[vid]
        theta = float(label["relative_angle_deg"])
        centroid = np.array(stats["centroid"])
        for candidate in view.get("candidates", []):
            # Cross-view matching only clusters candidates the agent accepted.
            # Explicitly rejected candidates must not create clusters or montages.
            # Unanswered candidates stay in, because their semantics are unknown.
            judgment = (judgments or {}).get(candidate["candidate_id"])
            if judgment is not None and judgment.get("is_defect") is False:
                continue
            x, y, w, h = candidate["bbox"]
            center = np.array([x + w / 2.0, y + h / 2.0])
            p = undo_rotation(theta, (center - centroid) / stats["D"])
            angle_abs = candidate.get("angle_abs_deg")
            if angle_abs is None and candidate.get("angle_rel_deg") is not None:
                angle_abs = (stats["angle_deg"] + float(candidate["angle_rel_deg"])) % 180.0
            line = None if angle_abs is None else (float(angle_abs) - theta) % 180.0
            nodes[candidate["candidate_id"]] = {
                "id": candidate["candidate_id"],
                "view": vid,
                "group_id": group["group_id"],
                "bbox": candidate["bbox"],
                "p": p.tolist(),
                "line": line,
                "ratio": (candidate.get("measure") or {}).get("size_ratio_line"),
                "type": candidate.get("type_hint"),
            }
    return nodes, excluded


def pair_cost(a: dict[str, Any], b: dict[str, Any], cfg: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    weights = cfg["weights"]
    pa, pb = np.array(a["p"]), np.array(b["p"])
    d = float(np.linalg.norm(pa - pb))
    ad = angle_diff(a["line"], b["line"])
    ra, rb = a.get("ratio"), b.get("ratio")
    rr = None
    if ra and rb:
        rr = max(ra, rb) / max(1e-9, min(ra, rb))
    type_pen = float(weights["type_mismatch"]) if (
        a.get("type") and b.get("type") and a["type"] != b["type"]
    ) else 0.0
    cost = d + type_pen
    if ad is not None:
        cost += float(weights["angle"]) * (ad / 90.0)
    if rr is not None:
        cost += float(weights["ratio"]) * math.log(rr)
    return cost, {"d": d, "angle": ad, "ratio_ratio": rr, "type_pen": type_pen}


def eligible_pairs(
    nodes: dict[str, dict[str, Any]],
    view_ids: list[str],
    labels: dict[str, Any],
    cfg: dict[str, Any],
) -> list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]]:
    rows = []
    for va, vb in itertools.combinations(view_ids, 2):
        if not same_face(labels[va], labels[vb]):
            continue
        a_nodes = [n for n in nodes.values() if n["view"] == va]
        b_nodes = [n for n in nodes.values() if n["view"] == vb]
        for a in a_nodes:
            for b in b_nodes:
                cost, detail = pair_cost(a, b, cfg)
                if detail["d"] > float(cfg["pos_max"]):
                    continue
                if detail["angle"] is not None and detail["angle"] > float(cfg["angle_max_deg"]):
                    continue
                if detail["ratio_ratio"] is not None and detail["ratio_ratio"] > float(cfg["ratio_max"]):
                    continue
                rows.append((cost, a, b, detail))
    rows.sort(key=lambda row: row[0])
    return rows


def propose_group(
    group_id: str,
    nodes: dict[str, dict[str, Any]],
    view_ids: list[str],
    labels: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    rows = eligible_pairs(nodes, view_ids, labels, cfg)
    by_view_pair: dict[tuple[str, str], list] = {}
    for cost, a, b, detail in rows:
        by_view_pair.setdefault(tuple(sorted((a["view"], b["view"]))), []).append(
            (cost, a, b, detail)
        )
    mutual: list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for pair_rows in by_view_pair.values():
        best_a: dict[str, tuple[float, str]] = {}
        best_b: dict[str, tuple[float, str]] = {}
        for cost, a, b, _ in pair_rows:
            if a["id"] not in best_a or cost < best_a[a["id"]][0]:
                best_a[a["id"]] = (cost, b["id"])
            if b["id"] not in best_b or cost < best_b[b["id"]][0]:
                best_b[b["id"]] = (cost, a["id"])
        for row in pair_rows:
            cost, a, b, _ = row
            if best_a[a["id"]][1] == b["id"] and best_b[b["id"]][1] == a["id"]:
                mutual.append(row)
    mutual.sort(key=lambda row: row[0])

    # All mutual edges define proposal components, including conflicting ones;
    # a conflict must surface as a pending cluster, never as two silent singles.
    parent_all = {n: n for n in nodes}

    def find_all(x: str) -> str:
        while parent_all[x] != x:
            parent_all[x] = parent_all[parent_all[x]]
            x = parent_all[x]
        return x

    for _, a, b, _ in mutual:
        ra, rb = find_all(a["id"]), find_all(b["id"])
        if ra != rb:
            parent_all[rb] = ra
    components: dict[str, set[str]] = {}
    for n in nodes:
        components.setdefault(find_all(n), set()).add(n)
    component_list = [m for m in components.values() if len(m) > 1]

    # Kept edges apply the one-candidate-per-view constraint, cheapest first.
    parent = {n: n for n in nodes}
    members = {n: {n} for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kept_edges: set[tuple[str, str]] = set()
    # Only edges rejected because the two components share a view are conflicts.
    # An edge skipped because its endpoints are already connected is a redundant
    # cycle edge (e.g. the third edge of a three-view clique), not a conflict.
    conflict_edges: set[tuple[str, str]] = set()
    for cost, a, b, _ in mutual:
        edge = tuple(sorted((a["id"], b["id"])))
        ra, rb = find(a["id"]), find(b["id"])
        if ra == rb:
            continue
        if any(nodes[x]["view"] == nodes[y]["view"] for x in members[ra] for y in members[rb]):
            conflict_edges.add(edge)
            continue
        parent[rb] = ra
        members[ra] |= members[rb]
        kept_edges.add(edge)

    # Alternatives within the same view pair, used for the margin test. Edges
    # against a third view are not alternatives for this pair and must not make
    # an otherwise unambiguous match look ambiguous.
    def edge_margin(a_id: str, b_id: str, cost: float) -> float | None:
        pair_rows = by_view_pair.get(
            tuple(sorted((nodes[a_id]["view"], nodes[b_id]["view"]))), []
        )
        alts = []
        for other_cost, a, b, _ in pair_rows:
            if {a["id"], b["id"]} == {a_id, b_id}:
                continue
            if a_id in (a["id"], b["id"]) or b_id in (a["id"], b["id"]):
                alts.append(other_cost)
        if not alts:
            return None
        return min(alts) / max(cost, 1e-9)

    high: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for index, component in enumerate(sorted(component_list, key=lambda m: sorted(m)[0]), start=1):
        member_ids = sorted(component)
        views = [nodes[cid]["view"] for cid in member_ids]
        edges = [
            (cost, a, b)
            for cost, a, b, _ in mutual
            if a["id"] in component and b["id"] in component
        ]
        reason = None
        if len(set(views)) != len(views):
            reason = "same_view_conflict"
        elif any(tuple(sorted((a["id"], b["id"]))) in conflict_edges for _, a, b in edges):
            reason = "edge_conflict"
        else:
            for cost, a, b in edges:
                margin = edge_margin(a["id"], b["id"], cost)
                if margin is not None and margin < float(cfg["margin_factor"]):
                    reason = "low_margin"
                    break
        entry = {
            "cluster_id": f"{group_id}-{'h' if reason is None else 'p'}{index:02d}",
            "members": member_ids,
            "views": sorted(set(views)),
            "edges": [
                {
                    "a": a["id"],
                    "b": b["id"],
                    "cost": round(cost, 5),
                    "margin": (
                        None
                        if (margin := edge_margin(a["id"], b["id"], cost)) is None
                        else round(margin, 4)
                    ),
                }
                for cost, a, b in edges
            ],
        }
        if reason is None:
            high.append(entry)
        else:
            entry["reason"] = reason
            pending.append(entry)

    clustered = {cid for component in component_list for cid in component}
    singles = sorted(cid for cid in nodes if cid not in clustered)
    return {
        "high_confidence_clusters": high,
        "pending_clusters": pending,
        "singles": singles,
    }


def render_pending_montage(
    nodes: dict[str, dict[str, Any]],
    cluster: dict[str, Any],
    image_map: dict[str, Path],
    out_path: Path,
    tile: int = 240,
) -> str | None:
    import cv2

    tiles = []
    for cid in cluster["members"]:
        node = nodes[cid]
        img = cv2.imread(str(image_map[node["view"]]))
        if img is None:
            continue
        x, y, w, h = node["bbox"]
        margin = int(max(30, 0.8 * max(w, h)))
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(img.shape[1], x + w + margin), min(img.shape[0], y + h + margin)
        crop = cv2.resize(img[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_AREA)
        label = cid.replace(node["group_id"] + "-", "").encode("ascii", "replace").decode()
        cv2.putText(crop, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
        tiles.append(crop)
    if not tiles:
        return None
    montage = np.hstack(tiles)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), montage, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return str(out_path)


def validate_decisions(
    proposals: dict[str, Any], decisions_doc: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    errors: list[str] = []
    decisions: dict[str, dict[str, Any]] = {}
    if not isinstance(decisions_doc, dict):
        return decisions, ["cluster decisions must be a JSON object with a 'decisions' list"]
    raw_decisions = decisions_doc.get("decisions", [])
    if not isinstance(raw_decisions, list):
        return decisions, ["'decisions' must be a list"]
    for item in raw_decisions:
        if not isinstance(item, dict):
            errors.append(f"decision must be an object, got {item!r}")
            continue
        cid = item.get("cluster_id")
        if not cid:
            errors.append(f"decision without cluster_id: {item!r}")
            continue
        if cid in decisions:
            errors.append(f"duplicate decision for {cid}")
        action = item.get("action")
        if action not in DECISION_ACTIONS:
            errors.append(f"{cid}: action must be one of {sorted(DECISION_ACTIONS)}, got {action!r}")
        decisions[cid] = item

    expected: dict[str, dict[str, Any]] = {}
    for group in proposals["groups"].values():
        for cluster in group["pending_clusters"]:
            expected[cluster["cluster_id"]] = cluster
    missing = sorted(set(expected) - set(decisions))
    extra = sorted(set(decisions) - set(expected))
    if missing:
        errors.append(f"no decision for pending clusters: {missing}")
    if extra:
        errors.append(f"decisions reference unknown clusters: {extra}")

    for cid, item in decisions.items():
        cluster = expected.get(cid)
        if not cluster:
            continue
        action = item.get("action")
        groups = item.get("groups")
        if action == "split":
            if groups is not None:
                if not isinstance(groups, list) or any(
                    not isinstance(sub, list) or not sub for sub in groups
                ):
                    errors.append(f"{cid}: split groups must be a list of non-empty lists")
                else:
                    flat = [m for sub in groups for m in sub]
                    if any(not isinstance(m, str) for m in flat):
                        errors.append(f"{cid}: split groups must contain candidate id strings")
                    elif sorted(flat) != sorted(cluster["members"]):
                        errors.append(
                            f"{cid}: split groups must partition {cluster['members']} exactly"
                        )
                    else:
                        seen: set[str] = set()
                        for sub in groups:
                            for m in sub:
                                if m in seen:
                                    errors.append(f"{cid}: {m} appears in multiple split groups")
                                seen.add(m)
        elif groups is not None:
            errors.append(f"{cid}: groups is only allowed with action=split")
    return decisions, errors


def units_from_proposals(
    proposal_group: dict[str, Any],
    decisions: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, str], list[str]]:
    """Turn proposals + agent decisions into aggregation units.

    Returns (units, forced_reject, errors). Each unit is one physical defect
    instance with the candidate ids that evidence it.
    """
    units: list[dict[str, Any]] = []
    forced_reject: dict[str, str] = {}
    errors: list[str] = []
    for cluster in proposal_group["high_confidence_clusters"]:
        units.append(
            {
                "candidate_ids": list(cluster["members"]),
                "cluster_id": cluster["cluster_id"],
                "pending_confirmation": False,
            }
        )
    for cluster in proposal_group["pending_clusters"]:
        cid = cluster["cluster_id"]
        decision = decisions.get(cid, {})
        action = decision.get("action")
        if action == "merge":
            units.append(
                {
                    "candidate_ids": list(cluster["members"]),
                    "cluster_id": cid,
                    "pending_confirmation": False,
                }
            )
        elif action == "split":
            groups = decision.get("groups")
            if groups is None:
                groups = [[member] for member in cluster["members"]]
            # A split group may hold two candidates from one view when the CV
            # stage cut one long line into two segments; the agent's explicit
            # grouping overrides the one-candidate-per-view clustering rule.
            for sub in groups:
                units.append(
                    {
                        "candidate_ids": list(sub),
                        "cluster_id": cid,
                        "pending_confirmation": False,
                    }
                )
        elif action == "keep":
            for member in cluster["members"]:
                units.append(
                    {
                        "candidate_ids": [member],
                        "cluster_id": cid,
                        "pending_confirmation": True,
                    }
                )
        elif action == "reject":
            reason = decision.get("reason") or "agent_rejected_cluster"
            for member in cluster["members"]:
                forced_reject[member] = str(reason)
        else:
            errors.append(f"{cid}: unresolved action {action!r}")
    for single in proposal_group["singles"]:
        units.append(
            {
                "candidate_ids": [single],
                "cluster_id": None,
                "pending_confirmation": False,
            }
        )
    return units, forced_reject, errors


def annotate_group(
    report: dict[str, Any],
    seg_group: dict[str, Any],
    input_root: Path,
    out_root: Path,
    sources: dict[str, list[tuple[str, list[int]]]] | None = None,
) -> None:
    import cv2

    view_map = {v["view"]: v for v in seg_group.get("views", [])}
    by_view: dict[str, list[tuple[list[int], str, tuple[int, int, int], int]]] = {}
    colors = {
        "confirmed": (0, 180, 0),
        "below_threshold": (0, 200, 220),
        "unjudgeable": (0, 0, 255),
    }
    for d in report["defects"]:
        entries = (
            sources.get(d["id"], [])
            if sources is not None
            else [(view, d["bbox"]) for view in d["evidence_views"]]
        )
        for view, bbox in entries:
            by_view.setdefault(view, []).append(
                (bbox, f"{d['id']} {d['type']} {d['tier']}", colors.get(d["tier"], (0, 180, 0)), 3)
            )
    for r in report["rejected"]:
        view = r.get("view")
        if view:
            by_view.setdefault(view, []).append(
                (r["bbox"], f"rejected:{r.get('reason') or 'other'}", (150, 150, 150), 1)
            )

    annotated: list[str] = []
    for view, entries in by_view.items():
        meta = view_map.get(view)
        if not meta:
            continue
        image_path = input_root / meta["image_path"]
        img = cv2.imread(str(image_path))
        if img is None:
            continue
        for bbox, label, color, thickness in entries:
            x, y, w, h = bbox
            cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
            text_y = max(18, y - 8)
            cv2.putText(
                img,
                label,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                label,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
        max_side = max(img.shape[:2])
        if max_side > 1600:
            scale = 1600.0 / max_side
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out_path = out_root / report["group_id"] / "annotated" / f"{view}.jpg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        annotated.append(str(out_path.relative_to(out_root)))
    report["annotated_image"] = annotated[0] if annotated else None
    report["annotated_images"] = annotated


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply host-agent judgments and emit final reports.")
    parser.add_argument("--candidates", default="runs/candidates/candidates.json")
    parser.add_argument("--judgments", default="runs/candidates/judgments.json")
    parser.add_argument("--segment", default="runs/segment/segment.json")
    parser.add_argument("--input", default="images", help="root directory containing the source images")
    parser.add_argument("--out", default="runs/final")
    parser.add_argument("--allow-missing", action="store_true", help="mark unanswered candidates as pending")
    parser.add_argument("--config", default=None, help="optional JSON overriding thresholds")
    parser.add_argument(
        "--pose",
        default=None,
        help="pose_labels.json; enables cross-view aggregation and requires every view to be labelled",
    )
    parser.add_argument(
        "--cluster-decisions",
        default=None,
        help="cluster_decisions.json answering every pending cluster",
    )
    parser.add_argument("--match-config", default=None, help="optional JSON overriding cross-view matching")
    args = parser.parse_args()

    candidates_path = Path(args.candidates).expanduser().resolve()
    judgments_path = Path(args.judgments).expanduser().resolve()
    segment_path = Path(args.segment).expanduser().resolve()
    input_root = Path(args.input).expanduser().resolve()
    out_root = Path(args.out).expanduser().resolve()
    pose_path = Path(args.pose).expanduser().resolve() if args.pose else None
    decisions_path = (
        Path(args.cluster_decisions).expanduser().resolve() if args.cluster_decisions else None
    )
    for path in (candidates_path, segment_path, pose_path):
        if path is not None and not path.exists():
            print(f"error: missing {path}", file=sys.stderr)
            return 2
    if not judgments_path.exists():
        print(f"error: missing {judgments_path}", file=sys.stderr)
        return 2
    if decisions_path is not None and not decisions_path.exists():
        print(f"error: missing {decisions_path}", file=sys.stderr)
        return 2

    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        override = load_json(Path(args.config))
        for key, value in override.items():
            config[key] = value
    match_config = json.loads(json.dumps(DEFAULT_MATCH_CONFIG))
    if args.match_config:
        override = load_json(Path(args.match_config))
        for key, value in override.items():
            if isinstance(value, dict):
                match_config.setdefault(key, {}).update(value)
            else:
                match_config[key] = value

    candidates = load_json(candidates_path)
    segment = load_json(segment_path)
    judgments_doc = load_json(judgments_path)
    raw_judgments = judgments_doc.get("judgments", [])
    judgments: dict[str, dict[str, Any]] = {}
    duplicate_ids: list[str] = []
    for item in raw_judgments:
        cid = item.get("candidate_id")
        if not cid:
            print(f"error: judgment without candidate_id: {item!r}", file=sys.stderr)
            return 2
        if cid in judgments:
            duplicate_ids.append(cid)
        judgments[cid] = item
    if duplicate_ids:
        print(f"error: duplicate judgment ids: {sorted(set(duplicate_ids))}", file=sys.stderr)
        return 2

    known_ids = {
        c["candidate_id"]
        for group in candidates["groups"]
        for view in group["views"]
        for c in view.get("candidates", [])
    }
    missing = sorted(known_ids - set(judgments))
    extra = sorted(set(judgments) - known_ids)
    if extra:
        print(f"error: judgments reference unknown candidates: {extra}", file=sys.stderr)
        return 2
    if missing and not args.allow_missing:
        print(f"error: {len(missing)} candidates have no judgment: {missing}", file=sys.stderr)
        print("hint: answer every candidate, or pass --allow-missing", file=sys.stderr)
        return 2

    segment_groups = {g["group_id"]: g for g in segment.get("groups", [])}
    candidate_by_id: dict[str, dict[str, Any]] = {}
    for group in candidates["groups"]:
        for view in group["views"]:
            for candidate in view.get("candidates", []):
                candidate_by_id[candidate["candidate_id"]] = candidate

    judgment_errors: list[str] = []
    for cid, item in judgments.items():
        if not isinstance(item, dict):
            judgment_errors.append(f"{cid}: judgment must be an object")
            continue
        is_defect = item.get("is_defect")
        if not isinstance(is_defect, bool):
            judgment_errors.append(f"{cid}: is_defect must be true/false")
            continue
        confidence = item.get("confidence")
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0.0 <= float(confidence) <= 1.0
        ):
            judgment_errors.append(f"{cid}: confidence must be a number in [0, 1]")
        judged_type = normalize_type(item.get("type"))
        allowed = DEFECT_TYPES if is_defect else {"none"}
        if judged_type not in allowed:
            judgment_errors.append(
                f"{cid}: type must be one of {sorted(allowed)}, got {item.get('type')!r}"
            )
    if judgment_errors:
        for message in judgment_errors:
            print(f"error: {message}", file=sys.stderr)
        return 2

    if decisions_path is not None and pose_path is None:
        print("error: --cluster-decisions requires --pose", file=sys.stderr)
        return 2

    proposals: dict[str, Any] | None = None
    decisions: dict[str, dict[str, Any]] = {}
    if pose_path is not None:
        pose = load_json(pose_path)
        pose_errors = validate_pose(candidates, pose)
        if pose_errors:
            for message in pose_errors:
                print(f"error: {message}", file=sys.stderr)
            return 2
        proposals = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "executor": "host-agent",
            "pose_labels": str(pose_path),
            "match_config": match_config,
            "groups": {},
        }
        for group in candidates["groups"]:
            group_id = group["group_id"]
            seg_group = segment_groups.get(group_id, {})
            nodes, excluded_views = build_nodes(
                group, seg_group, pose[group_id], segment_path.parent, match_config, judgments
            )
            view_ids = [view["view"] for view in group["views"]]
            proposal = propose_group(
                group_id, nodes, view_ids, pose[group_id]["views"], match_config
            )
            proposal["excluded_views"] = excluded_views
            excluded_reasons = {item["view"]: item["reason"] for item in excluded_views}
            proposal["unjudgeable_candidates"] = [
                {"candidate_id": candidate["candidate_id"], "reason": excluded_reasons[view["view"]]}
                for view in group["views"]
                if view["view"] in excluded_reasons
                for candidate in view.get("candidates", [])
            ]
            image_map = {
                view["view"]: input_root / view["image_path"] for view in group["views"]
            }
            for cluster in proposal["pending_clusters"]:
                target = out_root / "pending_clusters" / f"{cluster['cluster_id']}.jpg"
                cluster["montage"] = render_pending_montage(nodes, cluster, image_map, target)
            proposals["groups"][group_id] = proposal
        out_root.mkdir(parents=True, exist_ok=True)
        proposals_path = out_root / "proposals.json"
        proposals_path.write_text(
            json.dumps(proposals, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        if decisions_path is not None:
            decisions, decision_errors = validate_decisions(proposals, load_json(decisions_path))
            if decision_errors:
                for message in decision_errors:
                    print(f"error: {message}", file=sys.stderr)
                return 2
        else:
            pending_total = sum(
                len(g["pending_clusters"]) for g in proposals["groups"].values()
            )
            if pending_total:
                print(
                    f"error: {pending_total} pending cluster(s) need agent decisions; "
                    f"review {out_root / 'pending_clusters'} and write cluster_decisions.json",
                    file=sys.stderr,
                )
                print(f"wrote {proposals_path}", file=sys.stderr)
                return 2

    reports: list[dict[str, Any]] = []
    for group in candidates["groups"]:
        group_id = group["group_id"]
        seg_group = segment_groups.get(group_id, {})
        view_count = len(seg_group.get("views", [])) or len(group["views"])
        annot_sources: dict[str, list[tuple[str, list[int]]]] | None = (
            {} if proposals is not None else None
        )
        excluded_views = (
            proposals["groups"][group_id].get("excluded_views", [])
            if proposals is not None
            else []
        )
        unjudgeable_candidates = (
            proposals["groups"][group_id].get("unjudgeable_candidates", [])
            if proposals is not None
            else []
        )
        if proposals is not None:
            units, forced_reject, unit_errors = units_from_proposals(
                proposals["groups"][group_id], decisions
            )
            if unit_errors:
                for message in unit_errors:
                    print(f"error: {message}", file=sys.stderr)
                return 2
        else:
            units = [
                {
                    "candidate_ids": [candidate["candidate_id"]],
                    "cluster_id": None,
                    "pending_confirmation": False,
                }
                for view in group["views"]
                for candidate in view.get("candidates", [])
            ]
            forced_reject = {}

        defects: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        pending: list[str] = []
        handled: set[str] = set()
        for unit in units:
            members: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for cid in unit["candidate_ids"]:
                handled.add(cid)
                candidate = candidate_by_id[cid]
                judgment = judgments.get(cid)
                if cid in forced_reject:
                    rejected.append(
                        {
                            "candidate_id": cid,
                            "view": candidate["view"],
                            "type": "none",
                            "reason": forced_reject[cid],
                            "confidence": round(float((judgment or {}).get("confidence", 0.0)), 3),
                            "bbox": candidate["bbox"],
                        }
                    )
                    continue
                if judgment is None:
                    pending.append(cid)
                    continue
                is_defect = judgment.get("is_defect")
                if not isinstance(is_defect, bool):
                    print(f"error: {cid}: is_defect must be true/false, got {is_defect!r}", file=sys.stderr)
                    return 2
                if not is_defect:
                    rejected.append(
                        {
                            "candidate_id": cid,
                            "view": candidate["view"],
                            "type": normalize_type(judgment.get("type")) or "none",
                            "reason": judgment.get("reason") or "",
                            "confidence": round(float(judgment.get("confidence", 0.0)), 3),
                            "bbox": candidate["bbox"],
                        }
                    )
                    continue
                members.append((candidate, judgment))
            if not members:
                continue

            rank = {"confirmed": 0, "below_threshold": 1, "unjudgeable": 2}
            built = [
                build_defect(candidate, judgment, "tmp", view_count, config)
                for candidate, judgment in members
            ]
            best = sorted(
                range(len(built)),
                key=lambda i: (
                    rank.get(built[i]["tier"], 3),
                    -(built[i]["measure"]["size_ratio"] or 0),
                ),
            )[0]
            defect = built[best]
            defect["id"] = f"d{len(defects) + 1}"
            evidence_views = sorted({candidate["view"] for candidate, _ in members})
            defect["evidence_views"] = evidence_views
            defect["present_in"] = f"{len(evidence_views)}/{view_count}"
            if proposals is not None:
                defect["candidate_ids"] = [candidate["candidate_id"] for candidate, _ in members]
                # Singles have no cluster; keep the key present with null.
                defect["cluster_id"] = unit["cluster_id"]
                if unit["pending_confirmation"]:
                    defect["pending_confirmation"] = True
                annot_sources.setdefault(defect["id"], [])
                annot_sources[defect["id"]] = [
                    (candidate["view"], candidate["bbox"]) for candidate, _ in members
                ]
            defects.append(defect)

        # Candidates in a view excluded from cross-view matching (unreadable or
        # missing mask) cannot be measured reliably. Keep them as unjudgeable
        # records instead of dropping them from the report.
        for item in unjudgeable_candidates:
            cid = item["candidate_id"]
            if cid in handled:
                continue
            handled.add(cid)
            candidate = candidate_by_id[cid]
            judgment = judgments.get(cid)
            if judgment is None:
                pending.append(cid)
                continue
            if not judgment.get("is_defect"):
                rejected.append(
                    {
                        "candidate_id": cid,
                        "view": candidate["view"],
                        "type": normalize_type(judgment.get("type")) or "none",
                        "reason": judgment.get("reason") or item["reason"],
                        "confidence": round(float(judgment.get("confidence", 0.0)), 3),
                        "bbox": candidate["bbox"],
                    }
                )
                continue
            defect = build_defect(candidate, judgment, "tmp", view_count, config)
            defect["id"] = f"d{len(defects) + 1}"
            defect["tier"] = "unjudgeable"
            defect["tier_reason"] = "no_object_scale"
            defect["evidence_views"] = [candidate["view"]]
            defect["present_in"] = f"1/{view_count}"
            if proposals is not None:
                defect["candidate_ids"] = [cid]
                defect["cluster_id"] = None
                annot_sources.setdefault(defect["id"], [])
                annot_sources[defect["id"]] = [(candidate["view"], candidate["bbox"])]
            defects.append(defect)

        for cid, reason in forced_reject.items():
            if cid in handled:
                continue
            candidate = candidate_by_id[cid]
            judgment = judgments.get(cid) or {}
            rejected.append(
                {
                    "candidate_id": cid,
                    "view": candidate["view"],
                    "type": normalize_type(judgment.get("type")) or "none",
                    "reason": reason,
                    "confidence": round(float(judgment.get("confidence", 0.0)), 3),
                    "bbox": candidate["bbox"],
                }
            )

        rank = {"confirmed": 0, "below_threshold": 1, "unjudgeable": 2}
        defects.sort(
            key=lambda d: (rank.get(d["tier"], 3), -(d["measure"]["size_ratio"] or 0))
        )
        if annot_sources is not None:
            remapped: dict[str, list[tuple[str, list[int]]]] = {}
            for index, defect in enumerate(defects, start=1):
                remapped[f"d{index}"] = annot_sources.get(defect["id"], [])
                defect["id"] = f"d{index}"
            annot_sources = remapped
        else:
            for index, defect in enumerate(defects, start=1):
                defect["id"] = f"d{index}"

        confirmed = sum(1 for d in defects if d["tier"] == "confirmed")
        below = sum(1 for d in defects if d["tier"] == "below_threshold")
        unjudgeable = sum(1 for d in defects if d["tier"] == "unjudgeable")
        pending_confirmation = sum(1 for d in defects if d.get("pending_confirmation"))
        view_quality = [
            {
                "view": v["view"],
                "tier": v.get("quality", {}).get("tier", "unknown"),
                "flags": v.get("quality", {}).get("flags", []),
            }
            for v in seg_group.get("views", [])
        ]
        diameters = [
            float(v["object"]["equivalent_diameter_px"])
            for v in seg_group.get("views", [])
            if (v.get("object") or {}).get("equivalent_diameter_px")
        ]
        unjudgeable_views = [
            {"view": v["view"], "reason": "; ".join(v["flags"]) or "mask_failed"}
            for v in view_quality
            if v["tier"] == "fail"
        ]
        known_unjudgeable = {item["view"] for item in unjudgeable_views}
        for item in excluded_views:
            if item["view"] not in known_unjudgeable:
                unjudgeable_views.append(item)
                known_unjudgeable.add(item["view"])
        report = {
            "group_id": group_id,
            "object": {
                "mask_ok": not unjudgeable_views,
                "equivalent_diameter_px": round(float(statistics.median(diameters)), 2)
                if diameters
                else None,
            },
            "summary": {
                "confirmed": confirmed,
                "below_threshold": below,
                "unjudgeable": unjudgeable,
                "pending_confirmation": pending_confirmation,
                "unjudgeable_views": unjudgeable_views,
                "rejected": len(rejected),
                "pending": len(pending),
                "view_count": view_count,
            },
            "views": view_quality,
            "defects": defects,
            "rejected": rejected,
            "pending": pending,
            "annotated_image": None,
        }
        add_derived_score(report, config)
        annotate_group(report, seg_group, input_root, out_root, annot_sources)
        reports.append(report)
        group_dir = out_root / group_id
        group_dir.mkdir(parents=True, exist_ok=True)
        (group_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    run_meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "executor": "host-agent",
        "skill_version": "0.4.0",
        "aggregation": (
            "cross-view clusters; pending clusters confirmed by host agent"
            if proposals is not None
            else "per-view; no --pose labels supplied"
        ),
        "thresholds": config,
        "match_config": match_config if proposals is not None else None,
        "inputs": {
            "candidates": str(candidates_path),
            "judgments": str(judgments_path),
            "segment": str(segment_path),
            "pose": str(pose_path) if pose_path else None,
            "cluster_decisions": str(decisions_path) if decisions_path else None,
        },
    }
    final = {"run_meta": run_meta, "groups": reports}
    out_root.mkdir(parents=True, exist_ok=True)
    final_path = out_root / "final.json"
    final_path.write_text(
        json.dumps(final, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    for report in reports:
        s = report["summary"]
        print(
            f"{report['group_id']}: confirmed={s['confirmed']} below={s['below_threshold']} "
            f"unjudgeable={s['unjudgeable']} rejected={s['rejected']} pending={s['pending']}"
        )
    print(f"wrote {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
