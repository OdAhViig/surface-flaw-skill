#!/usr/bin/env python3
"""Build the 135-view truth-review pack for whole-defect-miss auditing.

Inputs are local run artifacts (gitignored):
  runs/full30/segment/segment.json     object mask / D / solidity
  runs/full30_rel/candidates.json      candidates after auto-proposals (636)

Outputs (tracked, no images):
  truth/views.template.json   blank review template in risk order
  truth/views.csv             spreadsheet fallback for manual labeling
  truth/risk_manifest.json    risk flags; do NOT open before labeling
  truth/review.html           blind click-to-label gallery (uses ../images/)

The review order is risk-sorted, but the gallery deliberately hides candidate
counts and existing judgments so the reviewer is not anchored.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SEGMENT = ROOT / "runs" / "full30" / "segment" / "segment.json"
CANDIDATES = ROOT / "runs" / "full30_rel" / "candidates.json"

KNOWN_POSITIVE_GROUPS = {"item-p11", "item-p19"}
KNOWN_POSITIVE_VIEWS = {("item-p04", "view-03"), ("item-p10", "view-02")}
# Historical negative controls. p08 is now annotated as possible contamination
# (low confidence) in views_truth.json; keep it here so build_review.py still
# reproduces the frozen 135-view review order.
KNOWN_NEGATIVE_GROUPS = {"item-p08", "item-p16"}

CSV_COLUMNS = ["order", "group_id", "view", "image_path", "label", "defects", "notes"]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_counts(path: Path) -> dict[tuple[str, str], dict[str, int]]:
    run = load_json(path)
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for group in run["groups"]:
        for view in group["views"]:
            key = (group["group_id"], view["view"])
            sources: dict[str, int] = {}
            for cand in view.get("candidates", []):
                suffix = str(cand.get("candidate_id", "")).rsplit("-", 1)[-1]
                if suffix.startswith("c"):
                    kind = "base"
                elif suffix.startswith("a"):
                    kind = "auto"
                elif suffix.startswith("p"):
                    kind = "proposal"
                else:
                    kind = "other"
                sources[kind] = sources.get(kind, 0) + 1
            counts[key] = {
                "total": len(view.get("candidates", [])),
                "base": sources.get("base", 0),
                "auto": sources.get("auto", 0),
                "proposal": sources.get("proposal", 0),
            }
    return counts


def risk_row(group_id: str, view: dict[str, Any], counts: dict[str, int]) -> dict[str, Any]:
    obj = view["object"]
    d = float(obj["equivalent_diameter_px"])
    solidity = float(obj["solidity"])
    count = int(counts["total"])
    flags: list[str] = []
    if d < 200.0:
        flags.append("D<200_auto_skipped")
    if count == 0:
        flags.append("zero_candidate")
    elif count <= 2:
        flags.append("low_candidate")
    if (group_id, view["view"]) in KNOWN_POSITIVE_VIEWS or group_id in KNOWN_POSITIVE_GROUPS:
        flags.append("known_positive")
    if group_id in KNOWN_NEGATIVE_GROUPS:
        flags.append("known_negative")
    if solidity < 0.5:
        flags.append("low_solidity")
    if 180.0 <= d <= 220.0:
        flags.append("D_near_gate")
    if count >= 10:
        flags.append("high_candidate")

    # Lower tier = review first. Whole-defect-miss risk dominates; known
    # positives come after the empty/low-candidate views so new misses are not
    # buried under already-confirmed cases.
    if d < 200.0 and count == 0:
        tier = 0
    elif d < 200.0 and count <= 2:
        tier = 1
    elif count == 0:
        tier = 2
    elif "known_positive" in flags:
        tier = 3
    elif solidity < 0.5:
        tier = 4
    elif 180.0 <= d <= 220.0:
        tier = 5
    elif count <= 2:
        tier = 6
    else:
        tier = 7

    return {
        "tier": tier,
        "group_id": group_id,
        "view": view["view"],
        "image_path": view["image_path"],
        "object_d": round(d, 2),
        "solidity": round(solidity, 4),
        "candidate_count": count,
        "candidate_sources": {k: counts[k] for k in ("base", "auto", "proposal")},
        "risk_flags": flags,
    }


def build_rows() -> list[dict[str, Any]]:
    segment = load_json(SEGMENT)
    counts = candidate_counts(CANDIDATES)
    rows = []
    for group in segment["groups"]:
        for view in group["views"]:
            key = (group["group_id"], view["view"])
            rows.append(risk_row(group["group_id"], view, counts.get(key, {"total": 0, "base": 0, "auto": 0, "proposal": 0})))
    rows.sort(key=lambda r: (r["tier"], r["candidate_count"], r["object_d"], r["group_id"], r["view"]))
    for order, row in enumerate(rows, 1):
        row["order"] = order
    return rows


def write_template(rows: list[dict[str, Any]]) -> None:
    views = []
    for row in rows:
        views.append(
            {
                "group_id": row["group_id"],
                "view": row["view"],
                "image_path": row["image_path"],
                "label": None,
                "defects": [],
                "notes": "",
                "reviewer": None,
                "reviewed_at": None,
            }
        )
    doc = {
        "schema_version": 1,
        "rubric": "truth/README.md",
        "label_values": ["clean", "defect", "unsure"],
        "defect_types": ["scratch", "scuff", "crack", "chip", "missing_material", "dent", "contamination", "other"],
        "views": views,
    }
    (HERE / "views.template.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_csv(rows: list[dict[str, Any]]) -> None:
    with (HERE / "views.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "order": row["order"],
                    "group_id": row["group_id"],
                    "view": row["view"],
                    "image_path": row["image_path"],
                    "label": "",
                    "defects": "",
                    "notes": "",
                }
            )


def write_risk_manifest(rows: list[dict[str, Any]]) -> None:
    (HERE / "risk_manifest.json").write_text(
        json.dumps({"schema_version": 1, "views": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_html(rows: list[dict[str, Any]]) -> None:
    template = (HERE / "review_template.html").read_text(encoding="utf-8")
    payload = [{"g": r["group_id"], "v": r["view"], "img": r["image_path"]} for r in rows]
    html = template.replace("__VIEWS_JSON__", json.dumps(payload, ensure_ascii=False))
    (HERE / "review.html").write_text(html, encoding="utf-8")


def csv_has_labels(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        for row in csv.DictReader(path.open(encoding="utf-8", newline="")):
            if any((row.get(key) or "").strip() for key in ("label", "defects", "notes")):
                return True
    except (OSError, csv.Error):
        return False
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the 135-view truth-review pack")
    parser.add_argument("--force", action="store_true", help="overwrite views.csv even if it has labels")
    args = parser.parse_args()

    rows = build_rows()
    labeled_truth = (HERE / "views_truth.json").exists()
    if (labeled_truth or csv_has_labels(HERE / "views.csv")) and not args.force:
        raise SystemExit(
            "error: truth/views_truth.json or truth/views.csv already contains labels; "
            "export a backup or rerun with --force"
        )
    write_template(rows)
    write_csv(rows)
    write_risk_manifest(rows)
    write_html(rows)
    print(f"built {len(rows)} views")
    print("  truth/views.template.json")
    print("  truth/views.csv")
    print("  truth/risk_manifest.json (analysis only; do not open before labeling)")
    print("  truth/review.html (open in a browser)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
