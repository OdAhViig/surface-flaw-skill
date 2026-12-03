#!/usr/bin/env python3
"""Convert truth/views.csv (manual fallback) into views_truth.json.

CSV columns:
  order,group_id,view,image_path,label,defects,notes

label: clean | defect | unsure | empty
defects: one or more defects separated by ';', each as
         type@x,y@severity   (severity optional, default minor)
         examples: scratch@812,1200@major
                   missing_material@500,640@major;scratch@700,900

Coordinates are original-image pixels; resolution varies by group (1700, 2028,
2160, etc.), so do not assume a fixed 1700x1700 canvas.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFECT_TYPES = {"scratch", "scuff", "crack", "chip", "missing_material", "dent", "contamination", "other"}
LABELS = {"clean", "defect", "unsure"}


def parse_defects(value: str) -> list[dict[str, Any]]:
    defects = []
    for token in (value or "").split(";"):
        token = token.strip()
        if not token:
            continue
        parts = token.split("@")
        if len(parts) < 2:
            raise ValueError(f"defect token {token!r} must be type@x,y or type@x,y@severity")
        kind = parts[0].strip()
        if kind not in DEFECT_TYPES:
            raise ValueError(f"unknown defect type {kind!r}")
        try:
            x_raw, y_raw = parts[1].split(",")
            x, y = int(float(x_raw)), int(float(y_raw))
        except ValueError as exc:
            raise ValueError(f"bad point in {token!r}") from exc
        severity = (parts[2].strip() if len(parts) > 2 and parts[2].strip() else "minor")
        if severity not in {"minor", "major"}:
            raise ValueError(f"unknown severity {severity!r}")
        defects.append({"type": kind, "point": [x, y], "severity": severity, "note": ""})
    return defects


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert truth/views.csv into views_truth.json")
    parser.add_argument("--csv", default=str(HERE / "views.csv"))
    parser.add_argument("--template", default=str(HERE / "views.template.json"))
    parser.add_argument("--out", default=str(HERE / "views_truth.json"))
    parser.add_argument("--reviewer", default=None)
    args = parser.parse_args()

    template = json.loads(Path(args.template).read_text(encoding="utf-8"))
    expected = [(v["group_id"], v["view"]) for v in template["views"]]
    rows = list(csv.DictReader(Path(args.csv).open(encoding="utf-8", newline="")))
    if len(rows) != len(expected):
        raise SystemExit(f"error: {len(rows)} rows, expected {len(expected)}")

    views = []
    now = datetime.now(timezone.utc).isoformat()
    for index, (row, (group_id, view)) in enumerate(zip(rows, expected), 1):
        if row["group_id"].strip() != group_id or row["view"].strip() != view:
            raise SystemExit(
                f"error: row {index} is {row['group_id']}/{row['view']}, expected {group_id}/{view}"
            )
        label = (row.get("label") or "").strip().lower()
        if label and label not in LABELS:
            raise SystemExit(f"error: row {index} bad label {label!r}")
        try:
            defects = parse_defects(row.get("defects") or "")
        except ValueError as exc:
            raise SystemExit(f"error: row {index}: {exc}")
        if label == "clean" and defects:
            raise SystemExit(f"error: row {index} is clean but has defects")
        if label == "defect" and not defects:
            raise SystemExit(f"error: row {index} is defect but has no point")
        if not label and defects:
            raise SystemExit(f"error: row {index} has defects but no label")
        views.append(
            {
                "group_id": group_id,
                "view": view,
                "image_path": row["image_path"].strip(),
                "label": label or None,
                "defects": defects,
                "notes": (row.get("notes") or "").strip(),
                "reviewer": args.reviewer if label else None,
                "reviewed_at": now if label else None,
            }
        )

    doc = {
        "schema_version": 1,
        "rubric": "truth/README.md",
        "exported_at": now,
        "reviewer": args.reviewer,
        "views": views,
    }
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    labeled = sum(1 for v in views if v["label"])
    defect_views = sum(1 for v in views if v["label"] == "defect")
    defects = sum(len(v["defects"]) for v in views)
    print(f"wrote {args.out}: {labeled}/{len(views)} labeled, {defect_views} defect views, {defects} points")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
