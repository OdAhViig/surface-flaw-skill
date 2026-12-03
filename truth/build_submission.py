#!/usr/bin/env python3
"""Assemble the submission package from the repo (single source of truth).

Copies only what is needed to run and to defend the numbers:

  README.md                  entrance / install / quickstart / result summary
  方案说明.md                 design, contracts, metric history, failure analysis
  surface-flaw-skill/        the Skill itself (SKILL.md, requirements, scripts)
  results/metrics.md         the 30-group numbers and how to reproduce them
  results/audit_recall.py    audit script used for those numbers
  results/views_truth.json   135-view point truth (181 points)

Everything else (docs, experiments, runs/) stays out on purpose.

Usage:
  python truth/build_submission.py                       # -> ~/Desktop/交卷-surface-flaw-skill
  python truth/build_submission.py --out D:/pkg --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_DOCS = ROOT / "submission"
SKILL = ROOT / "surface-flaw-skill"

FILES = [
    (SRC_DOCS / "README.md", "README.md"),
    (SRC_DOCS / "方案说明.md", "方案说明.md"),
    (SRC_DOCS / "results" / "metrics.md", "results/metrics.md"),
    (HERE / "audit_recall.py", "results/audit_recall.py"),
    (HERE / "views_truth.json", "results/views_truth.json"),
    (SKILL / "requirements.txt", "surface-flaw-skill/requirements.txt"),
]


def copy_tree(src: Path, dst: Path) -> None:
    for path in sorted(src.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the submission package")
    parser.add_argument("--out", default=str(Path.home() / "Desktop" / "交卷-surface-flaw-skill"))
    parser.add_argument("--force", action="store_true", help="replace an existing output directory")
    args = parser.parse_args()

    out = Path(args.out).expanduser().resolve()
    if ROOT in out.parents or out == ROOT:
        print("error: --out must be outside the repository", file=sys.stderr)
        return 2
    if out.exists():
        if not args.force:
            print(f"error: {out} exists; pass --force to replace it", file=sys.stderr)
            return 2
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for src, rel in FILES:
        if not src.exists():
            print(f"error: missing source {src}", file=sys.stderr)
            return 2
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)

    copy_tree(SKILL, out / "surface-flaw-skill")

    files = sorted(p for p in out.rglob("*") if p.is_file())
    total = sum(p.stat().st_size for p in files)
    print(f"built {out}")
    for path in files:
        print(f"  {path.relative_to(out)}  {path.stat().st_size / 1024:.1f} KiB")
    print(f"{len(files)} files, {total / 1024:.1f} KiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
