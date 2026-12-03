#!/usr/bin/env python3
"""Run the deterministic CV stages: inventory -> segment -> candidates -> auto proposals.

Script auto-proposals are on by default for views with object D >= 200; pass
--no-auto to skip them. The host agent still has to pass the image probe, read
the contact sheets, write judgments.json, and run finalize.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(script: Path, args: list[str]) -> int:
    cmd = [sys.executable, str(script), *args]
    print(f"\n$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description="Run inventory, segmentation, candidate generation, and script auto-proposals.")
    parser.add_argument("--input", default="images", help="root directory containing item-pXX folders")
    parser.add_argument("--out", default="runs", help="output root")
    parser.add_argument("--groups", default=None, help="comma-separated group ids")
    parser.add_argument("--inventory-config", default=None)
    parser.add_argument("--segment-config", default=None)
    parser.add_argument("--candidates-config", default=None)
    parser.add_argument("--auto", dest="auto", action="store_true", default=True,
                        help="run script auto-proposals after candidates (default)")
    parser.add_argument("--no-auto", dest="auto", action="store_false",
                        help="skip script auto-proposals")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    out_root = Path(args.out).expanduser().resolve()
    candidates_dir = out_root / "candidates"
    groups = ["--groups", args.groups] if args.groups else []

    steps = [
        (
            script_dir / "inventory.py",
            ["--input", args.input, *groups, "--out", str(out_root / "inventory.json")]
            + (["--config", args.inventory_config] if args.inventory_config else []),
        ),
        (
            script_dir / "segment.py",
            ["--input", args.input, *groups, "--out", str(out_root / "segment")]
            + (["--config", args.segment_config] if args.segment_config else []),
        ),
        (
            script_dir / "candidates.py",
            [
                "--input",
                args.input,
                "--segment",
                str(out_root / "segment"),
                *groups,
                "--out",
                str(out_root / "candidates"),
            ]
            + (["--config", args.candidates_config] if args.candidates_config else []),
        ),
    ]
    if args.auto:
        steps.append(
            (
                script_dir / "auto_propose.py",
                [
                    "--input",
                    args.input,
                    "--segment",
                    str(out_root / "segment"),
                    "--candidates",
                    str(candidates_dir / "candidates.json"),
                    "--out",
                    str(candidates_dir),
                    *groups,
                ]
                + (["--config", args.candidates_config] if args.candidates_config else []),
            )
        )
    for script, step_args in steps:
        code = run(script, step_args)
        if code != 0:
            print(f"error: {script.name} failed with exit code {code}", file=sys.stderr)
            return code

    print("\nCV stages complete (auto proposals on by default; use --no-auto to skip). Next:")
    print(f"1. Image probe: python3 {script_dir / 'probe.py'} generate --out {out_root / 'probe'}")
    print("2. Read the probe image, write answer.json, then:")
    print(f"   python3 {script_dir / 'probe.py'} check --out {out_root / 'probe'}")
    print(f"3. Read {candidates_dir / 'questions.json'} and the view sheets; write judgments.json.")
    if args.auto:
        print(f"   Auto-proposal report: {candidates_dir / 'auto_report.json'} (judge -aN like -cN).")
    print("4. Finalize:")
    print(
        f"   python3 {script_dir / 'finalize.py'} --input {args.input} "
        f"--candidates {candidates_dir / 'candidates.json'} "
        f"--judgments {candidates_dir / 'judgments.json'} "
        f"--segment {out_root / 'segment' / 'segment.json'} --out {out_root / 'final'}"
    )
    print(
        "   Cross-view (optional): add --pose <pose_labels.json>; if pending clusters "
        "are proposed, write cluster_decisions.json and rerun with --cluster-decisions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
