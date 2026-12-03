#!/usr/bin/env python3
"""Reproducible A/B fixtures for the recall-stage changes (E1 scale, E2 rim band).

Without the 30-group image set (129MB, not in the repo) the recall work cannot be
measured end to end. These two synthetic cases check that the two shipped changes
do what they claim, and give a copy-pasteable baseline for the real regression:

- `small/`: two D~143 parts with one 30 px faint scratch each. Runs the real
  pipeline twice, once with `{"scale": {"enabled": false}}` (the shipped default)
  and once with `{"scale": {"enabled": true}}`, then reports candidates per view.
- `rim/`: one 600 px part with a scratch 12 px inside the silhouette. Runs the
  real segmentation, then calls `measure_line()` with `boundary_suppress` off
  and on, and reports where the measured segment sits relative to the rim.

Expected shape: small goes 0 -> 1 candidate per group; the rim case moves the
measured segment from the outline to the scratch. Real recall (contract §1:
point recall >=45%, whole-miss <=15) still has to be measured on the 30 groups.

Usage:
  python truth/recall_fixtures.py
  python truth/recall_fixtures.py --out runs/recall_fixtures
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "surface-flaw-skill" / "scripts"

sys.path.insert(0, str(SCRIPTS))
from candidates import DEFAULT_CONFIG  # noqa: E402
from propose import measure_line  # noqa: E402

RNG = np.random.default_rng(7)


def background(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = 249.0 + 2.0 * (xx / w) + 1.0 * (yy / h)
    noise = RNG.normal(0.0, 0.9, (h, w))
    return np.clip(ramp + noise, 0, 255).astype(np.uint8)


def make_small(root: Path) -> None:
    size = 500
    for gid, (rx, ry) in (("small-p01", (75, 68)), ("small-p02", (70, 72))):
        for view_index in (1, 2):
            img = Image.fromarray(background(size, size)).convert("RGB")
            draw = ImageDraw.Draw(img)
            cx, cy = size // 2, size // 2
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(214, 214, 210))
            if view_index == 1:
                draw.line([cx - 15, cy - 8, cx + 15, cy + 6], fill=(200, 200, 197), width=2)
            out = root / "images" / gid / f"view-0{view_index}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out)


def make_rim(root: Path) -> None:
    size = 900
    img = Image.fromarray(background(size, size)).convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([150, 150, 750, 750], fill=(212, 212, 208))
    draw.line([162, 380, 162, 470], fill=(188, 188, 184), width=3)
    out = root / "images" / "rim-p01" / "view-01.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def run(cmd: list[str], cwd: Path) -> int:
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=str(cwd), check=False).returncode


def candidates_per_view(run_dir: Path) -> dict[str, int]:
    doc = json.loads((run_dir / "candidates" / "candidates.json").read_text(encoding="utf-8"))
    return {
        f"{g['group_id']}/{v['view']}": len(v.get("candidates", []))
        for g in doc["groups"]
        for v in g["views"]
    }


def small_ab(root: Path, python: str) -> dict:
    # `scale` ships disabled (30-group run showed 0 recall gain), so both arms
    # pass an explicit config and the comparison stays meaningful.
    (root / "cfg_scale_off.json").write_text('{"scale": {"enabled": false}}\n', encoding="utf-8")
    (root / "cfg_scale_on.json").write_text('{"scale": {"enabled": true}}\n', encoding="utf-8")
    arms = {}
    for tag, extra in (
        ("scale_off", ["--candidates-config", "cfg_scale_off.json"]),
        ("scale_on", ["--candidates-config", "cfg_scale_on.json"]),
    ):
        code = run(
            [python, str(SCRIPTS / "pipeline.py"), "--input", "images", "--out", f"runs_{tag}", *extra],
            root,
        )
        if code != 0:
            return {"error": f"pipeline failed in arm {tag} with exit {code}"}
        arms[tag] = candidates_per_view(root / f"runs_{tag}")
    return arms


def rim_ab(root: Path, python: str) -> dict:
    code = run([python, str(SCRIPTS / "segment.py"), "--input", "images", "--out", "segment"], root)
    if code != 0:
        return {"error": f"segment failed with exit {code}"}
    seg = json.loads((root / "segment" / "segment.json").read_text(encoding="utf-8"))
    view = seg["groups"][0]["views"][0]
    mask = cv2.imread(str(root / "segment" / view["mask_path"]), cv2.IMREAD_GRAYSCALE)
    img = cv2.imread(str(root / "images" / "rim-p01" / "view-01.png"))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    object_d = float(view["object"]["equivalent_diameter_px"])
    rim_x = int(np.nonzero(mask)[1].min())
    proposal = [148, 355, 40, 145]  # covers the scratch and the left rim
    out = {"rim_x": rim_x, "object_d": round(object_d, 1), "proposal": proposal, "arms": {}}
    for suppress in (False, True):
        config = json.loads(json.dumps(DEFAULT_CONFIG))
        config["line_measure"]["boundary_suppress"] = suppress
        measured = measure_line(gray, mask, proposal, config, object_d)
        if measured is None:
            out["arms"][f"suppress_{suppress}"] = None
            continue
        x = measured["bbox"][0]
        out["arms"][f"suppress_{suppress}"] = {
            "bbox": measured["bbox"],
            "skeleton_length_px": measured["skeleton_length_px"],
            "offset_from_rim_px": x - rim_x,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic A/B fixtures for the recall-stage changes")
    parser.add_argument("--out", default=str(ROOT / "runs" / "recall_fixtures"))
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    root = Path(args.out).expanduser().resolve()
    small = root / "small"
    rim = root / "rim"
    small.mkdir(parents=True, exist_ok=True)
    rim.mkdir(parents=True, exist_ok=True)
    make_small(small)
    make_rim(rim)

    small_result = small_ab(small, args.python)
    rim_result = rim_ab(rim, args.python)

    report = {"small": small_result, "rim": rim_result}
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# 召回阶段合成 A/B（E1 尺度 / E2 轮廓带）", ""]
    if "error" in small_result:
        lines.append(f"- small: ERROR `{small_result['error']}`")
    else:
        off = sum(small_result["scale_off"].values())
        on = sum(small_result["scale_on"].values())
        lines += [
            "## E1 尺度自适应（small，D≈143）",
            "",
            f"- `scale.enabled=false`（当前默认）：{off} 个候选",
            f"- `scale.enabled=true`（可选能力）：{on} 个候选",
            "",
            "| 视角 | 关闭 | 开启 |",
            "|---|---|---|",
        ]
        for key in sorted(small_result["scale_on"]):
            lines.append(f"| {key} | {small_result['scale_off'].get(key, 0)} | {small_result['scale_on'][key]} |")
    if "error" in rim_result:
        lines.append(f"- rim: ERROR `{rim_result['error']}`")
    else:
        lines += [
            "",
            "## E2 轮廓带抑制（rim，D≈" + str(rim_result["object_d"]) + "）",
            "",
            f"- 轮廓 x={rim_result['rim_x']}，提案框 {rim_result['proposal']}（同时覆盖划痕与轮廓）",
            "",
            "| 臂 | bbox | 长度 | 距轮廓 |",
            "|---|---|---|---|",
        ]
        for arm, value in rim_result["arms"].items():
            if value is None:
                lines.append(f"| {arm} | 未测到 | - | - |")
            else:
                lines.append(
                    f"| {arm} | {value['bbox']} | {value['skeleton_length_px']} | {value['offset_from_rim_px']} px |"
                )
    lines += [
        "",
        "说明：本脚本只验证改动的形状（小件从 0 到 1 个候选、刃口不再抢占），不验证真实召回；"
        "真实验收见 `范围合同-召回阶段.md` §1。",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {root / 'report.md'}")
    failed = "error" in small_result or "error" in rim_result
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
