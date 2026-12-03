#!/usr/bin/env python3
"""Build a blind agent-vs-script evaluation pack.

The evaluation directory is deliberately created OUTSIDE the repository. Note
that the default parent is HOME, where the repository itself may be a sibling
directory: "outside the repo" does NOT mean the parent tree is answer-free.
Blindness therefore relies on the instructions forbidding out-of-directory
reads plus a post-run audit of run_log.md. Inside the eval directory there are
only metadata-stripped images, neutral instructions, a crop helper, and an
empty results directory.

The mapping (opaque id -> group/view/truth) is written to an admin directory
inside the repo (runs/ is gitignored) and must never be copied into the eval
directory.

Usage:
  python truth/build_blind_eval.py
  python truth/build_blind_eval.py --eval-out ~/blind-eval-2026-12-03 --force
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

CROP_HELPER = '''#!/usr/bin/env python3
"""Crop/zoom helper for the blind evaluation.

Usage:
  python tools/crop.py images/V001.png --center 600,700 --size 400 --scale 2 --out results/crops/V001_c.png
  python tools/crop.py images/V001.png --box 400,500,300,300 --scale 2 --out results/crops/V001_b.png

Coordinates are original-image pixels. The output is a plain PNG crop.
"""

import argparse
from pathlib import Path

from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--box", help="x,y,w,h")
    ap.add_argument("--center", help="x,y (requires --size)")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    im = Image.open(args.image).convert("RGB")
    if args.box:
        x, y, w, h = (int(v) for v in args.box.split(","))
        box = (x, y, x + w, y + h)
    elif args.center:
        cx, cy = (int(v) for v in args.center.split(","))
        half = args.size // 2
        box = (cx - half, cy - half, cx + half, cy + half)
    else:
        raise SystemExit("error: pass --box or --center")
    box = (
        max(0, box[0]),
        max(0, box[1]),
        min(im.width, box[2]),
        min(im.height, box[3]),
    )
    crop = im.crop(box)
    if args.scale != 1.0:
        crop = crop.resize(
            (max(1, int(crop.width * args.scale)), max(1, int(crop.height * args.scale))),
            Image.LANCZOS,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out)
    print(f"{out} {crop.width}x{crop.height} from box {box}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

INSTRUCTIONS = """# 独立表面缺陷检测（盲评）

这是一次独立评估。**只依据本目录内的图片和本说明工作**：

- 不要读取、搜索或引用本目录之外的任何文件（包括其他数据集、标注、候选、判定、仓库、历史会话）。
- 不要使用网络。不要根据文件名、目录名、文件元数据推测答案。
- 不要修改 `images/` 中的图片。辅助脚本只能用 `tools/crop.py`。

## 任务

按 `run_order.json` 的顺序逐张检查 `images/` 中的 42 张图。每张图判断是否存在**真实表面缺陷**，若有，给出一个或多个粗框（原图像素坐标）和类型。

### 算缺陷

材料缺失/崩边（missing_material、chip）、裂纹（crack）、划伤/擦痕（scratch、scuff）、凹坑（dent）、表面污染（contamination），以及其他肉眼可见的物理表面异常。

### 不算缺陷

设计特征（引脚、端帽压接环/缝、模痕、文字、边缘轮廓）、光照（高光、反光、阴影）、背景纹理、正常色差。拿不准时标 `unsure` 并写原因，不要用 `unsure` 回避判断。

### 建议流程

1. 先看全图，再对小缺陷用 `tools/crop.py` 放大（`--center x,y --size 400 --scale 2`）。
2. 逐图记录：`view_id`、`verdict`（`defect` / `clean` / `unsure`）、粗框、类型、严重度、置信度、备注。
3. 不要跨图复制结论；同一实物可能出现在多张图里，但每张图独立判断。

## 输出

写 `results/agent_boxes.json`：

```json
{
  "schema_version": 1,
  "views": [
    {
      "view_id": "V001",
      "verdict": "defect",
      "boxes": [
        {"bbox": [x, y, w, h], "type": "scratch", "severity": "minor", "confidence": 0.8, "note": ""}
      ]
    },
    {"view_id": "V002", "verdict": "clean", "boxes": []}
  ]
}
```

- `bbox` 是原图像素 `[x, y, w, h]`，粗框即可，不需要贴合轮廓。
- `type` 取值：`scratch`、`scuff`、`crack`、`chip`、`missing_material`、`dent`、`contamination`、`other`。
- `severity`：`minor` / `major`。
- `confidence`：0–1，按自己的把握给，不要一律写 1.0。
- `verdict=defect` 时至少一个 box；`clean` 时 `boxes` 为空；`unsure` 可带 box 也可不带，并在 `note` 说明卡在哪。

另外写 `results/run_log.md`：开始/结束时间、每张图耗时、使用的工具、整体不确定点。若某张图读取失败，记下来，不要跳过不报。

## 约束

- 42 张图，目标每张 ≤3 分钟，总计 ≤2 小时；允许更慢，但不要为追求速度牺牲判断。
- 不要向任何人/模型索要答案或标注。
- 完成后只提交 `results/agent_boxes.json` 和 `results/run_log.md`，不要改动其它文件。
"""


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a blind agent-vs-script evaluation pack")
    ap.add_argument("--truth", default=str(ROOT / "truth/views_truth.json"))
    ap.add_argument("--audit", default=str(ROOT / "runs/truth_audit/report.json"))
    ap.add_argument("--images", default=str(ROOT / "images"))
    ap.add_argument("--eval-out", default=str(Path.home() / "blind-eval-2026-12-03"))
    ap.add_argument("--admin-out", default=str(ROOT / "runs/blind_eval_2026-12-03"))
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--clean-controls", type=int, default=10)
    ap.add_argument("--covered-controls", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    truth_doc = load_json(Path(args.truth))
    truth = {(v["group_id"], v["view"]): v for v in truth_doc["views"]}
    audit = load_json(Path(args.audit))
    images_root = Path(args.images)
    eval_out = Path(args.eval_out).expanduser().resolve()
    admin_out = Path(args.admin_out).resolve()

    if eval_out == ROOT or ROOT in eval_out.parents:
        raise SystemExit("error: eval dir must be outside the repository")
    if (eval_out.parent / ROOT.name).resolve() == ROOT:
        print(
            "WARNING: eval dir parent contains the repository; "
            "blindness relies on INSTRUCTIONS + run_log audit, not on a clean parent tree."
        )

    if eval_out.exists() and any(eval_out.iterdir()):
        if not args.force:
            raise SystemExit(f"error: {eval_out} is not empty; pass --force to rebuild")
        results_dir = eval_out / "results"
        if results_dir.exists() and any(p.name != ".gitkeep" for p in results_dir.iterdir()):
            raise SystemExit(
                f"error: {results_dir} contains a completed run; move results before rebuilding"
            )
        shutil.rmtree(eval_out)

    miss = [(w["group_id"], w["view"]) for w in audit["whole_miss_views"]]
    miss_set = set(miss)
    cwc = {(w["group_id"], w["view"]) for w in audit["clean_views_with_candidates"]}
    defect_views = sorted(k for k, v in truth.items() if v["label"] == "defect")
    clean_views = sorted(k for k, v in truth.items() if v["label"] == "clean")
    covered_pool = [k for k in defect_views if k not in miss_set]
    clean_plain = [k for k in clean_views if k not in cwc]
    clean_cwc = [k for k in clean_views if k in cwc]

    rng = random.Random(args.seed)
    covered_sample = rng.sample(covered_pool, min(args.covered_controls, len(covered_pool)))
    take_cwc = min(6, len(clean_cwc), args.clean_controls)
    cwc_sample = rng.sample(clean_cwc, take_cwc)
    take_plain = min(args.clean_controls - take_cwc, len(clean_plain))
    plain_sample = rng.sample(clean_plain, take_plain)
    clean_sample = cwc_sample + plain_sample

    sample = list(miss) + covered_sample + clean_sample
    shuffle_rng = random.Random(args.seed + 1)
    shuffle_rng.shuffle(sample)

    eval_images = eval_out / "images"
    eval_images.mkdir(parents=True, exist_ok=True)
    results_dir = eval_out / "results"
    results_dir.mkdir(exist_ok=True)
    (eval_out / "tools").mkdir(exist_ok=True)
    (eval_out / "tools/crop.py").write_text(CROP_HELPER, encoding="utf-8")

    admin_out.mkdir(parents=True, exist_ok=True)

    manifest = []
    order = []
    for index, key in enumerate(sample, 1):
        view_id = f"V{index:03d}"
        t = truth[key]
        src = images_root / t["image_path"]
        if not src.exists():
            raise SystemExit(f"error: missing image {src}")
        dst = eval_images / f"{view_id}.png"
        with Image.open(src) as im:
            width, height = im.size
            im.convert("RGB").save(dst, format="PNG")
        with Image.open(dst) as check:
            if check.size != (width, height):
                raise SystemExit(f"error: size changed for {dst}")
        split = (
            "miss"
            if key in miss_set
            else "control_covered"
            if key in set(covered_sample)
            else "control_clean"
        )
        manifest.append(
            {
                "view_id": view_id,
                "group_id": key[0],
                "view": key[1],
                "image_path": t["image_path"],
                "split": split,
                "truth_label": t["label"],
                "truth_defects": t.get("defects") or [],
                "width": width,
                "height": height,
            }
        )
        order.append({"view_id": view_id, "image": f"images/{view_id}.png"})

    (eval_out / "INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    (eval_out / "run_order.json").write_text(
        json.dumps({"schema_version": 1, "order": order}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / ".gitkeep").write_text("", encoding="utf-8")

    admin = {
        "schema_version": 1,
        "seed": args.seed,
        "eval_dir": str(eval_out),
        "truth": str(args.truth),
        "audit": str(args.audit),
        "images": str(images_root),
        "counts": {
            "miss": len(miss),
            "control_covered": len(covered_sample),
            "control_clean": len(clean_sample),
            "clean_with_candidates": take_cwc,
            "clean_plain": take_plain,
            "total": len(sample),
        },
        "views": manifest,
    }
    (admin_out / "manifest.json").write_text(
        json.dumps(admin, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"eval dir:  {eval_out}")
    print(f"admin dir: {admin_out}")
    print(
        "sample: "
        f"{len(miss)} miss + {len(covered_sample)} covered controls + "
        f"{len(clean_sample)} clean controls ({take_cwc} with candidates) = {len(sample)}"
    )
    print("eval dir contents: INSTRUCTIONS.md, run_order.json, images/, tools/, results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
