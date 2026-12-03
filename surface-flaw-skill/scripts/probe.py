#!/usr/bin/env python3
"""Host-agent image-reading probe.

The Skill itself calls nothing external. It only checks that the agent
executing the Skill can actually see images: generate a random shape/color
sequence, have the agent read it and write the sequence to answer.json, then
compare hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = {
    "red": (220, 40, 40),
    "green": (30, 160, 70),
    "blue": (40, 80, 220),
    "yellow": (240, 200, 30),
    "magenta": (200, 40, 180),
    "cyan": (40, 190, 200),
    "purple": (120, 60, 180),
    "orange": (240, 130, 30),
}
SHAPES = ["circle", "square", "triangle", "diamond", "cross", "star"]
TILE = 96
GAP = 12
MARGIN = 12
COUNT = 6


def label_hash(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def normalize(raw: str) -> str:
    return raw.strip().lower().replace("_", "-").replace(" ", "-")


def draw_shape(draw: ImageDraw.ImageDraw, shape: str, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = min(x1 - x0, y1 - y0) / 2
    if shape == "circle":
        draw.ellipse(box, fill=color)
    elif shape == "square":
        draw.rectangle(box, fill=color)
    elif shape == "triangle":
        draw.polygon([(cx, y0), (x1, y1), (x0, y1)], fill=color)
    elif shape == "diamond":
        draw.polygon([(cx, y0), (x1, cy), (cx, y1), (x0, cy)], fill=color)
    elif shape == "cross":
        t = max(6, int(r * 0.38))
        draw.rectangle([cx - t, y0, cx + t, y1], fill=color)
        draw.rectangle([x0, cy - t, x1, cy + t], fill=color)
    elif shape == "star":
        import math

        points = []
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            radius = r if i % 2 == 0 else r * 0.45
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
        draw.polygon(points, fill=color)
    else:
        raise ValueError(f"unknown shape: {shape}")


def generate(out_dir: Path) -> int:
    rng = random.SystemRandom()
    colors = rng.sample(list(COLORS), COUNT)
    shapes = rng.sample(SHAPES, COUNT)
    sequence = [f"{c}-{s}" for c, s in zip(colors, shapes)]

    width = MARGIN * 2 + COUNT * TILE + (COUNT - 1) * GAP
    height = MARGIN * 2 + TILE
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    for i, (color_name, shape) in enumerate(zip(colors, shapes)):
        x0 = MARGIN + i * (TILE + GAP)
        y0 = MARGIN
        pad = 10
        draw.rectangle(
            [x0, y0, x0 + TILE - 1, y0 + TILE - 1],
            outline=(210, 210, 210),
            width=1,
        )
        draw_shape(
            draw,
            shape,
            (x0 + pad, y0 + pad, x0 + TILE - 1 - pad, y0 + TILE - 1 - pad),
            COLORS[color_name],
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = out_dir / "probe.png"
    img.save(image_path)
    meta = {
        "probe_version": 1,
        "image": image_path.name,
        "tile_count": COUNT,
        "answer": {
            "file": "answer.json",
            "field": "sequence",
            "item_format": "<color>-<shape>",
            "order": "left-to-right",
        },
        "allowed": {"colors": list(COLORS), "shapes": SHAPES},
        "item_sha256": [label_hash(label) for label in sequence],
    }
    (out_dir / "probe.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {image_path}")
    print("Read the image, identify the color and shape in each tile from left to right.")
    print('Write {"sequence": ["<color>-<shape>", ...]} to answer.json, then run:')
    print(f"  {Path(sys.argv[0]).name} check --out {out_dir}")
    print("If check fails, stop: this host cannot read images, so the Skill is not usable.")
    return 0


def check(out_dir: Path) -> int:
    meta_path = out_dir / "probe.json"
    if not meta_path.exists():
        print(f"probe failed: missing {meta_path}; run generate first", file=sys.stderr)
        return 2
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    answer_path = out_dir / str(meta["answer"]["file"])
    if not answer_path.exists():
        print(f"probe failed: missing {answer_path}", file=sys.stderr)
        return 2
    try:
        answer = json.loads(answer_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        print(f"probe failed: answer.json is not valid JSON: {exc}", file=sys.stderr)
        return 2

    sequence = answer.get(meta["answer"]["field"])
    expected_hashes = meta["item_sha256"]
    if not isinstance(sequence, list) or len(sequence) != len(expected_hashes):
        print(
            f"probe failed: expected {len(expected_hashes)} items in field "
            f"'{meta['answer']['field']}', got {sequence!r}",
            file=sys.stderr,
        )
        return 2

    allowed = {f"{c}-{s}" for c in meta["allowed"]["colors"] for s in meta["allowed"]["shapes"]}
    mismatches: list[int] = []
    for i, (raw, expected) in enumerate(zip(sequence, expected_hashes), start=1):
        label = normalize(str(raw))
        if label not in allowed or label_hash(label) != expected:
            mismatches.append(i)

    if mismatches:
        print(
            f"probe failed: {len(mismatches)}/{len(expected_hashes)} positions mismatch "
            f"(positions {mismatches}); the host agent could not read the probe image reliably",
            file=sys.stderr,
        )
        return 2
    print(f"probe ok: {len(expected_hashes)}/{len(expected_hashes)} shapes/colors read correctly")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or check the host-agent image-reading probe.")
    parser.add_argument("command", choices=["generate", "check"])
    parser.add_argument("--out", default="runs/probe", help="probe directory")
    args = parser.parse_args()
    out_dir = Path(args.out).expanduser().resolve()
    return generate(out_dir) if args.command == "generate" else check(out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
