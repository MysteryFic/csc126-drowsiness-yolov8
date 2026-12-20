"""
Dataset inspector - CSC 126 Final Project (Rubric item #4)
==========================================================
Explores a YOLOv8-format dataset folder and prints/saves everything you need
to explain on video: data.yaml, class names, train/valid/test split sizes,
labels per class, and a grid of sample images with their boxes drawn.

Usage:
    python inspect_dataset.py --data path/to/dataset            # folder with data.yaml
    python inspect_dataset.py --data path/to/dataset --samples 12
"""

import argparse
import os
import random
from collections import Counter

import cv2
import yaml

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
SPLITS = ("train", "valid", "val", "test")


def split_dirs(root, name):
    """Return (images_dir, labels_dir) for a split, or None if it is missing."""
    img_dir = os.path.join(root, name, "images")
    lbl_dir = os.path.join(root, name, "labels")
    return (img_dir, lbl_dir) if os.path.isdir(img_dir) else None


def read_labels(path):
    """Read a YOLO label file: each line = class cx cy w h (normalized)."""
    boxes = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5:
                    boxes.append((int(parts[0]), *map(float, parts[1:5])))
    return boxes


def draw_boxes(img, boxes, names):
    h, w = img.shape[:2]
    for cls, cx, cy, bw, bh in boxes:
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(img, names[cls], (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder containing data.yaml")
    ap.add_argument("--samples", type=int, default=9, help="images in the preview grid")
    ap.add_argument("--out", default="dataset_preview.jpg")
    args = ap.parse_args()

    yaml_path = os.path.join(args.data, "data.yaml")
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    print("=" * 60)
    print("data.yaml")
    print("=" * 60)
    print(open(yaml_path).read())
    print(f"Number of classes: {len(names)} -> {names}\n")

    all_pairs = []
    print(f"{'split':<8}{'images':>8}{'labels':>8}{'boxes':>8}   boxes per class")
    for split in SPLITS:
        d = split_dirs(args.data, split)
        if not d:
            continue
        img_dir, lbl_dir = d
        images = [f for f in os.listdir(img_dir) if f.lower().endswith(IMG_EXT)]
        counts, n_labels = Counter(), 0
        for im in images:
            lbl = os.path.join(lbl_dir, os.path.splitext(im)[0] + ".txt")
            boxes = read_labels(lbl)
            n_labels += os.path.exists(lbl)
            counts.update(names[b[0]] for b in boxes)
            all_pairs.append((os.path.join(img_dir, im), boxes))
        print(f"{split:<8}{len(images):>8}{n_labels:>8}{sum(counts.values()):>8}   {dict(counts)}")

    if not all_pairs:
        print("No images found. Expected <split>/images and <split>/labels folders.")
        return

    # Preview grid of random annotated samples
    random.seed(0)
    picks = random.sample(all_pairs, min(args.samples, len(all_pairs)))
    tiles = []
    for path, boxes in picks:
        img = cv2.resize(cv2.imread(path), (320, 320))
        tiles.append(draw_boxes(img, boxes, names))
    cols = 3
    while len(tiles) % cols:
        tiles.append(tiles[0] * 0)
    rows = [cv2.hconcat(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(args.out, cv2.vconcat(rows))
    print(f"\nSaved annotated preview grid -> {args.out}")


if __name__ == "__main__":
    main()
