"""
YOLOv8 training - CSC 126 Final Project (Rubric items #5 and #6)
================================================================
Trains a YOLOv8 variant on your dataset, then evaluates the best weights on the
held-out test split (falls back to validation) and prints precision, recall,
mAP50, mAP50-95 and inference speed.

Install:  pip install ultralytics
Colab:    run with a GPU runtime (Runtime > Change runtime type > T4 GPU)

Usage:
    python train.py --data dataset/data.yaml                       # YOLOv8n, 30 epochs
    python train.py --data dataset/data.yaml --model yolov8s.pt --epochs 40
    python train.py --data dataset/data.yaml --device cpu --batch 8   # no GPU

Outputs (in runs/<name>/): weights/best.pt, results.png, results.csv,
confusion_matrix.png, PR_curve.png, F1_curve.png, val_batch*_pred.jpg
"""

import argparse
import json
import os

from ultralytics import YOLO

VARIANTS = {
    "yolov8n.pt": "nano   - fastest, smallest; best for real-time webcam use and free Colab",
    "yolov8s.pt": "small  - good balance of speed and accuracy",
    "yolov8m.pt": "medium - more accurate, slower; needs a decent GPU",
    "yolov8l.pt": "large  - heavy",
    "yolov8x.pt": "xlarge - heaviest",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", choices=list(VARIANTS))
    ap.add_argument("--epochs", type=int, default=30, help="rubric asks for 20-50")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU (auto if omitted)")
    ap.add_argument("--name", default="drowsiness_yolov8")
    ap.add_argument("--project", default="runs")
    args = ap.parse_args()

    if not 20 <= args.epochs <= 50:
        print(f"[NOTE] {args.epochs} epochs is outside the 20-50 range in the rubric; "
              "explain the reason in your video/report.")
    print(f"Model: {args.model} -> {VARIANTS[args.model]}")

    model = YOLO(args.model)          # starts from COCO-pretrained weights (transfer learning)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        patience=15,                  # stop early if no improvement for 15 epochs
        plots=True,                   # saves results.png, PR/F1 curves, confusion matrix
        seed=0,
    )

    # --- Evaluate the final weights (best.pt) -------------------------------
    best = os.path.join(args.project, args.name, "weights", "best.pt")
    if not os.path.exists(best):       # ultralytics may nest under runs/detect/
        best = os.path.join(model.trainer.save_dir, "weights", "best.pt")
    print(f"\nEvaluating {best}")
    best_model = YOLO(best)

    cfg_has_test = "test" in open(args.data).read()
    split = "test" if cfg_has_test else "val"
    m = best_model.val(data=args.data, split=split, imgsz=args.imgsz, device=args.device)

    p, r = float(m.box.mp), float(m.box.mr)
    summary = {
        "split": split,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r + 1e-9), 4),
        "mAP50": round(float(m.box.map50), 4),
        "mAP50-95": round(float(m.box.map), 4),
        "speed_ms_per_image": {k: round(v, 2) for k, v in m.speed.items()},
        "per_class_mAP50": {m.names[i]: round(float(v), 4)
                            for i, v in zip(m.box.ap_class_index, m.box.ap50)},
    }
    total_ms = sum(m.speed.values())
    summary["approx_fps"] = round(1000 / total_ms, 1) if total_ms else None

    print("\n=== FINAL METRICS ===")
    print(json.dumps(summary, indent=2))
    out_json = os.path.join(os.path.dirname(os.path.dirname(best)), "final_metrics.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {out_json}")
    print("Graphs for your report are in the same run folder (results.png, PR_curve.png, ...)")


if __name__ == "__main__":
    main()
