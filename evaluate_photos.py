"""
Score the trained model on your own labeled photos - CSC 126 Final Project (Rubric #7)
=====================================================================================
Expects file names that start with the expected class:
    awake_dim_1.jpg, drowsy_normal_3.jpg, fatigue_glasses_2.jpg ...
(capture_test.py creates them for you.)

For every photo it runs best.pt, takes the highest-confidence detection and
compares it with the expected class. Prints a per-photo table, accuracy,
a confusion table, and saves test_results.csv + annotated images in test_predictions/.

Usage:
    python evaluate_photos.py --weights best.pt --folder my_photos
    python evaluate_photos.py --weights best.pt --folder my_photos --conf 0.25
"""

import argparse
import csv
import os
from collections import Counter, defaultdict

import cv2
from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--folder", default="my_photos")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="low threshold so weak detections are still reported")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--outdir", default="test_predictions")
    args = ap.parse_args()

    model = YOLO(args.weights)
    classes = [n.lower() for n in model.names.values()]
    os.makedirs(args.outdir, exist_ok=True)

    files = sorted(f for f in os.listdir(args.folder) if f.lower().endswith(IMG_EXT))
    if not files:
        raise SystemExit(f"No images found in {args.folder}")

    rows, confusion = [], defaultdict(Counter)
    print(f"{'photo':<28}{'expected':<10}{'predicted':<10}{'conf':>6}  result")
    print("-" * 66)
    for f in files:
        expected = f.split("_")[0].lower()
        r = model.predict(os.path.join(args.folder, f), conf=args.conf,
                          imgsz=args.imgsz, verbose=False)[0]
        cv2.imwrite(os.path.join(args.outdir, f), r.plot())

        if len(r.boxes) == 0:
            pred, conf = "none", 0.0
        else:
            best = max(r.boxes, key=lambda b: float(b.conf))
            pred, conf = r.names[int(best.cls)].lower(), float(best.conf)

        verdict = "OK" if pred == expected else ("MISSED" if pred == "none" else "WRONG")
        confusion[expected][pred] += 1
        rows.append([f, expected, pred, f"{conf:.3f}", verdict])
        print(f"{f:<28}{expected:<10}{pred:<10}{conf:>6.2f}  {verdict}")

    total = len(rows)
    correct = sum(r[4] == "OK" for r in rows)
    print("\n=== SUMMARY ===")
    print(f"Photos: {total}   Correct: {correct}   Accuracy: {100 * correct / total:.1f}%")
    print(f"Wrong class: {sum(r[4] == 'WRONG' for r in rows)}   "
          f"No detection: {sum(r[4] == 'MISSED' for r in rows)}")
    for c in classes:
        sub = [r for r in rows if r[1] == c]
        if sub:
            ok = [r for r in sub if r[4] == "OK"]
            avg = sum(float(r[3]) for r in ok) / len(ok) if ok else 0
            print(f"  {c:<8} {len(ok)}/{len(sub)} correct   avg confidence when correct: {avg:.2f}")

    cols = classes + ["none"]
    print("\nConfusion table (rows = expected, columns = predicted)")
    print(f"{'':<10}" + "".join(f"{c:>9}" for c in cols))
    for e in classes:
        print(f"{e:<10}" + "".join(f"{confusion[e][c]:>9}" for c in cols))

    with open("test_results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "expected", "predicted", "confidence", "result"])
        w.writerows(rows)
    print(f"\nSaved test_results.csv and annotated images in {args.outdir}/")


if __name__ == "__main__":
    main()
