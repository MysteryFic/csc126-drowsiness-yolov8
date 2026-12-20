"""
Capture labeled test photos from your webcam - CSC 126 Final Project (Rubric #7)
================================================================================
Press a key to save the current frame with its EXPECTED label in the file name,
so evaluate_photos.py can score the model automatically.

    a = Awake     (eyes open, looking at the camera)
    d = Drowsy    (eyes closed / head drooping down)
    f = Fatigue   (yawning / tired face)
    q = quit

Usage:
    python capture_test.py                      # normal light
    python capture_test.py --tag dim            # dim room   -> awake_dim_1.jpg
    python capture_test.py --tag glasses        # with glasses
Run it several times with different tags (normal, dim, bright, glasses, side)
to build a varied test set of 20-40 photos. These must NOT come from the dataset.
"""

import argparse
import os

import cv2

LABELS = {ord("a"): "awake", ord("d"): "drowsy", ord("f"): "fatigue"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="normal", help="condition, e.g. normal, dim, glasses")
    ap.add_argument("--outdir", default="my_photos")
    ap.add_argument("--source", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam.")

    counts = {}
    note = ""
    print("a = awake | d = drowsy | f = fatigue | q = quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        cv2.rectangle(view, (0, 0), (view.shape[1], 56), (0, 0, 0), -1)
        cv2.putText(view, f"[{args.tag}]  a=awake  d=drowsy  f=fatigue  q=quit",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(view, note, (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
        cv2.imshow("Capture test photos", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in LABELS:
            label = LABELS[key]
            counts[label] = counts.get(label, 0) + 1
            name = f"{label}_{args.tag}_{counts[label]}.jpg"
            cv2.imwrite(os.path.join(args.outdir, name), frame)   # clean frame, no text
            note = f"saved {name}"
            print(note)

    cap.release()
    cv2.destroyAllWindows()
    print("Saved this session:", counts)


if __name__ == "__main__":
    main()
