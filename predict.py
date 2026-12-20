"""
YOLOv8 inference + drowsiness alarm - CSC 126 Final Project (Rubric item #7)
===========================================================================
Runs your trained best.pt on NEW images / videos / the webcam that you captured
yourself (not from the training set). Prints every detection with its confidence,
saves annotated output, and (for video/webcam) sounds the alarm from the midterm
when a "drowsy" class is detected continuously for a short time.

Usage:
    python predict.py --weights runs/drowsiness_yolov8/weights/best.pt --source my_photos/
    python predict.py --weights best.pt --source my_video.mp4 --output result.mp4
    python predict.py --weights best.pt --source 0                 # webcam, press q to quit
    python predict.py --weights best.pt --source 0 --alert-classes drowsy,yawn

Detections are also appended to detections_log.csv (file, class, confidence, box)
so you can discuss confidence scores and missed/wrong detections in the report.
"""

import argparse
import csv
import os
import time

import cv2
from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
VID_EXT = (".mp4", ".avi", ".mov", ".mkv")
DEFAULT_ALERT = "drowsy,drowsiness,sleepy,closed,closed_eye,eyes_closed,yawn,yawning"


class Alarm:
    """Plays happy.mp3 (same alarm as the midterm). Disables itself if no audio."""

    def __init__(self, path):
        self.enabled = False
        try:
            from pygame import mixer
            self.mixer = mixer
            mixer.init()
            mixer.music.load(path)
            self.enabled = True
        except Exception as err:
            print(f"[WARN] Sound disabled: {err}")

    def start(self):
        if self.enabled and not self.mixer.music.get_busy():
            self.mixer.music.play()

    def stop(self):
        if self.enabled:
            self.mixer.music.stop()


def log_detections(writer, name, result):
    names = result.names
    for b in result.boxes:
        x1, y1, x2, y2 = (round(v) for v in b.xyxy[0].tolist())
        writer.writerow([name, names[int(b.cls)], f"{float(b.conf):.3f}", x1, y1, x2, y2])
        print(f"  {name}: {names[int(b.cls)]} {float(b.conf):.2f}")


def run_images(model, paths, args, writer):
    os.makedirs(args.outdir, exist_ok=True)
    for p in paths:
        r = model.predict(p, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        if len(r.boxes) == 0:
            print(f"  {os.path.basename(p)}: no detection")
        log_detections(writer, os.path.basename(p), r)
        cv2.imwrite(os.path.join(args.outdir, os.path.basename(p)), r.plot())
    print(f"Annotated images saved to {args.outdir}/")


def run_stream(model, source, args, writer):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit("Could not open the video source.")
    is_file = isinstance(source, str)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    alarm = Alarm(args.sound)
    alert_names = {n.strip().lower() for n in args.alert_classes.split(",")}
    out, frame_i, fps, last = None, 0, 0.0, time.perf_counter()
    alert_since, alerts, alert_active = None, 0, False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            now = frame_i / video_fps if is_file else time.perf_counter()

            r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
            if frame_i % 15 == 0:        # log a sample, not every frame
                log_detections(writer, f"frame{frame_i}", r)
            annotated = r.plot()

            hit = any(r.names[int(c)].lower() in alert_names for c in r.boxes.cls)
            if hit:
                alert_since = alert_since or now
            else:
                alert_since = None
            alerting = alert_since is not None and now - alert_since >= args.alert_seconds
            if alerting:
                if not alert_active:
                    alerts += 1
                alarm.start()
            else:
                alarm.stop()
            alert_active = alerting

            t = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(t - last, 1e-6) if fps else 1 / max(t - last, 1e-6)
            last = t
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 34), (0, 0, 0), -1)
            label = "WAKE UP!" if alerting else "OK"
            cv2.putText(annotated, f"{label}  alerts:{alerts}  FPS:{fps:.0f}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if alerting else (0, 220, 0), 2)

            if args.output:
                if out is None:
                    h, w = annotated.shape[:2]
                    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                          video_fps if is_file else 20.0, (w, h))
                out.write(annotated)
            if not args.no_display:
                cv2.imshow("YOLOv8 Drowsiness Detector", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        alarm.stop()
        cap.release()
        if out:
            out.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to best.pt")
    ap.add_argument("--source", required=True,
                    help="image, folder of images, video file, or webcam index (0)")
    ap.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--outdir", default="predictions", help="where annotated images go")
    ap.add_argument("--output", default=None, help="save annotated video here")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--sound", default="happy.mp3")
    ap.add_argument("--alert-classes", default=DEFAULT_ALERT,
                    help="comma-separated class names that trigger the alarm")
    ap.add_argument("--alert-seconds", type=float, default=0.5)
    args = ap.parse_args()

    model = YOLO(args.weights)
    print(f"Classes in this model: {list(model.names.values())}")
    print("(alarm triggers on:", args.alert_classes, ")")

    with open("detections_log.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["file", "class", "confidence", "x1", "y1", "x2", "y2"])

        src = args.source
        if src.isdigit():
            run_stream(model, int(src), args, writer)
        elif os.path.isdir(src):
            run_images(model, sorted(os.path.join(src, n) for n in os.listdir(src)
                                     if n.lower().endswith(IMG_EXT)), args, writer)
        elif src.lower().endswith(IMG_EXT):
            run_images(model, [src], args, writer)
        elif src.lower().endswith(VID_EXT):
            run_stream(model, src, args, writer)
        else:
            raise SystemExit(f"Unrecognized source: {src}")


if __name__ == "__main__":
    main()
