"""
detect_image.py — Run YOLOv8 object detection on a single image
Task 17: Object Detection using YOLO

Usage:
    python detect_image.py --image test.jpg
    python detect_image.py --image test.jpg --conf 0.4 --classes person car
"""

import argparse
import os
import cv2
import csv
import datetime
from ultralytics import YOLO

MODEL_PATH  = "yolov8n.pt"   # nano model — downloads automatically on first run
OUTPUT_DIR  = "outputs"


def detect_image(
    image_path: str,
    conf_threshold: float = 0.3,
    filter_classes: list = None,
    save_csv: bool = True,
):
    """
    Run YOLO detection on a single image.
    Draws bounding boxes with class labels and confidence scores.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model   = YOLO(MODEL_PATH)
    results = model(image_path, conf=conf_threshold)[0]

    # ── Parse detections ─────────────────────────────────────────────────
    detections = []
    for box in results.boxes:
        cls_id     = int(box.cls[0])
        cls_name   = model.names[cls_id]
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if filter_classes and cls_name not in filter_classes:
            continue

        detections.append({
            "class":      cls_name,
            "confidence": round(confidence, 3),
            "bbox":       [x1, y1, x2, y2],
        })

    # ── Draw bounding boxes ───────────────────────────────────────────────
    img = cv2.imread(image_path)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['class']} {det['confidence']:.0%}"

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(img, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    output_path = os.path.join(OUTPUT_DIR, "detected_" + os.path.basename(image_path))
    cv2.imwrite(output_path, img)

    # ── Save CSV log ──────────────────────────────────────────────────────
    if save_csv and detections:
        csv_path = os.path.join(OUTPUT_DIR, "detections_log.csv")
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp", "image", "class", "confidence", "bbox"])
            if f.tell() == 0:
                writer.writeheader()
            for det in detections:
                writer.writerow({
                    "timestamp":  datetime.datetime.now().isoformat(),
                    "image":      image_path,
                    "class":      det["class"],
                    "confidence": det["confidence"],
                    "bbox":       str(det["bbox"]),
                })

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n{'=' * 50}")
    print(f"  🎯 AI Intern – Task 17  |  Object Detection")
    print(f"{'=' * 50}")
    print(f"  📷 Input image  : {image_path}")
    print(f"  🔍 Objects found: {len(detections)}")
    print(f"  {'-' * 48}")
    for det in detections:
        print(f"  - {det['class']:<15}  Confidence: {det['confidence']:.2%}")
    print(f"  {'-' * 48}")
    print(f"  💾 Output saved : {output_path}")
    if save_csv and detections:
        print(f"  📋 CSV log      : {csv_path}")
    print("=" * 50 + "\n")

    return detections, output_path


def main():
    parser = argparse.ArgumentParser(description="YOLO Object Detection — Task 17")
    parser.add_argument("--image",   type=str, required=True, help="Path to input image")
    parser.add_argument("--conf",    type=float, default=0.3,  help="Confidence threshold (default: 0.3)")
    parser.add_argument("--classes", nargs="*",               help="Filter to specific classes e.g. person car")
    args = parser.parse_args()

    detect_image(
        image_path=args.image,
        conf_threshold=args.conf,
        filter_classes=args.classes,
    )


if __name__ == "__main__":
    main()
