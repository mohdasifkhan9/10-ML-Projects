"""Inference CLI for image, video, and webcam object detection using YOLO + OpenCV."""

import argparse
from pathlib import Path
import cv2

import config
from src.detector import detect_frame, load_yolo_model, process_video_file


def predict_image_file(image_path: Path, output_path: Path | None = None, conf: float = config.DEFAULT_CONFIDENCE) -> list[dict]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image at '{image_path}'.")
    model = load_yolo_model()
    annotated, detections = detect_frame(model, img, conf_threshold=conf)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)
    return detections


def run_webcam(conf: float = config.DEFAULT_CONFIDENCE) -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No webcam detected (cv2.VideoCapture(0) failed).")
    model = load_yolo_model()
    print("Press 'q' in the OpenCV window to quit webcam detection.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, _ = detect_frame(model, frame, conf_threshold=conf)
            cv2.imshow("YOLOv8 Real-Time Object Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO + OpenCV Object Detection.")
    parser.add_argument("--image", type=Path, help="Path to input image.")
    parser.add_argument("--video", type=Path, help="Path to input video.")
    parser.add_argument("--webcam", action="store_true", help="Run live webcam detection.")
    parser.add_argument("--output", type=Path, default=Path("detected_output.jpg"))
    parser.add_argument("--conf", type=float, default=config.DEFAULT_CONFIDENCE)
    args = parser.parse_args()

    if args.image:
        dets = predict_image_file(args.image, output_path=args.output, conf=args.conf)
        print(f"Detected {len(dets)} objects -> saved to {args.output}")
        for d in dets:
            print(f"  - {d['label']} ({d['confidence']*100:.1f}%) bbox={d['bbox']}")
        return 0

    if args.video:
        model = load_yolo_model()
        summary = process_video_file(model, args.video, args.output, conf_threshold=args.conf)
        print(f"Video processed: {summary}")
        return 0

    if args.webcam:
        run_webcam(conf=args.conf)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
