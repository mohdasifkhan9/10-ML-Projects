"""YOLO + OpenCV object detection utilities for images, videos, and webcam."""

from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

import config


def load_yolo_model(weights: str | Path = config.DEFAULT_WEIGHTS) -> YOLO:
    """Load YOLOv8 model (uses local weights if present, otherwise downloads yolov8n.pt)."""
    local = config.MODELS_DIR / str(weights)
    if local.exists():
        return YOLO(str(local))
    return YOLO(str(weights))


def detect_frame(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf_threshold: float = config.DEFAULT_CONFIDENCE,
) -> tuple[np.ndarray, list[dict]]:
    """Run YOLO inference on a BGR OpenCV frame and draw bounding boxes."""
    results = model.predict(source=frame_bgr, conf=conf_threshold, verbose=False)
    annotated = frame_bgr.copy()
    detections: list[dict] = []

    if not results:
        return annotated, detections

    res = results[0]
    names = res.names
    for box in res.boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = str(names.get(cls_id, cls_id))

        detections.append(
            {
                "label": label,
                "confidence": round(conf, 4),
                "bbox": [x1, y1, x2, y2],
            }
        )

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (0, 200, 0), -1)
        cv2.putText(
            annotated,
            text,
            (x1 + 3, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    return annotated, detections


def process_video_file(
    model: YOLO,
    input_path: Path,
    output_path: Path,
    conf_threshold: float = config.DEFAULT_CONFIDENCE,
    max_frames: int = 300,
) -> dict:
    """Run YOLO detection frame-by-frame on a video file and write annotated MP4."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_count = 0
    total_detections = 0
    try:
        while frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            annotated, dets = detect_frame(model, frame, conf_threshold=conf_threshold)
            writer.write(annotated)
            frame_count += 1
            total_detections += len(dets)
    finally:
        cap.release()
        writer.release()

    return {"frames_processed": frame_count, "total_detections": total_detections, "output_path": str(output_path)}
