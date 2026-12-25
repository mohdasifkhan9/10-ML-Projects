"""Train/fine-tune YOLOv8 on local COCO or verify pretrained COCO weights."""

import argparse
import json
import sys

import config
from src.data_loader import DatasetNotFoundError, validate_coco_dataset
from src.detector import load_yolo_model


def prepare_or_train(use_demo: bool = False, epochs: int = 3) -> dict:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = load_yolo_model(config.DEFAULT_WEIGHTS)

    if use_demo:
        info = {
            "mode": "pretrained_coco_yolov8n",
            "classes": len(model.names),
            "weights": config.DEFAULT_WEIGHTS,
        }
        with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        return info

    coco_dir = validate_coco_dataset(config.COCO_DIR)
    yaml_path = coco_dir / "coco.yaml"
    model.train(data=str(yaml_path), epochs=epochs, imgsz=640)
    info = {"mode": "coco_finetuned", "epochs": epochs, "data": str(yaml_path)}
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare pretrained YOLO or train on local COCO.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--demo", action="store_true", help="Verify/prepare pretrained COCO YOLOv8n weights.")
    args = parser.parse_args()

    try:
        res = prepare_or_train(use_demo=args.demo, epochs=args.epochs)
        print(f"Complete: {res}")
        return 0
    except DatasetNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
