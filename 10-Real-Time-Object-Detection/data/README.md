# Dataset Setup — Real-Time Object Detection

## Official Dataset
- **Name**: COCO (Common Objects in Context)
- **URL**: https://cocodataset.org/

## How to Use
- **Pretrained Inference (Out-of-the-Box)**: YOLOv8 (`yolov8n.pt`) is pretrained on all 80 COCO classes and works immediately for image, video, and webcam detection.
- **Custom Training / COCO Evaluation**: Download COCO images (`val2017.zip` / `train2017.zip`) and `annotations_trainval2017.zip` from https://cocodataset.org/#download and place them under `data/raw/coco/` with a `coco.yaml` dataset config.

## Validate Dataset
```bash
python validate_data.py
```

## Note on Demonstration Data
`data/sample/sample_scene.jpg` is a small synthetic image for testing the OpenCV + YOLO detection pipeline.
