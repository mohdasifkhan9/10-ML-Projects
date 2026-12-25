# 10 — Real-Time Object Detection

## 1. Project Overview
Performs real-time object detection on **images**, **videos**, and **webcam streams** using **YOLOv8 (`ultralytics`)** and **OpenCV**, drawing bounding boxes, class labels, and confidence scores across 80 COCO classes.

## 2. Problem Statement
Localize and classify multiple objects in visual scenes in real time.

## 3. Machine Learning Concept Used
- Single-stage object detection (YOLO — You Only Look Once)
- Non-Maximum Suppression (NMS) and confidence thresholding
- OpenCV frame capture, annotation, and video encoding

## 4. Dataset Information
- **Official Dataset**: COCO (Common Objects in Context)
- **URL**: https://cocodataset.org/
- **Pretrained Weights**: `yolov8n.pt` (80 COCO classes)
- **Demonstration Sample**: `data/sample/sample_scene.jpg`

## 5. Folder Structure
`config.py`, `validate_data.py`, `train.py`, `predict.py`, `app.py`, `src/`, `data/`, `models/`, `notebooks/`, `tests/`.

## 6. Technology Stack
Python 3.11/3.12, `ultralytics`, `opencv-python`, `Pillow`, `numpy`, `streamlit`, `pytest`.

## 7. Installation & Virtual Environment Setup
```bash
cd 10-Real-Time-Object-Detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 8. Dataset Setup
Pretrained COCO weights work out of the box. For custom training on local COCO images, place them in `data/raw/coco/` and run:
```bash
python validate_data.py
```

## 9. Model Training / Preparation Command
```bash
python train.py --demo  # Prepare/verify pretrained COCO YOLOv8n weights
python train.py         # Fine-tune on local COCO dataset (requires data/raw/coco/)
```

## 10. Application Launch Command
```bash
streamlit run app.py
```

## 11. Prediction Instructions
```bash
python predict.py --image data/sample/sample_scene.jpg --output detected.jpg
python predict.py --webcam
```

## 12. Example Input / Output
**Input**: Street scene image  
**Output**: Annotated image with green bounding boxes, e.g., `car (0.89)`, `person (0.84)`.

## 13. Troubleshooting
- On headless servers without a camera, `--webcam` will raise a clear error; use image/video tabs in Streamlit instead.

## 14. Limitations and Future Improvements
- `yolov8n.pt` prioritizes speed over small-object accuracy; swap to `yolov8m.pt` or `yolov8l.pt` for higher mAP.
