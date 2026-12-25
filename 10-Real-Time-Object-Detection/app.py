"""Streamlit application for Real-Time Object Detection (YOLO + OpenCV)."""

import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

import config
from src.detector import detect_frame, load_yolo_model, process_video_file

st.set_page_config(page_title="Real-Time Object Detection", page_icon="🎯", layout="wide")
st.title("🎯 Real-Time Object Detection (YOLOv8 + OpenCV)")
st.markdown("Detect 80 COCO object classes in **Images**, **Videos**, or **Webcam** frames.")


@st.cache_resource
def get_model():
    return load_yolo_model(config.DEFAULT_WEIGHTS)


conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 0.95, config.DEFAULT_CONFIDENCE, 0.05)

tab_img, tab_vid, tab_cam = st.tabs(["Image Detection", "Video Detection", "Webcam Detection"])

with tab_img:
    uploaded_img = st.file_uploader("Upload an Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    use_sample = st.checkbox("Use demonstration sample image (data/sample/sample_scene.jpg)")

    pil_img = None
    if uploaded_img is not None:
        pil_img = Image.open(uploaded_img).convert("RGB")
    elif use_sample and config.SAMPLE_IMAGE_PATH.exists():
        pil_img = Image.open(config.SAMPLE_IMAGE_PATH).convert("RGB")

    if pil_img is not None:
        frame_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        model = get_model()
        annotated_bgr, detections = detect_frame(model, frame_bgr, conf_threshold=conf_threshold)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        c1, c2 = st.columns(2)
        c1.image(pil_img, caption="Original Image", use_container_width=True)
        c2.image(annotated_rgb, caption=f"Detected Objects ({len(detections)})", use_container_width=True)

        if detections:
            st.dataframe(pd.DataFrame(detections), use_container_width=True)
        else:
            st.info("No objects exceeded the confidence threshold.")

with tab_vid:
    uploaded_vid = st.file_uploader("Upload a Video (MP4/AVI/MOV)", type=["mp4", "avi", "mov"])
    if uploaded_vid is not None and st.button("Detect Objects in Video", type="primary"):
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / uploaded_vid.name
            out_path = Path(tmpdir) / "annotated_output.mp4"
            in_path.write_bytes(uploaded_vid.read())
            model = get_model()
            with st.spinner("Processing video frames..."):
                summary = process_video_file(model, in_path, out_path, conf_threshold=conf_threshold)
            st.success(
                f"Processed {summary['frames_processed']} frames with {summary['total_detections']} total detections."
            )
            st.download_button(
                "Download Annotated Video",
                data=out_path.read_bytes(),
                file_name="detected_video.mp4",
                mime="video/mp4",
            )

with tab_cam:
    st.subheader("Webcam Snapshot / Local Live Stream")
    st.markdown(
        "Use `st.camera_input` below to capture a webcam frame in the browser, "
        "or run `python predict.py --webcam` locally for a continuous OpenCV live window."
    )
    cam_img = st.camera_input("Capture from Webcam")
    if cam_img is not None:
        pil_cam = Image.open(cam_img).convert("RGB")
        frame_bgr = cv2.cvtColor(np.array(pil_cam), cv2.COLOR_RGB2BGR)
        model = get_model()
        annotated_bgr, detections = detect_frame(model, frame_bgr, conf_threshold=conf_threshold)
        st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), caption=f"Detections ({len(detections)})")
        if detections:
            st.dataframe(pd.DataFrame(detections), use_container_width=True)
