import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter
import numpy as np

# Data recording libraries
import io
import csv
import json
import zipfile
from datetime import datetime

# Set up the website
st.set_page_config(
    page_title="Home Object Detection",
    layout="wide"
)

st.title("Home Object Detection")
st.write("Upload images to identify objects using AI.")

# Experiment information
st.subheader("Experiment Information")

experiment_id = st.text_input(
    "Experiment ID",
    value="EXP_001"
)

room_type = st.selectbox(
    "Room Type",
    [
        "Bedroom",
        "Bathroom",
        "Kitchen",
        "Living Room",
        "Walkway",
        "Stairs",
        "Mixed Rooms",
        "Other"
    ]
)

# Load the AI model
@st.cache_resource
def load_model():
    return YOLO("yolo11s.pt")

model = load_model()

# Convert image to bytes
def image_to_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.getvalue()

# Upload images
uploaded_files = st.file_uploader(
    "Upload images (maximum 20)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# Confidence threshold
confidence = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

# Detect objects
if uploaded_files:

    if len(uploaded_files) > 20:
        st.error("Please upload no more than 20 images.")
        st.stop()

    if st.button("Detect Objects"):

        progress = st.progress(0)

        for i, file in enumerate(uploaded_files):

            # Generate image ID
            image_id = f"Image_{i+1:03d}"

            image = Image.open(file).convert("RGB")

            results = model.predict(
                source=image,
                conf=confidence,
                imgsz=960,
                device="cpu",
                verbose=False
            )

            result = results[0]

            # Draw bounding boxes
            annotated_image = Image.fromarray(
                result.plot()[:, :, ::-1]
            )

            # Collect object names
            object_names = []

            for box in result.boxes:
                class_id = int(box.cls.item())
                object_name = result.names[class_id]
                object_names.append(object_name)

            # Count objects
            object_counts = Counter(object_names)

            st.subheader(f"{image_id}: {file.name}")

            st.write(f"Experiment ID: {experiment_id}")
            st.write(f"Room Type: {room_type}")

            st.image(
                annotated_image,
                use_container_width=True
            )

            st.write("Detected Objects:")

            if object_counts:
                for name, count in object_counts.items():
                    st.write(f"- {name}: {count}")
            else:
                st.info("No objects detected.")

            st.divider()

            progress.progress(
                (i + 1) / len(uploaded_files)
            )

        st.success("Detection completed!")
