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
st.caption("V2.0 - Object Detection & Data Recording")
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

# Load AI model
@st.cache_resource
def load_model():
    return YOLO("yolo11s.pt")

model = load_model()

# Convert image to bytes
def image_to_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

# Prepare session state
if "detection_data" not in st.session_state:
    st.session_state.detection_data = []

if "object_summary" not in st.session_state:
    st.session_state.object_summary = []

if "image_summary" not in st.session_state:
    st.session_state.image_summary = []

if "image_records" not in st.session_state:
    st.session_state.image_records = []

if "experiment_settings" not in st.session_state:
    st.session_state.experiment_settings = {}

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

    if st.button("Detect Objects", type="primary"):

        # Prepare new experiment records
        detection_data = []
        object_summary = []
        image_summary = []
        image_records = []

        experiment_time = datetime.now().isoformat()

        experiment_settings = {
            "Experiment ID": experiment_id,
            "Room Type": room_type,
            "Date and Time": experiment_time,
            "Model": "yolo11s.pt",
            "Confidence Threshold": confidence,
            "Image Size": 960,
            "Device": "cpu"
        }

        progress = st.progress(0)

        for i, file in enumerate(uploaded_files):

            # Generate image ID
            image_id = f"Image_{i+1:03d}"

            original_bytes = file.getvalue()

            image = Image.open(
                io.BytesIO(original_bytes)
            ).convert("RGB")

            # AI object detection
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

            object_names = []
            image_object_data = []

            # Record individual objects
            for j, box in enumerate(result.boxes):

                object_id = f"OBJ_{j+1:03d}"

                class_id = int(box.cls.item())
                object_name = result.names[class_id]

                confidence_score = float(
                    box.conf.item()
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                object_names.append(object_name)

                record = {
                    "Experiment ID": experiment_id,
                    "Image ID": image_id,
                    "File Name": file.name,
                    "Room Type": room_type,
                    "Object ID": object_id,
                    "Object": object_name,
                    "Confidence": round(
                        confidence_score, 4
                    ),
                    "X1": round(x1, 2),
                    "Y1": round(y1, 2),
                    "X2": round(x2, 2),
                    "Y2": round(y2, 2)
                }

                detection_data.append(record)
                image_object_data.append(record)

            # Count objects
            object_counts = Counter(object_names)

            # Record object summary
            for name, count in object_counts.items():

                object_summary.append({
                    "Experiment ID": experiment_id,
                    "Image ID": image_id,
                    "Room Type": room_type,
                    "Object": name,
                    "Count": count
                })

            # Record image summary
            image_summary.append({
                "Experiment ID": experiment_id,
                "Image ID": image_id,
                "File Name": file.name,
                "Room Type": room_type,
                "Total Objects": len(object_names),
                "Object Classes": len(object_counts)
            })

            # Prepare image records
            image_records.append({
                "Image ID": image_id,
                "File Name": file.name,
                "Original Image": original_bytes,
                "Detected Image": image_to_bytes(
                    annotated_image
                ),
                "Object Counts": dict(object_counts),
                "Object Data": image_object_data
            })

            progress.progress(
                (i + 1) / len(uploaded_files)
            )

        # Store completed experiment
        st.session_state.detection_data = detection_data
        st.session_state.object_summary = object_summary
        st.session_state.image_summary = image_summary
        st.session_state.image_records = image_records
        st.session_state.experiment_settings = experiment_settings

        st.success("Detection completed!")

# Display saved session results
if st.session_state.image_records:

    settings = st.session_state.experiment_settings

    st.divider()
    st.header("Detection Results")

    st.write(
        f"Experiment ID: {settings['Experiment ID']}"
    )

    st.write(
        f"Room Type: {settings['Room Type']}"
    )

    st.write(
        f"Confidence Threshold: "
        f"{settings['Confidence Threshold']}"
    )

    for record in st.session_state.image_records:

        st.subheader(
            f"{record['Image ID']}: "
            f"{record['File Name']}"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                record["Original Image"],
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.image(
                record["Detected Image"],
                caption="Detected Image",
                use_container_width=True
            )

        st.write("Detected Objects:")

        if record["Object Counts"]:

            for name, count in (
                record["Object Counts"].items()
            ):
                st.write(f"- {name}: {count}")

            with st.expander("Object Details"):

                st.dataframe(
                    record["Object Data"],
                    use_container_width=True
                )

        else:
            st.info("No objects detected.")

        st.divider()

    # Experiment summary
    st.header("Experiment Summary")

    total_images = len(
        st.session_state.image_summary
    )

    total_objects = len(
        st.session_state.detection_data
    )

    total_classes = len({
        row["Object"]
        for row in st.session_state.detection_data
    })

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Images", total_images)
    col2.metric("Total Objects", total_objects)
    col3.metric("Object Classes", total_classes)

    st.subheader("Image Summary")

    st.dataframe(
        st.session_state.image_summary,
        use_container_width=True
    )

    st.subheader("Object Summary")

    st.dataframe(
        st.session_state.object_summary,
        use_container_width=True
    )

    st.subheader("All Detection Records")

    st.dataframe(
        st.session_state.detection_data,
        use_container_width=True
    )
# =====================================
# LESSON 05 - CSV & JSON Export
# =====================================

def create_csv(data, fieldnames):
    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(data)

    return buffer.getvalue().encode("utf-8-sig")


if st.session_state.image_records:

    st.divider()
    st.header("Download Experiment Data")

    st.write(
        "Download detection results for further analysis."
    )

    settings = st.session_state.experiment_settings
    exp_id = settings["Experiment ID"]

    # Detection Results CSV
    detection_fields = [
        "Experiment ID",
        "Image ID",
        "File Name",
        "Room Type",
        "Object ID",
        "Object",
        "Confidence",
        "X1",
        "Y1",
        "X2",
        "Y2"
    ]

    detection_csv = create_csv(
        st.session_state.detection_data,
        detection_fields
    )

    # Object Summary CSV
    object_fields = [
        "Experiment ID",
        "Image ID",
        "Room Type",
        "Object",
        "Count"
    ]

    object_csv = create_csv(
        st.session_state.object_summary,
        object_fields
    )

    # Image Summary CSV
    image_fields = [
        "Experiment ID",
        "Image ID",
        "File Name",
        "Room Type",
        "Total Objects",
        "Object Classes"
    ]

    image_csv = create_csv(
        st.session_state.image_summary,
        image_fields
    )

    # Model Settings JSON
    settings_json = json.dumps(
        settings,
        indent=4,
        ensure_ascii=False
    )

    # Download buttons
    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="Download Detection Results (CSV)",
            data=detection_csv,
            file_name=f"{exp_id}_Detection_Results.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.download_button(
            label="Download Object Summary (CSV)",
            data=object_csv,
            file_name=f"{exp_id}_Object_Summary.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            label="Download Image Summary (CSV)",
            data=image_csv,
            file_name=f"{exp_id}_Image_Summary.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.download_button(
            label="Download Model Settings (JSON)",
            data=settings_json,
            file_name=f"{exp_id}_Model_Settings.json",
            mime="application/json",
            use_container_width=True
        )

    st.info(
        "Please download your experiment data "
        "before starting a new experiment."
    )
