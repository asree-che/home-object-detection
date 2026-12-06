import streamlit as st
from ultralytics import YOLO
from PIL import Image
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from threading import Lock

import io
import csv
import json
import zipfile
import re


# =====================================
# 01 - WEBSITE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Home Object Detection",
    layout="wide"
)

st.title("Home Object Detection")

st.caption(
    "V2.1 - Object Detection, Data Recording & ZIP Export"
)

st.write(
    "Upload images to identify objects using AI."
)


# =====================================
# 02 - EXPERIMENT INFORMATION
# =====================================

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


# =====================================
# 03 - LOAD AI MODEL
# =====================================

@st.cache_resource
def load_model():
    return YOLO("yolo11s.pt"), Lock()


model, model_lock = load_model()


# =====================================
# 04 - HELPER FUNCTIONS
# =====================================

def image_to_bytes(image):

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


def create_csv(data, fieldnames):

    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(data)

    return buffer.getvalue().encode("utf-8-sig")


def safe_filename(name):

    name = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        name
    )

    return name.strip("_") or "Experiment"


# =====================================
# 05 - CREATE ZIP FILE
# =====================================

def create_zip(
    image_records,
    detection_csv,
    object_csv,
    image_csv,
    settings_json,
    folder_name
):

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as zip_file:

        # Save original and detected images

        for record in image_records:

            image_id = record["Image ID"]

            extension = record["Original Extension"]

            original_path = (
                f"{folder_name}/"
                f"Original_Images/"
                f"{image_id}{extension}"
            )

            detected_path = (
                f"{folder_name}/"
                f"Detected_Images/"
                f"{image_id}_detected.png"
            )

            zip_file.writestr(
                original_path,
                record["Original Image"]
            )

            zip_file.writestr(
                detected_path,
                record["Detected Image"]
            )

        # Save detection results

        zip_file.writestr(
            f"{folder_name}/Data/Detection_Results.csv",
            detection_csv
        )

        # Save object summary

        zip_file.writestr(
            f"{folder_name}/Data/Object_Summary.csv",
            object_csv
        )

        # Save image summary

        zip_file.writestr(
            f"{folder_name}/Data/Image_Summary.csv",
            image_csv
        )

        # Save model settings

        zip_file.writestr(
            f"{folder_name}/Data/Model_Settings.json",
            settings_json.encode("utf-8")
        )

    return zip_buffer.getvalue()


# =====================================
# 06 - SESSION STATE
# =====================================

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

if "zip_data" not in st.session_state:
    st.session_state.zip_data = None


# =====================================
# 07 - UPLOAD IMAGES
# =====================================

uploaded_files = st.file_uploader(
    "Upload images (maximum 20)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)


# =====================================
# 08 - CONFIDENCE THRESHOLD
# =====================================

confidence = st.slider(
    "Confidence Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)


# =====================================
# 09 - OBJECT DETECTION
# =====================================

if uploaded_files:

    if len(uploaded_files) > 20:

        st.error(
            "Please upload no more than 20 images."
        )

        st.stop()

    if st.button(
        "Detect Objects",
        type="primary"
    ):

        if not experiment_id.strip():

            st.error(
                "Please enter an Experiment ID."
            )

            st.stop()

        # Prepare experiment records

        detection_data = []
        object_summary = []
        image_summary = []
        image_records = []

        # Thailand time zone (UTC+7)

        thailand_time = datetime.now(
            timezone(timedelta(hours=7))
        )

        experiment_time = (
            thailand_time.isoformat()
        )

        timestamp = thailand_time.strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        folder_name = (
            f"{safe_filename(experiment_id)}"
            f"_{timestamp}"
        )

        experiment_settings = {
            "Experiment ID": experiment_id,
            "Folder Name": folder_name,
            "Room Type": room_type,
            "Date and Time": experiment_time,
            "Model": "yolo11s.pt",
            "Confidence Threshold": confidence,
            "Image Size": 960,
            "Device": "cpu"
        }

        progress = st.progress(0)

        status = st.empty()

        # Process each image

        for i, file in enumerate(uploaded_files):

            image_id = f"Image_{i+1:03d}"

            status.write(
                f"Processing image "
                f"{i+1}/{len(uploaded_files)}: "
                f"{file.name}"
            )

            original_bytes = file.getvalue()

            # Open original image

            try:

                with Image.open(
                    io.BytesIO(original_bytes)
                ) as opened_image:

                    original_format = opened_image.format

                    image = opened_image.convert("RGB")

            except Exception:

                st.error(
                    f"Cannot open image: {file.name}"
                )

                st.stop()

            # Preserve original image format

            original_extension = {
                "JPEG": ".jpg",
                "PNG": ".png"
            }.get(
                original_format,
                Path(file.name).suffix.lower()
            )

            # AI object detection

            with model_lock:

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

                class_id = int(
                    box.cls.item()
                )

                object_name = result.names[
                    class_id
                ]

                confidence_score = float(
                    box.conf.item()
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                object_names.append(
                    object_name
                )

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

                detection_data.append(
                    record
                )

                image_object_data.append(
                    record
                )

            # Count detected objects

            object_counts = Counter(
                object_names
            )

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

                "Image Width": image.width,

                "Image Height": image.height,

                "Total Objects": len(object_names),

                "Object Classes": len(object_counts)

            })

            # Record original and detected images

            image_records.append({

                "Image ID": image_id,

                "File Name": file.name,

                "Original Extension": original_extension,

                "Original Image": original_bytes,

                "Detected Image": image_to_bytes(
                    annotated_image
                ),

                "Object Counts": dict(
                    object_counts
                ),

                "Object Data": image_object_data

            })

            progress.progress(
                (i + 1) / len(uploaded_files)
            )

        # Save completed experiment

        st.session_state.detection_data = (
            detection_data
        )

        st.session_state.object_summary = (
            object_summary
        )

        st.session_state.image_summary = (
            image_summary
        )

        st.session_state.image_records = (
            image_records
        )

        st.session_state.experiment_settings = (
            experiment_settings
        )

        # Clear ZIP from previous experiment

        st.session_state.zip_data = None

        status.empty()

        st.success(
            "Detection completed!"
        )


# =====================================
# 10 - DISPLAY DETECTION RESULTS
# =====================================

if st.session_state.image_records:

    settings = (
        st.session_state.experiment_settings
    )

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

    st.write(
        f"Model: {settings['Model']}"
    )

    st.write(
        f"Image Size: {settings['Image Size']}"
    )

    st.write(
        f"Date and Time: {settings['Date and Time']}"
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

                st.write(
                    f"- {name}: {count}"
                )

            with st.expander(
                "Object Details"
            ):

                st.dataframe(
                    record["Object Data"],
                    use_container_width=True
                )

        else:

            st.info(
                "No objects detected."
            )

        st.divider()


    # =====================================
    # 11 - EXPERIMENT SUMMARY
    # =====================================

    st.header("Experiment Summary")

    total_images = len(
        st.session_state.image_summary
    )

    total_objects = len(
        st.session_state.detection_data
    )

    total_classes = len({

        row["Object"]

        for row in
        st.session_state.detection_data

    })

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Images",
        total_images
    )

    col2.metric(
        "Total Objects",
        total_objects
    )

    col3.metric(
        "Object Classes",
        total_classes
    )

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
    # 12 - CSV AND JSON EXPORT
    # =====================================

    st.divider()

    st.header(
        "Download Experiment Data"
    )

    folder_name = settings["Folder Name"]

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
        "Image Width",
        "Image Height",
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

    # Individual download buttons

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(

            label="Download Detection Results (CSV)",

            data=detection_csv,

            file_name=(
                f"{folder_name}_Detection_Results.csv"
            ),

            mime="text/csv",

            use_container_width=True

        )

        st.download_button(

            label="Download Object Summary (CSV)",

            data=object_csv,

            file_name=(
                f"{folder_name}_Object_Summary.csv"
            ),

            mime="text/csv",

            use_container_width=True

        )

    with col2:

        st.download_button(

            label="Download Image Summary (CSV)",

            data=image_csv,

            file_name=(
                f"{folder_name}_Image_Summary.csv"
            ),

            mime="text/csv",

            use_container_width=True

        )

        st.download_button(

            label="Download Model Settings (JSON)",

            data=settings_json,

            file_name=(
                f"{folder_name}_Model_Settings.json"
            ),

            mime="application/json",

            use_container_width=True

        )


    # =====================================
    # 13 - ZIP FOLDER DOWNLOAD
    # =====================================

    st.divider()

    st.header("Download All Results")

    st.write(
        "Export all original images, detected images "
        "and experiment data in one ZIP file."
    )

    if st.session_state.zip_data is None:

        if st.button(
            "Prepare ZIP Folder",
            use_container_width=True
        ):

            with st.spinner(
                "Creating ZIP folder..."
            ):

                st.session_state.zip_data = create_zip(

                    st.session_state.image_records,

                    detection_csv,

                    object_csv,

                    image_csv,

                    settings_json,

                    folder_name

                )

    if st.session_state.zip_data is not None:

        zip_size = len(
            st.session_state.zip_data
        ) / (1024 * 1024)

        st.success(
            f"ZIP folder is ready! "
            f"File size: {zip_size:.2f} MB"
        )

        st.download_button(

            label="Download All Results (.ZIP)",

            data=st.session_state.zip_data,

            file_name=f"{folder_name}.zip",

            mime="application/zip",

            type="primary",

            use_container_width=True

        )

    st.info(
        "Please download and save your experiment "
        "results before starting a new experiment."
    )
