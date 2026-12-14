import csv
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from threading import Lock
from uuid import uuid4

import streamlit as st
import ultralytics
from ultralytics import YOLO
from PIL import Image, ImageOps
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# Home Object Detection V2.2
MODEL = "yolo11s.pt"
IMGSZ = 960
ROOM_TYPES = ["Bedroom", "Bathroom", "Kitchen", "Living Room",
              "Dining Room", "Walkway", "Stairs", "Other"]
MAX_FILES = 20
MAX_FILE_BYTES = 10 * 1024**2
MAX_SAVED_BYTES = 80 * 1024**2
MAX_PIXELS = 24_000_000
TZ = timezone(timedelta(hours=7))
NOTE = ("Counts are detections across images, not unique physical objects. "
        "The same object can be counted more than once in different photos. "
        "Zero detections does not mean the room contains no objects.")

HOUSE_FIELDS = ["House ID", "Rooms", "Images", "Total Detections",
                "Object Classes", "Counting Note"]
ROOM_FIELDS = ["House ID", "Room ID", "Room Type", "Images",
               "Total Detections", "Object Classes"]
ROOM_OBJECT_FIELDS = ["House ID", "Room ID", "Room Type", "Object", "Count"]
IMAGE_FIELDS = ["House ID", "Room ID", "Room Type", "Room Number", "Batch ID",
                "Experiment ID", "Image ID", "File Name", "Image Width",
                "Image Height", "Total Detections", "Object Classes",
                "Original Path", "Detected Path"]
OBJECT_FIELDS = ["House ID", "Room ID", "Room Type", "Batch ID", "Image ID",
                 "Object", "Count"]
DETECTION_FIELDS = ["House ID", "Room ID", "Room Type", "Batch ID", "Image ID",
                    "File Name", "Object ID", "Object", "Confidence",
                    "X1", "Y1", "X2", "Y2"]
BATCH_FIELDS = ["House ID", "Room ID", "Room Type", "Batch ID", "Experiment ID",
                "Date and Time", "Model", "Ultralytics Version", "Confidence Threshold",
                "Image Size", "Device", "Coordinate Reference"]

st.set_page_config(page_title="Home Object Detection", layout="wide")

@st.cache_resource
def load_model():
    return YOLO(MODEL), Lock()


def valid_id(value):
    return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,40}", value))


def image_to_bytes(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    return buffer.getvalue()


def stored_size(records):
    return sum(len(r["original"]) + len(r["detected"]) for r in records)


def analyze_batch(files, house, room_type, room_no, experiment, confidence,
                  existing_records, model, model_lock, progress_callback):
    """Process a room batch. A failed batch never overwrites earlier rooms."""
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError("Upload 1-20 images per batch.")
    if not all(valid_id(v) for v in (house, room_no, experiment)):
        raise ValueError("IDs must contain 1-40 letters, numbers, underscores or hyphens.")
    if room_type not in ROOM_TYPES:
        raise ValueError("Invalid room type.")
    if any(r["summary"]["House ID"] != house for r in existing_records):
        raise ValueError("Finish the active house before starting another house.")
    room_id = f"{room_type.replace(' ', '_')}_{room_no}"
    batch_id = f"BATCH_{datetime.now(TZ):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    batch = dict(zip(BATCH_FIELDS, [house, room_id, room_type, batch_id,
        experiment, datetime.now(TZ).isoformat(), MODEL, ultralytics.__version__,
        confidence, IMGSZ, "cpu", "Pixels in EXIF-oriented image; xyxy"]))
    new_records = []
    size = stored_size(existing_records)
    for i, file in enumerate(files, start=1):
        data = file.getvalue()
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"{file.name}: maximum file size is 10 MB.")
        with Image.open(io.BytesIO(data)) as opened:
            if opened.format not in ("JPEG", "PNG"):
                raise ValueError(f"{file.name}: only JPEG and PNG are supported.")
