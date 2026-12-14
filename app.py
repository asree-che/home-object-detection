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
from PIL import Image, ImageOps, UnidentifiedImageError
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# Home Object Detection V2.2.1
MODEL = "yolo11s.pt"
IMGSZ = 960
ROOM_TYPES = ["Bedroom", "Bathroom", "Kitchen", "Living Room",
              "Dining Room", "Walkway", "Stairs", "Other"]
MAX_FILES = 20
MAX_FILE_BYTES = 10 * 1024**2
MAX_SAVED_BYTES = 80 * 1024**2
MAX_PIXELS = 24_000_000
# Check the decoded image format, not the filename suffix. Preserve original bytes.
IMAGE_EXTENSIONS = {
    "JPEG": ".jpg", "PNG": ".png", "MPO": ".mpo", "WEBP": ".webp",
    "TIFF": ".tiff", "BMP": ".bmp", "GIF": ".gif", "JPEG2000": ".jp2",
    "AVIF": ".avif"
}
UPLOAD_TYPES = ["jpg", "jpeg", "png", "mpo", "webp", "tif", "tiff", "bmp",
                "gif", "jp2", "avif"]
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


def read_image(data, filename):
    try:
        with Image.open(io.BytesIO(data)) as opened:
            actual_format = opened.format
            if actual_format not in IMAGE_EXTENSIONS:
                raise ValueError(f"{filename}: detected format {actual_format or 'unknown'}. Export as JPEG or PNG and try again.")
            # One uploaded file is one analyzed image; use the first frame for MPO/GIF/TIFF.
            opened.seek(0)
            if opened.width * opened.height > MAX_PIXELS:
                raise ValueError(f"{filename}: resize to at most 24 megapixels.")
            image = ImageOps.exif_transpose(opened).convert("RGB")
            return image, IMAGE_EXTENSIONS[actual_format]
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"{filename}: could not decode the image. Export as JPEG or PNG in Preview and upload again.") from exc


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
        image, extension = read_image(data, file.name)
        image_id = f"Image_{len(existing_records) + i:04d}"
        with model_lock:
            result = model.predict(source=image, conf=confidence,
                                   imgsz=IMGSZ, device="cpu", verbose=False)[0]
            annotated = Image.fromarray(result.plot()[:, :, ::-1])
            details = []
            for j, box in enumerate(result.boxes, start=1):
                name = result.names[int(box.cls.item())]
                score = float(box.conf.item())
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                details.append(dict(zip(DETECTION_FIELDS, [house, room_id,
                    room_type, batch_id, image_id, file.name,
                    f"OBJ_{j:03d}", name, round(score, 4),
                    round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])))
        detected = image_to_bytes(annotated)
        size += len(data) + len(detected)
        if size > MAX_SAVED_BYTES:
            raise ValueError("Saved images exceed 80 MB. Export this house before continuing.")
        counts = Counter(d["Object"] for d in details)
        original_path = f"{room_id}/Original_Images/{image_id}{extension}"
        detected_path = f"{room_id}/Detected_Images/{image_id}_detected.jpg"
        summary = dict(zip(IMAGE_FIELDS, [house, room_id, room_type, room_no,
            batch_id, experiment, image_id, file.name, image.width, image.height,
            len(details), len(counts), original_path, detected_path]))
        new_records.append({"summary": summary, "details": details,
                            "counts": dict(counts), "original": data,
                            "detected": detected})
        progress_callback(i, len(files), file.name)
    return new_records, batch


def make_tables(records, batches):
    images = [r["summary"] for r in records]
    details = [d for r in records for d in r["details"]]
    objects = []
    by_room = defaultdict(list)
    for r in records:
        s = r["summary"]
        by_room[s["Room ID"]].append(r)
        for name, count in sorted(r["counts"].items()):
            objects.append(dict(zip(OBJECT_FIELDS, [s["House ID"], s["Room ID"],
                s["Room Type"], s["Batch ID"], s["Image ID"], name, count])))
    rooms = []
    room_objects = []
    for room_id, items in sorted(by_room.items()):
        s = items[0]["summary"]
        counts = Counter()
        for r in items:
            counts.update(r["counts"])
        rooms.append(dict(zip(ROOM_FIELDS, [s["House ID"], room_id, s["Room Type"],
                      len(items), sum(counts.values()), len(counts)])))
        # Retain rooms with no detections; an empty Object means none detected.
        for name, count in sorted(counts.items()) or [("", 0)]:
            room_objects.append(dict(zip(ROOM_OBJECT_FIELDS,
                [s["House ID"], room_id, s["Room Type"], name, count])))
    house = [dict(zip(HOUSE_FIELDS, [images[0]["House ID"], len(rooms), len(images),
             len(details), len({d["Object"] for d in details}), NOTE]))]
    return {
        "House Summary": (HOUSE_FIELDS, house),
        "Room Overview": (ROOM_FIELDS, rooms),
        "Room Summary": (ROOM_OBJECT_FIELDS, room_objects),
        "Image Summary": (IMAGE_FIELDS, images),
        "Object Summary": (OBJECT_FIELDS, objects),
        "Detection Details": (DETECTION_FIELDS, details),
        "Model Settings": (BATCH_FIELDS, batches),
    }


def create_excel(tables):
    """Create a real .xlsx report with filterable sheets and numeric values."""
    wb = Workbook()
    wb.remove(wb.active)
    for name, (fields, rows) in tables.items():
        ws = wb.create_sheet(name)
        ws.append(fields)
        for row in rows:
            ws.append([row.get(f, "") for f in fields])
            # Keep uploaded filenames and text literal, not spreadsheet formulas.
            for cell in ws[ws.max_row]:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
        for cell in ws[1]:
            cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="234F77")
            cell.alignment = Alignment(vertical="center")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 23
        for col, field in enumerate(fields, 1):
            values = [str(row.get(field, "")) for row in rows]
            width = min(55, max([len(field)] + [len(v) for v in values]) + 3)
            ws.column_dimensions[get_column_letter(col)].width = max(12, width)
            if field == "Confidence":
                for cell in list(ws.columns)[col - 1][1:]:
                    cell.number_format = "0.00%"
            if field == "Counting Note":
                ws.column_dimensions[get_column_letter(col)].width = 65
                for cell in list(ws.columns)[col - 1][1:]:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    ws.row_dimensions[cell.row].height = 55
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def csv_bytes(fields, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    # Prevent spreadsheet formula injection from untrusted uploaded filenames.
    for row in rows:
        writer.writerow({k: ("'" + v if isinstance(v, str) and
            v.lstrip().startswith(("=", "+", "-", "@")) else v)
            for k, v in row.items()})
    return buffer.getvalue().encode("utf-8-sig")


def create_exports(records, batches):
    tables = make_tables(records, batches)
    house = records[0]["summary"]["House ID"]
    files = {name.replace(" ", "_") + ".csv": csv_bytes(fields, rows)
             for name, (fields, rows) in tables.items()}
    files["Model_Settings.json"] = json.dumps(batches, indent=2,
                                            ensure_ascii=False).encode("utf-8")
    files[f"{house}_Report.xlsx"] = create_excel(tables)
    return files


def create_zip(records, files):
    house = records[0]["summary"]["House ID"]
    root = f"{house}_{datetime.now(TZ):%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for r in records:
            s = r["summary"]
            z.writestr(f"{root}/{s['Original Path']}", r["original"])
            z.writestr(f"{root}/{s['Detected Path']}", r["detected"])
        for name, data in files.items():
            path = name if name.endswith(".xlsx") else f"Data/{name}"
            z.writestr(f"{root}/{path}", data)
        # Also provide room-specific CSV files under each room's own Data folder.
        batch_settings = json.loads(files["Model_Settings.json"])
        for room_id in sorted({r["summary"]["Room ID"] for r in records}):
            room_records = [r for r in records if r["summary"]["Room ID"] == room_id]
            room_batches = [b for b in batch_settings if b["Room ID"] == room_id]
            for name, (fields, rows) in make_tables(room_records, room_batches).items():
                if name in ("House Summary",):
                    continue
                filename = name.replace(" ", "_") + ".csv"
                z.writestr(f"{root}/{room_id}/Data/{filename}", csv_bytes(fields, rows))
    return root + ".zip", buffer.getvalue()


# ---------------- Streamlit interface ----------------

def main():
    ss = st.session_state
    for key, default in [("v22_records", []), ("v22_batches", []),
                         ("v22_exports", None), ("v22_zip", None),
                         ("v22_upload_key", 0), ("v22_message", "")]:
        if key not in ss:
            ss[key] = default

    def reset_house():
        ss.v22_records = []
        ss.v22_batches = []
        ss.v22_exports = None
        ss.v22_zip = None
        ss.v22_upload_key += 1
        ss.v22_message = "Previous session cleared. Enter a new House ID."
        ss.v22_reset_confirm = False
        ss.v22_house_id = "HOUSE_001"

    st.title("Home Object Detection")
    st.caption("V2.2.1 | House & Room-Based Data Recording")
    st.info("Analyze one room at a time. Add more rooms to the same house, then export the full report. Download your results before refreshing or closing this page.")
    if ss.v22_message:
        st.success(ss.v22_message)
        ss.v22_message = ""

    records = ss.v22_records
    house = st.text_input("House ID", value="HOUSE_001", key="v22_house_id",
                          disabled=bool(records)).strip()
    col1, col2, col3 = st.columns(3)
    room_type = col1.selectbox("Room Type", ROOM_TYPES)
    room_no = col2.text_input("Room Number", value="01").strip()
    experiment = col3.text_input("Experiment ID", value="EXP_001").strip()
    room_id = f"{room_type.replace(' ', '_')}_{room_no}"
    st.caption(f"Room ID: {room_id}")
    confidence = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
    uploads = st.file_uploader("Upload 1-20 photos of this room", type=UPLOAD_TYPES,
                               accept_multiple_files=True, key=f"upload_{ss.v22_upload_key}")
    st.caption("JPEG, PNG, MPO, WebP, TIFF, BMP, GIF, JPEG 2000 and AVIF when supported by Pillow. Only the first frame of multi-frame images is analyzed.")
    if st.button("Detect & Add to House", type="primary", disabled=not uploads):
        try:
            if not 1 <= len(uploads) <= MAX_FILES:
                raise ValueError("Upload no more than 20 images at a time.")
            if not all(valid_id(v) for v in (house, room_no, experiment)):
                raise ValueError("Use only letters, numbers, hyphens or underscores in IDs (1-40 characters).")
            if any(f.size > MAX_FILE_BYTES for f in uploads):
                raise ValueError("Each upload must be at most 10 MB.")
            if stored_size(records) + sum(f.size for f in uploads) > MAX_SAVED_BYTES:
                raise ValueError("Image storage limit reached. Export before adding more images.")
            progress = st.progress(0)
            status = st.empty()
            def update(i, total, name):
                progress.progress(i / total)
                status.caption(f"Processed {i}/{total}: {name}")
            with st.spinner("Analyzing room images..."):
                model, lock = load_model()
                added, batch = analyze_batch(uploads, house, room_type, room_no,
                    experiment, confidence, records, model, lock, update)
            ss.v22_records = records + added
            ss.v22_batches = ss.v22_batches + [batch]
            ss.v22_exports = None
            ss.v22_zip = None
            ss.v22_upload_key += 1
            ss.v22_reset_confirm = False
            ss.v22_message = f"Added {len(added)} image(s) to {room_id}. Previous rooms retained."
            st.rerun()
        except Exception as exc:
            st.error(f"Batch not saved: {exc}")

    if not records:
        return

    tables = make_tables(records, ss.v22_batches)
    overview = tables["House Summary"][1][0]
    active_house = overview["House ID"]
    st.divider()
    st.header(f"House Summary — {active_house}")
    cols = st.columns(4)
    for col, label in zip(cols, ["Rooms", "Images", "Total Detections", "Object Classes"]):
        col.metric(label, overview[label])
    st.caption(NOTE)
    st.caption(f"Stored image data: {stored_size(records) / 1024**2:.1f} / 80 MB (session only)")
    st.subheader("Room Overview")
    st.dataframe(tables["Room Overview"][1], use_container_width=True, hide_index=True)
    st.subheader("Room Summary — Objects by Room")
    st.dataframe(tables["Room Summary"][1], use_container_width=True, hide_index=True)
    st.subheader("Image Results")
    room_ids = [r["Room ID"] for r in tables["Room Overview"][1]]
    selected_room = st.selectbox("View room", room_ids)
    room_records = [r for r in records if r["summary"]["Room ID"] == selected_room]
    by_id = {r["summary"]["Image ID"]: r for r in room_records}
    image_id = st.selectbox("View image", list(by_id), key=f"image_{selected_room}",
                            format_func=lambda x: f"{x} — {by_id[x]['summary']['File Name']}")
    record = by_id[image_id]
    c1, c2 = st.columns(2)
    with c1:
        # Display the original in the same EXIF orientation as the detections.
        with Image.open(io.BytesIO(record["original"])) as src:
            st.image(ImageOps.exif_transpose(src).convert("RGB"), caption="Original Image", use_container_width=True)
    with c2:
        st.image(record["detected"], caption="Detected Image", use_container_width=True)
    if record["counts"]:
        st.dataframe([{"Object": k, "Count": v} for k, v in sorted(record["counts"].items())],
                     use_container_width=True, hide_index=True)
        with st.expander("Object Details"):
            st.dataframe(record["details"], use_container_width=True, hide_index=True)
    else:
        st.info("No objects detected in this image.")
    with st.expander("All Image Summary"):
        st.dataframe(tables["Image Summary"][1], use_container_width=True, hide_index=True)
    with st.expander("All Detection Records"):
        st.dataframe(tables["Detection Details"][1], use_container_width=True, hide_index=True)

    st.divider()
    st.header("Download House Report")
    if st.button("Prepare Excel & Data Files"):
        with st.spinner("Creating report..."):
            ss.v22_exports = create_exports(records, ss.v22_batches)
    if st.button("Prepare House ZIP"):
        with st.spinner("Creating ZIP with all rooms..."):
            if ss.v22_exports is None:
                ss.v22_exports = create_exports(records, ss.v22_batches)
            ss.v22_zip = create_zip(records, ss.v22_exports)
    if ss.v22_exports is not None:
        files = ss.v22_exports
        report_name = f"{active_house}_Report.xlsx"
        st.download_button("Download Excel Report (.xlsx)", data=files[report_name],
                           file_name=report_name, type="primary",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        with st.expander("Download individual CSV / JSON files"):
            for name, data in files.items():
                if not name.endswith(".xlsx"):
                    st.download_button(name, data, file_name=f"{active_house}_{name}",
                                       mime="text/csv" if name.endswith(".csv") else "application/json", key=f"download_{name}")
    if ss.v22_zip is not None:
        zip_name, zip_data = ss.v22_zip
        st.download_button("Download All Rooms (.ZIP)", data=zip_data,
                           file_name=zip_name, mime="application/zip", type="primary")
    st.warning("All results are temporary until downloaded. Reports include all added rooms; adding a new batch requires preparing a new export.")
    st.checkbox("I have downloaded the report and want to clear this house.", key="v22_reset_confirm")
    st.button("Start New House (clear current data)", on_click=reset_house,
              disabled=not ss.v22_reset_confirm)


if __name__ == "__main__":
    main()
