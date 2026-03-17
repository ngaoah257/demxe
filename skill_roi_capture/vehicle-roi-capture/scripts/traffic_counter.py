#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

try:
    import tkinter as tk
    from tkinter import filedialog
except Exception:
    tk = None
    filedialog = None

try:
    from ultralytics import YOLO
except Exception as exc:
    YOLO = None
    ULTRALYTICS_IMPORT_ERROR = exc
else:
    ULTRALYTICS_IMPORT_ERROR = None

try:
    import pytesseract
except Exception:
    pytesseract = None


COCO_CLASS_MAP = {
    1: "bicycle",
    2: "car",
    3: "motorbike",
    5: "bus",
    7: "truck",
}
TARGET_CLASSES = tuple(COCO_CLASS_MAP.keys())
SUMMARY_LABELS = ["bicycle", "motorbike", "car", "bus", "truck"]
MANUAL_LABELS = ["car/taxi", "LGV", "HGV", "motor", "bus"]
MANUAL_TEXT_COLOR = (0, 0, 0)
MANUAL_KEY_TO_LABEL = {
    ord("1"): "car/taxi",
    ord("2"): "LGV",
    ord("3"): "HGV",
    ord("4"): "motor",
    ord("5"): "bus",
}


@dataclass
class ManualDrawState:
    start_point: Optional[Tuple[int, int]] = None
    current_point: Optional[Tuple[int, int]] = None
    dragging: bool = False
    pending_box: Optional[Tuple[int, int, int, int]] = None
    awaiting_label: bool = False


@dataclass
class ManualTrack:
    record_id: int
    label: str
    tracker: Any
    bbox_xyxy: Tuple[int, int, int, int]
    active: bool = True


@dataclass
class TimestampState:
    roi: Optional[Tuple[int, int, int, int]] = None
    selecting: bool = False
    start: Optional[Tuple[int, int]] = None
    current: Optional[Tuple[int, int]] = None
    confirmed: bool = False


@dataclass
class DrawState:
    polygon: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class DrawLineState:
    line: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class VehicleGroup:
    group_id: int
    class_name: str
    first_seen_frame: int
    last_seen_frame: int
    entered_roi: bool
    track_ids: set = field(default_factory=set)
    last_anchor: Tuple[int, int] = (0, 0)
    last_box: Tuple[int, int, int, int] = (0, 0, 0, 0)

    best_score: float = -1.0
    best_crop: Optional[np.ndarray] = None
    best_full_frame: Optional[np.ndarray] = None
    best_box: Tuple[int, int, int, int] = (0, 0, 0, 0)
    best_anchor: Tuple[int, int] = (0, 0)
    best_frame_index: int = 0
    best_timestamp_s: float = 0.0
    best_sharpness: float = 0.0
    best_area: int = 0

    entry_point: Optional[Tuple[int, int]] = None
    exit_point: Optional[Tuple[int, int]] = None

    # Cho crossing line mode
    crossed: bool = False
    crossing_direction: Optional[str] = None
    crossing_frame: int = 0
    crossing_timestamp: float = 0.0

    exported: bool = False


def choose_video_file() -> Optional[str]:
    if tk is None or filedialog is None:
        return None
    root = tk.Tk()
    root.withdraw()
    root.update()
    file_path = filedialog.askopenfilename(
        title="Chon video",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.m4v"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return file_path or None


def choose_video_files() -> List[str]:
    if tk is None or filedialog is None:
        return []
    root = tk.Tk()
    root.withdraw()
    root.update()
    file_paths = filedialog.askopenfilenames(
        title="Chon nhieu video",
        filetypes=[
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.m4v"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return list(file_paths)


def safe_video_folder_name(index: int, video_path: str) -> str:
    stem = Path(video_path).stem
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)
    cleaned = cleaned.strip("_") or f"video_{index:03d}"
    return f"{index:03d}_{cleaned}"


def normalize_video_source(video_source: Optional[str]) -> Optional[str]:
    if not video_source:
        return None

    value = video_source.strip().strip('"').strip("'")
    if not value:
        return None

    parsed = urlparse(value)
    if parsed.scheme and parsed.scheme.lower() == "file":
        uri_path = unquote(parsed.path or "")
        if uri_path.startswith("/") and len(uri_path) >= 3 and uri_path[2] == ":":
            uri_path = uri_path[1:]
        return str(Path(uri_path))

    return value


def normalize_box(
    start: Tuple[int, int],
    end: Tuple[int, int],
    width: int,
    height: int,
) -> Optional[Tuple[int, int, int, int]]:
    x1, y1 = start
    x2, y2 = end
    left, right = sorted((max(0, x1), min(width - 1, x2)))
    top, bottom = sorted((max(0, y1), min(height - 1, y2)))
    if right - left < 8 or bottom - top < 8:
        return None
    return left, top, right, bottom


def mouse_callback_manual(event, x, y, flags, param):
    state: ManualDrawState = param["state"]
    frame_shape = param["frame_shape"]
    frame_height, frame_width = frame_shape[:2]

    if state.awaiting_label:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        state.start_point = (x, y)
        state.current_point = (x, y)
        state.dragging = True
    elif event == cv2.EVENT_MOUSEMOVE and state.dragging:
        state.current_point = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and state.dragging:
        state.current_point = (x, y)
        state.dragging = False

        if state.start_point is None or state.current_point is None:
            return

        box = normalize_box(state.start_point, state.current_point, frame_width, frame_height)
        if box is not None:
            state.pending_box = box
            state.awaiting_label = True


def label_to_dir_name(label: str) -> str:
    return label.replace("/", "_").replace("\\", "_").replace(" ", "_")


def build_label_counter(counts: Dict[str, int]) -> Dict[str, object]:
    total_boxed = int(sum(counts.values()))
    return {
        "total_boxed": total_boxed,
        "by_label": {label: int(counts.get(label, 0)) for label in MANUAL_LABELS},
    }


def save_label_counter(output_dir: Path, counts: Dict[str, int]) -> None:
    counter_data = build_label_counter(counts)
    (output_dir / "label_counts.json").write_text(
        json.dumps(counter_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def mouse_callback_timestamp_select(event, x, y, flags, param):
    state: TimestampState = param
    if event == cv2.EVENT_LBUTTONDOWN:
        state.selecting = True
        state.start = (x, y)
        state.current = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and state.selecting:
        state.current = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and state.selecting:
        state.current = (x, y)
        state.selecting = False
        x1, y1 = state.start
        x2, y2 = state.current
        state.roi = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def select_timestamp_region(frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    state = TimestampState()
    win = "Select Timestamp Region (Drag to select, ESC to skip, ENTER to confirm)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, mouse_callback_timestamp_select, state)

    while True:
        canvas = frame.copy()
        if state.roi:
            x1, y1, x2, y2 = state.roi
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                canvas,
                "Timestamp region selected (press ENTER to confirm, R to redo)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
        elif state.selecting and state.start and state.current:
            cv2.rectangle(canvas, state.start, state.current, (0, 165, 255), 2)
            cv2.putText(
                canvas,
                "Dragging... release to finish",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2,
            )
        else:
            cv2.putText(
                canvas,
                "Drag to select timestamp region (ESC to skip)",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyWindow(win)
            return None
        if key == ord("\r") or key == ord("\n"):
            if state.roi:
                cv2.destroyWindow(win)
                return state.roi
        if key in (ord("r"), ord("R")):
            state.roi = None

    cv2.destroyWindow(win)
    return state.roi


def extract_timestamp(roi_frame: np.ndarray) -> Optional[datetime]:
    if pytesseract is None:
        return None

    gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]
    try:
        text = pytesseract.image_to_string(thresh)
    except Exception:
        return None

    patterns = [
        r"(\d{1,2})[:/\-](\d{1,2})[:/\-](\d{2,4})\s+(\d{1,2}):(\d{2}):?(\d{2})?",
        r"(\d{2,4})[:/\-](\d{1,2})[:/\-](\d{1,2})\s+(\d{1,2}):(\d{2}):?(\d{2})?",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            groups = match.groups()
            try:
                if len(groups) >= 5:
                    year_idx = 2 if int(groups[2]) > 31 else 0
                    if year_idx == 2:
                        d, m, y, h, min_, s = int(groups[0]), int(groups[1]), int(groups[2]), int(groups[3]), int(groups[4]), int(groups[5] or 0)
                    else:
                        m, d, y, h, min_, s = int(groups[0]), int(groups[1]), int(groups[2]), int(groups[3]), int(groups[4]), int(groups[5] or 0)

                    if y < 100:
                        y += 2000
                    return datetime(y, m, d, h, min_, s)
            except (ValueError, IndexError):
                continue

    return None


def aggregate_by_time_slot(
    records: List[Dict[str, object]],
    time_window_minutes: int = 5,
) -> Dict[str, object]:
    time_slots: Dict[str, Dict[str, int]] = {}

    for record in records:
        ts = record.get("datetime_utc")
        label = str(record.get("label", ""))

        if ts is None or not isinstance(ts, str):
            continue

        try:
            dt = datetime.fromisoformat(ts)
        except (ValueError, TypeError):
            continue

        slot_start = dt.replace(minute=(dt.minute // time_window_minutes) * time_window_minutes, second=0, microsecond=0)
        slot_key = slot_start.isoformat()

        if slot_key not in time_slots:
            time_slots[slot_key] = {label: 0 for label in MANUAL_LABELS}

        if label in time_slots[slot_key]:
            time_slots[slot_key][label] += 1

    return {
        "time_window_minutes": time_window_minutes,
        "slots": time_slots,
    }


def create_opencv_tracker() -> Any:
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
        return cv2.legacy.TrackerKCF_create()
    if hasattr(cv2, "TrackerKCF_create"):
        return cv2.TrackerKCF_create()
    return None


def add_manual_track(
    frame: np.ndarray,
    label: str,
    box_xyxy: Tuple[int, int, int, int],
    record_id: int,
) -> Optional[ManualTrack]:
    tracker = create_opencv_tracker()
    if tracker is None:
        return None

    x1, y1, x2, y2 = box_xyxy
    init_ok = tracker.init(frame, (float(x1), float(y1), float(x2 - x1), float(y2 - y1)))
    if not init_ok:
        return None

    return ManualTrack(
        record_id=record_id,
        label=label,
        tracker=tracker,
        bbox_xyxy=box_xyxy,
        active=True,
    )


def update_manual_tracks(frame: np.ndarray, tracks: List[ManualTrack]) -> None:
    frame_h, frame_w = frame.shape[:2]
    for track in tracks:
        if not track.active:
            continue

        ok, bbox = track.tracker.update(frame)
        if not ok:
            track.active = False
            continue

        tx, ty, tw, th = bbox
        x1 = max(0, min(int(tx), frame_w - 1))
        y1 = max(0, min(int(ty), frame_h - 1))
        x2 = max(0, min(int(tx + tw), frame_w - 1))
        y2 = max(0, min(int(ty + th), frame_h - 1))
        if x2 <= x1 or y2 <= y1:
            track.active = False
            continue

        track.bbox_xyxy = (x1, y1, x2, y2)


def seek_back_one_second(
    cap: cv2.VideoCapture,
    fps: float,
    current_frame_index: int,
) -> Tuple[bool, Optional[np.ndarray], int]:
    step_frames = max(1, int(round(fps)) if fps > 0 else 30)
    target_index = max(1, current_frame_index - step_frames)

    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_index - 1))
    ok, frame = cap.read()
    if not ok:
        return False, None, current_frame_index

    return True, frame, target_index


def draw_manual_overlay(
    frame: np.ndarray,
    frame_index: int,
    paused: bool,
    playback_step: int,
    counts: Dict[str, int],
    state: ManualDrawState,
    frame_annotations: List[Dict[str, object]],
    active_tracks: List[ManualTrack],
) -> np.ndarray:
    canvas = frame.copy()
    total_boxed = int(sum(counts.values()))

    for ann in frame_annotations:
        x1, y1, x2, y2 = ann["bbox_xyxy"]
        label = ann["label"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            canvas,
            str(label),
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            MANUAL_TEXT_COLOR,
            2,
        )

    for track in active_tracks:
        if not track.active:
            continue
        x1, y1, x2, y2 = track.bbox_xyxy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(
            canvas,
            f"{track.label} boxed",
            (x1, min(canvas.shape[0] - 5, y2 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            MANUAL_TEXT_COLOR,
            2,
        )

    if state.dragging and state.start_point and state.current_point:
        x1, y1 = state.start_point
        x2, y2 = state.current_point
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)

    if state.pending_box is not None:
        x1, y1, x2, y2 = state.pending_box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(
            canvas,
            "Box da tao, bam 1..5 de gan nhan",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            MANUAL_TEXT_COLOR,
            2,
        )

    status = "PAUSE" if paused else "PLAY"
    cv2.putText(
        canvas,
        f"Frame {frame_index} | {status} | Speed {playback_step}x | Total boxed: {total_boxed}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        MANUAL_TEXT_COLOR,
        2,
    )

    lines = [
        "Space: play/pause | Drag chuot trai: ve box | ESC: thoat",
        "Tang giam toc do: + / - | B: tua lui 1s",
        "Nhan 1: car/taxi | 2: LGV | 3: HGV | 4: motor | 5: bus | C: bo box | Z: undo box cuoi",
    ]
    y = 52
    for text in lines:
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, MANUAL_TEXT_COLOR, 2)
        y += 24

    y = canvas.shape[0] - 120
    for label in MANUAL_LABELS:
        cv2.putText(
            canvas,
            f"{label}: {counts.get(label, 0)}",
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            MANUAL_TEXT_COLOR,
            2,
        )
        y += 22

    return canvas


def process_video_manual_labeling(
    video_path: str,
    output_dir: Path,
    show: bool,
) -> Dict[str, object]:
    if not show:
        raise RuntimeError("Che do gan nhan thu cong can cua so hien thi. Bo --hide-window de su dung")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc video: {video_path}")

    ok, current_frame = cap.read()
    if not ok:
        raise RuntimeError("Khong doc duoc frame dau tien")

    output_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = output_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_index = 1
    paused = True
    playback_step = 1

    counts: Dict[str, int] = {label: 0 for label in MANUAL_LABELS}
    saved_records: List[Dict[str, object]] = []
    annotations_by_frame: Dict[int, List[Dict[str, object]]] = {}
    active_tracks: List[ManualTrack] = []
    next_record_id = 1
    save_label_counter(output_dir, counts)

    state = ManualDrawState()
    rewind_static_mode = False
    win = "Manual Vehicle Labeling"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    callback_payload = {"state": state, "frame_shape": current_frame.shape}
    cv2.setMouseCallback(win, mouse_callback_manual, callback_payload)

    # Select timestamp region for OCR extraction
    timestamp_roi = select_timestamp_region(current_frame)
    last_read_datetime: Optional[datetime] = None

    while True:
        callback_payload["frame_shape"] = current_frame.shape
        frame_annotations = annotations_by_frame.get(frame_index, [])
        tracks_to_draw = [] if rewind_static_mode else active_tracks
        canvas = draw_manual_overlay(
            frame=current_frame,
            frame_index=frame_index,
            paused=paused,
            playback_step=playback_step,
            counts=counts,
            state=state,
            frame_annotations=frame_annotations,
            active_tracks=tracks_to_draw,
        )
        cv2.imshow(win, canvas)

        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            break

        if key in (ord(" "),):
            if not state.awaiting_label:
                paused = not paused
            continue

        if key in (ord("c"), ord("C")):
            state.pending_box = None
            state.awaiting_label = False
            continue

        if key in (ord("+"), ord("=")):
            playback_step = min(20, playback_step + 1)
            continue

        if key in (ord("-"), ord("_")):
            playback_step = max(1, playback_step - 1)
            continue

        if key in (ord("b"), ord("B")):
            seek_ok, seek_frame, seek_index = seek_back_one_second(cap, fps, frame_index)
            if seek_ok and seek_frame is not None:
                current_frame = seek_frame
                frame_index = seek_index
                # Sau khi seek, chi hien box dung toa do da gan nhan o frame do.
                active_tracks = []
                rewind_static_mode = True
            continue

        if key in (ord("z"), ord("Z")):
            if saved_records:
                last_record = saved_records.pop()
                last_label = str(last_record.get("label", ""))
                if last_label in counts and counts[last_label] > 0:
                    counts[last_label] -= 1

                undo_frame_index = int(last_record.get("frame_index", -1))
                undo_record_id = int(last_record.get("record_id", -1))
                if undo_frame_index in annotations_by_frame:
                    anns = annotations_by_frame[undo_frame_index]
                    if anns:
                        anns.pop()
                    if not anns:
                        annotations_by_frame.pop(undo_frame_index, None)

                active_tracks = [track for track in active_tracks if track.record_id != undo_record_id]

                crop_path = last_record.get("crop_path")
                if crop_path:
                    try:
                        Path(str(crop_path)).unlink(missing_ok=True)
                    except Exception:
                        pass

                save_label_counter(output_dir, counts)
            continue

        if state.awaiting_label and state.pending_box is not None and key in MANUAL_KEY_TO_LABEL:
            label = MANUAL_KEY_TO_LABEL[key]
            x1, y1, x2, y2 = state.pending_box
            crop = current_frame[y1:y2, x1:x2]
            if crop.size > 0:
                label_dir = labels_dir / label_to_dir_name(label)
                label_dir.mkdir(parents=True, exist_ok=True)
                record_index = counts[label] + 1
                timestamp_s = frame_index / fps if fps > 0 else 0.0
                stem = f"{label_to_dir_name(label)}_f{frame_index}_t{timestamp_s:.2f}s_{record_index:04d}"
                crop_path = label_dir / f"{stem}.jpg"
                cv2.imwrite(str(crop_path), crop)

                # Extract datetime from timestamp region if available
                datetime_utc = None
                if timestamp_roi is not None:
                    x1_ts, y1_ts, x2_ts, y2_ts = timestamp_roi
                    roi_frame = current_frame[y1_ts:y2_ts, x1_ts:x2_ts]
                    if roi_frame.size > 0:
                        extracted_dt = extract_timestamp(roi_frame)
                        if extracted_dt is not None:
                            datetime_utc = extracted_dt.isoformat()
                            last_read_datetime = extracted_dt

                record = {
                    "record_id": next_record_id,
                    "frame_index": frame_index,
                    "timestamp_s": round(timestamp_s, 3),
                    "label": label,
                    "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                    "crop_path": str(crop_path.resolve()),
                }
                if datetime_utc is not None:
                    record["datetime_utc"] = datetime_utc
                saved_records.append(record)
                annotations_by_frame.setdefault(frame_index, []).append(record)
                counts[label] += 1
                save_label_counter(output_dir, counts)

                new_track = add_manual_track(
                    frame=current_frame,
                    label=label,
                    box_xyxy=(x1, y1, x2, y2),
                    record_id=next_record_id,
                )
                if new_track is not None:
                    active_tracks.append(new_track)
                next_record_id += 1
                rewind_static_mode = False

            state.pending_box = None
            state.awaiting_label = False
            continue

        if not paused and not state.awaiting_label:
            reached_end = False
            for _ in range(playback_step):
                ok, next_frame = cap.read()
                if not ok:
                    reached_end = True
                    break
                current_frame = next_frame
                frame_index += 1
                update_manual_tracks(current_frame, active_tracks)
            if reached_end:
                break

    cap.release()
    cv2.destroyAllWindows()

    summary = {
        "mode": "manual_labeling",
        "video": str(Path(video_path).resolve()),
        "output_dir": str(output_dir.resolve()),
        "playback_speed_step": playback_step,
        "labels": MANUAL_LABELS,
        "saved_vehicle_count": len(saved_records),
        "saved_by_label": counts,
        "label_counter": build_label_counter(counts),
        "time_slot_aggregation": aggregate_by_time_slot(saved_records, time_window_minutes=5),
        "saved_records": saved_records,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def choose_fast_forward_speed() -> int:
    if tk is None:
        print("tkinter khong co san, su dung toc do mac dinh 1")
        return 1
    
    root = tk.Tk()
    root.title("Chon toc do tua nhanh")
    root.geometry("300x150")
    
    tk.Label(root, text="Chon toc do tua nhanh video:").pack(pady=10)
    
    speed_var = tk.IntVar(value=1)
    
    frame = tk.Frame(root)
    frame.pack(pady=10)
    
    tk.Radiobutton(frame, text="Toc do binh thuong (1x)", variable=speed_var, value=1).pack(anchor=tk.W)
    tk.Radiobutton(frame, text="Tua nhanh 2x", variable=speed_var, value=2).pack(anchor=tk.W)
    tk.Radiobutton(frame, text="Tua nhanh 3x", variable=speed_var, value=3).pack(anchor=tk.W)
    tk.Radiobutton(frame, text="Tua nhanh 5x", variable=speed_var, value=5).pack(anchor=tk.W)
    tk.Radiobutton(frame, text="Tua nhanh 10x", variable=speed_var, value=10).pack(anchor=tk.W)
    
    def on_ok():
        root.quit()
    
    tk.Button(root, text="OK", command=on_ok).pack(pady=10)
    
    root.mainloop()
    speed = speed_var.get()
    root.destroy()
    return speed


def choose_detection_mode() -> Tuple[str, List[str]]:
    """Chon che do detection va dieu kien dem"""
    if tk is None:
        print("tkinter khong co san, su dung polygon ROI va dem tat ca")
        return "polygon", []
    
    root = tk.Tk()
    root.title("Chon che do detection")
    root.geometry("400x300")
    
    tk.Label(root, text="Chon che do detection:").pack(pady=10)
    
    mode_var = tk.StringVar(value="polygon")
    
    mode_frame = tk.Frame(root)
    mode_frame.pack(pady=10)
    
    tk.Radiobutton(mode_frame, text="Polygon ROI (dem xe trong vung)", variable=mode_var, value="polygon").pack(anchor=tk.W)
    tk.Radiobutton(mode_frame, text="Crossing Line (dem xe di qua vach)", variable=mode_var, value="crossing_line").pack(anchor=tk.W)
    
    tk.Label(root, text="Chon dieu kien dem (co the chon nhieu):").pack(pady=10)
    
    conditions_frame = tk.Frame(root)
    conditions_frame.pack(pady=5)
    
    left_var = tk.BooleanVar()
    right_var = tk.BooleanVar()
    straight_var = tk.BooleanVar()
    
    tk.Checkbutton(conditions_frame, text="Re trai", variable=left_var).pack(anchor=tk.W)
    tk.Checkbutton(conditions_frame, text="Re phai", variable=right_var).pack(anchor=tk.W)
    tk.Checkbutton(conditions_frame, text="Di thang", variable=straight_var).pack(anchor=tk.W)
    
    def on_ok():
        root.quit()
    
    tk.Button(root, text="OK", command=on_ok).pack(pady=10)
    
    root.mainloop()
    
    mode = mode_var.get()
    conditions = []
    if left_var.get():
        conditions.append("left_turn")
    if right_var.get():
        conditions.append("right_turn")
    if straight_var.get():
        conditions.append("straight")
    
    # Neu khong chon dieu kien nao, mac dinh dem tat ca
    if not conditions:
        conditions = ["left_turn", "right_turn", "straight"]
    
    root.destroy()
    return mode, conditions


def determine_movement_direction(entry_point: Tuple[int, int], exit_point: Tuple[int, int]) -> str:
    """Xac dinh huong di chuyen dua tren diem vao va diem ra"""
    ex, ey = entry_point
    sx, sy = exit_point
    
    dx = sx - ex
    dy = sy - ey
    
    # Xac dinh huong chinh dua tren vector di chuyen
    if abs(dx) > abs(dy):
        # Di chuyen chinh theo chieu ngang
        if dx > 0:
            return "left_to_right"  # Tu trai sang phai
        else:
            return "right_to_left"  # Tu phai sang trai
    else:
        # Di chuyen chinh theo chieu doc
        if dy > 0:
            return "top_to_bottom"  # Tu tren xuong duoi
        else:
            return "bottom_to_top"  # Tu duoi len tren


def determine_turn_direction(line_start: Tuple[int, int], line_end: Tuple[int, int], 
                           entry_point: Tuple[int, int], exit_point: Tuple[int, int]) -> str:
    """Xac dinh huong re dua tren duong thang va vector di chuyen"""
    # Vector cua duong thang
    line_dx = line_end[0] - line_start[0]
    line_dy = line_end[1] - line_start[1]
    
    # Vector di chuyen
    move_dx = exit_point[0] - entry_point[0]
    move_dy = exit_point[1] - entry_point[1]
    
    # Tinh cross product de xac dinh huong re
    cross = line_dx * move_dy - line_dy * move_dx
    
    if cross > 0:
        return "left_turn"  # Re trai
    elif cross < 0:
        return "right_turn"  # Re phai
    else:
        return "straight"  # Di thang


def point_to_line_distance(point: Tuple[int, int], line_start: Tuple[int, int], line_end: Tuple[int, int]) -> float:
    """Tinh khoang cach tu diem den duong thang"""
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    
    # Cong thuc khoang cach tu diem den duong thang
    numerator = abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1)
    denominator = ((y2 - y1) ** 2 + (x2 - x1) ** 2) ** 0.5
    
    return numerator / denominator if denominator != 0 else 0


def has_crossed_line(prev_pos: Tuple[int, int], curr_pos: Tuple[int, int], 
                    line_start: Tuple[int, int], line_end: Tuple[int, int], threshold: float = 5.0) -> bool:
    """Kiem tra xem xe da di qua duong thang hay chua"""
    # Tinh khoang cach tu 2 vi tri lien tiep den duong thang
    prev_dist = point_to_line_distance(prev_pos, line_start, line_end)
    curr_dist = point_to_line_distance(curr_pos, line_start, line_end)
    
    # Neu mot trong hai diem gan duong thang va co dau hieu di qua
    if prev_dist > threshold and curr_dist <= threshold:
        return True
    return False


def point_in_polygon(point: Tuple[int, int], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def mouse_callback(event, x, y, flags, param):
    state: DrawState = param
    if event == cv2.EVENT_LBUTTONDOWN:
        state.polygon.append((x, y))


def mouse_callback_line(event, x, y, flags, param):
    state: DrawLineState = param
    if event == cv2.EVENT_LBUTTONDOWN and len(state.line) < 2:
        state.line.append((x, y))


def render_setup_frame(frame: np.ndarray, state: DrawState) -> np.ndarray:
    canvas = frame.copy()
    poly = state.polygon

    for idx, pt in enumerate(poly):
        cv2.circle(canvas, pt, 4, (0, 255, 255), -1)
        cv2.putText(
            canvas,
            str(idx + 1),
            (pt[0] + 5, pt[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

    if len(poly) >= 2:
        for i in range(len(poly) - 1):
            cv2.line(canvas, poly[i], poly[i + 1], (0, 255, 255), 2)

    if len(poly) >= 3:
        cv2.line(canvas, poly[-1], poly[0], (0, 255, 255), 1)

    instructions = [
        "Polygon ROI: left click to add points, U=undo, N=finish polygon",
        "R=reset all, ESC=cancel",
    ]
    y = 24
    for line in instructions:
        cv2.putText(
            canvas,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y += 24

    return canvas


def render_setup_line_frame(frame: np.ndarray, state: DrawLineState) -> np.ndarray:
    canvas = frame.copy()
    line = state.line

    for idx, pt in enumerate(line):
        cv2.circle(canvas, pt, 4, (0, 255, 255), -1)
        cv2.putText(
            canvas,
            str(idx + 1),
            (pt[0] + 5, pt[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

    if len(line) >= 2:
        cv2.line(canvas, line[0], line[1], (0, 255, 255), 2)

    instructions = [
        "Crossing Line: left click to set 2 points for the line",
        "U=undo, N=finish line, R=reset all, ESC=cancel",
    ]
    y = 24
    for line_text in instructions:
        cv2.putText(
            canvas,
            line_text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y += 24

    return canvas


def select_roi(frame: np.ndarray) -> np.ndarray:
    state = DrawState()
    win = "Setup ROI"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, mouse_callback, state)

    while True:
        canvas = render_setup_frame(frame, state)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyWindow(win)
            raise RuntimeError("Da huy thao tac chon ROI")

        if key in (ord("u"), ord("U")):
            if state.polygon:
                state.polygon.pop()
        elif key in (ord("r"), ord("R")):
            state.polygon.clear()
        elif key in (ord("n"), ord("N")):
            if len(state.polygon) < 3:
                print("Polygon can it nhat 3 diem")
            else:
                break

    cv2.destroyWindow(win)
    return np.array(state.polygon, dtype=np.int32)


def select_crossing_line(frame: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    state = DrawLineState()
    win = "Setup Crossing Line"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, mouse_callback_line, state)

    while True:
        canvas = render_setup_line_frame(frame, state)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyWindow(win)
            raise RuntimeError("Da huy thao tac chon crossing line")

        if key in (ord("u"), ord("U")):
            if state.line:
                state.line.pop()
        elif key in (ord("r"), ord("R")):
            state.line.clear()
        elif key in (ord("n"), ord("N")):
            if len(state.line) != 2:
                print("Crossing line can chinh xac 2 diem")
            else:
                break

    cv2.destroyWindow(win)
    return tuple(state.line[0]), tuple(state.line[1])


def ensure_model(model_name: str) -> Any:
    if YOLO is None:
        raise RuntimeError(
            "Khong the import ultralytics. Hay cai dat requirements truoc. "
            f"Chi tiet: {ULTRALYTICS_IMPORT_ERROR}"
        )
    return YOLO(model_name)


def clamp_box(x1, y1, x2, y2, width, height):
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width - 1))
    y2 = max(0, min(int(y2), height - 1))
    return x1, y1, x2, y2


def bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


def compute_sharpness(image: np.ndarray) -> float:
    if image.size == 0:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_capture_score(
    crop: np.ndarray,
    box: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int, int],
) -> Tuple[float, float, int]:
    sharpness = compute_sharpness(crop)
    x1, y1, x2, y2 = box
    area = max(0, x2 - x1) * max(0, y2 - y1)

    height, width = frame_shape[:2]
    edge_margin = 4
    touches_edge = (
        x1 <= edge_margin
        or y1 <= edge_margin
        or x2 >= width - edge_margin
        or y2 >= height - edge_margin
    )
    edge_penalty = 0.8 if touches_edge else 1.0

    score = (sharpness * 0.7) + (float(area) * 0.3)
    score *= edge_penalty
    return score, sharpness, area


def get_bottom_center(box: Tuple[int, int, int, int]) -> Tuple[int, int]:
    x1, y1, x2, y2 = box
    return int((x1 + x2) / 2), int(y2)


def export_best_capture(group: VehicleGroup, output_dir: Path) -> Dict[str, Optional[Path]]:
    vehicles_dir = output_dir / "vehicles"
    crops_dir = vehicles_dir / "crops"
    full_dir = vehicles_dir / "full_frames"
    crops_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    stem = (
        f"{group.class_name}_gid{group.group_id}_frame{group.best_frame_index}_"
        f"time{group.best_timestamp_s:.2f}s"
    )
    crop_path = crops_dir / f"{stem}_best_crop.jpg"
    full_path = full_dir / f"{stem}_best_full.jpg"

    ok_crop = group.best_crop is not None and cv2.imwrite(str(crop_path), group.best_crop)
    ok_full = group.best_full_frame is not None and cv2.imwrite(str(full_path), group.best_full_frame)

    return {
        "crop": crop_path if ok_crop else None,
        "full": full_path if ok_full else None,
    }


def find_matching_group(
    class_name: str,
    anchor: Tuple[int, int],
    box: Tuple[int, int, int, int],
    frame_index: int,
    groups: Dict[int, VehicleGroup],
    max_anchor_distance: float = 70.0,
    max_missing_frames: int = 20,
    min_iou_for_reuse: float = 0.15,
) -> Optional[int]:
    best_group_id = None
    best_match_score = -1e18

    for group_id, group in groups.items():
        if group.exported:
            continue
        if group.class_name != class_name:
            continue

        age = frame_index - group.last_seen_frame
        if age > max_missing_frames:
            continue

        dx = anchor[0] - group.last_anchor[0]
        dy = anchor[1] - group.last_anchor[1]
        dist = (dx * dx + dy * dy) ** 0.5
        iou = bbox_iou(box, group.last_box)

        if dist > max_anchor_distance and iou < min_iou_for_reuse:
            continue

        # Ưu tiên gần điểm neo, cộng điểm nếu IoU tốt
        match_score = (-dist) + (iou * 100.0) - (age * 1.0)
        if match_score > best_match_score:
            best_match_score = match_score
            best_group_id = group_id

    return best_group_id


def flush_finished_groups(
    groups: Dict[int, VehicleGroup],
    frame_index: int,
    missing_tolerance: int,
    output_dir: Path,
    class_hits: Dict[str, int],
    saved_records: List[Dict[str, object]],
    mode: str = "polygon",
    conditions: Optional[List[str]] = None,
    force: bool = False,
) -> None:
    stale_ids: List[int] = []

    for group_id, group in groups.items():
        if group.exported:
            stale_ids.append(group_id)
            continue

        # Kiem tra dieu kien hoan thanh tuy thuoc mode
        if mode == "polygon":
            if not group.entered_roi or group.best_crop is None or group.best_full_frame is None:
                stale_ids.append(group_id)
                continue
        elif mode == "crossing_line":
            if not group.crossed or group.best_crop is None or group.best_full_frame is None:
                stale_ids.append(group_id)
                continue

        if not force and frame_index - group.last_seen_frame <= missing_tolerance:
            continue

        saved_paths = export_best_capture(group, output_dir)
        if saved_paths["crop"] and saved_paths["full"]:
            class_hits[group.class_name] += 1
            record = {
                "group_id": group.group_id,
                "track_ids": sorted(list(group.track_ids)),
                "class_name": group.class_name,
                "frame_index": group.best_frame_index,
                "timestamp_s": round(group.best_timestamp_s, 3),
                "crop_path": str(saved_paths["crop"].resolve()),
                "full_frame_path": str(saved_paths["full"].resolve()),
                "bbox_xyxy": [int(v) for v in group.best_box],
                "bottom_center_xy": [int(v) for v in group.best_anchor],
                "sharpness": round(group.best_sharpness, 3),
                "bbox_area": int(group.best_area),
                "quality_score": round(group.best_score, 3),
            }
            
            # Them thong tin tuy thuoc mode
            if mode == "polygon":
                record["movement_direction"] = determine_movement_direction(group.entry_point, group.exit_point) if group.entry_point and group.exit_point else None
            elif mode == "crossing_line":
                record["crossing_direction"] = group.crossing_direction
                record["crossing_frame"] = group.crossing_frame
                record["crossing_timestamp_s"] = round(group.crossing_timestamp, 3)
            
            saved_records.append(record)

        group.exported = True
        stale_ids.append(group_id)

    for group_id in stale_ids:
        groups.pop(group_id, None)


def process_video(
    video_path: str,
    output_dir: Path,
    model_name: str,
    conf: float,
    show: bool,
    fast_forward: int = 1,
    mode: str = "polygon",
    conditions: Optional[List[str]] = None,
) -> Dict[str, object]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc video: {video_path}")

    ok, first_frame = cap.read()
    if not ok:
        raise RuntimeError("Khong doc duoc frame dau tien")

    # Chon polygon hoac crossing line tuy thuoc mode
    if mode == "polygon":
        roi_data = select_roi(first_frame)
        crossing_line = None
    elif mode == "crossing_line":
        crossing_line = select_crossing_line(first_frame)
        roi_data = None
    else:
        raise ValueError(f"Che do khong hop le: {mode}")

    model = ensure_model(model_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    saved_records: List[Dict[str, object]] = []
    class_hits: Dict[str, int] = {label: 0 for label in SUMMARY_LABELS}
    groups: Dict[int, VehicleGroup] = {}
    next_group_id = 1
    frame_index = 0
    missing_tolerance = 20

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    win = "Vehicle ROI Best Capture"
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1

        if (frame_index - 1) % fast_forward != 0:
            continue

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(TARGET_CLASSES),
            conf=conf,
            verbose=False,
        )

        annotated = frame.copy()
        
        # Ve polygon hoac crossing line
        if mode == "polygon":
            cv2.polylines(annotated, [roi_data], isClosed=True, color=(0, 255, 255), thickness=2)
        elif mode == "crossing_line":
            cv2.line(annotated, crossing_line[0], crossing_line[1], (0, 255, 255), 2)

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, cls_id, track_id in zip(boxes, cls_ids, track_ids):
                class_name = COCO_CLASS_MAP.get(cls_id)
                if not class_name:
                    continue

                x1, y1, x2, y2 = box.tolist()
                h, w = frame.shape[:2]
                ix1, iy1, ix2, iy2 = clamp_box(x1, y1, x2, y2, w, h)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue

                current_box = (ix1, iy1, ix2, iy2)
                bottom_center = get_bottom_center(current_box)
                
                # Kiem tra dieu kien tuy thuoc mode
                if mode == "polygon":
                    inside_roi = point_in_polygon(bottom_center, roi_data)
                    color = (0, 255, 0) if inside_roi else (0, 128, 255)
                    should_process = inside_roi
                elif mode == "crossing_line":
                    # Luon xu ly tat ca detections cho crossing line mode
                    color = (0, 255, 0)
                    should_process = True
                else:
                    should_process = False
                    color = (0, 128, 255)

                cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), color, 2)
                cv2.putText(
                    annotated,
                    f"{class_name} trk#{track_id}",
                    (ix1, max(15, iy1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                cv2.circle(annotated, bottom_center, 4, (0, 0, 255), -1)

                # Tim group cho tat ca detections, ca trong va ngoai ROI
                matched_group_id = find_matching_group(
                    class_name=class_name,
                    anchor=bottom_center,
                    box=current_box,
                    frame_index=frame_index,
                    groups=groups,
                )

                if mode == "polygon":
                    if not should_process:
                        # Xe ra khoi ROI, cap nhat exit_point
                        if matched_group_id is not None and groups[matched_group_id].entry_point is not None:
                            groups[matched_group_id].exit_point = bottom_center
                        continue
                elif mode == "crossing_line":
                    # Cap nhat vi tri truoc do cho viec kiem tra crossing
                    if matched_group_id is not None:
                        group = groups[matched_group_id]
                        prev_pos = group.last_anchor
                        curr_pos = bottom_center
                        
                        # Kiem tra crossing line
                        if group.last_anchor and has_crossed_line(prev_pos, curr_pos, crossing_line[0], crossing_line[1]):
                            # Xac dinh huong re
                            turn_direction = determine_turn_direction(crossing_line[0], crossing_line[1], prev_pos, curr_pos)
                            
                            # Chi dem neu thoa man dieu kien
                            if conditions and turn_direction in conditions:
                                # Tao event crossing
                                if not hasattr(group, 'crossed') or not group.crossed:
                                    group.crossed = True
                                    group.crossing_direction = turn_direction
                                    group.crossing_frame = frame_index
                                    group.crossing_timestamp = timestamp_s
                            else:
                                # Khong thoa man dieu kien, bo qua
                                continue

                crop = frame[iy1:iy2, ix1:ix2]
                if crop.size == 0:
                    continue

                timestamp_s = frame_index / fps if fps > 0 else 0.0
                score, sharpness, area = compute_capture_score(crop, current_box, frame.shape)

                # matched_group_id da duoc tim o tren

                if matched_group_id is None:
                    matched_group_id = next_group_id
                    next_group_id += 1
                    groups[matched_group_id] = VehicleGroup(
                        group_id=matched_group_id,
                        class_name=class_name,
                        first_seen_frame=frame_index,
                        last_seen_frame=frame_index,
                        entered_roi=True,
                        track_ids={int(track_id)},
                        last_anchor=bottom_center,
                        last_box=current_box,
                        entry_point=bottom_center,  # Set entry point khi vua vao ROI
                    )

                group = groups[matched_group_id]
                group.track_ids.add(int(track_id))
                group.class_name = class_name
                group.last_seen_frame = frame_index
                group.last_anchor = bottom_center
                group.last_box = current_box
                group.entered_roi = True

                # Cap nhat exit_point lien tuc khi xe con trong ROI
                group.exit_point = bottom_center

                # Dùng full frame có box/ROI của group tốt nhất
                full_snapshot = annotated.copy()
                cv2.rectangle(full_snapshot, (ix1, iy1), (ix2, iy2), (255, 255, 0), 3)
                cv2.putText(
                    full_snapshot,
                    f"BEST {class_name} gid#{group.group_id}",
                    (ix1, max(20, iy1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 0),
                    2,
                )
                cv2.circle(full_snapshot, bottom_center, 5, (255, 255, 0), -1)

                if score > group.best_score:
                    group.best_score = score
                    group.best_crop = crop.copy()
                    group.best_full_frame = full_snapshot
                    group.best_box = current_box
                    group.best_anchor = bottom_center
                    group.best_frame_index = frame_index
                    group.best_timestamp_s = timestamp_s
                    group.best_sharpness = sharpness
                    group.best_area = area

                cv2.putText(
                    annotated,
                    f"gid#{group.group_id}",
                    (ix1, min(h - 5, iy2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

        flush_finished_groups(
            groups=groups,
            frame_index=frame_index,
            missing_tolerance=missing_tolerance,
            output_dir=output_dir,
            class_hits=class_hits,
            saved_records=saved_records,
            mode=mode,
            conditions=conditions,
            force=False,
        )

        cv2.putText(
            annotated,
            f"Saved vehicles: {len(saved_records)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        y = 60
        for label in SUMMARY_LABELS:
            cv2.putText(
                annotated,
                f"{label}: {class_hits.get(label, 0)}",
                (10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
            y += 24

        cv2.putText(
            annotated,
            f"Active groups: {len(groups)}",
            (10, y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        if show:
            cv2.imshow(win, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    cap.release()

    flush_finished_groups(
        groups=groups,
        frame_index=frame_index + missing_tolerance + 1,
        missing_tolerance=missing_tolerance,
        output_dir=output_dir,
        class_hits=class_hits,
        saved_records=saved_records,
        mode=mode,
        conditions=conditions,
        force=True,
    )

    if show:
        cv2.destroyAllWindows()

    summary = {
        "mode": mode,
        "video": str(Path(video_path).resolve()),
        "roi_data": roi_data.tolist() if mode == "polygon" else [crossing_line[0], crossing_line[1]],
        "output_dir": str(output_dir.resolve()),
        "fast_forward": fast_forward,
        "conditions": conditions,
        "saved_vehicle_count": len(saved_records),
        "saved_by_detected_class": class_hits,
        "selection_strategy": {
            "anchor_point": "bottom_center_of_bbox",
            "group_nearby_tracks": True,
            "one_image_per_group": True,
            "best_frame_metric": "0.7 * sharpness + 0.3 * bbox_area with edge penalty",
            "missing_tolerance_frames": missing_tolerance,
        },
        "saved_records": saved_records,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gan nhan thu cong phuong tien: Space play/pause, ve box bang chuot, bam 1..5 de chon nhan"
    )
    parser.add_argument(
        "videos",
        nargs="*",
        help="Mot hoac nhieu duong dan video/file URI. Bo trong de mo hop thoai chon nhieu file",
    )
    parser.add_argument("--output-dir", default="output_manual_labeling", help="Thu muc luu ket qua")
    parser.add_argument("--hide-window", action="store_true", help="Khong hien thi cua so xu ly video")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cli_videos = [normalize_video_source(v) for v in args.videos]
    video_paths = [v for v in cli_videos if v]

    if not video_paths:
        chosen_videos = [normalize_video_source(v) for v in choose_video_files()]
        video_paths = [v for v in chosen_videos if v]

    if not video_paths:
        # fallback tuong thich che do chon 1 file cu
        fallback_video = normalize_video_source(choose_video_file())
        if fallback_video:
            video_paths = [fallback_video]

    if not video_paths:
        print("Chua chon video")
        return 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_counts: Dict[str, int] = {label: 0 for label in MANUAL_LABELS}
    batch_items: List[Dict[str, object]] = []

    total_videos = len(video_paths)
    for index, video_path in enumerate(video_paths, start=1):
        video_output_dir = out_dir if total_videos == 1 else out_dir / safe_video_folder_name(index, video_path)
        print(f"[{index}/{total_videos}] Dang xu ly: {video_path}")
        summary = process_video_manual_labeling(
            video_path=video_path,
            output_dir=video_output_dir,
            show=not args.hide_window,
        )

        for label in MANUAL_LABELS:
            batch_counts[label] += int(summary.get("saved_by_label", {}).get(label, 0))

        batch_items.append(
            {
                "index": index,
                "video": summary.get("video"),
                "output_dir": summary.get("output_dir"),
                "saved_vehicle_count": summary.get("saved_vehicle_count", 0),
                "saved_by_label": summary.get("saved_by_label", {}),
            }
        )
        print(
            f"[{index}/{total_videos}] Hoan tat: {summary.get('saved_vehicle_count', 0)} box -> "
            f"{video_output_dir.resolve()}"
        )

    batch_summary = {
        "mode": "manual_labeling_batch",
        "video_count": total_videos,
        "output_dir": str(out_dir.resolve()),
        "total_saved_vehicle_count": int(sum(batch_counts.values())),
        "total_saved_by_label": batch_counts,
        "items": batch_items,
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(batch_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"Da xu ly {total_videos} video, tong {batch_summary['total_saved_vehicle_count']} box vao: "
        f"{out_dir.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())