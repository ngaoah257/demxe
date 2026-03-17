---
name: traffic-video-counter
description: create or modify a simple desktop python tool that lets a user upload one traffic video, draw a polygon roi and one counting line with the mouse, then detect, track, count, and classify vehicles that cross the line inside the roi. use when the task involves vehicle counting from video, saving cropped vehicle images into per-class folders, adjusting roi/line interaction, or tuning a reusable single-video traffic analysis workflow.
---

# Traffic Video Counter

Build and maintain a lightweight desktop Python tool for single-video traffic counting with interactive ROI drawing, line-crossing counts, and per-class crop export.

## Workflow

1. Confirm the task still matches this tool pattern: **one uploaded video at a time**, manual polygon ROI, one count line, simple desktop UX.
2. Keep the main app in `scripts/traffic_counter.py`.
3. Preserve the default UX rule: **if no video path is passed, open a file picker dialog**.
4. Use `ultralytics` YOLO tracking for vehicle detection/tracking unless the user explicitly asks for a different detector.
5. Count a vehicle only once per `track_id` when its center path intersects the count line while the center is inside the ROI.
6. Save crops into output subfolders named by class.
7. Test representative behavior after edits.

## Tool contract

### Input
- One local video file per run.
- Optional CLI path argument. If omitted, open a file dialog.

### Required interaction
- Draw polygon ROI with mouse clicks.
- Press `N` to finalize ROI.
- Draw one counting line with two clicks.

### Output
- Print total counts by class.
- Write `summary.json`.
- Save cropped vehicle images under per-class folders such as `car/`, `motorbike/`, `bus/`, `truck/`, `bicycle/`.

## Implementation rules

- Keep the app desktop-simple: OpenCV window + optional Tk file picker.
- Prefer ASCII-safe CLI flags and plain Python dependencies.
- Default classes are COCO vehicle classes: bicycle, car, motorcycle, bus, truck. Present `motorcycle` as `motorbike` in outputs.
- Filter detections by ROI using the bbox center.
- Use line-segment intersection against the previous and current tracked center to decide crossing.
- Prevent double counting with a `counted_ids` set.
- Store output in a user-configurable folder, defaulting to `output_traffic_counter`.

## Files

- `scripts/traffic_counter.py`: main desktop application.
- `scripts/requirements.txt`: Python dependencies.
- `references/usage.md`: operating notes, shortcuts, and output expectations.

## Run and test

Install dependencies:

```bash
pip install -r scripts/requirements.txt
```

Run with file dialog:

```bash
python scripts/traffic_counter.py
```

Run with explicit video path:

```bash
python scripts/traffic_counter.py /path/to/video.mp4 --output-dir results
```

Minimal validation after changes:

```bash
python -m py_compile scripts/traffic_counter.py
python scripts/traffic_counter.py --help
```

## Editing guidance

- If the user wants different vehicle groups, change `COCO_CLASS_MAP` carefully and keep output folder names stable.
- If the user wants directional counts, extend the crossing logic rather than replacing ROI filtering.
- If the user wants a richer desktop UI later, keep this script as the reliable baseline implementation first.
