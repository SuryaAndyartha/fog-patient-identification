# Patient Bounding-Box Annotation Tools

Because the turning-in-place dataset does not provide patient bounding boxes, patient identity was annotated in two steps using the shank IMU strap and the turning-in-place task as visual cues:

1. **Initial sparse labels (`tools/annotate_initial.py`):** 8 evenly spaced frames per video (584 frames total), stored in `labels/initial_8frames.csv`.
2. **Dense reviewed labels (`tools/annotate_dense.py`):** extended to every second frame across all 73 videos (131,580 frames total), stored one CSV per video in `labels/dense_2stride/`.

A general-purpose version of the dense labeling tool is maintained at [dense-person-labeler](https://github.com/SuryaAndyartha/dense-person-labeler). The copy here is kept as used to produce the labels in this study.

## Prerequisites

```bash
pip install opencv-python numpy pillow
```

`annotate_dense.py` also requires Tkinter (`python3 -c "import tkinter"`). Place the downloaded dataset videos under `data/videos/` (and YOLOX-m `.npz` detection caches under `data/npz/` for semi-automatic propagation).

## Usage

### 1. Initial 8-frame labeling

```bash
python3 tools/annotate_initial.py \
  --videos data/videos \
  --out labels/initial_8frames.csv
```

### 2. Semi-automatic dense labeling (every 2nd frame)

```bash
python3 tools/annotate_dense.py \
  --videos data/videos \
  --npz data/npz \
  --labels labels/initial_8frames.csv \
  --out labels/dense_2stride
```

Key controls in `annotate_dense.py`:
- **Left click:** select a candidate detection box (click again to cycle overlapping boxes).
- **Click and drag:** draw a manual bounding box.
- **Space:** play/pause auto-propagation (stops automatically when IoU < 0.5 or when an initial 8-frame anchor disagrees).
- **Left / Right arrows (or A / D):** step backward or forward; correcting a drifted box recomputes subsequent automatic labels without overwriting manual or anchor labels.
- **N:** mark patient as absent; **S:** save; **PgUp / PgDn:** switch video.

## Output Schema (`labels/dense_2stride/<video_id>.csv`)

| Column | Description |
|---|---|
| `video_id` | Public recording ID (`PDFE01_1` ... `PDFE35_3`) |
| `frame_idx` | 0-based video frame index (0, 2, 4, ...) |
| `t_sec` | Timestamp in seconds (`frame_idx / fps`) |
| `status` | Patient visibility (`terlihat` = visible, `tidak_ada` = absent) |
| `x1, y1, x2, y2` | Patient bounding box in original video pixels |
| `sumber` | Label origin (`otomatis` = accepted YOLOX-m box, `manual` = manual correction, `label_awal` = initial 8-frame anchor) |

Across the 131,580 labeled frames, 96.0% were reviewer-accepted YOLOX-m boxes and 4.0% were manual corrections or initial anchors.
