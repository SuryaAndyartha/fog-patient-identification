# Patient Identification in Clinical Freezing of Gait Videos

Code, bounding-box annotations, evaluation tables, and figure scripts for the **patient identification component** (person detection, multi-object tracking, and patient track selection) of the manuscript *"Patient Identification and Lower-Limb Occlusion as Sources of Pose Error in Video-Based Freezing of Gait Detection."* The lower-limb occlusion analysis is maintained separately.

## Overview

Clinical turning-in-place recordings of patients with Parkinson's disease typically include an examiner standing nearby for safety. Before pose estimation and freezing of gait (FoG) classification, a video pipeline must detect all persons, link detections over time, and select the patient's track.

This repository evaluates that three-stage pipeline on the 73-video (35-patient) turning-in-place dataset of Ribeiro De Souza et al. (2022):

- **Person detection:** preliminary screening of 8 detectors (stride 2) and full-frame-rate (30 fps) comparison of YOLOv10-x and YOLOX-m HumanArt.
- **Multi-object tracking:** screening of 19 tracker configurations plus a per-frame no-tracker baseline across both detectors, decomposing errors into tracking error ($E_t$) and selection error ($E_s$).
- **Patient selection rules:** comparison of track-level rules (R0 position, R1 box motion, R2 box + IMU) and 1 s segment-level Viterbi rules (R4pos, R4imu) across the 71 IMU-annotated videos, including IoU threshold sensitivity (0.3, 0.5, 0.7) and FoG-state stratification.

## Privacy and Access

This repository is the **public release** prepared for review and reproducibility. To protect patient privacy and avoid redistributing third-party clinical media:

- Raw patient videos, raw IMU files, and clinical metadata (`PDFEinfo.csv`) are **not** included. See [`data/README.md`](data/README.md) to obtain the public dataset directly from the original authors.
- All embedded image outputs have been stripped from the archived notebooks, and no patient frames or visual previews are stored here.
- Only numerical bounding-box coordinates (`labels/`), aggregate and per-video evaluation CSVs (`results/`), and publication charts (`figures/`) are included.

If you are an instructor, reviewer, or collaborator and require access to the **private working repository** (which retains visual inspection outputs and full exploratory archives), please contact the corresponding author at `6025251062@student.its.ac.id`.

## Repository Structure

```text
.
├── data/
│   └── README.md                    # Instructions to download the public dataset
├── labels/
│   ├── initial_8frames.csv          # Initial manual labels (8 frames/video, 584 frames)
│   └── dense_2stride/               # Semi-automatic reviewed labels (every 2nd frame, 131,580 frames)
├── notebooks/
│   ├── README.md                    # Stage-by-stage notebook index
│   ├── 01a_detectors_batch1.ipynb   # Clean notebooks (English headings, outputs cleared)
│   ├── ...
│   ├── 03b_selection_rules_keypoint.ipynb
│   └── executed_id/                 # Original executed Kaggle notebooks (Indonesian, text outputs kept, images removed)
├── results/
│   ├── detectors/                   # 8-detector screening (2-stride) and selected 1-stride runs
│   ├── pose/                        # Auxiliary pose-estimator screening summaries
│   ├── trackers/                    # 19-tracker screening, per-video metrics, V-IoU gap diagnosis
│   ├── selection_rules/             # Box-based rule accuracy, 95% CIs, paired tests, IMU diagnostics
│   └── selection_rules_keypoint/    # Keypoint-based rule comparison summaries
├── figures/
│   ├── fig_fog_distribution.{pdf,png}
│   └── fig_error_decomposition.{pdf,png}
├── tools/
│   ├── annotate_initial.py          # Manual 8-frame annotation tool
│   ├── annotate_dense.py            # Semi-automatic dense annotation tool
│   ├── README_annotation.md         # Annotation protocol and tool usage
│   ├── plot_fog_distribution.py     # Reproduces the FoG distribution figure and EDA summary
│   └── plot_error_decomposition.py  # Reproduces the Et/Es error decomposition figure
├── requirements.txt
└── .gitignore
```

## Reproducing Figures

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Generate the error decomposition figure directly from the included CSVs:

```bash
python3 tools/plot_error_decomposition.py
```

Generate the FoG distribution figure (place `PDFEinfo.csv` in `data/` if you also want the clinical demographic printout):

```bash
python3 tools/plot_fog_distribution.py
```

## Related Tool

A general-purpose, cross-platform version of `tools/annotate_dense.py` for labeling a single target person in any video dataset is maintained separately at [dense-person-labeler](https://github.com/SuryaAndyartha/dense-person-labeler).

## Dataset Citation

If you use the underlying clinical dataset or these patient bounding-box annotations, please cite the original dataset paper:

> Ribeiro De Souza C, Miao R, Ávila De Oliveira J, Cristina De Lima-Pardini A, Fragoso De Campos D, Silva-Batista C, Teixeira L, Shokur S, Mohamed B and Coelho D B 2022 A public data set of videos, inertial measurement unit, and clinical scales of freezing of gait in individuals with Parkinson's disease during a turning-in-place task *Front. Neurosci.* **16** 832463 doi:10.3389/fnins.2022.832463
