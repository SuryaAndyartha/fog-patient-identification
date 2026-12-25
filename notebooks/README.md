# Experiment Notebooks

This directory contains the Kaggle/Colab notebooks used to run the three-stage evaluation pipeline.

- **Top-level notebooks (`notebooks/*.ipynb`):** clean source versions with English section headings and cleared cell outputs.
- **Executed archive (`notebooks/executed_id/*.ipynb`):** original executed Indonesian notebooks retaining printed summary tables and logs from Kaggle runs, with all embedded image outputs removed for privacy.

## Index

| Notebook | Stage | Main Outputs in `results/` |
|---|---|---|
| `01a_detectors_batch1.ipynb` | Person detector screening (batch 1, stride 2) | `results/detectors/2stride/` |
| `01b_detectors_batch2.ipynb` | Person detector screening (batch 2, stride 2) | `results/detectors/2stride/` |
| `01c_detectors_1stride.ipynb` | Full 30 fps detection for YOLOv10-x and YOLOX-m | `results/detectors/1stride/` |
| `01d_pose_2stride.ipynb` | Auxiliary pose estimator screening (stride 2) | `results/pose/pose-summary.csv` |
| `01e_pose_1stride.ipynb` | Full 30 fps RTMPose-x on YOLOv10-x | `results/pose/pose-summary-1stride.csv` |
| `02a_trackers_motion.ipynb` | Motion-based trackers (SORT, ByteTrack, OC-SORT, IoU + AFLink/GSI) | `results/trackers/` |
| `02b_trackers_motion_explore.ipynb` | Exploratory motion-based tracker variants | `results/trackers/` |
| `02c_trackers_hit_cbiou.ipynb` | C-BIoU and HIT trackers | `results/trackers/` |
| `02d_trackers_appearance.ipynb` | Appearance-based trackers (DeepSORT, StrongSORT, BoT-SORT, Deep OC-SORT) | `results/trackers/` |
| `02e_trackers_viou.ipynb` | V-IoU tracker variants and score-threshold gap check | `results/trackers/VIoU-gap-analysis.csv` |
| `02f_trackers_summary.ipynb` | Combined 19-tracker evaluation, bootstrap CIs, and paired tests | `results/trackers/tracker-all-summary.csv` |
| `03a_selection_rules_box.ipynb` | Box-based rules (R0, R1, R2, R4pos, R4imu), IoU & FoG checks | `results/selection_rules/` |
| `03b_selection_rules_keypoint.ipynb` | Keypoint-based rule comparison | `results/selection_rules_keypoint/` |
