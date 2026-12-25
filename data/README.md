# Dataset Setup

Raw clinical recordings, IMU files, and participant metadata are not distributed in this repository.

## Source

Download the public turning-in-place dataset from Ribeiro De Souza et al. (2022):

- Paper: *Frontiers in Neuroscience* 16, 832463 (2022), `doi:10.3389/fnins.2022.832463`
- Contents: 73 videos (`PDFE01_1.mp4` to `PDFE35_3.mp4`, 1280 x 720 px, 30 fps), shank IMU recordings and clinical FoG labels at 128 Hz for 71 videos (`PDFE10_3` and `PDFE30_3` lack IMU files), and participant metadata (`PDFEinfo.csv`).

## Expected Local Layout

If you wish to re-run detection, annotation, or clinical EDA scripts locally, place the downloaded files under `data/` (all contents of `data/` except this README are gitignored):

```text
data/
├── README.md
├── PDFEinfo.csv
├── videos/
│   ├── PDFE01_1.mp4
│   └── ... (73 files)
├── IMU/
│   ├── SUB01_1.txt
│   └── ... (71 recordings)
└── npz/                  # Optional: Stage 1 detection caches for annotate_dense.py
    ├── PDFE01_1.npz
    └── ... (73 files)
```
