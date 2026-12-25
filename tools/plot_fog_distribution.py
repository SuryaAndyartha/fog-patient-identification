"""Generate FoG distribution figure and print dataset EDA summary.

Reads:
  - results/selection_rules/rule-imucoverage.csv
  - data/PDFEinfo.csv  (from the public Ribeiro De Souza et al. 2022 dataset)

Writes:
  - figures/fig_fog_distribution.pdf
  - figures/fig_fog_distribution.png
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent.parent
IMU_COV_CSV = REPO_ROOT / "results/selection_rules/rule-imucoverage.csv"
CLINICAL_CSV = REPO_ROOT / "data/PDFEinfo.csv"
OUT_DIR = REPO_ROOT / "figures"


def load_fog_data(path: Path):
    videos = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vid = row["video_id"]
            dur_s = float(row["durasi_video_s"])
            frame_fog = int(row["frame_fog"])
            total_frames = dur_s * 30.0
            fog_pct = min(100.0, 100.0 * frame_fog / total_frames)
            fog_sec = frame_fog / 30.0
            videos.append(
                {
                    "video_id": vid,
                    "patient_id": vid.split("_")[0],
                    "dur_s": dur_s,
                    "frame_fog": frame_fog,
                    "fog_sec": fog_sec,
                    "fog_pct": fog_pct,
                }
            )
    return videos


def load_clinical_eda(path: Path):
    ages, durations, genders = [], [], []
    with path.open("r", encoding="cp1252", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            pid = (row.get("ID") or "").strip()
            if not pid.startswith("PDFE"):
                continue
            ages.append(float(row["Age"]))
            durations.append(float(row["Disease duration (years)"]))
            genders.append(row["Gender"].strip())
    return np.array(ages), np.array(durations), genders


def print_eda(videos, ages, durations, genders):
    fog_pcts = np.array([v["fog_pct"] for v in videos])
    fog_secs = np.array([v["fog_sec"] for v in videos])
    durs = np.array([v["dur_s"] for v in videos])

    n_zero = int(np.sum(fog_pcts == 0))
    n_pos = int(np.sum(fog_pcts > 0))
    pos_pcts = fog_pcts[fog_pcts > 0]

    patients_with_fog = {v["patient_id"] for v in videos if v["fog_pct"] > 0}
    all_patients = {v["patient_id"] for v in videos}

    print("=== CLINICAL EDA (PDFEinfo.csv) ===")
    print(f"Patients: {len(ages)} (M={genders.count('M')}, F={genders.count('F')})")
    print(
        f"Age (yr): mean={ages.mean():.1f}, SD={ages.std(ddof=1):.1f}, "
        f"median={np.median(ages):.1f}, IQR=({np.percentile(ages, 25):.1f}-{np.percentile(ages, 75):.1f}), "
        f"range={ages.min():.0f}-{ages.max():.0f}"
    )
    print(
        f"Disease duration (yr): mean={durations.mean():.1f}, SD={durations.std(ddof=1):.1f}, "
        f"median={np.median(durations):.1f}, IQR=({np.percentile(durations, 25):.1f}-{np.percentile(durations, 75):.1f}), "
        f"range={durations.min():.1f}-{durations.max():.1f}"
    )

    print("\n=== VIDEO & FoG EDA (rule-imucoverage.csv, n=71) ===")
    print(f"Duration (s): median={np.median(durs):.1f}, range={durs.min():.1f}-{durs.max():.1f}")
    print(
        f"Videos with FoG: {n_pos}/{len(videos)} ({100*n_pos/len(videos):.1f}%) | "
        f"Without FoG: {n_zero}/{len(videos)} ({100*n_zero/len(videos):.1f}%)"
    )
    print(f"Patients with >=1 FoG video: {len(patients_with_fog)}/{len(all_patients)}")
    print(
        f"FoG % (all 71 videos): mean={fog_pcts.mean():.1f}%, "
        f"median={np.median(fog_pcts):.1f}%, IQR=({np.percentile(fog_pcts, 25):.1f}-{np.percentile(fog_pcts, 75):.1f}%)"
    )
    print(
        f"FoG % (42 FoG+ videos): mean={pos_pcts.mean():.1f}%, "
        f"median={np.median(pos_pcts):.1f}%, IQR=({np.percentile(pos_pcts, 25):.1f}-{np.percentile(pos_pcts, 75):.1f}%)"
    )
    print(
        f"Total FoG time: {fog_secs.sum()/60:.1f} min / {durs.sum()/60:.1f} min "
        f"({100*fog_secs.sum()/durs.sum():.2f}%)"
    )


def plot_fog_distribution(videos, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fog_pcts = np.sort(np.array([v["fog_pct"] for v in videos]))
    n_total = len(fog_pcts)
    n_zero = int(np.sum(fog_pcts == 0))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    x = np.arange(1, n_total + 1)
    ax1.bar(x, fog_pcts, width=0.82, color="#2B5B84", edgecolor="none")
    ax1.axvline(n_zero + 0.5, color="#555555", linestyle="--", linewidth=0.9)
    ax1.text(
        n_zero / 2.0,
        52,
        f"No FoG\n($n$ = {n_zero})",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#444444",
    )
    ax1.text(
        n_zero + (n_total - n_zero) * 0.42,
        82,
        f"FoG present ($n$ = {n_total - n_zero})",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#2B5B84",
    )
    ax1.set_xlim(0, n_total + 1)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Recordings sorted by FoG proportion")
    ax1.set_ylabel("FoG proportion (% of video)")
    ax1.set_title("(a) Per-recording FoG proportion", loc="left", fontweight="normal")
    ax1.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bins = np.arange(0, 101, 10)
    counts_pos, _ = np.histogram(fog_pcts[fog_pcts > 0], bins=bins)
    labels = ["0", ">0–10"] + [f"{bins[i]}–{bins[i+1]}" for i in range(1, len(bins) - 1)]
    counts = np.concatenate([[n_zero], counts_pos])
    colors = ["#B0BEC5"] + ["#2B5B84"] * len(counts_pos)

    xpos = np.arange(len(counts))
    bars = ax2.bar(xpos, counts, width=0.72, color=colors, edgecolor="none")
    for bar, c in zip(bars, counts):
        if c > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                c + 0.5,
                str(int(c)),
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#333333",
            )
    ax2.set_ylim(0, counts.max() + 4)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=7.5)
    ax2.set_xlabel("FoG proportion bin (%)")
    ax2.set_ylabel("Number of recordings")
    ax2.set_title("(b) Distribution across recordings", loc="left", fontweight="normal")
    ax2.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    pdf_path = out_dir / "fig_fog_distribution.pdf"
    png_path = out_dir / "fig_fog_distribution.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figures:\n  - {pdf_path}\n  - {png_path}")


def main():
    videos = load_fog_data(IMU_COV_CSV)
    if CLINICAL_CSV.exists():
        ages, durations, genders = load_clinical_eda(CLINICAL_CSV)
        print_eda(videos, ages, durations, genders)
    plot_fog_distribution(videos, OUT_DIR)


if __name__ == "__main__":
    main()
