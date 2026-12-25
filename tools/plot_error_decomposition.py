"""Generate error decomposition figure (Et and Es) for track-level rules R0, R1, and R2.

Reads:
  - results/selection_rules/rule-summary.csv
  - results/selection_rules/rule-imucoverage.csv
  - results/trackers/eachvideo-evaluation.csv

Writes:
  - figures/fig_error_decomposition.pdf
  - figures/fig_error_decomposition.png
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parent.parent
RULE_SUM_CSV = REPO_ROOT / "results/selection_rules/rule-summary.csv"
IMU_COV_CSV = REPO_ROOT / "results/selection_rules/rule-imucoverage.csv"
EACH_VID_CSV = REPO_ROOT / "results/trackers/eachvideo-evaluation.csv"
OUT_DIR = REPO_ROOT / "figures"

CONFIGS = [
    ("yolov10x", "ocsort+aflink_gsi", "(a) YOLOv10-x + OC-SORT + AFLink/GSI"),
    ("yolox_m_humanart", "botsort", "(b) YOLOX-m + BoT-SORT"),
]
RULES = [
    ("R0", "R0\nPosition"),
    ("R1", "R1\nBox motion"),
    ("R2", "R2\nBox + IMU"),
]


def load_imu_videos(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return {row["video_id"].strip() for row in csv.DictReader(f)}


def load_oracle_71(path: Path, imu_videos: set[str]) -> dict[tuple[str, str], float]:
    totals: dict[tuple[str, str], list[float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vid = row["video_id"].strip()
            if vid not in imu_videos or not row["oracle_tp"].strip():
                continue
            key = (row["detektor"].strip(), row["pelacak"].strip())
            if key not in totals:
                totals[key] = [0.0, 0.0]
            totals[key][0] += float(row["oracle_tp"])
            totals[key][1] += float(row["n_vis"])
    return {k: 100.0 * v[0] / v[1] for k, v in totals.items() if v[1] > 0}


def load_rule_acc_71(path: Path) -> dict[tuple[str, str, str], float]:
    acc: dict[tuple[str, str, str], float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["himpunan"].strip() != "imu":
                continue
            key = (
                row["detektor"].strip(),
                row["pelacak"].strip(),
                row["aturan"].strip(),
            )
            acc[key] = 100.0 * float(row["akurasi"])
    return acc


def plot_decomposition(oracles, rule_acc, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    color_et = "#2B5B84"
    color_es = "#C85A17"

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    x = np.arange(len(RULES))
    bar_w = 0.52

    print("=== ERROR DECOMPOSITION (71 IMU-ANNOTATED VIDEOS) ===")
    for ax, (det, trk, title) in zip(axes, CONFIGS):
        ao = oracles[(det, trk)]
        et = 100.0 - ao
        ets, ess, ars = [], [], []
        print(f"\n{title} | Oracle Ao = {ao:.2f}% (Et = {et:.2f} pp)")
        for rcode, _ in RULES:
            ar = rule_acc[(det, trk, rcode)]
            es = max(0.0, ao - ar)
            ets.append(et)
            ess.append(es)
            ars.append(ar)
            print(f"  {rcode}: Ar = {ar:.2f}%, Et = {et:.2f} pp, Es = {es:.2f} pp, Total = {et + es:.2f} pp")

        ets = np.array(ets)
        ess = np.array(ess)
        totals = ets + ess

        ax.bar(x, ets, width=bar_w, color=color_et, label="Tracking error ($E_t$)")
        ax.bar(
            x,
            ess,
            bottom=ets,
            width=bar_w,
            color=color_es,
            label="Selection error ($E_s$)",
        )

        for xi, et_v, es_v, tot_v, ar_v in zip(x, ets, ess, totals, ars):
            if et_v >= 2.2:
                ax.text(
                    xi,
                    et_v / 2.0,
                    f"{et_v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white",
                    fontweight="bold",
                )
            if es_v >= 2.2:
                ax.text(
                    xi,
                    et_v + es_v / 2.0,
                    f"{es_v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white",
                    fontweight="bold",
                )

            if et_v < 2.2 and es_v < 2.2:
                top_label = f"$A_r$ = {ar_v:.2f}%\n($E_t$ {et_v:.2f}, $E_s$ {es_v:.2f})"
            elif et_v < 2.2:
                top_label = f"$A_r$ = {ar_v:.2f}%\n($E_t$ {et_v:.2f})"
            else:
                top_label = f"$A_r$ = {ar_v:.2f}%"

            ax.text(
                xi,
                tot_v + 0.65,
                top_label,
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#222222",
                linespacing=1.15,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in RULES])
        ax.set_title(title, loc="left", fontweight="normal", pad=8)
        ax.set_ylim(0, 27.5)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.6, color="#CCCCCC")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Identification error (pp)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        fontsize=8.8,
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1], w_pad=1.4)
    pdf_path = out_dir / "fig_error_decomposition.pdf"
    png_path = out_dir / "fig_error_decomposition.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figures:\n  - {pdf_path}\n  - {png_path}")


def main():
    imu_videos = load_imu_videos(IMU_COV_CSV)
    oracles = load_oracle_71(EACH_VID_CSV, imu_videos)
    rule_acc = load_rule_acc_71(RULE_SUM_CSV)
    plot_decomposition(oracles, rule_acc, OUT_DIR)


if __name__ == "__main__":
    main()
