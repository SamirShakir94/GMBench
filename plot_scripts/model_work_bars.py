"""Plot estimated model work from the verified plot data.

Run from any directory: python path/to/plot_scripts/model_work_bars.py
Uses the same model order, quantization colors and proxy as the work scatter.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_plots import COLORS, CONDITIONS, MODELS, SHORT, axis, style


ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "plots/data/model_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = {(r["model"], r["quantization"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 15
    values = {}
    for key, row in rows.items():
        raw = float(row["raw_work"])
        multiplier = float(row["speed_multiplier"])
        adjusted = float(row["adjusted_work"])
        assert abs(adjusted - raw * multiplier) < 1e-10
        values[key] = adjusted

    style()
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.subplots_adjust(left=0.105, right=0.98, top=0.80, bottom=0.19)
    fig.suptitle("Estimated model work per turn", x=0.105, y=0.95,
                 ha="left", fontsize=21, weight="bold")
    x, width = np.arange(len(MODELS)), 0.24
    for j, quant in enumerate(CONDITIONS):
        heights = [values[model, quant] for model in MODELS]
        bars = ax.bar(x + (j - 1) * width, heights, width,
                      color=COLORS[quant], label=quant)
        ax.bar_label(bars, labels=[f"{value:.2f}" for value in heights],
                     padding=5, fontsize=10)
    ax.set_xticks(x, SHORT)
    ax.set_xlabel("Model")
    ax.set_ylim(0, 55)
    ax.set_yticks(range(0, 51, 10))
    axis(ax, "Trillion weighted parameter-tokens per turn")
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.01))

    destination = ROOT / "plots"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(destination / f"07a_model_work_by_quantization.{extension}",
                    dpi=190, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    note = (
        "Estimated work = effective active parameters × mean total output tokens × "
        "measured relative time/token multiplier, divided by 10^12.\n"
        "Uses the full-precision calibration coefficients, rounded only in displayed labels. "
        "Factors were calibrated on Qwen 9B GGUF and transferred to other models and AWQ "
        "conditions as an exploratory assumption. This is not measured FLOPs or energy.\n"
        "Gemma 12B Q2_K averages 808 returned turns; all other conditions average 964. "
        "Missing replies do not contribute fictional zero-token generations.\n"
    )
    (destination / "data/07a_model_work_by_quantization_notes.txt").write_text(note, encoding="utf-8")
    print("Saved grouped work chart as PNG, PDF and SVG.")


if __name__ == "__main__":
    main()
