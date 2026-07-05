from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


SYSTEMS = [
    ("raw", "Raw", "#4C566A", ""),
    ("logreg_joint", "Stanza+LogReg", "#0072B2", "////"),
    ("jieba", "Stanza+Jieba", "#CC79A7", "\\\\\\\\"),
    ("count_drift_policy_raw_logreg", "2-way Route", "#009E73", "xx"),
    ("three_way_count_band_policy", "3-way Route", "#D55E00", ".."),
    ("gold_tokenized_upper_bound", "Gold", "#E69F00", "...."),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("results/taslp/jieba_stanza_experiment_summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("../paper/figures/main_stanza_span_las.png"))
    args = parser.parse_args()

    df = pd.read_csv(args.summary)
    df = df[df["dataset"] != "MACRO_TREEBANK"].copy()
    order = ["UD_Chinese-CFL", "UD_Chinese-GSD", "UD_Chinese-GSDSimp", "UD_Chinese-HK", "UD_Chinese-PUD"]
    labels = ["CFL", "GSD", "GSDSimp", "HK", "PUD"]
    pivot = df.pivot(index="dataset", columns="system", values="span_las").loc[order]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    width = 0.13
    x = range(len(order))
    offsets = [(-2.5 + i) * width for i in range(len(SYSTEMS))]
    for offset, (system, label, color, hatch) in zip(offsets, SYSTEMS):
        ax.bar(
            [pos + offset for pos in x],
            pivot[system],
            width=width,
            label=label,
            color=color,
            edgecolor="#202020",
            linewidth=0.35,
            hatch=hatch,
        )

    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("Span-LAS")
    ax.set_title("Parser-tokenizer-treebank compatibility routing")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.24), frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
