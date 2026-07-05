from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/system/raw_vs_hybrid_sentence_level_500.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/system/boundary_las_correlation.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    rows = []
    for setting in ["gsd", "gsdsimp", "joint"]:
        b_col = f"{setting}_hybrid_boundary_f1"
        las_col = f"{setting}_hybrid_span_las"
        work = df.copy()
        work["boundary_delta"] = work[b_col] - work["raw_boundary_f1"]
        work["las_delta"] = work[las_col] - work["raw_span_las"]
        for dataset, group in work.groupby("dataset"):
            rows.append(
                {
                    "setting": setting,
                    "dataset": dataset,
                    "n": len(group),
                    "mean_boundary_delta": group["boundary_delta"].mean(),
                    "mean_las_delta": group["las_delta"].mean(),
                    "pearson": group[["boundary_delta", "las_delta"]].corr(method="pearson").iloc[0, 1],
                    "spearman": group[["boundary_delta", "las_delta"]].corr(method="spearman").iloc[0, 1],
                }
            )
        rows.append(
            {
                "setting": setting,
                "dataset": "ALL",
                "n": len(work),
                "mean_boundary_delta": work["boundary_delta"].mean(),
                "mean_las_delta": work["las_delta"].mean(),
                "pearson": work[["boundary_delta", "las_delta"]].corr(method="pearson").iloc[0, 1],
                "spearman": work[["boundary_delta", "las_delta"]].corr(method="spearman").iloc[0, 1],
            }
        )
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
