from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def paired_bootstrap(values_a, values_b, samples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    diff = b - a
    draws = np.empty(samples, dtype=float)
    n = len(diff)
    for idx in range(samples):
        sample = rng.integers(0, n, size=n)
        draws[idx] = float(diff[sample].mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))
    return {"delta": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(p, 1.0))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/taslp/bilstm_adapter_sentence_level.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("results/taslp/bilstm_policy_sensitivity_summary.csv"))
    parser.add_argument("--bootstrap-output", type=Path, default=Path("results/taslp/bilstm_policy_sensitivity_bootstrap.csv"))
    parser.add_argument("--thresholds", nargs="*", type=float, default=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260520)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    rows = []
    bootstrap_rows = []
    for threshold in args.thresholds:
        frames = []
        for dataset, group in df.groupby("dataset"):
            drift = float((group["raw_token_count"] - group["bilstm_token_count"]).mean())
            mode = "raw" if drift < threshold else "bilstm"
            selected = group["raw_span_las"] if mode == "raw" else group["bilstm_span_las"]
            out = group[["dataset", "sent_id", "raw_span_las", "bilstm_span_las"]].copy()
            out["threshold"] = threshold
            out["selected_mode"] = mode
            out["selected_las"] = selected.to_numpy()
            frames.append(out)
            rows.append(
                {
                    "threshold": threshold,
                    "dataset": dataset,
                    "mean_raw_minus_bilstm_tokens": drift,
                    "selected_mode": mode,
                    "raw_las": float(group["raw_span_las"].mean()),
                    "bilstm_las": float(group["bilstm_span_las"].mean()),
                    "policy_las": float(selected.mean()),
                    "delta_vs_raw": float(selected.mean() - group["raw_span_las"].mean()),
                    "delta_vs_bilstm": float(selected.mean() - group["bilstm_span_las"].mean()),
                }
            )
        current = pd.concat(frames, ignore_index=True)
        stats = paired_bootstrap(df["raw_span_las"], current["selected_las"], args.samples, args.seed)
        stats.update({"threshold": threshold, "dataset": "MACRO_SENTENCE_POOL", "n": len(current)})
        bootstrap_rows.append(stats)

    summary = pd.DataFrame(rows)
    macro = (
        summary.groupby("threshold", as_index=False)
        .agg(
            raw_las=("raw_las", "mean"),
            bilstm_las=("bilstm_las", "mean"),
            policy_las=("policy_las", "mean"),
            delta_vs_raw=("delta_vs_raw", "mean"),
            delta_vs_bilstm=("delta_vs_bilstm", "mean"),
        )
        .assign(dataset="MACRO_TREEBANK", selected_mode="mixed", mean_raw_minus_bilstm_tokens=np.nan)
    )
    summary = pd.concat([summary, macro[summary.columns]], ignore_index=True)
    bootstrap = pd.DataFrame(bootstrap_rows)

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_output, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(args.bootstrap_output, index=False, encoding="utf-8-sig")
    print(summary[summary["dataset"] == "MACRO_TREEBANK"].round(4).to_string(index=False))
    print(bootstrap.round(4).to_string(index=False))
    print(f"wrote {args.summary_output}")
    print(f"wrote {args.bootstrap_output}")


if __name__ == "__main__":
    main()
