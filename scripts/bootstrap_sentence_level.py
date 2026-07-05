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
    n = len(diff)
    observed = float(diff.mean())
    draws = []
    for _ in range(samples):
        idx = rng.integers(0, n, size=n)
        draws.append(float(diff[idx].mean()))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min(np.mean(np.asarray(draws) <= 0), np.mean(np.asarray(draws) >= 0))
    return {"delta": observed, "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(p, 1.0))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/system/raw_vs_hybrid_sentence_level.csv"))
    parser.add_argument("--baseline-col", default="raw_span_las")
    parser.add_argument("--system-col", default="joint_hybrid_span_las")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--output", type=Path, default=Path("results/system/bootstrap_raw_vs_joint.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    rows = []
    for dataset, group in df.groupby("dataset"):
        stats = paired_bootstrap(group[args.baseline_col], group[args.system_col], args.samples, args.seed)
        stats["dataset"] = dataset
        stats["n"] = len(group)
        stats["baseline_col"] = args.baseline_col
        stats["system_col"] = args.system_col
        rows.append(stats)
    stats = paired_bootstrap(df[args.baseline_col], df[args.system_col], args.samples, args.seed)
    stats["dataset"] = "MACRO_SENTENCE_POOL"
    stats["n"] = len(df)
    stats["baseline_col"] = args.baseline_col
    stats["system_col"] = args.system_col
    rows.append(stats)
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(out[["dataset", "n", "delta", "ci_low", "ci_high", "p_value"]].to_string(index=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
