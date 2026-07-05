from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS = [-0.5, -0.75, -1.0, -1.25, -1.5, -2.0]


def paired_bootstrap(values_a, values_b, samples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    diff = b - a
    n = len(diff)
    draws = np.empty(samples, dtype=float)
    for i in range(samples):
        idx = rng.integers(0, n, size=n)
        draws[i] = float(diff[idx].mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))
    return {
        "delta": float(diff.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": float(min(p, 1.0)),
    }


def apply_threshold(group: pd.DataFrame, threshold: float) -> tuple[str, pd.Series, pd.Series, float]:
    drift = float((group["raw_token_count"] - group["joint_hybrid_token_count"]).mean())
    mode = "raw" if drift < threshold else "joint"
    las_col = "raw_span_las" if mode == "raw" else "joint_hybrid_span_las"
    uas_col = "raw_span_uas" if mode == "raw" else "joint_hybrid_span_uas"
    return mode, group[las_col], group[uas_col], drift


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/system/raw_vs_hybrid_sentence_level_full.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("results/taslp/threshold_sensitivity_summary.csv"))
    parser.add_argument("--sentence-output", type=Path, default=Path("results/taslp/threshold_sensitivity_sentence_level.csv"))
    parser.add_argument("--bootstrap-output", type=Path, default=Path("results/taslp/threshold_sensitivity_bootstrap.csv"))
    parser.add_argument("--official-input", type=Path, default=Path("results/taslp/official_ud_eval_stanza_with_policy.csv"))
    parser.add_argument("--official-output", type=Path, default=Path("results/taslp/threshold_sensitivity_official_ud_eval.csv"))
    parser.add_argument("--thresholds", nargs="*", type=float, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260520)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    groups = {dataset: group.copy() for dataset, group in df.groupby("dataset")}
    thresholds = list(dict.fromkeys(args.thresholds))

    summary_rows = []
    sentence_frames = []
    bootstrap_rows = []

    for threshold in thresholds:
        policy_las_parts = []
        threshold_sentence_frames = []

        for dataset, group in groups.items():
            mode, selected_las, selected_uas, drift = apply_threshold(group, threshold)
            raw_las = float(group["raw_span_las"].mean())
            joint_las = float(group["joint_hybrid_span_las"].mean())
            policy_las = float(selected_las.mean())
            oracle_las = max(raw_las, joint_las)
            policy_las_parts.append(selected_las)

            summary_rows.append(
                {
                    "threshold": threshold,
                    "dataset": dataset,
                    "mean_raw_minus_joint_tokens": drift,
                    "selected_mode": mode,
                    "raw_las": raw_las,
                    "joint_las": joint_las,
                    "policy_las": policy_las,
                    "oracle_las": oracle_las,
                    "delta_vs_raw": policy_las - raw_las,
                    "delta_vs_joint": policy_las - joint_las,
                    "oracle_gap": oracle_las - policy_las,
                }
            )

            out = group[["dataset", "index", "sent_id", "raw_span_las", "joint_hybrid_span_las"]].copy()
            out["threshold"] = threshold
            out["selected_mode"] = mode
            out["threshold_policy_span_las"] = selected_las.to_numpy()
            out["threshold_policy_span_uas"] = selected_uas.to_numpy()
            out["mean_raw_minus_joint_tokens"] = drift
            threshold_sentence_frames.append(out)

        threshold_sentence_df = pd.concat(threshold_sentence_frames, ignore_index=True)
        sentence_frames.append(threshold_sentence_df)

        policy_all = threshold_sentence_df["threshold_policy_span_las"]
        stats = paired_bootstrap(df["raw_span_las"], policy_all, args.samples, args.seed)
        stats.update(
            {
                "threshold": threshold,
                "dataset": "MACRO_SENTENCE_POOL",
                "n": len(df),
                "baseline_col": "raw_span_las",
                "system_col": "threshold_policy_span_las",
            }
        )
        bootstrap_rows.append(stats)

        for dataset, group in threshold_sentence_df.groupby("dataset"):
            original = df[df["dataset"] == dataset].sort_values("index")
            current = group.sort_values("index")
            stats = paired_bootstrap(original["raw_span_las"], current["threshold_policy_span_las"], args.samples, args.seed)
            stats.update(
                {
                    "threshold": threshold,
                    "dataset": dataset,
                    "n": len(group),
                    "baseline_col": "raw_span_las",
                    "system_col": "threshold_policy_span_las",
                }
            )
            bootstrap_rows.append(stats)

    summary = pd.DataFrame(summary_rows)
    macro = (
        summary.groupby("threshold", as_index=False)
        .agg(
            raw_las=("raw_las", "mean"),
            joint_las=("joint_las", "mean"),
            policy_las=("policy_las", "mean"),
            oracle_las=("oracle_las", "mean"),
            delta_vs_raw=("delta_vs_raw", "mean"),
            delta_vs_joint=("delta_vs_joint", "mean"),
            oracle_gap=("oracle_gap", "mean"),
        )
        .assign(dataset="MACRO_TREEBANK", selected_mode="mixed", mean_raw_minus_joint_tokens=np.nan)
    )
    summary = pd.concat([summary, macro[summary.columns]], ignore_index=True)

    sentence_out = pd.concat(sentence_frames, ignore_index=True)
    bootstrap = pd.DataFrame(bootstrap_rows)

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_output, index=False, encoding="utf-8-sig")
    sentence_out.to_csv(args.sentence_output, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(args.bootstrap_output, index=False, encoding="utf-8-sig")

    macro_view = summary[summary["dataset"] == "MACRO_TREEBANK"].sort_values("threshold")
    print(macro_view[["threshold", "policy_las", "delta_vs_raw", "delta_vs_joint", "oracle_gap"]].round(4).to_string(index=False))
    mode_view = summary[summary["dataset"] != "MACRO_TREEBANK"].pivot(index="dataset", columns="threshold", values="selected_mode")
    print(mode_view.to_string())
    print(f"wrote {args.summary_output}")
    print(f"wrote {args.sentence_output}")
    print(f"wrote {args.bootstrap_output}")

    if args.official_input.exists():
        official = pd.read_csv(args.official_input)
        official = official[official["system"].isin(["raw", "adapted_joint"])].copy()
        official_pivot = official.pivot(index="dataset", columns="system", values="las_f1")
        official_rows = []
        for threshold in thresholds:
            for dataset, group in groups.items():
                mode, _, _, drift = apply_threshold(group, threshold)
                system = "raw" if mode == "raw" else "adapted_joint"
                raw_las = float(official_pivot.loc[dataset, "raw"])
                joint_las = float(official_pivot.loc[dataset, "adapted_joint"])
                policy_las = raw_las if system == "raw" else joint_las
                official_rows.append(
                    {
                        "threshold": threshold,
                        "dataset": dataset,
                        "mean_raw_minus_joint_tokens": drift,
                        "selected_mode": mode,
                        "raw_las_f1": raw_las,
                        "adapted_joint_las_f1": joint_las,
                        "policy_las_f1": policy_las,
                        "delta_vs_raw_las_f1": policy_las - raw_las,
                    }
                )
        official_summary = pd.DataFrame(official_rows)
        official_macro = (
            official_summary.groupby("threshold", as_index=False)
            .agg(
                raw_las_f1=("raw_las_f1", "mean"),
                adapted_joint_las_f1=("adapted_joint_las_f1", "mean"),
                policy_las_f1=("policy_las_f1", "mean"),
                delta_vs_raw_las_f1=("delta_vs_raw_las_f1", "mean"),
            )
            .assign(dataset="MACRO_TREEBANK", selected_mode="mixed", mean_raw_minus_joint_tokens=np.nan)
        )
        official_summary = pd.concat([official_summary, official_macro[official_summary.columns]], ignore_index=True)
        official_summary.to_csv(args.official_output, index=False, encoding="utf-8-sig")
        official_macro_view = official_summary[official_summary["dataset"] == "MACRO_TREEBANK"].sort_values("threshold")
        print(official_macro_view[["threshold", "policy_las_f1", "delta_vs_raw_las_f1"]].round(2).to_string(index=False))
        print(f"wrote {args.official_output}")


if __name__ == "__main__":
    main()
