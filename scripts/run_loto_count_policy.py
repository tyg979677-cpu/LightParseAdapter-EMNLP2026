from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def score_group(group: pd.DataFrame, threshold: float) -> float:
    drift = float((group["raw_token_count"] - group["joint_hybrid_token_count"]).mean())
    mode = "raw" if drift < threshold else "joint"
    col = "raw_span_las" if mode == "raw" else "joint_hybrid_span_las"
    return float(group[col].mean())


def choose_threshold(training_groups: dict[str, pd.DataFrame], candidates: list[float]) -> float:
    scored = []
    for threshold in candidates:
        macro = sum(score_group(group, threshold) for group in training_groups.values()) / len(training_groups)
        scored.append({"threshold": threshold, "training_macro_las": macro})
    scored_df = pd.DataFrame(scored).sort_values(["training_macro_las", "threshold"], ascending=[False, True])
    return float(scored_df.iloc[0]["threshold"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/system/raw_vs_hybrid_sentence_level_full.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/loto_count_policy_sentence_level.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    groups = {dataset: group.copy() for dataset, group in df.groupby("dataset")}
    candidates = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25]

    rows = []
    policy_rows = []
    for heldout, group in groups.items():
        train_groups = {name: train_group for name, train_group in groups.items() if name != heldout}
        threshold = choose_threshold(train_groups, candidates)
        drift = float((group["raw_token_count"] - group["joint_hybrid_token_count"]).mean())
        mode = "raw" if drift < threshold else "joint"
        selected_las = group["raw_span_las"] if mode == "raw" else group["joint_hybrid_span_las"]
        selected_uas = group["raw_span_uas"] if mode == "raw" else group["joint_hybrid_span_uas"]
        out = group[["dataset", "index", "sent_id", "raw_span_las", "joint_hybrid_span_las"]].copy()
        out["loto_policy_span_las"] = selected_las.to_numpy()
        out["loto_policy_span_uas"] = selected_uas.to_numpy()
        out["loto_threshold"] = threshold
        out["loto_selected_mode"] = mode
        out["mean_raw_minus_joint_tokens"] = drift
        rows.append(out)
        policy_rows.append(
            {
                "heldout_dataset": heldout,
                "threshold_chosen_on_other_treebanks": threshold,
                "heldout_mean_raw_minus_joint_tokens": drift,
                "selected_mode": mode,
                "raw_las": float(group["raw_span_las"].mean()),
                "joint_las": float(group["joint_hybrid_span_las"].mean()),
                "loto_policy_las": float(selected_las.mean()),
            }
        )

    out_df = pd.concat(rows, ignore_index=True)
    policy_df = pd.DataFrame(policy_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    policy_path = args.output.with_name(args.output.stem + "_policy.csv")
    policy_df.to_csv(policy_path, index=False, encoding="utf-8-sig")
    print(policy_df.round(4).to_string(index=False))
    print(out_df.groupby("dataset")[["raw_span_las", "joint_hybrid_span_las", "loto_policy_span_las"]].mean().round(4).to_string())
    print(f"macro raw={policy_df['raw_las'].mean():.4f} loto={policy_df['loto_policy_las'].mean():.4f}")
    print(f"wrote {args.output}")
    print(f"wrote {policy_path}")


if __name__ == "__main__":
    main()
