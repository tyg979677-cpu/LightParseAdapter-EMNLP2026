from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/system/raw_vs_hybrid_sentence_level.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/system/unsupervised_count_policy_sentence_level.csv"))
    parser.add_argument("--threshold", type=float, default=-1.0)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    rows = []
    policy_rows = []
    for dataset, group in df.groupby("dataset"):
        mean_delta_tokens = float((group["raw_token_count"] - group["joint_hybrid_token_count"]).mean())
        mode = "raw" if mean_delta_tokens < args.threshold else "joint"
        policy_rows.append({"dataset": dataset, "mean_raw_minus_joint_tokens": mean_delta_tokens, "selected_mode": mode})
        selected_las = group["raw_span_las"] if mode == "raw" else group["joint_hybrid_span_las"]
        selected_uas = group["raw_span_uas"] if mode == "raw" else group["joint_hybrid_span_uas"]
        out = group[["dataset", "index", "sent_id", "raw_span_las", "joint_hybrid_span_las"]].copy()
        out["policy_span_las"] = selected_las.to_numpy()
        out["policy_span_uas"] = selected_uas.to_numpy()
        out["selected_mode"] = mode
        out["mean_raw_minus_joint_tokens"] = mean_delta_tokens
        rows.append(out)
    result = pd.concat(rows, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8-sig")
    policy = pd.DataFrame(policy_rows)
    policy_path = args.output.with_name(args.output.stem + "_policy.csv")
    policy.to_csv(policy_path, index=False, encoding="utf-8-sig")
    print(policy.to_string(index=False))
    print(
        result.groupby("dataset")[["raw_span_las", "joint_hybrid_span_las", "policy_span_las"]]
        .mean()
        .round(4)
        .to_string()
    )
    print(f"wrote {args.output}")
    print(f"wrote {policy_path}")


if __name__ == "__main__":
    main()
