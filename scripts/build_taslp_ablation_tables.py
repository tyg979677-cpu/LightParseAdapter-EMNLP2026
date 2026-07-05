from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SYSTEM_COLUMNS = {
    "raw": ("raw_span_uas", "raw_span_las"),
    "adapted_gsd": ("gsd_hybrid_span_uas", "gsd_hybrid_span_las"),
    "adapted_gsdsimp": ("gsdsimp_hybrid_span_uas", "gsdsimp_hybrid_span_las"),
    "adapted_joint": ("joint_hybrid_span_uas", "joint_hybrid_span_las"),
}


def build_system_rows(df: pd.DataFrame, system: str, uas_col: str, las_col: str) -> list[dict[str, object]]:
    rows = []
    for dataset, group in df.groupby("dataset"):
        rows.append(
            {
                "dataset": dataset,
                "system": system,
                "span_uas": float(group[uas_col].mean()),
                "span_las": float(group[las_col].mean()),
                "sentences": int(len(group)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentence-level", type=Path, default=Path("results/system/raw_vs_hybrid_sentence_level_full.csv"))
    parser.add_argument("--policy", type=Path, default=Path("results/system/unsupervised_count_policy_sentence_level_full.csv"))
    parser.add_argument("--gold", type=Path, default=Path("results/taslp/stanza_gold_upper_bound_sentence_level.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/stanza_taslp_ablation_summary.csv"))
    parser.add_argument("--sentence-output", type=Path, default=Path("results/taslp/stanza_taslp_sentence_level_with_gold.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.sentence_level)
    rows: list[dict[str, object]] = []
    for system, (uas_col, las_col) in SYSTEM_COLUMNS.items():
        rows.extend(build_system_rows(df, system, uas_col, las_col))

    policy = pd.read_csv(args.policy)
    rows.extend(build_system_rows(policy, "count_drift_policy", "policy_span_uas", "policy_span_las"))

    merged = df.merge(
        policy[["dataset", "index", "policy_span_uas", "policy_span_las", "selected_mode", "mean_raw_minus_joint_tokens"]],
        on=["dataset", "index"],
        how="left",
    )
    if args.gold.exists():
        gold = pd.read_csv(args.gold)
        merged = merged.merge(
            gold[["dataset", "index", "gold_pretok_span_uas", "gold_pretok_span_las"]],
            on=["dataset", "index"],
            how="left",
        )
        rows.extend(build_system_rows(merged, "gold_tokenized_upper_bound", "gold_pretok_span_uas", "gold_pretok_span_las"))

    out = pd.DataFrame(rows)
    macro = (
        out.groupby("system")[["span_uas", "span_las"]]
        .mean()
        .reset_index()
        .assign(dataset="MACRO_TREEBANK", sentences=int(out["sentences"].sum()))
    )
    out = pd.concat([out, macro[out.columns]], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    merged.to_csv(args.sentence_output, index=False, encoding="utf-8-sig")
    print(out.pivot(index="dataset", columns="system", values="span_las").round(4).to_string())
    print(f"wrote {args.output}")
    print(f"wrote {args.sentence_output}")


if __name__ == "__main__":
    main()
