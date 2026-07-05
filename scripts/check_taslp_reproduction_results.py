from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXPECTED_MAIN = {
    ("MACRO_TREEBANK", "raw"): 0.4601,
    ("MACRO_TREEBANK", "adapted_joint"): 0.4960,
    ("MACRO_TREEBANK", "count_drift_policy"): 0.5178,
    ("MACRO_TREEBANK", "gold_tokenized_upper_bound"): 0.6678,
}

EXPECTED_OFFICIAL = {
    "raw": 44.25,
    "adapted_joint": 46.51,
    "count_drift_policy": 49.45,
    "gold_tokenized_upper_bound": 65.76,
}


def rounded(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def check_close(name: str, actual: float, expected: float, tol: float = 5e-4) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{name}: expected {expected}, got {actual}")


def print_markdown_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n## {title}")
    headers = [str(col) for col in df.columns]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        print("| " + " | ".join(str(row[col]) for col in df.columns) + " |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root

    main_path = root / "results/taslp/stanza_taslp_ablation_summary.csv"
    official_path = root / "results/taslp/official_ud_eval_stanza_with_policy.csv"
    fixed_bootstrap_path = root / "results/system/bootstrap_raw_vs_count_policy_full.csv"
    loto_bootstrap_path = root / "results/taslp/bootstrap_raw_vs_loto_policy.csv"
    loto_policy_path = root / "results/taslp/loto_count_policy_sentence_level_policy.csv"
    corr_path = root / "results/system/boundary_las_correlation_full.csv"
    hanlp_path = root / "results/taslp/hanlp_boundary_adaptive_sentence_level.csv"

    main_df = pd.read_csv(main_path)
    for (dataset, system), expected in EXPECTED_MAIN.items():
        actual = main_df.loc[(main_df["dataset"] == dataset) & (main_df["system"] == system), "span_las"].iloc[0]
        check_close(f"main {dataset}/{system}", rounded(actual), expected)

    main_table = (
        main_df[main_df["system"].isin(["raw", "adapted_joint", "count_drift_policy", "gold_tokenized_upper_bound"])]
        .pivot(index="dataset", columns="system", values="span_las")
        .loc[
            ["UD_Chinese-GSD", "UD_Chinese-GSDSimp", "UD_Chinese-PUD", "UD_Chinese-HK", "UD_Chinese-CFL", "MACRO_TREEBANK"],
            ["raw", "adapted_joint", "count_drift_policy", "gold_tokenized_upper_bound"],
        ]
        .reset_index()
    )
    for col in main_table.columns[1:]:
        main_table[col] = main_table[col].map(lambda x: f"{x:.4f}")
    print_markdown_table(main_table, "Main Span-LAS")

    official_df = pd.read_csv(official_path)
    official_macro = official_df.groupby("system")["las_f1"].mean()
    for system, expected in EXPECTED_OFFICIAL.items():
        check_close(f"official macro {system}", round(float(official_macro[system]), 2), expected, tol=0.005)

    official_table = (
        official_df[official_df["system"].isin(EXPECTED_OFFICIAL)]
        .pivot(index="dataset", columns="system", values="las_f1")
        .loc[
            ["UD_Chinese-GSD", "UD_Chinese-GSDSimp", "UD_Chinese-PUD", "UD_Chinese-HK", "UD_Chinese-CFL"],
            ["raw", "adapted_joint", "count_drift_policy", "gold_tokenized_upper_bound"],
        ]
        .reset_index()
    )
    macro_row = {"dataset": "MACRO_TREEBANK"}
    for system in ["raw", "adapted_joint", "count_drift_policy", "gold_tokenized_upper_bound"]:
        macro_row[system] = float(official_macro[system])
    official_table = pd.concat([official_table, pd.DataFrame([macro_row])], ignore_index=True)
    for col in official_table.columns[1:]:
        official_table[col] = official_table[col].map(lambda x: f"{x:.2f}")
    print_markdown_table(official_table, "Official CoNLL-2018 LAS F1")

    fixed = pd.read_csv(fixed_bootstrap_path)
    fixed_pool = fixed.loc[fixed["dataset"] == "MACRO_SENTENCE_POOL"].iloc[0]
    check_close("fixed bootstrap delta", rounded(fixed_pool["delta"], 4), 0.0678)
    check_close("fixed bootstrap ci_low", rounded(fixed_pool["ci_low"], 4), 0.0612)
    check_close("fixed bootstrap ci_high", rounded(fixed_pool["ci_high"], 4), 0.0744)

    loto = pd.read_csv(loto_bootstrap_path)
    loto_pool = loto.loc[loto["dataset"] == "MACRO_SENTENCE_POOL"].iloc[0]
    check_close("loto bootstrap delta", rounded(loto_pool["delta"], 4), 0.0666)
    check_close("loto bootstrap ci_low", rounded(loto_pool["ci_low"], 4), 0.0598)
    check_close("loto bootstrap ci_high", rounded(loto_pool["ci_high"], 4), 0.0737)

    loto_policy = pd.read_csv(loto_policy_path)
    check_close("loto macro LAS", rounded(loto_policy["loto_policy_las"].mean(), 4), 0.5160)

    corr = pd.read_csv(corr_path)
    corr_all = corr[(corr["setting"] == "joint") & (corr["dataset"] == "ALL")].iloc[0]
    check_close("joint all pearson", rounded(corr_all["pearson"], 4), 0.6827)
    check_close("joint all spearman", rounded(corr_all["spearman"], 4), 0.6979)

    hanlp = pd.read_csv(hanlp_path)
    hanlp_macro = hanlp.groupby("dataset")[["raw_span_las", "joint_hybrid_span_las", "gold_pretok_span_las"]].mean().mean()
    check_close("hanlp raw macro", rounded(hanlp_macro["raw_span_las"], 4), 0.3801)
    check_close("hanlp adapted macro", rounded(hanlp_macro["joint_hybrid_span_las"], 4), 0.2367)
    check_close("hanlp gold macro", rounded(hanlp_macro["gold_pretok_span_las"], 4), 0.3294)

    print("\nAll TASLP reproduction checks passed.")


if __name__ == "__main__":
    main()
