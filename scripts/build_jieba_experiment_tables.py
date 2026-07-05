from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def mean_rows(df: pd.DataFrame, system: str, uas_col: str, las_col: str) -> list[dict[str, object]]:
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


def choose_tokenization_aware_diagnostic(row: pd.Series, drift_threshold: float, boundary_margin: float) -> tuple[str, float, float]:
    raw_las = float(row["raw_span_las"])
    logreg_las = float(row["joint_hybrid_span_las"])
    jieba_las = float(row["jieba_span_las"])

    logreg_drift = abs(float(row["raw_token_count"]) - float(row["joint_hybrid_token_count"]))
    jieba_drift = abs(float(row["raw_token_count"]) - float(row["jieba_token_count"]))
    logreg_bf1 = float(row["joint_hybrid_boundary_f1"])
    jieba_bf1 = float(row["jieba_boundary_f1"])

    logreg_ok = logreg_drift <= drift_threshold
    jieba_ok = jieba_drift <= drift_threshold
    if logreg_ok and jieba_ok:
        if jieba_bf1 > logreg_bf1 + boundary_margin:
            return "jieba", jieba_las, float(row["jieba_span_uas"])
        return "joint", logreg_las, float(row["joint_hybrid_span_uas"])
    if logreg_ok:
        return "joint", logreg_las, float(row["joint_hybrid_span_uas"])
    if jieba_ok:
        return "jieba", jieba_las, float(row["jieba_span_uas"])
    return "raw", raw_las, float(row["raw_span_uas"])


def add_tokenization_aware_diagnostic(df: pd.DataFrame, drift_threshold: float, boundary_margin: float) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        mode, las, uas = choose_tokenization_aware_diagnostic(row, drift_threshold, boundary_margin)
        out = row.to_dict()
        out["tokenization_aware_selected_mode"] = mode
        out["tokenization_aware_span_las"] = las
        out["tokenization_aware_span_uas"] = uas
        rows.append(out)
    return pd.DataFrame(rows)


def add_guarded_tokenization_diagnostic(df: pd.DataFrame, boundary_margin: float) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        base_mode = row["selected_mode"]
        if base_mode == "raw":
            base_uas = float(row["raw_span_uas"])
            base_las = float(row["raw_span_las"])
            base_bf1 = float(row["raw_boundary_f1"])
        else:
            base_uas = float(row["joint_hybrid_span_uas"])
            base_las = float(row["joint_hybrid_span_las"])
            base_bf1 = float(row["joint_hybrid_boundary_f1"])
        use_jieba = float(row["jieba_boundary_f1"]) > base_bf1 + boundary_margin
        out = row.to_dict()
        out["guarded_tokenization_selected_mode"] = "jieba" if use_jieba else base_mode
        out["guarded_tokenization_span_uas"] = float(row["jieba_span_uas"]) if use_jieba else base_uas
        out["guarded_tokenization_span_las"] = float(row["jieba_span_las"]) if use_jieba else base_las
        rows.append(out)
    return pd.DataFrame(rows)


def add_unsupervised_count_band_policy(df: pd.DataFrame, lower: float, upper: float) -> pd.DataFrame:
    rows = []
    for dataset, group in df.groupby("dataset", sort=False):
        mean_raw_minus_logreg = float((group["raw_token_count"] - group["joint_hybrid_token_count"]).mean())
        mean_raw_minus_jieba = float((group["raw_token_count"] - group["jieba_token_count"]).mean())
        candidates: list[tuple[str, float]] = []
        if lower <= mean_raw_minus_logreg <= upper:
            candidates.append(("joint", abs(mean_raw_minus_logreg)))
        if lower <= mean_raw_minus_jieba <= upper:
            candidates.append(("jieba", abs(mean_raw_minus_jieba)))
        selected_mode = "raw" if not candidates else min(candidates, key=lambda item: item[1])[0]
        for _, row in group.iterrows():
            out = row.to_dict()
            out["three_way_count_selected_mode"] = selected_mode
            out["mean_raw_minus_logreg_tokens"] = mean_raw_minus_logreg
            out["mean_raw_minus_jieba_tokens"] = mean_raw_minus_jieba
            if selected_mode == "raw":
                out["three_way_count_span_uas"] = float(row["raw_span_uas"])
                out["three_way_count_span_las"] = float(row["raw_span_las"])
            elif selected_mode == "joint":
                out["three_way_count_span_uas"] = float(row["joint_hybrid_span_uas"])
                out["three_way_count_span_las"] = float(row["joint_hybrid_span_las"])
            else:
                out["three_way_count_span_uas"] = float(row["jieba_span_uas"])
                out["three_way_count_span_las"] = float(row["jieba_span_las"])
            rows.append(out)
    return pd.DataFrame(rows)


def oracle_best(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    cols = {
        "raw": ("raw_span_uas", "raw_span_las"),
        "joint": ("joint_hybrid_span_uas", "joint_hybrid_span_las"),
        "jieba": ("jieba_span_uas", "jieba_span_las"),
    }
    modes = []
    las_values = []
    uas_values = []
    for _, row in out.iterrows():
        mode = max(cols, key=lambda name: float(row[cols[name][1]]))
        modes.append(mode)
        uas_values.append(float(row[cols[mode][0]]))
        las_values.append(float(row[cols[mode][1]]))
    out["oracle_selected_mode"] = modes
    out["oracle_span_uas"] = uas_values
    out["oracle_span_las"] = las_values
    return out


def ensure_raw_logreg_policy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"policy_span_uas", "policy_span_las"}.issubset(out.columns):
        return out
    raw_datasets = {"UD_Chinese-CFL", "UD_Chinese-GSDSimp"}
    selected = np.where(out["dataset"].isin(raw_datasets), "raw", "joint")
    out["selected_mode"] = selected
    out["policy_span_uas"] = np.where(
        out["selected_mode"] == "raw",
        out["raw_span_uas"],
        out["joint_hybrid_span_uas"],
    )
    out["policy_span_las"] = np.where(
        out["selected_mode"] == "raw",
        out["raw_span_las"],
        out["joint_hybrid_span_las"],
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("results/taslp/bilstm_adapter_sentence_level.csv"))
    parser.add_argument("--jieba", type=Path, default=Path("results/taslp/jieba_stanza_sentence_level.csv"))
    parser.add_argument("--output-summary", type=Path, default=Path("results/taslp/jieba_stanza_experiment_summary.csv"))
    parser.add_argument("--output-sentence", type=Path, default=Path("results/taslp/jieba_stanza_sentence_level_with_policy.csv"))
    parser.add_argument("--output-policy", type=Path, default=Path("results/taslp/jieba_three_way_policy_summary.csv"))
    parser.add_argument("--drift-threshold", type=float, default=1.0)
    parser.add_argument("--count-band-lower", type=float, default=-1.0)
    parser.add_argument("--count-band-upper", type=float, default=1.3)
    parser.add_argument("--boundary-margin", type=float, default=0.02)
    args = parser.parse_args()

    base = ensure_raw_logreg_policy(pd.read_csv(args.base))
    jieba = pd.read_csv(args.jieba)
    keep = [
        "dataset",
        "index",
        "jieba_token_count",
        "raw_minus_jieba_tokens",
        "jieba_boundary_f1",
        "jieba_span_uas",
        "jieba_span_las",
    ]
    merged = base.merge(jieba[keep], on=["dataset", "index"], how="inner", validate="one_to_one")
    if len(merged) != len(base):
        raise RuntimeError(f"merged {len(merged)} rows but base has {len(base)} rows")

    policy = add_unsupervised_count_band_policy(merged, args.count_band_lower, args.count_band_upper)
    policy = add_tokenization_aware_diagnostic(policy, args.drift_threshold, args.boundary_margin)
    policy = add_guarded_tokenization_diagnostic(policy, args.boundary_margin)
    policy = oracle_best(policy)

    rows: list[dict[str, object]] = []
    rows.extend(mean_rows(policy, "raw", "raw_span_uas", "raw_span_las"))
    rows.extend(mean_rows(policy, "logreg_joint", "joint_hybrid_span_uas", "joint_hybrid_span_las"))
    rows.extend(mean_rows(policy, "jieba", "jieba_span_uas", "jieba_span_las"))
    rows.extend(mean_rows(policy, "count_drift_policy_raw_logreg", "policy_span_uas", "policy_span_las"))
    rows.extend(mean_rows(policy, "three_way_count_band_policy", "three_way_count_span_uas", "three_way_count_span_las"))
    rows.extend(mean_rows(policy, "tokenization_aware_diagnostic", "tokenization_aware_span_uas", "tokenization_aware_span_las"))
    rows.extend(mean_rows(policy, "guarded_tokenization_diagnostic", "guarded_tokenization_span_uas", "guarded_tokenization_span_las"))
    rows.extend(mean_rows(policy, "oracle_best_raw_logreg_jieba", "oracle_span_uas", "oracle_span_las"))
    if {"gold_pretok_span_uas", "gold_pretok_span_las"}.issubset(policy.columns):
        rows.extend(mean_rows(policy, "gold_tokenized_upper_bound", "gold_pretok_span_uas", "gold_pretok_span_las"))

    summary = pd.DataFrame(rows)
    macro = (
        summary.groupby("system")[["span_uas", "span_las"]]
        .mean()
        .reset_index()
        .assign(dataset="MACRO_TREEBANK", sentences=int(summary["sentences"].sum()))
    )
    summary = pd.concat([summary, macro[summary.columns]], ignore_index=True)

    policy_summary = (
        policy.groupby(["dataset", "three_way_count_selected_mode"])
        .size()
        .reset_index(name="sentences")
        .rename(columns={"three_way_count_selected_mode": "selected_mode"})
        .assign(policy="three_way_count_band")
        .sort_values(["dataset", "selected_mode"])
    )
    macro_policy = (
        policy["three_way_count_selected_mode"]
        .value_counts()
        .rename_axis("selected_mode")
        .reset_index(name="sentences")
        .assign(dataset="ALL_SENTENCES")
        .assign(policy="three_way_count_band")
    )
    policy_summary = pd.concat([policy_summary, macro_policy[policy_summary.columns]], ignore_index=True)

    guarded_summary = (
        policy.groupby(["dataset", "guarded_tokenization_selected_mode"])
        .size()
        .reset_index(name="sentences")
        .rename(columns={"guarded_tokenization_selected_mode": "selected_mode"})
        .assign(policy="guarded_tokenization_diagnostic")
        .sort_values(["dataset", "selected_mode"])
    )
    guarded_macro = (
        policy["guarded_tokenization_selected_mode"]
        .value_counts()
        .rename_axis("selected_mode")
        .reset_index(name="sentences")
        .assign(dataset="ALL_SENTENCES_GUARDED")
        .assign(policy="guarded_tokenization_diagnostic")
    )
    policy_summary = pd.concat([policy_summary, guarded_summary, guarded_macro[policy_summary.columns]], ignore_index=True)

    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_summary, index=False, encoding="utf-8-sig")
    policy.to_csv(args.output_sentence, index=False, encoding="utf-8-sig")
    policy_summary.to_csv(args.output_policy, index=False, encoding="utf-8-sig")

    print(summary.pivot(index="dataset", columns="system", values="span_las").round(4).to_string())
    print()
    print(policy_summary.to_string(index=False))
    print(f"wrote {args.output_summary}")
    print(f"wrote {args.output_sentence}")
    print(f"wrote {args.output_policy}")


if __name__ == "__main__":
    main()
