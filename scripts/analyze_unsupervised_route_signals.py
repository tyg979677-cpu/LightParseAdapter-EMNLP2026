from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = [
    "UD_Chinese-CFL",
    "UD_Chinese-GSD",
    "UD_Chinese-GSDSimp",
    "UD_Chinese-HK",
    "UD_Chinese-PUD",
]


def parse_conllu(path: Path) -> dict[str, dict[str, object]]:
    sentences: dict[str, dict[str, object]] = {}
    sent_id: str | None = None
    text = ""
    tokens: list[str] = []

    def flush() -> None:
        nonlocal sent_id, text, tokens
        if sent_id is not None:
            sentences[sent_id] = {"text": text, "tokens": tokens}
        sent_id = None
        text = ""
        tokens = []

    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                flush()
                continue
            if line.startswith("# sent_id = "):
                sent_id = line.split("=", 1)[1].strip()
            elif line.startswith("# text = "):
                text = line.split("=", 1)[1].strip()
            elif line.startswith("#"):
                continue
            else:
                parts = line.split("\t")
                if not parts or "-" in parts[0] or "." in parts[0]:
                    continue
                tokens.append(parts[1])
    flush()
    return sentences


def token_spans(tokens: list[str]) -> list[tuple[int, int]]:
    spans = []
    cursor = 0
    for token in tokens:
        start = cursor
        cursor += len(token)
        spans.append((start, cursor))
    return spans


def boundary_positions(tokens: list[str]) -> set[int]:
    positions = set()
    cursor = 0
    for token in tokens[:-1]:
        cursor += len(token)
        positions.add(cursor)
    return positions


def f1(set_a: set[object], set_b: set[object]) -> float:
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    overlap = len(set_a & set_b)
    precision = overlap / len(set_a)
    recall = overlap / len(set_b)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def jaccard_distance(set_a: set[object], set_b: set[object]) -> float:
    union = set_a | set_b
    if not union:
        return 0.0
    return 1.0 - (len(set_a & set_b) / len(union))


def token_length_stats(tokens: list[str]) -> tuple[float, float]:
    lengths = np.asarray([len(token) for token in tokens], dtype=float)
    if len(lengths) == 0:
        return 0.0, 0.0
    return float(lengths.mean()), float(lengths.var())


def safe_corr(frame: pd.DataFrame, x: str, y: str, method: str) -> float:
    values = frame[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(values) < 2 or values[x].nunique() < 2 or values[y].nunique() < 2:
        return float("nan")
    return float(values[x].corr(values[y], method=method))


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, default=Path("results/taslp/official_ud_eval_files"))
    parser.add_argument("--sentence-results", type=Path, default=Path("results/taslp/stanza_taslp_sentence_level_with_gold.csv"))
    parser.add_argument("--sentence-output", type=Path, default=Path("results/taslp/unsupervised_route_signals_sentence_level.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("results/taslp/unsupervised_route_signals_summary.csv"))
    parser.add_argument("--correlation-output", type=Path, default=Path("results/taslp/unsupervised_route_signal_correlations.csv"))
    parser.add_argument("--boundary-policy-output", type=Path, default=Path("results/taslp/boundary_divergence_policy_summary.csv"))
    parser.add_argument("--boundary-policy-sentence-output", type=Path, default=Path("results/taslp/boundary_divergence_policy_sentence_level.csv"))
    parser.add_argument("--boundary-policy-bootstrap-output", type=Path, default=Path("results/taslp/boundary_divergence_policy_bootstrap.csv"))
    parser.add_argument("--boundary-thresholds", nargs="*", type=float, default=[0.10, 0.125, 0.15, 0.175, 0.20])
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260520)
    args = parser.parse_args()

    metric_df = pd.read_csv(args.sentence_results)
    metric_df = metric_df[["dataset", "sent_id", "raw_span_las", "joint_hybrid_span_las", "raw_boundary_f1", "joint_hybrid_boundary_f1"]].copy()
    metric_df["adapted_las_gain"] = metric_df["joint_hybrid_span_las"] - metric_df["raw_span_las"]
    metric_df["adapted_boundary_gain"] = metric_df["joint_hybrid_boundary_f1"] - metric_df["raw_boundary_f1"]

    rows = []
    for dataset in DATASETS:
        raw_path = args.eval_dir / f"{dataset}.stanza_raw.conllu"
        adapted_path = args.eval_dir / f"{dataset}.stanza_adapted_joint.conllu"
        raw_items = parse_conllu(raw_path)
        adapted_items = parse_conllu(adapted_path)
        for sent_id, raw_item in raw_items.items():
            if sent_id not in adapted_items:
                continue
            raw_tokens = raw_item["tokens"]
            adapted_tokens = adapted_items[sent_id]["tokens"]
            raw_boundaries = boundary_positions(raw_tokens)
            adapted_boundaries = boundary_positions(adapted_tokens)
            raw_spans = set(token_spans(raw_tokens))
            adapted_spans = set(token_spans(adapted_tokens))
            raw_mean_len, raw_var_len = token_length_stats(raw_tokens)
            adapted_mean_len, adapted_var_len = token_length_stats(adapted_tokens)
            rows.append(
                {
                    "dataset": dataset,
                    "sent_id": sent_id,
                    "raw_token_count": len(raw_tokens),
                    "adapted_token_count": len(adapted_tokens),
                    "raw_minus_adapted_tokens": len(raw_tokens) - len(adapted_tokens),
                    "raw_adapted_boundary_f1": f1(raw_boundaries, adapted_boundaries),
                    "raw_adapted_boundary_jaccard_distance": jaccard_distance(raw_boundaries, adapted_boundaries),
                    "raw_adapted_span_f1": f1(raw_spans, adapted_spans),
                    "raw_adapted_span_jaccard_distance": jaccard_distance(raw_spans, adapted_spans),
                    "raw_mean_token_length": raw_mean_len,
                    "adapted_mean_token_length": adapted_mean_len,
                    "mean_token_length_delta": adapted_mean_len - raw_mean_len,
                    "raw_token_length_variance": raw_var_len,
                    "adapted_token_length_variance": adapted_var_len,
                    "token_length_variance_delta": adapted_var_len - raw_var_len,
                    "token_length_variance_ratio": adapted_var_len / raw_var_len if raw_var_len else np.nan,
                }
            )

    signal_df = pd.DataFrame(rows)
    merged = signal_df.merge(metric_df, on=["dataset", "sent_id"], how="left")

    signal_cols = [
        "raw_minus_adapted_tokens",
        "raw_adapted_boundary_f1",
        "raw_adapted_boundary_jaccard_distance",
        "raw_adapted_span_f1",
        "raw_adapted_span_jaccard_distance",
        "mean_token_length_delta",
        "token_length_variance_delta",
        "token_length_variance_ratio",
    ]

    summary = (
        merged.groupby("dataset", as_index=False)
        .agg(
            sentences=("sent_id", "count"),
            mean_raw_minus_adapted_tokens=("raw_minus_adapted_tokens", "mean"),
            mean_boundary_jaccard_distance=("raw_adapted_boundary_jaccard_distance", "mean"),
            mean_boundary_f1_raw_vs_adapted=("raw_adapted_boundary_f1", "mean"),
            mean_span_jaccard_distance=("raw_adapted_span_jaccard_distance", "mean"),
            mean_span_f1_raw_vs_adapted=("raw_adapted_span_f1", "mean"),
            mean_token_length_delta=("mean_token_length_delta", "mean"),
            mean_token_length_variance_delta=("token_length_variance_delta", "mean"),
            mean_token_length_variance_ratio=("token_length_variance_ratio", "mean"),
            raw_las=("raw_span_las", "mean"),
            adapted_las=("joint_hybrid_span_las", "mean"),
            adapted_las_gain=("adapted_las_gain", "mean"),
            adapted_boundary_gain=("adapted_boundary_gain", "mean"),
        )
        .sort_values("dataset")
    )

    correlation_rows = []
    for scope_name, scope_df in [("sentence_pool", merged), ("treebank_macro", summary)]:
        for signal in signal_cols:
            correlation_rows.append(
                {
                    "scope": scope_name,
                    "signal": signal,
                    "pearson_with_las_gain": safe_corr(scope_df, signal if scope_name == "sentence_pool" else {
                        "raw_minus_adapted_tokens": "mean_raw_minus_adapted_tokens",
                        "raw_adapted_boundary_f1": "mean_boundary_f1_raw_vs_adapted",
                        "raw_adapted_boundary_jaccard_distance": "mean_boundary_jaccard_distance",
                        "raw_adapted_span_f1": "mean_span_f1_raw_vs_adapted",
                        "raw_adapted_span_jaccard_distance": "mean_span_jaccard_distance",
                        "mean_token_length_delta": "mean_token_length_delta",
                        "token_length_variance_delta": "mean_token_length_variance_delta",
                        "token_length_variance_ratio": "mean_token_length_variance_ratio",
                    }[signal], "adapted_las_gain", "pearson"),
                    "spearman_with_las_gain": safe_corr(scope_df, signal if scope_name == "sentence_pool" else {
                        "raw_minus_adapted_tokens": "mean_raw_minus_adapted_tokens",
                        "raw_adapted_boundary_f1": "mean_boundary_f1_raw_vs_adapted",
                        "raw_adapted_boundary_jaccard_distance": "mean_boundary_jaccard_distance",
                        "raw_adapted_span_f1": "mean_span_f1_raw_vs_adapted",
                        "raw_adapted_span_jaccard_distance": "mean_span_jaccard_distance",
                        "mean_token_length_delta": "mean_token_length_delta",
                        "token_length_variance_delta": "mean_token_length_variance_delta",
                        "token_length_variance_ratio": "mean_token_length_variance_ratio",
                    }[signal], "adapted_las_gain", "spearman"),
                }
            )

    correlations = pd.DataFrame(correlation_rows)

    boundary_policy_rows = []
    boundary_sentence_frames = []
    boundary_bootstrap_rows = []
    signal_by_dataset = summary.set_index("dataset")["mean_boundary_jaccard_distance"].to_dict()
    for threshold in args.boundary_thresholds:
        sentence_parts = []
        for dataset, group in merged.groupby("dataset"):
            signal = float(signal_by_dataset[dataset])
            mode = "joint" if signal > threshold else "raw"
            selected = group["joint_hybrid_span_las"] if mode == "joint" else group["raw_span_las"]
            raw_las = float(group["raw_span_las"].mean())
            joint_las = float(group["joint_hybrid_span_las"].mean())
            policy_las = float(selected.mean())
            boundary_policy_rows.append(
                {
                    "threshold": threshold,
                    "dataset": dataset,
                    "mean_boundary_jaccard_distance": signal,
                    "selected_mode": mode,
                    "raw_las": raw_las,
                    "joint_las": joint_las,
                    "policy_las": policy_las,
                    "delta_vs_raw": policy_las - raw_las,
                    "delta_vs_joint": policy_las - joint_las,
                }
            )
            out = group[["dataset", "sent_id", "raw_span_las", "joint_hybrid_span_las"]].copy()
            out["threshold"] = threshold
            out["mean_boundary_jaccard_distance"] = signal
            out["selected_mode"] = mode
            out["boundary_divergence_policy_span_las"] = selected.to_numpy()
            sentence_parts.append(out)
        sentence_df = pd.concat(sentence_parts, ignore_index=True)
        boundary_sentence_frames.append(sentence_df)
        stats = paired_bootstrap(merged["raw_span_las"], sentence_df["boundary_divergence_policy_span_las"], args.samples, args.seed)
        stats.update(
            {
                "threshold": threshold,
                "dataset": "MACRO_SENTENCE_POOL",
                "n": len(sentence_df),
                "baseline_col": "raw_span_las",
                "system_col": "boundary_divergence_policy_span_las",
            }
        )
        boundary_bootstrap_rows.append(stats)

    boundary_policy = pd.DataFrame(boundary_policy_rows)
    boundary_macro = (
        boundary_policy.groupby("threshold", as_index=False)
        .agg(
            raw_las=("raw_las", "mean"),
            joint_las=("joint_las", "mean"),
            policy_las=("policy_las", "mean"),
            delta_vs_raw=("delta_vs_raw", "mean"),
            delta_vs_joint=("delta_vs_joint", "mean"),
        )
        .assign(dataset="MACRO_TREEBANK", selected_mode="mixed", mean_boundary_jaccard_distance=np.nan)
    )
    boundary_policy = pd.concat([boundary_policy, boundary_macro[boundary_policy.columns]], ignore_index=True)
    boundary_sentence_policy = pd.concat(boundary_sentence_frames, ignore_index=True)
    boundary_bootstrap = pd.DataFrame(boundary_bootstrap_rows)

    args.sentence_output.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.sentence_output, index=False, encoding="utf-8-sig")
    summary.to_csv(args.summary_output, index=False, encoding="utf-8-sig")
    correlations.to_csv(args.correlation_output, index=False, encoding="utf-8-sig")
    boundary_policy.to_csv(args.boundary_policy_output, index=False, encoding="utf-8-sig")
    boundary_sentence_policy.to_csv(args.boundary_policy_sentence_output, index=False, encoding="utf-8-sig")
    boundary_bootstrap.to_csv(args.boundary_policy_bootstrap_output, index=False, encoding="utf-8-sig")

    print(summary.round(4).to_string(index=False))
    print(correlations[correlations["scope"] == "treebank_macro"].round(4).to_string(index=False))
    print(boundary_policy[boundary_policy["dataset"] == "MACRO_TREEBANK"].round(4).to_string(index=False))
    print(f"wrote {args.sentence_output}")
    print(f"wrote {args.summary_output}")
    print(f"wrote {args.correlation_output}")
    print(f"wrote {args.boundary_policy_output}")
    print(f"wrote {args.boundary_policy_sentence_output}")
    print(f"wrote {args.boundary_policy_bootstrap_output}")


if __name__ == "__main__":
    main()
