from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ud_boundary_tokenization import bilstm_adapter
from ud_boundary_tokenization.parsing_data import ParsedSentence, as_boundary_items, load_syntax_treebanks
from ud_boundary_tokenization.parsing_metrics import span_attachment_scores


def stanza_pretok(nlp, tokens_in: list[str]) -> tuple[list[str], list[int], list[str]]:
    doc = nlp([tokens_in])
    tokens: list[str] = []
    heads: list[int] = []
    rels: list[str] = []
    offset = 0
    for sent in doc.sentences:
        for word in sent.words:
            tokens.append(word.text)
            heads.append(0 if word.head == 0 else word.head + offset)
            rels.append(word.deprel)
        offset += len(sent.words)
    return tokens, heads, rels


def token_boundary_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    return bilstm_adapter.boundary_f1(pred_tokens, gold_tokens)


def paired_bootstrap(values_a, values_b, samples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    diff = b - a
    n = len(diff)
    draws = np.empty(samples, dtype=float)
    for idx in range(samples):
        sample = rng.integers(0, n, size=n)
        draws[idx] = float(diff[sample].mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = 2 * min(np.mean(draws <= 0), np.mean(draws >= 0))
    return {"delta": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(p, 1.0))}


def evaluate_item(pretok_nlp, item: ParsedSentence, model, vocab: dict[str, int], threshold: float) -> dict[str, float | str | int]:
    pred_tokens = bilstm_adapter.predict_tokens(model, vocab, threshold, item.sentence)
    tokens, heads, rels = stanza_pretok(pretok_nlp, pred_tokens)
    scores = span_attachment_scores(tokens, heads, rels, item)
    return {
        "sent_id": item.sent_id,
        "bilstm_token_count": len(pred_tokens),
        "bilstm_boundary_f1": token_boundary_f1(pred_tokens, item.tokens),
        "bilstm_span_uas": scores["span_uas"],
        "bilstm_span_las": scores["span_las"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--existing-results", type=Path, default=Path("results/taslp/stanza_taslp_sentence_level_with_gold.csv"))
    parser.add_argument("--sentence-output", type=Path, default=Path("results/taslp/bilstm_adapter_sentence_level.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("results/taslp/bilstm_adapter_summary.csv"))
    parser.add_argument("--policy-output", type=Path, default=Path("results/taslp/bilstm_adapter_policy.csv"))
    parser.add_argument("--bootstrap-output", type=Path, default=Path("results/taslp/bootstrap_raw_vs_bilstm_policy.csv"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260520)
    args = parser.parse_args()

    import stanza

    loaded = load_syntax_treebanks(args.data_dir)
    train_items = loaded["UD_Chinese-GSD"]["train"] + loaded["UD_Chinese-GSDSimp"]["train"]
    dev_items = loaded["UD_Chinese-GSD"]["dev"] + loaded["UD_Chinese-GSDSimp"]["dev"]
    print(f"training BiLSTM boundary adapter: train={len(train_items)} dev={len(dev_items)}", flush=True)
    model, vocab, threshold, history = bilstm_adapter.train_bilstm_boundary_model(
        as_boundary_items(train_items),
        as_boundary_items(dev_items),
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(f"selected BiLSTM threshold={threshold:.3f}", flush=True)

    pretok_nlp = stanza.Pipeline(
        "zh-hans",
        package="gsdsimp",
        processors="tokenize,pos,lemma,depparse",
        tokenize_pretokenized=True,
        verbose=False,
    )

    existing = pd.read_csv(args.existing_results)
    existing_cols = [
        "dataset",
        "sent_id",
        "index",
        "raw_token_count",
        "joint_hybrid_token_count",
        "raw_boundary_f1",
        "joint_hybrid_boundary_f1",
        "raw_span_uas",
        "raw_span_las",
        "joint_hybrid_span_uas",
        "joint_hybrid_span_las",
        "gold_pretok_span_uas",
        "gold_pretok_span_las",
    ]
    existing = existing[existing_cols].copy()

    rows = []
    for dataset, splits in loaded.items():
        items = splits["test"]
        if args.test_limit:
            items = items[: args.test_limit]
        print(f"evaluating BiLSTM adapter {dataset}: n={len(items)}", flush=True)
        for idx, item in enumerate(items):
            row = evaluate_item(pretok_nlp, item, model, vocab, threshold)
            row["dataset"] = dataset
            row["index"] = idx
            rows.append(row)

    bilstm_df = pd.DataFrame(rows)
    merged = existing.merge(bilstm_df, on=["dataset", "sent_id", "index"], how="inner")

    policy_rows = []
    selected_frames = []
    for dataset, group in merged.groupby("dataset"):
        drift = float((group["raw_token_count"] - group["bilstm_token_count"]).mean())
        mode = "raw" if drift < -1.0 else "bilstm"
        out = group.copy()
        out["bilstm_policy_span_uas"] = out["raw_span_uas"] if mode == "raw" else out["bilstm_span_uas"]
        out["bilstm_policy_span_las"] = out["raw_span_las"] if mode == "raw" else out["bilstm_span_las"]
        out["bilstm_policy_boundary_f1"] = out["raw_boundary_f1"] if mode == "raw" else out["bilstm_boundary_f1"]
        out["bilstm_policy_selected_mode"] = mode
        out["mean_raw_minus_bilstm_tokens"] = drift
        selected_frames.append(out)
        policy_rows.append(
            {
                "dataset": dataset,
                "mean_raw_minus_bilstm_tokens": drift,
                "selected_mode": mode,
                "raw_las": float(group["raw_span_las"].mean()),
                "logreg_joint_las": float(group["joint_hybrid_span_las"].mean()),
                "bilstm_las": float(group["bilstm_span_las"].mean()),
                "bilstm_policy_las": float(out["bilstm_policy_span_las"].mean()),
                "raw_boundary_f1": float(group["raw_boundary_f1"].mean()),
                "logreg_joint_boundary_f1": float(group["joint_hybrid_boundary_f1"].mean()),
                "bilstm_boundary_f1": float(group["bilstm_boundary_f1"].mean()),
                "bilstm_policy_boundary_f1": float(out["bilstm_policy_boundary_f1"].mean()),
            }
        )

    final_df = pd.concat(selected_frames, ignore_index=True)
    policy_df = pd.DataFrame(policy_rows)

    summary = (
        final_df.groupby("dataset", as_index=False)
        .agg(
            sentences=("sent_id", "count"),
            raw_las=("raw_span_las", "mean"),
            logreg_joint_las=("joint_hybrid_span_las", "mean"),
            bilstm_las=("bilstm_span_las", "mean"),
            bilstm_policy_las=("bilstm_policy_span_las", "mean"),
            gold_las=("gold_pretok_span_las", "mean"),
            raw_boundary_f1=("raw_boundary_f1", "mean"),
            logreg_joint_boundary_f1=("joint_hybrid_boundary_f1", "mean"),
            bilstm_boundary_f1=("bilstm_boundary_f1", "mean"),
            bilstm_policy_boundary_f1=("bilstm_policy_boundary_f1", "mean"),
        )
        .sort_values("dataset")
    )
    macro = summary.drop(columns=["dataset"]).mean(numeric_only=True).to_dict()
    macro.update({"dataset": "MACRO_TREEBANK"})
    summary = pd.concat([summary, pd.DataFrame([macro])], ignore_index=True)
    history_df = pd.DataFrame(history)

    bootstrap_rows = []
    for dataset, group in final_df.groupby("dataset"):
        stats = paired_bootstrap(group["raw_span_las"], group["bilstm_policy_span_las"], 10000, args.seed)
        stats.update({"dataset": dataset, "n": len(group), "baseline_col": "raw_span_las", "system_col": "bilstm_policy_span_las"})
        bootstrap_rows.append(stats)
    stats = paired_bootstrap(final_df["raw_span_las"], final_df["bilstm_policy_span_las"], 10000, args.seed)
    stats.update({"dataset": "MACRO_SENTENCE_POOL", "n": len(final_df), "baseline_col": "raw_span_las", "system_col": "bilstm_policy_span_las"})
    bootstrap_rows.append(stats)
    bootstrap = pd.DataFrame(bootstrap_rows)

    args.sentence_output.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(args.sentence_output, index=False, encoding="utf-8-sig")
    summary.to_csv(args.summary_output, index=False, encoding="utf-8-sig")
    policy_df.to_csv(args.policy_output, index=False, encoding="utf-8-sig")
    bootstrap.to_csv(args.bootstrap_output, index=False, encoding="utf-8-sig")
    history_df.to_csv(args.summary_output.with_name("bilstm_adapter_training_history.csv"), index=False, encoding="utf-8-sig")

    print(summary.round(4).to_string(index=False))
    print(policy_df.round(4).to_string(index=False))
    print(bootstrap[["dataset", "n", "delta", "ci_low", "ci_high", "p_value"]].round(4).to_string(index=False))
    print(f"wrote {args.sentence_output}")
    print(f"wrote {args.summary_output}")
    print(f"wrote {args.policy_output}")
    print(f"wrote {args.bootstrap_output}")


if __name__ == "__main__":
    main()
