from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ud_boundary_tokenization.experiment import predict_tokens, train_setting
from ud_boundary_tokenization.parsing_data import ParsedSentence, as_boundary_items, load_syntax_treebanks
from ud_boundary_tokenization.parsing_metrics import span_attachment_scores


def train_boundary_model(loaded):
    train_items = loaded["UD_Chinese-GSD"]["train"] + loaded["UD_Chinese-GSDSimp"]["train"]
    dev_items = loaded["UD_Chinese-GSD"]["dev"] + loaded["UD_Chinese-GSDSimp"]["dev"]
    print(f"training boundary setting=joint train={len(train_items)} dev={len(dev_items)}", flush=True)
    return train_setting("joint", as_boundary_items(train_items), as_boundary_items(dev_items))[:3]


def flatten_trankit_output(output) -> tuple[list[str], list[int], list[str]]:
    data = output if isinstance(output, dict) else output.to_dict()
    sentences = data.get("sentences")
    if sentences is None and "tokens" in data:
        sentences = [data]
    tokens: list[str] = []
    heads: list[int] = []
    rels: list[str] = []
    offset = 0
    for sent in sentences or []:
        sent_tokens = sent.get("tokens", [])
        for token in sent_tokens:
            tokens.append(str(token.get("text", "")))
            head = int(token.get("head", 0) or 0)
            heads.append(0 if head == 0 else head + offset)
            rels.append(str(token.get("deprel", token.get("dep", "_"))))
        offset += len(sent_tokens)
    return tokens, heads, rels


def trankit_sentence_records(output) -> list[tuple[list[str], list[int], list[str]]]:
    data = output if isinstance(output, dict) else output.to_dict()
    sentences = data.get("sentences")
    if sentences is None and "tokens" in data:
        sentences = [data]
    records = []
    for sent in sentences or []:
        tokens = []
        heads = []
        rels = []
        for token in sent.get("tokens", []):
            tokens.append(str(token.get("text", "")))
            heads.append(int(token.get("head", 0) or 0))
            rels.append(str(token.get("deprel", token.get("dep", "_"))))
        records.append((tokens, heads, rels))
    return records


def trankit_raw(pipeline, sentence: str) -> tuple[list[str], list[int], list[str]]:
    return flatten_trankit_output(pipeline(sentence, is_sent=True))


def trankit_pretok(pipeline, tokens: list[str]) -> tuple[list[str], list[int], list[str]]:
    return flatten_trankit_output(pipeline(tokens, is_sent=True))


def chunks(items: list, size: int) -> Iterable[list]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def trankit_raw_batch(pipeline, sentences: list[str]) -> list[tuple[list[str], list[int], list[str]]]:
    doc = "\n".join(sentences)
    records = trankit_sentence_records(pipeline(doc))
    if len(records) == len(sentences):
        return records
    print(f"raw batch sentence-count mismatch: expected={len(sentences)} got={len(records)}; falling back to sentence mode", flush=True)
    return [trankit_raw(pipeline, sentence) for sentence in sentences]


def trankit_pretok_batch(pipeline, tokenized: list[list[str]]) -> list[tuple[list[str], list[int], list[str]]]:
    records = trankit_sentence_records(pipeline(tokenized))
    if len(records) == len(tokenized):
        return records
    print(f"pretok batch sentence-count mismatch: expected={len(tokenized)} got={len(records)}; falling back to sentence mode", flush=True)
    return [trankit_pretok(pipeline, tokens) for tokens in tokenized]


def write_blocked_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/trankit_boundary_adaptive_sentence_level.csv"))
    parser.add_argument("--blocked-output", type=Path, default=Path("results/taslp/trankit_baseline_blocked.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("models/trankit"))
    parser.add_argument("--lang", default="chinese")
    parser.add_argument("--embedding", default="xlm-roberta-base")
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--datasets", nargs="*", default=[])
    parser.add_argument("--flush-every", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    import trankit

    loaded = load_syntax_treebanks(args.data_dir)
    boundary_model, lexicon, threshold = train_boundary_model(loaded)

    try:
        print(f"loading Trankit pipeline lang={args.lang} embedding={args.embedding}", flush=True)
        pipeline = trankit.Pipeline(args.lang, gpu=False, cache_dir=str(args.cache_dir), embedding=args.embedding)
    except Exception as exc:
        write_blocked_report(
            args.blocked_output,
            {
                "status": "blocked",
                "reason": "Trankit pretrained model could not be loaded.",
                "lang": args.lang,
                "embedding": args.embedding,
                "cache_dir": str(args.cache_dir),
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "known_model_url": f"http://nlp.uoregon.edu/download/trankit/v1.0.0/{args.embedding}/{args.lang}.zip",
                "interpretation": "The baseline script is ready, but the official Trankit model server did not provide a valid zip in this environment.",
            },
        )
        return

    rows = []
    timing_rows = []
    for dataset, splits in loaded.items():
        if args.datasets and dataset not in args.datasets:
            continue
        items: list[ParsedSentence] = splits["test"]
        if args.test_limit:
            items = items[: args.test_limit]
        print(f"evaluating Trankit {dataset}: n={len(items)}", flush=True)
        for batch_start, batch in enumerate(chunks(items, args.batch_size)):
            adapted_tokens_batch = [predict_tokens(item.sentence, boundary_model, lexicon, threshold) for item in batch]
            gold_tokens_batch = [item.tokens for item in batch]
            t0 = time.perf_counter()
            raw_records = trankit_raw_batch(pipeline, [item.sentence for item in batch])
            raw_elapsed = time.perf_counter() - t0
            t0 = time.perf_counter()
            adapted_records = trankit_pretok_batch(pipeline, adapted_tokens_batch)
            adapted_elapsed = time.perf_counter() - t0
            t0 = time.perf_counter()
            gold_records = trankit_pretok_batch(pipeline, gold_tokens_batch)
            gold_elapsed = time.perf_counter() - t0

            batch_size = len(batch)
            for offset, (item, adapted_tokens, raw, adapted, gold) in enumerate(
                zip(batch, adapted_tokens_batch, raw_records, adapted_records, gold_records)
            ):
                index = batch_start * args.batch_size + offset
                raw_scores = span_attachment_scores(*raw, item)
                adapted_scores = span_attachment_scores(*adapted, item)
                gold_scores = span_attachment_scores(*gold, item)
                rows.append(
                    {
                        "dataset": dataset,
                        "index": index,
                        "sent_id": item.sent_id,
                        "gold_token_count": len(item.tokens),
                        "raw_token_count": len(raw[0]),
                        "joint_hybrid_token_count": len(adapted_tokens),
                        "raw_span_uas": raw_scores["span_uas"],
                        "raw_span_las": raw_scores["span_las"],
                        "joint_hybrid_span_uas": adapted_scores["span_uas"],
                        "joint_hybrid_span_las": adapted_scores["span_las"],
                        "gold_pretok_span_uas": gold_scores["span_uas"],
                        "gold_pretok_span_las": gold_scores["span_las"],
                    }
                )
                timing_rows.append(
                    {
                        "dataset": dataset,
                        "sent_id": item.sent_id,
                        "raw_seconds": raw_elapsed / batch_size,
                        "joint_pretok_seconds": adapted_elapsed / batch_size,
                        "gold_pretok_seconds": gold_elapsed / batch_size,
                    }
                )
            if args.flush_every and (len(rows) % args.flush_every == 0 or len(rows) % args.flush_every < args.batch_size):
                args.output.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8-sig")
                timing_path = args.output.with_name(args.output.stem + "_timing.csv")
                pd.DataFrame(timing_rows).to_csv(timing_path, index=False, encoding="utf-8-sig")
                print(f"progress rows={len(rows)} latest={dataset}/{batch[-1].sent_id}", flush=True)

    df = pd.DataFrame(rows)
    selected = []
    policy_rows = []
    for dataset, group in df.groupby("dataset"):
        drift = float((group["raw_token_count"] - group["joint_hybrid_token_count"]).mean())
        mode = "raw" if drift < -1.0 else "joint"
        out = group.copy()
        out["policy_span_uas"] = out["raw_span_uas"] if mode == "raw" else out["joint_hybrid_span_uas"]
        out["policy_span_las"] = out["raw_span_las"] if mode == "raw" else out["joint_hybrid_span_las"]
        out["selected_mode"] = mode
        selected.append(out)
        policy_rows.append(
            {
                "dataset": dataset,
                "mean_raw_minus_joint_tokens": drift,
                "selected_mode": mode,
                "raw_las": float(group["raw_span_las"].mean()),
                "joint_las": float(group["joint_hybrid_span_las"].mean()),
                "policy_las": float(out["policy_span_las"].mean()),
                "gold_las": float(group["gold_pretok_span_las"].mean()),
            }
        )
    df = pd.concat(selected, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    policy_path = args.output.with_name(args.output.stem + "_policy.csv")
    timing_path = args.output.with_name(args.output.stem + "_timing.csv")
    pd.DataFrame(policy_rows).to_csv(policy_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(timing_rows).to_csv(timing_path, index=False, encoding="utf-8-sig")
    print(df.groupby("dataset")[["raw_span_las", "joint_hybrid_span_las", "policy_span_las", "gold_pretok_span_las"]].mean().round(4).to_string())
    print(f"wrote {args.output}")
    print(f"wrote {policy_path}")
    print(f"wrote {timing_path}")


if __name__ == "__main__":
    main()
