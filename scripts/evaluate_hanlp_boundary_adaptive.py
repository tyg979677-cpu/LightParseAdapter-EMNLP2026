from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import pandas as pd

from ud_boundary_tokenization.experiment import predict_tokens, train_setting
from ud_boundary_tokenization.parsing_data import ParsedSentence, as_boundary_items, load_syntax_treebanks
from ud_boundary_tokenization.parsing_metrics import span_attachment_scores


def train_boundary_models(loaded):
    configs = {
        "joint": (
            loaded["UD_Chinese-GSD"]["train"] + loaded["UD_Chinese-GSDSimp"]["train"],
            loaded["UD_Chinese-GSD"]["dev"] + loaded["UD_Chinese-GSDSimp"]["dev"],
        )
    }
    out = {}
    for name, (train_items, dev_items) in configs.items():
        print(f"training boundary setting={name}", flush=True)
        model, lexicon, threshold, _ = train_setting(name, as_boundary_items(train_items), as_boundary_items(dev_items))
        out[name] = (model, lexicon, threshold)
    return out


def chunks(items: list, size: int) -> Iterable[list]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def doc_to_records(doc) -> list[tuple[list[str], list[int], list[str]]]:
    data = doc.to_dict() if hasattr(doc, "to_dict") else doc
    toks = data["tok"]
    deps = data["dep"]
    if toks and isinstance(toks[0], str):
        toks = [toks]
        deps = [deps]
    records = []
    for sent_tokens, sent_deps in zip(toks, deps):
        heads = [int(head) for head, _rel in sent_deps]
        rels = [str(rel) for _head, rel in sent_deps]
        records.append((list(sent_tokens), heads, rels))
    return records


def hanlp_raw(model, sentences: list[str]) -> list[tuple[list[str], list[int], list[str]]]:
    doc = model(sentences, tasks=["ud"])
    return doc_to_records(doc)


def hanlp_pretok(model, tokenized: list[list[str]]) -> list[tuple[list[str], list[int], list[str]]]:
    doc = model(tokenized, tasks=["ud"], skip_tasks="tok")
    return doc_to_records(doc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/hanlp_boundary_adaptive_sentence_level.csv"))
    parser.add_argument("--test-limit", type=int, default=0, help="0 means all test items")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()

    import hanlp
    from hanlp.pretrained import mtl

    loaded = load_syntax_treebanks(args.data_dir)
    boundary_models = train_boundary_models(loaded)
    boundary_model, lexicon, threshold = boundary_models["joint"]

    print("loading HanLP UD model", flush=True)
    model = hanlp.load(mtl.UD_ONTONOTES_TOK_POS_LEM_FEA_NER_SRL_DEP_SDP_CON_MMINILMV2L6)

    rows = []
    timing_rows = []
    for dataset, splits in loaded.items():
        items: list[ParsedSentence] = splits["test"]
        if args.test_limit:
            items = items[: args.test_limit]
        print(f"evaluating HanLP {dataset}: n={len(items)}", flush=True)
        dataset_index = 0
        for batch in chunks(items, args.batch_size):
            sentences = [item.sentence for item in batch]
            adapted_tokens = [predict_tokens(item.sentence, boundary_model, lexicon, threshold) for item in batch]
            gold_tokens = [item.tokens for item in batch]

            t0 = time.perf_counter()
            raw_records = hanlp_raw(model, sentences)
            raw_elapsed = time.perf_counter() - t0

            t0 = time.perf_counter()
            joint_records = hanlp_pretok(model, adapted_tokens)
            joint_elapsed = time.perf_counter() - t0

            t0 = time.perf_counter()
            gold_records = hanlp_pretok(model, gold_tokens)
            gold_elapsed = time.perf_counter() - t0

            timing_rows.append(
                {
                    "dataset": dataset,
                    "batch_size": len(batch),
                    "raw_seconds": raw_elapsed,
                    "joint_pretok_seconds": joint_elapsed,
                    "gold_pretok_seconds": gold_elapsed,
                }
            )

            for item, raw, joint, gold, joint_tokens in zip(batch, raw_records, joint_records, gold_records, adapted_tokens):
                raw_scores = span_attachment_scores(*raw, item)
                joint_scores = span_attachment_scores(*joint, item)
                gold_scores = span_attachment_scores(*gold, item)
                rows.append(
                    {
                        "dataset": dataset,
                        "index": dataset_index,
                        "sent_id": item.sent_id,
                        "gold_token_count": len(item.tokens),
                        "raw_token_count": len(raw[0]),
                        "joint_hybrid_token_count": len(joint_tokens),
                        "raw_span_uas": raw_scores["span_uas"],
                        "raw_span_las": raw_scores["span_las"],
                        "joint_hybrid_span_uas": joint_scores["span_uas"],
                        "joint_hybrid_span_las": joint_scores["span_las"],
                        "gold_pretok_span_uas": gold_scores["span_uas"],
                        "gold_pretok_span_las": gold_scores["span_las"],
                    }
                )
                dataset_index += 1

    df = pd.DataFrame(rows)
    policy_rows = []
    selected = []
    for dataset, group in df.groupby("dataset"):
        drift = float((group["raw_token_count"] - group["joint_hybrid_token_count"]).mean())
        mode = "raw" if drift < -1.0 else "joint"
        policy_rows.append({"dataset": dataset, "mean_raw_minus_joint_tokens": drift, "selected_mode": mode})
        out = group.copy()
        out["policy_span_uas"] = out["raw_span_uas"] if mode == "raw" else out["joint_hybrid_span_uas"]
        out["policy_span_las"] = out["raw_span_las"] if mode == "raw" else out["joint_hybrid_span_las"]
        out["selected_mode"] = mode
        selected.append(out)
    df = pd.concat(selected, ignore_index=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    policy_path = args.output.with_name(args.output.stem + "_policy.csv")
    pd.DataFrame(policy_rows).to_csv(policy_path, index=False, encoding="utf-8-sig")
    timing_path = args.output.with_name(args.output.stem + "_timing.csv")
    pd.DataFrame(timing_rows).to_csv(timing_path, index=False, encoding="utf-8-sig")
    print(df.groupby("dataset")[["raw_span_las", "joint_hybrid_span_las", "policy_span_las", "gold_pretok_span_las"]].mean().round(4).to_string())
    print(f"wrote {args.output}")
    print(f"wrote {policy_path}")
    print(f"wrote {timing_path}")


if __name__ == "__main__":
    main()
