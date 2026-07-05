from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from ud_boundary_tokenization.experiment import predict_tokens
from ud_boundary_tokenization.parsing_data import ParsedSentence, as_boundary_items, load_syntax_treebanks, token_spans
from ud_boundary_tokenization.experiment import train_setting


POLICY = {
    "UD_Chinese-GSD": "joint",
    "UD_Chinese-GSDSimp": "raw",
    "UD_Chinese-PUD": "joint",
    "UD_Chinese-HK": "joint",
    "UD_Chinese-CFL": "raw",
}


def stanza_raw(nlp, sentence: str):
    doc = nlp(sentence)
    tokens, heads, rels = [], [], []
    offset = 0
    for sent in doc.sentences:
        for word in sent.words:
            tokens.append(word.text)
            heads.append(0 if word.head == 0 else word.head + offset)
            rels.append(word.deprel)
        offset += len(sent.words)
    return tokens, heads, rels


def stanza_pretok(nlp, tokens_in: list[str]):
    doc = nlp([tokens_in])
    tokens, heads, rels = [], [], []
    offset = 0
    for sent in doc.sentences:
        for word in sent.words:
            tokens.append(word.text)
            heads.append(0 if word.head == 0 else word.head + offset)
            rels.append(word.deprel)
        offset += len(sent.words)
    return tokens, heads, rels


def relation_hits(pred_tokens, pred_heads, pred_rels, gold: ParsedSentence) -> dict[str, tuple[int, int]]:
    pred_spans = token_spans(pred_tokens)
    gold_spans = token_spans(gold.tokens)
    gold_idx_by_span = {span: idx for idx, span in enumerate(gold_spans)}
    hits = Counter()
    totals = Counter(gold.deprels)
    for pred_idx, pred_span in enumerate(pred_spans):
        gold_idx = gold_idx_by_span.get(pred_span)
        if gold_idx is None:
            continue
        pred_head = pred_heads[pred_idx]
        pred_head_span = None if pred_head == 0 else pred_spans[pred_head - 1] if 0 <= pred_head - 1 < len(pred_spans) else ("BAD", "BAD")
        gold_head = gold.heads[gold_idx]
        gold_head_span = None if gold_head == 0 else gold_spans[gold_head - 1]
        gold_rel = gold.deprels[gold_idx]
        if pred_head_span == gold_head_span and pred_rels[pred_idx] == gold_rel:
            hits[gold_rel] += 1
    return {rel: (hits[rel], totals[rel]) for rel in totals}


def add_counts(store, prefix, counts):
    for rel, (hit, total) in counts.items():
        store[(prefix, rel)]["hit"] += hit
        store[(prefix, rel)]["total"] += total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--output", type=Path, default=Path("results/system/relation_level_gains_full.csv"))
    parser.add_argument("--lang", default="zh-hans")
    parser.add_argument("--package", default="gsdsimp")
    args = parser.parse_args()

    import stanza

    raw_nlp = stanza.Pipeline(args.lang, package=args.package, processors="tokenize,pos,lemma,depparse", tokenize_no_ssplit=True, verbose=False)
    pretok_nlp = stanza.Pipeline(args.lang, package=args.package, processors="tokenize,pos,lemma,depparse", tokenize_pretokenized=True, verbose=False)
    loaded = load_syntax_treebanks(args.data_dir)
    train_items = loaded["UD_Chinese-GSD"]["train"] + loaded["UD_Chinese-GSDSimp"]["train"]
    dev_items = loaded["UD_Chinese-GSD"]["dev"] + loaded["UD_Chinese-GSDSimp"]["dev"]
    boundary_model, lexicon, threshold, _ = train_setting("joint", as_boundary_items(train_items), as_boundary_items(dev_items))
    store = defaultdict(lambda: {"hit": 0, "total": 0})
    for dataset, splits in loaded.items():
        print(f"relation analysis {dataset}: n={len(splits['test'])}", flush=True)
        mode = POLICY[dataset]
        for gold in splits["test"]:
            raw_tokens, raw_heads, raw_rels = stanza_raw(raw_nlp, gold.sentence)
            add_counts(store, f"{dataset}:raw", relation_hits(raw_tokens, raw_heads, raw_rels, gold))
            if mode == "raw":
                add_counts(store, f"{dataset}:policy", relation_hits(raw_tokens, raw_heads, raw_rels, gold))
            else:
                pred_tokens = predict_tokens(gold.sentence, boundary_model, lexicon, threshold)
                joint_tokens, joint_heads, joint_rels = stanza_pretok(pretok_nlp, pred_tokens)
                add_counts(store, f"{dataset}:policy", relation_hits(joint_tokens, joint_heads, joint_rels, gold))
    rows = []
    for dataset in loaded:
        rels = {rel for system, rel in store if system.startswith(dataset + ":")}
        for rel in rels:
            raw = store[(f"{dataset}:raw", rel)]
            policy = store[(f"{dataset}:policy", rel)]
            if raw["total"] < 20:
                continue
            raw_score = raw["hit"] / raw["total"] if raw["total"] else 0.0
            policy_score = policy["hit"] / policy["total"] if policy["total"] else 0.0
            rows.append(
                {
                    "dataset": dataset,
                    "deprel": rel,
                    "total": raw["total"],
                    "raw_relation_las": raw_score,
                    "policy_relation_las": policy_score,
                    "delta": policy_score - raw_score,
                }
            )
    out = pd.DataFrame(rows).sort_values(["dataset", "delta"], ascending=[True, False])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(out.groupby("deprel")["delta"].mean().sort_values(ascending=False).head(12).round(4).to_string())
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
