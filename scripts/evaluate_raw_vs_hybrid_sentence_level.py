from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ud_boundary_tokenization.experiment import predict_tokens, train_setting
from ud_boundary_tokenization.parsing_data import ParsedSentence, as_boundary_items, load_syntax_treebanks
from ud_boundary_tokenization.parsing_metrics import span_attachment_scores


def stanza_raw(nlp, sentence: str) -> tuple[list[str], list[int], list[str]]:
    doc = nlp(sentence)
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


def train_boundary_models(loaded):
    configs = {
        "gsd": (loaded["UD_Chinese-GSD"]["train"], loaded["UD_Chinese-GSD"]["dev"]),
        "gsdsimp": (loaded["UD_Chinese-GSDSimp"]["train"], loaded["UD_Chinese-GSDSimp"]["dev"]),
        "joint": (
            loaded["UD_Chinese-GSD"]["train"] + loaded["UD_Chinese-GSDSimp"]["train"],
            loaded["UD_Chinese-GSD"]["dev"] + loaded["UD_Chinese-GSDSimp"]["dev"],
        ),
    }
    out = {}
    for name, (train_items, dev_items) in configs.items():
        print(f"training boundary setting={name}", flush=True)
        model, lexicon, threshold, _ = train_setting(name, as_boundary_items(train_items), as_boundary_items(dev_items))
        out[name] = (model, lexicon, threshold)
    return out


def token_boundary_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    from ud_boundary_tokenization.experiment import segmentation_metric

    return segmentation_metric(pred_tokens, gold_tokens)["boundary_f1"]


def evaluate_item(raw_nlp, pretok_nlp, item: ParsedSentence, boundary_models) -> dict[str, float | str | int]:
    raw_tokens, raw_heads, raw_rels = stanza_raw(raw_nlp, item.sentence)
    raw_scores = span_attachment_scores(raw_tokens, raw_heads, raw_rels, item)
    row: dict[str, float | str | int] = {
        "sent_id": item.sent_id,
        "char_len": len(item.sentence),
        "gold_token_count": len(item.tokens),
        "raw_token_count": len(raw_tokens),
        "raw_span_uas": raw_scores["span_uas"],
        "raw_span_las": raw_scores["span_las"],
        "raw_boundary_f1": token_boundary_f1(raw_tokens, item.tokens),
    }
    for setting, (model, lexicon, threshold) in boundary_models.items():
        pred_tokens = predict_tokens(item.sentence, model, lexicon, threshold)
        tokens, heads, rels = stanza_pretok(pretok_nlp, pred_tokens)
        scores = span_attachment_scores(tokens, heads, rels, item)
        prefix = f"{setting}_hybrid"
        row[f"{prefix}_span_uas"] = scores["span_uas"]
        row[f"{prefix}_span_las"] = scores["span_las"]
        row[f"{prefix}_boundary_f1"] = token_boundary_f1(pred_tokens, item.tokens)
        row[f"{prefix}_token_count"] = len(pred_tokens)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--output", type=Path, default=Path("results/system/raw_vs_hybrid_sentence_level.csv"))
    parser.add_argument("--lang", default="zh-hans")
    parser.add_argument("--package", default="gsdsimp")
    parser.add_argument("--test-limit", type=int, default=200)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    import stanza

    if args.download:
        stanza.download(args.lang, package=args.package, processors="tokenize,pos,lemma,depparse")
    raw_nlp = stanza.Pipeline(
        args.lang,
        package=args.package,
        processors="tokenize,pos,lemma,depparse",
        tokenize_no_ssplit=True,
        verbose=False,
    )
    pretok_nlp = stanza.Pipeline(
        args.lang,
        package=args.package,
        processors="tokenize,pos,lemma,depparse",
        tokenize_pretokenized=True,
        verbose=False,
    )

    loaded = load_syntax_treebanks(args.data_dir)
    boundary_models = train_boundary_models(loaded)
    rows = []
    for dataset, splits in loaded.items():
        if args.split not in splits:
            print(f"skipping {dataset}: no {args.split} split", flush=True)
            continue
        items = splits[args.split]
        if args.test_limit:
            items = items[: args.test_limit]
        print(f"evaluating {dataset}: n={len(items)}", flush=True)
        for idx, item in enumerate(items):
            try:
                row = evaluate_item(raw_nlp, pretok_nlp, item, boundary_models)
                row["dataset"] = dataset
                row["index"] = idx
                rows.append(row)
            except Exception as exc:
                print(f"failure {dataset} {item.sent_id}: {exc}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    summary = df.groupby("dataset")[
        ["raw_span_las", "gsd_hybrid_span_las", "gsdsimp_hybrid_span_las", "joint_hybrid_span_las"]
    ].mean()
    print(summary.round(4).to_string())
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
