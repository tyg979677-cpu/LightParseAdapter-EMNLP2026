from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ud_boundary_tokenization.parsing_data import ParsedSentence, load_syntax_treebanks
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


def evaluate_item(nlp, item: ParsedSentence) -> dict[str, float | str | int]:
    pred_tokens, pred_heads, pred_rels = stanza_pretok(nlp, item.tokens)
    scores = span_attachment_scores(pred_tokens, pred_heads, pred_rels, item)
    return {
        "sent_id": item.sent_id,
        "gold_token_count": len(item.tokens),
        "gold_pretok_span_uas": scores["span_uas"],
        "gold_pretok_span_las": scores["span_las"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/stanza_gold_upper_bound_sentence_level.csv"))
    parser.add_argument("--lang", default="zh-hans")
    parser.add_argument("--package", default="gsdsimp")
    parser.add_argument("--test-limit", type=int, default=0, help="0 means all test items")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    import stanza

    if args.download:
        stanza.download(args.lang, package=args.package, processors="tokenize,pos,lemma,depparse")
    nlp = stanza.Pipeline(
        args.lang,
        package=args.package,
        processors="tokenize,pos,lemma,depparse",
        tokenize_pretokenized=True,
        verbose=False,
    )

    loaded = load_syntax_treebanks(args.data_dir)
    rows = []
    for dataset, splits in loaded.items():
        items = splits["test"]
        if args.test_limit:
            items = items[: args.test_limit]
        print(f"evaluating gold-tokenized upper bound {dataset}: n={len(items)}", flush=True)
        for idx, item in enumerate(items):
            try:
                row = evaluate_item(nlp, item)
                row["dataset"] = dataset
                row["index"] = idx
                rows.append(row)
            except Exception as exc:
                print(f"failure {dataset} {item.sent_id}: {exc}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(df.groupby("dataset")[["gold_pretok_span_uas", "gold_pretok_span_las"]].mean().round(4).to_string())
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
