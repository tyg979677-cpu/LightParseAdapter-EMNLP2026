from __future__ import annotations

import argparse
import re
from pathlib import Path

import jieba
import pandas as pd
import requests

from ud_boundary_tokenization.experiment import DATASETS, UD_REF, segmentation_metric
from ud_boundary_tokenization.parsing_data import ParsedSentence, parse_conllu_with_syntax
from ud_boundary_tokenization.parsing_metrics import span_attachment_scores


PUNCT_RE = re.compile(r"([，。！？；：、,.!?;:\"'（）()\[\]【】《》〈〉“”‘’])")


def read_ud_file(repo: str, filename: str, data_dir: Path, ref: str = UD_REF) -> str:
    target = data_dir / repo.replace("/", "__") / filename
    if target.exists() and target.stat().st_size > 0:
        return target.read_text(encoding="utf-8")
    legacy_target = data_dir / repo.replace("/", "__")
    if legacy_target.is_file() and legacy_target.stat().st_size > 0:
        return legacy_target.read_text(encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/{repo}/{ref}/{filename}"
    print(f"downloading {url}", flush=True)
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    target.write_text(response.text, encoding="utf-8")
    return response.text


def load_requested_split(data_dir: Path, split: str) -> dict[str, list[ParsedSentence]]:
    loaded: dict[str, list[ParsedSentence]] = {}
    for cfg in DATASETS:
        if split not in cfg["files"]:
            continue
        text = read_ud_file(cfg["repo"], cfg["files"][split], data_dir=data_dir)
        loaded[cfg["name"]] = parse_conllu_with_syntax(text)
    return loaded


def stanza_parse(nlp, sentence: str | list[str] | list[list[str]]):
    doc = nlp(sentence)
    return doc_to_sentences(doc)


def doc_to_sentences(doc) -> list[tuple[list[str], list[int], list[str]]]:
    parsed = []
    for sent in doc.sentences:
        tokens: list[str] = []
        heads: list[int] = []
        rels: list[str] = []
        for word in sent.words:
            tokens.append(word.text)
            heads.append(word.head)
            rels.append(word.deprel)
        parsed.append((tokens, heads, rels))
    return parsed


def stanza_parse_one(nlp, sentence: str | list[str]) -> tuple[list[str], list[int], list[str]]:
    parsed = stanza_parse(nlp, sentence)
    if not parsed:
        return [], [], []
    if len(parsed) == 1:
        return parsed[0]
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


def jieba_tokens(sentence: str, hmm: bool) -> list[str]:
    tokens: list[str] = []
    for chunk in PUNCT_RE.split(sentence):
        if not chunk or chunk.isspace():
            continue
        if PUNCT_RE.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend(tok for tok in jieba.cut(chunk, HMM=hmm) if tok.strip())
    return tokens


def boundary_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    return float(segmentation_metric(pred_tokens, gold_tokens)["boundary_f1"])


def evaluate_item(raw_nlp, pretok_nlp, item: ParsedSentence, hmm: bool) -> dict[str, float | int | str]:
    raw_tokens, raw_heads, raw_rels = stanza_parse_one(raw_nlp, item.sentence)
    raw_scores = span_attachment_scores(raw_tokens, raw_heads, raw_rels, item)

    jieba_pred_tokens = jieba_tokens(item.sentence, hmm=hmm)
    jieba_tokens_out, jieba_heads, jieba_rels = stanza_parse_one(pretok_nlp, [jieba_pred_tokens])
    jieba_scores = span_attachment_scores(jieba_tokens_out, jieba_heads, jieba_rels, item)

    return {
        "sent_id": item.sent_id,
        "char_len": len(item.sentence),
        "gold_token_count": len(item.tokens),
        "raw_token_count": len(raw_tokens),
        "jieba_token_count": len(jieba_pred_tokens),
        "raw_minus_jieba_tokens": len(raw_tokens) - len(jieba_pred_tokens),
        "raw_boundary_f1": boundary_f1(raw_tokens, item.tokens),
        "jieba_boundary_f1": boundary_f1(jieba_pred_tokens, item.tokens),
        "raw_span_uas": raw_scores["span_uas"],
        "raw_span_las": raw_scores["span_las"],
        "jieba_span_uas": jieba_scores["span_uas"],
        "jieba_span_las": jieba_scores["span_las"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/jieba_stanza_sentence_level.csv"))
    parser.add_argument("--lang", default="zh-hans")
    parser.add_argument("--package", default="gsdsimp")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--jieba-hmm", action="store_true")
    parser.add_argument("--reuse-raw-cache", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    import stanza

    if args.download:
        stanza.download(args.lang, package=args.package, processors="tokenize,pos,lemma,depparse")
    raw_nlp = None
    if args.reuse_raw_cache is None:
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

    loaded = load_requested_split(args.data_dir, args.split)
    rows: list[dict[str, float | int | str]] = []
    failures: list[dict[str, str | int]] = []
    raw_cache = pd.read_csv(args.reuse_raw_cache) if args.reuse_raw_cache else None
    for dataset, items in loaded.items():
        if args.test_limit > 0:
            items = items[: args.test_limit]
        print(f"evaluating {dataset}: n={len(items)}", flush=True)
        for start in range(0, len(items), args.batch_size):
            batch_items = items[start : start + args.batch_size]
            batch_tokens = [jieba_tokens(item.sentence, hmm=args.jieba_hmm) for item in batch_items]
            try:
                parsed_batch = stanza_parse(pretok_nlp, batch_tokens)
            except Exception as exc:
                failures.append({"dataset": dataset, "index": start, "sent_id": "BATCH", "error": str(exc)})
                print(f"batch failure {dataset} {start}: {exc}", flush=True)
                parsed_batch = []
            if len(parsed_batch) != len(batch_items):
                failures.append(
                    {
                        "dataset": dataset,
                        "index": start,
                        "sent_id": "BATCH",
                        "error": f"parsed {len(parsed_batch)} sentences for {len(batch_items)} inputs",
                    }
                )
                for item_tokens, item in zip(batch_tokens, batch_items):
                    parsed_batch.append(stanza_parse_one(pretok_nlp, [item_tokens]))
            for offset, (item, pred_tokens, parsed) in enumerate(zip(batch_items, batch_tokens, parsed_batch)):
                idx = start + offset
                try:
                    jieba_tokens_out, jieba_heads, jieba_rels = parsed
                    jieba_scores = span_attachment_scores(jieba_tokens_out, jieba_heads, jieba_rels, item)
                    if raw_cache is None:
                        assert raw_nlp is not None
                        raw_tokens, raw_heads, raw_rels = stanza_parse_one(raw_nlp, item.sentence)
                        raw_scores = span_attachment_scores(raw_tokens, raw_heads, raw_rels, item)
                        raw_token_count = len(raw_tokens)
                        raw_bf1 = boundary_f1(raw_tokens, item.tokens)
                    else:
                        cached = raw_cache[(raw_cache["dataset"] == dataset) & (raw_cache["index"] == idx)]
                        if cached.empty:
                            raise RuntimeError("missing raw cache row")
                        cached_row = cached.iloc[0]
                        raw_scores = {"span_uas": float(cached_row["raw_span_uas"]), "span_las": float(cached_row["raw_span_las"])}
                        raw_token_count = int(cached_row["raw_token_count"])
                        raw_bf1 = float(cached_row["raw_boundary_f1"])
                    rows.append(
                        {
                            "sent_id": item.sent_id,
                            "char_len": len(item.sentence),
                            "gold_token_count": len(item.tokens),
                            "raw_token_count": raw_token_count,
                            "jieba_token_count": len(pred_tokens),
                            "raw_minus_jieba_tokens": raw_token_count - len(pred_tokens),
                            "raw_boundary_f1": raw_bf1,
                            "jieba_boundary_f1": boundary_f1(pred_tokens, item.tokens),
                            "raw_span_uas": raw_scores["span_uas"],
                            "raw_span_las": raw_scores["span_las"],
                            "jieba_span_uas": jieba_scores["span_uas"],
                            "jieba_span_las": jieba_scores["span_las"],
                            "dataset": dataset,
                            "index": idx,
                        }
                    )
                except Exception as exc:
                    failures.append({"dataset": dataset, "index": idx, "sent_id": item.sent_id, "error": str(exc)})
                    print(f"failure {dataset} {idx} {item.sent_id}: {exc}", flush=True)
            if rows and len(rows) % max(args.batch_size * 5, 1) == 0:
                print(f"processed rows={len(rows)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(
        df.groupby("dataset")[["raw_span_las", "jieba_span_las", "raw_boundary_f1", "jieba_boundary_f1"]]
        .mean()
        .round(4)
        .to_string()
    )
    if failures:
        failure_path = args.output.with_name(args.output.stem + "_failures.csv")
        pd.DataFrame(failures).to_csv(failure_path, index=False, encoding="utf-8-sig")
        print(f"wrote failures {failure_path}", flush=True)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
