from __future__ import annotations

from ud_boundary_tokenization.parsing_data import ParsedSentence, token_spans


def attachment_scores(pred_heads: list[int], pred_rels: list[str], gold: ParsedSentence) -> dict[str, float]:
    total = len(gold.tokens)
    uas = sum(1 for pred, gold_head in zip(pred_heads, gold.heads) if pred == gold_head) / total if total else 0.0
    las = (
        sum(
            1
            for pred_head, pred_rel, gold_head, gold_rel in zip(pred_heads, pred_rels, gold.heads, gold.deprels)
            if pred_head == gold_head and pred_rel == gold_rel
        )
        / total
        if total
        else 0.0
    )
    return {"uas": uas, "las": las}


def span_attachment_scores(
    pred_tokens: list[str],
    pred_heads: list[int],
    pred_rels: list[str],
    gold: ParsedSentence,
) -> dict[str, float]:
    pred_spans = token_spans(pred_tokens)
    gold_spans = token_spans(gold.tokens)
    gold_idx_by_span = {span: idx for idx, span in enumerate(gold_spans)}
    total = len(gold.tokens)
    uas_hits = 0
    las_hits = 0
    for pred_idx, pred_span in enumerate(pred_spans):
        gold_idx = gold_idx_by_span.get(pred_span)
        if gold_idx is None:
            continue
        pred_head = pred_heads[pred_idx]
        if pred_head == 0:
            pred_head_span = None
        else:
            head_idx = pred_head - 1
            pred_head_span = pred_spans[head_idx] if 0 <= head_idx < len(pred_spans) else ("BAD", "BAD")
        gold_head = gold.heads[gold_idx]
        gold_head_span = None if gold_head == 0 else gold_spans[gold_head - 1]
        if pred_head_span == gold_head_span:
            uas_hits += 1
            if pred_rels[pred_idx] == gold.deprels[gold_idx]:
                las_hits += 1
    return {
        "span_uas": uas_hits / total if total else 0.0,
        "span_las": las_hits / total if total else 0.0,
    }


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
