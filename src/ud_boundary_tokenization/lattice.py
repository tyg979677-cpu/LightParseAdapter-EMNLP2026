from __future__ import annotations

import math
from typing import Any

from ud_boundary_tokenization.experiment import (
    boundary_features,
    longest_match_segment,
    token_spans,
    tokens_to_boundary_set,
)


def boundary_probabilities(sentence: str, model: Any, lexicon: set[str]) -> list[float]:
    if len(sentence) <= 1:
        return []
    protected = {tok for tok in lexicon if 2 <= len(tok) <= 6}
    traditional = longest_match_segment(sentence, lexicon, protected_units=protected)
    traditional_boundaries = tokens_to_boundary_set(traditional)
    rows = [
        boundary_features(sentence, boundary, traditional_boundaries, lexicon)
        for boundary in range(1, len(sentence))
    ]
    return [float(x) for x in model.predict_proba(rows)[:, 1]]


def path_logprob(tokens: list[str], probs: list[float]) -> float:
    boundaries = tokens_to_boundary_set(tokens)
    eps = 1e-6
    score = 0.0
    for idx, prob in enumerate(probs, start=1):
        p = min(max(prob, eps), 1 - eps)
        score += math.log(p if idx in boundaries else 1 - p)
    return score


def topk_segmentations(sentence: str, probs: list[float], k: int = 8, max_span_len: int = 6) -> list[list[str]]:
    n = len(sentence)
    beams: list[list[tuple[float, list[str]]]] = [[] for _ in range(n + 1)]
    beams[0] = [(0.0, [])]
    eps = 1e-6
    for start in range(n):
        if not beams[start]:
            continue
        for score, tokens in beams[start]:
            for end in range(start + 1, min(n, start + max_span_len) + 1):
                span_score = 0.0
                for boundary in range(start + 1, end):
                    p = min(max(probs[boundary - 1], eps), 1 - eps)
                    span_score += math.log(1 - p)
                if end < n:
                    p = min(max(probs[end - 1], eps), 1 - eps)
                    span_score += math.log(p)
                beams[end].append((score + span_score, tokens + [sentence[start:end]]))
        for idx in range(start + 1, n + 1):
            if len(beams[idx]) > k:
                beams[idx] = sorted(beams[idx], key=lambda x: x[0], reverse=True)[:k]
    return [tokens for _, tokens in sorted(beams[n], key=lambda x: x[0], reverse=True)[:k]]


def lattice_span_coverage(paths: list[list[str]], gold_tokens: list[str]) -> float:
    lattice_spans = set()
    for path in paths:
        lattice_spans.update(token_spans(path))
    gold_spans = token_spans(gold_tokens)
    return sum(1 for span in gold_spans if span in lattice_spans) / len(gold_spans) if gold_spans else 0.0
