from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ud_boundary_tokenization.experiment import DATASETS, UD_REF, raw_github_file


@dataclass
class ParsedSentence:
    sent_id: str
    sentence: str
    tokens: list[str]
    upos: list[str]
    heads: list[int]
    deprels: list[str]


def parse_conllu_with_syntax(text: str) -> list[ParsedSentence]:
    items: list[ParsedSentence] = []
    sent_id = ""
    tokens: list[str] = []
    upos: list[str] = []
    heads: list[int] = []
    deprels: list[str] = []

    def flush() -> None:
        nonlocal sent_id, tokens, upos, heads, deprels
        if tokens:
            items.append(
                ParsedSentence(
                    sent_id=sent_id,
                    sentence="".join(tokens),
                    tokens=tokens,
                    upos=upos,
                    heads=heads,
                    deprels=deprels,
                )
            )
        sent_id = ""
        tokens = []
        upos = []
        heads = []
        deprels = []

    for line in text.splitlines():
        if not line:
            flush()
            continue
        if line.startswith("# sent_id = "):
            sent_id = line.split("=", 1)[1].strip()
            continue
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        token_id = parts[0]
        if "-" in token_id or "." in token_id:
            continue
        tokens.append(parts[1])
        upos.append(parts[3])
        try:
            heads.append(int(parts[6]))
        except ValueError:
            heads.append(-1)
        deprels.append(parts[7])
    flush()
    return items


def load_syntax_treebanks(data_dir: Path, ref: str = UD_REF) -> dict[str, dict[str, list[ParsedSentence]]]:
    loaded: dict[str, dict[str, list[ParsedSentence]]] = {}
    for cfg in DATASETS:
        splits: dict[str, list[ParsedSentence]] = {}
        for split, filename in cfg["files"].items():
            text = raw_github_file(cfg["repo"], filename, data_dir=data_dir, ref=ref)
            splits[split] = parse_conllu_with_syntax(text)
        loaded[cfg["name"]] = splits
    return loaded


def as_boundary_items(items: list[ParsedSentence]) -> list[dict[str, Any]]:
    return [
        {
            "sent_id": item.sent_id,
            "sentence": item.sentence,
            "gold_tokens": item.tokens,
            "upos_tags": item.upos,
            "deprel_tags": item.deprels,
        }
        for item in items
    ]


def token_spans(tokens: list[str]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for token in tokens:
        end = start + len(token)
        spans.append((start, end))
        start = end
    return spans
