"""TokenRoutingEngine: the API surface described in the LightParseAdapter paper.

Usage (paper Section 3):

    from ud_boundary_tokenization.routing_engine import TokenRoutingEngine

    router = TokenRoutingEngine(target_treebank="UD_Chinese-HK")
    result = router.probe(text)
    # result["route"], result["drift"], result["boundary_iou"]

The engine runs only lightweight boundary probes (character baseline, lexicon
adapter, optional learned LogReg adapter, optional Jieba segmenter). It never
executes a dependency parser on user text, matching the privacy boundary of
the public demo.

Dependencies: standard library only. `jieba` and a serialized LogReg model
(`demo_outputs/logreg_boundary_model.joblib`, produced by
`scripts/export_logreg_model.py`) are optional; missing components are
reported as unavailable instead of being silently substituted.
"""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path
from typing import Any, Iterable

try:  # optional
    import jieba as _jieba

    HAS_JIEBA = True
except Exception:  # pragma: no cover
    _jieba = None
    HAS_JIEBA = False


PUNCT_RE = re.compile(r"([，。！？；：,.!?;:])")

DEFAULT_LEXICON = [
    "自然语言处理",
    "北京语言大学",
    "非小细胞肺癌",
    "图像特征提取",
    "依存句法",
    "句法分析",
    "分词适配",
    "智能客服系统",
    "处理",
    "自然",
    "语言",
    "喜欢",
    "大学",
]

DEFAULT_THRESHOLD = -1.0
REVIEW_MARGIN = 0.25
LOW_IOU_REVIEW = 0.30


def _clean(sentence: str) -> str:
    return "".join(sentence.split())


def _split_punct(text: str) -> list[str]:
    return [chunk for chunk in PUNCT_RE.split(text) if chunk]


def character_tokens(sentence: str) -> list[str]:
    tokens: list[str] = []
    for chunk in _split_punct(_clean(sentence)):
        if PUNCT_RE.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend(list(chunk))
    return tokens


def lexicon_tokens(sentence: str, lexicon: Iterable[str] | None = None) -> list[str]:
    lex = sorted(set(lexicon or DEFAULT_LEXICON), key=len, reverse=True)
    text = _clean(sentence)
    tokens: list[str] = []
    i = 0
    while i < len(text):
        if PUNCT_RE.fullmatch(text[i]):
            tokens.append(text[i])
            i += 1
            continue
        match = None
        for item in lex:
            if item and text.startswith(item, i):
                match = item
                break
        if match:
            tokens.append(match)
            i += len(match)
        else:
            tokens.append(text[i])
            i += 1
    return tokens


def jieba_tokens(sentence: str) -> list[str]:
    if not HAS_JIEBA:
        raise RuntimeError("jieba is not installed in this environment")
    text = _clean(sentence)
    tokens: list[str] = []
    for chunk in _split_punct(text):
        if PUNCT_RE.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend(tok for tok in _jieba.cut(chunk, HMM=False) if tok.strip())
    return tokens


def boundary_positions(tokens: list[str]) -> set[int]:
    positions: set[int] = set()
    offset = 0
    for token in tokens[:-1]:
        offset += len(token)
        positions.add(offset)
    return positions


def boundary_iou(tokens_a: list[str], tokens_b: list[str]) -> float:
    a = boundary_positions(tokens_a)
    b = boundary_positions(tokens_b)
    union = a | b
    if not union:
        return 1.0
    return len(a & b) / len(union)


class LogRegBoundaryAdapter:
    """Wraps the serialized boundary classifier exported by
    scripts/export_logreg_model.py. Optional: requires joblib + scikit-learn."""

    def __init__(self, model_path: Path):
        import joblib  # deferred: only needed when the model is used

        try:
            from .experiment import predict_tokens
        except ImportError:  # standalone module (no package context)
            from ud_boundary_tokenization.experiment import predict_tokens

        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.lexicon = set(bundle["lexicon"])
        self.threshold = float(bundle.get("threshold", 0.5))
        self._predict = predict_tokens

    def tokens(self, sentence: str) -> list[str]:
        return self._predict(_clean(sentence), self.model, self.lexicon, self.threshold)


class TokenRoutingEngine:
    """Routes between a parser's native raw path and a pretokenized candidate.

    The engine reproduces the demo's probe logic and, when cached artifacts
    are available, joins the probe outcome with treebank-level route evidence
    (routing_decisions_loto.csv / main_stanza_span_las.csv).
    """

    ROUTE_RAW = "RAW"
    ROUTE_ADAPTED = "ADAPTED"
    ROUTE_REVIEW = "REVIEW"

    def __init__(
        self,
        target_treebank: str | None = None,
        boundary_source: str = "lexicon",
        threshold: float = DEFAULT_THRESHOLD,
        lexicon: Iterable[str] | None = None,
        package_root: str | Path | None = None,
    ):
        self.target_treebank = target_treebank
        self.boundary_source = boundary_source
        self.threshold = threshold
        self.lexicon = list(lexicon or DEFAULT_LEXICON)
        self._custom_sources: dict[str, Any] = {}
        self.package_root = Path(package_root) if package_root else self._find_package_root()
        self.demo_outputs = self._find_demo_outputs()
        self._logreg: LogRegBoundaryAdapter | None = None
        self._logreg_error: str | None = None
        self.treebank_profiles = self._load_treebank_profiles()
        if target_treebank and self.treebank_profiles and target_treebank not in self.treebank_profiles:
            known = ", ".join(sorted(self.treebank_profiles))
            raise ValueError(f"unknown treebank {target_treebank!r}; cached profiles: {known}")

    # ------------------------------------------------------------------ setup

    def _find_package_root(self) -> Path:
        here = Path(__file__).resolve()
        for parent in here.parents:
            if (parent / "demo_outputs").exists() or (parent / "demo_app").exists():
                return parent
        return here.parents[2]

    def _find_demo_outputs(self) -> Path | None:
        for cand in (self.package_root / "demo_outputs", self.package_root / "demo_app" / "demo_outputs"):
            if cand.exists():
                return cand
        return None

    def _load_treebank_profiles(self) -> dict[str, dict[str, float]]:
        profiles: dict[str, dict[str, float]] = {}
        if not self.demo_outputs:
            return profiles
        routes = self.demo_outputs / "routing_decisions_loto.csv"
        scores = self.demo_outputs / "main_stanza_span_las.csv"
        if routes.exists():
            with routes.open(encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    profiles[row["Treebank"]] = {
                        "mean_drift": float(row["Mean raw-minus-adapted tokens"]),
                    }
        if scores.exists():
            with scores.open(encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    name = row["Treebank"]
                    if name in profiles:
                        profiles[name]["raw_span_las"] = float(row["Raw"])
                        profiles[name]["adapted_span_las"] = float(row["S+LogReg"])
        return profiles

    @property
    def logreg(self) -> LogRegBoundaryAdapter | None:
        if self._logreg is None and self._logreg_error is None:
            model_path = (self.demo_outputs or Path(".")) / "logreg_boundary_model.joblib"
            if model_path.exists():
                try:
                    self._logreg = LogRegBoundaryAdapter(model_path)
                except Exception as exc:  # keep engine usable without sklearn
                    self._logreg_error = f"LogReg model could not be loaded: {exc}"
            else:
                self._logreg_error = (
                    "logreg_boundary_model.joblib not found; run scripts/export_logreg_model.py"
                )
        return self._logreg

    # ------------------------------------------------------------------ probes

    def available_sources(self) -> dict[str, bool]:
        return {
            "character": True,
            "lexicon": True,
            "jieba": HAS_JIEBA,
            "logreg": self.logreg is not None,
        }

    def register_source(self, name: str, tokenizer) -> None:
        """Plug in a custom boundary source.

        ``tokenizer`` is any callable mapping a sentence string to a list of
        token strings whose concatenation equals the sentence. After
        registration the source name can be used everywhere a built-in source
        is accepted (``probe``, ``probe_corpus``, ``candidate_tokens``)::

            router = TokenRoutingEngine(target_treebank="UD_Chinese-HK")
            router.register_source("my_segmenter", my_model.tokenize)
            result = router.probe_corpus(sentences, source="my_segmenter")
        """
        if not callable(tokenizer):
            raise TypeError("tokenizer must be callable: (sentence: str) -> list[str]")
        if name in {"character", "jieba", "logreg", "lexicon"}:
            raise ValueError(f"{name!r} is a built-in source name")
        self._custom_sources[name] = tokenizer

    def candidate_tokens(self, sentence: str, source: str | None = None) -> list[str]:
        source = source or self.boundary_source
        if source in self._custom_sources:
            tokens = list(self._custom_sources[source](sentence))
            if "".join(tokens) != sentence:
                raise ValueError(
                    f"custom source {source!r} must return tokens that concatenate "
                    "to the input sentence"
                )
            return tokens
        if source == "character":
            return character_tokens(sentence)
        if source == "jieba":
            return jieba_tokens(sentence)
        if source == "logreg":
            adapter = self.logreg
            if adapter is None:
                raise RuntimeError(self._logreg_error or "LogReg adapter unavailable")
            return adapter.tokens(sentence)
        return lexicon_tokens(sentence, self.lexicon)

    def probe(self, text: str, source: str | None = None) -> dict[str, Any]:
        """Probe one sentence or a short newline-separated text block."""
        sentences = [s for s in (line.strip() for line in text.splitlines()) if s]
        if not sentences:
            raise ValueError("no non-empty sentences in input text")
        raw_total = cand_total = 0
        ious: list[float] = []
        per_sentence: list[dict[str, Any]] = []
        for sentence in sentences:
            raw = character_tokens(sentence)
            cand = self.candidate_tokens(sentence, source)
            iou = boundary_iou(raw, cand)
            raw_total += len(raw)
            cand_total += len(cand)
            ious.append(iou)
            per_sentence.append(
                {
                    "sentence": sentence,
                    "raw_tokens": raw,
                    "candidate_tokens": cand,
                    "drift": len(raw) - len(cand),
                    "boundary_iou": iou,
                }
            )
        n = len(sentences)
        drift_mean = (raw_total - cand_total) / n
        iou_mean = sum(ious) / n
        route = self._route(drift_mean, iou_mean)
        result: dict[str, Any] = {
            "route": route,
            "drift": drift_mean,
            "boundary_iou": iou_mean,
            "threshold": self.threshold,
            "boundary_source": source or self.boundary_source,
            "sentences": per_sentence,
            "n_sentences": n,
        }
        if self.target_treebank and self.target_treebank in self.treebank_profiles:
            result["treebank_profile"] = {
                "treebank": self.target_treebank,
                **self.treebank_profiles[self.target_treebank],
            }
        return result

    def _route(self, drift_mean: float, iou_mean: float) -> str:
        if abs(drift_mean - self.threshold) <= REVIEW_MARGIN:
            return self.ROUTE_REVIEW
        if iou_mean < LOW_IOU_REVIEW:
            return self.ROUTE_REVIEW
        return self.ROUTE_RAW if drift_mean < self.threshold else self.ROUTE_ADAPTED

    # ------------------------------------------------------- corpus-level API

    def probe_corpus(self, sentences: Iterable[str], source: str | None = None) -> dict[str, Any]:
        """Corpus compatibility check used by the demo BYOC view."""
        sentences = [s.strip() for s in sentences if s and s.strip()]
        if not sentences:
            raise ValueError("empty corpus")
        drifts: list[float] = []
        ious: list[float] = []
        for sentence in sentences:
            raw = character_tokens(sentence)
            cand = self.candidate_tokens(sentence, source)
            drifts.append(len(raw) - len(cand))
            ious.append(boundary_iou(raw, cand))
        drift_mean = statistics.fmean(drifts)
        drift_std = statistics.pstdev(drifts) if len(drifts) > 1 else 0.0
        iou_mean = statistics.fmean(ious)
        # Degenerate case: the candidate reproduced the baseline boundaries on
        # every sentence, so there is no adaptation signal at all (typically the
        # lexicon/model has no coverage of this domain). Recommending ADAPTED
        # here would be misleading; keep the native path and flag the reason.
        no_signal = max(abs(d) for d in drifts) == 0 and min(ious) >= 0.999
        route = self.ROUTE_RAW if no_signal else self._route(drift_mean, iou_mean)
        nearest = self._nearest_treebank(drift_mean)
        return {
            "n_sentences": len(sentences),
            "boundary_source": source or self.boundary_source,
            "threshold": self.threshold,
            "drift_mean": drift_mean,
            "drift_std": drift_std,
            "drift_min": min(drifts),
            "drift_max": max(drifts),
            "boundary_iou_mean": iou_mean,
            "route": route,
            "no_adaptation_signal": no_signal,
            "low_sample": len(sentences) < 10,
            "nearest_treebank": nearest,
            "drifts": drifts,
            "ious": ious,
        }

    def _nearest_treebank(self, drift_mean: float) -> dict[str, Any] | None:
        if not self.treebank_profiles:
            return None
        name, profile = min(
            self.treebank_profiles.items(),
            key=lambda item: abs(item[1]["mean_drift"] - drift_mean),
        )
        return {
            "treebank": name,
            "distance": abs(profile["mean_drift"] - drift_mean),
            **profile,
        }

    def corpus_report_markdown(self, corpus_result: dict[str, Any], title: str = "Corpus Compatibility Report") -> str:
        r = corpus_result
        lines = [
            f"# {title}",
            "",
            "Generated by LightParseAdapter `TokenRoutingEngine.probe_corpus`. "
            "Only lightweight boundary probes were executed; no dependency parser "
            "was run on this text.",
            "",
            "| Quantity | Value |",
            "| --- | ---: |",
            f"| Sentences probed | {r['n_sentences']} |",
            f"| Boundary source | {r['boundary_source']} |",
            f"| Mean raw-minus-candidate drift | {r['drift_mean']:.4f} |",
            f"| Drift std / min / max | {r['drift_std']:.4f} / {r['drift_min']:.0f} / {r['drift_max']:.0f} |",
            f"| Mean boundary IoU vs character baseline | {r['boundary_iou_mean']:.4f} |",
            f"| Drift threshold | {r['threshold']:.2f} |",
            f"| **Route recommendation** | **{r['route']}** |",
            "",
        ]
        if r.get("no_adaptation_signal"):
            lines += [
                "> **No adaptation signal.** The candidate boundary source produced the "
                "same boundaries as the character baseline on every probed sentence, so "
                "this corpus offers no evidence for a pretokenized path. This usually "
                "means the lexicon or model has no coverage of the domain; try the "
                "LogReg or Jieba source, extend the lexicon with domain terms, or keep "
                "the parser's native tokenizer.",
                "",
            ]
        if r.get("low_sample"):
            lines += [
                f"> **Small sample (n = {r['n_sentences']}).** Corpus-level statistics are "
                "unstable below 10 sentences; treat this reading as preliminary and use "
                "the single-sentence probe for per-boundary detail.",
                "",
            ]
        nearest = r.get("nearest_treebank")
        if nearest:
            lines += [
                "## Nearest cached treebank profile",
                "",
                f"The corpus drift profile is closest to **{nearest['treebank']}** "
                f"(cached mean drift {nearest['mean_drift']:.4f}, distance {nearest['distance']:.4f}).",
            ]
            if "raw_span_las" in nearest:
                lines.append(
                    f"On that treebank the cached evidence reports raw Span-LAS "
                    f"{nearest['raw_span_las']:.4f} vs adapted {nearest['adapted_span_las']:.4f}, "
                    "which indicates how a similar boundary profile behaved for the "
                    "fixed Stanza interface."
                )
            lines.append("")
        lines += [
            "## How to read the recommendation",
            "",
            "- **RAW**: the candidate boundary source diverges from the parser-style "
            "baseline beyond the safety threshold; keep the parser's native tokenizer.",
            "- **ADAPTED**: the candidate is drift-compatible; a pretokenized parser "
            "path is worth evaluating on a labeled sample.",
            "- **REVIEW**: the signal is near the decision boundary or boundary overlap "
            "is low; inspect sentences manually before committing to either path.",
            "",
            "Treebank-level probes are proxies. Before deployment, validate the routed "
            "path on a small annotated sample of this corpus.",
        ]
        return "\n".join(lines)


__all__ = [
    "TokenRoutingEngine",
    "LogRegBoundaryAdapter",
    "character_tokens",
    "lexicon_tokens",
    "jieba_tokens",
    "boundary_iou",
    "boundary_positions",
    "DEFAULT_LEXICON",
]
