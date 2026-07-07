import argparse
import datetime
import html
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
for proxy_key in ("NO_PROXY", "no_proxy"):
    existing_proxy_exemptions = os.environ.get(proxy_key, "")
    merged_proxy_exemptions = [
        item.strip()
        for item in existing_proxy_exemptions.split(",")
        if item.strip()
    ]
    for exemption in ("127.0.0.1", "localhost"):
        if exemption not in merged_proxy_exemptions:
            merged_proxy_exemptions.append(exemption)
    os.environ[proxy_key] = ",".join(merged_proxy_exemptions)
import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

try:
    import jieba

    HAS_JIEBA = True
except Exception:
    jieba = None
    HAS_JIEBA = False


APP_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = APP_DIR.parent
DEMO_OUTPUTS = APP_DIR / "demo_outputs"
if not DEMO_OUTPUTS.exists():
    DEMO_OUTPUTS = PACKAGE_ROOT / "demo_outputs"
if not DEMO_OUTPUTS.exists():
    raise SystemExit(
        "demo_outputs/ was not found beside app.py or under the package root.\n"
        "Regenerate the cached demo artifacts first:\n"
        "    python scripts/generate_demo_report.py --root . --output-dir demo_outputs"
    )

# Live URL can be overridden at deploy time (e.g. Hugging Face Space).
LIVE_DEMO_URL = os.environ.get(
    "LIGHTPARSE_LIVE_URL",
    "https://huggingface.co/spaces/tyg979677/LightParseAdapter",
)
PACKAGE_URL = "https://github.com/tyg979677-cpu/LightParseAdapter-EMNLP2026"

# TokenRoutingEngine: canonical probe/routing logic shared with the package API.
_SRC_DIR = PACKAGE_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
try:
    from ud_boundary_tokenization.routing_engine import TokenRoutingEngine
except ImportError:  # standalone deployment: module copied beside app.py
    sys.path.insert(0, str(APP_DIR))
    from routing_engine import TokenRoutingEngine  # type: ignore

ROUTER = TokenRoutingEngine(package_root=PACKAGE_ROOT)
HAS_LOGREG = ROUTER.available_sources().get("logreg", False)

LEXICON = [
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
PUNCT_RE = re.compile(r"([，。！？；：,.!?;:])")


def read_csv(name):
    return pd.read_csv(DEMO_OUTPUTS / name)


SCORE_COLUMNS = ["Raw", "S+LogReg", "S+Jieba", "2-way", "3-way", "Gold"]


def format_score_table(df):
    out = df.copy()
    for col in SCORE_COLUMNS:
        if col in out.columns:
            values = pd.to_numeric(out[col], errors="coerce")
            out[col] = values.map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    return out


def fig_to_svg_html(fig):
    """Render a matplotlib figure as responsive inline SVG (vector, crisp at any zoom)."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    svg = buf.getvalue()
    svg = svg[svg.find("<svg") :]
    svg = re.sub(r'(<svg[^>]*?)\swidth="[^"]*"', r"\1", svg, count=1)
    svg = re.sub(r'(<svg[^>]*?)\sheight="[^"]*"', r"\1", svg, count=1)
    svg = svg.replace("<svg", '<svg style="width:100%;height:auto;display:block;"', 1)
    return f'<div class="svg-chart">{svg}</div>'


def main_result_plot():
    df = read_csv("main_stanza_span_las.csv")
    plot_df = df[~df["Treebank"].str.contains("MACRO", case=False, na=False)].copy()
    labels = plot_df["Treebank"].str.replace("UD_Chinese-", "", regex=False).tolist()
    x = list(range(len(plot_df)))
    width = 0.13
    colors = {
        "Raw": "#3f4754",
        "S+LogReg": "#0072b2",
        "S+Jieba": "#56b4e9",
        "2-way": "#009e73",
        "3-way": "#d55e00",
        "Gold": "#e69f00",
    }

    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    for i, col in enumerate(SCORE_COLUMNS):
        positions = [v + (i - 2.5) * width for v in x]
        ax.bar(positions, plot_df[col], width=width, label=col, color=colors[col])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Span-LAS", fontsize=11)
    ax.set_ylim(0, 0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Parser-tokenizer-treebank compatibility routing", fontsize=13, pad=12)
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=10)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    return fig_to_svg_html(fig)


def probe_counts_plot():
    """Grouped token-count bars per example case, rendered live from the cached probe CSV."""
    path = DEMO_OUTPUTS / "jieba_probe_examples.csv"
    if not path.exists():
        return "<div class='decision-panel compact'>Run scripts/generate_demo_report.py to regenerate cached probe examples.</div>"
    df = pd.read_csv(path, encoding="utf-8-sig").rename(
        columns={
            "Raw-minus-source tokens": "Token-count reduction vs character",
            "Boundary IoU vs character": "Boundary overlap vs character",
            "Boundary distance": "Boundary mismatch vs character",
        }
    )
    case_labels = {
        "general_nlp": "General",
        "medical_term": "Medical",
        "patent_term": "Patent",
        "classical_style": "Classical",
    }
    sources = ["Character baseline", "Lexicon adapter", "Jieba segmenter"]
    colors = {"Character baseline": "#3f4754", "Lexicon adapter": "#0072b2", "Jieba segmenter": "#009e73"}
    cases = [c for c in case_labels if c in set(df["Case"])]
    x = list(range(len(cases)))
    width = 0.24

    fig, ax = plt.subplots(figsize=(9.8, 3.4))
    for i, source in enumerate(sources):
        counts = [
            int(df[(df["Case"] == case) & (df["Boundary source"] == source)]["Token count"].iloc[0])
            for case in cases
        ]
        positions = [v + (i - 1) * width for v in x]
        bars = ax.bar(positions, counts, width=width, label=source, color=colors[source])
        ax.bar_label(bars, fontsize=9, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels([case_labels[c] for c in cases], fontsize=11)
    ax.set_ylabel("Token count", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Boundary-probe token counts by domain and boundary source", fontsize=12, pad=10)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=10)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    return fig_to_svg_html(fig)


def diagnostics_table():
    df = read_csv("parser_interface_diagnostics.csv").copy()
    df["Risk note"] = df.apply(
        lambda r: "CANDIDATE LOSS" if float(r["Fixed candidate"]) < float(r["Native parser"]) else "No candidate loss",
        axis=1,
    )
    return df

def diagnostics_html():
    df = diagnostics_table()
    adapted_loss = int((df["Risk note"] == "CANDIDATE LOSS").sum())
    best_routed = float(df["Routed policy"].max())
    rows = []
    for _, row in df.iterrows():
        risk = str(row["Risk note"])
        risk_class = "risk-loss" if risk == "CANDIDATE LOSS" else "risk-ok"
        rows.append(
            "<tr>"
            f"<td class='interface'>{html.escape(str(row['Condition']))}</td>"
            f"<td class='score'>{float(row['Native parser']):.4f}</td>"
            f"<td class='score'>{float(row['Fixed candidate']):.4f}</td>"
            f"<td class='score routed-score'>{float(row['Routed policy']):.4f}</td>"
            f"<td class='score'>{float(row['Gold upper']):.4f}</td>"
            f"<td class='risk'><span class='risk-pill {risk_class}'>{html.escape(risk)}</span></td>"
            f"<td class='interpretation'>{html.escape(str(row['Interpretation']))}</td>"
            "</tr>"
        )
    return f"""
<section class="diagnostics-panel">
  <div class="diagnostics-summary">
    <div><span>Parser interfaces</span><b>{len(df)}</b><em>cached</em></div>
    <div><span>Candidate-loss cases</span><b>{adapted_loss}</b><em>requires routing</em></div>
    <div><span>Best routed Span-LAS</span><b>{best_routed:.4f}</b><em>diagnostic</em></div>
    <div><span>Policy</span><b>parser-aware</b><em>not blind adaptation</em></div>
  </div>
  <table class="diagnostics-table">
    <thead>
      <tr>
        <th class="interface">Condition</th>
        <th class="score">Native</th>
        <th class="score">Fixed</th>
        <th class="score">Routed</th>
        <th class="score">Gold upper</th>
        <th class="risk">Risk</th>
        <th class="interpretation">Interpretation</th>
      </tr>
    </thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  <p class="diagnostics-note">Rows marked <span class="risk-pill risk-loss">CANDIDATE LOSS</span> show that fixed pretokenization must remain parser-aware. The table uses cached artifacts and does not execute parser models on user input.</p>
</section>
"""

def route_decision(treebank, threshold):
    routes = read_csv("routing_decisions_loto.csv")
    row = routes[routes["Treebank"] == treebank].iloc[0]
    drift = float(row["Mean raw-minus-adapted tokens"])
    selected = "raw" if drift < threshold else "adapted"

    scores = read_csv("main_stanza_span_las.csv")
    score_row = scores[scores["Treebank"] == treebank].iloc[0]
    raw = float(score_row["Raw"])
    adapted = float(score_row["S+LogReg"])
    routed = raw if selected == "raw" else adapted

    explanation = (
        "The raw path is recommended because the drift is below the selected threshold, "
        "which flags higher risk from external boundaries."
        if selected == "raw"
        else "The adapted path is recommended because the drift is above the selected threshold, "
        "so external boundaries are treated as compatible."
    )

    badge = "route-raw" if selected == "raw" else "route-adapted"
    return f"""
<div class="decision-panel">
  <div class="decision-head">
    <span class="eyebrow">Target treebank</span>
    <strong>{treebank}</strong>
    <span class="route-badge {badge}">{selected.upper()}</span>
  </div>
  <div class="decision-grid">
    <div><span>Raw Span-LAS</span><b>{raw:.4f}</b></div>
    <div><span>S+LogReg Span-LAS</span><b>{adapted:.4f}</b></div>
    <div><span>2-way route Span-LAS</span><b>{routed:.4f}</b></div>
    <div><span>Drift threshold</span><b>{threshold:.2f}</b></div>
  </div>
  <p><b>Mean raw-minus-adapted tokens:</b> {drift:.4f}</p>
  <p>{explanation}</p>
</div>
"""


def clean_sentence(sentence):
    return "".join(sentence.split())


def raw_probe_tokens(sentence):
    chunks = [c for c in PUNCT_RE.split(clean_sentence(sentence)) if c]
    tokens = []
    for chunk in chunks:
        if PUNCT_RE.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend(list(chunk))
    return tokens


def adapted_probe_tokens(sentence):
    text = clean_sentence(sentence)
    tokens = []
    i = 0
    while i < len(text):
        if PUNCT_RE.fullmatch(text[i]):
            tokens.append(text[i])
            i += 1
            continue
        match = None
        for item in sorted(LEXICON, key=len, reverse=True):
            if text.startswith(item, i):
                match = item
                break
        if match:
            tokens.append(match)
            i += len(match)
        else:
            tokens.append(text[i])
            i += 1
    return tokens


BOUNDARY_SOURCE_HELP = {
    "Character baseline": "A transparent lower-boundary hypothesis that keeps most Chinese characters separate.",
    "Lexicon adapter": "A lightweight domain-lexicon adapter that groups known Chinese terms without training a parser.",
    "LogReg adapter": "The learned logistic-regression boundary adapter from the paper, trained on gold UD tokenization; runs live in the probe.",
    "Jieba segmenter": "An off-the-shelf Chinese segmenter used as an additional boundary hypothesis, not as a parser or tokenizer-ranking baseline.",
}

SOURCE_TO_ENGINE = {
    "Character baseline": "character",
    "Lexicon adapter": "lexicon",
    "LogReg adapter": "logreg",
    "Jieba segmenter": "jieba",
}

AVAILABLE_SOURCES = [
    name
    for name in BOUNDARY_SOURCE_HELP
    if name != "LogReg adapter" or HAS_LOGREG
]


def jieba_probe_tokens(sentence):
    text = clean_sentence(sentence)
    if not text:
        return []
    if not HAS_JIEBA:
        return adapted_probe_tokens(sentence)
    tokens = []
    for chunk in PUNCT_RE.split(text):
        if not chunk:
            continue
        if PUNCT_RE.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend([tok for tok in jieba.cut(chunk, HMM=False) if tok.strip()])
    return tokens


def logreg_probe_tokens(sentence):
    if not HAS_LOGREG:
        return adapted_probe_tokens(sentence)
    return ROUTER.candidate_tokens(sentence, "logreg")


def tokens_for_source(sentence, boundary_source):
    if boundary_source == "Character baseline":
        return raw_probe_tokens(sentence)
    if boundary_source == "Jieba segmenter":
        return jieba_probe_tokens(sentence)
    if boundary_source == "LogReg adapter":
        return logreg_probe_tokens(sentence)
    return adapted_probe_tokens(sentence)


def format_tokens(tokens):
    return " / ".join(html.escape(tok) for tok in tokens)


def boundary_positions(tokens):
    positions = set()
    offset = 0
    for token in tokens[:-1]:
        offset += len(token)
        positions.add(offset)
    return positions


def boundary_probe(sentences, boundary_source, threshold):
    lines = [s.strip() for s in sentences.splitlines() if s.strip()]
    if not lines:
        return "<div class='decision-panel compact'>Enter one or more Chinese sentences, one sentence per line.</div>"

    reports = []
    source_totals = {source: {"tokens": 0, "boundaries": set()} for source in AVAILABLE_SOURCES}
    total_raw = total_adapted = 0
    all_raw_boundaries = set()
    all_adapted_boundaries = set()
    global_offset = 0

    for idx, sentence in enumerate(lines, 1):
        raw = raw_probe_tokens(sentence)
        adapted = tokens_for_source(sentence, boundary_source)
        raw_b = {p + global_offset for p in boundary_positions(raw)}
        adapted_b = {p + global_offset for p in boundary_positions(adapted)}
        total_raw += len(raw)
        total_adapted += len(adapted)
        all_raw_boundaries |= raw_b
        all_adapted_boundaries |= adapted_b
        sentence_source_rows = []
        for source in AVAILABLE_SOURCES:
            source_tokens = tokens_for_source(sentence, source)
            source_b = {p + global_offset for p in boundary_positions(source_tokens)}
            source_totals[source]["tokens"] += len(source_tokens)
            source_totals[source]["boundaries"] |= source_b
            selected_class = " selected-source" if source == boundary_source else ""
            sentence_source_rows.append(
                "<tr>"
                f"<td class='source-name{selected_class}'>{html.escape(source)}</td>"
                f"<td>{len(source_tokens)}</td>"
                f"<td><code>{format_tokens(source_tokens)}</code></td>"
                "</tr>"
            )
        global_offset += len(clean_sentence(sentence)) + 1
        reports.append(
            "<article class='probe-sentence'>"
            f"<h4>{idx}. {html.escape(sentence)}</h4>"
            f"<p><span>Raw parser-style probe</span><code>{format_tokens(raw)}</code></p>"
            "<table class='probe-source-table'>"
            "<thead><tr><th>Boundary source</th><th>Tokens</th><th>Token sequence</th></tr></thead>"
            f"<tbody>{''.join(sentence_source_rows)}</tbody>"
            "</table>"
            "</article>"
        )

    union = all_raw_boundaries | all_adapted_boundaries
    inter = all_raw_boundaries & all_adapted_boundaries
    boundary_iou = len(inter) / len(union) if union else 1.0
    jaccard_distance = 1.0 - boundary_iou
    drift = total_raw - total_adapted
    route = "RAW" if drift < threshold else "ADAPTED"
    source_note = BOUNDARY_SOURCE_HELP.get(boundary_source, BOUNDARY_SOURCE_HELP["Lexicon adapter"])
    fallback = " Jieba is unavailable in this environment, so the demo falls back to the lexicon adapter." if boundary_source == "Jieba segmenter" and not HAS_JIEBA else ""
    explanation = (
        "The raw path is safer under the selected threshold because the candidate boundary source changes token counts less than the route requires."
        if route == "RAW"
        else "The adapted path is recommended under the selected threshold because the candidate boundary source provides a sufficiently different boundary hypothesis."
    )
    comparison_rows = []
    for source, values in source_totals.items():
        source_boundaries = values["boundaries"]
        source_union = all_raw_boundaries | source_boundaries
        source_inter = all_raw_boundaries & source_boundaries
        source_iou = len(source_inter) / len(source_union) if source_union else 1.0
        source_drift = total_raw - values["tokens"]
        selected_class = " selected-source" if source == boundary_source else ""
        comparison_rows.append(
            "<tr>"
            f"<td class='source-name{selected_class}'>{html.escape(source)}</td>"
            f"<td>{values['tokens']}</td>"
            f"<td>{source_drift:.2f}</td>"
            f"<td>{source_iou:.3f}</td>"
            f"<td>{1.0 - source_iou:.3f}</td>"
            "</tr>"
        )

    return f"""
<section class="probe-panel">
  <div class="decision-head">
    <span class="eyebrow">Boundary source</span>
    <strong>{html.escape(boundary_source)}</strong>
    <span class="route-badge {'route-raw' if route == 'RAW' else 'route-adapted'}">{route}</span>
  </div>
  <div class="decision-grid">
    <div><span>Raw tokens</span><b>{total_raw}</b></div>
    <div><span>Candidate tokens</span><b>{total_adapted}</b></div>
    <div><span>Raw-minus-candidate drift</span><b>{drift:.2f}</b></div>
    <div><span>Boundary IoU</span><b>{boundary_iou:.3f}</b></div>
  </div>
  <p><b>Boundary Jaccard distance:</b> {jaccard_distance:.3f}. {html.escape(explanation)}</p>
  <p><b>Source role:</b> {html.escape(source_note + fallback)} The probe exposes boundary hypotheses for routing; it does not rank tokenizers or execute a dependency parser on private user text.</p>
  <table class="probe-summary-table">
    <thead><tr><th>Boundary source</th><th>Tokens</th><th>Token-count reduction vs character</th><th>Boundary overlap vs character</th><th>Boundary mismatch vs character</th></tr></thead>
    <tbody>{''.join(comparison_rows)}</tbody>
  </table>
  <div class="probe-list">{''.join(reports)}</div>
</section>
"""

BYOC_MIN_SENTENCES = 1
BYOC_MAX_SENTENCES = 500


def _byoc_collect_sentences(pasted_text, uploaded_file):
    sentences = []
    if uploaded_file:
        try:
            text = Path(uploaded_file).read_text(encoding="utf-8", errors="replace")
            sentences.extend(line.strip() for line in text.splitlines() if line.strip())
        except Exception:
            pass
    if pasted_text:
        sentences.extend(line.strip() for line in pasted_text.splitlines() if line.strip())
    # de-duplicate while keeping order
    seen = set()
    unique = []
    for sentence in sentences:
        if sentence not in seen:
            seen.add(sentence)
            unique.append(sentence)
    return unique[:BYOC_MAX_SENTENCES]


def corpus_compatibility_check(pasted_text, uploaded_file, boundary_source, threshold):
    """BYOC: run the full boundary-probe pipeline on a user corpus and return
    a route recommendation plus a downloadable per-corpus report."""
    sentences = _byoc_collect_sentences(pasted_text, uploaded_file)
    if not sentences:
        return (
            "<div class='decision-panel compact'>Paste or upload at least one Chinese sentence "
            f"(one per line; up to {BYOC_MAX_SENTENCES} are analyzed).</div>",
            None,
            None,
        )
    source_key = SOURCE_TO_ENGINE.get(boundary_source, "lexicon")
    if source_key == "character":
        return (
            "<div class='decision-panel compact'>Choose a candidate boundary source other than the character "
            "baseline: the corpus check compares a candidate against the character-level raw probe.</div>",
            None,
            None,
        )
    ROUTER.threshold = float(threshold)
    try:
        result = ROUTER.probe_corpus(sentences, source=source_key)
    except RuntimeError as exc:
        return f"<div class='decision-panel compact'>{html.escape(str(exc))}</div>", None, None

    # most divergent sentences: useful for manual review
    scored = sorted(
        zip(sentences, result["drifts"], result["ious"]),
        key=lambda item: (item[2], -abs(item[1])),
    )[:5]

    def _cand_preview(sentence):
        try:
            tokens = ROUTER.candidate_tokens(sentence, source_key)
            preview = " / ".join(tokens)
            return preview if len(preview) <= 60 else preview[:60] + "…"
        except Exception:
            return ""

    divergent_rows = "".join(
        "<tr>"
        f"<td>{html.escape(s if len(s) <= 40 else s[:40] + '…')}</td>"
        f"<td>{html.escape(_cand_preview(s))}</td>"
        f"<td>{d:+.0f}</td><td>{i:.3f}</td>"
        "</tr>"
        for s, d, i in scored
    )

    nearest = result.get("nearest_treebank")
    nearest_html = ""
    if nearest:
        cached_note = ""
        if "raw_span_las" in nearest:
            cached_note = (
                f" Cached evidence there: raw Span-LAS {nearest['raw_span_las']:.4f} vs "
                f"adapted {nearest['adapted_span_las']:.4f}."
            )
        nearest_html = (
            f"<p><b>Nearest cached treebank profile:</b> {html.escape(nearest['treebank'])} "
            f"(mean drift {nearest['mean_drift']:.4f}, distance {nearest['distance']:.4f}).{cached_note}</p>"
        )

    route = result["route"]
    badge_class = {"RAW": "route-raw", "ADAPTED": "route-adapted"}.get(route, "route-raw")
    route_help = {
        "RAW": "Keep the parser's native tokenizer for this corpus.",
        "ADAPTED": "A pretokenized parser path is worth evaluating on a labeled sample of this corpus.",
        "REVIEW": "The signal is near the decision boundary or boundary overlap is low; inspect the flagged sentences before committing.",
    }[route]
    if result.get("no_adaptation_signal"):
        route_help = (
            "No adaptation signal: the candidate produced the same boundaries as the character baseline "
            "on every sentence, so this corpus offers no evidence for a pretokenized path. This usually "
            "means the selected source has no coverage of your domain — try the LogReg or Jieba source, "
            "or extend the lexicon with domain terms; keep the parser's native tokenizer for now."
        )
    caveats = ""
    if result.get("low_sample"):
        caveats = (
            f"<p><b>Small sample (n = {result['n_sentences']}):</b> corpus-level statistics are unstable "
            "below 10 sentences; treat this as a preliminary reading. For individual sentences, the "
            "single-sentence probe above gives per-boundary detail.</p>"
        )

    report_md = ROUTER.corpus_report_markdown(result)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(tempfile.gettempdir()) / f"lightparse_corpus_report_{stamp}.md"
    report_path.write_text(report_md, encoding="utf-8")

    # One-click deployment config: the decision plus the exact snippet that
    # reproduces it through the packaged TokenRoutingEngine API.
    nearest_tb = (result.get("nearest_treebank") or {}).get("treebank")
    config = {
        "tool": "LightParseAdapter",
        "generated_at": stamp,
        "route": result["route"],
        "boundary_source": source_key,
        "count_drift_threshold": result["threshold"],
        "corpus_profile": {
            "n_sentences": result["n_sentences"],
            "drift_mean": round(result["drift_mean"], 4),
            "drift_std": round(result["drift_std"], 4),
            "boundary_iou_mean": round(result["boundary_iou_mean"], 4),
            "no_adaptation_signal": bool(result.get("no_adaptation_signal")),
            "nearest_cached_treebank": nearest_tb,
        },
        "integration_python": (
            "from ud_boundary_tokenization import TokenRoutingEngine\n"
            f"router = TokenRoutingEngine(target_treebank={nearest_tb!r}, "
            f"boundary_source={source_key!r}, threshold={result['threshold']})\n"
            "result = router.probe_corpus(sentences)  # route, drift, boundary_iou"
        ),
    }
    config_path = Path(tempfile.gettempdir()) / f"lightparse_config_{stamp}.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    panel = f"""
<section class="probe-panel">
  <div class="decision-head">
    <span class="eyebrow">Corpus compatibility check</span>
    <strong>{result['n_sentences']} sentences · {html.escape(boundary_source)}</strong>
    <span class="route-badge {badge_class}">{route}</span>
  </div>
  <div class="decision-grid">
    <div><span>Mean drift (raw − candidate)</span><b>{result['drift_mean']:.3f}</b></div>
    <div><span>Drift std</span><b>{result['drift_std']:.3f}</b></div>
    <div><span>Mean boundary IoU</span><b>{result['boundary_iou_mean']:.3f}</b></div>
    <div><span>Threshold</span><b>{result['threshold']:.2f}</b></div>
  </div>
  <p><b>Recommendation:</b> {html.escape(route_help)}</p>
  {caveats}
  {nearest_html}
  <p>Only lightweight boundary probes ran on this text; no dependency parser was executed and the corpus is not stored server-side.</p>
  <table class="probe-summary-table">
    <thead><tr><th>Lowest-overlap sentences (manual review first)</th><th>Candidate segmentation</th><th>Drift</th><th>IoU</th></tr></thead>
    <tbody>{divergent_rows}</tbody>
  </table>
  <p><i>Drift</i> = character count − candidate token count for the sentence (positive means the candidate
  merged characters into words; 0 means it stayed at the character level).
  <i>IoU</i> = boundary overlap between the candidate segmentation and the character baseline
  (1.000 = identical to the baseline, lower = more divergent).</p>
</section>
"""
    return panel, str(report_path), str(config_path)


def report_markdown():
    report = DEMO_OUTPUTS / "compatibility_report.md"
    if report.exists():
        return report.read_text(encoding="utf-8")
    return "compatibility_report.md was not found. Run bash scripts/run_demo_toolkit.sh first."


def jieba_probe_table():
    path = DEMO_OUTPUTS / "jieba_probe_examples.csv"
    columns = [
        "Case",
        "Sentence",
        "Boundary source",
        "Token count",
        "Token-count reduction vs character",
        "Boundary overlap vs character",
        "Boundary mismatch vs character",
        "Tokens",
    ]
    if not path.exists():
        return pd.DataFrame(
            [
                {
                    "Case": "missing_artifact",
                    "Sentence": "Run scripts/generate_demo_report.py to regenerate cached probe examples.",
                    "Boundary source": "Jieba segmenter",
                    "Token count": "",
                    "Token-count reduction vs character": "",
                    "Boundary overlap vs character": "",
                    "Boundary mismatch vs character": "",
                    "Tokens": "",
                }
            ],
            columns=columns,
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    # Older cached CSVs used different column names; map them forward so a
    # stale artifact degrades gracefully instead of crashing the app.
    legacy_renames = {
        "Raw-minus-source tokens": "Token-count reduction vs character",
        "Boundary IoU vs character": "Boundary overlap vs character",
        "Boundary distance": "Boundary mismatch vs character",
    }
    df = df.rename(columns={k: v for k, v in legacy_renames.items() if k in df.columns})
    for col in ["Boundary overlap vs character", "Boundary mismatch vs character"]:
        if col in df.columns:
            df[col] = df[col].map(lambda value: f"{float(value):.4f}")
    return df[[c for c in columns if c in df.columns]]


def report_overview_html():
    main = read_csv("main_stanza_span_las.csv")
    macro = main[main["Treebank"].str.contains("MACRO", case=False, na=False)].iloc[0]
    gain = float(macro["3-way"]) - float(macro["Raw"])
    diagnostics = diagnostics_table()
    adapted_loss = int((diagnostics["Risk note"] == "CANDIDATE LOSS").sum())
    artifact_count = len(list(DEMO_OUTPUTS.glob("*")))
    return f"""
<section class="report-hero">
  <div>
    <span class="eyebrow">Cached compatibility report</span>
    <h2>Reproducible parser-tokenizer evidence</h2>
    <p>This report packages the routing result, parser-interface diagnostics, and cached artifacts used by the demo. It is designed for quick reviewer inspection before running the reproduction scripts.</p>
  </div>
  <div class="report-chip">Markdown report + cached CSV outputs</div>
</section>
<section class="report-grid">
  <div class="report-card blue"><span>Macro 3-way Span-LAS</span><b>{float(macro['3-way']):.4f}</b><p>System-level routed path over five Chinese UD treebanks.</p></div>
  <div class="report-card green"><span>Gain over raw path</span><b>{gain:+.4f}</b><p>Macro improvement from adaptive routing rather than blind adaptation.</p></div>
  <div class="report-card amber"><span>Candidate-loss warnings</span><b>{adapted_loss}</b><p>Parser-dependent cases that justify diagnostic safeguards.</p></div>
  <div class="report-card slate"><span>Cached artifacts</span><b>{artifact_count}</b><p>CSV, JSON, and Markdown outputs bundled for reproducibility.</p></div>
</section>
<section class="quick-check">
  <h3>Reviewer quick check</h3>
  <div class="check-grid">
    <div><b>Public demo</b><span>{LIVE_DEMO_URL}</span></div>
    <div><b>Package URL</b><span>{PACKAGE_URL}</span></div>
    <div><b>Input policy</b><span>Cached parser artifacts; private text runs only the lightweight boundary probe.</span></div>
    <div><b>Integration surface</b><span>Browser demo plus API-ready boundary_probe handler exposed by Gradio.</span></div>
  </div>
</section>
"""

def deploy_html():
    return f"""
<section class="deploy-hero">
  <div>
    <span class="eyebrow">Deployment and integration</span>
    <h2>Use LightParseAdapter as a demo, a package, and a boundary-probe API</h2>
    <p>The public page is the reviewer-facing workbench. The reusable artifact is the package: it contains cached evidence, scripts, figures, and the API-ready <code>boundary_probe</code> handler for parser-pipeline integration.</p>
    <div class="deploy-actions">
      <a class="deploy-link primary" href="{PACKAGE_URL}" target="_blank" rel="noreferrer">Package and API code</a>
      <a class="deploy-link secondary" href="{LIVE_DEMO_URL}" target="_blank" rel="noreferrer">Public reviewer demo</a>
      <span class="deploy-code">api_name="boundary_probe"</span>
    </div>
  </div>
</section>
<section class="deploy-grid">
  <div class="deploy-card">
    <b>Reviewer demo</b>
    <p>Serves cached parser evidence, routing decisions, diagnostics, and report views. It does not rerun heavyweight parser models on user input.</p>
  </div>
  <div class="deploy-card">
    <b>Boundary-probe interface</b>
    <p>Compares character-level, lexicon-based, and Jieba boundary hypotheses for concrete input text, then exposes token-count drift and boundary overlap.</p>
  </div>
  <div class="deploy-card">
    <b>Reproduction package</b>
    <p>Includes scripts, cached outputs, figures, and source code so users can audit the evidence without relying on the public server.</p>
  </div>
  <div class="deploy-card">
    <b>Privacy boundary</b>
    <p>User text is processed only by the lightweight boundary probe. The public demo is designed for inspection and integration planning, not private corpus parsing.</p>
  </div>
</section>
<section class="deploy-command">
  <div class="command-head">
    <span class="eyebrow">Launch commands</span>
    <h3>Run locally for testing, or expose the same service for review</h3>
    <p>These commands start the cached-evidence demo. They do not rerun parser models; user text only reaches the lightweight boundary probe.</p>
  </div>
  <div class="command-grid">
    <article class="command-card">
      <b>Local run (any OS, from the package root)</b>
      <pre><code>pip install -r requirements_demo.txt
python scripts/export_logreg_model.py   # optional: enables the LogReg probe
python demo_app/app.py
# open http://127.0.0.1:7862</code></pre>
    </article>
    <article class="command-card">
      <b>API integration (three lines)</b>
      <pre><code>from ud_boundary_tokenization import TokenRoutingEngine
router = TokenRoutingEngine(target_treebank="UD_Chinese-HK")
result = router.probe(text)  # route, drift, boundary_iou</code></pre>
    </article>
  </div>
  <p class="deploy-note">The public instance is hosted as a Hugging Face Space; the same app runs locally with the commands above. Keep the paper Availability URL synchronized with the deployed endpoint.</p>
</section>
"""

CUSTOM_CSS = """
.gradio-container {
  max-width: 1200px !important;
  background: #f6f8fb;
  color: #172033;
}
.main {
  background: #f6f8fb;
}
#hero {
  background: #ffffff;
  border: 1px solid #d9e2ee;
  border-left: 5px solid #0072b2;
  border-radius: 8px;
  color: #172033;
  padding: 18px 22px;
  margin: 8px 0 14px 0;
  box-shadow: 0 14px 30px rgba(31, 45, 61, 0.08);
}
#hero .topline {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}
#hero .brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  letter-spacing: 0;
}
#hero .brand-mark {
  width: 28px;
  height: 28px;
  border-radius: 7px;
  background: linear-gradient(135deg, #0072b2, #009e73);
  display: inline-block;
}
#hero .status {
  color: #31556d;
  background: #eef7fb;
  border: 1px solid #cfe8f4;
  border-radius: 999px;
  padding: 5px 10px;
  font-size: 12px;
}
#hero h1 {
  color: #172033;
  font-size: 28px;
  line-height: 1.15;
  margin: 0 0 8px 0;
  letter-spacing: 0;
}
#hero p {
  color: #4a5a6a;
  font-size: 15px;
  line-height: 1.5;
  margin: 0;
  max-width: 980px;
}
#metric-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin: 0 0 14px 0;
}
.metric-card {
  background: #ffffff;
  border: 1px solid #dbe4ef;
  border-radius: 8px;
  padding: 12px 14px;
}
.metric-card span {
  display: block;
  color: #667789;
  font-size: 12px;
  margin-bottom: 6px;
}
.metric-card b {
  color: #172033;
  font-size: 20px;
  line-height: 1;
}
.metric-card em {
  color: #009e73;
  font-style: normal;
  font-size: 12px;
  margin-left: 6px;
}
#footer-note {
  font-size: 0.92rem;
  color: #475569;
  border-top: 1px solid #dbeafe;
  padding-top: 10px;
}
.footer, footer {
  display: none !important;
}
.table-wrap, .dataframe, table {
  border-color: #dbeafe !important;
}
.block, .form, .panel {
  border-radius: 8px !important;
}
.tab-nav {
  border-bottom: 1px solid #d9e2ee !important;
}
textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.tab-nav button.selected {
  color: #0072b2 !important;
  border-color: #0072b2 !important;
  font-weight: 650 !important;
}
.decision-panel {
  background: #ffffff;
  border: 1px solid #d9e2ee;
  border-radius: 8px;
  padding: 14px 16px;
  box-shadow: 0 10px 24px rgba(31, 45, 61, 0.06);
}
.decision-panel.compact {
  margin-bottom: 12px;
}
.decision-head {
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  margin-bottom: 12px;
}
.decision-head strong {
  color: #172033;
  font-size: 16px;
}
.eyebrow {
  color: #667789;
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: .04em;
}
.route-badge {
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 700;
}
.route-raw {
  color: #2c3542;
  background: #eef1f4;
  border: 1px solid #d5dce5;
}
.route-adapted {
  color: #00664b;
  background: #e7f6f0;
  border: 1px solid #bde5d5;
}
.decision-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 10px;
}
.decision-grid div {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 8px;
  padding: 10px 12px;
}
.decision-grid span {
  display: block;
  color: #667789;
  font-size: 12px;
  margin-bottom: 4px;
}
.decision-grid b {
  color: #172033;
  font-size: 18px;
}
.diagnostics-panel {
  background: #ffffff;
  border: 1px solid #d9e2ee;
  border-radius: 8px;
  padding: 16px;
  box-shadow: 0 10px 24px rgba(31, 45, 61, 0.05);
}
.diagnostics-summary {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.diagnostics-summary div {
  background: #f8fafc;
  border: 1px solid #e1e9f3;
  border-radius: 8px;
  padding: 10px 12px;
}
.diagnostics-summary span,
.report-card span {
  display: block;
  color: #667789;
  font-size: 12px;
  margin-bottom: 5px;
}
.diagnostics-summary b {
  color: #172033;
  font-size: 19px;
  line-height: 1;
}
.diagnostics-summary em {
  display: block;
  color: #0072b2;
  font-style: normal;
  font-size: 11px;
  margin-top: 4px;
}
.diagnostics-table {
  width: 100%;
  table-layout: fixed;
  border-collapse: separate;
  border-spacing: 0;
  border: 1px solid #dbe4ef;
  border-radius: 8px;
  overflow: hidden;
  background: #ffffff;
}
.diagnostics-table th,
.diagnostics-table td {
  padding: 10px 11px;
  border-bottom: 1px solid #e6edf5;
  color: #263447;
  font-size: 13px;
  line-height: 1.35;
  vertical-align: top;
}
.diagnostics-table th {
  background: #f1f6fb;
  color: #172033;
  font-weight: 700;
}
.diagnostics-table tr:last-child td { border-bottom: 0; }
.diagnostics-table .interface { width: 17%; }
.diagnostics-table .score {
  width: 8%;
  white-space: nowrap;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.diagnostics-table .routed-score { color: #00664b; font-weight: 700; }
.diagnostics-table .risk { width: 13%; }
.diagnostics-table .interpretation { width: 38%; }
.risk-pill {
  display: inline-block;
  border-radius: 999px;
  padding: 3px 8px;
  font-size: 11px;
  font-weight: 700;
  white-space: nowrap;
}
.risk-ok { color: #00664b; background: #e7f6f0; border: 1px solid #bde5d5; }
.risk-loss { color: #8a4f00; background: #fff3d8; border: 1px solid #f4cf7a; }
.diagnostics-note { color: #475569; margin: 12px 2px 0 2px; font-size: 13px; }
.report-hero {
  display: flex;
  justify-content: space-between;
  gap: 18px;
  align-items: flex-start;
  background: linear-gradient(135deg, #f0f8ff, #ffffff);
  border: 1px solid #cfe1f1;
  border-left: 5px solid #0072b2;
  border-radius: 8px;
  padding: 18px 20px;
  margin-bottom: 14px;
}
.report-hero h2 { color: #172033; font-size: 24px; line-height: 1.2; margin: 4px 0 8px 0; }
.report-hero p { color: #4a5a6a; font-size: 14px; line-height: 1.55; max-width: 820px; margin: 0; }
.report-chip { color: #31556d; background: #ffffff; border: 1px solid #cfe8f4; border-radius: 999px; padding: 6px 12px; font-size: 12px; white-space: nowrap; }
.report-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px; }
.report-card { border-radius: 8px; padding: 14px; border: 1px solid #dbe4ef; background: #ffffff; }
.report-card b { display: block; color: #172033; font-size: 24px; line-height: 1; margin-bottom: 8px; font-variant-numeric: tabular-nums; }
.report-card p { color: #506174; font-size: 12px; line-height: 1.45; margin: 0; }
.report-card.blue { background: #eef7fb; border-color: #c8e2f3; }
.report-card.green { background: #ecf8f3; border-color: #c6e9d9; }
.report-card.amber { background: #fff7e6; border-color: #f2d38a; }
.report-card.slate { background: #f7f9fc; border-color: #dbe4ef; }

.probe-panel {
  background: #ffffff;
  border: 1px solid #d9e2ee;
  border-radius: 8px;
  padding: 14px 16px;
  box-shadow: 0 10px 24px rgba(31, 45, 61, 0.06);
}
.probe-list {
  display: grid;
  grid-template-columns: 1fr;
  gap: 10px;
  margin-top: 12px;
}
.probe-sentence {
  background: #f8fafc;
  border: 1px solid #e1e9f3;
  border-radius: 8px;
  padding: 10px 12px;
}
.probe-sentence h4 {
  color: #172033;
  margin: 0 0 8px 0;
  font-size: 14px;
}
.probe-sentence p {
  margin: 7px 0;
}
.probe-sentence span {
  display: block;
  color: #667789;
  font-size: 12px;
  margin-bottom: 4px;
}
.probe-sentence code {
  display: block;
  white-space: normal;
  word-break: break-word;
  color: #263447;
  background: #ffffff;
  border: 1px solid #dbe4ef;
  border-radius: 6px;
  padding: 7px 8px;
}
.probe-source-table,
.probe-summary-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  border: 1px solid #dbe4ef;
  border-radius: 8px;
  overflow: hidden;
  background: #ffffff;
  margin-top: 10px;
}
.probe-source-table th,
.probe-source-table td,
.probe-summary-table th,
.probe-summary-table td {
  padding: 8px 10px;
  border-bottom: 1px solid #e6edf5;
  color: #263447;
  font-size: 12.5px;
  line-height: 1.35;
  vertical-align: top;
}
.probe-source-table th,
.probe-summary-table th {
  background: #eef7fb;
  color: #172033;
  font-weight: 700;
  text-align: left;
}
.probe-source-table tr:last-child td,
.probe-summary-table tr:last-child td {
  border-bottom: 0;
}
.probe-source-table code {
  margin: 0;
  font-size: 12px;
}
.source-name {
  width: 150px;
  font-weight: 650;
}
.selected-source {
  color: #00664b !important;
}
.quick-check {
  background: #ffffff;
  border: 1px solid #d9e2ee;
  border-radius: 8px;
  padding: 14px;
  margin-bottom: 14px;
}
.quick-check h3 {
  color: #172033;
  font-size: 17px;
  margin: 0 0 10px 0;
}
.check-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}
.check-grid div {
  background: #f8fafc;
  border: 1px solid #e1e9f3;
  border-radius: 8px;
  padding: 10px 12px;
}
.check-grid b,
.check-grid span {
  display: block;
}
.check-grid b {
  color: #172033;
  font-size: 13px;
  margin-bottom: 4px;
}
.check-grid span {
  color: #506174;
  font-size: 12px;
  line-height: 1.4;
  word-break: break-word;
}
.deploy-hero {
  background: linear-gradient(135deg, #f8fbff 0%, #eaf5fb 100%);
  border: 1px solid #d7e5ef;
  border-radius: 8px;
  padding: 22px 24px;
  margin-bottom: 16px;
}
.deploy-hero h2 {
  margin: 6px 0 10px;
  color: #172033;
}
.deploy-link {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 8px 12px;
  border-radius: 7px;
  border: 1px solid #0b83bd;
  color: #0b6fa4;
  text-decoration: none;
  background: #ffffff;
  font-weight: 700;
}
.deploy-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin-top: 12px;
}
.deploy-link.primary {
  color: #ffffff;
  background: #0072b2;
  border-color: #0072b2;
}
.deploy-link.secondary {
  color: #0b6fa4;
  background: #ffffff;
}
.deploy-code {
  display: inline-flex;
  align-items: center;
  min-height: 34px;
  border-radius: 7px;
  padding: 7px 10px;
  background: #111827;
  color: #e5edf6;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
}
.deploy-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}
.deploy-card {
  background: #ffffff;
  border: 1px solid #dfe7ef;
  border-radius: 8px;
  padding: 15px;
  box-shadow: 0 8px 20px rgba(31, 45, 61, 0.06);
}
.deploy-card b {
  color: #172033;
}
.deploy-card p {
  color: #4f5f73;
  margin-bottom: 0;
}
.deploy-command {
  background: #ffffff;
  border: 1px solid #dfe7ef;
  border-radius: 8px;
  padding: 16px 18px;
}
.command-head h3 {
  margin: 4px 0 8px;
  color: #172033;
}
.command-head p,
.deploy-note {
  color: #4f5f73;
  margin: 0 0 14px;
}
.command-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
.command-card {
  background: #f8fbff;
  border: 1px solid #d7e5ef;
  border-radius: 8px;
  padding: 14px;
}
.command-card b {
  display: block;
  color: #172033;
  margin-bottom: 8px;
}
.deploy-command pre {
  background: #ffffff;
  color: #172033;
  border: 1px solid #cfe0ec;
  border-left: 4px solid #0072b2;
  border-radius: 8px;
  padding: 12px 14px;
  margin: 0;
  overflow-x: auto;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.6);
}
.deploy-command code {
  color: #172033;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 13px;
  line-height: 1.6;
}

@media (max-width: 760px) {
  #metric-strip,
  .decision-grid,
  .diagnostics-summary,
  .report-grid,
  .check-grid,
  .deploy-grid {
    grid-template-columns: 1fr;
  }
  #hero .topline {
    align-items: flex-start;
    flex-direction: column;
  }
}
"""


with gr.Blocks(
    title="LightParseAdapter",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="sky", neutral_hue="slate"),
) as demo:
    logreg_note = (
        "LogReg adapter runs live in the probe."
        if HAS_LOGREG
        else "LogReg adapter model not found: run scripts/export_logreg_model.py to enable it."
    )
    gr.HTML(
        f"""
        <section id="hero">
          <div class="topline">
            <div class="brand"><span class="brand-mark"></span><span>LightParseAdapter</span></div>
            <span class="status">Live boundary probes · cached parser evidence</span>
          </div>
          <h1>Adaptive tokenization routing for Chinese dependency parsing</h1>
          <p>A lightweight compatibility adapter between existing tokenizers and existing Chinese dependency parsers.
          Probe your own corpus, explore routing decisions, inspect parser-interface evidence, and export a
          compatibility report — without retraining any parser. {logreg_note}</p>
        </section>
        <section id="metric-strip">
          <div class="metric-card"><span>Macro 2-way routed Span-LAS</span><b>0.5178</b><em>vs raw 0.4601</em></div>
          <div class="metric-card"><span>Gain over raw path</span><b>+0.0577</b><em>macro</em></div>
          <div class="metric-card"><span>Chinese UD treebanks</span><b>5</b><em>cached</em></div>
          <div class="metric-card"><span>Private input policy</span><b>No parser run</b></div>
        </section>
        <section class="deploy-grid" aria-label="Four-layer architecture mapped to four tabs">
          <div class="deploy-card">
            <b>① Probe your text · Boundary candidates</b>
            <p>Character, lexicon, learned LogReg, and Jieba boundary hypotheses over your own text, plus a corpus-level compatibility check with a downloadable per-corpus report.</p>
          </div>
          <div class="deploy-card">
            <b>② Routing Explorer · Routing</b>
            <p>Treebank-level route decisions from token-count drift, with an adjustable threshold for what-if analysis.</p>
          </div>
          <div class="deploy-card">
            <b>③ Evidence · Parser interfaces</b>
            <p>Cached Span-LAS evidence for native, fixed pretokenized, routed, and gold paths, with parser-interface diagnostics.</p>
          </div>
          <div class="deploy-card">
            <b>④ Report &amp; Deploy · Reporting</b>
            <p>Downloadable compatibility report, reproduction package, and the API-ready boundary-probe integration surface.</p>
          </div>
        </section>
        """
    )

    with gr.Tab("① Probe your text"):
        gr.Markdown(
            "### Single-sentence boundary probe (quick look)\n"
            "Edit the sample sentences below or paste your own; every boundary source runs live. "
            "For a corpus-level route recommendation with a downloadable report, use the "
            "**corpus compatibility check** further down — reports for your own data are "
            "generated and downloaded right here in this tab."
        )
        probe_input = gr.Textbox(
            label="Chinese sentences",
            value="我喜欢自然语言处理。\n患者被诊断为非小细胞肺癌。\n本发明涉及一种图像特征提取方法。\n学而时习之，不亦说乎。",
            lines=5,
        )
        with gr.Row():
            boundary_source = gr.Dropdown(
                AVAILABLE_SOURCES,
                value="Lexicon adapter",
                label="Boundary source",
            )
            probe_threshold = gr.Slider(minimum=-8.0, maximum=8.0, step=0.5, value=-1.0, label="Count-drift threshold")
        probe_button = gr.Button("Run boundary probe", variant="primary")
        probe_output = gr.HTML(label="Probe report")
        probe_button.click(boundary_probe, [probe_input, boundary_source, probe_threshold], probe_output, api_name="boundary_probe")
        probe_input.change(boundary_probe, [probe_input, boundary_source, probe_threshold], probe_output)
        boundary_source.change(boundary_probe, [probe_input, boundary_source, probe_threshold], probe_output)
        probe_threshold.change(boundary_probe, [probe_input, boundary_source, probe_threshold], probe_output)
        demo.load(boundary_probe, [probe_input, boundary_source, probe_threshold], probe_output)

        gr.Markdown(
            "### Corpus compatibility check (bring your own corpus)\n"
            f"Provide up to {BYOC_MAX_SENTENCES} sentences (one per line), pasted or as a UTF-8 .txt file. "
            "The system probes every sentence, compares the corpus profile against the cached treebank evidence, "
            "and returns a route recommendation plus a downloadable Markdown report. "
            "Only boundary probes run on your text; it is not parsed or stored server-side. "
            "The character baseline is the *reference* that drift and IoU are measured against, "
            "so the candidate list offers the other three boundary sources."
        )
        with gr.Tabs():
            with gr.Tab("Paste text"):
                byoc_text = gr.Textbox(
                    label="Your corpus (one sentence per line)",
                    lines=8,
                    placeholder="Paste your Chinese sentences here, one per line, e.g.\n患者被诊断为非小细胞肺癌。\n本发明涉及一种图像特征提取方法。",
                )
            with gr.Tab("Upload .txt"):
                byoc_file = gr.File(
                    label="UTF-8 .txt file, one sentence per line",
                    file_types=[".txt"],
                    type="filepath",
                )
        with gr.Row():
            byoc_source = gr.Dropdown(
                [s for s in AVAILABLE_SOURCES if s != "Character baseline"],
                value="Lexicon adapter",
                label="Candidate boundary source (compared against the character-baseline reference)",
            )
            byoc_threshold = gr.Slider(minimum=-8.0, maximum=8.0, step=0.5, value=-1.0, label="Count-drift threshold")
        byoc_button = gr.Button("Run corpus compatibility check", variant="primary")
        byoc_output = gr.HTML(label="Corpus report")
        with gr.Row():
            byoc_download = gr.File(label="Download corpus compatibility report (Markdown)")
            byoc_config = gr.File(label="One-click deployment config (JSON + API snippet)")
        byoc_button.click(
            corpus_compatibility_check,
            [byoc_text, byoc_file, byoc_source, byoc_threshold],
            [byoc_output, byoc_download, byoc_config],
            api_name="corpus_compatibility_check",
        )
        # Paste and upload are mutually exclusive: uploading a file clears the
        # pasted text, and typing new text discards a previously uploaded file.
        byoc_file.change(
            lambda f, t: "" if f else t,
            [byoc_file, byoc_text],
            byoc_text,
            show_progress="hidden",
        )
        byoc_text.input(
            lambda: gr.update(value=None),
            None,
            byoc_file,
            show_progress="hidden",
        )

    with gr.Tab("② Routing Explorer"):
        routes = read_csv("routing_decisions_loto.csv")
        gr.Markdown(
            "### Treebank-level routing decisions\n"
            "The slider applies one uniform threshold for what-if exploration. The paper's deployable two-way "
            "policy uses τ = −1.0; the cached CSV additionally records leave-one-treebank-out (LOTO) thresholds, "
            "which can differ per treebank (e.g. CFL). Moving the slider shows how sensitive each treebank's "
            "route is to the threshold — including cases where a wrong threshold routes into a loss."
        )
        with gr.Row():
            treebank = gr.Dropdown(routes["Treebank"].tolist(), value="UD_Chinese-HK", label="Target treebank")
            threshold = gr.Slider(minimum=-2.5, maximum=-0.5, step=0.25, value=-1.0, label="Drift threshold")
        decision = gr.HTML(label="Routing decision")
        treebank.change(route_decision, [treebank, threshold], decision)
        threshold.change(route_decision, [treebank, threshold], decision)
        demo.load(route_decision, [treebank, threshold], decision)

    with gr.Tab("③ Evidence"):
        gr.Markdown(
            "**Why this tab exists:** the route recommendations in ① and ② are only trustworthy if you can "
            "inspect the evidence behind them. This tab shows the cached parser-level results (the paper's "
            "Tables 1–2) that the routing layer consults: when adaptation helps, when it hurts, and for which "
            "parser interfaces. Results are cached so the public demo never runs parser models on user text."
        )
        gr.Markdown("### Raw, fixed candidate, routed, and gold-pretokenized Stanza paths")
        gr.Dataframe(value=format_score_table(read_csv("main_stanza_span_las.csv")), interactive=False, wrap=True)
        gr.HTML(value=main_result_plot())
        gr.Markdown("### Parser-aware boundary adaptation diagnostics")
        gr.HTML(diagnostics_html())
        gr.Markdown(
            "Note on the HanLP row: its pretokenized interface degrades even under gold tokens, so the "
            "\"Gold upper\" value falls below the native path. This is precisely the parser-interface "
            "incompatibility the system is designed to detect; a deployment policy should guard such cases "
            "by falling back to the native path."
        )
        gr.Markdown(
            "### Boundary probe examples: token-count drift across input domains\n"
            "Diagnostic only: these fixed general, medical, patent, and classical-style examples compare "
            "character, lexicon, and Jieba boundary hypotheses. Token count, overlap, and mismatch are not "
            "parsing-quality metrics; they are shown here to make boundary drift visible without running "
            "parser models on private input."
        )
        gr.Dataframe(value=jieba_probe_table(), interactive=False, wrap=True)
        gr.HTML(value=probe_counts_plot())

    with gr.Tab("④ Report & Deploy"):
        gr.Markdown(
            "**What this report is:** the cached treebank-level compatibility report that summarizes the "
            "paper's five-treebank evidence (regenerated by `scripts/generate_demo_report.py`). It is not "
            "tied to your input — reports for **your own corpus** are generated and downloaded in "
            "**① Probe your text**."
        )
        gr.HTML(report_overview_html())
        with gr.Accordion("Full Markdown report (cached treebank evidence)", open=False):
            gr.Markdown(report_markdown())
        gr.File(value=str(DEMO_OUTPUTS / "compatibility_report.md"), label="Download cached treebank compatibility report")
        gr.HTML(deploy_html())

    gr.Markdown(
        "This demo uses cached parser artifacts. User text is processed only by a lightweight boundary probe and is not sent to server-side parser models.",
        elem_id="footer-note",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Hugging Face Spaces injects GRADIO_SERVER_NAME=0.0.0.0 / GRADIO_SERVER_PORT=7860;
    # local runs keep the 127.0.0.1:7862 default.
    parser.add_argument("--server_name", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    parser.add_argument("--server_port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7862")))
    args = parser.parse_args()
    if os.environ.get("SPACE_ID"):
        args.server_name, args.server_port = "0.0.0.0", 7860
    demo.launch(server_name=args.server_name, server_port=args.server_port, show_api=True)



