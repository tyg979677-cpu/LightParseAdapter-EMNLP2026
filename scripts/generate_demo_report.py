from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

try:
    import jieba

    HAS_JIEBA = True
except Exception:
    jieba = None
    HAS_JIEBA = False


SYSTEM_ORDER = [
    "raw",
    "logreg_joint",
    "jieba",
    "count_drift_policy_raw_logreg",
    "three_way_count_band_policy",
    "gold_tokenized_upper_bound",
]

SYSTEM_LABELS = {
    "raw": "Raw",
    "logreg_joint": "S+LogReg",
    "jieba": "S+Jieba",
    "count_drift_policy_raw_logreg": "2-way",
    "three_way_count_band_policy": "3-way",
    "gold_tokenized_upper_bound": "Gold",
}

OFFICIAL_SYSTEM_ORDER = [
    "raw",
    "adapted_joint",
    "jieba",
    "count_drift_policy",
    "three_way_count_band_policy",
    "gold_tokenized_upper_bound",
]

OFFICIAL_SYSTEM_LABELS = {
    "raw": "Raw",
    "adapted_joint": "S+LogReg",
    "jieba": "S+Jieba",
    "count_drift_policy": "2-way",
    "three_way_count_band_policy": "3-way",
    "gold_tokenized_upper_bound": "Gold",
}

DATASET_ORDER = [
    "UD_Chinese-CFL",
    "UD_Chinese-GSD",
    "UD_Chinese-GSDSimp",
    "UD_Chinese-HK",
    "UD_Chinese-PUD",
    "MACRO_TREEBANK",
]

PUNCT_RE = re.compile(r"([，。！？；：,.!?;:])")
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
JIEBA_PROBE_EXAMPLES = [
    ("general_nlp", "我喜欢自然语言处理。"),
    ("medical_term", "患者被诊断为非小细胞肺癌。"),
    ("patent_term", "本发明涉及一种图像特征提取方法。"),
    ("classical_style", "学而时习之，不亦说乎。"),
]
BOUNDARY_SOURCES = ["Character baseline", "Lexicon adapter", "Jieba segmenter"]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def fmt4(value: float) -> str:
    return f"{float(value):.4f}"


def fmt2(value: float) -> str:
    return f"{float(value):.2f}"


def markdown_table(df: pd.DataFrame) -> str:
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in df.columns) + " |")
    return "\n".join(lines)


def clean_sentence(sentence: str) -> str:
    return "".join(str(sentence).split())


def raw_probe_tokens(sentence: str) -> list[str]:
    chunks = [c for c in PUNCT_RE.split(clean_sentence(sentence)) if c]
    tokens: list[str] = []
    for chunk in chunks:
        if PUNCT_RE.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend(list(chunk))
    return tokens


def lexicon_probe_tokens(sentence: str) -> list[str]:
    text = clean_sentence(sentence)
    tokens: list[str] = []
    i = 0
    lexicon = sorted(LEXICON, key=len, reverse=True)
    while i < len(text):
        if PUNCT_RE.fullmatch(text[i]):
            tokens.append(text[i])
            i += 1
            continue
        match = None
        for item in lexicon:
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


def jieba_probe_tokens(sentence: str) -> list[str]:
    if not HAS_JIEBA:
        raise RuntimeError("jieba is required to regenerate Jieba probe artifacts.")
    text = clean_sentence(sentence)
    tokens: list[str] = []
    for chunk in PUNCT_RE.split(text):
        if not chunk:
            continue
        if PUNCT_RE.fullmatch(chunk):
            tokens.append(chunk)
        else:
            tokens.extend([tok for tok in jieba.cut(chunk, HMM=False) if tok.strip()])
    return tokens


def tokens_for_source(sentence: str, source: str) -> list[str]:
    if source == "Character baseline":
        return raw_probe_tokens(sentence)
    if source == "Jieba segmenter":
        return jieba_probe_tokens(sentence)
    return lexicon_probe_tokens(sentence)


def boundary_positions(tokens: list[str]) -> set[int]:
    positions: set[int] = set()
    offset = 0
    for token in tokens[:-1]:
        offset += len(token)
        positions.add(offset)
    return positions


def build_jieba_probe_examples(out_dir: Path) -> pd.DataFrame:
    rows = []
    for case_id, sentence in JIEBA_PROBE_EXAMPLES:
        raw = raw_probe_tokens(sentence)
        raw_boundaries = boundary_positions(raw)
        for source in BOUNDARY_SOURCES:
            tokens = tokens_for_source(sentence, source)
            source_boundaries = boundary_positions(tokens)
            union = raw_boundaries | source_boundaries
            inter = raw_boundaries & source_boundaries
            boundary_iou = len(inter) / len(union) if union else 1.0
            rows.append(
                {
                    "Case": case_id,
                    "Sentence": sentence,
                    "Boundary source": source,
                    "Token count": len(tokens),
                    "Token-count reduction vs character": len(raw) - len(tokens),
                    "Boundary overlap vs character": f"{boundary_iou:.4f}",
                    "Boundary mismatch vs character": f"{1.0 - boundary_iou:.4f}",
                    "Tokens": " / ".join(tokens),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "jieba_probe_examples.csv", index=False, encoding="utf-8-sig")
    return table


def build_main_stanza(root: Path, out_dir: Path) -> pd.DataFrame:
    df = read_csv(root / "results/taslp/jieba_stanza_experiment_summary.csv")
    main = (
        df[df["system"].isin(SYSTEM_ORDER)]
        .pivot(index="dataset", columns="system", values="span_las")
        .reindex(DATASET_ORDER)
        .reset_index()
    )
    main = main[["dataset"] + SYSTEM_ORDER]
    main = main.rename(columns={"dataset": "Treebank", **SYSTEM_LABELS})
    for col in SYSTEM_LABELS.values():
        main[col] = main[col].map(fmt4)
    main.to_csv(out_dir / "main_stanza_span_las.csv", index=False)
    return main


def build_official(root: Path, out_dir: Path) -> pd.DataFrame:
    df = read_csv(root / "results/taslp/official_ud_eval_stanza_with_jieba.csv")
    df = df[df["system"].isin(OFFICIAL_SYSTEM_ORDER)]
    table = df.pivot(index="dataset", columns="system", values="las_f1").reset_index()
    macro = {"dataset": "MACRO_TREEBANK"}
    for system in OFFICIAL_SYSTEM_ORDER:
        macro[system] = df[df["system"] == system]["las_f1"].mean()
    table = pd.concat([table, pd.DataFrame([macro])], ignore_index=True)
    table = table.set_index("dataset").reindex(DATASET_ORDER).reset_index()
    table = table[["dataset"] + OFFICIAL_SYSTEM_ORDER]
    table = table.rename(columns={"dataset": "Treebank", **OFFICIAL_SYSTEM_LABELS})
    for col in OFFICIAL_SYSTEM_LABELS.values():
        table[col] = table[col].map(fmt2)
    table.to_csv(out_dir / "official_las_f1.csv", index=False)
    return table


def build_routing(root: Path, out_dir: Path) -> pd.DataFrame:
    df = read_csv(root / "results/taslp/loto_count_policy_sentence_level_policy.csv")
    table = df.rename(
        columns={
            "heldout_dataset": "Treebank",
            "threshold_chosen_on_other_treebanks": "Threshold",
            "heldout_mean_raw_minus_joint_tokens": "Mean raw-minus-adapted tokens",
            "selected_mode": "Selected path",
            "raw_las": "Raw",
            "joint_las": "Adapted",
            "loto_policy_las": "LOTO routed",
        }
    )
    table = table[
        [
            "Treebank",
            "Threshold",
            "Mean raw-minus-adapted tokens",
            "Selected path",
            "Raw",
            "Adapted",
            "LOTO routed",
        ]
    ]
    for col in ["Threshold", "Mean raw-minus-adapted tokens", "Raw", "Adapted", "LOTO routed"]:
        table[col] = table[col].map(fmt4)
    table["Selected path"] = table["Selected path"].replace({"joint": "adapted"})
    table.to_csv(out_dir / "routing_decisions_loto.csv", index=False)
    return table


def macro_from_sentence(df: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    grouped = df.groupby("dataset")[cols].mean()
    return {col: float(grouped[col].mean()) for col in cols}


def build_parser_diagnostics(root: Path, out_dir: Path) -> pd.DataFrame:
    stanza = read_csv(root / "results/taslp/stanza_taslp_ablation_summary.csv")
    stanza_macro = stanza[stanza["dataset"] == "MACRO_TREEBANK"].set_index("system")["span_las"]
    stanza_jieba = read_csv(root / "results/taslp/jieba_stanza_experiment_summary.csv")
    stanza_jieba_macro = stanza_jieba[stanza_jieba["dataset"] == "MACRO_TREEBANK"].set_index("system")["span_las"]

    hanlp = read_csv(root / "results/taslp/hanlp_boundary_adaptive_sentence_level.csv")
    hanlp_macro = macro_from_sentence(
        hanlp,
        ["raw_span_las", "joint_hybrid_span_las", "policy_span_las", "gold_pretok_span_las"],
    )

    trankit = read_csv(root / "results/taslp/trankit_boundary_adaptive_summary.csv")
    trankit_macro = trankit[trankit["dataset"] == "MACRO_TREEBANK"].iloc[0]

    bilstm = read_csv(root / "results/taslp/bilstm_adapter_summary.csv")
    bilstm_macro = bilstm[bilstm["dataset"] == "MACRO_TREEBANK"].iloc[0]

    rows = [
        {
            "Condition": "Stanza+LogReg",
            "Native parser": stanza_macro["raw"],
            "Fixed candidate": stanza_macro["adapted_joint"],
            "Routed policy": stanza_macro["count_drift_policy"],
            "Gold upper": stanza_macro["gold_tokenized_upper_bound"],
            "Interpretation": "Positive case: routing keeps useful adaptation and avoids unsafe blind adaptation.",
        },
        {
            "Condition": "Stanza+Jieba",
            "Native parser": stanza_jieba_macro["raw"],
            "Fixed candidate": stanza_jieba_macro["jieba"],
            "Routed policy": stanza_jieba_macro["three_way_count_band_policy"],
            "Gold upper": stanza_jieba_macro["gold_tokenized_upper_bound"],
            "Interpretation": "Stress test: Jieba is useful only when admitted by a parser-aware route.",
        },
        {
            "Condition": "Stanza+BiLSTM",
            "Native parser": bilstm_macro["raw_las"],
            "Fixed candidate": bilstm_macro["bilstm_las"],
            "Routed policy": bilstm_macro["bilstm_policy_las"],
            "Gold upper": bilstm_macro["gold_las"],
            "Interpretation": "Better boundary modeling does not guarantee higher parsing utility.",
        },
        {
            "Condition": "HanLP diagnostic",
            "Native parser": hanlp_macro["raw_span_las"],
            "Fixed candidate": hanlp_macro["joint_hybrid_span_las"],
            "Routed policy": hanlp_macro["policy_span_las"],
            "Gold upper": hanlp_macro["gold_pretok_span_las"],
            "Interpretation": "Negative case: external boundaries can conflict with the parser interface.",
        },
        {
            "Condition": "Trankit diagnostic",
            "Native parser": trankit_macro["raw_las"],
            "Fixed candidate": trankit_macro["joint_las"],
            "Routed policy": trankit_macro["policy_las"],
            "Gold upper": trankit_macro["gold_las"],
            "Interpretation": "Near-neutral routed case: routing avoids most blind-adaptation loss.",
        },
    ]
    table = pd.DataFrame(rows)
    for col in ["Native parser", "Fixed candidate", "Routed policy", "Gold upper"]:
        table[col] = table[col].map(fmt4)
    table.to_csv(out_dir / "parser_interface_diagnostics.csv", index=False)
    return table


def build_signal_summary(root: Path, out_dir: Path) -> pd.DataFrame:
    signal_path = root / "results/taslp/unsupervised_route_signal_correlations.csv"
    signals = read_csv(signal_path)
    chosen = signals[
        (signals["scope"].isin(["treebank_macro", "sentence_pool"]))
        & (signals["signal"].isin(["raw_minus_adapted_tokens", "raw_adapted_boundary_f1"]))
    ].copy()
    chosen = chosen.rename(
        columns={
            "scope": "Scope",
            "signal": "Signal",
            "pearson_with_las_gain": "Pearson with LAS gain",
            "spearman_with_las_gain": "Spearman with LAS gain",
        }
    )
    for col in ["Pearson with LAS gain", "Spearman with LAS gain"]:
        chosen[col] = chosen[col].map(fmt4)
    chosen.to_csv(out_dir / "routing_signal_correlations.csv", index=False)
    return chosen


def maybe_make_figures(
    out_dir: Path,
    main: pd.DataFrame,
    diagnostics: pd.DataFrame,
    jieba_probe: pd.DataFrame,
) -> list[str]:
    generated: list[str] = []
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return generated

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_df = main[main["Treebank"] != "MACRO_TREEBANK"].copy()
    main_score_cols = ["Raw", "S+LogReg", "S+Jieba", "2-way", "3-way", "Gold"]
    for col in main_score_cols:
        plot_df[col] = plot_df[col].astype(float)

    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    x = range(len(plot_df))
    width = 0.13
    colors = {
        "Raw": "#3F4754",
        "S+LogReg": "#0072B2",
        "S+Jieba": "#56B4E9",
        "2-way": "#009E73",
        "3-way": "#D55E00",
        "Gold": "#E69F00",
    }
    hatches = {"Raw": "", "S+LogReg": "///", "S+Jieba": "++", "2-way": "\\\\\\", "3-way": "xx", "Gold": "..."}
    for offset, col in zip([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5], main_score_cols):
        ax.bar(
            [i + offset * width for i in x],
            plot_df[col],
            width=width,
            label=col,
            color=colors[col],
            edgecolor="#1F2937",
            linewidth=0.8,
            hatch=hatches[col],
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels([name.replace("UD_Chinese-", "") for name in plot_df["Treebank"]], rotation=0)
    ax.set_ylabel("Span-LAS")
    ax.set_title("Parser-tokenizer-treebank compatibility routing")
    ax.legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = fig_dir / "main_stanza_span_las.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    generated.append(str(path.relative_to(out_dir)))

    diag = diagnostics.copy()
    diag_score_cols = ["Native parser", "Fixed candidate", "Routed policy", "Gold upper"]
    for col in diag_score_cols:
        diag[col] = diag[col].astype(float)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    y = range(len(diag))
    ax.scatter(diag["Native parser"], y, label="Native", marker="o", color="#3F4754", edgecolor="#1F2937")
    ax.scatter(diag["Fixed candidate"], y, label="Fixed candidate", marker="s", color="#0072B2", edgecolor="#1F2937")
    ax.scatter(diag["Routed policy"], y, label="Routed policy", marker="^", color="#009E73", edgecolor="#1F2937")
    ax.scatter(diag["Gold upper"], y, label="Gold upper", marker="x", color="#E69F00")
    ax.set_yticks(list(y))
    ax.set_yticklabels(diag["Condition"])
    ax.set_xlabel("Macro Span-LAS")
    ax.set_title("Parser-interface diagnostics")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = fig_dir / "parser_interface_diagnostics.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    generated.append(str(path.relative_to(out_dir)))

    probe_plot = jieba_probe.copy()
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    case_labels = list(dict.fromkeys(probe_plot["Case"].tolist()))
    x = range(len(case_labels))
    width = 0.24
    colors = {
        "Character baseline": "#3F4754",
        "Lexicon adapter": "#0072B2",
        "Jieba segmenter": "#009E73",
    }
    hatches = {"Character baseline": "", "Lexicon adapter": "///", "Jieba segmenter": "\\\\\\"}
    for offset, source in zip([-1, 0, 1], BOUNDARY_SOURCES):
        values = [
            int(
                probe_plot[
                    (probe_plot["Case"] == case_id) & (probe_plot["Boundary source"] == source)
                ]["Token count"].iloc[0]
            )
            for case_id in case_labels
        ]
        bars = ax.bar(
            [i + offset * width for i in x],
            values,
            width=width,
            label=source,
            color=colors[source],
            edgecolor="#1F2937",
            linewidth=0.8,
            hatch=hatches[source],
        )
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["General", "Medical", "Patent", "Classical"])
    ax.set_ylabel("Token count")
    ax.set_title("Boundary-probe token counts for character, lexicon, and Jieba hypotheses")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = fig_dir / "jieba_probe_examples.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    generated.append(str(path.relative_to(out_dir)))
    return generated


def load_measured_efficiency(out_dir: Path) -> dict:
    """Read measured latency numbers produced by scripts/benchmark_boundary_probe.py.

    Efficiency numbers are intentionally NOT hard-coded: if the benchmark has
    not been run on this machine, the summary and report say so explicitly.
    """
    path = out_dir / "efficiency_measured.csv"
    result = {
        "efficiency_provenance": "not measured; run scripts/benchmark_boundary_probe.py",
        "boundary_probe_ms_per_sentence_mean": None,
        "boundary_probe_ms_per_sentence_p95": None,
        "report_regeneration_seconds_mean": None,
        "efficiency_rows": [],
    }
    if not path.exists():
        return result
    df = pd.read_csv(path)
    result["efficiency_provenance"] = "measured by scripts/benchmark_boundary_probe.py"
    result["efficiency_rows"] = df.to_dict(orient="records")
    probe_rows = df[df["operation"].str.startswith("boundary_probe")]
    if len(probe_rows):
        first = probe_rows.iloc[0]
        result["boundary_probe_ms_per_sentence_mean"] = float(first["mean_ms"])
        result["boundary_probe_ms_per_sentence_p95"] = float(first["p95_ms"])
    report_rows = df[df["operation"] == "report_regeneration"]
    if len(report_rows):
        result["report_regeneration_seconds_mean"] = float(report_rows.iloc[0]["mean_ms"]) / 1000.0
    return result


def efficiency_markdown_rows(measured: dict) -> list[str]:
    rows = [
        "| Operation | Cost | Online role |",
        "| --- | ---: | --- |",
    ]
    probe_mean = measured.get("boundary_probe_ms_per_sentence_mean")
    probe_p95 = measured.get("boundary_probe_ms_per_sentence_p95")
    report_mean = measured.get("report_regeneration_seconds_mean")
    if probe_mean is not None:
        rows.append(f"| Boundary probe | {probe_mean:.3f} ms/sentence mean; {probe_p95:.3f} p95 | yes |")
    else:
        rows.append("| Boundary probe | not measured (run scripts/benchmark_boundary_probe.py) | yes |")
    if report_mean is not None:
        rows.append(f"| Report regeneration | {report_mean:.2f} s mean | offline |")
    else:
        rows.append("| Report regeneration | not measured (run scripts/benchmark_boundary_probe.py) | offline |")
    rows.append("| Parser scoring | cached artifacts | no private-text parsing |")
    rows.append("")
    rows.append(f"Provenance: {measured.get('efficiency_provenance')}.")
    return rows


def write_report(
    out_dir: Path,
    main: pd.DataFrame,
    official: pd.DataFrame,
    routing: pd.DataFrame,
    diagnostics: pd.DataFrame,
    signals: pd.DataFrame,
    jieba_probe: pd.DataFrame,
    figures: list[str],
) -> None:
    macro = main[main["Treebank"] == "MACRO_TREEBANK"].iloc[0]
    raw = float(macro["Raw"])
    routed = float(macro["2-way"])
    three_way = float(macro["3-way"])
    jieba = float(macro["S+Jieba"])
    gold = float(macro["Gold"])
    measured = load_measured_efficiency(out_dir)
    summary = {
        "main_claim": "Boundary adaptation is useful only when the parser interface is compatible with the target treebank.",
        "raw_macro_span_las": raw,
        "two_way_macro_span_las": routed,
        "three_way_macro_span_las": three_way,
        "blind_stanza_jieba_macro_span_las": jieba,
        "two_way_gain_vs_raw": routed - raw,
        "three_way_gain_vs_raw": three_way - raw,
        "boundary_probe_ms_per_sentence_mean": measured["boundary_probe_ms_per_sentence_mean"],
        "boundary_probe_ms_per_sentence_p95": measured["boundary_probe_ms_per_sentence_p95"],
        "report_regeneration_seconds_mean": measured["report_regeneration_seconds_mean"],
        "efficiency_provenance": measured["efficiency_provenance"],
        "gold_macro_span_las": gold,
        "generated_figures": figures,
    }
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    parts = [
        "# Parser-Tokenizer-Treebank Compatibility Demo Report",
        "",
        "This report is generated from cached experiment outputs. It is intended for a system-demonstration submission where reviewers need a quick, reproducible view of the adaptive tokenization interface rather than a full parser-model rerun.",
        "",
        "## What the Interface Demonstrates",
        "",
        "- It compares a parser's native raw-text path with fixed pretokenized parser-interface candidates.",
        "- It applies simple unsupervised routes based on treebank-level token-count drift.",
        "- It reports span-based parsing scores, official UD scores, route decisions, and parser-interface diagnostics.",
        "- It treats Jieba, HanLP, Trankit, and BiLSTM as compatibility stress tests, not as universal parser or tokenizer rankings.",
        "",
        "## Main Stanza Result",
        "",
        markdown_table(main),
        "",
        f"Macro Span-LAS increases from {raw:.4f} under raw parsing to {routed:.4f} under the two-way route and {three_way:.4f} under the three-way count-band route. Blind Stanza+Jieba is {jieba:.4f}, showing why the system treats external segmenters as candidates rather than default replacements. The gold-pretokenized diagnostic upper bound is {gold:.4f}.",
        "",
        "## Official UD LAS F1",
        "",
        markdown_table(official),
        "",
        "## System Efficiency",
        "",
        *efficiency_markdown_rows(measured),
        "",
        "## Leave-One-Treebank-Out Routing Decisions",
        "",
        markdown_table(routing),
        "",
        "## Parser-Interface Diagnostics",
        "",
        markdown_table(diagnostics),
        "",
        "## Routing Signal Correlations",
        "",
        markdown_table(signals),
        "",
        "## Jieba Boundary-Probe Examples",
        "",
        "Jieba is included as a user-facing boundary hypothesis in the Custom Probe. These rows are tokenization diagnostics over fixed general, medical, patent, and classical-style examples. The reduction and overlap columns describe boundary changes relative to character-level tokenization; they are not parsing-quality scores. Parser-level Jieba evidence is reported separately as Stanza+Jieba in the main result table.",
        "",
        markdown_table(jieba_probe[["Case", "Boundary source", "Token count", "Token-count reduction vs character", "Boundary overlap vs character", "Boundary mismatch vs character"]]),
        "",
        "## Safe Interpretation",
        "",
        "The toolkit should not be presented as a general SOTA dependency parser. Its contribution is a compact diagnostic interface for showing when tokenizer-treebank mismatch affects raw-text Chinese UD parsing and when external boundary control is likely to help or hurt.",
    ]
    if figures:
        parts.extend(["", "## Generated Figures", ""])
        for figure in figures:
            parts.append(f"- `{figure}`")
    (out_dir / "compatibility_report.md").write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("demo_outputs"))
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.output_dir
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    main_table = build_main_stanza(root, out_dir)
    official_table = build_official(root, out_dir)
    routing_table = build_routing(root, out_dir)
    diagnostics_table = build_parser_diagnostics(root, out_dir)
    signal_table = build_signal_summary(root, out_dir)
    jieba_probe_table = build_jieba_probe_examples(out_dir)
    figures = maybe_make_figures(out_dir, main_table, diagnostics_table, jieba_probe_table)
    write_report(
        out_dir,
        main_table,
        official_table,
        routing_table,
        diagnostics_table,
        signal_table,
        jieba_probe_table,
        figures,
    )

    print(f"Wrote {out_dir / 'compatibility_report.md'}")
    print(f"Wrote {out_dir / 'demo_summary.json'}")
    for figure in figures:
        print(f"Wrote {out_dir / figure}")


if __name__ == "__main__":
    main()
