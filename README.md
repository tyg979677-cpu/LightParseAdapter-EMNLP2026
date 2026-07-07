# LightParseAdapter: Adaptive Tokenization Interface for Chinese UD Parsing

This reproduction package accompanies the EMNLP 2026 System Demonstration manuscript:

> **LightParseAdapter: A Lightweight Adaptive Tokenization Routing Interface for Chinese Dependency Parsing**

LightParseAdapter is a lightweight compatibility adapter and demonstration workbench for Chinese dependency parsing. It does not replace the tokenizer already built into modern parsers. Instead, it keeps the dependency parser fixed and helps users decide when the native raw-text path is safer, when an external boundary hypothesis may help, and when external tokenization is risky. The package also provides diagnostic reports, cached parser outputs, and an interactive boundary-overlap probe so reviewers can verify the route decisions without downloading every parser model. The same boundary-probe logic can be reused as a lightweight integration interface inside parser pipelines.

## Reviewer Quick Map

- `demo_app/` — the Gradio demo (four tabs mirroring the four-layer architecture; see `demo_app/README.md` for the tab guide, API endpoints, and Hugging Face Spaces deployment).
- `src/ud_boundary_tokenization/` — the package sources, including the `TokenRoutingEngine` API shown in the paper.
- `scripts/` — regeneration and verification scripts (`generate_demo_report.py`, `benchmark_boundary_probe.py`, `export_logreg_model.py`, `run_loto_count_policy.py`, `run_demo_toolkit.sh`).
- `demo_outputs/` — cached result tables, figures, and the compatibility report backing every number in the paper.
- `results/` — machine-readable scoring artifacts (bootstrap tests, LOTO decisions, sentence-level tables).
- `VERSION_LOCK.md` — dependency, data-release, scorer, and parser-model assumptions.

## Demo-Track Quick Start

For fastest local inspection of the EMNLP/AACL system-demonstration demo, run one of the following commands from the package root:

```powershell
.\run_local_demo_windows.ps1
```

```bash
bash run_local_demo_unix.sh
```

Both launchers create `.venv_demo`, install the lightweight `requirements_demo.txt`, regenerate missing compact demo outputs, choose a free local port if `7862` is busy, and start the Gradio workbench on `127.0.0.1`. To validate the environment without starting the web server, run:

```bash
python run_local_demo.py --check-only --auto-port
```

If package installation is slow but the current Python environment already has Gradio, Pandas, Matplotlib, and Jieba, use the no-venv path:

```bash
python run_local_demo.py --use-current-python --check-only --auto-port
python run_local_demo.py --use-current-python --auto-port
```

For cached-result verification and figure/report regeneration, run:

```bash
bash scripts/run_demo_toolkit.sh
```

This command verifies the cached result tables and writes a compact adaptive-tokenization report under `demo_outputs/`. The compact submission package is designed for reviewer inspection and artifact regeneration from cached evidence. Full parser reruns additionally require external parser packages and model downloads, as documented in the corresponding scripts and `VERSION_LOCK.md`.

- `demo_outputs/compatibility_report.md`
- `demo_outputs/main_stanza_span_las.csv`
- `demo_outputs/official_las_f1.csv`
- `demo_outputs/routing_decisions_loto.csv`
- `demo_outputs/parser_interface_diagnostics.csv`
- `demo_outputs/jieba_probe_examples.csv`
- `demo_outputs/figures/main_stanza_span_las.png`
- `demo_outputs/figures/parser_interface_diagnostics.png`
- `demo_outputs/figures/jieba_probe_examples.png`

The demo-track framing is:

> A lightweight compatibility adapter for parser-tokenizer-treebank alignment in Chinese UD parsing, not a new parser, not a tokenizer benchmark, and not a parser-agnostic segmentation method.

## Package Contents

| Component | Purpose |
|---|---|
| `src/ud_boundary_tokenization/` | Boundary adaptation, parsing utilities, metrics, and helper modules |
| `scripts/` | Reproduction, diagnostics, baseline evaluation, bootstrap, and figure scripts |
| `data/` | Chinese UD v2.18 treebank files used by the experiments |
| `results/` | Machine-readable result tables used in the manuscript |
| `tools/` | Auxiliary tooling |
| `demo_outputs/` | Generated demo report, compact tables, figures, and visual summaries |
| `demo_app/` | Gradio dynamic demo for EMNLP system demonstration deployment |


## Boundary Sources and Lightweight Integration

The browser probe supports four boundary sources:

- `Character baseline`: a transparent character-level boundary hypothesis (the reference that drift and IoU are measured against).
- `Lexicon adapter`: a lightweight domain-lexicon adapter for general, medical, patent, and enterprise-style term adaptation.
- `LogReg adapter`: the learned logistic-regression boundary adapter from the paper (run `python scripts/export_logreg_model.py` once to enable it).
- `Jieba segmenter`: an off-the-shelf tokenizer used as an additional boundary hypothesis, not as a tokenizer ranking baseline.

These sources are used for boundary probing only. The paper-level parser scores come from cached parser artifacts in `demo_outputs/`. The public demo exposes two API-ready handlers (`boundary_probe` and `corpus_compatibility_check`) but does not run server-side dependency parser models on private user text.

### Scriptable API (`TokenRoutingEngine`)

The same routing logic ships as a three-line Python API:

```python
from ud_boundary_tokenization import TokenRoutingEngine
router = TokenRoutingEngine(target_treebank="UD_Chinese-HK")
result = router.probe(text)   # route, drift, boundary_iou
```

Corpus-level checks and Markdown reports are available through `router.probe_corpus(sentences)` and `router.corpus_report_markdown(...)` — the same code path that powers the demo's bring-your-own-corpus check.

The engine is extensible: any callable that maps a sentence to a token list plugs in as a first-class boundary source, usable everywhere the built-in four are:

```python
router.register_source("my_segmenter", my_model.tokenize)
result = router.probe_corpus(sentences, source="my_segmenter")
```

In the demo, every corpus check can also be exported as a one-click deployment config (`lightparse_config.json`) containing the route decision, the corpus profile, and the exact three-line API snippet that reproduces it.

Public demo URL: <https://huggingface.co/spaces/tyg979677/LightParseAdapter>

Package URL: <https://github.com/tyg979677-cpu/LightParseAdapter-EMNLP2026>

## Gradio Demo

The system demonstration uses the Gradio app in `demo_app/`. It reads cached artifacts from `demo_outputs/` and exposes routing decisions, parser diagnostics, and a lightweight boundary-overlap probe.

## Minimal Setup

Python 3.10 or later is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_minimal.txt
```

This broader compact-reproduction dependency set is sufficient for checking the cached result tables, regenerating aggregate statistics, and reproducing the manuscript figures. For simply opening the local browser demo, prefer `requirements_demo.txt` through `python run_local_demo.py --auto-port`. Re-running parser baselines from scratch may require additional parser packages and model downloads, as described in the corresponding scripts and documentation.

## Quick Start for EMNLP Demo Review

From the package root:

```bash
python run_local_demo.py --auto-port
```

This is the recommended local reviewer path. It creates an isolated demo environment, verifies imports, regenerates missing compact outputs, and starts the browser workbench. Manual setup remains available for users who prefer to manage environments themselves:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_demo.txt
bash scripts/run_demo_toolkit.sh
python demo_app/app.py --server_name 0.0.0.0 --server_port 7862
```

Expected generated files:

- `demo_outputs/compatibility_report.md`
- `demo_outputs/main_stanza_span_las.csv`
- `demo_outputs/official_las_f1.csv`
- `demo_outputs/routing_decisions_loto.csv`
- `demo_outputs/parser_interface_diagnostics.csv`
- `demo_outputs/jieba_probe_examples.csv`
- `demo_outputs/demo_summary.json`
- `demo_outputs/figures/main_stanza_span_las.png`
- `demo_outputs/figures/parser_interface_diagnostics.png`
- `demo_outputs/figures/jieba_probe_examples.png`

The Gradio demo reads these cached artifacts for parser-level evaluation. For user-entered text, it runs only a lightweight boundary-overlap probe that reports raw/adapted token counts, count drift, boundary IoU, and boundary Jaccard distance; it does not execute server-side dependency parsers on private input. The default examples cover general NLP, medical terminology, patent-style terminology, and classical-style Chinese to illustrate that boundary compatibility is domain-sensitive.

## One-Command Reproduction Check

Run the following command from the package root:

```bash
bash scripts/run_demo_toolkit.sh
```

The script first checks whether the full sentence-level parser tables are present. If they are available, it rebuilds the main Stanza reproduction outputs. In the compact demo package, those large source tables are intentionally not bundled, so the script verifies the cached manuscript/demo artifacts and regenerates the compact report and figures instead.

Full-source mode rebuilds:

- Stanza raw, adapted, routed, and gold-pretokenized summaries.
- Fixed count-drift routing policy.
- Leave-one-treebank-out routing diagnostics.
- Bootstrap confidence intervals.
- Boundary-LAS correlation diagnostics.
- Consistency checks for the key manuscript numbers.

Compact demo mode verifies:

- Cached Stanza raw, adapted, routed, and gold-pretokenized summaries.
- Cached official UD LAS/F1 summaries.
- Cached parser-interface diagnostics.
- The generated compatibility report and demo figures.
- The custom boundary-probe code path, fixed probe examples, and token-count figure in the Gradio application.

The expected terminal success message is:

```text
Demo toolkit completed successfully.
```

## Main Results Reproduced

The main Stanza macro Span-LAS values are:

| System | Macro Span-LAS |
|---|---:|
| Raw | 0.4601 |
| Stanza+LogReg | 0.4960 |
| Stanza+Jieba | 0.3418 |
| Two-way route | 0.5178 |
| Three-way count route | 0.5229 |
| Gold pretokenized | 0.6678 |

The official CoNLL-style LAS F1 values are:

| System | Official LAS F1 |
|---|---:|
| Raw | 44.25 |
| Stanza+LogReg | 46.51 |
| Stanza+Jieba | 31.66 |
| Two-way route | 49.45 |
| Three-way count route | 50.19 |
| Gold pretokenized | 65.76 |

The two-way routed Stanza policy improves over raw parsing by `+0.0666` sentence-pool Span-LAS under leave-one-treebank-out routing, with a 95% bootstrap confidence interval of `[0.0596, 0.0738]`. The three-way count-band route is a conservative extension that admits Stanza+Jieba only when the token-count band permits it; it improves over the two-way route by `+0.0033` sentence-pool Span-LAS with a 95% bootstrap confidence interval of `[0.0006, 0.0061]`.

## System Efficiency

The online demo path runs only lightweight boundary probes on user text. Measured on the review machine by the packaged `scripts/benchmark_boundary_probe.py` over 1,000 treebank sentences: lexicon probe `0.056 ms/sentence` mean (`0.105` p95), Jieba probe `0.079 ms` mean (`0.152` p95), learned LogReg probe `2.399 ms` mean (`3.302` p95); regenerating the cached compatibility report averaged `4.06 s`. The measured values are written to `demo_outputs/efficiency_measured.csv`. Parser-level scoring is served from cached artifacts and is not run on private user input in the public demo.

## Additional Baselines and Diagnostics

The package also includes scripts and cached outputs for:

- Threshold sensitivity analysis.
- Unsupervised routing-signal correlations.
- BiLSTM boundary adapter baseline.
- HanLP boundary-adaptation diagnostic.
- Trankit raw/adapted/routed/gold-pretokenized baseline.
- Color manuscript figure generation with grayscale-readable pattern overlays.

For Trankit, the large downloaded model files are not included in the compact release archive. The cached Trankit result tables are included, and the evaluation script documents how to reproduce the baseline after installing the required model files.

BiLSTM adapter results have two reporting conventions. The direct/default BiLSTM-adapted macro Span-LAS is `0.4860`; a threshold-selected diagnostic route with `gamma = 0.5` reaches `0.5142`. The manuscript reports both values to avoid mixing the default adapter policy with a sensitivity-selected route.

## Data and Licenses

The experiments use Chinese treebanks from Universal Dependencies v2.18:

- `UD_Chinese-CFL`
- `UD_Chinese-GSD`
- `UD_Chinese-GSDSimp`
- `UD_Chinese-HK`
- `UD_Chinese-PUD`

The code is released under the MIT License. Universal Dependencies data are distributed under their original UD/treebank licenses, including CC BY-SA 4.0 where applicable. If redistribution is not desired for a target venue, remove the `data/ud/` directory and retrieve the same UD release from the official Universal Dependencies sources.

## Figure Generation

To regenerate the system-demonstration figures and compact report:

```bash
python3 scripts/generate_demo_report.py --root . --output-dir demo_outputs
```

The figure outputs are written under `demo_outputs/figures/` and are used by the Gradio demo and the manuscript.

## Notes for Reviewers

This package is intended to support result verification rather than to provide a fully bundled parser-model distribution. Large parser models and local parser caches are intentionally excluded from the compact archive. The included cached result tables and scripts allow reviewers to verify the reported numbers, inspect the routing policy, regenerate the manuscript figures, and run the browser demo. Reproducing every parser run from raw model execution requires installing the external parser packages and models documented in `VERSION_LOCK.md` and the corresponding scripts.

