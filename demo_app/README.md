---
title: LightParseAdapter
emoji: 🔧
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.1
python_version: "3.12"
app_file: app.py
pinned: false
---

# LightParseAdapter

LightParseAdapter is a lightweight compatibility adapter for Chinese dependency parsing. It does not replace the tokenizer already built into modern parsers. The demo serves cached parser evidence, runs live boundary probes (including the learned LogReg adapter) on user text, and exports per-corpus compatibility reports. No dependency parser runs on user input.

## The Four Tabs (mirroring the four-layer architecture)

- **① Probe** (boundary candidates): single-sentence boundary probe over character / lexicon / LogReg / Jieba sources, plus the **corpus compatibility check** — paste or upload your own sentences and get a RAW/ADAPTED/REVIEW route recommendation with a downloadable Markdown report.
- **② Routing Explorer** (routing): treebank-level route decisions from raw-minus-adapted token drift, with an adjustable threshold. The paper's deployable policy uses τ = −1.0; the slider is for what-if analysis and can show routes flipping into losses.
- **③ Evidence** (parser interfaces): raw, fixed, routed, and gold Stanza paths on five Chinese UD treebanks, plus parser-interface diagnostics with honest negative cases (HanLP, Trankit).
- **④ Report & Deploy** (reporting): cached compatibility report, download, package/API links, and launch commands.

Two API endpoints are exposed through Gradio: `boundary_probe` and `corpus_compatibility_check`. The packaged Python API is:

```python
from ud_boundary_tokenization import TokenRoutingEngine
router = TokenRoutingEngine(target_treebank="UD_Chinese-HK")
result = router.probe(text)   # route, drift, boundary_iou
report = router.corpus_report_markdown(router.probe_corpus(sentences))
```

## Local Run

From the package root:

```bash
pip install -r requirements_demo.txt
python scripts/export_logreg_model.py     # optional: enables the live LogReg source
python demo_app/app.py                    # open http://127.0.0.1:7862
```

Or use the launchers `python run_local_demo.py --auto-port` (any OS), `run_local_demo_windows.ps1`, `run_local_demo_unix.sh`.

The app expects `demo_outputs/` beside `app.py` or under the package root; if missing, regenerate with `python scripts/generate_demo_report.py --root . --output-dir demo_outputs`.

## Hugging Face Spaces Deployment (public reviewer demo)

1. Create a new Gradio Space (Python 3.10+).
2. Upload the **entire package directory** as the Space repo so `src/`, `demo_outputs/`, and `demo_app/` are all present. Set the Space metadata `app_file: demo_app/app.py` (edit the frontmatter of the Space README).
3. Copy `demo_app/requirements.txt` to the Space root as `requirements.txt`.
4. Run `python scripts/export_logreg_model.py` locally first and commit `demo_outputs/logreg_boundary_model.joblib` so the LogReg source is live on the Space.
5. Set the Space variable `LIGHTPARSE_LIVE_URL` to the Space URL (or edit the constant in `app.py`).
6. Update the paper's Availability paragraph with the Space URL and verify from an external network.

If Gradio starts but returns HTTP 500 locally, recreate the environment with the pinned `requirements_minimal.txt` (Gradio 4.x with compatible FastAPI/Starlette).
