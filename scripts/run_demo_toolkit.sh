#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" -c "import pandas" 2>/dev/null || {
  echo "ERROR: pandas is not installed. Run: pip install -r requirements_minimal.txt"
  exit 1
}

echo "[1/2] Verify cached compatibility results"
if [[ -f "results/system/raw_vs_hybrid_sentence_level_full.csv" && -f "results/taslp/stanza_gold_upper_bound_sentence_level.csv" ]]; then
  bash scripts/run_taslp_reproduction.sh
else
  echo "Full sentence-level parser tables are not bundled in this compact demo package."
  echo "Verifying cached demo artifacts instead."
  "$PYTHON_BIN" - <<'PY'
from pathlib import Path

required = [
    "demo_outputs/main_stanza_span_las.csv",
    "demo_outputs/official_las_f1.csv",
    "demo_outputs/routing_decisions_loto.csv",
    "demo_outputs/parser_interface_diagnostics.csv",
    "demo_outputs/compatibility_report.md",
    "results/taslp/jieba_stanza_experiment_summary.csv",
    "results/taslp/jieba_three_way_policy_summary.csv",
    "results/taslp/official_ud_eval_stanza_with_jieba.csv",
    "results/taslp/bilstm_adapter_summary.csv",
    "results/taslp/hanlp_boundary_adaptive_sentence_level.csv",
    "results/taslp/trankit_boundary_adaptive_summary.csv",
]

missing = [path for path in required if not Path(path).exists()]
if missing:
    raise SystemExit("ERROR: missing cached demo artifacts:\n" + "\n".join(missing))

print("Cached demo artifacts verified.")
PY
fi

echo "[2/2] Build demo report and compact visual summaries"
"$PYTHON_BIN" scripts/generate_demo_report.py \
  --root "$ROOT" \
  --output-dir demo_outputs

"$PYTHON_BIN" - <<'PY'
import pandas as pd

main = pd.read_csv("demo_outputs/main_stanza_span_las.csv")
macro = main[main["Treebank"] == "MACRO_TREEBANK"].iloc[0]
expected = {
    "Raw": 0.4601,
    "S+LogReg": 0.4960,
    "S+Jieba": 0.3418,
    "2-way": 0.5178,
    "3-way": 0.5229,
    "Gold": 0.6678,
}
for col, value in expected.items():
    observed = float(macro[col])
    if abs(observed - value) > 1e-4:
        raise SystemExit(f"ERROR: {col} macro Span-LAS {observed:.4f} != expected {value:.4f}")

official = pd.read_csv("demo_outputs/official_las_f1.csv")
official_macro = official[official["Treebank"] == "MACRO_TREEBANK"].iloc[0]
if abs(float(official_macro["3-way"]) - 50.19) > 1e-2:
    raise SystemExit("ERROR: official 3-way LAS F1 does not match expected 50.19")

diagnostics = pd.read_csv("demo_outputs/parser_interface_diagnostics.csv")
required_conditions = {"Stanza+LogReg", "Stanza+Jieba", "Stanza+BiLSTM", "HanLP diagnostic", "Trankit diagnostic"}
if set(diagnostics["Condition"]) != required_conditions:
    raise SystemExit("ERROR: parser diagnostics conditions are inconsistent with the manuscript.")

print("Key manuscript/demo numbers verified.")
PY

echo "Demo toolkit completed successfully."
