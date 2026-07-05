#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/7] Build fixed count-drift policy outputs"
"$PYTHON_BIN" scripts/build_unsupervised_count_policy.py \
  --input results/system/raw_vs_hybrid_sentence_level_full.csv \
  --output results/system/unsupervised_count_policy_sentence_level_full.csv \
  --threshold -1.0

echo "[2/7] Build TASLP ablation summary"
"$PYTHON_BIN" scripts/build_taslp_ablation_tables.py \
  --sentence-level results/system/raw_vs_hybrid_sentence_level_full.csv \
  --policy results/system/unsupervised_count_policy_sentence_level_full.csv \
  --gold results/taslp/stanza_gold_upper_bound_sentence_level.csv \
  --output results/taslp/stanza_taslp_ablation_summary.csv \
  --sentence-output results/taslp/stanza_taslp_sentence_level_with_gold.csv

echo "[3/7] Fixed-policy paired bootstrap"
"$PYTHON_BIN" scripts/bootstrap_sentence_level.py \
  --input results/system/unsupervised_count_policy_sentence_level_full.csv \
  --baseline-col raw_span_las \
  --system-col policy_span_las \
  --samples 10000 \
  --seed 20260520 \
  --output results/system/bootstrap_raw_vs_count_policy_full.csv

echo "[4/7] Leave-one-treebank-out policy"
"$PYTHON_BIN" scripts/run_loto_count_policy.py \
  --input results/system/raw_vs_hybrid_sentence_level_full.csv \
  --output results/taslp/loto_count_policy_sentence_level.csv

echo "[5/7] LOTO paired bootstrap"
"$PYTHON_BIN" scripts/bootstrap_sentence_level.py \
  --input results/taslp/loto_count_policy_sentence_level.csv \
  --baseline-col raw_span_las \
  --system-col loto_policy_span_las \
  --samples 10000 \
  --seed 20260520 \
  --output results/taslp/bootstrap_raw_vs_loto_policy.csv

echo "[6/7] Boundary-F1 / Span-LAS correlation"
"$PYTHON_BIN" scripts/analyze_boundary_las_correlation.py \
  --input results/system/raw_vs_hybrid_sentence_level_full.csv \
  --output results/system/boundary_las_correlation_full.csv

echo "[7/7] Verify reported TASLP numbers"
"$PYTHON_BIN" scripts/check_taslp_reproduction_results.py

echo "Done."
