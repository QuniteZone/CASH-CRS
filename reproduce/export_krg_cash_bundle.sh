#!/usr/bin/env bash
# Export a portable KRG-CASH + six-baseline code/config bundle.
# Usage: bash reproduce/export_krg_cash_bundle.sh /path/to/target [--with-assets]
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <target_dir> [--with-assets]" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="$1"; shift || true
WITH_ASSETS="${1:-}"
mkdir -p "$TARGET"
# Method folders
for m in KRG-CASH RS BO AC AMG LLM-CASH LB-MCTS; do
  mkdir -p "$TARGET/Methods"
  cp -a "$ROOT/Methods/$m" "$TARGET/Methods/"
done
cp -a "$ROOT/Methods/_shared" "$TARGET/Methods/"
# Configs
mkdir -p "$TARGET/Config/methods" "$TARGET/Config/cash_crs/profiles" "$TARGET/experiences/4.Baseline_Comparison_Results/configs"
for f in default.yaml llm.yaml datasets.yaml datasets_benchmark_v3.yaml; do
  cp -a "$ROOT/Config/$f" "$TARGET/Config/"
done
for f in common.yaml krg_cash.yaml rs.yaml bo.yaml ac.yaml amg.yaml llm_cash.yaml lb_mcts.yaml; do
  cp -a "$ROOT/Config/methods/$f" "$TARGET/Config/methods/"
done
cp -a "$ROOT/Config/cash_crs/profiles/krg_cash.yaml" "$TARGET/Config/cash_crs/profiles/"
# Experiment runner/configs/scripts
EXP="$TARGET/experiences/4.Baseline_Comparison_Results"
mkdir -p "$EXP/configs"
for f in run_method_comparison.py common.py aggregate_results.py; do
  cp -a "$ROOT/experiences/4.Baseline_Comparison_Results/$f" "$EXP/"
done
cp -a "$ROOT/experiences/4.Baseline_Comparison_Results/configs/krg_cash" "$EXP/configs/"
cp -a "$ROOT/experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh" "$ROOT/experiences/4.Baseline_Comparison_Results/run_krg_cash_mfap_ablation.sh" "$EXP/"
# MetaFeatures Python code
mkdir -p "$TARGET/MetaFeatures"
( cd "$ROOT" && find MetaFeatures -name '*.py' -print0 | while IFS= read -r -d '' f; do
    mkdir -p "$TARGET/$(dirname "$f")"; cp -a "$ROOT/$f" "$TARGET/$f"; done )
cp -a "$ROOT/KRG-CASH_复现与迁移说明.md" "$TARGET/"
if [[ "$WITH_ASSETS" == "--with-assets" ]]; then
  echo "Copying large assets (knowledge/benchmark; cash_kb.db is NOT copied)..." >&2
  mkdir -p "$TARGET/DATA/Knowledge" "$TARGET/DATA/Benchmark_v3"
  cp -a "$ROOT/DATA/Knowledge/kt_cash" "$TARGET/DATA/Knowledge/"
  cp -a "$ROOT/DATA/Knowledge/ktg_cash" "$TARGET/DATA/Knowledge/"
  cp -a "$ROOT/DATA/Benchmark_v3/datasets" "$TARGET/DATA/Benchmark_v3/"
  echo "Reminder: copy DATA/Storage/cash_kb.db and kb_index.pkl manually (large)." >&2
fi
echo "Exported KRG-CASH bundle to: $TARGET"
