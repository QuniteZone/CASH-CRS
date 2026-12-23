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
mkdir -p "$TARGET/Config/experiments" "$TARGET/Config/profiles" "$TARGET/Config/assets"
for f in default.yaml llm.yaml datasets.yaml; do
  cp -a "$ROOT/Config/$f" "$TARGET/Config/"
done
cp -a "$ROOT/Config/experiments/." "$TARGET/Config/experiments/"
cp -a "$ROOT/Config/profiles/." "$TARGET/Config/profiles/"
cp -a "$ROOT/Config/assets/." "$TARGET/Config/assets/"
# Experiment runner/configs/scripts
EXP="$TARGET/experiences/4.Baseline_Comparison_Results"
mkdir -p "$EXP"
for f in run_method_comparison.py common.py aggregate_results.py; do
  cp -a "$ROOT/experiences/4.Baseline_Comparison_Results/$f" "$EXP/"
done
cp -a "$ROOT/experiences/4.Baseline_Comparison_Results/run_krg_cash_main_7methods.sh" "$ROOT/experiences/4.Baseline_Comparison_Results/run_krg_cash_mfap_ablation.sh" "$EXP/"
# MetaFeatures Python code
mkdir -p "$TARGET/MetaFeatures"
( cd "$ROOT" && find MetaFeatures -name '*.py' -print0 | while IFS= read -r -d '' f; do
    mkdir -p "$TARGET/$(dirname "$f")"; cp -a "$ROOT/$f" "$TARGET/$f"; done )
cp -a "$ROOT/KRG-CASH_复现与迁移说明.md" "$TARGET/"
if [[ "$WITH_ASSETS" == "--with-assets" ]]; then
  echo "Copying large assets (knowledge/benchmark; cash_kb.db is NOT copied)..." >&2
  mkdir -p "$TARGET/DATA/Knowledge/kamg_cash" "$TARGET/DATA/Knowledge/kt_cash/v1" "$TARGET/DATA/Knowledge/ktg_cash/v1" "$TARGET/DATA/Benchmark"
  cp -a "$ROOT/DATA/Knowledge/kamg_cash/dataset_meta.yaml" "$TARGET/DATA/Knowledge/kamg_cash/"
  cp -a "$ROOT/DATA/Knowledge/kt_cash/intervals.yaml" "$TARGET/DATA/Knowledge/kt_cash/"
  cp -a "$ROOT/DATA/Knowledge/kt_cash/v1/rule_table.holdout.json" "$TARGET/DATA/Knowledge/kt_cash/v1/"
  cp -a "$ROOT/DATA/Knowledge/ktg_cash/families.yaml" "$ROOT/DATA/Knowledge/ktg_cash/intervals.yaml" "$TARGET/DATA/Knowledge/ktg_cash/"
  for f in blocks.holdout.db family_prior.json family_dependence.json; do
    cp -a "$ROOT/DATA/Knowledge/ktg_cash/v1/$f" "$TARGET/DATA/Knowledge/ktg_cash/v1/"
  done
  cp -a "$ROOT/DATA/Benchmark/." "$TARGET/DATA/Benchmark/"
  echo "Reminder: copy DATA/Storage/cash_kb.db and kb_index.pkl manually (large)." >&2
fi
echo "Exported KRG-CASH bundle to: $TARGET"
