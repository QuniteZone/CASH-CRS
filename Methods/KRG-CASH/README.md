# KRG-CASH (standalone method)

This folder contains the self-contained KRG-CASH method implementation.

```
Methods/KRG-CASH/
├── run.py                 # CLI entry point
├── krg_cash/              # retrieval runtime, KT/KTG knowledge layer, LLM loop
│   ├── optimizer.py       # KRGCASH optimizer class
│   ├── retrieval_runtime.py
│   └── ...                # rules / terrain / prompt / generate helpers
└── README.md
```

- Method config: `Config/methods/krg_cash.yaml`
- Retrieval profile: `Config/cash_crs/profiles/krg_cash.yaml`
- Preprocessing module: shared `Methods/_shared/baselines/core/mfap.py`
  (MFAP: tree families unclipped; non-tree families keep IQR clipping).
- Shared framework: `Methods/_shared/baselines/core`, `evaluation/runner.py`
  and `Methods/_shared/baselines/hpo/base.py`.
- Does not import or inherit any other registered HPO method package.

Example:

```bash
cd <PROJECT_ROOT>
PYTHONNOUSERSITE=1 /path/to/python Methods/KRG-CASH/run.py \
  --dataset support2 --dataset-catalog Config/datasets_benchmark_v3.yaml \
  --max-iterations 100 --output-dir /tmp/krg_cash_run \
  --set runtime.model_threads=1
```
