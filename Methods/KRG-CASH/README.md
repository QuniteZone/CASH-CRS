# KRG-CASH

KRG-CASH（Knowledge-guided Retrieval and Generation for CASH）的入口目录。
方法实现已统一放到共享 HPO 目录，与六基线使用同一套配置、runner、输出与评估代码。

```
Methods/KRG-CASH/
└── run.py                 # 薄入口：调用共享 run_method_cli("KRG-CASH")

Methods/_shared/baselines/hpo/
├── KRG-CASH.py            # 共享 HPO 适配/导出
└── krg_cash/              # 方法实现包
    ├── optimizer.py       # KRGCASH 优化器类
    ├── retrieval_runtime.py
    └── ...                # rules / terrain / prompt / generate 等模块
```

- 实验级配置：`Config/experiments/main_7methods_30ds_b100_qwen4.yaml`（`methods.KRG-CASH`）；MFAP 消融见 `Config/experiments/ablation_mfap_*.yaml`
- 检索 profile：`Config/profiles/krg_cash.yaml`
- 预处理模块：共享 `Methods/_shared/baselines/core/mfap.py`
  （MFAP：树族不裁剪，非树族保留 IQR 裁剪）
- 共享评估：`Methods/_shared/baselines/core/config.py`、
  `Methods/_shared/baselines/evaluation/runner.py`、
  `Methods/_shared/baselines/core/trainer.py`
- 共享 HPO 接口：`Methods/_shared/baselines/hpo/base.py`

示例：

```bash
cd <PROJECT_ROOT>
PYTHONNOUSERSITE=1 /path/to/python Methods/KRG-CASH/run.py \
  --dataset support2 --dataset-catalog Config/datasets.yaml \
  --max-iterations 100 --output-dir /tmp/krg_cash_run \
  --set runtime.model_threads=1
```
