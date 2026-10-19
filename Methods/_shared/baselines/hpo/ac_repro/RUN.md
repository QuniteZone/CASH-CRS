# AutoCASH 运行指南

## 路径说明

| 路径 | 用途 |
|------|------|
| `ac_repro/temp_data/` | 原始数据集（中间文件） |
| `ac_repro/logs/` | 日志（中间文件） |
| `baselines/hpo/` | **最终输出文件**（`meta_learner.pkl`、`select_features.pkl` 等） |

---

## 第 1 步：构建元数据库

扫描所有 CSV 数据集，对每个数据集跑 22 个算法（默认参数），记录性能，选出最优算法。

**前台调试（少量数据集）：**
```bash
cd /home/qinguozhong/acmis_qgz/PythonProjects/45.TS_CASH/Baselines/baselines/hpo/ac_repro

conda activate /home/qinguozhong/acmis_qgz/python_env/TS_CASH

python -m phase1.build_meta_database --seed 42 --max-datasets 10
```

**后台全量并行（24  Worker，推荐）：**
```bash
cd /home/qinguozhong/acmis_qgz/PythonProjects/45.TS_CASH/Baselines/baselines/hpo/ac_repro

conda activate /home/qinguozhong/acmis_qgz/python_env/TS_CASH

nohup env \
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
  OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  BLAS_NUM_THREADS=1 \
  python -m phase1.build_meta_database --seed 42 > run_phase1.log 2>&1 &
```

输出到 `baselines/hpo/`：
- `meta_features.csv` — 每个数据集的 7 维元特征 + 最优算法
- `all_data.pkl` — 所有 (数据集, 算法) 配置→性能数据

**提示**：最耗时的一步（300 数据集 × 22 算法 = 6600 次训练）。可加 `--max-datasets 10` 先试跑。

---

## 第 2 步：训练元学习器

用 `meta_features.csv` 训练 RF 元学习器（元特征 → 预测最优算法）。

```bash
python -m phase1.train_meta_learner
```

输出到 `baselines/hpo/`：
- `meta_learner.pkl` — 训练好的 RF 分类器
- `loo_results.csv` — Leave-One-Out 评估结果

---

## 第 3 步：计算 Potential Priority（可选增强）

> ⚠️ **非必须**。跳过此步不影响 AutoCASH 运行，仅不进行搜索空间剪枝。

对每个 (数据集, 算法) 对，训练 RF 回归 → 筛选重要超参数，提升在线阶段搜索效率。

```bash
python -m phase1.compute_priority
```

输出到 `baselines/hpo/`：
- `select_features.pkl` — 每个 (数据集, 算法) 的重要超参列表

---

## 第 4 步：运行 AutoCASH 评估（验证脚本）

> ⚠️ **非训练流程**。仅用于验证效果，不是 AutoCASH 的必要步骤。

通过框架 runner 对所有数据集运行完整的 ask/tell 循环（GA-HPO）。

```bash
python evaluate.py --data-dir temp_data --generations 10 --seed 42
```

- 种群大小固定 10，`--generations 10` → 每个数据集 100 次评估
- 结果保存到 `baselines/hpo/meta_datas/autocash_evaluation_results.csv`
- 可先 `--generations 2` 试跑验证流程

---

## 快捷选项

| 参数 | 用途 |
|------|------|
| `--max-datasets N` | 只处理前 N 个数据集（调试用） |
| `--force` | 强制重建（跳过已存在检查） |
| `--generations N` | GA 进化代数（evaluate.py） |
