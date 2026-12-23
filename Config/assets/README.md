# Config/assets 说明

## ★ 当前实际生效的权重（务必看这里）

当前主实验与 MFAP 消融中，KRG-CASH 使用 `similarity_mode: multi_view`，实际加载的权重**不是**本目录下的 JSON，而是：

- **`Config/default.yaml` → `meta_features.weights`**（六个视图权重）
- 视图定义：`Config/default.yaml` → `meta_features.feature_views`
- 继承关系：`Config/profiles/krg_cash.yaml` → `extends: "../default.yaml"`

当前实际生效的六视图权重（顺序：landmark / information_theoretic / complexity / model_structure / simple_statistical / statistical_distribution）：

```text
[0.5147, 0.5068, -0.9821, 1.4397, 1.9147, -0.9397]
```

修改当前方法权重请只修改 `Config/default.yaml` 的 `meta_features.weights`。

## 历史 / 可选资产（当前主实验与消融不加载）

| 文件/目录 | 用途 | 当前是否生效 |
|---|---|---|
| `model_weight_coeff.json` | 旧版加权线性差分聚合系数（含 4 套配置，供历史 pipeline `DATA/Storage/retrieval.py` 参考） | 否 |
| `similarity_coeff.ols_all_features.json` | 单配置 `weighted_linear_diff` 系数（原 `model_weight_coeff.first_OLS_All_Features.json` 重命名而来） | 否；仅显式切换 `similarity_mode: weighted_linear_diff` 并设置 `retrieval.similarity_coeff_path` 时才可能被读取 |
| `weight_configs/` | 历史加权线性差分调优候选及索引 | 否；当前仅保留作历史追溯 |

当前 KRG-CASH 的实际权重以 `Config/default.yaml` 为唯一来源。
