"""
run_model.py - 单配置单数据集独立评测脚本

用途：复现 ground_truth 评估流程，精确测量每一步耗时。
数据集：2dplanes_215.csv（回归，40768 行，10 特征）
算法：mlp（MLPRegressor），配置来自 AutoSklearn 知识库。
"""

import os, sys, json, time, copy, warnings
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")

CSV_FILE = "2dplanes_215.csv"


# ===================================================================
# 数据预处理（与 ground_truth 完全一致）
# ===================================================================

def preprocess(df, target_col=None):
    if df is None or df.empty:
        return None, None, None
    df = df.dropna(axis=1, how='all')
    if target_col is None:
        target_col = df.columns[-1]
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()
    for col in X.columns:
        if X[col].dtype == 'object' or str(X[col].dtype) == 'category':
            mode_val = X[col].mode()
            X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        else:
            mean_val = X[col].mean()
            X[col].fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
    if y.isnull().any():
        if y.dtype == 'object' or str(y.dtype) == 'category':
            mode_val = y.mode()
            y.fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
        else:
            mean_val = y.mean()
            y.fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
    if y.dtype == 'object' or str(y.dtype) == 'category':
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    is_classification = y.nunique() < 20
    if is_classification:
        y = y.astype(int)
    return X, y, is_classification


# ===================================================================
# AutoSklearn 配置 → sklearn MLPRegressor 参数映射
# ===================================================================

# 管道参数（不属于算法本身的参数，需过滤）
PIPELINE_PARAMS = {
    "categorical_encoding", "category_coalescence", "category_coalescence_minority_coalescer_minimum_fraction",
    "imputation", "rescaling", "rescaling_quantile_transformer_n_quantiles",
    "rescaling_quantile_transformer_output_distribution",
    "ag_args", "proc.skew_threshold",
    "early_stop", "early_stopping", "scoring", "n_iter_no_change", "validation_fraction",
    "max_bins", "subsample", "device",
    "args__batch_size", "args__data_parallel", "args__early_stopping_rounds",
    "args__epochs", "args__features_low", "args__features_high",
    "args__lr_scheduler", "args__steps", "args__warmup_ratio",
    "lr_scheduler", "lr",
    "enable_categorical", "cat_features", "data_parallel", "epochs", "warmup_ratio",
}


def build_params(raw_config):
    """将 AutoSklearn 配置转换为 sklearn MLPRegressor 参数（过滤+类型兼容）"""
    # 默认参数
    params = {"random_state": 42, "max_iter": 300}

    # 合并配置（过滤管道参数）
    for k, v in raw_config.items():
        if k not in PIPELINE_PARAMS and not k.startswith("__"):
            params[k] = v

    # 类型兼容
    for k, v in list(params.items()):
        if isinstance(v, float) and v == int(v):
            params[k] = int(v)
    for k in ('bootstrap', 'shuffle', 'warm_start', 'oob_score', 'early_stopping',
              'probability', 'nesterovs_momentum', 'use_label_encoder'):
        if k in params and isinstance(params[k], int):
            params[k] = bool(params[k])

    # AutoSklearn 特有参数 → sklearn 参数
    param_map = {
        "hidden_layer_depth": None,       # 需手动处理
        "num_nodes_per_layer": None,      # 需手动处理
        "learning_rate_init": "learning_rate_init",
    }

    # hidden_layer_depth + num_nodes_per_layer → hidden_layer_sizes
    depth = int(params.pop("hidden_layer_depth", 1))
    nodes = int(params.pop("num_nodes_per_layer", 100))
    params["hidden_layer_sizes"] = tuple([nodes] * depth)

    return params


# ===================================================================
# 评测函数
# ===================================================================

def evaluate(model, X, y, is_classification, n_repeats=3):
    """重复 train_test_split 评估，返回 {score_mean, score_std, ...}"""
    all_scores = []
    random_states = [42, 7, 15] if n_repeats >= 3 else [42]
    t_start = time.time()

    for rs in random_states[:n_repeats]:
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=rs,
                stratify=y if is_classification else None
            )
            m = copy.deepcopy(model)
            m.fit(X_tr, y_tr)
            y_pred = m.predict(X_te)
            score = accuracy_score(y_te, y_pred) if is_classification else r2_score(y_te, y_pred)
            all_scores.append(float(score))
        except Exception as e:
            print(f"    ⚠ 第 {rs} 次评估失败: {e}")

    t_elapsed = time.time() - t_start

    if not all_scores:
        return None, t_elapsed

    return {
        "score_mean": float(np.mean(all_scores)),
        "score_std": float(np.std(all_scores)),
        "score_min": float(np.min(all_scores)),
        "score_max": float(np.max(all_scores)),
        "n_evals": len(all_scores),
    }, t_elapsed


# ===================================================================
# 主流程
# ===================================================================

def main():
    print("=" * 65)
    print("单配置评测：2dplanes_215.csv + MLPRegressor (AutoSklearn 配置)")
    print("=" * 65)

    # 1. 加载数据集
    print(f"\n[1] 加载数据集: {CSV_FILE}")
    t = time.time()
    df = pd.read_csv(CSV_FILE)
    print(f"    形状: {df.shape}, 耗时: {time.time()-t:.3f}s")

    # 2. 预处理
    print(f"\n[2] 预处理...")
    t = time.time()
    X, y, is_cls = preprocess(df)
    is_cls_str = "分类" if is_cls else "回归"
    print(f"    形状: X={X.shape}, y={y.shape}, 类型={is_cls_str}")
    print(f"    y 统计: min={y.min():.4f}, max={y.max():.4f}, mean={y.mean():.4f}")
    print(f"    耗时: {time.time()-t:.3f}s")

    # 3. 构建参数
    print(f"\n[3] 构建 MLPRegressor 参数...")
    raw_config = {
        'activation': 'tanh',
        'alpha': 0.016831164612449,
        'batch_size': 'auto',
        'beta_1': 0.9,
        'beta_2': 0.999,
        'early_stopping': 'train',
        'epsilon': 1e-08,
        'hidden_layer_depth': 1.0,
        'learning_rate_init': 0.000124922370693,
        'n_iter_no_change': 32.0,
        'num_nodes_per_layer': 54.0,
        'shuffle': 1,
        'solver': 'adam',
        'tol': 0.0001,
        # 以下为管道参数，会被过滤
        'categorical_encoding': 'no_encoding',
        'category_coalescence': 'minority_coalescer',
        'category_coalescence_minority_coalescer_minimum_fraction': 0.0320188618917776,
        'imputation': 'median',
        'rescaling': 'standardize',
    }
    params = build_params(raw_config)
    print(f"    最终参数字典 ({len(params)} 项):")
    for k, v in params.items():
        print(f"      {k}: {v}")

    # 4. 实例化模型
    print(f"\n[4] 实例化 MLPRegressor...")
    t = time.time()
    try:
        model = MLPRegressor(**params)
        print(f"    ✓ 实例化成功: {type(model).__name__}")
        print(f"    耗时: {time.time()-t:.3f}s")
    except Exception as e:
        print(f"    ✗ 实例化失败: {e}")
        return

    # 5. 评估（3 次 train_test_split）
    print(f"\n[5] 评估 (3 次 train_test_split, 80/20)...")
    print(f"    数据量: {X.shape[0]} 行, {X.shape[1]} 特征")
    t_start = time.time()
    result, eval_time = evaluate(model, X, y, is_cls, n_repeats=3)
    total_time = time.time() - t_start

    if result is None:
        print(f"    ✗ 评估全部失败")
        return

    print(f"\n{'='*65}")
    print(f"评估结果")
    print(f"{'='*65}")
    print(f"  评分 (R²):     {result['score_mean']:.6f}  ±{result['score_std']:.6f}")
    print(f"  最高 / 最低:   {result['score_max']:.6f} / {result['score_min']:.6f}")
    print(f"  有效评估次数:  {result['n_evals']}")
    print(f"{'='*65}")
    print(f"性能明细")
    print(f"{'='*65}")
    print(f"  数据集加载:    —")
    print(f"  预处理:        —")
    print(f"  模型训练×3:    {eval_time:.3f}s")
    print(f"  总耗时:        {total_time:.3f}s")
    print(f"  每轮平均:      {eval_time/result['n_evals']:.3f}s")
    print(f"  内存:          {df.memory_usage(deep=True).sum()/1024/1024:.1f}MB (CSV)")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
