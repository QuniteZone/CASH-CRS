"""
run_model_ft.py - 单配置评测：Bike_Sharing_Demand + FT Transformer

严格复现 ground_truth 中 FT Transformer → mlp(MLPRegressor) 的完整流程。
包含深度学习参数→sklearn MLP 参数的映射。
"""
import os, sys, json, time, copy, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")
CSV_FILE = "Bike_Sharing_Demand_42713.csv"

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

# ── 深度学习参数 → sklearn MLP 参数映射（与 ground_truth 完全一致） ──
MLP_PARAM_MAP = {
    "optimizer": "solver",
    "optimizer__weight_decay": "alpha",
    "learning_rate": "learning_rate_init",
    "max_epochs": "max_iter",
    "module__activation": "activation",
}
MLP_PARAM_DROP = {
    "module__n_layers", "module__d_token",
    "module__attention_dropout", "module__d_ffn_factor",
    "module__ffn_dropout", "module__residual_dropout",
    "module__kv_compression", "module__kv_compression_sharing",
    "module__n_heads", "module__prenormalization", "module__token_bias",
    "module__initialization", "use_checkpoints",
}
ACTIVATION_MAP = {"reglu": "relu", "gelu": "relu"}
SOLVER_MAP = {"adamw": "adam"}


def preprocess(df, target_col=None):
    if df is None or df.empty:
        return None, None, None
    df = df.dropna(axis=1, how='all')
    if target_col is None:
        target_col = df.columns[-1]
    y = df[target_col].copy()
    X = df.drop(columns=[target_col]).copy()
    for col in X.columns:
        if X[col].dtype == 'object' or str(X[col].dtype) in ('category', 'string', 'str'):
            mode_val = X[col].mode()
            X[col].fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        else:
            mean_val = X[col].mean()
            X[col].fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
    if y.isnull().any():
        if y.dtype == 'object' or str(y.dtype) in ('category', 'string', 'str'):
            mode_val = y.mode()
            y.fillna(mode_val[0] if not mode_val.empty else "Unknown", inplace=True)
        else:
            mean_val = y.mean()
            y.fillna(mean_val if not pd.isna(mean_val) else 0, inplace=True)
    if y.dtype == 'object' or str(y.dtype) in ('category', 'string', 'str'):
        y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), index=y.index)
    is_classification = y.nunique() < 20
    if is_classification:
        y = y.astype(int)
    return X, y, is_classification


def prepare_params(raw_config):
    """完整的参数过滤+映射流程（与 ground_truth instantiate 一致）。"""
    params = {"random_state": 42, "max_iter": 300}

    # 合并配置，过滤管道参数
    for k, v in raw_config.items():
        if k not in PIPELINE_PARAMS and not k.startswith("__"):
            params[k] = v
    print(f"    ① 过滤管道参数后: {len(params)} 项")

    # 深度学习参数映射
    for src, dst in MLP_PARAM_MAP.items():
        if src in params:
            params[dst] = params.pop(src)
            print(f"      参数映射: {src} → {dst}")
    for k in MLP_PARAM_DROP:
        if k in params:
            print(f"      丢弃(无对应): {k}")
            params.pop(k, None)
    params = {k: v for k, v in params.items() if not k.startswith("module__") and not k.startswith("args__")}

    # hidden_layer_sizes 组合
    depth = params.pop("hidden_layer_depth", None)
    nodes = params.pop("num_nodes_per_layer", None)
    if depth is not None and nodes is not None:
        params["hidden_layer_sizes"] = tuple([int(nodes)] * int(depth))
        print(f"      hidden_layer_sizes = ({int(nodes)},) × {int(depth)}")

    # 参数值映射
    if "activation" in params and params["activation"] in ACTIVATION_MAP:
        old = params["activation"]
        params["activation"] = ACTIVATION_MAP[old]
        print(f"      激活值映射: {old} → {params['activation']}")
    if "solver" in params and params["solver"] in SOLVER_MAP:
        old = params["solver"]
        params["solver"] = SOLVER_MAP[old]
        print(f"      优化器映射: {old} → {params['solver']}")

    # 类型兼容
    for k, v in list(params.items()):
        if isinstance(v, float) and v == int(v):
            params[k] = int(v)
    for k in ('bootstrap', 'shuffle', 'warm_start', 'oob_score', 'early_stopping',
              'probability', 'nesterovs_momentum', 'use_label_encoder'):
        if k in params and isinstance(params[k], int):
            params[k] = bool(params[k])

    return params


def main():
    print("=" * 65)
    print("单配置评测：Bike_Sharing_Demand + FT Transformer → MLP 映射")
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
    print(f"    X={X.shape}, y={y.shape}")
    print(f"    y: min={y.min():.2f}, max={y.max():.2f}, mean={y.mean():.2f}")
    print(f"    耗时: {time.time()-t:.3f}s")

    # 3. 原始配置
    raw_config = {
        'batch_size': 1024.0, 'device': 'cuda',
        'lr': 0.0005724235428922, 'lr_scheduler': 1.0, 'max_epochs': 300.0,
        'module__activation': 'reglu', 'module__n_layers': 1.0,
        'module__residual_dropout': 0.103255926814824,
        'optimizer': 'adamw', 'optimizer__weight_decay': 1.1592773281090824e-05,
        'use_checkpoints': 1.0, 'module__attention_dropout': 0.2229026056341815,
        'module__d_ffn_factor': 2.086574436969838, 'module__d_token': 304.0,
        'module__ffn_dropout': 0.4754150338445863,
        'module__initialization': 'kaiming', 'module__kv_compression': 0.0,
        'module__kv_compression_sharing': 'headwise', 'module__n_heads': 8.0,
        'module__prenormalization': 1.0, 'module__token_bias': 1.0,
    }
    print(f"\n[3] 原始 FT Transformer 配置 ({len(raw_config)} 项)")

    # 4. 参数过滤+映射
    print(f"\n[4] 参数过滤+映射流程:")
    params = prepare_params(raw_config)

    print(f"\n    ② 最终参数量: {len(params)} 项")
    for k, v in sorted(params.items()):
        print(f"      {k}: {v}")

    # 5. 实例化
    print(f"\n[5] 实例化 MLPRegressor...")
    t = time.time()
    try:
        model = MLPRegressor(**params)
        print(f"    ✓ 成功: {type(model).__name__}, 耗时: {time.time()-t:.3f}s")
    except TypeError as e:
        print(f"    ⚠ 失败: {e}")
        import inspect
        sig = inspect.signature(MLPRegressor.__init__)
        valid = set(sig.parameters.keys())
        filtered = {k: v for k, v in params.items() if k in valid or k == "random_state"}
        print(f"    签名过滤后 ({len(filtered)} 项): {filtered}")
        model = MLPRegressor(**filtered)
        print(f"    ✓ 签名过滤后成功")

    # 6. 评估
    print(f"\n[6] 评估 (3 次 train_test_split, 80/20)...")
    print(f"    数据量: {X.shape[0]} 行, {X.shape[1]} 特征")
    all_scores = []
    random_states = [42, 7, 15]
    t_start = time.time()

    for i, rs in enumerate(random_states):
        loop_start = time.time()
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=rs)
            m = copy.deepcopy(model)
            m.fit(X_tr, y_tr)
            y_pred = m.predict(X_te)
            score = r2_score(y_te, y_pred)
            all_scores.append(float(score))
            print(f"    第{i+1}次: R²={score:.6f}, 耗时={time.time()-loop_start:.3f}s")
        except Exception as e:
            print(f"    第{i+1}次: 失败 {e}")

    eval_time = time.time() - t_start
    if not all_scores:
        print("    评估全部失败")
        return

    print(f"\n{'='*65}")
    print(f"评估结果")
    print(f"{'='*65}")
    print(f"  评分 (R²):     {np.mean(all_scores):.6f}  ±{np.std(all_scores):.6f}")
    print(f"  最高 / 最低:   {np.max(all_scores):.6f} / {np.min(all_scores):.6f}")
    print(f"{'='*65}")
    print(f"性能明细")
    print(f"{'='*65}")
    print(f"  模型训练×3:    {eval_time:.3f}s")
    print(f"  每轮平均:      {eval_time/3:.3f}s")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
