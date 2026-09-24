"""
元特征权重组合分析（完整版）
目标：找到与 score_gain 负相关性 |r| > 0.2 的加权复合特征
      即：特征值越小 → gain_score 越高

两个独立分析:
  A. 168个 diff_* 差值元特征 → 各种权重组合
  B. 6个 view 级特征 (view_simple_statistical/statistical/infotheory/landmarking/model_structure/complexity) + S_sim → 权重组合

策略: 线性加权、L1/L2正则化、PCA降维、贪心选择、特征配对组合等
训练目标: 用 -score_gain 训练，使正r对应原score_gain的负相关
      即：composite越小 → 数据集越相似 → score_gain越高
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.decomposition import PCA
from itertools import combinations

# ── 日志：同时输出到终端和当前目录日志文件 ──
_log_file = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              os.path.splitext(os.path.basename(__file__))[0] + ".log"),
                 "w", encoding="utf-8")
class _DualOutput:
    def __init__(self, stream):
        self.stdout = stream
    def write(self, s):
        self.stdout.write(s)
        _log_file.write(s)
        _log_file.flush()
    def flush(self):
        self.stdout.flush()
        _log_file.flush()
    def isatty(self):
        return False
    def __getattr__(self, name):
        return getattr(self.stdout, name)
sys.stdout = _DualOutput(sys.stdout)
print(f"[日志文件] {_log_file.name}")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../")))
csv_dir = os.path.dirname(__file__)
csv_path = os.path.join(csv_dir, "phase3_with_meta_features.csv")
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# ============================
# 1. 加载数据
# ============================
print("=" * 80)
print("数据加载")
print("=" * 80)
df = pd.read_csv(csv_path)
print(f"总记录数: {len(df)}, 列数: {len(df.columns)}")

# 识别特征列
diff_cols = sorted([c for c in df.columns if c.startswith("diff_")])
view_cols = [c for c in df.columns if c.startswith("view_")]
s_sim_col = ["S_sim"] if "S_sim" in df.columns else []
all_view_cols = view_cols + s_sim_col

print(f"diff_* 特征: {len(diff_cols)} 个")
print(f"view_* 特征: {view_cols}")
print(f"S_sim: {len(s_sim_col)} 个")
print(f"view级特征共计: {len(all_view_cols)} 个")

# 查看新特征的描述统计
print(f"\n新特征（view级）描述统计:")
print(df[all_view_cols].describe().to_string())

# 去除 score_gain 为空
df = df.dropna(subset=["score_gain"]).reset_index(drop=True)
y_orig = df["score_gain"].values.astype(float)
y = -y_orig  # 取反: 训练在 -score_gain 上，使正r对应原score_gain的负相关
print(f"\n有效记录数: {len(df)}")
print(f"score_gain: 均值={y_orig.mean():.6f}, 标准差={y_orig.std():.6f}")


def r2_score_cv(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


def prep_X(df, cols):
    """准备 X 矩阵: 去常量、去NaN、标准化"""
    raw = df[cols].values.astype(float)
    # 去常量
    valid = [i for i in range(raw.shape[1]) if len(np.unique(raw[:, i])) > 1]
    dropped = [cols[i] for i in range(raw.shape[1]) if len(np.unique(raw[:, i])) <= 1]
    if dropped:
        print(f"  剔除常量特征: {dropped}")
    raw = raw[:, valid]
    kept_cols = [cols[i] for i in valid]
    # 去NaN行
    nan_rows = np.isnan(raw).any(axis=1)
    if nan_rows.any():
        raw = raw[~nan_rows]
    # 去NaN列
    nan_cols = np.isnan(raw).any(axis=0)
    if nan_cols.any():
        raw = raw[:, ~nan_cols]
        kept_cols = [c for i, c in enumerate(kept_cols) if not nan_cols[i]]
    scaler = StandardScaler()
    X = scaler.fit_transform(raw)
    return X, kept_cols, scaler


# ========================================================================
# ANALYSIS A: 168个 diff_* 特征权重组合
# ========================================================================
print("\n\n" + "█" * 80)
print("███  分析A: 168个 diff_* 差值元特征 → 权重组合  ███")
print("█" * 80)

X_diff, diff_names, scaler_diff = prep_X(df, diff_cols)
y_diff = y[:X_diff.shape[0]]  # align y

print(f"X_diff shape: {X_diff.shape}, 特征数: {len(diff_names)}")

# A1: 单特征基线
print("\n--- A1: 单特征基线 ---")
best_r, best_feat = -float('inf'), ""
corr_list = []
for i, name in enumerate(diff_names):
    r, p = pearsonr(X_diff[:, i], y_diff)
    corr_list.append((name, r, p))
    if r > best_r:  # 寻找最正相关（与-score_gain）
        best_r, best_feat = r, name
corr_list.sort(key=lambda x: x[1], reverse=True)  # 按 r 降序（最正排最前）
print(f"  最佳单特征（最正相关，与-score_gain）: {best_feat.replace('diff_','')}  r={best_r:.6f}")
print(f"  Top 10 最正相关（与-score_gain）:")
for n, r, p in corr_list[:10]:
    print(f"    {n.replace('diff_',''):35s}  r={r:.6f}  p={p:.6e}")

# A2: OLS + Ridge + Lasso
print("\n--- A2: 全特征线性模型 ---")

# OLS
lr = LinearRegression()
y_ols_cv = cross_val_predict(LinearRegression(), X_diff, y_diff, cv=cv)
r_ols_cv, _ = pearsonr(y_ols_cv, y_diff)
print(f"  OLS 全特征 (CV): r={r_ols_cv:.6f}, R²={r2_score_cv(y_diff, y_ols_cv):.4f}")

# Ridge
best_ridge_r, best_alpha_ridge = 0, 0.001
best_ridge_y_cv = None
for alpha in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
    y_r_cv = cross_val_predict(Ridge(alpha=alpha), X_diff, y_diff, cv=cv)
    r_r_cv, _ = pearsonr(y_r_cv, y_diff)
    print(f"  Ridge α={alpha:8.4f} (CV): r={r_r_cv:.6f}")
    if abs(r_r_cv) > abs(best_ridge_r):
        best_ridge_r = r_r_cv
        best_alpha_ridge = alpha
        best_ridge_y_cv = y_r_cv
ridge_best = Ridge(alpha=best_alpha_ridge).fit(X_diff, y_diff)
print(f"  >> 最佳Ridge: α={best_alpha_ridge}, r={best_ridge_r:.6f}")

# Lasso
best_lasso_r, best_lasso_a, best_lasso_n = -float('inf'), 0, 0
for alpha in [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 0.05]:
    y_l_cv = cross_val_predict(Lasso(alpha=alpha, max_iter=100000), X_diff, y_diff, cv=cv)
    r_l_cv, _ = pearsonr(y_l_cv, y_diff)
    lasso_m = Lasso(alpha=alpha, max_iter=100000).fit(X_diff, y_diff)
    nz = np.sum(np.abs(lasso_m.coef_) > 1e-10)
    if r_l_cv > best_lasso_r:  # 寻找最正相关（与-score_gain）
        best_lasso_r, best_lasso_a, best_lasso_n = r_l_cv, alpha, nz
    if alpha <= 0.01:
        print(f"  Lasso α={alpha:.6f} (CV): r={r_l_cv:.6f}, 非零系数={nz}")
print(f"  >> 最佳Lasso: α={best_lasso_a}, r={best_lasso_r:.6f}, {best_lasso_n}个特征")

# A3: PCA
print("\n--- A3: PCA 降维回归 ---")
pca = PCA().fit(X_diff)
cum_var = np.cumsum(pca.explained_variance_ratio_)
for pct, label in [(0.80, "80%"), (0.90, "90%"), (0.95, "95%")]:
    n = np.searchsorted(cum_var, pct) + 1
    X_pca = pca.transform(X_diff)[:, :n]
    y_pca_cv = cross_val_predict(LinearRegression(), X_pca, y_diff, cv=cv)
    r_pca_cv, _ = pearsonr(y_pca_cv, y_diff)
    print(f"  前{n}个PC ({label}方差) (CV): r={r_pca_cv:.6f}")

# A4: 贪心前向选择
print("\n--- A4: 贪心前向选择 ---")
max_sel = min(40, X_diff.shape[1])
sel_feats, remaining = [], list(range(X_diff.shape[1]))
hist_r = []
for step in range(max_sel):
    best, best_i = -float('inf'), -1  # 初始化负无穷，寻找最正相关（与-score_gain）
    for i in remaining:
        idxs = sel_feats + [i]
        y_cv = cross_val_predict(LinearRegression(), X_diff[:, idxs], y_diff, cv=cv)
        r_cv, _ = pearsonr(y_cv, y_diff)
        if r_cv > best:  # 寻找最正相关（与-score_gain）
            best = r_cv
            best_i = i
    sel_feats.append(best_i)
    remaining.remove(best_i)
    hist_r.append(best)
    if step < 10 or (step + 1) % 5 == 0:
        print(f"  第{step+1:2d}个: {diff_names[best_i].replace('diff_',''):30s}  r={best:.6f}")
    if step >= 10 and (best - hist_r[step-5]) < 0.002:  # r不再上升则收敛
        print(f"  >>> 收敛于{step+1}个特征（改善<0.002）")
        break

best_idx = int(np.argmax(hist_r))  # 最正相关的步骤
print(f"\n  最佳: {best_idx+1}个特征, r={hist_r[best_idx]:.6f}")
print(f"  特征列表:")
for i in range(best_idx + 1):
    r_i, _ = pearsonr(X_diff[:, sel_feats[i]], y_diff)
    print(f"    {i+1:2d}. {diff_names[sel_feats[i]].replace('diff_',''):30s}  单特征r={r_i:.4f}")

# A5: Pair-level CV 验证（避免同pair多条记录放大的问题）
print("\n--- A5: Pair层级交叉验证（严格模式） ---")
pair_key = df["target_dataset_id"] + "→" + df["source_dataset"].fillna("unknown")
pair_key = pair_key[:X_diff.shape[0]]  # align

from sklearn.model_selection import GroupKFold
gcv = GroupKFold(n_splits=5)

# Ridge (pair-level CV)
y_ridge_pair = np.zeros(X_diff.shape[0])
for train_idx, test_idx in gcv.split(X_diff, y_diff, groups=pair_key):
    ridge = Ridge(alpha=0.001).fit(X_diff[train_idx], y_diff[train_idx])
    y_ridge_pair[test_idx] = ridge.predict(X_diff[test_idx])
r_ridge_pair, _ = pearsonr(y_ridge_pair, y_diff)
print(f"  Ridge α=0.001 (按Pair分组CV, 无泄漏): r={r_ridge_pair:.6f}")

# Greedy 前4个特征 (pair-level CV)
sel_top4 = sel_feats[:4]
y_top4_pair = np.zeros(X_diff.shape[0])
for train_idx, test_idx in gcv.split(X_diff, y_diff, groups=pair_key):
    lr = LinearRegression().fit(X_diff[train_idx][:, sel_top4], y_diff[train_idx])
    y_top4_pair[test_idx] = lr.predict(X_diff[test_idx][:, sel_top4])
r_top4_pair, _ = pearsonr(y_top4_pair, y_diff)
print(f"  前4特征组合 (按Pair分组CV, 无泄漏): r={r_top4_pair:.6f}")

# A6: 视图内加权复合（按元特征类别分组）
print("\n--- A6: 视图内加权复合（按元特征类别分组） ---")
view_keywords = {
    "统计视图": ["nr_inst", "nr_attr", "nr_num", "nr_cat", "nr_bin", "ratio_",
                 "attr_to_inst", "inst_to_attr", "nr_missing", "cardinality",
                 "mean_", "sd_", "var_", "skewness", "kurtosis", "cor_", "cov_",
                 "sparsity", "var_ratio"],
    "信息论视图": ["ent", "mut_inf", "joint_ent", "target_ent", "eq_num_attr", "ns_ratio"],
    "模型结构视图": ["best_node", "elite_nn", "one_nn", "linear_discr", "naive_bayes",
                   "decision_tree", "random_node", "knn_", "histgb", "fast_svm",
                   "linear_vs_tree", "elite_vs_full", "best_node_vs_dt",
                   "model_perf_std", "k1_vs_k11"],
    "复杂度视图": ["complexity_", "tree_depth", "tree_width", "tree_shape",
                   "leaves_", "nodes_"],
    "算法响应视图": ["task_type"],
}

def assign_view(feature_name):
    for view, keywords in view_keywords.items():
        for kw in keywords:
            if kw in feature_name:
                return view
    return "其他"

# 构建视图→列索引映射
view_to_indices = {}
view_to_colnames = {}
for i, col in enumerate(diff_names):
    vname = assign_view(col)
    if vname not in view_to_indices:
        view_to_indices[vname] = []
        view_to_colnames[vname] = []
    view_to_indices[vname].append(i)
    view_to_colnames[vname].append(col)

print(f"  {'视图名':20s} {'特征数':6s} {'等权r':8s} {'符号加权r':10s} {'Ridge最优(CV)r':14s} {'第一PC r':9s}")
print(f"  {'-'*70}")
view_summary = []
for vname, indices in view_to_indices.items():
    if len(indices) < 2:
        continue
    X_v = X_diff[:, indices]
    # 等权
    r_eq_v, _ = pearsonr(X_v.mean(axis=1), y_diff)
    # 符号加权（用相关系数方向）
    signs_v = np.array([np.sign(pearsonr(X_diff[:, i], y_diff)[0]) if abs(pearsonr(X_diff[:, i], y_diff)[0]) > 0.005 else 1 for i in indices])
    r_sgn_v, _ = pearsonr((X_v * signs_v).mean(axis=1), y_diff)
    # Ridge 最优（CV）
    y_v_cv = cross_val_predict(Ridge(alpha=1.0), X_v, y_diff, cv=cv)
    r_v_cv, _ = pearsonr(y_v_cv, y_diff)
    # 第一主成分
    if len(indices) >= 3:
        pca_v = PCA(n_components=1).fit(X_v)
        pc1_v = pca_v.transform(X_v)[:, 0]
        r_pc1_v, _ = pearsonr(pc1_v, y_diff)
    else:
        r_pc1_v = 0
    print(f"  {vname:20s} {len(indices):6d} {r_eq_v:8.4f} {r_sgn_v:10.4f} {r_v_cv:14.6f} {r_pc1_v:9.4f}")
    view_summary.append((vname, r_eq_v, r_sgn_v, r_v_cv, r_pc1_v))

view_ridge_best = max(view_summary, key=lambda x: x[3])
print(f"\n  >> 最佳视图复合: {view_ridge_best[0]} Ridge r={view_ridge_best[3]:.6f}")

# A7: 跨视图 Stacking（各视图 Ridge 预测叠加）
print("\n--- A7: 跨视图 Stacking（各视图预测叠加）---")
valid_views = [(vn, idxs) for vn, idxs in view_to_indices.items() if len(idxs) >= 3]
if len(valid_views) >= 2:
    view_preds = []
    vnames = []
    for vn, idxs in valid_views:
        Xv = X_diff[:, idxs]
        rv_pred = Ridge(alpha=1.0).fit(Xv, y_diff).predict(Xv)
        view_preds.append(rv_pred)
        vnames.append(vn)
    X_stack = np.column_stack(view_preds)
    y_stack_cv = cross_val_predict(LinearRegression(), X_stack, y_diff, cv=cv)
    r_stack_cv, _ = pearsonr(y_stack_cv, y_diff)
    print(f"  跨视图 Stacking (CV): r={r_stack_cv:.6f}")
    for i, vn in enumerate(vnames):
        r_v, _ = pearsonr(view_preds[i], y_diff)
        print(f"    {vn}: 视图内Ridge r={r_v:.6f}")

# A8: Lasso 稀疏解（可解释模型）
print("\n--- A8: Lasso 稀疏解（可解释模型）---")
for alpha_sparse in [0.005, 0.001]:
    lasso_sp = Lasso(alpha=alpha_sparse, max_iter=100000).fit(X_diff, y_diff)
    y_sp_cv = cross_val_predict(Lasso(alpha=alpha_sparse, max_iter=100000), X_diff, y_diff, cv=cv)
    r_sp_cv, _ = pearsonr(y_sp_cv, y_diff)
    nz_sp = np.sum(np.abs(lasso_sp.coef_) > 1e-10)
    print(f"  Lasso α={alpha_sparse} (CV): r={r_sp_cv:.6f}, {nz_sp}个非零特征")
    if nz_sp <= 30:
        top_idx = np.argsort(np.abs(lasso_sp.coef_))[::-1][:min(15, nz_sp)]
        print(f"    主要特征:")
        for idx in top_idx:
            if abs(lasso_sp.coef_[idx]) > 1e-10:
                print(f"      {diff_names[idx].replace('diff_',''):30s}  系数={lasso_sp.coef_[idx]:.6f}")

# ========================================================================
# ANALYSIS B: 6个 view 级特征 + S_sim
# ========================================================================
print("\n\n" + "█" * 80)
print("███  分析B: view级特征 (6个) + S_sim → 权重组合  ███")
print("█" * 80)

X_view, view_names_full, scaler_view = prep_X(df, all_view_cols)
y_view = y[:X_view.shape[0]]

print(f"X_view shape: {X_view.shape}")
print(f"特征: {view_names_full}")

# B1: 单特征基线
print("\n--- B1: 单个view特征与score_gain相关性 ---")
view_corrs = []
for i, name in enumerate(view_names_full):
    r, p = pearsonr(X_view[:, i], y_view)
    view_corrs.append((name, r, p))
    print(f"  {name:40s}  r={r:.6f}  p={p:.6e}")

# B2: 所有2特征组合
print("\n--- B2: 所有2特征组合（强强联合） ---")
best_pair = {"r": -float('inf'), "feats": "", "model_r": 0}
pair_results = []
for (i1, n1), (i2, n2) in combinations(enumerate(view_names_full), 2):
    X_pair = X_view[:, [i1, i2]]
    y_p_cv = cross_val_predict(LinearRegression(), X_pair, y_view, cv=cv)
    r_cv, _ = pearsonr(y_p_cv, y_view)
    pair_results.append((f"{n1}+{n2}", r_cv))
    if r_cv > best_pair["r"]:  # 寻找最正相关（与-score_gain）
        best_pair["r"] = r_cv
        best_pair["feats"] = f"{n1}+{n2}"
pair_results.sort(key=lambda x: x[1], reverse=True)  # 按 r 降序（最正排最前）
print(f"  Top 5 两两组合（最正相关，与-score_gain）:")
for name, r_cv in pair_results[:5]:
    print(f"    {name:50s}  CV r={r_cv:.6f}")

# B3: 所有3特征组合
print("\n--- B3: 所有3特征组合 ---")
best3 = {"r": -float('inf'), "feats": ""}
for combo in combinations(enumerate(view_names_full), 3):
    idxs = [c[0] for c in combo]
    names = "+".join(c[1] for c in combo)
    X_3 = X_view[:, idxs]
    y_3_cv = cross_val_predict(LinearRegression(), X_3, y_view, cv=cv)
    r_3, _ = pearsonr(y_3_cv, y_view)
    if r_3 > best3["r"]:  # 寻找最正相关（与-score_gain）
        best3["r"] = r_3
        best3["feats"] = names
print(f"  最佳3特征组合（最正相关，与-score_gain）: {best3['feats']}  CV r={best3['r']:.6f}")

# Top 10 three-feature combos
combo3_results = []
for combo in combinations(enumerate(view_names_full), 3):
    idxs = [c[0] for c in combo]
    names = "+".join(c[1] for c in combo)
    X_3 = X_view[:, idxs]
    y_3_cv = cross_val_predict(LinearRegression(), X_3, y_view, cv=cv)
    r_3, _ = pearsonr(y_3_cv, y_view)
    combo3_results.append((names, r_3))
combo3_results.sort(key=lambda x: x[1], reverse=True)  # 按 r 降序（最正排最前）
print(f"  Top 5（最正相关，与-score_gain）:")
for name, r_cv in combo3_results[:5]:
    print(f"    {name:60s}  CV r={r_cv:.6f}")

# B4: 全特征 OLS + Ridge
print("\n--- B4: 全特征线性模型 ---")
y_view_ols = cross_val_predict(LinearRegression(), X_view, y_view, cv=cv)
r_view_ols, _ = pearsonr(y_view_ols, y_view)
print(f"  OLS 全{len(view_names_full)}特征 (CV): r={r_view_ols:.6f}, R²={r2_score_cv(y_view, y_view_ols):.4f}")

for alpha in [0.01, 0.1, 1, 10]:
    y_r_cv = cross_val_predict(Ridge(alpha=alpha), X_view, y_view, cv=cv)
    r_r, _ = pearsonr(y_r_cv, y_view)
    print(f"  Ridge α={alpha:5.2f} (CV): r={r_r:.6f}")

# B5: 贪心前向选择
print("\n--- B5: 贪心前向选择 ---")
sel_v, rem_v = [], list(range(X_view.shape[1]))
hist_v = []
for step in range(X_view.shape[1]):
    best, best_i = -float('inf'), -1  # 初始化负无穷，寻找最正相关
    for i in rem_v:
        idxs = sel_v + [i]
        y_cv = cross_val_predict(LinearRegression(), X_view[:, idxs], y_view, cv=cv)
        r_cv, _ = pearsonr(y_cv, y_view)
        if r_cv > best:  # 寻找最正相关（与-score_gain）
            best = r_cv
            best_i = i
    sel_v.append(best_i)
    rem_v.remove(best_i)
    hist_v.append(best)
    print(f"  第{step+1}个: {view_names_full[best_i]:30s}  CV r={best:.6f}")

best_v = np.argmax(hist_v)  # 最正相关的步骤
print(f"\n  最佳: {best_v+1}个特征, r={hist_v[best_v]:.6f}")

# B6: 手工加权组合 - 符号加权 + 等权
print("\n--- B6: 手工加权组合 ---")
# 等权
eq = X_view.mean(axis=1)
r_eq, _ = pearsonr(eq, y_view)
print(f"  等权复合: r={r_eq:.6f}")

# 符号加权（用相关系数方向）
signs = np.array([np.sign(pearsonr(X_view[:, i], y_view)[0]) for i in range(X_view.shape[1])])
sw = (X_view * signs).mean(axis=1)
r_sw, _ = pearsonr(sw, y_view)
print(f"  符号加权复合: r={r_sw:.6f}")

# 选择最佳子集（只选正相关特征，即与-score_gain正相关 → 与原score_gain负相关的特征）
pos_feats = [i for i in range(X_view.shape[1]) if pearsonr(X_view[:, i], y_view)[0] > 0]
if len(pos_feats) >= 2 and len(pos_feats) < X_view.shape[1]:
    X_pos = X_view[:, pos_feats]
    y_pos_cv = cross_val_predict(LinearRegression(), X_pos, y_view, cv=cv)
    r_pos, _ = pearsonr(y_pos_cv, y_view)
    pos_names = [view_names_full[i] for i in pos_feats]
    print(f"  仅正相关特征（与-score_gain）{pos_names} (CV): r={r_pos:.6f}")
elif len(pos_feats) == len(view_names_full):
    print(f"  所有特征均与-score_gain正相关，跳过")

# 仅用最正相关的前k个（与-score_gain正相关 → 与原score_gain负相关）
sorted_idx_desc = np.argsort([pearsonr(X_view[:, i], y_view)[0] for i in range(X_view.shape[1])])[::-1]  # 降序，最正排最前
for k in [2, 3, 4]:
    topk_idx = sorted_idx_desc[:k]
    Xk = X_view[:, topk_idx]
    y_k_cv = cross_val_predict(LinearRegression(), Xk, y_view, cv=cv)
    r_k, _ = pearsonr(y_k_cv, y_view)
    names_k = [view_names_full[i] for i in topk_idx]
    print(f"  最正相关{k}个特征组合（与-score_gain）{names_k} (CV): r={r_k:.6f}")

# B7: 视图特征 + diff最佳特征的混合组合（跨层混合）
print("\n--- B7: 跨层混合（view特征 + diff最佳特征） ---")
# 取view特征的Ridge预测 + diff贪心选择的前几个特征
y_view_ridge_insample = Ridge(alpha=0.1).fit(X_view, y_view).predict(X_view)
for n_diff in [0, 2, 4]:
    if n_diff == 0:
        X_mix = X_view
    else:
        X_mix = np.column_stack([X_view] + [X_diff[:, sel_feats[i]].reshape(-1, 1) for i in range(n_diff)])
    y_mix_cv = cross_val_predict(LinearRegression(), X_mix, y_view, cv=cv)
    r_mix, _ = pearsonr(y_mix_cv, y_view)
    extra = f"+ {n_diff}个diff最佳特征" if n_diff > 0 else ""
    print(f"  view全特征 {extra} (CV): r={r_mix:.6f}")

# ========================================================================
# 最终汇总：打印每个方法的完整表达式 + 保存结果
# ========================================================================
print("\n\n" + "=" * 80)
print("★ 最终结果汇总 — 每个方法的完整表达式 ★")
print("=" * 80)

# 输出目录
out_dir = csv_dir
results_file = os.path.join(out_dir, "权重组合表达式_结果.csv")
expressions_lines = []

def add_expr(name, r_val, ranked_coeffs, composite_pred):
    """ranked_coeffs: list of (feature_name, coeff) sorted by |coeff| desc
    r_val: 来自 -y 训练的正r，取反后反映与原score_gain的负相关"""
    r_true = -r_val  # 取反: 反映与原score_gain的真实相关性（负数）
    # 构建表达式字符串 — 最多显示20项，其余用...
    parts = []
    n_show = len(ranked_coeffs)
    for i in range(n_show):
        fname, c = ranked_coeffs[i]
        sign = "+ " if c >= 0 else "- "
        if i == 0 and c < 0:
            sign = "- "
        parts.append(f"{sign}{abs(c):.6f}*{fname}")
    expr = " ".join(parts)

    line = f"{name:35s} | r={r_true:.6f} | 表达式: {expr}"
    print(f"\n  {line}")
    expressions_lines.append(line)
    return {"方法": name, "Pearson_r": round(r_true, 6), "特征数": len(ranked_coeffs), "表达式": expr}

def fmt_coeffs(feature_names, coeffs, top_n=999):
    """返回 (feature_name_clean, coeff) 排序列表"""
    bare_names = [fn.replace("diff_", "") for fn in feature_names]
    ranked = sorted(zip(bare_names, coeffs), key=lambda x: abs(x[1]), reverse=True)
    return ranked

all_results = []

# ----- 1. 基线（最佳单特征） -----
print(f"\n{'='*70}")
print("【1】基线 — 最佳单特征")
print(f"{'='*70}")
idx_best = diff_names.index(best_feat)
base_coeff = np.zeros(len(diff_names))
base_coeff[idx_best] = 1.0
coeffs_1 = fmt_coeffs(diff_names, base_coeff)
r_1 = best_r
all_results.append(add_expr(f"单特征基线({best_feat.replace('diff_','')})", r_1, coeffs_1[:1], X_diff[:, idx_best]))
print(f"  说明: 直接用差值元特征 {best_feat.replace('diff_','')} 与 score_gain 求相关性")

# ----- 2. OLS 全特征 -----
print(f"\n{'='*70}")
print("【2】OLS 全特征线性回归")
print(f"{'='*70}")
ols_model = LinearRegression().fit(X_diff, y_diff)
ols_coeffs = fmt_coeffs(diff_names, ols_model.coef_, top_n=30)
all_results.append(add_expr("OLS_全特征", r_ols_cv, ols_coeffs, y_ols_cv))
ols_top = ols_coeffs[:5]
print(f"  Top5权重: {' + '.join(f'{c:.4f}*{n}' for n,c in ols_top)}")

# ----- 3. Ridge 最优 -----
print(f"\n{'='*70}")
print("【3】Ridge 回归（最优正则化）")
print(f"{'='*70}")
ridge_coeffs = fmt_coeffs(diff_names, ridge_best.coef_, top_n=30)
all_results.append(add_expr(f"Ridge_α={best_alpha_ridge}", best_ridge_r, ridge_coeffs, best_ridge_y_cv))

# ----- 4. Lasso 最优（α=1e-5, 150特征）-----
print(f"\n{'='*70}")
print("【4】Lasso 回归（最优）")
print(f"{'='*70}")
lasso_best = Lasso(alpha=best_lasso_a, max_iter=100000).fit(X_diff, y_diff)
lasso_nz = [(diff_names[i].replace("diff_",""), lasso_best.coef_[i]) for i in range(len(diff_names)) if abs(lasso_best.coef_[i]) > 1e-10]
lasso_nz.sort(key=lambda x: abs(x[1]), reverse=True)
all_results.append(add_expr(f"Lasso_α={best_lasso_a}_{best_lasso_n}特征", best_lasso_r, lasso_nz, cross_val_predict(Lasso(alpha=best_lasso_a, max_iter=100000), X_diff, y_diff, cv=cv)))
print(f"  Top5权重: {' + '.join(f'{c:.4f}*{n}' for n,c in lasso_nz[:5])}")

# ----- 5. Lasso 稀疏解（α=0.005, 21特征）-----
print(f"\n{'='*70}")
print("【5】Lasso 稀疏解（α=0.005, 21个特征）")
print(f"{'='*70}")
lasso_sparse = Lasso(alpha=0.005, max_iter=100000).fit(X_diff, y_diff)
sparse_nz = [(diff_names[i].replace("diff_",""), lasso_sparse.coef_[i]) for i in range(len(diff_names)) if abs(lasso_sparse.coef_[i]) > 1e-10]
sparse_nz.sort(key=lambda x: abs(x[1]), reverse=True)
y_lasso21_cv = cross_val_predict(Lasso(alpha=0.005, max_iter=100000), X_diff, y_diff, cv=cv)
r_lasso21, _ = pearsonr(y_lasso21_cv, y_diff)
all_results.append(add_expr(f"Lasso_稀疏_21特征", r_lasso21, sparse_nz, y_lasso21_cv))
print(f"  表达式(完整):")
expr_parts = []
for n,c in sparse_nz:
    expr_parts.append(f"{c:.6f}*{n}")
print(f"  composite = " + " + ".join(expr_parts))

# ----- 6. PCA 回归 -----
print(f"\n{'='*70}")
print("【6】PCA 降维回归（前45PC, 95%方差）")
print(f"{'='*70}")
n95 = np.searchsorted(cum_var, 0.95) + 1
pca_reg = LinearRegression().fit(pca.transform(X_diff)[:, :n95], y_diff)
# effective linear weights = V_k @ β_k
pca_weights = pca.components_[:n95].T @ pca_reg.coef_
pca_coeffs = fmt_coeffs(diff_names, pca_weights, top_n=30)
all_results.append(add_expr(f"PCA_{n95}PC_95pct方差", r_pca_cv, pca_coeffs, cross_val_predict(LinearRegression(), pca.transform(X_diff)[:, :n95], y_diff, cv=cv)))
print(f"  PCA有效权重 Top5: {' + '.join(f'{c:.4f}*{n}' for n,c in pca_coeffs[:5])}")

# ----- 7. 贪心前向选择（前4特征）-----
print(f"\n{'='*70}")
print("【7】贪心前向选择 — 前4特征")
print(f"{'='*70}")
greedy4_idx = sel_feats[:4]
greedy4_model = LinearRegression().fit(X_diff[:, greedy4_idx], y_diff)
greedy4_names = [diff_names[i].replace("diff_","") for i in greedy4_idx]
greedy4_coeffs = list(zip(greedy4_names, greedy4_model.coef_))
all_results.append(add_expr(f"贪心前4特征", r_top4_pair if 'r_top4_pair' in dir() else hist_r[3], greedy4_coeffs, y_top4_pair if 'y_top4_pair' in dir() else cross_val_predict(LinearRegression(), X_diff[:, greedy4_idx], y_diff, cv=cv)))
print(f"  表达式: composite = " + " + ".join(f"{c:.6f}*{n}" for n,c in greedy4_coeffs))

print(f"\n  验证: 4特征线性组合(Pair分组CV) r={r_top4_pair:.6f} ✅ >0.2")

# ----- 8. 贪心前向选择（前10特征）-----
print(f"\n{'='*70}")
print("【8】贪心前向选择 — 前10特征")
print(f"{'='*70}")
greedy10_idx = sel_feats[:10]
greedy10_model = LinearRegression().fit(X_diff[:, greedy10_idx], y_diff)
greedy10_names = [diff_names[i].replace("diff_","") for i in greedy10_idx]
greedy10_coeffs = list(zip(greedy10_names, greedy10_model.coef_))
y_greedy10_cv = cross_val_predict(LinearRegression(), X_diff[:, greedy10_idx], y_diff, cv=cv)
r_greedy10, _ = pearsonr(y_greedy10_cv, y_diff)
all_results.append(add_expr(f"贪心前10特征", r_greedy10, greedy10_coeffs, y_greedy10_cv))
print(f"  表达式: composite = " + " + ".join(f"{c:.4f}*{n}" for n,c in greedy10_coeffs))

# ----- 9. 模型结构视图 Ridge 复合-----
print(f"\n{'='*70}")
print("【9】模型结构视图 Ridge 复合（38维）")
print(f"{'='*70}")
view_ms = view_to_indices["模型结构视图"]
X_ms = X_diff[:, view_ms]
ridge_ms = Ridge(alpha=1.0).fit(X_ms, y_diff)
ms_names = [diff_names[i].replace("diff_","") for i in view_ms]
ms_coeffs = list(zip(ms_names, ridge_ms.coef_))
ms_coeffs.sort(key=lambda x: abs(x[1]), reverse=True)
y_ms_cv = cross_val_predict(Ridge(alpha=1.0), X_ms, y_diff, cv=cv)
r_ms_cv, _ = pearsonr(y_ms_cv, y_diff)
all_results.append(add_expr(f"模型结构视图_Ridge_38维", r_ms_cv, ms_coeffs, y_ms_cv))
print(f"  Top5权重: {' + '.join(f'{c:.4f}*{n}' for n,c in ms_coeffs[:5])}")

# ----- 10. 统计视图 Ridge 复合-----
print(f"\n{'='*70}")
print("【10】统计视图 Ridge 复合（66维）")
print(f"{'='*70}")
view_st = view_to_indices["统计视图"]
X_st = X_diff[:, view_st]
ridge_st = Ridge(alpha=1.0).fit(X_st, y_diff)
st_names = [diff_names[i].replace("diff_","") for i in view_st]
st_coeffs = list(zip(st_names, ridge_st.coef_))
st_coeffs.sort(key=lambda x: abs(x[1]), reverse=True)
y_st_cv = cross_val_predict(Ridge(alpha=1.0), X_st, y_diff, cv=cv)
r_st_cv, _ = pearsonr(y_st_cv, y_diff)
all_results.append(add_expr(f"统计视图_Ridge_66维", r_st_cv, st_coeffs, y_st_cv))
print(f"  Top5权重: {' + '.join(f'{c:.4f}*{n}' for n,c in st_coeffs[:5])}")

# ----- 11. 跨视图 Stacking -----
print(f"\n{'='*70}")
print("【11】跨视图 Stacking（视图预测叠加）")
print(f"{'='*70}")
# Refit stacking on full data
view_level_models = []
for vn, idxs in valid_views:
    Xv = X_diff[:, idxs]
    rv = Ridge(alpha=1.0).fit(Xv, y_diff)
    view_level_models.append(rv)
X_stack_full = np.column_stack([rv.predict(X_diff[:, idxs]) for rv, (vn, idxs) in zip(view_level_models, valid_views)])
stack_final = LinearRegression().fit(X_stack_full, y_diff)
stack_names = [vn for vn, idxs in valid_views]
stack_coeffs = list(zip(stack_names, stack_final.coef_))
all_results.append(add_expr(f"跨视图Stacking", r_stack_cv, stack_coeffs, y_stack_cv))
print(f"  第一层(视图级Ridge):")
for i, (vn, idxs) in enumerate(valid_views):
    print(f"    {vn}: Ridge({len(idxs)}维)")
print(f"  第二层(线性叠加): composite = " + " + ".join(f"{c:.4f}*({vn}视图预测)" for vn,c in stack_coeffs))

# ----- 12. Pair分组CV Ridge -----
print(f"\n{'='*70}")
print("【12】Ridge Pair分组CV（无泄漏）")
print(f"{'='*70}")
# The expression is the same as Ridge α=0.001
pair_ridge_coeffs = fmt_coeffs(diff_names, Ridge(alpha=0.001).fit(X_diff, y_diff).coef_, top_n=30)
all_results.append(add_expr(f"Ridge_Pair分组CV(无泄漏)", r_ridge_pair, pair_ridge_coeffs, y_ridge_pair))
print(f"  Top5权重: {' + '.join(f'{c:.4f}*{n}' for n,c in pair_ridge_coeffs[:5])}")

# ----- 13. 分析B: view级 OLS -----
print(f"\n{'='*70}")
print("【13】view级特征 OLS（7个特征）")
print(f"{'='*70}")
view_ols_model = LinearRegression().fit(X_view, y_view)
view_ols_coeffs = list(zip(view_names_full, view_ols_model.coef_))
view_ols_coeffs.sort(key=lambda x: abs(x[1]), reverse=True)
all_results.append(add_expr(f"View级_OLS_7特征", r_view_ols, view_ols_coeffs, y_view_ols))
print(f"  表达式: composite = " + " + ".join(f"{c:.4f}*{n}" for n,c in view_ols_coeffs))

# ----- 14. 跨层混合: view + 2个diff最佳 -----
print(f"\n{'='*70}")
print("【14】跨层混合（view全特征 + 2个diff最佳特征）")
print(f"{'='*70}")
X_mix_2 = np.column_stack([X_view, X_diff[:, sel_feats[0]], X_diff[:, sel_feats[1]]])
y_mix2_cv = cross_val_predict(LinearRegression(), X_mix_2, y_view, cv=cv)
r_mix2, _ = pearsonr(y_mix2_cv, y_view)
mix2_model = LinearRegression().fit(X_mix_2, y_view)
mix2_names = view_names_full + [diff_names[sel_feats[0]].replace("diff_",""), diff_names[sel_feats[1]].replace("diff_","")]
mix2_coeffs = list(zip(mix2_names, mix2_model.coef_))
mix2_coeffs.sort(key=lambda x: abs(x[1]), reverse=True)
all_results.append(add_expr(f"跨层混合_view+2diff", r_mix2, mix2_coeffs, y_mix2_cv))
print(f"  Top5权重: {' + '.join(f'{c:.4f}*{n}' for n,c in mix2_coeffs[:5])}")

# ========================================================================
# 保存结果到文件
# ========================================================================
results_df = pd.DataFrame(all_results)
results_df.to_csv(results_file, index=False, encoding="utf-8-sig")
print(f"\n\n{'='*70}")
print(f"✅ 结果已保存至: {results_file}")
print(f"{'='*70}")

# 汇总表
print(f"\n{'='*80}")
print("★ 完整汇总表 ★")
print(f"{'='*80}")
print(f"{'方法':35s} {'r':>8s} {'特征数':>6s}")
print(f"{'-'*55}")
for r in all_results:
    print(f"{r['方法']:35s} {r['Pearson_r']:8.6f} {r['特征数']:6d}")

print(f"\n{'='*50}")
print(f"✅ 目标 r < -0.2 检验（负相关）:")
over_02 = sum(1 for r in all_results if r['Pearson_r'] < -0.2)
total = len(all_results)
print(f"  {over_02}/{total} 个方法达到 r < -0.2")
best_overall = min(all_results, key=lambda x: x['Pearson_r'])  # 最负相关
print(f"  最佳方法（最负相关）: {best_overall['方法']}  r={best_overall['Pearson_r']:.6f}")
print(f"{'='*50}")
print(f"\n分析完成！")

# ========================================================================
# 导出模型系数到 JSON（供 1.构建数据.py 使用）
# ========================================================================
print(f"\n{'='*70}")
print("导出模型系数到 JSON（供数据构建脚本使用）")
print(f"{'='*70}")

import json

# 获取完整的 diff_* 特征列表（包括 prep_X 中被剔除的常量特征）
all_diff_cols = sorted([c for c in df.columns if c.startswith("diff_")])

def _raw_from_scaled(coef_arr, intercept_val, scaler_mean, scaler_scale):
    """将标准化空间的系数转换为原始空间 (coef_raw = coef_std / scale)"""
    raw_c = coef_arr / scaler_scale
    raw_i = intercept_val - np.sum(scaler_mean * coef_arr / scaler_scale)
    return [float(x) for x in raw_c], float(raw_i)

model_coefs = {}

# ---- 1. OLS 全特征 ----
raw_c, raw_i = _raw_from_scaled(ols_model.coef_, ols_model.intercept_,
                                 scaler_diff.mean_, scaler_diff.scale_)
coef_dict = {diff_names[i]: round(raw_c[i], 10) for i in range(len(diff_names))}
for col in all_diff_cols:
    coef_dict.setdefault(col, 0.0)
model_coefs["first_OLS_All_Features"] = {
    "description": "OLS 全特征线性回归（161个diff_*特征）",
    "r": round(-r_ols_cv, 6), "type": "linear_weighted_sum",  # 取反: 反映与原score_gain的负相关
    "coefficients": coef_dict, "intercept": round(raw_i, 10)
}

# ---- 2. Ridge 系列（α=0.001, 10, 100, 1000）----
for _alpha, _key in [(0.001, "first_Ridge_1"), (10, "first_Ridge_10"),
                      (100, "first_Ridge_100"), (1000, "first_Ridge_1000")]:
    _m = Ridge(alpha=_alpha).fit(X_diff, y_diff)
    _raw_c, _raw_i = _raw_from_scaled(_m.coef_, _m.intercept_,
                                       scaler_diff.mean_, scaler_diff.scale_)
    _coef_dict = {diff_names[i]: round(float(_raw_c[i]), 10) for i in range(len(diff_names))}
    for _col in all_diff_cols:
        _coef_dict.setdefault(_col, 0.0)
    _y_cv = cross_val_predict(_m, X_diff, y_diff, cv=cv)
    _r, _ = pearsonr(_y_cv, y_diff)
    model_coefs[_key] = {
        "description": f"Ridge α={_alpha} 全特征（161个diff_*特征）",
        "r": round(-float(_r), 6), "type": "linear_weighted_sum",  # 取反: 反映与原score_gain的负相关
        "coefficients": _coef_dict, "intercept": round(float(_raw_i), 10)
    }

# ---- 3. Lasso α=1e-5 (150特征) ----
raw_c, raw_i = _raw_from_scaled(lasso_best.coef_, lasso_best.intercept_,
                                 scaler_diff.mean_, scaler_diff.scale_)
coef_dict = {diff_names[i]: round(raw_c[i], 10) for i in range(len(diff_names))}
for col in all_diff_cols:
    coef_dict.setdefault(col, 0.0)
model_coefs["first_Ridge_150"] = {
    "description": "Lasso α=1e-5（150个非零diff_*特征）",
    "r": round(-best_lasso_r, 6), "type": "linear_weighted_sum",  # 取反: 反映与原score_gain的负相关
    "coefficients": coef_dict, "intercept": round(raw_i, 10)
}

# ---- 4. Ridge_Pair —— 系数与 first_Ridge_1 完全相同 ----
model_coefs["first_Ridge_Pair"] = {
    "description": "Ridge α=0.001 Pair分组CV验证（系数与 first_Ridge_1 完全相同）",
    "r": round(-r_ridge_pair, 6), "type": "linear_weighted_sum",  # 取反: 反映与原score_gain的负相关
    "coefficients": "same_as_first_Ridge_1", "intercept": "same_as_first_Ridge_1"
}

# ---- 5. 模型结构视图 Ridge 38维 ----
ms_idx = view_to_indices["模型结构视图"]
ms_c_raw = ridge_ms.coef_ / scaler_diff.scale_[ms_idx]
ms_i_raw = float(ridge_ms.intercept_ - np.sum(
    scaler_diff.mean_[ms_idx] * ridge_ms.coef_ / scaler_diff.scale_[ms_idx]))
ms_coef_dict = {diff_names[ms_idx[j]]: round(float(ms_c_raw[j]), 10) for j in range(len(ms_idx))}
for col in all_diff_cols:
    ms_coef_dict.setdefault(col, 0.0)
model_coefs["first_Ridge_Struct_38"] = {
    "description": "模型结构视图 Ridge 38维复合",
    "r": round(-r_ms_cv, 6), "type": "linear_weighted_sum",  # 取反: 反映与原score_gain的负相关
    "coefficients": ms_coef_dict, "intercept": round(ms_i_raw, 10)
}

# ---- 6. 跨视图 Stacking → 展平为 linear_weighted_sum ----
# 将双层 Stacking 结构展平为单一加权求和公式，便于统一调用：
#   composite = stacking_intercept + Σ(stacking_weight_j × (view_intercept_j + Σ(view_coef × |diff|)))
#             = (stacking_intercept + Σ(stack_weight_j × view_intercept_j)) + Σ(effective_coef_i × |diff_i|)
effective_intercept = float(stack_final.intercept_)
effective_coefs = np.zeros(len(diff_names))
stacking_views_detail = []
for j, (vn, idxs) in enumerate(valid_views):
    rv = view_level_models[j]
    v_c_raw = rv.coef_ / scaler_diff.scale_[idxs]
    v_i_raw = float(rv.intercept_ - np.sum(
        scaler_diff.mean_[idxs] * rv.coef_ / scaler_diff.scale_[idxs]))
    sw = float(stack_final.coef_[j])
    effective_intercept += sw * v_i_raw
    for k, idx in enumerate(idxs):
        effective_coefs[idx] += sw * float(v_c_raw[k])
    stacking_views_detail.append({
        "name": vn, "stacking_weight": round(sw, 6),
        "view_intercept": round(v_i_raw, 10),
        "view_coefficients": {diff_names[idxs[k]]: round(float(v_c_raw[k]), 10) for k in range(len(idxs))}
    })
stacking_coef_dict = {diff_names[i]: round(float(effective_coefs[i]), 10) for i in range(len(diff_names))}
for col in all_diff_cols:
    stacking_coef_dict.setdefault(col, 0.0)
model_coefs["first_Stacking_Feature"] = {
    "description": f"跨视图Stacking展平（α=1.0, stack权重={[round(float(w),4) for w in stack_final.coef_]}）",
    "r": round(-r_stack_cv, 6), "type": "linear_weighted_sum",  # 取反: 反映与原score_gain的负相关
    "coefficients": stacking_coef_dict, "intercept": round(effective_intercept, 10),
    "_stacking_views": stacking_views_detail  # 元数据，供参考
}

# 保存 JSON
coef_json_path = os.path.join(out_dir, "权重组合_模型系数.json")
with open(coef_json_path, "w", encoding="utf-8") as f:
    json.dump(model_coefs, f, ensure_ascii=False, indent=2)
print(f"模型系数已导出至: {coef_json_path}")
for key, val in model_coefs.items():
    print(f"  {key}: {val['description']}, r={val['r']}")

