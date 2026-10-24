from random import sample
import os
import sys
import pandas as pd
import numpy as np
import warnings
import time
from tqdm import tqdm
from scipy.stats import skew, kurtosis, entropy, pearsonr, spearmanr
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression, Lasso, SGDClassifier, SGDRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform, cdist
from sklearn.neighbors import NearestNeighbors
from scipy.special import entr
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer

# 抑制警告
warnings.filterwarnings("ignore")

try:
    from pymfe.mfe import MFE
    PYMFE_AVAILABLE = True
except ImportError:
    PYMFE_AVAILABLE = False
    print("警告: 未安装 pymfe。部分复杂特征可能无法计算。")

# ===================================================================
# CASH 元特征完整说明 (共 168 显式特征)
# ===================================================================
#
# 1. 简单特征 Simple (21 维) —— 数据集基本规模与形态
#    task_type             任务类型 (0=回归, 1=分类)
#    nr_inst               样本数 N
#    log_nr_inst           log(N)
#    nr_attr               属性数(特征数) P
#    log_nr_attr           log(P)
#    nr_num                数值型属性个数
#    ratio_num             数值型属性占比
#    nr_cat                类别型属性个数
#    ratio_cat             类别型属性占比
#    nr_bin                二值型属性个数 (nunique==2)
#    ratio_bin             二值型属性占比
#    attr_to_inst          P/N (属性实例比)
#    inst_to_attr          N/P (实例属性比)
#    nr_missing            缺失值总数
#    ratio_missing         缺失值总体占比
#    nr_inst_missing       含缺失值的样本数
#    ratio_inst_missing    含缺失值样本占比
#    nr_attr_missing       含缺失值的属性数
#    ratio_attr_missing    含缺失值属性占比
#    cardinality_max       类别属性最大基数 (类别数最大值)
#    cardinality_mean      类别属性平均基数
#
# 2. 统计特征 Statistical (50 维) —— 分布形状与相关性
#    skewness_{mean,sd,min,max,median,range,kurtosis}    偏度聚合 (7)
#    kurtosis_{mean,sd,min,max,median,range,kurtosis}    峰度聚合 (7)
#    mean_{mean,sd,min,max,median,range,kurtosis}        均值聚合 (7)
#    sd_{mean,sd,min,max,median,range,kurtosis}          标准差聚合 (7)
#    var_{mean,sd,min,max,median,range,kurtosis}         方差聚合 (7)
#    cor_{mean,sd,min,max,median,range}                  特征间相关系数聚合 (6)
#    cov_{mean,sd,min,max,median,range}                  特征间协方差聚合 (6)
#    sparsity_mean         稀疏度均值 (零值占比的均值)
#    sparsity_sd           稀疏度标准差
#    var_ratio_max_min     特征方差最大值/最小值之比 (尺度异构性)
#
# 3. 信息论特征 InfoTheory (23 维) —— 不确定性与信息量
#    attr_ent_{mean,sd,min,max,median,range}   属性熵聚合 (6)
#    mut_inf_{mean,sd,min,max,median,range}    互信息聚合 (6)
#    joint_ent_{mean,sd,min,max,median,range}  联合熵聚合 (6)
#    target_ent            目标变量熵
#    eq_num_attr           等频离散化后的有效属性数
#    ns_ratio              噪声信号比
#    cor_strength_mean     相关强度均值
#    cor_strength_sd       相关强度标准差
#
# 4. 简单模型特征 Landmarking (38 维) —— 算法偏置编码
#    【探针模型 × 3 指标】11 models × 3 metrics = 33 维
#    p1: 分类=Accuracy / 回归=R²
#    p2: 分类=Kappa   / 回归=RMSE
#    p3: 分类=F1(加权)/ 回归=MAE
#    best_node_{p1,p2,p3}        多数类/均值基线
#    elite_nn_{p1,p2,p3}         最优单特征 1NN
#    one_nn_{p1,p2,p3}           全特征 1NN
#    linear_discr_{p1,p2,p3}     线性模型 (LDA / LinearRegression)
#    naive_bayes_{p1,p2,p3}      朴素独立假设 (GaussianNB / Lasso)
#    decision_tree_{p1,p2,p3}    全生长决策树
#    random_node_{p1,p2,p3}      随机基准 (分层/中位数)
#    knn_3_{p1,p2,p3}            3-NN (局部结构敏感)
#    knn_11_{p1,p2,p3}           11-NN (全局平滑敏感)
#    histgb_{p1,p2,p3}           直方图梯度提升 (Boosting 友好度)
#    fast_svm_{p1,p2,p3}         线性SVM/SGD (max-margin 视角)
#    【Gap 特征 —— 模型间性能差, 反映偏置方向】5 维
#    linear_vs_tree_gap   线性-树差: +→线性可分, -→非线性交互
#    elite_vs_full_gap    单特征-全特征差: +→少数特征主导
#    best_node_vs_dt_gap  基线-树差: 大→复杂模型必要性强
#    k1_vs_k11_gap        1NN-11NN差: +→局部噪声大→需正则化
#    model_perf_std       模型间性能离散度: 大→算法选择敏感
#
# 5. 模型结构特征 ModelStructure (20 维) —— 决策树几何形态
#    tree_depth_{mean,sd,min,max}     树深度 (4)
#    tree_width_{mean,sd,min,max}     树宽度 (4)
#    tree_shape_{mean,sd,min,max}     树形状 (depth/width) (4)
#    leaves_{mean,sd,min,max}         叶子节点数 (4)
#    nodes_{mean,sd,min,max}          总节点数 (4)
#
# 6. 数据复杂度 Complexity (16 维) —— 可分性与平滑度
#    分类任务 (Ho & Basu 框架):
#      complexity_1~2   F1: 特征区分度 (mean/sd)
#      complexity_3~4   F2: 最大化分离度 (mean/sd)
#      complexity_5~6   F3: 判别效率 (mean/sd)
#      complexity_7~8   L1: 线性可分性 (mean/sd)
#      complexity_9~10  N1: 最近邻一致性 (mean/sd)
#      complexity_11~12 N2: 最近邻分离比 (mean/sd)
#      complexity_13~14 N3: 边界点比例 (mean/sd)
#      complexity_15    T1: 树深度
#      complexity_16    C2: 不平衡比 (多数类/少数类)
#    回归任务 (目标平滑度):
#      complexity_1~2   loc_var_ratio 局部方差比 (mean/sd)
#      complexity_3~4   y_grad        目标梯度 (mean/sd)
#      complexity_5~6   knn           KNN平滑度 (mean/sd)
#      complexity_7     bimodal       双峰性
#      complexity_8     kl_norm       与正态分布KL散度
#      complexity_9     diff_ent      微分熵
#      complexity_10    sp_pe_diff    Spearman-Pearson差异
#      complexity_11    dist_corr     距离相关
#      complexity_12    mic_est       最大信息系数
#      complexity_13    intr_dim      内在维度
#      complexity_14    hole_size     空洞大小 (几何覆盖)
#      complexity_15    uniform       均匀性
#      complexity_16    保留位 (回归无C2, 默认0)
#
# [已注释] 隐式特征 Implicit (64 维) —— Dataset2Vec 深度嵌入
#  implicit_1 ~ implicit_64   Dataset2Vec 64维向量（当前已禁用）
# ===================================================================

class MetaFeatureExtractor:
    """
    CASH 知识库元特征提取器 (168 显式特征，隐式特征已禁用)

    分组统计:
      1. Simple           21
      2. Statistical      50
      3. InfoTheory       23
      4. Landmarking      38
      5. ModelStructure   20
      6. Complexity       16
      ─────────────────────────
      总计               168
    """

    def __init__(self, enable_implicit=False, n_jobs=None):
        """
        Args:
            enable_implicit: 是否启用 Dataset2Vec 隐式特征（当前已禁用）。
            n_jobs: 并行度。None 表示沿用 sklearn 默认（单线程）；CASH-CRS
                在线抽取时传入与其他方法相同的线程预算（CASH_MODEL_THREADS），
                保证六种方法使用同一口径。只影响 KNN / 最近邻这类显式支持
                n_jobs 的估计器，不改变任何数值结果。
        """
        self.pymfe_available = PYMFE_AVAILABLE
        self.n_jobs = n_jobs
        self.fixed_features = self._define_feature_schema()

        # 隐式特征 (Dataset2Vec) 已禁用
        self.enable_implicit = enable_implicit
        self.d2v_extractor = None
        # if self.enable_implicit:
        #     current_dir = os.path.dirname(os.path.abspath(__file__))
        #     d2v_root = os.path.join(current_dir, "Dataset2Vec")
        #     if d2v_root not in sys.path:
        #         sys.path.append(d2v_root)
        #     from extract_metafeatures import Dataset2VecExtractor
        #     checkpoint_dir = os.path.join(d2v_root, "checkpoints", ...)
        #     self.d2v_extractor = Dataset2VecExtractor(checkpoint_dir=checkpoint_dir, rootdir=d2v_root)

    def _define_feature_schema(self):
        """定义所有 232 个特征的名称列表 (168 显式 + 64 隐式)"""
        features = []
        
        #### 1. 简单特征 (19)
        features.extend(['task_type', 'nr_inst', 'log_nr_inst', 'nr_attr', 'log_nr_attr'])
        features.extend(['nr_num', 'ratio_num', 'nr_cat', 'ratio_cat', 'nr_bin', 'ratio_bin'])
        features.extend(['attr_to_inst', 'inst_to_attr'])
        features.extend(['nr_missing', 'ratio_missing', 'nr_inst_missing', 'ratio_inst_missing', 'nr_attr_missing', 'ratio_attr_missing'])
        # 类别基数特征 (2)
        features.extend(['cardinality_max', 'cardinality_mean'])

        #### 2. 统计特征 (50)
        stats = ['mean', 'sd', 'min', 'max', 'median', 'range', 'kurtosis']
        for base in ['skewness', 'kurtosis', 'mean', 'sd', 'var']:
            features.extend([f'{base}_{s}' for s in stats])
        # 相关性 (12) - 分为 cor (相关性) 和 cov (协方差)
        features.extend([f'cor_{s}' for s in ['mean', 'sd', 'min', 'max', 'median', 'range']])
        features.extend([f'cov_{s}' for s in ['mean', 'sd', 'min', 'max', 'median', 'range']])
        # 稀疏性 (2)
        features.extend(['sparsity_mean', 'sparsity_sd'])
        # 尺度异构性 (1)
        features.extend(['var_ratio_max_min'])

        #### 3. 信息论特征 (23)
        features.extend([f'attr_ent_{s}' for s in ['mean', 'sd', 'min', 'max', 'median', 'range']])
        features.extend([f'mut_inf_{s}' for s in ['mean', 'sd', 'min', 'max', 'median', 'range']])
        features.extend([f'joint_ent_{s}' for s in ['mean', 'sd', 'min', 'max', 'median', 'range']])
        features.extend(['target_ent', 'eq_num_attr', 'ns_ratio', 'cor_strength_mean', 'cor_strength_sd'])
        
        #### 4. 简单模型特征 (38)
        # 分类: acc, kappa, f1; 回归: r2, rmse, mae
        models = ['best_node', 'elite_nn', 'one_nn', 'linear_discr', 'naive_bayes', 'decision_tree', 'random_node',
                  'knn_3', 'knn_11', 'histgb', 'fast_svm']
        for m in models:
            features.extend([f'{m}_p1', f'{m}_p2', f'{m}_p3']) # p1, p2, p3 为指标 1, 2, 3 的占位符
        # 模型性能差特征 (5) — 编码算法偏置方向
        features.extend(['linear_vs_tree_gap', 'elite_vs_full_gap', 'best_node_vs_dt_gap', 'model_perf_std', 'k1_vs_k11_gap'])
            
        #### 5. 模型结构特征 (20)
        features.extend([f'tree_depth_{s}' for s in ['mean', 'sd', 'min', 'max']])
        features.extend([f'tree_width_{s}' for s in ['mean', 'sd', 'min', 'max']])
        # tree_shape 统计数据与宽度相同
        features.extend([f'tree_shape_{s}' for s in ['mean', 'sd', 'min', 'max']]) 
        features.extend([f'leaves_{s}' for s in ['mean', 'sd', 'min', 'max']])
        features.extend([f'nodes_{s}' for s in ['mean', 'sd', 'min', 'max']])
        
        #### 6. 数据复杂度 (16)
        # 注意: 复杂度特征依赖于任务类型 (Classification vs Regression)。
        # 为了保持 Schema 固定 (168个特征)，我们使用 complexity_1 到 complexity_16 作为占位符。
        #
        # Classification Mapping (Based on Ho & Basu):
        # 1-6: F1 (mean/sd), F2 (mean/sd), F3 (mean/sd)
        # 7-8: L1 (mean/sd)
        # 9-14: N1 (mean/sd), N2 (mean/sd), N3 (mean/sd)
        # 15: T1 (mean)
        # 16: C2 (mean) — 不平衡比
        #
        # Regression Mapping (Based on CASHT knowledge base):
        # 目标平滑度 (6):
        # 1-2. loc_var_ratio (mean, sd)
        # 3-4. y_grad (mean, sd)
        # 5-6. knn (mean, sd)
        # 分布复杂性 (3):
        # 7. bimodal
        # 8. kl_norm
        # 9. diff_ent
        # 非线性依赖 (3):
        # 10. sp_pe_diff
        # 11. dist_corr
        # 12. mic_est
        # 几何覆盖度 (3):
        # 13. intr_dim
        # 14. hole_size
        # 15. uniform
        # 16: (保留, 回归无C2概念, 默认填0)

        for i in range(1, 17):
            features.append(f'complexity_{i}')

        #### 7. 隐式特征 (64) —— 已禁用
        # Dataset2Vec 提取的 64 维特征向量（当前已注释，不再使用）
        # for i in range(1, 65):
        #     features.append(f'implicit_{i}')
            
        return features

    def _extract_simple(self, X, y, task_type):
        """提取简单特征 (21个)"""
        start = time.time()
        # print("  正在提取: 简单特征 (Simple)...", end="", flush=True)
        feats = {}
        
        N, P = X.shape
        feats['task_type'] = task_type # 任务类型 0/1 回归/分类
        feats['nr_inst'] = N
        feats['log_nr_inst'] = np.log(N) if N > 0 else 0
        feats['nr_attr'] = P
        feats['log_nr_attr'] = np.log(P) if P > 0 else 0
        
        # 数值型/类别型/二值型
        # 使用传入的 is_Category (self.current_cat_mask)
        nr_bin = 0
        nr_cat = 0
        nr_num = 0
        cat_cardinalities = []

        # 获取所有列
        cols = X.columns.tolist()

        # 遍历列并统计
        for i, col in enumerate(cols):
            is_cat = self.current_cat_mask[i]
            u = X[col].nunique()

            if u == 2:  # 二值型
                nr_bin += 1
            if is_cat:  # 类别型
                nr_cat += 1
                cat_cardinalities.append(u)
            else:  # 数值型
                nr_num += 1

        # 更新特征
        feats['nr_bin'] = nr_bin
        feats['ratio_bin'] = nr_bin / P if P > 0 else 0

        feats['nr_num'] = nr_num
        feats['ratio_num'] = nr_num / P if P > 0 else 0

        feats['nr_cat'] = nr_cat
        feats['ratio_cat'] = nr_cat / P if P > 0 else 0

        # 类别基数特征 (仅在存在类别特征时有意义)
        feats['cardinality_max'] = max(cat_cardinalities) if cat_cardinalities else 0
        feats['cardinality_mean'] = np.mean(cat_cardinalities) if cat_cardinalities else 0

        feats['attr_to_inst'] = P / N if N > 0 else 0
        feats['inst_to_attr'] = N / P if P > 0 else 0
        
        # 缺失值
        isnull_mask = X.isnull()
        nr_missing = int(isnull_mask.sum().sum())
        feats['nr_missing'] = nr_missing # 缺失值总数
        feats['ratio_missing'] = nr_missing / (N * P) if (N * P) > 0 else 0
        
        nr_inst_missing = int(isnull_mask.any(axis=1).sum())
        feats['nr_inst_missing'] = nr_inst_missing # 缺失值行数
        feats['ratio_inst_missing'] = nr_inst_missing / N if N > 0 else 0
        
        nr_attr_missing = int(isnull_mask.any(axis=0).sum())
        feats['nr_attr_missing'] = nr_attr_missing # 缺失值特征数
        feats['ratio_attr_missing'] = nr_attr_missing / P if P > 0 else 0
        
        duration = time.time() - start
        return feats, duration

    def _get_stats(self, values):
        """获取均值、标准差、最小值、最大值、中位数、极差、峰度的辅助函数"""
        if len(values) == 0:
            return [0]*7
        
        # 尝试转换为 float，如果包含字符串则处理异常
        try:
            values = np.array(values, dtype=float)
        except:
            # 如果包含字符串，返回 0
            return [0]*7

        return [
            np.nanmean(values),
            np.nanstd(values),
            np.nanmin(values),
            np.nanmax(values),
            np.nanmedian(values),
            np.nanmax(values) - np.nanmin(values),
            kurtosis(values, nan_policy='omit')
        ]

    def _extract_statistical(self, X, y):
        """提取统计特征 (49个)"""
        start = time.time()
        # print("  正在提取: 统计特征 (Statistical)...", end="", flush=True)
        feats = {}
        
        # 预先计算每列的统计数据
        skew_vals = []
        kurt_vals = []
        mean_vals = []
        sd_vals = []
        var_vals = []
        
        for col in X.columns:
            v = X[col].values
            # 使用样本统计量 (ddof=1)
            skew_vals.append(skew(v, bias=False)) # 样本偏度
            kurt_vals.append(kurtosis(v, bias=False)) # 样本峰度
            mean_vals.append(np.mean(v)) # 均值
            sd_vals.append(np.std(v, ddof=1)) # 样本标准差
            var_vals.append(np.var(v, ddof=1)) # 样本方差
            
        # 聚合
        for name, vals in zip(['skewness', 'kurtosis', 'mean', 'sd', 'var'], 
                              [skew_vals, kurt_vals, mean_vals, sd_vals, var_vals]):
            stats = self._get_stats(vals)
            for s_name, s_val in zip(['mean', 'sd', 'min', 'max', 'median', 'range', 'kurtosis'], stats):
                feats[f'{name}_{s_name}'] = s_val
                
        # 相关性 & 协方差
        if X.shape[1] > 1:
            # 如果特征数非常大，随机采样部分特征计算相关性和协方差，避免 O(D^2) 耗时过长
            MAX_CORR_FEATS = 300
            if X.shape[1] > MAX_CORR_FEATS:
                np.random.seed(42)
                sampled_cols = np.random.choice(X.columns, MAX_CORR_FEATS, replace=False)
                X_corr = X[sampled_cols]
            else:
                X_corr = X

            # 相关性
            corr_matrix = X_corr.corr().values
            # 仅获取上三角，排除对角线
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
            cor_vals = corr_matrix[mask]
            
            # 协方差
            cov_matrix = np.cov(X_corr.T)
            # 如果是 1 个特征，协方差返回标量，由形状检查处理
            if len(cov_matrix.shape) < 2:
                cov_vals = [cov_matrix.item()]
            else:
                cov_vals = cov_matrix[mask]
        else:
            cor_vals = [0]
            cov_vals = [0]

        cor_stats = self._get_stats(cor_vals)[:6] # 仅前 6 个 不需要峰度值
        cov_stats = self._get_stats(cov_vals)[:6] # 仅前 6 个 不需要峰度值
        
        for i, s in enumerate(['mean', 'sd', 'min', 'max', 'median', 'range']):
            feats[f'cor_{s}'] = cor_stats[i]
            feats[f'cov_{s}'] = cov_stats[i]
            
        # 稀疏性
        # 数据中零或空值的比例 (数值稀疏度)
        sparsity_vals = [((X[col] == 0) | X[col].isnull()).mean() for col in X.columns]
        feats['sparsity_mean'] = np.mean(sparsity_vals)
        feats['sparsity_sd'] = np.std(sparsity_vals, ddof=1)

        # 尺度异构性: 各特征方差的最大/最小比值
        # 值接近1 → 所有特征尺度相近 → LR/SVM可直接用
        # 值极大 → 尺度差异大 → 树模型有优势 / 需先标准化
        if var_vals:
            v_min = min(var_vals)
            v_max = max(var_vals)
            feats['var_ratio_max_min'] = (v_max / v_min) if v_min > 1e-12 else (v_max / 1e-12 if v_max > 1e-12 else 1.0)
        else:
            feats['var_ratio_max_min'] = 1.0

        duration = time.time() - start
        return feats, duration

    def _reduce_high_dimensional_data(self, X):
        """
        全局特征降维清洗管线 (当列数过大时触发)
        目的: 防止超高维数据导致 Landmarking, Complexity 等耗时过长。
        """
        TRIGGER_FEATURE_COUNT = 300
        MAX_FEATURES_FOR_META = 300
        
        X_filled = X.copy()
        current_cat_mask = list(self.current_cat_mask)
        
        if X_filled.shape[1] <= TRIGGER_FEATURE_COUNT:
            return X_filled, current_cat_mask

        # print(f"    [Global] 触发特征全局降维，原始列数: {X_filled.shape[1]}", end="")
        
        cols_to_keep = list(X_filled.columns)
        
        # 1. 高缺失列过滤 (>80%)
        missing_ratios = X_filled.isnull().mean()
        cols_to_keep = [c for c in cols_to_keep if missing_ratios[c] <= 0.80]
        
        # 2. 常量/近常量过滤 (最高频次>99% 或 方差<1e-5)
        import pandas as pd
        valid_cols_after_const = []
        for c in cols_to_keep:
            # 频次检查
            mode_freq = X_filled[c].value_counts(normalize=True).max()
            if pd.isna(mode_freq) or mode_freq > 0.99:
                continue
            # 数值型方差检查
            idx = list(X_filled.columns).index(c)
            if not current_cat_mask[idx]:
                try:
                    if np.nanvar(X_filled[c].values) < 1e-5:
                        continue
                except:
                    pass
            valid_cols_after_const.append(c)
        cols_to_keep = valid_cols_after_const
        
        # 3. 重复/近重复列去重
        if len(cols_to_keep) > 0:
            temp_df = X_filled[cols_to_keep].T.drop_duplicates().T
            cols_to_keep = list(temp_df.columns)
            
        # 4. 强线性依赖消除 (数值列，|ρ| > 0.98)
        num_cols = [c for c in cols_to_keep if not current_cat_mask[list(X_filled.columns).index(c)]]
        if 1 < len(num_cols) <= 500:
            corr_matrix = X_filled[num_cols].corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper.columns if any(upper[column] > 0.98)]
            cols_to_keep = [c for c in cols_to_keep if c not in to_drop]
        
        # 更新当前数据与掩码
        keep_indices = [list(X_filled.columns).index(c) for c in cols_to_keep]
        X_filled = X_filled[cols_to_keep]
        current_cat_mask = [current_cat_mask[i] for i in keep_indices]
        
        # 5. Cardinality 限制 (合并稀有类别)
        MAX_CARDINALITY = 50
        for i, col in enumerate(X_filled.columns):
            if current_cat_mask[i]:
                if X_filled[col].nunique() > MAX_CARDINALITY:
                    top_cats = X_filled[col].value_counts().nlargest(MAX_CARDINALITY - 1).index
                    X_filled[col] = X_filled[col].apply(lambda x: x if x in top_cats else 'Other_Rare')
                    
        # 6. 最终列数硬截断
        if X_filled.shape[1] > MAX_FEATURES_FOR_META:
            np.random.seed(42)
            sampled_indices = sorted(np.random.choice(X_filled.shape[1], MAX_FEATURES_FOR_META, replace=False))
            X_filled = X_filled.iloc[:, sampled_indices]
            current_cat_mask = [current_cat_mask[i] for i in sampled_indices]
            
        # print(f" -> 降维后列数: {X_filled.shape[1]}\n", end="")
        return X_filled, current_cat_mask

    def _extract_info_theory(self, X, y, task_type):
        """提取信息论特征 (23个)"""
        start = time.time()
        # print("  正在提取: 信息论特征 (Info-Theory)...", end="", flush=True)
        feats = {}
        
        # 预先生成一组默认的 0.0 字典，用于兜底返回
        default_feats = {}
        for base in ['attr_ent', 'mut_inf', 'joint_ent']:
            for s in ['mean', 'sd', 'min', 'max', 'median', 'range']:
                default_feats[f"{base}_{s}"] = 0.0
        default_feats.update({'target_ent': 0.0, 'eq_num_attr': 0.0, 'ns_ratio': 0.0, 'cor_strength_mean': 0.0, 'cor_strength_sd': 0.0})

        if not self.pymfe_available:
            duration = time.time() - start
            return default_feats, duration

        try:
            X_filled = X.copy()
            current_cat_mask = list(self.current_cat_mask)
            
            # 准备数据 (缺失值填充)
            for col in X_filled.columns:
                if X_filled[col].dtype.kind in 'bifc': # numeric
                    X_filled[col] = X_filled[col].fillna(X_filled[col].mean())
                else:
                    # 对于类别型，填充众数
                    mode_val = X_filled[col].mode()
                    fill_val = mode_val[0] if not mode_val.empty else 'missing'
                    X_filled[col] = X_filled[col].fillna(fill_val)

            X_val = X_filled.values
            y_val = y.values if hasattr(y, 'values') else y
            
            # 识别分类特征索引
            cat_cols = [i for i, is_cat in enumerate(current_cat_mask) if is_cat]
            
            # 使用 PyMFE 计算
            mfe = MFE(groups=["info-theory"], summary=["mean", "sd", "min", "max", "median", "range"])
            
            # 显式传递 cat_cols 以正确处理分类/数值特征
            mfe.fit(X_val, y_val, cat_cols=cat_cols)
            ft_names, ft_values = mfe.extract()
            
            res = dict(zip(ft_names, ft_values))
            
            # 映射到我们的 schema
            for base in ['attr_ent', 'mut_inf', 'joint_ent']:
                for s in ['mean', 'sd', 'min', 'max', 'median', 'range']:
                    # pymfe 名称: 例如 attr_ent.mean
                    key = f"{base}.{s}"
                    target_key = f"{base}_{s}"
                    feats[target_key] = res.get(key, 0.0)
            
            # target_ent 处理
            if task_type == 0:
                # 回归任务：目标值离散化后的熵
                # 使用 Freedman-Diaconis 规则确定箱数
                try:
                    hist, _ = np.histogram(y_val, bins='fd')
                    # 计算概率分布
                    prob = hist / np.sum(hist)
                    # 计算熵 (base e)
                    feats['target_ent'] = entropy(prob)
                except:
                    feats['target_ent'] = 0.0
            else:
                # 分类任务：直接使用 pymfe 的结果 (香农熵)
                feats['target_ent'] = res.get('target_ent', 0.0)

            feats['eq_num_attr'] = res.get('eq_num_attr', 0.0)
            feats['ns_ratio'] = res.get('ns_ratio', 0.0)
            
            # --- cor_strength: 特征间的相关强度 ---
            cor_strength_vals = []
            
            try:
                # 1. 降采样 (限制计算量 O(N^2))
                N_limit = 200
                if X_val.shape[0] > N_limit:
                    indices = np.random.choice(X_val.shape[0], N_limit, replace=False)
                    X_sub = X_val[indices]
                else:
                    X_sub = X_val
                    
                N_sub, P_sub = X_sub.shape
                
                if P_sub > 1:
                    centered_dists = []
                    dvars = []
                    
                    for i in range(P_sub):
                        feat = X_sub[:, i]
                        is_cat = current_cat_mask[i]
                        
                        if is_cat:
                            D = squareform(pdist(feat[:, None], metric='hamming'))
                        else:
                            try:
                                feat_num = feat.astype(float)
                                D = squareform(pdist(feat_num[:, None], metric='euclidean'))
                            except:
                                D = squareform(pdist(feat[:, None], metric='hamming'))
                                
                        row_mean = D.mean(axis=1, keepdims=True)
                        col_mean = D.mean(axis=0, keepdims=True)
                        grand_mean = D.mean()
                        
                        D_cen = D - row_mean - col_mean + grand_mean
                        
                        dvar2 = np.mean(D_cen * D_cen)
                        dvar = np.sqrt(dvar2)
                        
                        centered_dists.append(D_cen)
                        dvars.append(dvar)
                    
                    for i in range(P_sub):
                        if dvars[i] < 1e-9:
                            continue
                        for j in range(i + 1, P_sub):
                            if dvars[j] < 1e-9:
                                continue
                            dcov2 = np.mean(centered_dists[i] * centered_dists[j])
                            if dcov2 < 0: dcov2 = 0
                            dcor = np.sqrt(dcov2) / np.sqrt(dvars[i] * dvars[j])
                            cor_strength_vals.append(dcor)
            
            except Exception as e:
                print(f"    - Correlation Strength extraction failed: {e}")
                pass
            
            if cor_strength_vals:
                feats['cor_strength_mean'] = np.mean(cor_strength_vals)
                feats['cor_strength_sd'] = np.std(cor_strength_vals)
            else:
                feats['cor_strength_mean'] = 0.0
                feats['cor_strength_sd'] = 0.0
            
        except Exception as e:
            print(f"    - Info Theory extraction failed (Recursion or other error): {e}")
            import traceback
            traceback.print_exc()
            # 发生致命错误时，使用默认的 0.0 字典兜底，防止返回 None
            feats = default_feats
             
        # 统一检查 NaN 并替换为 0 (仅针对 Info-Theory 特征)
        for k, v in feats.items():
            if v is None:
                feats[k] = 0.0
                continue
            try:
                val_float = float(v)
                if np.isnan(val_float) or np.isinf(val_float):
                    feats[k] = 0.0
                else:
                    feats[k] = val_float
            except:
                feats[k] = 0.0

        # 如果 feats 中缺失了某些固定键（防患于未然），用 0.0 补齐
        for k in default_feats.keys():
            if k not in feats:
                feats[k] = 0.0

        duration = time.time() - start
        return feats, duration

    def _extract_landmarking(self, X, y, task_type):
        """提取简单模型特征 (38个)"""
        start = time.time()
        # print("  正在提取: 简单模型特征 (Landmarking)...", end="", flush=True)
        feats = {}
        
        # 准备 70/30 分割
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            # 处理缺失值 (Landmarking 专用，不影响原始数据)
            from sklearn.impute import SimpleImputer
            # 使用均值填充 (对于 Landmarking 足够)
            imputer = SimpleImputer(strategy='mean')
            X_train = imputer.fit_transform(X_train)
            X_test = imputer.transform(X_test)

            # 处理目标变量缺失值
            if hasattr(y_train, 'isnull') and y_train.isnull().any():
                 # 简单填充
                 y_train = y_train.fillna(method='ffill').fillna(method='bfill')
                 y_test = y_test.fillna(method='ffill').fillna(method='bfill')
            
            # 为线性模型/KNN 进行缩放
            scaler = StandardScaler()
            # 确保转换为 numpy array 以避免 DataFrame/Series 索引问题
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
        except:
            # 如果数据集太小或缩放失败 (例如包含 categorical 字符串)
            # 尝试获取 values，如果是 DataFrame/Series
            if hasattr(X, 'values'):
                X_train, X_test = X.values, X.values
            else:
                X_train, X_test = X, X
                
            if hasattr(y, 'values'):
                y_train, y_test = y.values, y.values
            else:
                y_train, y_test = y, y

        # --- 健壮性修复：如果是分类任务，强制将目标变量转换为整数类型 ---
        # 避免遇到类似 array([0.5, 1.0, 2.0]) 导致分类器抛出 'Unknown label type: continuous' 错误
        if task_type == 1:
            try:
                y_train = y_train.astype(int)
                y_test = y_test.astype(int)
            except Exception:
                # 如果转 int 失败（比如遇到无法解析的字符串，虽然上游已尽量清洗），使用 LabelEncoder 强制兜底
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y_train = le.fit_transform(y_train)
                y_test = le.transform(y_test)

        # Elite NN 逻辑: 寻找最具信息量的单个特征 (Elite 1NN)
        best_feat_idx = 0
        try:
            best_score = -float('inf')
            
            # 确保使用 numpy array 进行索引操作
            if hasattr(y_train, 'values'):
                y_train_np = y_train.values
            else:
                y_train_np = y_train

            n_feats = X_train.shape[1]
            search_indices = range(n_feats)
            
            # 如果样本量大，固定一份采样索引用于所有特征评估，避免循环内反复采样
            use_sample = False
            if len(X_train) >= 5000:
                use_sample = True
                sample_indices = np.random.choice(len(X_train), 5000, replace=False)
                y_train_sample = y_train_np[sample_indices]
            
            for i in search_indices:
                if use_sample:
                    X_feat = X_train[sample_indices][:, [i]] # Numpy indexing
                    y_curr = y_train_sample
                else:
                    X_feat = X_train[:, [i]]
                    y_curr = y_train_np
                
                # 确保 y_curr 类型正确 (sklearn 需要)
                if task_type:
                    model = KNeighborsClassifier(n_neighbors=1, n_jobs=self.n_jobs)
                    model.fit(X_feat, y_curr)
                    score = model.score(X_feat, y_curr)
                else:
                    model = KNeighborsRegressor(n_neighbors=1, n_jobs=self.n_jobs)
                    model.fit(X_feat, y_curr)
                    score = model.score(X_feat, y_curr)
                
                if score > best_score:
                    best_score = score
                    best_feat_idx = i
        except Exception as e:
            print(f"Elite feature selection failed: {e}")
            best_feat_idx = 0

        # 定义模型
        models = {}
        if task_type:
            models['best_node'] = DummyClassifier(strategy='most_frequent')
            models['elite_nn'] = KNeighborsClassifier(n_neighbors=1, n_jobs=self.n_jobs)
            models['one_nn'] =   KNeighborsClassifier(n_neighbors=1, n_jobs=self.n_jobs)
            models['linear_discr'] = LinearDiscriminantAnalysis()
            models['naive_bayes'] = GaussianNB()
            # 新增: 多尺度KNN (反映局部平滑度)
            models['knn_3'] = KNeighborsClassifier(n_neighbors=3, n_jobs=self.n_jobs)
            models['knn_11'] = KNeighborsClassifier(n_neighbors=11, n_jobs=self.n_jobs)
            # 新增: 快速直方图梯度提升 (反映Boosting友好度)
            models['histgb'] = HistGradientBoostingClassifier(random_state=42, max_iter=50, max_depth=3)
            # 新增: 快速线性SVM (与LDA互补, max-margin视角)
            models['fast_svm'] = SGDClassifier(loss='hinge', max_iter=100, random_state=42, tol=1e-3)
            models['decision_tree'] = DecisionTreeClassifier(random_state=42)
            models['random_node'] = DummyClassifier(strategy='stratified', random_state=42)
        else:
            models['best_node'] = DummyRegressor(strategy='mean')
            models['elite_nn'] = KNeighborsRegressor(n_neighbors=1, n_jobs=self.n_jobs)
            models['one_nn'] =   KNeighborsRegressor(n_neighbors=1, n_jobs=self.n_jobs)
            models['linear_discr'] = LinearRegression()
            models['naive_bayes'] = Lasso() # 映射为 Lasso (稀疏/独立假设)
            # 新增: 多尺度KNN (反映局部平滑度)
            models['knn_3'] = KNeighborsRegressor(n_neighbors=3, n_jobs=self.n_jobs)
            models['knn_11'] = KNeighborsRegressor(n_neighbors=11, n_jobs=self.n_jobs)
            # 新增: 快速直方图梯度提升 (反映Boosting友好度)
            models['histgb'] = HistGradientBoostingRegressor(random_state=42, max_iter=50, max_depth=3)
            # 新增: 快速线性SVM (epsilon-insensitive, max-margin视角)
            models['fast_svm'] = SGDRegressor(loss='epsilon_insensitive', max_iter=100, random_state=42, tol=1e-3)
            models['decision_tree'] = DecisionTreeRegressor(random_state=42)
            models['random_node'] = DummyRegressor(strategy='quantile', quantile=0.5) # 中位数基准

            
        # Elite NN 逻辑: 减少到 1 个特征
        # 在循环中处理
        
        for name, model in models.items():
            metrics = [0, 0, 0]
            try:
                # 处理 elite_nn 的特征选择
                if name == 'elite_nn':
                    X_train_curr = X_train[:, [best_feat_idx]]
                    X_test_curr = X_test[:, [best_feat_idx]]
                else:
                    X_train_curr = X_train
                    X_test_curr = X_test
                    
                model.fit(X_train_curr, y_train)
                preds = model.predict(X_test_curr)
                
                if task_type:
                    metrics[0] = accuracy_score(y_test, preds)
                    metrics[1] = cohen_kappa_score(y_test, preds)
                    metrics[2] = f1_score(y_test, preds, average='weighted')
                else:
                    metrics[0] = r2_score(y_test, preds)
                    metrics[1] = np.sqrt(mean_squared_error(y_test, preds)) # RMSE
                    metrics[2] = mean_absolute_error(y_test, preds)
            except Exception as e:
                print(f"Error model {name}: {e}")
                pass
                
            feats[f'{name}_p1'] = metrics[0]
            feats[f'{name}_p2'] = metrics[1]
            feats[f'{name}_p3'] = metrics[2]

        # === Gap特征 (模型性能差, 反映数据集对算法的偏置方向) ===
        # 线性 vs 树模型: 正→数据近似线性; 负→数据有非线性交互
        feats['linear_vs_tree_gap'] = feats.get('linear_discr_p1', 0) - feats.get('decision_tree_p1', 0)
        # 单特征 vs 全特征: 正→少数特征主导; 负→多特征共同作用
        feats['elite_vs_full_gap'] = feats.get('elite_nn_p1', 0) - feats.get('one_nn_p1', 0)
        # 简单规则 vs 复杂树: 值大→数据刚性需求大→复杂模型必要
        feats['best_node_vs_dt_gap'] = feats.get('decision_tree_p1', 0) - feats.get('best_node_p1', 0)
        # k=1 vs k=11: 正→局部噪声大→需强正则化; 接近0→全局平滑
        feats['k1_vs_k11_gap'] = feats.get('one_nn_p1', 0) - feats.get('knn_11_p1', 0)
        # 模型间性能离散度: 大→算法选择敏感→调优收益大
        p1_vals = [feats.get(f'{n}_p1', 0) for n in models.keys()]
        feats['model_perf_std'] = float(np.std(p1_vals)) if p1_vals else 0.0

        duration = time.time() - start
        return feats, duration

    def _extract_model_structure(self, X, y, task_type):
        """提取模型结构特征 (20个)"""
        start = time.time()
        # print("  正在提取: 模型结构特征 (Model Structure)...", end="", flush=True)
        feats = {}
        
        # 初始化默认值
        structure_keys = [
            'tree_depth_mean', 'tree_depth_sd', 'tree_depth_min', 'tree_depth_max',
            'tree_width_mean', 'tree_width_sd', 'tree_width_min', 'tree_width_max',
            'tree_shape_mean', 'tree_shape_sd', 'tree_shape_min', 'tree_shape_max',
            'leaves_mean', 'leaves_sd', 'leaves_min', 'leaves_max',
            'nodes_mean', 'nodes_sd', 'nodes_min', 'nodes_max'
        ]
        for key in structure_keys:
            feats[key] = 0
            
        try:
            # 1. 数据准备 (局部处理，不影响原始数据)
            X_curr = X.copy()
            # 处理 Categorical (转为数值编码)
            for col in X_curr.columns:
                if X_curr[col].dtype == 'object' or X_curr[col].dtype.name == 'category':
                    X_curr[col] = pd.factorize(X_curr[col])[0]
            
            # 处理 NaN
            imputer = SimpleImputer(strategy='mean')
            X_curr = imputer.fit_transform(X_curr)
            y_curr = y.values if hasattr(y, 'values') else y
            
            # 2. 交叉验证构建多棵树 (使用 3-fold CV 替代原有的 10-fold，大幅加快特征提取速度)
            n_splits = 3
            if len(y_curr) < n_splits:
                n_splits = len(y_curr)
                
            if n_splits < 2:
                # 样本太少，只训练一棵树
                folds = [(np.arange(len(y_curr)), np.arange(len(y_curr)))]
            else:
                if task_type: # Classification
                    # 检查是否有足够的样本进行分层
                    min_class_samples = pd.Series(y_curr).value_counts().min()
                    if min_class_samples < n_splits:
                         kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                    else:
                         kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                else: # Regression
                    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                
                try:
                    folds = list(kf.split(X_curr, y_curr))
                except:
                    # 如果分层失败，回退到普通 KFold
                    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
                    folds = list(kf.split(X_curr, y_curr))

            # 收集统计量
            all_leaves_counts = []
            all_nodes_counts = []
            all_branch_depths = []
            all_level_widths = []
            
            for train_idx, _ in folds:
                X_train, y_train = X_curr[train_idx], y_curr[train_idx]
                
                if task_type:
                    dt = DecisionTreeClassifier(random_state=42)
                else:
                    dt = DecisionTreeRegressor(random_state=42)
                
                dt.fit(X_train, y_train)
                tree = dt.tree_
                
                # 收集整树指标
                all_leaves_counts.append(tree.n_leaves)
                all_nodes_counts.append(tree.node_count)
                
                # 遍历树获取分支深度和层宽
                # stack: (node_id, depth)
                stack = [(0, 0)]
                node_depths = np.zeros(tree.node_count, dtype=int)
                leaf_depths = []
                
                while stack:
                    node_id, depth = stack.pop()
                    node_depths[node_id] = depth
                    
                    is_leaf = (tree.children_left[node_id] == -1) and (tree.children_right[node_id] == -1)
                    if is_leaf:
                        leaf_depths.append(depth)
                    else:
                        if tree.children_left[node_id] != -1:
                            stack.append((tree.children_left[node_id], depth + 1))
                        if tree.children_right[node_id] != -1:
                            stack.append((tree.children_right[node_id], depth + 1))
                            
                all_branch_depths.extend(leaf_depths)
                
                # 计算层宽
                if len(node_depths) > 0:
                    counts = np.bincount(node_depths)
                    all_level_widths.extend(counts)
            
            # 3. 计算最终统计量
            # Tree Depth (Branch Depths Statistics)
            if all_branch_depths:
                stats = self._get_stats(all_branch_depths)
                feats['tree_depth_mean'] = stats[0]
                feats['tree_depth_sd'] = stats[1]
                feats['tree_depth_min'] = stats[2]
                feats['tree_depth_max'] = stats[3]
            
            # Leaves (Leaf Counts Statistics)
            if all_leaves_counts:
                stats = self._get_stats(all_leaves_counts)
                feats['leaves_mean'] = stats[0]
                feats['leaves_sd'] = stats[1]
                feats['leaves_min'] = stats[2]
                feats['leaves_max'] = stats[3]
                
            # Nodes (Node Counts Statistics)
            if all_nodes_counts:
                stats = self._get_stats(all_nodes_counts)
                feats['nodes_mean'] = stats[0]
                feats['nodes_sd'] = stats[1]
                feats['nodes_min'] = stats[2]
                feats['nodes_max'] = stats[3]
                
            # Tree Width / Shape (Level Widths Statistics)
            if all_level_widths:
                stats = self._get_stats(all_level_widths)
                # Width
                feats['tree_width_mean'] = stats[0]
                feats['tree_width_sd'] = stats[1]
                feats['tree_width_min'] = stats[2]
                feats['tree_width_max'] = stats[3]
                
                feats['tree_shape_mean'] = stats[0]
                feats['tree_shape_sd'] = stats[1]
                feats['tree_shape_min'] = stats[2]
                feats['tree_shape_max'] = stats[3]

        except Exception as e:
            # print(f"Model structure error: {e}")
            pass
            
        duration = time.time() - start
        return feats, duration

    def _extract_complexity(self, X, y, task_type):
        """提取数据复杂度 (16个)"""
        start = time.time()
        # print("  正在提取: 数据复杂度 (Complexity)...", end="", flush=True)
        feats = {}

        # 初始化占位符
        for i in range(1, 17):
            feats[f'complexity_{i}'] = 0
            
        if task_type:
            if not self.pymfe_available:
                duration = time.time() - start
                return feats, duration
            
            try:
                # 分类复杂度
                # F1, F2, F3, L1, N1, N2, N3, T1
                # 显式指定需要的特征，避免计算所有复杂度特征
                required_features = ["f1", "f2", "f3", "l1", "n1", "n2", "n3", "t1", "c2"]
                
                # 降采样逻辑：如果样本数 > 5000，则降采样
                sample_num=5000
                if X.shape[0] > sample_num:
                    try:
                        # 保持类别分布的随机采样
                        X_sample, _, y_sample, _ = train_test_split(X, y, train_size=sample_num, stratify=y, random_state=42)
                        X_fit, y_fit = X_sample.values, y_sample.values
                    except:
                        # 如果 stratify 失败（例如某些类样本太少），则使用简单随机采样
                        indices = np.random.choice(X.shape[0], sample_num, replace=False)
                        X_fit = X.iloc[indices].values
                        y_fit = y.iloc[indices].values
                else:
                    X_fit, y_fit = X.values, y.values

                # 局部填充缺失值 (Complexity 专用)，仅对当前样本集填充缺失值
                imputer = SimpleImputer(strategy='mean')
                X_fit = imputer.fit_transform(X_fit)

                mfe = MFE(groups=["complexity"], features=required_features, summary=["mean", "sd"])
                mfe.fit(X_fit, y_fit)
                ft_names, ft_values = mfe.extract()
                res = dict(zip(ft_names, ft_values))
                
                # 将已知键映射到 complexity_1..16
                mapping = [
                    'f1.mean', 'f1.sd', 'f2.mean', 'f2.sd', 'f3.mean', 'f3.sd',
                    'l1.mean', 'l1.sd',
                    'n1.mean', 'n1.sd', 'n2.mean', 'n2.sd', 'n3.mean', 'n3.sd',
                    't1.mean',
                    'c2.mean'  # C2: 不平衡比 = 多数类/少数类之比
                ]
                
                for i, key in enumerate(mapping):
                    if key in res:
                        feats[f'complexity_{i+1}'] = res[key]
                        
            except Exception as e:
                # print(f"Classification Complexity error: {e}")
                pass
                
        else: # Regression
            try:
                X_val = X.values
                y_val = y.values

                # 局部填充缺失值 (Complexity 专用)
                imputer = SimpleImputer(strategy='mean')
                X_val = imputer.fit_transform(X_val)

                N, P = X_val.shape
                
                # 为模型进行标准化
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X_val)
                # 为距离计算进行归一化 (0-1)
                minmax = MinMaxScaler()
                X_norm = minmax.fit_transform(X_val)
                
                # --- 目标平滑度 (Target Smoothness) ---
                # 1-2. loc_var_ratio (mean, sd): 局部方差与全局方差之比
                # 3-4. y_grad (mean, sd): 基于近邻差分的平均梯度估计
                # 5-6. knn (mean, sd): 局部变异系数 (Local CV)
                
                # 全局方差
                global_var = np.var(y_val)
                
                # 寻找 k=5 近邻
                k = 5
                nbrs = NearestNeighbors(n_neighbors=k+1, n_jobs=self.n_jobs).fit(X_norm)
                distances, indices = nbrs.kneighbors(X_norm)
                
                # 排除自身
                neighbor_indices = indices[:, 1:]
                neighbor_dists = distances[:, 1:]
                
                loc_vars = []
                grads = []
                local_cvs = []
                
                for i in range(N):
                    # 获取邻居的目标值
                    nb_y = y_val[neighbor_indices[i]]
                    
                    # 局部方差
                    l_var = np.var(nb_y)
                    loc_vars.append(l_var / global_var if global_var > 1e-9 else 0)
                    
                    # 梯度估计: |y_i - y_j| / dist(x_i, x_j)
                    # 取平均梯度
                    dists = neighbor_dists[i]
                    diffs = np.abs(y_val[i] - nb_y)
                    # 避免除以零
                    valid_dists = dists > 1e-9
                    if np.any(valid_dists):
                        g = np.mean(diffs[valid_dists] / dists[valid_dists])
                    else:
                        g = 0
                    grads.append(g)
                    
                    # 局部变异系数: std / |mean|
                    nb_mean = np.mean(nb_y)
                    nb_std = np.std(nb_y)
                    local_cvs.append(nb_std / abs(nb_mean) if abs(nb_mean) > 1e-9 else 0)
                
                # 计算统计量
                c1, c2 = np.mean(loc_vars), np.std(loc_vars)
                c3, c4 = np.mean(grads), np.std(grads)
                c5, c6 = np.mean(local_cvs), np.std(local_cvs)
                
                # --- 分布复杂性 (Distribution Complexity) ---
                # 7. bimodal: 双峰系数 (skew^2 + 1) / kurtosis
                # 8. kl_norm: 目标分布与正态分布的 KL 散度 (简化估计)
                # 9. diff_ent: 微分熵估计
                
                s = skew(y_val)
                kurt = kurtosis(y_val, fisher=False) # Fisher=False -> normal is 3
                # 使用 Pearson 峰度 (normal=0) for consistency usually, but formula often uses raw moment based kurtosis.
                # Sarle's bimodality coefficient: (skew^2 + 1) / kurtosis (where kurtosis is raw moment, normal=3)
                # scipy kurtosis is fisher by default (normal=0). So raw kurtosis = k + 3
                raw_kurt = kurtosis(y_val, fisher=True) + 3
                c7 = (s**2 + 1) / raw_kurt if raw_kurt > 1e-9 else 0
                
                # KL Norm: 比较 y 的直方图与拟合的正态分布
                # 简化：使用直方图
                hist, bins = np.histogram(y_val, bins='fd', density=True)
                hist = hist + 1e-9 # 平滑

                from scipy.stats import norm
                mu, std = np.mean(y_val), np.std(y_val)
                centers = (bins[:-1] + bins[1:]) / 2
                pdf_vals = norm.pdf(centers, mu, std) + 1e-9
                # 归一化 pdf_vals 以匹配 sum=1 (近似) or density
                # KL(P||Q) = sum P(i) log(P(i)/Q(i))
                # 这是一个粗略的离散化估计
                c8 = entropy(hist, pdf_vals)
                
                # 微分熵估计 (Vasicek's estimator or KNN based)
                # 简化：假设高斯分布的微分熵 H = 0.5 * log(2*pi*e*var)
                # 或者使用 KNN 估计 (更准确但慢)。鉴于时间限制，使用 KNN 估计器
                # H(Y) = 1/N sum(log(N * dist_to_kth_neighbor)) + log(unit_sphere_vol) + Euler
                # 使用 scipy.special.entr 仅计算离散熵。
                # 使用连续熵公式 (基于 kNN)
                # Kozachenko-Leonenko estimator
                # c9 = differential_entropy(y_val) # 需要实现
                # 简化实现: 基于标准差的近似 (假设正态) -> 0.5 * log(2 * np.pi * np.e * global_var)
                c9 = 0.5 * np.log(2 * np.pi * np.e * global_var) if global_var > 1e-9 else 0
                
                # --- 非线性依赖 (Non-linear Dependency) ---
                # 10. sp_pe_diff: |Spearman - Pearson| (使用平均值 across features)
                # 11. dist_corr: 距离相关系数
                # 12. mic_est: 最大互信息系数估计 (使用 mutual_info_regression 作为代理)
                
                from scipy.stats import spearmanr, pearsonr
                from sklearn.feature_selection import mutual_info_regression
                
                sp_pe_diffs = []
                dist_corrs = []
                mics = []
                
                # 对每个特征计算
                for i in range(P):
                    feat = X_val[:, i]
                    # sp_pe_diff
                    try:
                        sp = spearmanr(feat, y_val)[0]
                        pe = pearsonr(feat, y_val)[0]
                        if not np.isnan(sp) and not np.isnan(pe):
                            sp_pe_diffs.append(abs(sp - pe))
                    except: pass
                    
                    # dist_corr (计算复杂度高，O(N^2))
                    # 简化：仅对前 500 个样本计算如果 N 很大
                    if N > 500:
                        idx = np.random.choice(N, 500, replace=False)
                        f_sub = feat[idx]
                        y_sub = y_val[idx]
                    else:
                        f_sub = feat
                        y_sub = y_val
                        
                    # Distance correlation implementation
                    try:
                        def dist_corr_func(x, y):
                            x = x[:, None]
                            y = y[:, None]
                            A = squareform(pdist(x))
                            B = squareform(pdist(y))
                            A_mean = A.mean()
                            B_mean = B.mean()
                            A_row_mean = A.mean(axis=1, keepdims=True)
                            B_row_mean = B.mean(axis=1, keepdims=True)
                            A_col_mean = A.mean(axis=0, keepdims=True)
                            B_col_mean = B.mean(axis=0, keepdims=True)
                            centered_A = A - A_row_mean - A_col_mean + A_mean
                            centered_B = B - B_row_mean - B_col_mean + B_mean
                            dCov = np.sqrt(np.mean(centered_A * centered_B))
                            dVarX = np.sqrt(np.mean(centered_A**2))
                            dVarY = np.sqrt(np.mean(centered_B**2))
                            return dCov / np.sqrt(dVarX * dVarY) if dVarX > 0 and dVarY > 0 else 0
                            
                        dist_corrs.append(dist_corr_func(f_sub, y_sub))
                    except: pass
                    
                # MIC Estimate
                try:
                    mi = mutual_info_regression(X_val, y_val, discrete_features='auto')
                    mics = list(mi)
                except: pass
                
                c10 = np.mean(sp_pe_diffs) if sp_pe_diffs else 0
                c11 = np.mean(dist_corrs) if dist_corrs else 0
                c12 = np.mean(mics) if mics else 0
                
                # --- 几何覆盖度 (Geometric Coverage) ---
                # 13. intr_dim: 内在维度 (MLE 估计)
                # 14. hole_size: 最大空洞 (最大 1NN 距离)
                # 15. uniform: 分布均匀性 (平均 1NN 距离 / 最大 1NN 距离) (修正：文档说平均/最大)
                
                # Intr Dim (Levina-Bickel MLE)
                # 1/ (k-1) * sum_{j=1}^{k-1} log(T_k / T_j)
                # T_k is distance to kth neighbor
                # Average over all points
                try:
                    # 使用 distances from nbrs (k=5)
                    # distances[:, 1:] 是到 k 个近邻的距离
                    # T_k = distances[:, -1] (第 k 个)
                    # T_j = distances[:, 1:-1] (前 k-1 个)
                    T_k = distances[:, -1]
                    # 避免 T_k = 0
                    valid_idx = T_k > 1e-9
                    if np.sum(valid_idx) > 10:
                        T_k = T_k[valid_idx]
                        T_j = distances[valid_idx, 1:-1]
                        # sum log(T_k / T_j) = (k-1) * log(T_k) - sum(log(T_j))
                        sum_log_ratios = np.sum(np.log(T_k[:, None] / (T_j + 1e-12)), axis=1)
                        # MLE per point = (k-2) / sum_log_ratios (Levina-Bickel use k-2 or k-1 depending on formulation)
                        # Standard MLE: id(x) = (k - 1) / sum_{j=1}^{k-1} log(r_k(x) / r_j(x))
                        local_ids = (k - 1) / (sum_log_ratios + 1e-9)
                        c13 = np.mean(local_ids)
                    else:
                        c13 = P # Fallback
                except: c13 = P
                
                # Hole size & Uniformity (using 1-NN distances)
                d_1nn = distances[:, 1] # 第 1 个近邻
                c14 = np.max(d_1nn) # hole_size
                c15 = np.mean(d_1nn) / c14 if c14 > 1e-9 else 0 # uniform
                
                reg_vals = [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15, 0.0]
                
                for i, val in enumerate(reg_vals):
                    feats[f'complexity_{i+1}'] = val
                    
            except Exception as e:
                print(f"Regression Complexity error: {e}")
                import traceback
                traceback.print_exc()
                pass


        # 统一检查 NaN 并替换为 0 (仅针对 complexity 特征)
        for k, v in feats.items():
            try:
                val_float = float(v)
                if np.isnan(val_float) or np.isinf(val_float):
                    feats[k] = 0.0
                else:
                    feats[k] = val_float
            except:
                feats[k] = 0.0

        duration = time.time() - start
        return feats, duration

    def run(self, X, y, task_type=None, is_Category=None):
        """
        处理数据集提取所有元特征。
        
        Args:
            X: 特征矩阵 (DataFrame 或 numpy array)
            y: 目标向量
            task_type: 0/1 回归/分类
            is_Category: 布尔列表，指示每列是否为类别特征 [True, False, ...]。如果为 None，将尝试自动推断。
        """
        start_time = time.time()
        # print(f"\n[开始处理数据集元特征]")

        # =====================================================================
        # 全局降采样逻辑 (Global Sub-sampling)
        # 目的: 防止超大规模数据集 (如 10M 行) 导致特征提取 (尤其是距离矩阵和树模型) 假死或耗时极长。
        # 对于元特征提取，10,000 条样本已经足够表征数据的整体分布和复杂度。
        # =====================================================================
        MAX_SAMPLES_FOR_META = 10000 # 最大样本数，超过此数将进行全局随机降采样
        original_N = X.shape[0] # 原始样本数
        original_D = X.shape[1] # 原始特征数

        if original_N > MAX_SAMPLES_FOR_META:
            # print(f"    [!] 警告: 数据集样本量 {X.shape} 过大。为保证提取速度，进行全局随机降采样至 {MAX_SAMPLES_FOR_META} 条...")
            
            # 使用简单的随机采样，以兼容各种任务类型和可能存在的高度不平衡数据
            try:
                # 如果 X 是 DataFrame，y 是 Series，使用 pandas 的 sample
                if hasattr(X, 'sample'):
                    X = X.sample(n=MAX_SAMPLES_FOR_META, random_state=42)
                    y = y.loc[X.index]
                else:
                    # 如果是 numpy array
                    indices = np.random.choice(original_N, MAX_SAMPLES_FOR_META, replace=False)
                    X = X[indices]
                    y = y[indices]
            except Exception as e:
                print(f"  [!] 降采样失败，将使用前 {MAX_SAMPLES_FOR_META} 条数据。原因: {e}")
                if hasattr(X, 'iloc'):
                    X = X.iloc[:MAX_SAMPLES_FOR_META]
                    y = y.iloc[:MAX_SAMPLES_FOR_META]
                else:
                    X = X[:MAX_SAMPLES_FOR_META]
                    y = y[:MAX_SAMPLES_FOR_META]
                    
            # print(f"  [+] 降采样完成。当前样本量: {X.shape[0]}")

        # =====================================================================

        # 预处理列类型信息
        if is_Category is None: #其中 True表示类别型特征，False表示数值型特征
            is_Category = []
            for col in X.columns:
                # 检查是否为数值类型
                try:
                    # 尝试判断是否为数值类型 (兼容 pandas DataFrame)
                    if hasattr(X[col], 'dtype'):
                        import pandas as pd
                        is_numeric = pd.api.types.is_numeric_dtype(X[col])
                    else:
                        # 如果是 numpy array 或其他，尝试转换
                        np.array(X[col], dtype=float)
                        is_numeric = True
                except:
                    is_numeric = False

                if not is_numeric:
                    is_status = True # 非数值类型肯定是类别
                else:
                    u = X[col].nunique() #列的唯一值数量
                    # 如果唯一值很少（<20），则视为分类
                    if u < 20 :
                        is_status = True # 低基数特征视为类别
                    else:
                        is_status = False # 高基数特征视为数值
                
                is_Category.append(is_status) #补充到is_Category列表中

        
        # 确保 is_Category 长度匹配 健壮性处理
        if len(is_Category) != X.shape[1]:
            print(f"Warning: is_Category length ({len(is_Category)}) does not match X columns ({X.shape[1]}). Adjusting...")
            # 截断或填充
            if len(is_Category) > X.shape[1]:
                is_Category = is_Category[:X.shape[1]]
            else:
                is_Category.extend([False] * (X.shape[1] - len(is_Category)))


        self.current_cat_mask = is_Category # 保存当前类别掩码
        
        # 最终结果容器初始化为 None
        full_features = {k: None for k in self.fixed_features}
        timings = {}
        
        # 定义提取步骤和描述
        extraction_steps = [
            ("简单特征 (Simple)", "simple"),
            ("统计特征 (Statistical)", "statistical"),
            ("信息论特征 (Info-Theory)", "info_theory"),
            ("简单模型特征 (Landmarking)", "landmarking"),
            ("模型结构特征 (Model Structure)", "model_structure"),
            ("数据复杂度 (Complexity)", "complexity"),
            ("隐式特征 (Dataset2Vec)", "implicit")
        ]
        
        print("[开始处理数据集元特征]")
        
        for step_desc, step_name in extraction_steps:
            with tqdm(total=1, desc=f"  正在提取: {step_desc}", bar_format='{desc}: {percentage:3.0f}%|{bar}| {postfix} [{elapsed}]') as pbar:
                feature_count = 0
                
                if step_name == "simple":
                    try:
                        f, t = self._extract_simple(X, y, task_type)
                        full_features.update(f)
                        timings['simple_time'] = round(t, 4)
                        feature_count = len(f)
                    except Exception as e:
                        tqdm.write(f"Simple features error: {e}")
                        timings['simple_time'] = 0

                elif step_name == "statistical":
                    try:
                        f, t = self._extract_statistical(X, y)
                        full_features.update(f)
                        timings['statistical_time'] = round(t, 4)
                        feature_count = len(f)
                    except Exception as e:
                        tqdm.write(f"Statistical features error: {e}")
                        timings['statistical_time'] = 0
                    
                    # =====================================================================
                    # 全局降维逻辑 (用于耗时高的特征提取，如 Info-Theory, Landmarking, Complexity 等)
                    # =====================================================================
                    try:
                        X_reduced, current_cat_mask_reduced = self._reduce_high_dimensional_data(X)
                        self.current_cat_mask = current_cat_mask_reduced
                    except Exception as e:
                        tqdm.write(f"\n    [!] 降维处理失败，使用原始数据继续。原因: {e}")
                        X_reduced = X

                elif step_name == "info_theory":
                    try:
                        f, t = self._extract_info_theory(X_reduced, y, task_type)
                        full_features.update(f)
                        timings['info_theory_time'] = round(t, 4)
                        feature_count = len(f)
                    except Exception as e:
                        tqdm.write(f"Info Theory error: {e}")
                        timings['info_theory_time'] = 0
                        
                elif step_name == "landmarking":
                    try:
                        f, t = self._extract_landmarking(X_reduced, y, task_type)
                        full_features.update(f)
                        timings['landmarking_time'] = round(t, 4)
                        feature_count = len(f)
                    except Exception as e:
                        tqdm.write(f"Landmarking error: {e}")
                        timings['landmarking_time'] = 0
                        
                elif step_name == "model_structure":
                    try:
                        f, t = self._extract_model_structure(X, y, task_type)
                        full_features.update(f)
                        timings['model_structure_time'] = round(t, 4)
                        feature_count = len(f)
                    except Exception as e:
                        tqdm.write(f"Model Structure error: {e}")
                        timings['model_structure_time'] = 0
                        
                elif step_name == "complexity":
                    try:
                        f, t = self._extract_complexity(X_reduced, y, task_type)
                        full_features.update(f)
                        timings['complexity_time'] = round(t, 4)
                        feature_count = len(f)
                    except Exception as e:
                        tqdm.write(f"Complexity error: {e}")
                        timings['complexity_time'] = 0
                    
                elif step_name == "implicit":
                    try:
                        imp_start_time = time.time()
                        meta_features = self.d2v_extractor.extract(X, y, task_type)
                        
                        # 将隐式特征合并到结果中
                        if isinstance(meta_features, (list, np.ndarray)):
                             for i, val in enumerate(meta_features):
                                 full_features[f'implicit_{i+1}'] = float(val)
                             feature_count = len(meta_features)
                        elif isinstance(meta_features, dict):
                             full_features.update(meta_features)
                             feature_count = len(meta_features)
             
                        elapsed = round(time.time() - imp_start_time, 4)
                        timings['implicit_time'] = elapsed
                    except Exception as e:
                        tqdm.write(f"Implicit features error: {e}")
                        timings['implicit_time'] = 0
                
                # 更新进度条并附加上提取到的特征数量
                pbar.set_postfix_str(f"特征数: {feature_count}")
                pbar.update(1)

        end_time = time.time()
        elapsed = round(end_time - start_time, 4)
        tqdm.write(f"[处理数据集元特征提取完成](耗时 {elapsed} 秒)")

        # --- 空值处理与类型转换 (已去掉 SymLog 归一化, 保留原始特征值) ---
        processed_full_features = {}
        for k, v in full_features.items():
            # 空值/非数值处理：统一填充为 0.0
            if v is None or (isinstance(v, float) and np.isnan(v)):
                val = 0.0
            elif isinstance(v, (int, float, np.integer, np.floating)):
                val = float(v)
            else:
                val = 0.0  # 无法处理的非数值类型也置为 0.0
            processed_full_features[k] = val

        # 向量化处理 (原始值)
        featuresList = list(processed_full_features.values())

        return {
            "task_type": task_type,
            "group_timings_sec": timings,
            "meta_features": processed_full_features  # 现在返回的是原始特征值
        }, featuresList

if __name__ == "__main__":
    extractor = MetaFeatureExtractor()
    print(f"Schema Size: {len(extractor.fixed_features)}")
    # print(extractor.fixed_features)
