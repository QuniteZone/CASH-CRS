"""
将 Tianchi（天池）获取的记录转换为 CASH 知识库统一 Schema。

数据源：
    - 竞赛元数据（名称、评价指标）
    - GitHub 仓库提取的解决方案（算法、参数、得分）
    - 排行榜信息（如果可用）

CASH Schema 输出字段:
    Dataset_ID, Dataset_Name, Source, Source_Type,
    Competition_Info (Platform, Competition_Name, Evaluation_Metric, etc.),
    Algorithm, Configuration, Configuration_Completeness,
    Hyperparameter_Optimization (Method, Search_Space, etc.),
    Performance (Original/Standardized metrics, Relative_Performance),
    Data_Quality (Confidence_Level, Configuration_Source, etc.)
"""

import json
from typing import Any, Dict, List, Optional


def convert_competition_record(
    competition: str,
    metric: str,
    algorithm: str,
    parameters: Dict[str, Any],
    score: Optional[float] = None,
    rank: Optional[int] = None,
    total_teams: Optional[int] = None,
    source_ref: str = "",
    author: str = "",
    stars: int = 0,
    # 增强配置信息
    grid_search_space: Optional[Dict[str, list]] = None,
    has_unpacking: bool = False,
    parameter_source: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    将单条天池竞赛记录转换为 CASH 知识库 Schema。

    参数:
        competition: 竞赛名称
        metric: 评价指标名称（如 "F1-Score", "RMSE"）
        algorithm: 算法名称
        parameters: 算法超参数字典
        score: 性能得分
        rank: 排名
        total_teams: 参赛队伍总数
        source_ref: GitHub 仓库引用
        author: 解决方案作者
        stars: GitHub stars 数
        grid_search_space: GridSearchCV 调参空间
        has_unpacking: 是否通过 **dict 运行时注入参数
        parameter_source: 每个参数的来源分类

    返回:
        符合 CASH 知识库 Schema 的字典
    """
    # 标准化指标
    std_metric, std_score = _standardize(metric, score)

    # 配置完整度
    config_completeness = _config_completeness(parameters)
    if has_unpacking:
        config_completeness = "grid_searched"

    # 数据质量
    data_quality = _assess_quality(source_ref, parameters, score, rank)

    cash_record: Dict[str, Any] = {
        "Dataset_ID": f"tianchi_{competition.replace(' ', '_').replace('——', '_')}",
        "Dataset_Name": competition,
        "Source": "Tianchi",
        "Source_Type": "Competition",

        "Competition_Info": {
            "Platform": "Tianchi",
            "Competition_Name": competition,
            "Evaluation_Metric": metric,
            "Metric_Direction": _metric_direction(metric),
            "Total_Teams": total_teams,
            "Team_Rank": rank,
            "Source_Ref": source_ref,
            "Solution_Author": author,
            "Stars": stars,
        },

        "Algorithm": algorithm,
        "Configuration": parameters,
        "Configuration_Completeness": config_completeness,

        "Hyperparameter_Optimization": {
            "Method": "GridSearchCV" if grid_search_space else ("manual" if parameters else "default"),
            "Search_Space": grid_search_space or {},
            "Final_Params_Runtime": has_unpacking,
            "Parameter_Source": parameter_source or {},
        },

        "Performance": {
            "Original_Metric": metric,
            "Original_Score": score,
            "Standardized_Metric": std_metric,
            "Standardized_Score": std_score,
        },

        "Data_Quality": data_quality,
    }

    # 添加相对排名信息（如果可用）
    if rank is not None and total_teams is not None and total_teams > 0:
        cash_record["Performance"]["Relative_Performance"] = {
            "Total_Configs_In_Group": total_teams,
            "Rank": rank,
            "Rank_Percentile": _compute_percentile(rank, total_teams),
            "Performance_Score": 1.0 - _compute_percentile(rank, total_teams),
        }

    return cash_record


def _standardize(metric: str, score: Optional[float]) -> tuple:
    """标准化指标名称和方向"""
    if score is None:
        return (metric.lower().replace(" ", "_").replace("-", "_"), None)

    mapping = {
        "F1-Score": ("f1", score),
        "F1": ("f1", score),
        "Accuracy": ("accuracy", score),
        "RMSE": ("rmse", -score),
        "MAE": ("mae", -score),
        "MSE": ("mse", -score),
        "LogLoss": ("logloss", -score),
        "AUC": ("auc", score),
        "F1-Score (Micro)": ("f1_micro", score),
        "F1-Score (Macro)": ("f1_macro", score),
    }
    return mapping.get(metric, (metric.lower().replace(" ", "_").replace("-", "_"), score))


def _metric_direction(metric: str) -> str:
    """判断指标方向（minimize / maximize）"""
    minimize = {"error", "loss", "mse", "rmse", "mae", "mape", "rmsle"}
    m = metric.lower().replace(" ", "_").replace("-", "_")
    if any(kw in m for kw in minimize):
        return "minimize"
    return "maximize"


def _compute_percentile(rank: int, total: int) -> float:
    """计算百分位排名"""
    if total <= 1:
        return 0.0
    return (rank - 1) / (total - 1)


def _config_completeness(params: dict) -> str:
    """判断配置完整度"""
    if not params:
        return "algorithm_only"
    return "complete"


def _assess_quality(
    source_ref: str,
    params: dict,
    score: Optional[float],
    rank: Optional[int],
) -> Dict[str, Any]:
    """
    综合评估数据质量。

    天池数据质量判断规则：
        - high: 有源代码引用 + 完整参数 + 有得分
        - medium: 有源代码或参数
        - low: 仅有竞赛名称和算法
    """
    if source_ref and params and score is not None:
        confidence = "high"
    elif source_ref or params:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "Confidence_Level": confidence,
        "Configuration_Source": "code" if source_ref else "leaderboard",
        "Performance_Source": "code_extraction" if score and source_ref else "unknown",
        "Param_Accuracy": "exact" if not hasattr(params, 'get') or not params.get("**dict", False) else "approximate",
    }


def batch_convert(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """批量转换天池记录为 CASH Schema"""
    return [
        convert_competition_record(**r) if isinstance(r, dict) else r
        for r in records
    ]


# ============================================================
# 集成桥接：CASH Schema → Pipeline 输入格式
# ============================================================

def to_pipeline_record(cash_record: Dict[str, Any]) -> Dict[str, Any]:
    """
    将 CASH Schema 转换为 Build_CASH_KB.py 管道可直接消费的扁平格式。

    Pipeline 期望的字段:
        dataset_name, algorithm, configuration,
        metric, performance_score,
        NormalizedPerformanceScore, RankScore
    """
    perf = cash_record.get("Performance", {})
    rel_perf = perf.get("Relative_Performance", {})
    total_teams = cash_record.get("Competition_Info", {}).get("Total_Teams")
    rank = cash_record.get("Competition_Info", {}).get("Team_Rank")

    # 计算 RankScore: 排名越好分数越高
    rank_score = None
    if rank is not None and total_teams and total_teams > 0:
        rank_score = 1.0 - (max(rank - 1, 0)) / (total_teams - 1)

    return {
        "dataset_name": cash_record.get("Dataset_Name", ""),
        "algorithm": cash_record.get("Algorithm", ""),
        "configuration": cash_record.get("Configuration", {}),
        "metric": perf.get("Standardized_Metric", perf.get("Original_Metric", "")),
        "performance_score": perf.get("Standardized_Score", perf.get("Original_Score")),
        "NormalizedPerformanceScore": rel_perf.get("Performance_Score", rank_score or 0.5),
        "RankScore": rank_score or 0.5,
    }


def batch_to_pipeline(cash_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """批量转换 CASH Schema 列表为 Pipeline 输入格式"""
    return [to_pipeline_record(r) for r in cash_records]


def convert_github_solution(
    competition: str,
    metric: str,
    solution: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    将 GitHub 解决方案提取结果转换为 CASH 记录。

    参数:
        competition: 竞赛名称
        metric: 评价指标
        solution: extract_from_github_repo() 返回的结果

    返回:
        CASH Schema 记录列表
    """
    records = []
    repo_url = solution.get("repo", "")
    stars = solution.get("stars", 0)

    for alg in solution.get("algorithms", []):
        params = alg.get("parameters", {})
        grid_space = alg.get("grid_search_space", {})
        has_unpack = alg.get("has_unpacking", False)
        param_src = alg.get("param_source", {})

        record = convert_competition_record(
            competition=competition,
            metric=metric,
            algorithm=alg["algorithm"],
            parameters=params,
            source_ref=repo_url,
            stars=stars,
            grid_search_space=grid_space if grid_space else None,
            has_unpacking=has_unpack,
            parameter_source=param_src if param_src else None,
        )
        records.append(record)

    return records


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            raw = json.load(f)
        records = batch_convert(raw if isinstance(raw, list) else [raw])
        print(json.dumps(records[:2], indent=2, ensure_ascii=False))
    else:
        # 测试示例
        demo_record = convert_competition_record(
            competition="天池新人赛——快来定义你心中的风险控制",
            metric="F1-Score",
            algorithm="XGBClassifier",
            parameters={"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1},
            score=0.85,
            rank=15,
            total_teams=500,
            source_ref="https://github.com/example/tianchi-solution",
            author="example_user",
        )
        print(json.dumps(demo_record, indent=2, ensure_ascii=False))
        print("\n用法: python convert_to_cash_schema.py <tianchi_data.json>")
