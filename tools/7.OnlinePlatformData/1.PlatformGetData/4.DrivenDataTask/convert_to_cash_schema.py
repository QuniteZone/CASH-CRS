"""
将 DrivenData 获取的记录转换为 CASH 知识库统一 Schema。

数据源：
    - competition-winners GitHub 仓库（竞赛元数据、分数）
    - 获奖解决方案代码（算法、参数）

CASH Schema 输出字段:
    Dataset_ID, Dataset_Name, Source, Source_Type,
    Competition_Info (Platform, Competition_Name, Evaluation_Metric, etc.),
    Algorithm, Configuration, Configuration_Completeness,
    Hyperparameter_Optimization (Method, Search_Space, etc.),
    Performance (Original/Standardized metrics, Relative_Performance),
    Data_Quality (Confidence_Level, Configuration_Source, etc.)
"""

import json
import re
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
    metric_direction: str = "minimize",
    # 增强配置信息
    grid_search_space: Optional[Dict[str, list]] = None,
    has_unpacking: bool = False,
    parameter_source: Optional[Dict[str, str]] = None,
    competition_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    将单条 DrivenData 记录转换为 CASH 知识库 Schema。

    参数:
        competition: 竞赛名称
        metric: 评价指标名称
        algorithm: 算法名称
        parameters: 算法超参数字典
        score: 性能得分（private score 优先）
        rank: 排名
        total_teams: 参赛队伍总数
        source_ref: 仓库引用
        author: 解决方案作者
        metric_direction: 指标方向（minimize / maximize）
        grid_search_space: GridSearchCV 调参空间
        has_unpacking: 是否通过 **dict 运行时注入参数
        parameter_source: 每个参数的来源分类
        competition_id: 竞赛数字 ID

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

    dataset_id = f"drivendata_{competition.replace(' ', '_').replace('-', '_')}"
    if competition_id:
        dataset_id = f"drivendata_{competition_id}"

    cash_record: Dict[str, Any] = {
        "Dataset_ID": dataset_id,
        "Dataset_Name": competition,
        "Source": "DrivenData",
        "Source_Type": "Competition",

        "Competition_Info": {
            "Platform": "DrivenData",
            "Competition_Name": competition,
            "Competition_ID": competition_id,
            "Evaluation_Metric": metric,
            "Metric_Direction": metric_direction,
            "Total_Teams": total_teams,
            "Team_Rank": rank,
            "Source_Ref": source_ref,
            "Solution_Author": author,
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
        "Jaccard": ("jaccard", score),
        "LogLoss": ("logloss", -score),
        "MAPE": ("mape", -score),
        "wMAPE": ("wmape", -score),
        "RMSE": ("rmse", -score),
        "MAE": ("mae", -score),
        "MSE": ("mse", -score),
        "F1": ("f1", score),
        "Accuracy": ("accuracy", score),
        "AUC": ("auc", score),
        "MeanIoU": ("mean_iou", score),
        "SubsetAccuracy": ("subset_accuracy", score),
        "QWK": ("qwk", score),
        "R2": ("r2", score),
        "SpearmanCorrelation": ("spearman_correlation", score),
        "PearsonCorrelation": ("pearson_correlation", score),
        "competition_score": ("competition_score", score),
    }
    return mapping.get(metric, (metric.lower().replace(" ", "_").replace("-", "_"), score))


def _metric_direction(metric: str) -> str:
    """判断指标方向（minimize / maximize）"""
    minimize = {"error", "loss", "mse", "rmse", "mae", "mape", "wmape", "logloss"}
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

    DrivenData 数据质量判断规则：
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
        "Param_Accuracy": "exact",
    }


def batch_convert(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """批量转换 DrivenData 记录为 CASH Schema"""
    return [
        convert_competition_record(**r) if isinstance(r, dict) else r
        for r in records
    ]


# ============================================================
# 从 fetch 模块的输出批量转换
# ============================================================

def convert_extraction_result(extraction: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    将 fetch_drivendata_data.get_competition_full_info() 的输出
    批量转换为 CASH Schema 记录。

    参数:
        extraction: get_competition_full_info() 的输出

    返回:
        CASH Schema 记录列表
    """
    records = []
    metadata = extraction.get("metadata", {})
    competition_name = metadata.get("competition_name", extraction.get("competition_name", ""))
    metric = metadata.get("evaluation_metric", "competition_score")
    metric_dir = metadata.get("metric_direction", "minimize")
    comp_id = metadata.get("competition_id")
    winners = metadata.get("winners", [])
    repo = extraction.get("repo", "")

    # 按 place 构建 rank 映射
    place_scores: Dict[str, Dict[str, Any]] = {}
    for w in winners:
        place_scores[w["place"]] = {
            "team": w["team"],
            "score": w.get("private_score") or w.get("public_score"),
            "total_teams": len(winners),
        }

    for solution in extraction.get("solutions", []):
        place_name = solution["place"]

        # 解析排名
        rank = None
        rank_m = re.search(r"\d+", place_name)
        if rank_m:
            rank = int(rank_m.group())

        score_info = place_scores.get(rank, {})

        for alg in solution.get("algorithms", []):
            record = convert_competition_record(
                competition=competition_name,
                metric=metric,
                algorithm=alg["algorithm"],
                parameters=alg.get("parameters", {}),
                score=score_info.get("score"),
                rank=rank,
                total_teams=score_info.get("total_teams"),
                source_ref=repo,
                author=score_info.get("team", ""),
                metric_direction=metric_dir,
                grid_search_space=alg.get("grid_search_space") or None,
                has_unpacking=alg.get("has_unpacking", False),
                parameter_source=alg.get("param_source") or None,
                competition_id=comp_id,
            )
            records.append(record)

    return records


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


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    # 测试示例
    demo_record = convert_competition_record(
        competition="Box-Plots for Education",
        metric="LogLoss",
        algorithm="LogisticRegression",
        parameters={"C": 1.0, "solver": "sag", "max_iter": 100},
        score=0.3650,
        rank=1,
        total_teams=3,
        source_ref="https://github.com/drivendataorg/box-plots-for-education",
        author="quocnle",
        metric_direction="minimize",
        competition_id=4,
    )
    print(json.dumps(demo_record, indent=2, ensure_ascii=False))

    print("\n--- Pipeline Format ---")
    pipeline = to_pipeline_record(demo_record)
    print(json.dumps(pipeline, indent=2, ensure_ascii=False))

    print("\n用法:")
    print("  python convert_to_cash_schema.py  # 测试示例")
    print("  python convert_to_cash_schema.py <drivendata_data.json>")
