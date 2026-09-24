"""
从 DrivenData 平台获取竞赛数据，提取获奖解决方案中的算法与参数。

数据源：
    1. competition-winners GitHub 仓库（56+ 竞赛子模块）
    2. 各竞赛独立仓库（含 1st-place / 2nd-place / 3rd-place 获奖代码）
    3. DrivenData 竞赛页面（名称、评价指标）

依赖：
    pip3 install --user requests beautifulsoup4 lxml
"""

import json
import os
import re
import sys
import tempfile
import traceback
from typing import Any, Dict, List, Optional, Tuple

import requests

# ============================================================
# 常量
# ============================================================

ALGORITHM_NAMES = (
    "XGBClassifier|XGBRegressor|XGBModel|xgboost"
    "|LGBMClassifier|LGBMRegressor|LGBMModel|lightgbm"
    "|CatBoostClassifier|CatBoostRegressor|CatBoost"
    "|RandomForestClassifier|RandomForestRegressor|RandomForest"
    "|GradientBoostingClassifier|GradientBoostingRegressor"
    "|LogisticRegression|LinearRegression|Ridge|Lasso|ElasticNet"
    "|SVC|SVR|NuSVC|NuSVR|LinearSVC|LinearSVR"
    "|KNeighborsClassifier|KNeighborsRegressor"
    "|DecisionTreeClassifier|DecisionTreeRegressor"
    "|ExtraTreesClassifier|ExtraTreesRegressor"
    "|AdaBoostClassifier|AdaBoostRegressor"
    "|MLPClassifier|MLPRegressor"
    "|HistGradientBoostingClassifier|HistGradientBoostingRegressor"
    "|OneVsRestClassifier|OneVsOneClassifier"
    "|LabelPropagation|LabelSpreading"
    "|RidgeClassifier|RidgeClassifierCV"
    "|SGDClassifier|SGDRegressor"
    "|GaussianNB|MultinomialNB|BernoulliNB|ComplementNB"
    "|KMeans|DBSCAN|AgglomerativeClustering"
    "|PCA|TruncatedSVD|NMF|LatentDirichletAllocation"
    "|TfidfVectorizer|CountVectorizer|HashingVectorizer"
    "|StandardScaler|MinMaxScaler|RobustScaler|MaxAbsScaler"
    "|ColumnTransformer|Pipeline|FeatureUnion"
    "|SelectKBest|SelectPercentile|VarianceThreshold|RFE"
    "|LassoCV|RidgeCV|ElasticNetCV"
)

# 算法缩写 → 完整名称映射
ALIAS_MAP: Dict[str, str] = {
    "xgb": "XGBClassifier",
    "lgb": "LGBMClassifier",
    "lgbm": "LGBMClassifier",
    "catboost": "CatBoostClassifier",
    "lr": "LogisticRegression",
    "rf": "RandomForestClassifier",
    "gbdt": "GradientBoostingClassifier",
    "gbt": "GradientBoostingClassifier",
    "gbm": "GradientBoostingClassifier",
    "svm": "SVC",
    "knn": "KNeighborsClassifier",
    "dt": "DecisionTreeClassifier",
    "mlp": "MLPClassifier",
}

# 已知竞赛列表（直接硬编码，避免每次读取 GitHub API）
COMPETITION_DIRS: List[str] = [
    "aiai-challenge",
    "americas-next-top-statistical-model",
    "box-plots-for-education",
    "clog-loss-alzheimers-research",
    "cloud-cover",
    "countable-care",
    "deep-chimpact-winners",
    "for-fun-competitions",
    "from-fog-nets-to-neural-nets",
    "goodnight-moon",
    "hakuna-madata",
    "hateful-memes",
    "image-similarity-challenge",
    "keeping-it-fresh",
    "kelp-wanted",
    "magnet-geomagnetic-field",
    "mars-spectrometry",
    "mars-spectrometry-gcms",
    "n-plus-one-fish",
    "naive-bees-classifier",
    "nasa-airathon",
    "nasa-airport-config",
    "nasa-airport-pushback",
    "open-ai-caribbean",
    "open-cities-ai-challenge",
    "overhead-geopose-challenge",
    "pale-blue-dot",
    "pose-bowl-spacecraft-challenge",
    "pover-t-tests",
    "poverty-prediction-challenge",
    "power-laws-anomalies",
    "power-laws-cold-start",
    "power-laws-forecasting",
    "power-laws-optimization",
    "prepare-adrd",
    "pri-matrix-factorization",
    "random-walk-of-the-penguins",
    "rinse-over-run",
    "senior-data-science",
    "snomed-ct-entity-linking",
    "snowcast-showdown",
    "stac-overflow",
    "the-biomassters",
    "tick-tick-bloom",
    "tissuenet-cervical-biopsies",
    "unsupervised-wisdom",
    "video-similarity-challenge",
    "visiomel-melanoma",
    "water-supply-forecast-rodeo",
    "wheres-whale-do",
    "wind-dependent-variables",
    "youth-mental-health",
]

# 解决方案目录命名模式
SOLUTION_DIR_PATTERNS = [
    r"1st[\s-]?[Pp]lace",
    r"2nd[\s-]?[Pp]lace",
    r"3rd[\s-]?[Pp]lace",
    r"4th[\s-]?[Pp]lace",
    r"5th[\s-]?[Pp]lace",
    r"[Pp]rize",
    r"[Bb]onus",
]

DRIVENDATA_ORG = "drivendataorg"
COMPETITION_WINNERS_REPO = f"{DRIVENDATA_ORG}/competition-winners"
GITHUB_API_BASE = "https://api.github.com"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CASH-KB-Builder/1.0)",
    "Accept": "application/vnd.github.v3+json",
}


# ============================================================
# HTTP 工具
# ============================================================

def _api_get(url: str, timeout: int = 15) -> Any:
    """执行 GitHub API GET 请求"""
    resp = requests.get(url, headers=HEADERS, timeout=timeout)
    if resp.status_code == 403 and "rate limit" in resp.text.lower():
        print("  [!] GitHub API rate limit exceeded, waiting...")
        import time
        time.sleep(60)
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _raw_get(url: str, timeout: int = 15) -> Optional[str]:
    """获取原始文件内容"""
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200:
            return resp.text
    except Exception:
        pass
    return None


# ============================================================
# 竞赛发现
# ============================================================

def list_competitions() -> List[Dict[str, str]]:
    """
    列出 competition-winners 仓库中的所有竞赛。

    返回:
        [{ "name": "box-plots-for-education", "repo": "drivendataorg/box-plots-for-education" }, ...]
    """
    # 从已知子模块列表构建
    competitions = []
    for name in COMPETITION_DIRS:
        competitions.append({
            "name": name,
            "repo": f"{DRIVENDATA_ORG}/{name}",
            "url": f"https://github.com/{DRIVENDATA_ORG}/{name}",
        })
    return competitions


def _fetch_readme_api(repo: str) -> Optional[str]:
    """通过 GitHub API 获取 README 内容"""
    try:
        url = f"{GITHUB_API_BASE}/repos/{repo}/readme"
        data = _api_get(url, timeout=15)
        if "content" in data and "encoding" in data and data["encoding"] == "base64":
            import base64
            return base64.b64decode(data["content"]).decode("utf-8")
    except Exception as e:
        print(f"  [!] API README fetch failed: {e}")
    return None


def get_competition_info_from_readme(repo: str) -> Dict[str, Any]:
    """
    从竞赛仓库的 README.md 中提取元数据。

    提取信息:
        - competition_name: 竞赛名称（# 标题）
        - competition_url: DrivenData 竞赛链接
        - competition_id: 竞赛数字 ID
        - evaluation_metric: 评价指标（从叙述中提取）
        - winners: 获奖者列表（含分数）
    """
    info: Dict[str, Any] = {
        "competition_name": "",
        "competition_url": "",
        "competition_id": None,
        "evaluation_metric": "",
        "metric_direction": "minimize",
        "winners": [],
    }

    text = _fetch_readme_api(repo)
    if not text:
        # 回退到 raw.githubusercontent.com
        for branch in ["main", "master"]:
            url = f"{GITHUB_RAW_BASE}/{repo}/{branch}/README.md"
            text = _raw_get(url, timeout=15)
            if text:
                break

    if not text:
        print(f"  [!] Cannot fetch README for {repo}")
        return info

    # 提取标题（# Title）
    title_m = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    if title_m:
        info["competition_name"] = title_m.group(1).strip()

    # 提取竞赛链接和 ID
    url_m = re.search(r"drivendata\.org/competitions/(\d+)", text)
    if url_m:
        info["competition_id"] = int(url_m.group(1))
        info["competition_url"] = f"https://www.drivendata.org/competitions/{info['competition_id']}/"

    # 提取评价指标
    info["evaluation_metric"] = _extract_metric_from_readme(text)

    # 提取获奖表格
    info["winners"] = _extract_winners_table(text)

    # 判断指标方向
    info["metric_direction"] = _determine_direction(info["winners"])

    return info


def _extract_metric_from_readme(text: str) -> str:
    """从 README 叙述中提取评价指标名称"""
    # 常见指标映射
    metric_keywords = {
        "Jaccard index": "Jaccard",
        "log loss": "LogLoss",
        "logloss": "LogLoss",
        "cross-entropy": "LogLoss",
        "w-MAPE": "wMAPE",
        "MAPE": "MAPE",
        "mean absolute percentage error": "MAPE",
        "RMSE": "RMSE",
        "root mean square": "RMSE",
        "MAE": "MAE",
        "mean absolute error": "MAE",
        "F1": "F1",
        "f1-score": "F1",
        "accuracy": "Accuracy",
        "AUC": "AUC",
        "ROC AUC": "AUC",
        "MSE": "MSE",
        "R²": "R2",
        "R-squared": "R2",
        "quadratic weighted kappa": "QWK",
        "Cohen": "QWK",
        "spearman correlation": "SpearmanCorrelation",
        "Pearson correlation": "PearsonCorrelation",
        "mean IoU": "MeanIoU",
        "IoU": "IoU",
        "intersection over union": "IoU",
    }

    text_lower = text.lower()

    # 优先查找 "Performance was evaluated" 附近的线索
    eval_section = ""
    for keyword in ["performance was evaluated", "evaluation metric", "scored on", "scored by", "metric called"]:
        idx = text_lower.find(keyword)
        if idx >= 0:
            eval_section = text[idx: idx + 500]
            break

    # 在评估描述中尝试匹配指标名称
    for keyword, metric_name in metric_keywords.items():
        if keyword.lower() in eval_section.lower() or keyword.lower() in text_lower:
            return metric_name

    # 尝试在 "Goal" 部分查找分类/回归类型词
    goal_section = ""
    for keyword in ["goal of the competition", "goal of this competition", "## goal"]:
        idx = text_lower.find(keyword)
        if idx >= 0:
            goal_section = text[idx: idx + 1000]
            break

    if "classification" in goal_section.lower():
        # 进一步判断是否为 multi-label（通常用 LogLoss 评价）
        if "multi-label" in goal_section.lower() or "multilabel" in goal_section.lower():
            return "LogLoss"
        return "LogLoss"
    if "regression" in goal_section.lower():
        return "RMSE"
    if "segmentation" in goal_section.lower():
        return "MeanIoU"
    if "detection" in goal_section.lower():
        return "MeanIoU"

    return "competition_score"


def _extract_winners_table(text: str) -> List[Dict[str, Any]]:
    """从 README 的 Winning Submissions 表格提取获奖者信息"""
    winners = []

    # 查找 Winning Submissions 之后的表格
    table_section = ""
    for header in ["winning submissions", "winning submissons", "leaderboard"]:
        idx = text.lower().find(header)
        if idx >= 0:
            table_section = text[idx:]
            break

    if not table_section:
        return winners

    # 匹配 Markdown 表格行 (可能带或不带前导 |, 可能带或不带尾随 |)
    # 格式: | 1 | team | score | score | summary |  或   1 | team | score | score | summary
    table_pattern = r"^\|?\s*(\d+(?:\s*\+\s*Bonus)?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(.*?)\s*\|?\s*$"
    for m in re.finditer(table_pattern, table_section, re.MULTILINE):
        try:
            place_str = m.group(1).strip()
            team = m.group(2).strip()
            public_score_str = m.group(3).strip()
            private_score_str = m.group(4).strip()
            summary = m.group(5).strip()

            place = 1
            place_m = re.search(r"\d+", place_str)
            if place_m:
                place = int(place_m.group())

            def parse_score(s):
                try:
                    return float(s)
                except ValueError:
                    return None

            winner = {
                "place": place,
                "team": team,
                "public_score": parse_score(public_score_str),
                "private_score": parse_score(private_score_str),
                "summary": summary,
            }
            winners.append(winner)
        except (IndexError, ValueError):
            continue

    return winners


def _determine_direction(winners: List[Dict[str, Any]]) -> str:
    """根据获奖表格判断指标方向"""
    if len(winners) < 2:
        return "minimize"
    scores = [w.get("public_score") for w in winners if w.get("public_score") is not None]
    if len(scores) < 2:
        return "minimize"
    # 第1名分数 < 第2名分数 → minimize（错误率类）
    # 第1名分数 > 第2名分数 → maximize（准确率类）
    return "minimize" if scores[0] < scores[1] else "maximize"


# ============================================================
# 竞赛代码提取
# ============================================================

def find_solution_dirs(repo: str) -> List[str]:
    """
    在竞赛仓库中查找解决方案目录（1st-place, 2nd-place, 3rd-place 等）。

    返回目录名称列表
    """
    for branch in ["main", "master"]:
        try:
            url = f"{GITHUB_API_BASE}/repos/{repo}/contents/"
            data = _api_get(url, timeout=10)
            if isinstance(data, list):
                solution_dirs = []
                for item in data:
                    if item["type"] == "dir":
                        name = item["name"]
                        for pattern in SOLUTION_DIR_PATTERNS:
                            if re.match(pattern, name):
                                solution_dirs.append(name)
                                break
                if solution_dirs:
                    return solution_dirs
        except Exception:
            continue
    return []


def find_python_files(repo: str, solution_dir: str, branch: str = "main") -> List[str]:
    """
    递归查找解决方案目录中的所有 Python 文件路径。

    返回文件路径列表（相对于仓库根目录）
    """
    py_files = []
    stack = [solution_dir]

    while stack:
        current = stack.pop()
        try:
            url = f"{GITHUB_API_BASE}/repos/{repo}/contents/{current}"
            data = _api_get(url, timeout=10)
            if not isinstance(data, list):
                continue
            for item in data:
                path = item["name"]
                full_path = f"{current}/{path}" if current != solution_dir else f"{solution_dir}/{path}"
                if item["type"] == "dir":
                    stack.append(full_path)
                elif item["type"] == "file" and path.endswith(".py"):
                    py_files.append(full_path)
        except Exception:
            continue

    return py_files


def fetch_python_file(repo: str, file_path: str) -> Optional[str]:
    """获取 Python 文件的原始内容"""
    for branch in ["main", "master"]:
        url = f"{GITHUB_RAW_BASE}/{repo}/{branch}/{file_path}"
        content = _raw_get(url, timeout=10)
        if content:
            return content
    return None


# ============================================================
# 算法提取
# ============================================================

def extract_algorithms_from_source(source: str) -> List[Dict[str, Any]]:
    """
    从 Python 源代码中提取算法配置。

    支持提取模式:
        1. GridSearchCV / RandomizedSearchCV 搜索空间
        2. 直接构造: Model(param=value)
        3. **dict 运行时参数注入
        4. set_params() 调用

    返回:
        [{
            "algorithm": "XGBClassifier",
            "parameters": {"n_estimators": 300},
            "source_method": "direct_constructor",
            "grid_search_space": {"max_depth": [3, 5, 7]},
            "has_unpacking": False,
            "param_source": {"n_estimators": "direct"},
        }, ...]
    """
    results = []

    # --- 步骤 1: GridSearch / RandomizedSearch ---
    results.extend(_extract_grid_search(source))

    # --- 步骤 2: 直接构造 + **dict ---
    results.extend(_extract_direct_constructor(source))

    # --- 步骤 3: set_params ---
    # 需要先建立变量名→算法映射
    variable_to_algo = _build_variable_map(source)
    results.extend(_extract_set_params(source, variable_to_algo))

    return results


# ---------- 辅助: 建立变量名 → 算法名映射 ----------

def _build_variable_map(source: str) -> Dict[str, str]:
    """建立变量名到算法名的映射"""
    var_map: Dict[str, str] = {}
    for m in re.finditer(
        rf"(\w+)\s*=\s*({ALGORITHM_NAMES})\s*\(", source
    ):
        var_name = m.group(1)
        algo_name = m.group(2)
        var_map[var_name] = algo_name

    # 添加缩写映射 (e.g., model = xgb.XGBClassifier() → var "model" → "XGBClassifier")
    for m in re.finditer(
        rf"(\w+)\s*=\s*(?:[\w.]+\.)?({ALGORITHM_NAMES})\s*\(", source
    ):
        var_name = m.group(1)
        algo_name = m.group(2)
        if var_name not in var_map:
            var_map[var_name] = algo_name

    return var_map


# ---------- 提取模式 1: GridSearchCV / RandomizedSearchCV ----------

def _extract_grid_search(source: str) -> List[Dict[str, Any]]:
    """提取 GridSearchCV / RandomizedSearchCV 配置""" ""
    results = []

    patterns = [
        r"(?:GridSearchCV|RandomizedSearchCV|HalvingGridSearchCV|HalvingRandomSearchCV)\s*\(([^)]*(?:\([^)]*\)[^)]*)*)\)",
        r"(?:GridSearchCV|RandomizedSearchCV)\s*\(\s*([^)]*?)\s*\)",
    ]

    for pattern in patterns:
        for m in re.finditer(pattern, source, re.DOTALL):
            try:
                algo_info = _parse_grid_search_call(m.group(1))
                if algo_info:
                    results.append(algo_info)
            except Exception:
                continue

    return results


def _parse_grid_search_call(args_str: str) -> Optional[Dict[str, Any]]:
    """解析 GridSearchCV(estimator, param_grid, ...) 的参数"""
    estimator = None
    param_grid_raw = None

    # 提取 estimator
    est_m = re.search(r"estimator\s*=\s*(\w+(?:\.\w+)?)\s*\(", args_str)
    if est_m:
        estimator = est_m.group(1)
    else:
        # 第一个参数可能是 estimator
        first_m = re.search(r"^\s*(\w+(?:\.\w+)?)\s*\(", args_str)
        if first_m:
            estimator = first_m.group(1)

    if not estimator:
        return None

    # 映射缩写到完整名称
    algo_name = ALIAS_MAP.get(estimator.lower(), estimator)

    # 提取 param_grid
    for key in ["param_grid", "param_distributions", "params", "grid"]:
        pg_m = re.search(rf"{key}\s*=\s*(\{{.+?\}})\s*[,)]", args_str, re.DOTALL)
        if pg_m:
            param_grid_raw = pg_m.group(1)
            break

    if not param_grid_raw:
        return None

    grid_space = _parse_param_grid(param_grid_raw)
    if not grid_space:
        return None

    return {
        "algorithm": algo_name,
        "parameters": {},
        "source_method": "grid_search_cv",
        "grid_search_space": grid_space,
        "has_unpacking": False,
        "param_source": {k: "grid_searched" for k in grid_space},
    }


def _parse_param_grid(grid_raw: str) -> Dict[str, list]:
    """解析参数字典字符串为 {param_name: [values]}"""
    result: Dict[str, list] = {}

    # 匹配 "key": [values] 或 "key": (values) 模式
    for m in re.finditer(
        r'"([^"]+)"\s*:\s*(\[.*?\]|\(.*?\)|np\.\w+\([^)]*\))', grid_raw, re.DOTALL
    ):
        param_name = m.group(1)
        value_str = m.group(2)

        # 尝试提取列表/元组中的值
        values = _extract_list_values(value_str)
        if values:
            result[param_name] = values

    return result


def _extract_list_values(value_str: str) -> list:
    """从字符串表示中提取列表值"""
    values = []

    # 数值类型
    for v in re.finditer(r"[-+]?\d+\.?\d*(?:e[+-]?\d+)?", value_str.replace("np.", "")):
        raw = v.group()
        try:
            if "." in raw or "e" in raw.lower():
                values.append(float(raw))
            else:
                values.append(int(raw))
        except ValueError:
            continue

    # 字符串类型
    for v in re.finditer(r"'([^']*)'|\"([^\"]*)\"", value_str):
        values.append(v.group(1) or v.group(2))

    # None / True / False
    for v in re.finditer(r"\b(None|True|False)\b", value_str):
        if v.group(1) == "None":
            values.append(None)
        elif v.group(1) == "True":
            values.append(True)
        elif v.group(1) == "False":
            values.append(False)

    return values if values else []


# ---------- 提取模式 2: 直接构造函数调用 ----------

def _extract_direct_constructor(source: str) -> List[Dict[str, Any]]:
    """提取 Model(param=value, ...) 直接构造模式"""
    results = []

    # 匹配: Model(param=value, param2=value2)
    pattern = rf"({ALGORITHM_NAMES})\s*\(([^()]*(?:\([^()]*\)[^()]*?)*)\)"
    seen = set()

    for m in re.finditer(pattern, source, re.DOTALL):
        algo_name = m.group(1)
        params_str = m.group(2)

        # 去重
        key = f"{algo_name}:{params_str[:50]}"
        if key in seen:
            continue
        seen.add(key)

        # 检查是否包含 **dict 解包
        has_unpacking = bool(re.search(r"\*\*\w+", params_str))

        # 提取命名参数
        params = {}
        param_source = {}

        for pm in re.finditer(r'(\w+)\s*=\s*([^,)]+(?:\([^)]*\)[^,)]*)*)', params_str):
            param_name = pm.group(1)
            param_value_str = pm.group(2).strip()

            # 跳过 Python 关键字参数（如 self）
            if param_name in ("self", "cls"):
                continue

            value = _parse_param_value(param_value_str)
            if value is not None:
                params[param_name] = value
                param_source[param_name] = "direct"

        if params or has_unpacking:
            # 过滤 GridSearchCV 等非算法调用
            if algo_name in ("GridSearchCV", "RandomizedSearchCV",
                             "HalvingGridSearchCV", "HalvingRandomSearchCV"):
                continue

            results.append({
                "algorithm": algo_name,
                "parameters": params,
                "source_method": "direct_constructor",
                "grid_search_space": {},
                "has_unpacking": has_unpacking,
                "param_source": param_source,
            })

    return results


def _parse_param_value(value_str: str) -> Any:
    """解析参数字符串为 Python 值"""
    value_str = value_str.strip()

    if value_str == "None":
        return None
    if value_str == "True":
        return True
    if value_str == "False":
        return False

    # 数字
    try:
        if "." in value_str or "e" in value_str.lower():
            return float(value_str)
        return int(value_str)
    except ValueError:
        pass

    # 字符串字面量
    str_m = re.match(r"""^'([^']*)'$""", value_str)
    if str_m:
        return str_m.group(1)
    str_m = re.match(r'''^"([^"]*)"$''', value_str)
    if str_m:
        return str_m.group(1)

    # 列表
    if value_str.startswith("[") and value_str.endswith("]"):
        return f"list:{value_str}"

    # 字典
    if value_str.startswith("{") and value_str.endswith("}"):
        return f"dict:{value_str[:50]}..."

    # 表达式或变量引用
    if re.match(r"^[a-zA-Z_]\w*$", value_str):
        return f"var:{value_str}"

    return f"expr:{value_str[:30]}"


# ---------- 提取模式 3: set_params() ----------

def _extract_set_params(source: str, variable_to_algo: Dict[str, str]) -> List[Dict[str, Any]]:
    """提取 .set_params(...) 调用"""
    results = []

    # 方式 A: 算法名.set_params(...)
    for m in re.finditer(
        rf"({ALGORITHM_NAMES})[^()]*?\.set_params\(([^)]*)\)", source, re.DOTALL
    ):
        algo_name = m.group(1)
        params_str = m.group(2)
        params = _parse_set_params_args(params_str)
        if params:
            results.append({
                "algorithm": algo_name,
                "parameters": params,
                "source_method": "set_params",
                "grid_search_space": {},
                "has_unpacking": False,
                "param_source": {k: "set_params" for k in params},
            })

    # 方式 B: 变量.set_params(...) → 关联回算法
    for m in re.finditer(r"(\w+)\.set_params\(([^)]*)\)", source, re.DOTALL):
        var_name = m.group(1)
        params_str = m.group(2)
        params = _parse_set_params_args(params_str)
        if params and var_name in variable_to_algo:
            results.append({
                "algorithm": variable_to_algo[var_name],
                "parameters": params,
                "source_method": "set_params",
                "grid_search_space": {},
                "has_unpacking": False,
                "param_source": {k: "set_params" for k in params},
            })
        elif params and var_name in ALIAS_MAP:
            results.append({
                "algorithm": ALIAS_MAP[var_name],
                "parameters": params,
                "source_method": "set_params",
                "grid_search_space": {},
                "has_unpacking": False,
                "param_source": {k: "set_params" for k in params},
            })

    return results


def _parse_set_params_args(args_str: str) -> Dict[str, Any]:
    """解析 set_params(param=value, ...) 的参数"""
    params = {}
    for m in re.finditer(r"(\w+)\s*=\s*([^,)]+)", args_str):
        param_name = m.group(1)
        value_str = m.group(2).strip()
        value = _parse_param_value(value_str)
        if value is not None:
            params[param_name] = value
    return params


# ============================================================
# 竞赛完整信息提取
# ============================================================

def get_competition_full_info(competition_name: str) -> Dict[str, Any]:
    """
    获取竞赛完整信息，包括元数据 + 解决方案代码中的算法。

    参数:
        competition_name: 竞赛目录名称 (如 "box-plots-for-education")

    返回:
        {
            "competition_name": "...",
            "repo": "drivendataorg/...",
            "metadata": { ... },            # README 元数据
            "solutions": [
                {
                    "place": "1st-place",
                    "algorithms": [ ... ],   # 从代码提取的算法
                },
            ]
        }
    """
    repo = f"{DRIVENDATA_ORG}/{competition_name}"
    result: Dict[str, Any] = {
        "competition_name": competition_name,
        "repo": repo,
        "metadata": {},
        "solutions": [],
    }

    print(f"[*] Fetching metadata for {competition_name}...")
    result["metadata"] = get_competition_info_from_readme(repo)

    print(f"[*] Finding solution directories...")
    solution_dirs = find_solution_dirs(repo)
    if not solution_dirs:
        print(f"  [-] No solution directories found")
        return result

    print(f"  [+] Found: {solution_dirs}")

    for sol_dir in solution_dirs:
        print(f"  [*] Extracting from {sol_dir}...")
        py_files = find_python_files(repo, sol_dir)
        if not py_files:
            print(f"    [-] No Python files found")
            continue

        print(f"    [+] Python files: {py_files}")

        all_algorithms = []
        for py_file in py_files:
            content = fetch_python_file(repo, py_file)
            if not content:
                continue

            algorithms = extract_algorithms_from_source(content)
            if algorithms:
                for alg in algorithms:
                    alg["source_file"] = py_file
                    all_algorithms.append(alg)

        if all_algorithms:
            result["solutions"].append({
                "place": sol_dir,
                "algorithms": all_algorithms,
            })

    return result


def batch_extract(limit: int = 10) -> List[Dict[str, Any]]:
    """批量提取多个竞赛信息"""
    competitions = list_competitions()
    results = []

    for i, comp in enumerate(competitions[:limit]):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{limit}] Processing: {comp['name']}")
        print(f"{'='*60}")

        try:
            info = get_competition_full_info(comp["name"])
            results.append(info)

            # 控制台摘要
            n_solutions = len(info["solutions"])
            n_algorithms = sum(
                len(s["algorithms"]) for s in info["solutions"]
            )
            print(f"  => {n_solutions} solutions, {n_algorithms} algorithms extracted")
        except Exception as e:
            print(f"  [!] Error: {e}")
            traceback.print_exc()

    return results


def scan_competitions() -> List[Dict[str, Any]]:
    """
    扫描所有竞赛，收集基本元数据（不提取代码）。
    用于快速获取竞赛概览。
    """
    competitions = list_competitions()
    results = []

    for comp in competitions:
        print(f"[*] Scanning {comp['name']}...")
        try:
            repo = comp["repo"]
            metadata = get_competition_info_from_readme(repo)
            solution_dirs = find_solution_dirs(repo)

            n_py = 0
            for sol_dir in solution_dirs:
                py_files = find_python_files(repo, sol_dir)
                n_py += len(py_files)

            results.append({
                "name": comp["name"],
                "repo": repo,
                "competition_name": metadata.get("competition_name", ""),
                "competition_id": metadata.get("competition_id"),
                "evaluation_metric": metadata.get("evaluation_metric", ""),
                "metric_direction": metadata.get("metric_direction", "minimize"),
                "n_solution_dirs": len(solution_dirs),
                "n_python_files": n_py,
                "n_winners": len(metadata.get("winners", [])),
            })
        except Exception as e:
            print(f"  [!] Error: {e}")
            results.append({
                "name": comp["name"],
                "error": str(e),
            })

    return results


# ============================================================
# JSON 输出工具
# ============================================================

def save_results(data: Any, filepath: str):
    """保存结果为 JSON 文件"""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[+] Saved to {filepath}")


def print_summary(data: Dict[str, Any]):
    """打印竞赛信息的可读摘要"""
    meta = data.get("metadata", {})
    print(f"\n{'='*60}")
    print(f"Competition: {meta.get('competition_name', 'N/A')}")
    print(f"URL: {meta.get('competition_url', 'N/A')}")
    print(f"Metric: {meta.get('evaluation_metric', 'N/A')}")
    print(f"Direction: {meta.get('metric_direction', 'N/A')}")
    print(f"Repo: {data.get('repo', 'N/A')}")

    if meta.get("winners"):
        print(f"\nWinners:")
        for w in meta["winners"]:
            print(f"  #{w['place']}: {w['team']} (public={w.get('public_score')}, private={w.get('private_score')})")

    solutions = data.get("solutions", [])
    if solutions:
        print(f"\nSolutions ({len(solutions)}):")
        for sol in solutions:
            algs = sol.get("algorithms", [])
            print(f"  {sol['place']} ({len(algs)} algorithms):")
            for alg in algs:
                params = alg.get("parameters", {})
                params_str = ", ".join(f"{k}={v}" for k, v in list(params.items())[:5])
                if len(params) > 5:
                    params_str += f" ... (+{len(params)-5})"
                print(f"    - {alg['algorithm']}: {params_str}")
    print(f"{'='*60}")


# ============================================================
# CLI 入口
# ============================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="DrivenData 竞赛数据获取工具",
    )
    parser.add_argument(
        "--mode", type=str, default="list",
        choices=["list", "info", "extract", "batch", "scan"],
        help="操作模式",
    )
    parser.add_argument(
        "--competition", type=str, default="",
        help="竞赛目录名称 (如 box-plots-for-education)",
    )
    parser.add_argument(
        "--limit", type=int, default=10,
        help="批量处理数量上限",
    )
    parser.add_argument(
        "--output", type=str, default="",
        help="输出 JSON 文件路径",
    )

    args = parser.parse_args()

    if args.mode == "list":
        comps = list_competitions()
        print(f"\nTotal competitions: {len(comps)}\n")
        for i, c in enumerate(comps, 1):
            print(f"  {i:3d}. {c['name']}")
        print()

    elif args.mode == "info":
        if not args.competition:
            print("[-] --competition is required for info mode")
            return
        comp = args.competition.replace(" ", "-").lower()
        meta = get_competition_info_from_readme(f"{DRIVENDATA_ORG}/{comp}")
        print(json.dumps(meta, indent=2, ensure_ascii=False))

    elif args.mode == "extract":
        if not args.competition:
            print("[-] --competition is required for extract mode")
            return
        comp = args.competition.replace(" ", "-").lower()
        result = get_competition_full_info(comp)
        print_summary(result)
        if args.output:
            save_results(result, args.output)

    elif args.mode == "batch":
        results = batch_extract(limit=args.limit)
        if args.output:
            save_results(results, args.output)

    elif args.mode == "scan":
        results = scan_competitions()
        print(f"\nScan Results ({len(results)} competitions):\n")
        for r in results:
            if "error" in r:
                print(f"  [ERR] {r['name']}: {r['error']}")
            else:
                print(f"  {r['name']:40s} | metric={r['evaluation_metric']:20s} | dirs={r['n_solution_dirs']} | py={r['n_python_files']}")
        if args.output:
            save_results(results, args.output)


if __name__ == "__main__":
    main()
