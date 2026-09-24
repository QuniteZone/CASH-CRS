"""
天池 (Tianchi) 竞赛数据获取模块。

由于天池没有公开 REST API，本模块采用以下策略获取数据：
  1. 网页搜索 → 竞赛元数据（名称、评价指标等）
  2. GitHub 搜索 → 竞赛解决方案（算法 + 参数）
  3. 代码提取 → 从 Python 源码中提取算法与配置
  4. 手动录入 → 支持结构化 JSON 输入

依赖:
  - requests, beautifulsoup4, lxml  (网页解析)
  - gh (GitHub CLI，可选，用于 GitHub 搜索)
"""

import json
import os
import re
import sys
import tempfile
import subprocess
from typing import Any, Dict, List, Optional

try:
    import requests
except ImportError:
    requests = None  # type: ignore

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None  # type: ignore

# ============================================================
# 1. 全局配置
# ============================================================

# 需要提取的算法名称列表（与 KaggleTask 保持一致）
ALGORITHM_NAMES = (
    # sklearn
    "RandomForestClassifier|RandomForestRegressor|"
    "LogisticRegression|"
    "GradientBoostingClassifier|GradientBoostingRegressor|"
    "SVC|SVR|NuSVC|NuSVR|"
    "KNeighborsClassifier|KNeighborsRegressor|"
    "DecisionTreeClassifier|DecisionTreeRegressor|"
    "MLPClassifier|MLPRegressor|"
    "Ridge|Lasso|ElasticNet|LinearRegression|"
    "AdaBoostClassifier|BaggingClassifier|ExtraTreesClassifier|"
    # xgboost
    "XGBClassifier|XGBRegressor|"
    # lightgbm
    "LGBMClassifier|LGBMRegressor|"
    # catboost
    "CatBoostClassifier|CatBoostRegressor"
)

# 超参数值提取（单行参数）
PARAM_VALUE_PATTERN = re.compile(r"(\w+)\s*[=:]\s*([^,)\]]+)")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

# ============================================================
# 2. 竞赛元数据获取（网页搜索）
# ============================================================

# 已知的天池表格类竞赛（手工整理，作为种子数据）
KNOWN_COMPETITIONS: List[Dict[str, Any]] = [
    {
        "id": "532104",
        "name": "天池新人赛——快来定义你心中的风险控制",
        "name_en": "Tianchi Newcomer - Risk Control",
        "type": "金融风控",
        "year": 2024,
        "evaluation_metric": "F1-Score",
        "category": "classification",
        "description": "金融风控分类任务",
        "url": "https://tianchi.aliyun.com/competition/entrance/532104/information",
    },
    {
        "id": "532099",
        "name": "电商推荐算法大赛",
        "name_en": "E-commerce Recommendation",
        "type": "推荐系统",
        "year": 2024,
        "evaluation_metric": "F1-Score",
        "category": "recommendation",
        "description": "电商推荐算法竞赛",
        "url": "https://tianchi.aliyun.com/competition/entrance/532099/information",
    },
    {
        "id": "532107",
        "name": "药物分子性质预测",
        "name_en": "Molecular Property Prediction",
        "type": "药物研发",
        "year": 2024,
        "evaluation_metric": "RMSE",
        "category": "regression",
        "description": "药物分子多任务回归预测",
        "url": "https://tianchi.aliyun.com/competition/entrance/532107/information",
    },
]


def search_competitions_web(query: str = "天池大赛 表格数据 竞赛 2024") -> List[Dict[str, Any]]:
    """
    通过网页搜索获取天池竞赛信息。

    参数:
        query: 搜索关键词

    返回:
        竞赛信息列表
    """
    if not requests:
        print("[警告] requests 未安装，返回已知竞赛列表")
        return KNOWN_COMPETITIONS

    results = list(KNOWN_COMPETITIONS)  # 以已知数据为基础

    # 尝试从 Tianchi 公开页面获取竞赛列表信息
    try:
        urls_to_check = [
            "https://tianchi.aliyun.com/competition/activeList",
        ]

        for url in urls_to_check:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                continue

            # 查找页面中的竞赛 ID 和名称
            entrance_ids = set(re.findall(r'/entrance/(\d+)', resp.text))
            for cid in entrance_ids:
                # 检查是否已经存在
                if any(c.get("id") == cid for c in results):
                    continue
                results.append({
                    "id": cid,
                    "name": f"天池竞赛_{cid}",
                    "url": f"https://tianchi.aliyun.com/competition/entrance/{cid}/information",
                    "source": "tianchi_web",
                })
    except Exception as e:
        print(f"[警告] 访问天池网站失败: {e}")

    return results


# ============================================================
# 3. GitHub 解决方案搜索
# ============================================================

def search_github_solutions(
    query: str = "tianchi competition",
    max_results: int = 15,
) -> List[Dict[str, Any]]:
    """
    搜索 GitHub 上天池竞赛相关的仓库。

    参数:
        query: 搜索关键词（如 "tianchi competition", "天池 竞赛"）
        max_results: 最大结果数

    返回:
        仓库信息列表
    """
    repos = []

    # 尝试用 gh CLI 搜索
    try:
        result = subprocess.run(
            ["gh", "search", "repos", query, "--limit", str(max_results),
             "--json", "nameWithOwner,description,url,stargazerCount,primaryLanguage"],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            data = json.loads(result.stdout)
            for item in data:
                repos.append({
                    "repo": item.get("nameWithOwner", ""),
                    "url": item.get("url", ""),
                    "description": item.get("description", ""),
                    "stars": item.get("stargazerCount", 0),
                    "language": item.get("primaryLanguage", {}).get("name", ""),
                    "source": "github",
                })
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
        print(f"[信息] gh CLI 不可用或出错: {e}")

    # 尝试用 GitHub API
    if len(repos) < max_results and requests:
        try:
            api_url = "https://api.github.com/search/repositories"
            params = {
                "q": f"{query} language:python",
                "sort": "stars",
                "per_page": min(max_results - len(repos), 10),
            }
            resp = requests.get(api_url, params=params, headers={
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "CASH-KB-Builder",
            }, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                for item in data.get("items", []):
                    repo_name = item.get("full_name", "")
                    if any(r["repo"] == repo_name for r in repos):
                        continue
                    repos.append({
                        "repo": repo_name,
                        "url": item.get("html_url", ""),
                        "description": item.get("description", ""),
                        "stars": item.get("stargazers_count", 0),
                        "language": item.get("language", ""),
                        "source": "github_api",
                    })
        except Exception as e:
            print(f"[信息] GitHub API 请求失败: {e}")

    return repos[:max_results]


# ============================================================
# 4. 代码提取（复用 KaggleTask 的提取逻辑）
# ============================================================

def _extract_params_from_call(params_str: str) -> Dict[str, str]:
    """从构造函数参数字符串中提取 key=value"""
    params = {}
    for p_match in PARAM_VALUE_PATTERN.finditer(params_str):
        key = p_match.group(1).strip()
        if key in ("self", "cls", "estimator", "param_grid", "n_jobs", "cv", "scoring", "verbose", "n_iter"):
            continue
        if key.startswith("as "):
            continue
        val = p_match.group(2).strip().rstrip(",").rstrip(")")
        if len(key) > 60 or len(val) > 200:
            continue
        params[key] = val
    return params


def _extract_grid_search_spaces(source: str) -> Dict[str, Dict[str, list]]:
    """提取 GridSearchCV / RandomizedSearchCV 的 param_grid 定义"""
    grid_spaces = {}
    for m in re.finditer(
        r"(?P<var>(?:param_grid|(?:[a-zA-Z]\w*_grid)))\s*=\s*\{",
        source,
    ):
        var_name = m.group("var")
        start = m.end()
        depth = 1
        pos = start
        while pos < len(source) and depth > 0:
            c = source[pos]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            dict_body = source[start:pos - 1]
            params: Dict[str, list] = {}
            for item in re.finditer(r"'(\w+)'\s*:\s*\[([^\]]+)\]", dict_body):
                p_name = item.group(1)
                vals_str = item.group(2)
                vals = [v.strip().strip("'\"") for v in vals_str.split(",") if v.strip()]
                params[p_name] = vals
            if params:
                grid_spaces[var_name] = params
    return grid_spaces


def extract_algorithms(source: str) -> List[Dict[str, Any]]:
    """
    从 Python 源码中提取算法及超参数。

    支持:
    - 多行构造函数参数
    - GridSearchCV 搜索空间
    - set_params() 调用
    - **dict 解包注入
    """
    results = []
    found_algorithms: List[Dict[str, Any]] = []

    # 提取 Grid Search 搜索空间
    grid_spaces = _extract_grid_search_spaces(source)

    # 提取 grid = { "ModelName": grid_var } 映射
    grid_mapping: Dict[str, str] = {}
    for m in re.finditer(r'(?<!\w)grid\s*=\s*\{(.*?)\}', source, re.DOTALL):
        body = m.group(1)
        for item in re.finditer(r'"(\w+)"\s*:\s*(\w+)', body):
            model_name = item.group(1)
            grid_var = item.group(2)
            grid_mapping[model_name] = grid_var

    # 匹配构造函数调用
    algo_pattern = re.compile(rf"({ALGORITHM_NAMES})\s*\(")

    for m in algo_pattern.finditer(source):
        algo = m.group(1)

        # 跳过 import 行
        line_start = source.rfind("\n", 0, m.start()) + 1
        line_end = source.find("\n", m.start())
        full_line = source[line_start:line_end] if line_end > 0 else source[line_start:]
        if "import" in full_line and algo in full_line.split("import")[-1]:
            continue

        # 提取参数 (支持多行)
        real_paren = source.find("(", m.start())
        if real_paren < 0:
            continue
        depth = 1
        pos = real_paren + 1
        while pos < len(source) and depth > 0:
            c = source[pos]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            pos += 1
        if depth != 0:
            continue

        params_str = source[real_paren + 1: pos - 1]
        params = _extract_params_from_call(params_str)
        has_unpack = "**" in params_str

        # 关联 grid search
        grid_associated = None
        for model_key, grid_var in grid_mapping.items():
            if algo.lower().startswith(model_key.lower()):
                grid_associated = grid_var
                break

        found_algorithms.append({
            "algorithm": algo,
            "parameters": params,
            "parameter_count": len(params),
            "has_unpacking": has_unpack,
            "grid_search_space_var": grid_associated,
            "grid_search_space": grid_spaces.get(grid_associated, {}) if grid_associated else {},
            "param_source": _classify_param_source(params_str, has_unpack),
        })

    # 提取 set_params() 调用
    # 方式A: 匹配 算法名.set_params(...) — 算法名直接调用
    # 方式B: 匹配 变量.set_params(...) — 通过变量引用调用，需关联回算法
    set_params_map: Dict[str, Dict] = {}
    variable_to_algo: Dict[str, str] = {}

    # 先建立变量名 → 算法名的映射（从构造函数赋值中推断）
    for m in re.finditer(
        rf"(\w+)\s*=\s*({ALGORITHM_NAMES})\s*\(",
        source,
    ):
        var_name = m.group(1)
        algo_name = m.group(2)
        if var_name not in ("model", "clf", "gs", "grid_search") or var_name not in variable_to_algo:
            variable_to_algo[var_name] = algo_name

    # 方式A: 算法名.set_params(...)
    for m in re.finditer(
        rf"({ALGORITHM_NAMES})[^()]*?\.set_params\(([^)]*)\)",
        source, re.DOTALL,
    ):
        algo = m.group(1)
        params = _extract_params_from_call(m.group(2))
        if params:
            if algo not in set_params_map:
                set_params_map[algo] = {}
            set_params_map[algo].update(params)

    # 方式B: 变量.set_params(...) → 关联回算法
    for m in re.finditer(
        r"(\w+)\.set_params\(([^)]*)\)",
        source, re.DOTALL,
    ):
        var_name = m.group(1)
        params = _extract_params_from_call(m.group(2))
        if params and var_name in variable_to_algo:
            algo = variable_to_algo[var_name]
            if algo not in set_params_map:
                set_params_map[algo] = {}
            set_params_map[algo].update(params)

    for fa in found_algorithms:
        algo = fa["algorithm"]
        if algo in set_params_map:
            fa["parameters"].update(set_params_map[algo])
            fa["parameter_count"] = len(fa["parameters"])
            fa["set_params_found"] = set_params_map[algo]

    # 去重
    dedup_map: Dict[str, Dict[str, Any]] = {}
    for fa in found_algorithms:
        algo = fa["algorithm"]
        if algo not in dedup_map:
            dedup_map[algo] = fa
        else:
            existing = dedup_map[algo]
            if fa.get("has_unpacking") and not existing.get("has_unpacking"):
                dedup_map[algo] = fa
            elif fa.get("grid_search_space") and not existing.get("grid_search_space"):
                existing["grid_search_space"] = fa["grid_search_space"]
                existing["grid_search_space_var"] = fa["grid_search_space_var"]
            if len(fa.get("parameters", {})) > len(existing.get("parameters", {})):
                existing["parameters"].update(fa["parameters"])
                existing["parameter_count"] = len(existing["parameters"])

    results = list(dedup_map.values())
    return results


def _classify_param_source(params_str: str, has_unpack: bool) -> Dict[str, str]:
    """标记每个参数的来源"""
    explicit = set()
    for m in PARAM_VALUE_PATTERN.finditer(params_str):
        explicit.add(m.group(1).strip())

    classification: Dict[str, str] = {}
    for p in explicit:
        classification[p] = "constructor"
    if has_unpack:
        classification["**dict"] = "unpacked_runtime"
    return classification


def extract_scores(source: str) -> List[Dict[str, str]]:
    """从源码中提取得分/评估指标"""
    score_items = []

    # 模式1: cv_score = 0.83
    for m in re.finditer(
        r"(?:cv[_ ]?score|valid[_ ]?score|test[_ ]?score|accuracy|auc|f1|roc_auc)"
        r"\s*[=:]\s*([0-9]+\.?[0-9]*)",
        source, re.IGNORECASE
    ):
        score_items.append({
            "type": "direct_assignment",
            "value": m.group(1),
            "context": source[max(0, m.start()-20):m.end()+10],
        })

    # 模式2: print 输出中的得分
    for m in re.finditer(
        r"(?:accuracy|score|auc|f1|rmse)[^0-9]*?[:=][^0-9]*?([0-9]+\.[0-9]{3,})",
        source, re.IGNORECASE,
    ):
        score_items.append({
            "type": "print_output",
            "value": m.group(1),
            "context": source[max(0, m.start()-40):m.end()],
        })

    # 模式3: cross_val_score / best_score_
    for m in re.finditer(r"(clf|gs|grid_search|model)\.best_score_", source):
        score_items.append({
            "type": "gridsearch_best_score",
            "value": f"{m.group(1)}.best_score_",
        })

    return score_items


def extract_from_repo_files(file_paths: List[str]) -> List[Dict[str, Any]]:
    """
    从本地代码文件列表中提取算法和参数。

    参数:
        file_paths: Python 文件路径列表

    返回:
        算法提取结果列表
    """
    all_algorithms = []
    all_scores = []

    for fp in file_paths:
        if not os.path.isfile(fp):
            continue
        if not fp.endswith(".py"):
            continue
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                source = f.read()
        except Exception:
            continue

        algorithms = extract_algorithms(source)
        scores = extract_scores(source)
        all_algorithms.extend(algorithms)
        all_scores.extend(scores)

    return {
        "algorithms": all_algorithms,
        "scores": all_scores,
        "total_algorithms": len(all_algorithms),
        "total_scores": len(all_scores),
    }


def extract_from_github_repo(repo_url: str) -> Dict[str, Any]:
    """
    从 GitHub 仓库中克隆代码并提取算法和参数。

    参数:
        repo_url: GitHub 仓库 URL

    返回:
        提取结果，包含算法、参数、得分信息
    """
    # 提取 repo 标识
    repo_match = re.match(r"(?:https?://github\.com/)?([^/]+/[^/]+?)(?:\.git)?(?:/.*)?$", repo_url)
    if not repo_match:
        return {"error": f"无法解析仓库 URL: {repo_url}", "algorithms": [], "scores": []}

    repo_path = repo_match.group(1)
    repo_name = repo_path.replace("/", "_")

    # 创建临时目录
    tmp_dir = tempfile.mkdtemp(prefix=f"tianchi_{repo_name}_")
    clone_path = os.path.join(tmp_dir, "repo")

    try:
        # 浅克隆 (只克隆最新代码)
        result = subprocess.run(
            ["git", "clone", "--depth", "1", f"https://github.com/{repo_path}.git", clone_path],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            return {"error": f"克隆失败: {result.stderr[:200]}", "algorithms": [], "scores": []}

        # 查找所有 Python 文件
        py_files = []
        for root, dirs, files in os.walk(clone_path):
            # 跳过 .git 目录
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules")]
            for f in files:
                if f.endswith(".py"):
                    py_files.append(os.path.join(root, f))

        # 提取算法
        result_data = extract_from_repo_files(py_files)

        # 去重算法（按名称合并）
        algo_map: Dict[str, Dict] = {}
        for a in result_data["algorithms"]:
            name = a["algorithm"]
            if name not in algo_map:
                algo_map[name] = a
            else:
                algo_map[name]["parameters"].update(a["parameters"])
                algo_map[name]["parameter_count"] = len(algo_map[name]["parameters"])
                if a.get("grid_search_space") and not algo_map[name].get("grid_search_space"):
                    algo_map[name]["grid_search_space"] = a["grid_search_space"]

        result_data["algorithms"] = list(algo_map.values())
        result_data["repo"] = repo_path
        result_data["py_files_found"] = len(py_files)
        result_data["clone_path"] = clone_path

        return result_data

    except Exception as e:
        return {"error": str(e), "algorithms": [], "scores": []}


# ============================================================
# 5. 手动数据输入支持
# ============================================================

def load_manual_data(filepath: str) -> List[Dict[str, Any]]:
    """
    从 JSON 文件加载手动整理的竞赛数据。

    JSON 格式:
    ```json
    [
        {
            "competition": "天池新人赛-金融风控",
            "metric": "F1-Score",
            "algorithm": "XGBClassifier",
            "parameters": {"n_estimators": 300, "max_depth": 6},
            "score": 0.85,
            "rank": 5,
            "total_teams": 500,
            "source_ref": "https://github.com/xxx/xxx",
            "author": "xxx"
        }
    ]
    """
    if not os.path.isfile(filepath):
        print(f"[错误] 文件不存在: {filepath}")
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        data = [data]

    print(f"[成功] 加载 {len(data)} 条手动录入数据")
    return data


# ============================================================
# 6. 主流程
# ============================================================

def get_competition_full_info(
    competition_name: str,
    download_solutions: bool = True,
    max_solutions: int = 5,
) -> Dict[str, Any]:
    """
    一站式获取竞赛完整信息。

    参数:
        competition_name: 竞赛名称
        download_solutions: 是否搜索并下载 GitHub 解决方案
        max_solutions: 最大解决方案数

    返回:
        竞赛完整信息
    """
    result: Dict[str, Any] = {
        "source": "Tianchi",
        "competition_name": competition_name,
        "competition_info": {},
        "github_solutions": [],
        "errors": [],
    }

    # 查找竞赛匹配的已知信息
    for known in KNOWN_COMPETITIONS:
        if known["name"] == competition_name or competition_name in known["name"]:
            result["competition_info"] = {
                "Platform": "Tianchi",
                "Competition_Name": known["name"],
                "Evaluation_Metric": known["evaluation_metric"],
                "Category": known["category"],
                "Source_Ref": known["url"],
            }
            break

    # 搜索并提取 GitHub 解决方案
    if download_solutions:
        try:
            repos = search_github_solutions(query=competition_name, max_results=max_solutions)
            for repo in repos:
                repo_url = repo.get("url", "")
                if not repo_url:
                    continue
                print(f"  处理仓库: {repo['repo']}")
                extracted = extract_from_github_repo(repo_url)
                if "error" in extracted and not extracted.get("algorithms"):
                    result["errors"].append(f"仓库 {repo['repo']}: {extracted['error']}")
                else:
                    result["github_solutions"].append({
                        "repo": repo["repo"],
                        "stars": repo["stars"],
                        "extracted": extracted,
                    })
        except Exception as e:
            result["errors"].append(f"GitHub 搜索失败: {e}")

    # 统计信息
    total_algos = sum(len(s["extracted"].get("algorithms", [])) for s in result["github_solutions"])
    result["summary"] = {
        "competitions_found": 1 if result["competition_info"] else 0,
        "github_repos_found": len(result["github_solutions"]),
        "algorithms_extracted": total_algos,
    }

    return result


def _save_output(output_path: Optional[str], data: Any) -> None:
    """保存输出到 JSON 文件"""
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n已保存至: {output_path}")


def demo() -> None:
    """快速演示"""
    print("=" * 60)
    print("天池 (Tianchi) 竞赛数据获取模块")
    print("=" * 60)

    # 1. 显示已知竞赛
    print("\n[竞赛] 已知天池竞赛：")
    for c in KNOWN_COMPETITIONS:
        print(f"  [{c['type']:12s}] {c['name']:<40s} 指标={c['evaluation_metric']}")
    print()

    # 2. 网页搜索
    print("[搜索] 搜索天池竞赛页面...")
    comps = search_competitions_web()
    print(f"  找到 {len(comps)} 个竞赛")

    # 3. GitHub 搜索
    print("\n[GitHub] 搜索 'tianchi competition' 相关仓库...")
    repos = search_github_solutions("tianchi competition", max_results=5)
    print(f"  找到 {len(repos)} 个相关仓库")
    for r in repos:
        print(f"  [{r.get('stars', 0)}★] {r['repo']}")

    print("\n---")
    print("提示: 使用 --mode 参数切换到其他功能。")


def main() -> None:
    """CLI 入口"""
    import argparse

    parser = argparse.ArgumentParser(description="天池竞赛数据获取工具")
    parser.add_argument("--mode", default="demo",
                        choices=["demo", "search", "github", "extract", "competition", "from-file"],
                        help="运行模式")
    parser.add_argument("--query", default="tianchi competition", help="搜索关键词")
    parser.add_argument("--repo", help="GitHub 仓库 URL")
    parser.add_argument("--competition", help="竞赛名称")
    parser.add_argument("--input", help="输入文件路径")
    parser.add_argument("--output", help="输出文件路径")
    parser.add_argument("--max-results", type=int, default=10, help="最大结果数")

    args = parser.parse_args()

    # ----- 演示模式 -----
    if args.mode == "demo":
        demo()

    # ----- 搜索竞赛 -----
    elif args.mode == "search":
        comps = search_competitions_web(args.query)
        print(f"\n找到 {len(comps)} 个竞赛:\n")
        for c in comps:
            print(f"  ID: {c.get('id', 'N/A')}")
            print(f"  名称: {c.get('name', 'N/A')}")
            print(f"  指标: {c.get('evaluation_metric', 'N/A')}")
            print(f"  URL: {c.get('url', 'N/A')}")
            print()
        _save_output(args.output, comps)

    # ----- GitHub 搜索 -----
    elif args.mode == "github":
        repos = search_github_solutions(args.query, args.max_results)
        print(f"\n找到 {len(repos)} 个仓库:\n")
        for r in repos:
            print(f"  [{r.get('stars', 0)}★] {r['repo']}")
            print(f"    描述: {r.get('description', 'N/A')[:80]}")
            print()
        _save_output(args.output, repos)

    # ----- 代码提取 -----
    elif args.mode == "extract":
        if not args.repo:
            print("错误：--repo 参数必填（GitHub 仓库 URL）")
            sys.exit(1)
        print(f"从仓库提取算法: {args.repo}")
        info = extract_from_github_repo(args.repo)
        print(f"\n算法 ({len(info.get('algorithms', []))}):")
        for alg in info.get("algorithms", []):
            p_str = ", ".join(f"{k}={v}" for k, v in list(alg["parameters"].items())[:5])
            gs = alg.get("grid_search_space", {})
            gs_str = "; ".join(f"{k}={list(v)[:3]}" for k, v in gs.items())
            print(f"  {alg['algorithm']}")
            if p_str:
                print(f"    参数: {p_str}")
            if gs_str:
                print(f"    Grid Search: {gs_str}")
        _save_output(args.output, info)

    # ----- 竞赛完整信息 -----
    elif args.mode == "competition":
        if not args.competition:
            print("错误：--competition 参数必填")
            sys.exit(1)
        info = get_competition_full_info(args.competition, max_solutions=args.max_results)
        print(f"\n=== {info['competition_name']} ===\n")
        if info["competition_info"]:
            ci = info["competition_info"]
            print(f"指标: {ci.get('Evaluation_Metric', 'N/A')}")
            print(f"分类: {ci.get('Category', 'N/A')}")
        print(f"\nGitHub 解决方案: {len(info['github_solutions'])} 个")
        for sol in info["github_solutions"]:
            print(f"  [{sol['stars']}★] {sol['repo']}")
            for alg in sol["extracted"].get("algorithms", []):
                print(f"    → {alg['algorithm']} ({alg['parameter_count']} 参数)")
        if info["errors"]:
            print(f"\n错误 ({len(info['errors'])}):")
            for e in info["errors"][:5]:
                print(f"  {e}")
        _save_output(args.output, info)

    # ----- 从文件加载 -----
    elif args.mode == "from-file":
        if not args.input:
            print("错误：--input 参数必填")
            sys.exit(1)
        data = load_manual_data(args.input)
        print(f"加载 {len(data)} 条记录")
        _save_output(args.output, data)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
