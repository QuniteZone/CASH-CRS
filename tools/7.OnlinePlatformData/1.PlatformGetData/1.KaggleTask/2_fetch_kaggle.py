"""
2_fetch_kaggle.py — 从Kaggle拉取表格竞赛数据，提取Top-K队伍的算法和配置

整体流程：
  1. 拉取Kaggle上所有表格类竞赛（全量分页爬取）
  2. 每个竞赛取排行榜Top-K队伍的Notebook
  3. 下载Notebook源码
  4. 用LLM从源码中提取：用了什么算法、参数是什么、得了多少分
  5. 输出JSON，供4_convert_schema.py转成CASH格式

数据流：
  Kaggle API → 竞赛列表+排行榜 → Notebook源码 → LLM提取 → JSON → 4_convert_schema.py

用法：
  # 完整运行（从上次断点继续）
  python 2_fetch_kaggle.py

  # 从零重新开始
  python 2_fetch_kaggle.py --fresh
"""
import json, os, re, sys, time, logging, copy
import requests
from openai import OpenAI

# 统一路径管理
from paths import (
    ensure_dirs, meta_path, log_path, notebooks_comp_dir, data_comp_dir,
    crawler_state_path, competitions_list_path,
    final_result_path, leaderboard_path, notebooks_list_path,
    extraction_path, notebook_source_path, data_files_path,
    API_BASE,
)

# ============================================================
# 日志配置（覆盖模式 "w"）
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

ensure_dirs()
_file_handler = logging.FileHandler(
    log_path("2_fetch_kaggle.log"),
    encoding="utf-8", mode="w")
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S"))
logger.addHandler(_file_handler)
logger.info("=" * 60)
logger.info("2_fetch_kaggle.py 启动 — 日志覆盖模式")
logger.info("=" * 60)

# ============================================================
# 配置区
# ============================================================
TOP_K = 10              # 每个竞赛保留多少个合格Notebook
MAX_COMPETITIONS = 0    # 0 = 不限量（全量爬取）
MIN_TEAMS = 50          # 最少多少支队伍参加的竞赛才要
USE_LLM = True          # 是否用LLM提取算法
MIN_PARAMS = 3          # 算法至少要有多少个超参数才保留

# ============================================================
# LLM 客户端
# ============================================================
os.environ["OPENAI_BASE_URL"] = "http://162.14.108.122:2503/v1"
# 使用前设置 OPENAI_API_KEY，SDK 自动从环境变量读取。
llm_client = OpenAI()

# ============================================================
# API 基础
# ============================================================

def get_token():
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token: return token
    path = os.path.expanduser("~/.kaggle/access_token")
    if os.path.isfile(path):
        with open(path) as f: return f.read().strip()
    raise ValueError("找不到Kaggle令牌")

def api_get(path, params=None):
    url = f"{API_BASE}/{path.lstrip('/')}"
    headers = {"Authorization": f"Bearer {get_token()}"}
    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()

# ============================================================
# 竞赛分类系统
# ============================================================
TABULAR = "tabular"
NON_TABULAR = "non_tabular"
UNSURE = "unsure"

NON_TABULAR_TAGS = frozenset({
    "nlp", "text", "text conversation", "languages",
    "computer vision", "image", "video", "audio", "speech",
    "object detection", "segmentation",
    "reinforcement learning", "games",
})

TABULAR_SIGNAL_KW = {
    "regression": 2.0, "classification": 2.0, "tabular": 2.0, "structured": 2.0,
    "beginner": 2.0, "getting-started": 2.0, "playground": 2.0,
    "house price": 1.5, "credit": 1.5, "loan": 1.5, "insurance": 1.5,
    "churn": 1.5, "fraud": 1.5, "default": 1.5, "risk": 1.5,
    "price": 1.0, "sales": 1.0, "revenue": 1.0, "demand": 1.0,
    "forecast": 1.0, "prediction": 1.0,
    "salary": 1.0, "income": 1.0, "customer": 1.0, "employee": 1.0,
    "student": 1.0, "medical": 1.0, "health": 1.0, "disease": 1.0,
    "diagnosis": 1.0, "bank": 1.0, "geology": 1.0, "biology": 1.0,
}

NON_TABULAR_SIGNAL_KW = {
    "image": -2.5, "vision": -2.5, "nlp": -2.5, "audio": -2.5,
    "speech": -2.5, "video": -2.5, "object detection": -2.5,
    "segmentation": -2.5, "translation": -2.5,
    "llm": -2.5, "language model": -2.5, "bert": -2.5,
    "reinforcement": -2.5, "game": -2.0,
    "language": -1.5, "text": -1.5, "dialogue": -1.5,
    "conversation": -1.5, "sentence": -1.5,
    "recommendation": -1.5, "generation": -1.5,
    "gan": -1.5, "diffusion": -1.5,
    "robot": -1.0, "music": -1.0, "sentiment": -1.0,
    "chess": -1.0, "pet": -1.0, "bird": -1.0, "plant": -1.0,
    "species": -1.0, "handwriting": -1.0, "ocr": -1.0,
    "face": -1.0, "pose": -1.0,
}

TABULAR_METRICS = frozenset({
    "accuracy", "rmse", "mae", "mse", "rmsle", "logloss",
    "log loss", "f1", "auc", "r2", "roc",
    "categorization accuracy", "mean squared error",
    "root mean squared error", "mean absolute error",
})


def _check_tabular_overrides(title, description, tags):
    t = title.lower()
    d = (description or "").lower()
    if "gan" in t and ("tabular" in t or "table" in d or "structured" in d):
        return True
    if "image" in t and any(kw in (t + d) for kw
                            in ["quality", "similarity", "retrieval", "score", "metric"]):
        return True
    tag_names = {t.get("name", "").lower() if isinstance(t, dict) else str(t).lower()
                 for t in (tags or [])}
    if "tabular" in tag_names:
        return True
    return False


def _check_non_tabular_overrides(title, description, tags):
    d = (description or "").lower()
    tag_names = {t.get("name", "").lower() if isinstance(t, dict) else str(t).lower()
                 for t in (tags or [])}
    if tag_names & NON_TABULAR_TAGS:
        return True
    if any(kw in d for kw in ["natural language", "computer vision",
                               "reinforcement learning", "multilingual text"]):
        return True
    return False


def _extract_tag_names(tags):
    if not tags: return []
    result = []
    for t in tags:
        if isinstance(t, dict):
            name = t.get("name", "") or t.get("nameNullable", "")
        elif isinstance(t, str):
            name = t
        else:
            continue
        if name: result.append(name)
    return result


def classify_competition(title, description, metric, tags):
    if _check_non_tabular_overrides(title, description, tags):
        return NON_TABULAR, "override: non-tabular rule matched"
    if _check_tabular_overrides(title, description, tags):
        return TABULAR, "override: tabular exception matched"
    t_lower = title.lower()
    d_lower = (description or "").lower()
    m_lower = (metric or "").lower()
    tag_names = [n.lower() for n in _extract_tag_names(tags)]
    if "tabular" in tag_names:
        return TABULAR, "tag='tabular'"
    for nt_tag in sorted(NON_TABULAR_TAGS):
        if nt_tag in tag_names:
            return NON_TABULAR, f"tag='{nt_tag}'"
    score = 0.0
    signals = []
    for kw, weight in TABULAR_SIGNAL_KW.items():
        if kw in t_lower:
            score += weight
            signals.append(f"T+{kw}({weight:+.1f})")
    for kw, weight in NON_TABULAR_SIGNAL_KW.items():
        if kw in t_lower:
            score += weight
            signals.append(f"T{kw}({weight:.1f})")
    for kw, weight in TABULAR_SIGNAL_KW.items():
        if kw in d_lower:
            score += weight * 0.5
            signals.append(f"D+{kw}({weight*0.5:+.1f})")
    for kw, weight in NON_TABULAR_SIGNAL_KW.items():
        if kw in d_lower:
            score += weight * 0.5
            signals.append(f"D{kw}({weight*0.5:.1f})")
    if any(m in m_lower for m in TABULAR_METRICS):
        score += 1.0
        signals.append(f"M+tabular(+1.0)")
    if score >= 2.0:
        return TABULAR, f"score={score:.1f} ({', '.join(signals[:6])})"
    elif score <= -2.0:
        return NON_TABULAR, f"score={score:.1f} ({', '.join(signals[:6])})"
    else:
        return UNSURE, f"score={score:.1f} (ambiguous)"


# ============================================================
# 竞赛列表获取（全量分页爬取）
# ============================================================

def fetch_competitions_page(group, page, page_size=100):
    try:
        data = api_get("/competitions/list", {
            "group": group, "page": page, "pageSize": page_size,
            "sortBy": "latestDeadline",
        })
        if isinstance(data, dict):
            data = data.get("models", data.get("competitions", []))
        return list(data), len(data) >= page_size
    except Exception as e:
        logger.warning("  group=%s page=%d 失败: %s", group, page, e)
        return [], False


def list_competitions(max_results=0, min_teams=50):
    groups = ["general", "featured", "research", "playground"]
    seen_refs = set()
    results = []
    stats = {"tabular": 0, "non_tabular": 0, "unsure": 0}

    for group in groups:
        page = 1
        consecutive_empty = 0
        while True:
            records, has_more = fetch_competitions_page(group, page)
            if not records:
                consecutive_empty += 1
                if consecutive_empty >= 3:
                    logger.info("  group=%s 连续3页为空，跳过", group)
                    break
                page += 1
                continue
            consecutive_empty = 0

            for c in records:
                if isinstance(c, str): continue
                ref = c.get("ref", "").split("/competitions/")[-1]
                if not ref or ref in seen_refs: continue
                seen_refs.add(ref)
                teams = c.get("teamCount", 0)
                if teams < min_teams: continue

                title = c.get("title", "")
                metric = c.get("evaluationMetric", "") or c.get("evaluationMetricNullable", "")
                description = c.get("description", "") or c.get("descriptionNullable", "")
                tags = c.get("tags", []) or c.get("competitionTags", [])

                cls, reason = classify_competition(title, description, metric, tags)
                stats[cls] = stats.get(cls, 0) + 1
                if cls == NON_TABULAR:
                    logger.info("  ✗ 非表格: %s — %s", title[:50], reason)
                    continue

                results.append({
                    "title": title, "ref": ref,
                    "evaluation_metric": metric,
                    "description": description[:300] if description else "",
                    "tags": [{"name": n} for n in _extract_tag_names(tags)],
                    "classification": cls, "classification_reason": reason,
                    "team_count": teams, "deadline": str(c.get("deadline", ""))[:10], "group": group,
                })
                if cls == TABULAR:
                    logger.info("  ✓ 表格: %s — %s", title[:50], reason)
                else:
                    logger.info("  ? 待验证: %s — %s", title[:50], reason)
                if max_results > 0 and len(results) >= max_results: break

            if max_results > 0 and len(results) >= max_results: break
            if not has_more:
                logger.info("  group=%s 已翻完 (page=%d)", group, page)
                break
            page += 1
            time.sleep(0.3)

        if max_results > 0 and len(results) >= max_results: break

    logger.info("分类统计: 表格=%d, 非表格=%d, 待验证=%d",
                stats.get("tabular", 0), stats.get("non_tabular", 0), stats.get("unsure", 0))
    return results


# ============================================================
# Crawler 状态管理
# ============================================================

def load_crawler_state():
    path = crawler_state_path()
    default = {
        "version": 2, "processed_refs": [], "failed_refs": {},
        "stats": {"total_competitions": 0, "total_notebooks": 0, "total_configs": 0},
        "last_run": None,
    }
    if os.path.isfile(path):
        try:
            with open(path) as f: return json.load(f)
        except Exception as e:
            logger.warning("crawler_state 读取失败: %s，使用默认", e)
    return copy.deepcopy(default)


def save_crawler_state(state, final_result=None):
    state["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if final_result:
        state["stats"]["total_competitions"] = len(final_result)
        state["stats"]["total_notebooks"] = sum(
            len(r["notebooks_extracted"]) for r in final_result)
        state["stats"]["total_configs"] = sum(
            len(nb["algorithms"]) for r in final_result for nb in r["notebooks_extracted"])
    with open(crawler_state_path(), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


# ============================================================
# 排行榜 & Notebook
# ============================================================

def get_leaderboard(competition, max_entries=10):
    data = api_get(f"/competitions/{competition}/leaderboard/view")
    if isinstance(data, dict):
        data = data.get("submissions", [])
    return [{"rank": i+1, "team_name": s.get("teamName", "N/A"),
             "score": s.get("score", "N/A")}
            for i, s in enumerate(data[:max_entries])]


def search_notebooks_by_competition(competition, max_results=50):
    params = {"page": 1, "pageSize": min(max_results, 100),
              "sortBy": "voteCount", "competition": competition}
    try:
        data = api_get("/kernels/list", params)
    except Exception:
        return []
    results = []
    for k in data:
        ref = k.get("ref", "")
        results.append({
            "title": k.get("title", ""), "author": k.get("author", ""),
            "ref": ref, "total_votes": k.get("totalVotes", 0) or k.get("voteCount", 0),
        })
    return results


def get_notebook_source(ref):
    try:
        data = api_get(f"/kernels/pull/{ref}")
    except Exception as e:
        return {"source": "", "error": str(e)}
    source_raw = data.get("blob", {}).get("source", "")
    source, cell_count = source_raw, 0
    if source_raw.strip().startswith("{"):
        try:
            nb = json.loads(source_raw)
            parts = []
            for cell in nb.get("cells", []):
                if cell.get("cell_type") == "code":
                    src = cell.get("source", "")
                    parts.append("".join(src) if isinstance(src, list) else str(src))
            source = "\n".join(parts)
            cell_count = len(parts)
        except json.JSONDecodeError:
            pass
    return {"title": data.get("metadata", {}).get("title", ""),
            "author": data.get("metadata", {}).get("author", ""),
            "source": source, "source_length": len(source), "cell_count": cell_count}


# ============================================================
# 算法过滤
# ============================================================

ALLOWED_ML_ALGORITHMS = {
    "RandomForestClassifier","RandomForestRegressor","GradientBoostingClassifier","GradientBoostingRegressor",
    "AdaBoostClassifier","AdaBoostRegressor","BaggingClassifier","BaggingRegressor",
    "ExtraTreesClassifier","ExtraTreesRegressor","StackingClassifier","VotingClassifier",
    "LogisticRegression","LinearRegression","Ridge","Lasso","ElasticNet",
    "RidgeClassifier","Lars","LarsRegressor","LassoLars","OrthogonalMatchingPursuit",
    "SGDClassifier","SGDRegressor","PassiveAggressiveClassifier","PassiveAggressiveRegressor",
    "Perceptron","LinearDiscriminantAnalysis","QuadraticDiscriminantAnalysis",
    "DecisionTreeClassifier","DecisionTreeRegressor","ExtraTreeClassifier","ExtraTreeRegressor",
    "KNeighborsClassifier","KNeighborsRegressor","RadiusNeighborsClassifier","RadiusNeighborsRegressor",
    "SVC","SVR","LinearSVC","LinearSVR","NuSVC","NuSVR","OneClassSVM",
    "GaussianProcessClassifier","GaussianProcessRegressor",
    "GaussianNB","MultinomialNB","BernoulliNB","ComplementNB","CategoricalNB",
    "MLPClassifier","MLPRegressor",
    "XGBClassifier","XGBRegressor","XGBRFClassifier","XGBRFRegressor",
    "LGBMClassifier","LGBMRegressor","LGBMRanker",
    "CatBoostClassifier","CatBoostRegressor",
    "HistGradientBoostingClassifier","HistGradientBoostingRegressor",
}

EXCLUDE_DL_KEYWORDS = [
    "bert","gpt","llama","deberta","roberta","albert","distilbert","electra",
    "vgg","resnet","inception","efficientnet","densenet","mobilenet","unet",
    "transformer","attention","lstm","gru","cnn","rnn","gan","diffusion",
    "yolo","ssd","faster-rcnn","mask-rcnn","clip","blip","whisper",
    "gemma","phi","mistral","qwen","t5","bart","pegasus",
    "tensorflow","pytorch","keras","torch","huggingface","transformers",
]


def is_allowed_algorithm(algo_name):
    if not algo_name: return False
    if algo_name in ALLOWED_ML_ALGORITHMS: return True
    for allowed in ALLOWED_ML_ALGORITHMS:
        if allowed.lower() in algo_name.lower() or algo_name.lower() in allowed.lower():
            return True
    name_lower = algo_name.lower()
    if any(kw in name_lower for kw in EXCLUDE_DL_KEYWORDS): return False
    return False


def filter_algorithms(algorithms):
    return [a for a in algorithms if is_allowed_algorithm(a.get("name",""))]


def is_quality_notebook(notebook_data):
    algos = notebook_data.get("algorithms", [])
    ml_algos = filter_algorithms(algos)
    if not ml_algos: return False
    max_params = max(len(a.get("parameters", {})) for a in ml_algos) if ml_algos else 0
    if max_params < MIN_PARAMS: return False
    if notebook_data.get("source_length", 0) < 1000: return False
    return True


# ============================================================
# LLM 提取
# ============================================================

LLM_EXTRACT_PROMPT = """你是一个机器学习代码分析专家，专注于从Kaggle竞赛代码中提取传统机器学习模型的配置信息。

请分析以下Python代码，严格以JSON格式返回（不要包含其他文字）：
{
  "algorithms": [
    {
      "name": "算法类名，如XGBClassifier/RandomForestClassifier/LGBMRegressor等（必须是一个具体的类名）",
      "parameters": {"参数名": "参数值", ...},
      "is_main_model": true/false,
      "cv_score": "交叉验证得分（如有具体数值就填，没有就填null）",
      "notes": "简要说明"
    }
  ],
  "scores": [
    {"type": "cv_score/validation_score/test_score", "value": "具体数值（如0.8312），不确定就填null"}
  ],
  "evaluation_metric": "评估指标名称（如accuracy/f1/rmse/auc等）",
  "summary": "一句话总结方案核心思路"
}

关键要求：
1. 只提取传统机器学习模型（XGBoost/LightGBM/CatBoost/RandomForest/SVM/LogisticRegression/KNN/DecisionTree/GradientBoosting/MLP等），忽略深度学习模型（BERT/Transformer/CNN/RNN等）
2. 参数必须提取具体的数值超参数（如learning_rate=0.05, max_depth=6, n_estimators=500），不要只写"默认值"
3. 如果使用了GridSearchCV/Optuna/调参，必须提取最终的最优参数值（而非搜索空间）
4. 如果代码中有**dict解包，尽量追踪dict来源，提取最终注入的参数
5. 如果有交叉验证的具体得分数值（如0.8312），务必提取出来
6. 如果代码只是数据探索/特征工程/教程练习，没有实际训练模型，返回空数组

以下是代码：
```python
{code}
```"""


def extract_with_llm(source_code, max_code_length=12000):
    if not source_code or len(source_code.strip()) < 50:
        return {"algorithms": [], "scores": [], "summary": "代码为空或太短"}
    code = source_code[:max_code_length]
    if len(source_code) > max_code_length:
        code += "\n... (代码被截断)"
    prompt = LLM_EXTRACT_PROMPT.replace("{code}", code)
    try:
        resp = llm_client.chat.completions.create(
            model="deepseek-v4-flash", max_tokens=2000,
            messages=[{"role": "user", "content": prompt}], stream=False)
        content = resp.choices[0].message.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        return json.loads(content)
    except Exception as e:
        return {"algorithms": [], "scores": [], "summary": f"LLM提取失败: {e}"}


def extract_with_regex(source_code):
    ALGO_PAT = ("RandomForestClassifier|RandomForestRegressor|LogisticRegression|"
        "GradientBoostingClassifier|GradientBoostingRegressor|SVC|SVR|"
        "KNeighborsClassifier|KNeighborsRegressor|DecisionTreeClassifier|DecisionTreeRegressor|"
        "MLPClassifier|MLPRegressor|XGBClassifier|XGBRegressor|"
        "LGBMClassifier|LGBMRegressor|CatBoostClassifier|CatBoostRegressor")
    results = []
    for m in re.finditer(rf"({ALGO_PAT})\s*\(", source_code):
        name = m.group(1)
        line_start = source_code.rfind("\n", 0, m.start()) + 1
        if "import" in source_code[line_start:source_code.find("\n", m.start())]: continue
        ps = source_code.find("(", m.start())
        depth, pos = 1, ps + 1
        while pos < len(source_code) and depth > 0:
            if source_code[pos] == "(": depth += 1
            elif source_code[pos] == ")": depth -= 1
            pos += 1
        if depth != 0: continue
        params_str = source_code[ps+1:pos-1]
        params = {}
        for pm in re.finditer(r"(\w+)\s*[=:]\s*([^,)\]]+)", params_str):
            k, v = pm.group(1).strip(), pm.group(2).strip().rstrip(",").rstrip(")")
            if k in ("self","cls","cv","n_jobs","scoring","verbose"): continue
            params[k] = v
        results.append({"name": name, "parameters": params, "is_main_model": False})
    return {"algorithms": results, "scores": [], "summary": "正则提取（无LLM）"}


# ============================================================
# 工具函数
# ============================================================

def save_json(filepath, data):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ============================================================
# 数据集下载
# ============================================================

def download_competition_data(competition, target_dir, max_file_size_mb=500):
    os.makedirs(target_dir, exist_ok=True)
    try:
        list_url = f"{API_BASE}/competitions/data/list/{competition}"
        headers = {"Authorization": f"Bearer {get_token()}"}
        resp = requests.get(list_url, headers=headers, timeout=30)
        resp.raise_for_status()
        files_data = resp.json()
        if isinstance(files_data, dict):
            files_data = files_data.get("files", [])
        csv_files = []
        for f in files_data:
            name = f.get("name", "") or f.get("fileName", "")
            if name.endswith(".csv"):
                total_bytes = f.get("totalBytes", 0) or f.get("size", 0)
                if total_bytes > max_file_size_mb * 1024 * 1024:
                    logger.warning("  跳过过大文件: %s (%.1f MB > %d MB)", name, total_bytes/1024/1024, max_file_size_mb)
                    continue
                csv_files.append({"name": name, "size": total_bytes})
        if not csv_files:
            logger.info("  竞赛 %s 没有CSV文件", competition)
            return []
        downloaded = []
        for f in csv_files:
            file_name = f["name"]
            logger.info("  下载: %s (%.1f MB)", file_name, f["size"]/1024/1024 if f["size"] else 0)
            file_resp = requests.get(f"{API_BASE}/competitions/data/download/{competition}/{file_name}",
                                     headers=headers, timeout=300)
            file_resp.raise_for_status()
            with open(os.path.join(target_dir, file_name), "wb") as f_out:
                f_out.write(file_resp.content)
            downloaded.append(file_name)
        return downloaded
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else 0
        if status == 404:
            logger.info("  竞赛 %s 无可下载数据 (404)", competition)
        elif status == 403:
            logger.info("  竞赛 %s 需要先接受比赛规则才能下载 (403)", competition)
        else:
            logger.warning("  竞赛 %s HTTP错误 [%d]: %s", competition, status, str(e)[:200])
        return []
    except Exception as e:
        logger.warning("  竞赛 %s 数据下载失败: %s", competition, str(e)[:300])
        return []


# ============================================================
# 主流程
# ============================================================

def process_one_competition(comp_info, top_k=10, use_llm=True):
    comp_name = comp_info["ref"]
    nb_dir = notebooks_comp_dir(comp_name)
    dt_dir = data_comp_dir(comp_name)
    cls = comp_info.get("classification", TABULAR)
    cls_reason = comp_info.get("classification_reason", "")

    logger.info("=" * 60)
    logger.info("竞赛: %s | 分类=%s | %s", comp_info['title'], cls, cls_reason)
    logger.info("  队伍=%s, 指标=%s", comp_info['team_count'], comp_info['evaluation_metric'])

    leaderboard = get_leaderboard(comp_name, max_entries=top_k)
    logger.info("排行榜Top-%s:", len(leaderboard))
    for entry in leaderboard:
        logger.info("  #%3d  %-30s  score=%s", entry['rank'], entry['team_name'], entry['score'])
    save_json(leaderboard_path(comp_name), leaderboard)

    data_files = download_competition_data(comp_name, dt_dir)
    data_available = bool(data_files)
    if data_files:
        save_json(data_files_path(comp_name), data_files)

    if cls == UNSURE:
        if data_available:
            cls = TABULAR
            logger.info("  ★ Phase 1 验证: 下载到CSV，确认表格竞赛")
        else:
            logger.info("  ★ Phase 1 验证: 无CSV数据，跳过Notebook提取")
            return {"competition": comp_name, "title": comp_info["title"],
                "evaluation_metric": comp_info["evaluation_metric"],
                "team_count": comp_info["team_count"], "classification": NON_TABULAR,
                "classification_reason": "Phase1: no CSV data", "data_available": False,
                "leaderboard_top": leaderboard, "notebooks_extracted": [], "notebooks_filtered_count": 0}

    notebooks = search_notebooks_by_competition(comp_name, max_results=50)
    logger.info("找到 %d 个Notebook", len(notebooks))
    save_json(notebooks_list_path(comp_name), notebooks)

    all_extractions = []
    kept_extractions = []
    skipped_count = 0
    os.makedirs(os.path.join(nb_dir, "notebooks_source"), exist_ok=True)

    for nb in notebooks[:top_k * 2]:
        ref = nb["ref"]
        logger.info("下载: %s by %s (votes=%s)", nb['title'], nb['author'], nb['total_votes'])
        nb_source = get_notebook_source(ref)
        source = nb_source.get("source", "")
        source_len = nb_source.get("source_length", 0)
        save_json(notebook_source_path(comp_name, ref),
                  {"ref": ref, "title": nb["title"], "author": nb["author"], "source": source})

        extraction = extract_with_llm(source) if use_llm else extract_with_regex(source)
        raw_algos = extraction.get("algorithms", [])
        ml_algos = filter_algorithms(raw_algos)
        if len(ml_algos) < len(raw_algos):
            logger.info("  算法过滤: %d个→%d个", len(raw_algos), len(ml_algos))

        nb_result = {"notebook_ref": ref, "title": nb["title"], "author": nb["author"],
            "votes": nb["total_votes"], "source_length": source_len,
            "algorithms": ml_algos, "algorithms_all": raw_algos,
            "scores": extraction.get("scores", []), "summary": extraction.get("summary", "")}
        all_extractions.append(nb_result)

        if is_quality_notebook(nb_result):
            kept_extractions.append(nb_result)
            algo_names = [a.get("name","") for a in ml_algos]
            max_p = max(len(a.get("parameters",{})) for a in ml_algos) if ml_algos else 0
            logger.info("  ✓ 保留: %s, 最多参数数=%d", algo_names, max_p)
        else:
            skipped_count += 1
            reason = "无ML算法" if not ml_algos else "参数太少" if ml_algos else "源码太短"
            logger.info("  ✗ 过滤: %s", reason)
        if len(kept_extractions) >= top_k: break
        time.sleep(0.5)

    save_json(extraction_path(comp_name, "_all"), all_extractions)
    save_json(extraction_path(comp_name), kept_extractions)
    logger.info("结果: %d个保留, %d个过滤", len(kept_extractions), skipped_count)

    return {"competition": comp_name, "title": comp_info["title"],
        "evaluation_metric": comp_info["evaluation_metric"],
        "team_count": comp_info["team_count"], "classification": cls,
        "classification_reason": comp_info.get("classification_reason",""),
        "data_available": data_available, "leaderboard_top": leaderboard,
        "notebooks_extracted": kept_extractions, "notebooks_filtered_count": skipped_count}


# ============================================================
# 主入口
# ============================================================

def run(fresh=False):
    ensure_dirs()

    state = load_crawler_state() if not fresh else {
        "version": 2, "processed_refs": [], "failed_refs": {},
        "stats": {"total_competitions": 0, "total_notebooks": 0, "total_configs": 0}, "last_run": None}
    processed_refs = set(state.get("processed_refs", []))
    failed_refs = state.get("failed_refs", {})

    logger.info("[1/3] 拉取表格竞赛列表 (全量爬取)...")
    competitions = list_competitions(max_results=MAX_COMPETITIONS, min_teams=MIN_TEAMS)
    logger.info("共发现 %d 个表格竞赛", len(competitions))
    save_json(competitions_list_path(), competitions)

    new_competitions = [c for c in competitions if c["ref"] not in processed_refs]
    skipped = len(competitions) - len(new_competitions)
    logger.info("[2/3] 处理竞赛 (%d个新, %d个已有已跳过)", len(new_competitions), skipped)

    all_results = []
    for i, comp in enumerate(new_competitions):
        ref = comp["ref"]
        logger.info("[%d/%d] 处理: %s (%s)", i+1, len(new_competitions), comp['title'], ref)
        try:
            result = process_one_competition(comp, top_k=TOP_K, use_llm=USE_LLM)
            all_results.append(result)
            processed_refs.add(ref)
            state["processed_refs"] = list(processed_refs)
            save_crawler_state(state)
        except Exception as e:
            logger.error("处理失败: %s", e)
            failed_refs[ref] = str(e)[:200]
            state["failed_refs"] = failed_refs
            save_crawler_state(state)
            continue
        time.sleep(1)

    save_json(final_result_path(), all_results)
    save_crawler_state(state, all_results)

    total_nbs = sum(len(r["notebooks_extracted"]) for r in all_results)
    total_filtered = sum(r.get("notebooks_filtered_count", 0) for r in all_results)
    total_algos = sum(len(nb["algorithms"]) for r in all_results for nb in r["notebooks_extracted"])
    data_avail = sum(1 for r in all_results if r.get("data_available"))

    logger.info("=" * 60)
    logger.info("完成！本次新处理 %d 个竞赛", len(all_results))
    logger.info("  有数据集下载: %d/%d", data_avail, len(all_results))
    logger.info("  Notebook: %d保留, %d过滤", total_nbs, total_filtered)
    logger.info("  算法配置: %d条", total_algos)
    logger.info("  Crawler总进度: %d个已处理", len(processed_refs))
    logger.info("  结果: %s", final_result_path())

    return all_results


if __name__ == "__main__":
    fresh = "--fresh" in sys.argv
    run(fresh=fresh)
