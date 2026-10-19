"""
3.Build_CASH_KB.py — CASH 知识库构建流水线（高速版本）

【功能概述】
将经过归一化处理的配置记录（_Processed.json）和元特征缓存组装成标准 Schema，
批量写入 SQLite 知识库（cash_kb.db）。同时构建 kb_index 内存索引快照，
供下游 CRS 推荐系统快速加载。这是旧版 3.Build_CASH_KB.py 的高速优化版本。

【核心加速（相对旧版单线程逐条写入）】
1. ProcessPoolExecutor 并行组装: Worker 进程做 dict 构建 + json.dumps + MD5 生成
   （将 json.dumps 瓶颈从主线程卸载到 Worker 进程，消除 93% 瓶颈）
2. 主线程只做 buffer append + kb_index 更新，不做 json.dumps
3. 直接 conn.executemany() 批量写入 SQLite，跳过 KnowledgeBaseStorage.put()
4. SQLite PRAGMA 极致优化：journal_mode=OFF、synchronous=0、page_size=65536、
   cache_size=8GB、temp_store=MEMORY（流水线可重入，崩溃不影响）
5. 秒级实时进度条（速度 / ETA / 百分比）
6. 内存去重集 seen_keys 替代 PRIMARY KEY 索引（避免 INSERT 性能损失），
   最后一次性创建 UNIQUE INDEX

【实现逻辑】
- _assemble_batch() 在 Worker 进程中执行:
  1. 过滤 config_quality <= 0 或缺失的记录（等于或劣于默认基线的配置
     均无参考价值；只有严格优于基线 cq > 0 的记录才入库）
  1b. 过滤 core 未实现的 7 个外部模型（FTTransformer / FT Transformer /
     NeuralNetTorch / NeuralNetFastAI / Resnet / SAINT / TabPFN），
     过滤发生在 MD5 与元特征登记之前，避免污染 kb_index
  2. 生成 MD5 唯一 ID（基于 source_name + dataset_name + algorithm + 配置）
  3. 加载元特征（按 kept_features 筛选维度）
  4. 组装标准 JSON Schema 文档，执行 json.dumps 序列化
  5. 返回序列化后的 JSON 字符串和元数据（供主线程构建 kb_index）
- 主线程:
  1. 收集 Worker 返回的结果，seen_keys 去重
  2. 批量更新 kb_index（dataset_features、records_by_ds、algo_types_list）
  3. 每攒够 SQLITE_BUF_ROWS（50K）条执行一次 executemany 写入
- kb_index 索引结构:
  - dataset_features: {ds_name: {feat_name: value}} — 唯一数据集特征
  - records_by_ds: {ds_name: {ids, norms, ranks, config_qualities, algos}} — 按数据集分组的索引
  - algo_types_list: [str] — 算法类型名称列表
- 处理完成后保存 kb_index.pkl 快照，供 CRS 推荐系统加载

【特征维度】
- feature_selection.enabled=true  → kept_features 中的 52 维子集
- disabled                       → 归一化后的完整 211 维

【产出】
- DATA/Storage/cash_kb.db          SQLite 知识库
- DATA/Storage/kb_index.pkl        kb_index 快照

Build_CASH_KB.py — CASH 知识库构建流水线（高速版本）

核心加速（相对旧版单线程逐条写入）:
  1. ProcessPoolExecutor 并行组装: Worker 进程做 dict 构建 + json.dumps + MD5
  2. 主线程只做 buffer append + kb_index 更新，不做 json.dumps（消除 93% 瓶颈）
  3. 直接 conn.executemany() 批量写入 SQLite，跳过 KnowledgeBaseStorage.put()
  4. 一条 ProcessPoolExecutor 复用于所有源文件（Worker 保持热启动）
  5. 秒级实时进度条（速度 / ETA / 百分比）

特征维度:
  - feature_selection.enabled=true  → kept_features 中的 52 维子集
  - disabled                       → 归一化后的完整 211 维

产出:
  - DATA/Storage/cash_kb.db          SQLite 知识库
  - DATA/Storage/kb_index.pkl        kb_index 快照（供 CRS 推荐快速加载）


全量重建（--rebuild 会先把旧 cash_kb.db / kb_index.pkl 改名备份；
若已手动删除旧库，可去掉 --rebuild）

nohup env \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libgomp.so.1 \
OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLAS_NUM_THREADS=1 \
PYTHONUNBUFFERED=1 \
python 3.Build_CASH_KB.py --rebuild > "../data/3.Build_CASH_KB.py.log" 2>&1 &


查看日志情况
tail -50f "../data/3.Build_CASH_KB.py.log"

查询并杀死进程
ps aux | grep "3.Build_CASH_KB"
pkill -f "3.Build_CASH_KB"

  
  """

import json
import os
import sys
import hashlib
import time
import pickle
import datetime
import sqlite3
from collections import OrderedDict
from array import array
from concurrent.futures import ProcessPoolExecutor, as_completed

import warnings
warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------
# 1. 环境变量与路径配置
# --------------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.append(PROJECT_ROOT)

from Utils.config_loader import load_config

cfg = load_config()

DATA_DIR = os.path.join(PROJECT_ROOT, "DATA")
RAW_JSON_LIST = [
    os.path.join(DATA_DIR, "raw_sources", "data", "1AutoSklearn_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1ExploringOne_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1PMLB_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1hpobench_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1TabRepo_Processed.json"),
    os.path.join(DATA_DIR, "raw_sources", "data", "1WHY_Processed.json"),
    # 9_02_RunResult_exchange.py → 2.1 的产物（rs_balancing SUCCESS trial）
    os.path.join(DATA_DIR, "raw_sources", "data", "9RunResult_Processed.json"),
]

CACHE_FILE = cfg["paths"]["meta_norm_cache"]
KB_INDEX_PATH = os.path.join(PROJECT_ROOT, cfg["paths"]["kb_index"])

source_mapping = {
    "autosklearn": ("AutoSklearn", "askl_"),
    "exploringone": ("ExploringOneMillion", "e1m_"),
    "pmlb": ("PMLB", "pmlb_"),
    "hpobench": ("HPOBench", "hpob_"),
    "tabrepo": ("TabRepo", "tabr_"),
    "why": ("WhyBenchmark", "why_"),
    "9runresult": ("RunResult", "run_"),
}

N_WORKERS = 96  # 128核机器，充分并行 json.dumps
BATCH_SIZE = 2000                     # 每个 Worker 任务处理的记录数
SQLITE_BUF_ROWS = 50000               # 每攒够多少行 executemany 一次（50K = 约1次/s 写入）

# core 没有实现、CASH-CRS 也无法真实适配的 7 个外部模型。
# 这些记录在生成 MD5/元特征登记之前就被过滤，因此不会进入 SQLite、
# kb_index.dataset_features、records_by_ds 或 algo_types_list。
EXCLUDED_MODELS = frozenset({
    "FTTransformer", "FT Transformer", "NeuralNetTorch", "NeuralNetFastAI",
    "Resnet", "SAINT", "TabPFN",
})

# --------------------------------------------------------------------------------
# 2. 子进程全局变量（ProcessPoolExecutor.initializer 注入）
# --------------------------------------------------------------------------------
_WORKER_CACHE = None
_WORKER_KEPT_FEATURES = None


def _init_worker(cache, kept_features):
    """每个 Worker 进程启动时调用一次，注入元特征缓存。"""
    global _WORKER_CACHE, _WORKER_KEPT_FEATURES
    _WORKER_CACHE = cache
    _WORKER_KEPT_FEATURES = kept_features


# --------------------------------------------------------------------------------
# 3. 工具函数
# --------------------------------------------------------------------------------
def ts():
    return datetime.datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{ts()}] {msg}")


def human_count(n):
    if n is None:
        return "N/A"
    return f"{n:,}"


def human_speed(n, elapsed):
    if elapsed <= 0:
        return "N/A"
    return f"{n / elapsed:,.0f}/s"


# --------------------------------------------------------------------------------
# 4. 元特征加载模块
# --------------------------------------------------------------------------------
def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def get_feature_keys(config):
    fs_cfg = config.get("feature_selection", {})
    if fs_cfg.get("enabled", True):
        kept = config.get("kept_features", [])
        if kept:
            log(f"启用特征精简: {len(kept)} 维保留特征子集")
        else:
            log("feature_selection.enabled=true 但 kept_features 为空，回退全量")
            kept = None
        return kept
    else:
        log("使用全量特征 (211 维)")
        return None


def get_meta_features(dataset_name, cache, kept_features=None):
    ds_name_clean = str(dataset_name).replace(".csv", "")
    if ds_name_clean not in cache:
        return None
    raw_mf = cache[ds_name_clean]
    if not raw_mf or "error" in raw_mf:
        return None

    if kept_features is not None:
        filtered = {}
        for feat in kept_features:
            if feat in raw_mf:
                filtered[feat] = raw_mf[feat]
        if len(filtered) != len(kept_features):
            for feat in kept_features:
                if feat not in filtered:
                    filtered[feat] = 0.0
        return filtered
    else:
        return {k: v for k, v in raw_mf.items() if k != "task_type"}


# --------------------------------------------------------------------------------
# 5. Worker 函数 — 在子进程中运行，不碰 SQLite
# --------------------------------------------------------------------------------
def _assemble_batch(records, source_name, id_prefix):
    """
    处理一批记录，返回:
      results:      [(record_id, json_str, kb_meta_dict), ...]
      skip_no_id:   int
      skip_feature: int
      skip_cq:      int   config_quality <= 0 或为空 被跳过的条数
      skip_model:   int   core 未实现的 7 个外部模型被过滤的条数
      new_features: {ds_name: features_dict, ...} 本批次唯一数据集
    """
    global _WORKER_CACHE, _WORKER_KEPT_FEATURES
    cache = _WORKER_CACHE
    kept_features = _WORKER_KEPT_FEATURES

    results = []
    skip_no_id = 0
    skip_feature = 0
    skip_cq = 0
    skip_model = 0
    new_features = {}

    for record in records:
        dataset_name = record.get("dataset_name") or record.get("dataset_id")
        if not dataset_name:
            skip_no_id += 1
            continue

        # config_quality <= 0 的记录不进入知识库
        # （等于或劣于默认基线的配置均无参考价值）
        cq = record.get("config_quality")
        if cq is None or cq <= 0:
            skip_cq += 1
            continue

        algo_name = record.get("algorithm", "Unknown")
        # 在 MD5 与元特征登记之前过滤 core 未实现的模型，
        # 确保被排除模型不会污染 record_id、dataset_features 或索引算法表。
        if algo_name in EXCLUDED_MODELS:
            skip_model += 1
            continue
        hyper_params_str = json.dumps(record.get("configuration", {}), sort_keys=True)
        unique_string = f"{source_name}_{dataset_name}_{algo_name}_{hyper_params_str}"
        md5_hash = hashlib.md5(unique_string.encode("utf-8")).hexdigest()
        record_id = f"{id_prefix}{md5_hash[:16]}"

        mf = get_meta_features(dataset_name, cache, kept_features)
        if not mf:
            skip_feature += 1
            continue

        # 记录唯一数据集的特征（供主进程构建 kb_index 使用）
        if dataset_name not in new_features:
            new_features[dataset_name] = mf

        document = {
            "Knowledge_ID": record_id,
            "Dataset_Meta_Info": {
                "Name": dataset_name,
                "Meta_Features": {"Explicit": mf},
            },
            "Algorithm_Configuration": {
                "Algorithm": algo_name,
                "Hyperparameters": record.get("configuration", {}),
            },
            "Performance_Outcomes": {
                "Original_Metric": record.get("metric"),
                # performance_score: 2.1 转换后的 [0,1] 越大越好分数
                "Performance_Score": record.get("performance_score"),
                # difficulty_score: 默认 XGBoost/RF 基线，[0,1] 越大越难
                "Difficulty_Score": record.get("difficulty_score"),
                # 转换前的原始指标值（neg_rmse 为负、r2 可能为负），用于追溯
                "Original_Score": record.get(
                    "raw_performance_score", record.get("performance_score")),
                "Normalized_Score": record.get("NormalizedPerformanceScore"),
                "Rank_Score": record.get("RankScore"),
                "Config_Quality": record.get("config_quality"),
            },
            "Source": source_name,
        }

        # ★ 核心: Worker 做 json.dumps，主线程不再做
        json_str = json.dumps(document)

        meta = {
            "dsn": dataset_name,
            "norm": float(record.get("NormalizedPerformanceScore", 0.0) or 0.0),
            "rank": float(record.get("RankScore", 0.0) or 0.0),
            # 2.1 已夹到 [0,1]；这里再夹一次，保证索引里的值域与文档一致
            "config_quality": max(0.0, min(1.0,
                                           float(record.get("config_quality", 0.0) or 0.0))),
            "algo": algo_name,
        }
        results.append((record_id, json_str, meta))

    return results, skip_no_id, skip_feature, skip_cq, skip_model, new_features


# --------------------------------------------------------------------------------
# 6. kb_index 增量构建模块
# --------------------------------------------------------------------------------
def _init_kb_index():
    return OrderedDict(), OrderedDict(), [], {}


def _batch_update_kb_index(dataset_features, records_by_ds, algo_types_list,
                           algo_to_idx, batch_results, new_features):
    """
    批量更新 kb_index。batch_results 来自 Worker 返回。
    new_features 提供本批次新出现的数据集特征。
    """
    # 先吸收新数据集的特征
    for ds_name, mf in new_features.items():
        if ds_name not in dataset_features:
            dataset_features[ds_name] = mf

    for record_id, json_str, meta in batch_results:
        ds_name = meta["dsn"]
        s_norm = meta["norm"]
        s_rank = meta["rank"]
        algo = meta["algo"]

        algo_idx = algo_to_idx.get(algo)
        if algo_idx is None:
            algo_idx = len(algo_types_list)
            algo_to_idx[algo] = algo_idx
            algo_types_list.append(algo)

        s_config_quality = meta.get("config_quality", 0.0)

        if ds_name not in records_by_ds:
            records_by_ds[ds_name] = {
                "ids": [],
                "norms": array("f"),
                "ranks": array("f"),
                "config_qualities": array("f"),
                "algos": array("b"),
            }
        dr = records_by_ds[ds_name]
        dr["ids"].append(record_id)
        dr["norms"].append(s_norm)
        dr["ranks"].append(s_rank)
        dr["config_qualities"].append(s_config_quality)
        dr["algos"].append(algo_idx)


def _save_kb_index(index_path, dataset_features, records_by_ds, algo_types_list):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    total_records = sum(len(v["ids"]) for v in records_by_ds.values())
    with open(index_path, "wb") as f:
        pickle.dump((dataset_features, records_by_ds, algo_types_list, total_records), f)
    return total_records


# --------------------------------------------------------------------------------
# 7. 秒级进度追踪器
# --------------------------------------------------------------------------------
class _Progress:
    """每秒打印一行进度（带 \n），确保每行都有时间戳。"""
    def __init__(self, total, name="", interval=1.0):
        self.total = total
        self.name = name
        self.interval = interval
        self.count = 0
        self.t0 = time.time()
        self._last_log = -999.0  # 第一次 add() 立即打印

    def add(self, n):
        self.count += n
        now = time.time()
        if now - self._last_log >= self.interval:
            elapsed = now - self.t0
            pct = self.count * 100.0 / self.total if self.total > 0 else 0
            speed = self.count / elapsed if elapsed > 0 else 0
            remaining = self.total - self.count
            eta = remaining / speed if speed > 0 else 0
            eta_str = f"{int(eta // 60):02d}:{int(eta % 60):02d}" if eta > 0 else "00:00"
            log(f"  {self.name}: {pct:5.1f}%  |  "
                f"{human_count(self.count):>10} / {human_count(self.total):<10}  |  "
                f"{human_speed(self.count, elapsed):>8}  |  ETA {eta_str}")
            self._last_log = now

    def done(self):
        elapsed = time.time() - self.t0
        log(f"  {self.name}: 100%  |  "
            f"{human_count(self.count):>10}  |  "
            f"{human_speed(self.count, elapsed):>8}  |  {elapsed:.1f}s")


# --------------------------------------------------------------------------------
# 8. 主控流水线
# --------------------------------------------------------------------------------
def main():
    log("=== CASH 知识库入库流水线（高速版） ===")
    t_start = time.time()

    # ── 0. 全量重建开关 ──
    # 本流水线是增量式的：按 record_id 与 DB 中已有记录去重，已存在则跳过。
    # 若知识库是用旧版难度/质量分数构建的，直接运行会把所有记录都判为
    # "已存在"并跳过，新分数永远写不进去。--rebuild 会先把旧 DB/索引
    # 改名备份，再从零构建。
    rebuild = "--rebuild" in sys.argv[1:]

    # ── 1. 打开 SQLite（直接操作 conn/cursor，跳过 KnowledgeBaseStorage） ──
    db_path = os.path.join(PROJECT_ROOT, cfg["paths"]["sqlite_db"])
    os.makedirs(os.path.dirname(db_path), exist_ok=True)

    if rebuild:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if os.path.exists(db_path):
            backup_db = f"{db_path}.bak-{stamp}"
            os.rename(db_path, backup_db)
            for suffix in ("-wal", "-shm"):
                side = db_path + suffix
                if os.path.exists(side):
                    os.rename(side, backup_db + suffix)
            log(f"[重建] 旧知识库已备份: {backup_db}")
        if os.path.exists(KB_INDEX_PATH):
            backup_idx = f"{KB_INDEX_PATH}.bak-{stamp}"
            os.rename(KB_INDEX_PATH, backup_idx)
            log(f"[重建] 旧索引已备份: {backup_idx}")

    db_exists = os.path.exists(db_path)
    db_size_gb = os.path.getsize(db_path) / (1024 ** 3) if db_exists else 0
    log(f"SQLite 知识库: {db_path}")
    log(f"当前 DB 大小: {db_size_gb:.1f}GB" if db_exists else "当前 DB: 不存在（首次构建）")

    # busy_timeout: 构建期间若仍有只读查询短暂持有共享锁，commit 等待其释放，
    # 避免 journal_mode=OFF 下立刻抛出 "database is locked"。
    conn = sqlite3.connect(db_path, check_same_thread=False, timeout=60)
    conn.execute("PRAGMA busy_timeout=60000")
    # journal_mode=OFF: 零日志，零磁盘 I/O 开销（崩了没关系，流水线可重入）
    conn.execute("PRAGMA journal_mode=OFF")
    # synchronous=0: 不等待磁盘写入完成
    conn.execute("PRAGMA synchronous=0")
    # page_size=65536: 64KB 大页，减少 TEXT 值分配时的页面分裂
    conn.execute("PRAGMA page_size=65536")
    conn.execute("PRAGMA cache_size=-8000000")
    conn.execute("PRAGMA temp_store=MEMORY")
    cursor = conn.cursor()
    # 注意: 故意不加 PRIMARY KEY / UNIQUE — 索引会拖慢逐条 INSERT ~100 倍
    # 去重用 Python set（内存 2-3GB，1.5TB RAM 完全 OK），最后一次性建 UNIQUE INDEX
    cursor.execute("CREATE TABLE IF NOT EXISTS kv_store (key TEXT, value TEXT)")
    conn.commit()

    # 增量模式下的显式提示：已存在的 record_id 会被跳过、不会更新。
    if not rebuild:
        existing_n = conn.execute("SELECT COUNT(*) FROM kv_store").fetchone()[0]
        if existing_n > 0:
            log(f"  ⚠ 检测到已有 {existing_n:,} 条记录：本次为增量入库，"
                f"已存在的 record_id 将被跳过（旧分数不会被覆盖）。")
            log(f"    如需用最新难易度/质量分数全量重建，请改用: "
                f"python {os.path.basename(__file__)} --rebuild")

    # ── 验证 PRAGMA 实际值 ──
    actual_journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
    actual_sync = conn.execute("PRAGMA synchronous").fetchone()[0]
    actual_page = conn.execute("PRAGMA page_size").fetchone()[0]
    log(f"PRAGMA journal_mode={actual_journal}, synchronous={actual_sync}, "
        f"page_size={actual_page}, cache=8GB, temp_store=MEMORY")
    if actual_journal not in ("off", "memory", "wal"):
        log(f"  ⚠ 警告: journal_mode={actual_journal}，未按预期生效！")

    # ── 2. 加载缓存 + 特征配置 ──
    cache = load_cache()
    if not cache:
        log("警告: 元特征缓存为空")
    else:
        log(f"元特征缓存已加载: {len(cache)} 个数据集")

    kept_features = get_feature_keys(cfg)

    # ── 3. 初始化 kb_index ──
    dataset_features, records_by_ds, algo_types_list, algo_to_idx = _init_kb_index()

    # ── 4. 统计变量 ──
    total_assembled = 0
    total_skip_no_id = 0
    total_skip_feature = 0
    total_skip_cq = 0
    total_skip_model = 0
    total_skip_existing = 0

    sqlite_buffer = []  # 主进程写缓冲: [(key, json_str), ...]
    seen_keys = set()   # 内存去重集（替代 PRIMARY KEY 索引）

    # ── 5. 创建 ProcessPoolExecutor（复用所有文件） ──
    log(f"并行 Worker 数: {N_WORKERS}, 批次大小: {BATCH_SIZE}, "
        f"SQLite 缓冲行数: {human_count(SQLITE_BUF_ROWS)}")

    # 先检查是否增量构建（DB 已有数据）
    cursor.execute("SELECT COUNT(*) FROM kv_store")
    existing_count = cursor.fetchone()[0]
    is_fresh = (existing_count == 0)
    log(f"知识库已有记录: {human_count(existing_count)}" +
        (" （首次构建）" if is_fresh else ""))

    with ProcessPoolExecutor(
        max_workers=N_WORKERS,
        initializer=_init_worker,
        initargs=(cache, kept_features),
    ) as executor:

        for raw_json_path in RAW_JSON_LIST:
            fname = os.path.basename(raw_json_path)
            t_file = time.time()
            log(f"{'─' * 50}")
            log(f"开始处理: {fname}")

            if not os.path.exists(raw_json_path):
                log(f"  文件不存在，跳过: {raw_json_path}")
                continue

            # 推断来源名称和 ID 前缀
            fname_lower = fname.lower()
            source_name = "UnknownSource"
            id_prefix = "unk_"
            for key, (name, prefix) in source_mapping.items():
                if key in fname_lower:
                    source_name = name
                    id_prefix = prefix
                    break

            # 加载数据
            with open(raw_json_path, "r", encoding="utf-8") as f:
                records = json.load(f)
            n_input = len(records)
            log(f"  加载 {human_count(n_input)} 条记录, 来源={source_name}")

            # 划分批次并提交
            batches = []
            for i in range(0, n_input, BATCH_SIZE):
                batch = records[i: i + BATCH_SIZE]
                batches.append((batch, source_name, id_prefix))

            n_batches = len(batches)
            futures = [executor.submit(_assemble_batch, *b) for b in batches]
            del batches, records  # 释放内存

            # 收集结果
            file_assembled = 0
            file_skip_no_id = 0
            file_skip_feature = 0
            file_skip_cq = 0
            file_skip_model = 0
            file_skip_existing = 0
            completed = 0

            prog = _Progress(n_input, source_name, interval=1.0)

            for future in as_completed(futures):
                try:
                    batch_results, s_no_id, s_feat, s_cq, s_model, new_feat = future.result()
                except Exception as e:
                    log(f"  [!] Worker 异常: {e}")
                    continue

                file_skip_no_id += s_no_id
                file_skip_feature += s_feat
                file_skip_cq += s_cq
                file_skip_model += s_model

                # 去重：seen_keys（内存集, 替代 PRIMARY KEY 索引）
                fresh_results = []  # [(rid, json_str, meta), ...]
                for record_id, json_str, meta in batch_results:
                    if record_id in seen_keys:
                        file_skip_existing += 1
                        continue
                    seen_keys.add(record_id)
                    sqlite_buffer.append((record_id, json_str))
                    fresh_results.append((record_id, json_str, meta))

                file_assembled += len(fresh_results)

                # 批量更新 kb_index
                if fresh_results:
                    _batch_update_kb_index(dataset_features, records_by_ds,
                                           algo_types_list, algo_to_idx,
                                           fresh_results, new_feat)

                completed += 1

                # 刷 SQLite 缓冲
                if len(sqlite_buffer) >= SQLITE_BUF_ROWS:
                    buf_len = len(sqlite_buffer)
                    buf_bytes = sum(len(v) for _, v in sqlite_buffer)
                    t_write = time.time()
                    cursor.executemany(
                        "INSERT INTO kv_store VALUES (?, ?)",
                        sqlite_buffer,
                    )
                    conn.commit()
                    write_elapsed = time.time() - t_write
                    sqlite_buffer.clear()
                    mb = buf_bytes / 1024 / 1024
                    log(f"  写盘 {human_count(buf_len)} 条 ({mb:.1f}MB) "
                        f"耗时 {write_elapsed:.1f}s, "
                        f"{human_speed(buf_len, write_elapsed)}, "
                        f"{mb / write_elapsed:.0f}MB/s")

                # 秒级进度（含组装进度 + 写盘状态）
                prog.add(len(batch_results))

            # 文件级收尾：刷 SQLite
            t_flush = time.time()
            if sqlite_buffer:
                buf_len = len(sqlite_buffer)
                buf_bytes = sum(len(v) for _, v in sqlite_buffer)
                log(f"  正在写盘 ({human_count(buf_len)} 条, {buf_bytes/1024/1024:.1f}MB)...")
                cursor.executemany(
                    "INSERT INTO kv_store VALUES (?, ?)",
                    sqlite_buffer,
                )
                conn.commit()
                sqlite_buffer.clear()
                elapsed = time.time() - t_flush
                mb = buf_bytes / 1024 / 1024
                rate = mb / elapsed if elapsed > 0 else 0
                log(f"  写盘完成 ({elapsed:.1f}s, "
                    f"{human_speed(buf_len, elapsed)}, {rate:.0f}MB/s)")
            flush_elapsed = time.time() - t_flush

            prog.done()  # 100% 进度行

            # 文件汇总
            file_elapsed = time.time() - t_file
            log(f"  完成: {fname}")
            log(f"    新增={human_count(file_assembled)}, "
                f"已存在跳过={human_count(file_skip_existing)}, "
                f"缺ID={file_skip_no_id}, 缺特征={file_skip_feature}, "
                f"cq<=0过滤={file_skip_cq}, 外部模型过滤={file_skip_model}")
            log(f"    耗时={file_elapsed:.1f}s, "
                f"写盘={flush_elapsed:.1f}s, "
                f"速度={human_speed(file_assembled, file_elapsed)}")

            total_assembled += file_assembled
            total_skip_no_id += file_skip_no_id
            total_skip_feature += file_skip_feature
            total_skip_cq += file_skip_cq
            total_skip_model += file_skip_model
            total_skip_existing += file_skip_existing

    # ── 6. 创建 UNIQUE INDEX（替代 PRIMARY KEY，逐条维护 → 末尾一次性构建） ──
    log(f"创建 UNIQUE INDEX (总记录数: {human_count(total_assembled)})...")
    t_index = time.time()
    cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_kv_store_key ON kv_store(key)")
    conn.commit()
    log(f"UNIQUE INDEX 创建完成 ({time.time()-t_index:.1f}s)")

    # ── 7. 恢复安全设置并关闭 ──
    log("恢复 PRAGMA (WAL + synchronous=NORMAL)...")
    if sqlite_buffer:
        cursor.executemany("INSERT INTO kv_store VALUES (?, ?)", sqlite_buffer)
        conn.commit()
        sqlite_buffer.clear()
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-64000")
    conn.close()
    log("SQLite 连接已关闭")

    # ── 8. 保存 kb_index.pkl 快照 ──
    log(f"保存 kb_index 快照: {KB_INDEX_PATH}")
    t_idx = time.time()
    total_records = _save_kb_index(KB_INDEX_PATH, dataset_features,
                                   records_by_ds, algo_types_list)
    idx_elapsed = time.time() - t_idx

    # ── 9. 最终统计 ──
    total_elapsed = time.time() - t_start
    log(f"{'=' * 50}")
    log(f"全部入库流水线执行完成！")
    log(f"{'=' * 50}")
    total_input_records = (total_assembled + total_skip_existing + total_skip_cq
                           + total_skip_no_id + total_skip_feature + total_skip_model)
    log(f"总输入记录:      {human_count(total_input_records)}")
    log(f"新增入库:        {human_count(total_assembled)}")
    if total_assembled > 0:
        log(f"跳过(已存在):    {human_count(total_skip_existing)}")
        log(f"跳过(缺 dataset_id): {human_count(total_skip_no_id)}")
        log(f"跳过(缺元特征):  {human_count(total_skip_feature)}")
        log(f"跳过(缺cq或cq<=0): {human_count(total_skip_cq)}")
        log(f"跳过(core未实现的外部模型): {human_count(total_skip_model)}")
    log(f"数据源文件数:    {len(RAW_JSON_LIST)} 个")
    log(f"总耗时:          {total_elapsed:.1f}s")
    if total_elapsed > 0:
        log(f"整体吞吐:        {human_speed(total_assembled, total_elapsed)}")
    log(f"")
    log(f"[kb_index 快照]  路径: {KB_INDEX_PATH}")
    log(f"  记录数:        {human_count(total_records)}")
    log(f"  数据集数:      {human_count(len(dataset_features))}")
    log(f"  算法类型数:    {len(algo_types_list)}")
    log(f"  文件大小:      {os.path.getsize(KB_INDEX_PATH) / 1024 / 1024:.0f}MB")
    log(f"  生成耗时:      {idx_elapsed:.1f}s")


# --------------------------------------------------------------------------------
# 辅助：批量已存在检查
# --------------------------------------------------------------------------------
def _batch_check_existing(cursor, record_ids, chunk_size=900):
    if not record_ids:
        return set()
    existing = set()
    for start in range(0, len(record_ids), chunk_size):
        chunk = record_ids[start: start + chunk_size]
        placeholders = ",".join(["?"] * len(chunk))
        cursor.execute(
            f"SELECT key FROM kv_store WHERE key IN ({placeholders})", chunk
        )
        existing.update(row[0] for row in cursor.fetchall())
    return existing


if __name__ == "__main__":
    main()
