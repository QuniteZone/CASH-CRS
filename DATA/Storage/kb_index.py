"""
kb_index.py — 知识库索引构建与管理

提供 KB 全库扫描、紧凑型内存索引构建、pickle 快照持久化等功能。
从 2_crs_recommend.py 的 build_kb_index() 及相关函数迁移而来。
"""
import os
import json
import time
import pickle
import logging
from array import array
from collections import OrderedDict

from Utils.json_utils import load_json, save_json

logger = logging.getLogger(__name__)


def build_kb_index(kb, index_path=None, db_path=None):
    """
    扫描知识库一次，构建紧凑型索引。
    支持 pickle 快照持久化，避免重复扫描。

    存储策略（用 array.array 避免 Python float 对象开销）：
      - dataset_features : {ds_name → features_dict}
      - records_by_ds    : {ds_name → {
            "ids":   list[str],      record_id
            "norms": array('f'),     s_norm
            "ranks": array('f'),     s_rank
            "algos": array('b'),     algo_type 索引
        }}
      - algo_types      : list[str]  算法类型查表（编码为 byte 索引）

    Parameters
    ----------
    kb : KnowledgeBaseStorage
        知识库实例。
    index_path : str or None
        pickle 快照路径，为 None 时不保存快照。
    db_path : str or None
        数据库路径，用于判断快照是否过期。

    Returns
    -------
    dataset_features : OrderedDict
    records_by_ds    : OrderedDict
    algo_types       : list[str]
    total_records    : int
    """
    # ── 尝试加载索引快照 ──
    if index_path and os.path.exists(index_path):
        if db_path and os.path.exists(db_path):
            index_mtime = os.path.getmtime(index_path)
            db_mtime = os.path.getmtime(db_path)
            if index_mtime > db_mtime:
                logger.info("[*] 加载 KB 索引快照 (%s)...", index_path)
                t0 = time.time()
                with open(index_path, "rb") as f:
                    result = pickle.load(f)
                logger.info("    [✓] 快照加载完成: %d 数据集, 耗时 %.0fs",
                            len(result[0]), time.time() - t0)
                return result
            else:
                logger.info("[*] 快照已过期 (早于 %s)，重新扫描...", os.path.basename(db_path))
        else:
            logger.info("[*] 加载 KB 索引快照 (%s)...", index_path)
            t0 = time.time()
            with open(index_path, "rb") as f:
                result = pickle.load(f)
            logger.info("    [✓] 快照加载完成: %d 数据集, 耗时 %.0fs",
                        len(result[0]), time.time() - t0)
            return result
    else:
        logger.info("[*] KB 索引快照不存在 (%s)，将执行全库扫描...", index_path)

    logger.info("[*] 步骤 A：全库扫描构建索引（首次运行）...")
    t0 = time.time()

    dataset_features = OrderedDict()
    records_by_ds = OrderedDict()
    algo_types_list = []
    algo_to_idx = {}

    cursor = kb.conn.cursor()
    cursor.execute("SELECT key, value FROM kv_store")

    def get_algo_idx(algo):
        idx = algo_to_idx.get(algo)
        if idx is None:
            idx = len(algo_types_list)
            algo_to_idx[algo] = idx
            algo_types_list.append(algo)
        return idx

    batch_size = 50000
    processed = 0

    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break

        for key, value_str in rows:
            try:
                rec = json.loads(value_str)
            except json.JSONDecodeError:
                continue

            ds_name = rec.get("Dataset_Meta_Info", {}).get("Name")
            if not ds_name:
                continue

            if ds_name not in dataset_features:
                meta_feat = rec.get("Dataset_Meta_Info", {}).get("Meta_Features", {}).get("Explicit", {})
                if not meta_feat:
                    continue
                dataset_features[ds_name] = meta_feat

            perf = rec.get("Performance_Outcomes", {})
            s_norm = float(perf.get("Normalized_Score", 0.0) or 0.0)
            s_rank = float(perf.get("Rank_Score", 0.0) or 0.0)
            s_config_quality = float(perf.get("Config_Quality", 0.0) or 0.0)
            algo = rec.get("Algorithm_Configuration", {}).get("Algorithm", "")
            algo_idx = get_algo_idx(algo)

            if ds_name not in records_by_ds:
                records_by_ds[ds_name] = {
                    "ids": [],
                    "norms": array("f"),
                    "ranks": array("f"),
                    "config_qualities": array("f"),
                    "algos": array("b"),
                }
            ds_recs = records_by_ds[ds_name]
            ds_recs["ids"].append(key)
            ds_recs["norms"].append(s_norm)
            ds_recs["ranks"].append(s_rank)
            ds_recs["config_qualities"].append(s_config_quality)
            ds_recs["algos"].append(algo_idx)

        processed += len(rows)
        if processed % 100000 == 0:
            mem_mb = _approx_mem_mb(records_by_ds)
            logger.info("    已处理 %d 条... (%d 数据集, ~%dMB)",
                        processed, len(dataset_features), mem_mb)

    t1 = time.time()
    total_records = sum(len(v["ids"]) for v in records_by_ds.values())
    logger.info("    [✓] 扫描完成: %d 条, %d 数据集, %d 算法类型, 耗时 %.0fs",
                total_records, len(dataset_features), len(algo_types_list), t1 - t0)

    # ── 保存索引快照供下次加速启动 ──
    if index_path:
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        with open(index_path, "wb") as f:
            pickle.dump((dataset_features, records_by_ds, algo_types_list, total_records), f)
        logger.info("    [✓] 索引快照已保存: %s", index_path)

    return dataset_features, records_by_ds, algo_types_list, total_records


def _approx_mem_mb(records_by_ds):
    """估算 records_by_ds 内存占用（不含 JSON 原始数据）。"""
    total = 0
    for v in records_by_ds.values():
        n = len(v["ids"])
        total += n * 4   # norms
        total += n * 4   # ranks
        total += n * 4   # config_qualities
        total += n * 1   # algos (byte)
        total += n * 28  # ids 每个指针+对象约 28B
    return total // (1024 * 1024)
