import argparse
import ast
import hashlib
import json
import os
import sqlite3
from typing import Optional

import pandas as pd


def infer_task_type(metric: str) -> str:
    """根据 metric 推断任务类型"""
    if not isinstance(metric, str) or not metric.strip():
        return "unknown"
    m = metric.strip().lower()
    cls_metrics = {
        "accuracy", "balanced_accuracy", "bal_accuracy",
        "f1", "f1_macro", "f1_micro", "f1_weighted",
        "macrof1",
        "precision", "precision_macro", "precision_micro", "precision_weighted",
        "recall", "recall_macro", "recall_micro", "recall_weighted",
        "roc_auc", "auc", "average_precision",
        "log_loss", "matthews_correlation_coefficient", "cohen_kappa",
    }
    reg_metrics = {
        "r2", "r2_score",
        "mean_absolute_error", "mean_squared_error",
        "root_mean_squared_error",
        "mean_squared_log_error", "median_absolute_error",
        "neg_rmse",
    }
    if m in cls_metrics:
        return "classification"
    elif m in reg_metrics:
        return "regression"
    else:
        return "unknown"


# 性能指标列 (有序: 优先级从高到低)
METRIC_COLUMNS = [
    ("macrof1", "macrof1"),         # F1 first
    ("accuracy", "accuracy"),        # Accuracy second
    ("bal_accuracy", "bal_accuracy"),# Balanced accuracy
]


def parse_parameters(param_str: str) -> dict:
    if param_str is None:
        return {}
    if isinstance(param_str, float) and pd.isna(param_str):
        return {}
    param_str = str(param_str).strip()
    if param_str == "":
        return {}

    params = {}
    pairs = param_str.split(",")
    for pair in pairs:
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        key, raw_value = pair.split("=", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if key == "":
            continue

        if raw_value == "None":
            value = None
        elif raw_value == "True":
            value = True
        elif raw_value == "False":
            value = False
        else:
            try:
                value = ast.literal_eval(raw_value)
            except Exception:
                value = raw_value

        params[key] = value

    return params


def canonical_config_str(config: dict) -> str:
    return json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class SqliteDeduper:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=MEMORY")
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute("CREATE TABLE IF NOT EXISTS seen (k TEXT PRIMARY KEY)")
        self.conn.commit()

    def close(self):
        self.conn.commit()
        self.conn.close()

    def is_new(self, key: str) -> bool:
        cur = self.conn.execute("INSERT OR IGNORE INTO seen(k) VALUES (?)", (key,))
        return cur.rowcount == 1


def make_key(dataset_id: str, algorithm: str, metric: str, performance_score: float, config_str: str) -> str:
    score_str = format(float(performance_score), ".17g")
    raw = "\x1f".join([dataset_id, algorithm, metric, score_str, config_str])
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).hexdigest()


def extract_pmlb_data(input_file: str, output_file: str, chunk_size: int, limit: Optional[int], keep_dedupe_db: bool) -> dict:
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    dedupe_db_path = output_file + ".dedupe.sqlite"
    deduper = SqliteDeduper(dedupe_db_path)

    stats = {
        "total_read": 0,
        "kept": 0,
        "skipped_empty_config": 0,
        "skipped_invalid_score": 0,
        "skipped_duplicates": 0,
    }

    column_names = ["dataset", "classifier", "parameters", "accuracy", "macrof1", "bal_accuracy"]
    reader = pd.read_csv(
        input_file,
        sep="\t",
        names=column_names,
        header=None,
        chunksize=chunk_size,
        dtype={"dataset": "string", "classifier": "string", "parameters": "string"},
        keep_default_na=False,
    )

    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    print(f"Chunk size: {chunk_size}")
    if limit is not None:
        print(f"Limit: {limit}")
    print("Start...")

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("[\n")
            first_written = True

            for chunk in reader:
                chunk["accuracy"] = pd.to_numeric(chunk["accuracy"], errors="coerce")

                for _, row in chunk.iterrows():
                    stats["total_read"] += 1
                    if limit is not None and stats["total_read"] > limit:
                        raise StopIteration

                    dataset_id = str(row["dataset"]).strip()
                    algorithm = str(row["classifier"]).strip()
                    params_raw = row["parameters"]
                    config = parse_parameters(params_raw)
                    if not config:
                        stats["skipped_empty_config"] += 1
                        continue

                    # 动态提取指标: 按优先级取第一个非空值
                    score = None
                    metric_name = None
                    for col, m_name in METRIC_COLUMNS:
                        val = row.get(col)
                        if val is not None and not (isinstance(val, float) and pd.isna(val)):
                            score = val
                            metric_name = m_name
                            break

                    if score is None:
                        stats["skipped_invalid_score"] += 1
                        continue

                    config_str = canonical_config_str(config)
                    k = make_key(dataset_id, algorithm, metric_name, float(score), config_str)
                    if not deduper.is_new(k):
                        stats["skipped_duplicates"] += 1
                        continue

                    record = {
                        "algorithm": algorithm,
                        "configuration": config,
                        "performance_score": float(score),
                        "metric": metric_name,
                        "task_type": infer_task_type(metric_name),
                        "dataset_id": dataset_id,
                    }

                    if not first_written:
                        f.write(",\n")
                    else:
                        first_written = False
                    f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))

                    stats["kept"] += 1
                    if stats["total_read"] % 200000 == 0:
                        print(
                            " ".join(
                                [
                                    f"read={stats['total_read']}",
                                    f"kept={stats['kept']}",
                                    f"skip_empty={stats['skipped_empty_config']}",
                                    f"dup={stats['skipped_duplicates']}",
                                ]
                            )
                        )

            f.write("\n]\n")

    except StopIteration:
        with open(output_file, "a", encoding="utf-8") as f:
            f.write("\n]\n")

    finally:
        deduper.close()

    print(
        " ".join(
            [
                "Done.",
                f"read={stats['total_read']}",
                f"kept={stats['kept']}",
                f"skip_empty={stats['skipped_empty_config']}",
                f"skip_bad_score={stats['skipped_invalid_score']}",
                f"dup={stats['skipped_duplicates']}",
            ]
        )
    )
    if keep_dedupe_db:
        print(f"Dedupe DB: {dedupe_db_path}")
    else:
        try:
            os.remove(dedupe_db_path)
        except Exception:
            pass
    return stats


def default_input_path() -> str:
    home = os.path.expanduser("~")
    return os.path.join(home,
        r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/"
        r"文档资料/六个源文件/PMLB/sklearn-benchmarks/notebooks/sklearn-benchmark6-data.tsv/sklearn-benchmark6-data.tsv")


def default_output_path() -> str:
    home = os.path.expanduser("~")
    return os.path.join(home,
        r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/"
        r"tools/3.PMLB/data/PMLB_benchmarks_clean.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", dest="input_file", default=default_input_path())
    parser.add_argument("--output", dest="output_file", default=default_output_path())
    parser.add_argument("--chunk-size", dest="chunk_size", type=int, default=50000)
    parser.add_argument("--limit", dest="limit", type=int, default=None)
    parser.add_argument("--keep-dedupe-db", dest="keep_dedupe_db", action="store_true")
    args = parser.parse_args()

    extract_pmlb_data(
        input_file=args.input_file,
        output_file=args.output_file,
        chunk_size=args.chunk_size,
        limit=args.limit,
        keep_dedupe_db=args.keep_dedupe_db,
    )


if __name__ == "__main__":
    main()
