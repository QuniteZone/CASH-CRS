"""
pipeline_state.py — 流水线状态管理工具

提供实验流水线阶段的状态跟踪功能。
从 experiences/2.CRSHyperparameterOptimization/utils.py 迁移而来。
"""
from datetime import datetime

from Utils.json_utils import load_json, save_json


def load_pipeline_status(config):
    """加载流水线状态，不存在则新建。"""
    from Utils.config_loader import load_config as _lc
    status_path = config["paths"]["pipeline_status"]
    status = load_json(status_path)
    if status is None:
        status = {
            "pipeline_version": config.get("experiment", {}).get("version", "1.0"),
            "phases": {}
        }
        save_json(status, status_path)
    return status


def save_pipeline_status(config, status):
    """保存流水线状态。"""
    save_json(status, config["paths"]["pipeline_status"])


def get_phase_status(config, status, phase_key):
    """获取某个阶段的状态。"""
    return status.get("phases", {}).get(phase_key, {}).get("status", "pending")


def set_phase_status(config, status, phase_key, status_value, detail=None):
    """设置某个阶段的状态。"""
    now = datetime.now().isoformat(timespec="seconds")
    entry = {"status": status_value}
    if status_value == "completed":
        entry["completed_at"] = now
    if detail:
        entry.update(detail)
    status.setdefault("phases", {})[phase_key] = entry
    save_pipeline_status(config, status)
