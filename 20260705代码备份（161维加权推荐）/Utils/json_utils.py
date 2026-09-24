"""
json_utils.py — JSON 文件读写工具
"""
import os
import json


def save_json(data, path):
    """保存 JSON 文件，自动创建父目录。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def load_json(path):
    """加载 JSON 文件，不存在时返回 None。"""
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
