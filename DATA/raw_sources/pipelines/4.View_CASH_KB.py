"""
4.View_CASH_KB.py — CASH 知识库内容查看工具

【功能概述】
一个轻量级的数据查看脚本，用于快速浏览 CASH 知识库（SQLite）中的内容。
从 cash_kb.db 中随机抽取 5 条记录，解析嵌套 JSON 并提取核心字段
（数据集名称、算法、归一化得分、数据来源）以表格形式展示。

【实现逻辑】

- 自动定位数据库路径：基于当前文件位置向上回溯三级找到项目根目录
  DATA/Storage/cash_kb.db
- 检查数据库文件是否存在，若不存在则提示先运行 3.Build_CASH_KB.py
- 连接 SQLite，获取 kv_store 表的总记录数
- 使用 ORDER BY RANDOM() LIMIT 5 随机抽取 5 条记录
- 对每条记录的 value（JSON 字符串）执行 json.loads 解析
- 提取嵌套字段:
  - Dataset_Meta_Info.Name
  - Algorithm_Configuration.Algorithm
  - Performance_Outcomes.Normalized_Score
  - Source
- 使用 pandas DataFrame 打印格式化的表格

【使用方式】
直接运行: python 4.View_CASH_KB.py
无需任何参数，自动查找数据库文件。
"""

import sqlite3
import json
import pandas as pd
import os
import sys

def view_database_sample():
    # 自动定位数据库路径
    # 当前文件在 pipelines/ 下，项目根目录为上一级
    current_dir = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(current_dir, "../../.."))
    db_path = os.path.join(PROJECT_ROOT, "DATA", "Storage", "cash_kb.db")

    if not os.path.exists(db_path):
        print(f"[!] 数据库文件不存在: {db_path}")
        print("请先运行 3.Build_CASH_KB.py 构建知识库。")
        sys.exit(0)

    print(f"[*] 正在连接数据库: {db_path}")
    conn = sqlite3.connect(db_path)

    # 获取总记录数
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT COUNT(*) FROM kv_store")
        total_count = cursor.fetchone()[0]
        print(f"[*] 知识库当前总记录数: {total_count}\n")
    except sqlite3.OperationalError:
        print("[!] 数据库中没有找到 kv_store 表，可能尚未成功写入数据。")
        sys.exit(0)

    if total_count > 0:
        print("-" * 60)
        print("随机抽取 5 条记录核心字段展示:")
        print("-" * 60)
        # 随机查 5 条
        cursor.execute("SELECT key, value FROM kv_store ORDER BY RANDOM() LIMIT 5")
        rows = cursor.fetchall()

        data = []
        for key, value_str in rows:
            try:
                val_dict = json.loads(value_str)
                po = val_dict.get("Performance_Outcomes", {})
                data.append({
                    "知识ID (Key)": key,
                    "数据集名称": val_dict.get("Dataset_Meta_Info", {}).get("Name", "Unknown"),
                    "算法": val_dict.get("Algorithm_Configuration", {}).get("Algorithm", "Unknown"),
                    "指标": po.get("Original_Metric", "N/A"),
                    "性能分[0,1]": po.get("Performance_Score", "N/A"),
                    "难度分[0,1]": po.get("Difficulty_Score", "N/A"),
                    "归一化得分": po.get("Normalized_Score", "N/A"),
                    "配置质量[0,1]": po.get("Config_Quality", "N/A"),
                    "数据来源": val_dict.get("Source", "Unknown")
                })
            except json.JSONDecodeError:
                data.append({"知识ID (Key)": key, "数据集名称": "JSON解析失败", "算法": "-", "归一化得分": "-", "数据来源": "-"})

        df = pd.DataFrame(data)
        # 打印表格
        print(df.to_string(index=False))
        print("-" * 60)
        print("\n提示: value 字段原本是包含完整元特征和超参数的嵌套 JSON 字符串。")
        print("      为了直观展示，此脚本已将嵌套字典解析并提取了关键字段。")

    conn.close()

if __name__ == "__main__":
    view_database_sample()
