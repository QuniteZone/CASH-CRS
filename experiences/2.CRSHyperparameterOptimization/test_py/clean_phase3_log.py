#!/usr/bin/env python3
"""
Phase 3 日志清理脚本 — 过滤正常 info，仅保留警告、错误、失败信息。

用法：
    python test_py/clean_phase3_log.py                                    # 清理默认日志
    python test_py/clean_phase3_log.py --input logs/run_phase3.log        # 指定输入文件
    python test_py/clean_phase3_log.py --output logs/run_phase3_abnormal.log  # 指定输出
"""

import argparse
import os
import re

# 需要保留的行模式（匹配任意一条即保留）
_KEEP_PATTERNS = [
    re.compile(r"\[WARNING\]"),
    re.compile(r"Warning:"),
    re.compile(r"resource_tracker"),
    re.compile(r"TIMEOUT"),
    re.compile(r"\[INFO\]\s+x "),
    re.compile(r"failed IDs:"),
    re.compile(r"\[INFO\]\s{4}\w+_\w+:\s"),
    re.compile(r"Phase 3 完成"),
    re.compile(r"成功:\s*\d+,\s*跳过:\s*\d+,\s*失败:\s*\d+"),
    re.compile(r"耗时:\s*[\d.]+\s*分钟"),
    re.compile(r"={5,}"),
]

# 明确需要删除的行模式（即使匹配 _KEEP_PATTERNS 也排除）
_REMOVE_PATTERNS = [
    re.compile(r"\[INFO\]\s{5,}\+ "),
    re.compile(r"\[INFO\]\s{2,}\+ "),
    re.compile(r"\[INFO\]\s+日志文件:"),
    re.compile(r"\[INFO\]\s+发现\s+\d+\s+个推荐文件"),
    re.compile(r"\[INFO\]\s+待处理数据集:"),
    re.compile(r"\[INFO\]\s+设备模式:"),
    re.compile(r"\[INFO\]\s+\[RUN\]"),
    re.compile(r"\[INFO\]\s+进度:"),
    re.compile(r"\[INFO\]\s{3}GPU="),
]

# [DONE] 只保留包含 "failed" 的
_DONE_FAILED_PATTERN = re.compile(r"\[DONE\].+failed")


def should_keep(line):
    """判断一行是否应保留（True=保留）。"""
    # 先检查是否匹配删除模式
    for pat in _REMOVE_PATTERNS:
        if pat.search(line):
            return False
    # [DONE] 无失败的不保留
    if "[DONE]" in line and "failed" not in line:
        return False
    # 检查是否匹配保留模式
    for pat in _KEEP_PATTERNS:
        if pat.search(line):
            return True
    # 空行不保留
    if not line.strip():
        return False
    return False


def clean_log(input_path, output_path):
    """读取日志，过滤后写入输出文件。"""
    if not os.path.exists(input_path):
        print(f"[ERROR] 文件不存在: {input_path}")
        return False

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    kept = []
    for line in lines:
        if should_keep(line):
            kept.append(line)

    # 去重相邻的相同分隔线（多个 === 只留一个）
    cleaned = []
    prev_is_sep = False
    for line in kept:
        is_sep = bool(re.match(r"^={5,}", line.strip()))
        if is_sep and prev_is_sep:
            continue
        cleaned.append(line)
        prev_is_sep = is_sep

    total = len(lines)
    kept_count = len(cleaned)
    removed = total - kept_count

    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(cleaned)

    print(f"  输入: {input_path} ({total} 行)")
    print(f"  输出: {output_path} ({kept_count} 行)")
    print(f"  删除: {removed} 行正常日志 ({removed/total*100:.1f}%)")
    return True


def main():
    parser = argparse.ArgumentParser(description="Phase 3 日志清理：仅保留警告/错误/失败信息")
    parser.add_argument("--input",
                        default=os.path.join(
                            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "logs", "run_phase3.log"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_clean{ext}"

    print(f"清理日志...")
    clean_log(args.input, args.output)


if __name__ == "__main__":
    main()
