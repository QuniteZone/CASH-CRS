#!/usr/bin/env python3
"""
快速修正: 从 SQLite 重新正确计算 performance_score 的分布统计。
"""
import os, sys, json, time, sqlite3, random
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
KB_DB_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "cash_kb.db")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. 加载 SQLite 获取 real performance_score
t0 = time.time()
conn = sqlite3.connect(KB_DB_PATH)
cursor = conn.cursor()

cursor.execute("SELECT COUNT(*) FROM kv_store")
total = cursor.fetchone()[0]
print(f"SQLite 总记录数: {total:,}")

# 抽样 200K
random.seed(42)
random_rowids = sorted(random.sample(range(1, total + 1), 200000))

perf_scores = []
sources = []
batch_size = 20000
for i in range(0, len(random_rowids), batch_size):
    batch = random_rowids[i:i + batch_size]
    placeholders = ",".join(["?"] * len(batch))
    cursor.execute(f"""
        SELECT json_extract(value, '$.Performance_Outcomes.Original_Score'),
               json_extract(value, '$.Source')
        FROM kv_store WHERE rowid IN ({placeholders})
    """, batch)
    for r in cursor.fetchall():
        if r[0] is not None:
            perf_scores.append(float(r[0]))
            sources.append(r[1] if r[1] else "Unknown")

conn.close()
print(f"有效得分: {len(perf_scores):,}, 耗时: {time.time()-t0:.1f}s")

# 2. 统计
perf_arr = np.array(perf_scores, dtype=np.float64)

# 整体统计
neg_count = int((perf_arr < 0).sum())
zero_one = perf_arr[(perf_arr >= 0) & (perf_arr <= 1)]
neg_only = perf_arr[perf_arr < 0]

print(f"\nperformance_score 统计:")
print(f"  总样本: {len(perf_arr):,}")
print(f"  负值: {neg_count:,} ({neg_count/len(perf_arr)*100:.2f}%)")
print(f"  负值范围: {neg_only.min():.2f} ~ {neg_only.max():.2f}")
print(f"  [0,1] 范围样本: {len(zero_one):,}")
print(f"  [0,1] 均值: {zero_one.mean():.4f}, 中位数: {np.median(zero_one):.4f}")

percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
perf_stats = {
    "metric": "performance_score",
    "count": len(perf_arr),
    "count_negative": neg_count,
    "count_in_0_1": int(len(zero_one)),
    "pct_negative": round(neg_count / len(perf_arr) * 100, 2),
    "note": "负值来自回归任务的 neg_rmse 等指标；百分位基于全体数据计算（稳健）",
    "min": float(perf_arr.min()),
    "max": float(perf_arr.max()),
    "mean_in_0_1": round(float(zero_one.mean()), 4),
    "median": round(float(np.median(perf_arr)), 4),
    "std": round(float(perf_arr.std()), 4),
    "percentiles": {},
}
for p in percentiles:
    perf_stats["percentiles"][f"P{p}"] = round(float(np.percentile(perf_arr, p)), 4)

pct_ge_05 = float((perf_arr >= 0.5).mean() * 100)
pct_ge_09 = float((perf_arr >= 0.9).mean() * 100)
perf_stats["pct_ge_0_5"] = round(pct_ge_05, 1)
perf_stats["pct_ge_0_9"] = round(pct_ge_09, 1)

print(f"\n完整 performance_score 百分位:")
for p in percentiles:
    print(f"  P{p:>2d}: {perf_stats['percentiles'][f'P{p}']:.4f}")
print(f"  ≥0.5: {perf_stats['pct_ge_0_5']}%")
print(f"  ≥0.9: {perf_stats['pct_ge_0_9']}%")

# 3. 更新 JSON
stats_path = os.path.join(OUTPUT_DIR, "distribution_stats.json")
with open(stats_path, "r") as f:
    stats_data = json.load(f)

# 替换 performance_score 条目
for i, m in enumerate(stats_data["metrics"]):
    if m["metric"] == "performance_score":
        stats_data["metrics"][i] = perf_stats
        break

stats_data["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
stats_data["meta"]["note"] = "performance_score 从 SQLite 直接抽样计算"

with open(stats_path, "w", encoding="utf-8") as f:
    json.dump(stats_data, f, ensure_ascii=False, indent=2)
print(f"\n[✓] distribution_stats.json 已更新")
