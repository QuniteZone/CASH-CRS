#!/usr/bin/env python3
"""Quick quantified analysis of root causes - only scans relevant datasets."""

import os, sys, json, math
import numpy as np
import sqlite3
from collections import defaultdict

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "../../../.."))
CHECKPOINT_PATH = os.path.join(CURRENT_DIR, "2.checkpoint.jsonl")
KB_DB_PATH = os.path.join(PROJECT_ROOT, "DATA", "Storage", "cash_kb.db")
DATA_DIR = os.path.join(PROJECT_ROOT, "DATA", "SourceDatasets")

# Load checkpoint
results = []
with open(CHECKPOINT_PATH) as f:
    for line in f:
        if line.strip():
            results.append(json.loads(line))
completed = [r for r in results if r.get("status") == "completed" and r.get("original_score") is not None]

print(f"总配置: {len(results)}, 已完成: {len(completed)}")
print()

# Load KB hyperparams
conn = sqlite3.connect(KB_DB_PATH)
cur = conn.cursor()
kb_cache = {}
cur.execute("SELECT key, value FROM kv_store")
for key, val_str in cur.fetchall():
    try:
        kb_cache[key] = json.loads(val_str)
    except:
        pass
for r in completed:
    cid = r["config_id"]
    kr = kb_cache.get(cid, {})
    r["_orig_hp"] = kr.get("Algorithm_Configuration", {}).get("Hyperparameters", {})

# Get dataset info from KB meta_features cache (fast, no CSV IO)
META_CACHE_PATH = os.path.join(PROJECT_ROOT, "DATA", "raw_sources",
    "Meta_Features_Cache_20260410_162450.json")
dataset_sizes = {}
dataset_cols = {}
if os.path.exists(META_CACHE_PATH):
    with open(META_CACHE_PATH) as f:
        meta_cache = json.load(f)
    for dset, info in meta_cache.items():
        shape = info.get("shape", [0, 0])
        if isinstance(shape, (list, tuple)) and len(shape) >= 2:
            dataset_sizes[dset] = shape[0]
            dataset_cols[dset] = shape[1]

DL_ALGOS = {"NeuralNetTorch", "NeuralNetFastAI", "Resnet", "SAINT", "TabPFN",
            "FT Transformer", "FTTransformer"}
GBDT_ALGOS = {"GradientBoostingClassifier", "GradientBoostingClas",
              "GradientBoostingTree", "gradient_boosting"}

LARGE = 0.3

def get_root_causes(r):
    algo = r.get("algorithm", "")
    source = r.get("kb_source", "")
    hp = r.get("_orig_hp", {})
    lr = hp.get("learning_rate") or hp.get("eta")
    ds = r.get("dataset_name", "")
    n_rows = dataset_sizes.get(ds, 0)
    n_cols = dataset_cols.get(ds, 0)

    causes = []
    if algo in GBDT_ALGOS:
        causes.append(("A1", "GradientBoosting -> HistGradientBoosting (算法别名)"))
    if algo in DL_ALGOS:
        causes.append(("A2", f"DL({algo}) -> sklearn MLP (参数全丢)"))
    if lr is not None and isinstance(lr, (int, float)) and lr > 1.0:
        causes.append(("A3", f"learning_rate={lr} clamped to 1.0"))
    if any(k.startswith("module__") or k.startswith("params__") for k in hp):
        causes.append(("A4", "module__/params__架构参数丢弃"))
    if source == "AutoSklearn":
        causes.append(("A5", "AutoSklearn 60s时间预算CV"))
    if n_rows > 10000:
        causes.append(("B1", f"降采样{n_rows}->10000"))
    if n_cols > 300:
        causes.append(("C1", f"PCA降维{n_cols}->min(300,样本)"))
    if not causes:
        causes.append(("OTHER", "未匹配已知模式"))
    return causes

# Count
large_diff = [r for r in completed if r.get("score_diff") is not None and abs(r["score_diff"]) > LARGE]

cause_counts = defaultdict(int)
for r in large_diff:
    for code, desc in get_root_causes(r):
        cause_counts[code] += 1

print(f"  |diff| > {LARGE} 的配置: {len(large_diff)}/{len(completed)}\n")

for code, desc in [("A1", "GBDT->HistGBDT"), ("A2", "DL->MLP"),
                    ("A3", "lr clamping"), ("A4", "module__ drop"),
                    ("A5", "AutoSklearn预算"), ("B1", "降采样"),
                    ("C1", "PCA"), ("OTHER", "其他")]:
    c = cause_counts.get(code, 0)
    pct = c / max(len(large_diff), 1) * 100
    print(f"  {code}: {desc:<20s} {c:3d} 配置 ({pct:.0f}%)")
print()

# Group by cause pattern
grouped = defaultdict(list)
for r in large_diff:
    causes = get_root_causes(r)
    key = "+".join(sorted(set(c[0] for c in causes)))
    grouped[key].append(r)

print("  [...] 以下显示根因+典型配置")
print()
for key, entries in sorted(grouped.items(), key=lambda x: -len(x[1])):
    all_labels = set()
    for e in entries:
        for c, d in get_root_causes(e):
            all_labels.add(d)
    print(f"  [{key}] ({len(entries)}个) {'; '.join(sorted(all_labels)[:3])}")
    for e in entries[:3]:
        ds = e.get("dataset_name", "")
        sz = dataset_sizes.get(ds, "?")
        print(f"    {e['config_id'][:24]:24s} orig={e['original_score']:.4f} "
              f"reval={e['avg_score']:.4f} diff={e['score_diff']:+.4f} "
              f"algo={e['algorithm'][:18]:18s} rows={sz}")
    if len(entries) > 3:
        print(f"    ... +{len(entries)-3}")
    print()

# Correlation analysis
all_orig = [r["original_score"] for r in completed]
all_new = [r["avg_score"] for r in completed]
corr_all = np.corrcoef(all_orig, all_new)[0, 1]

print(f"  全部配置 ({len(completed)}):       corr = {corr_all:.4f}")

# Exclude known mapping issues
for name, filt in [
    ("排除GBDT别名", lambda r: r.get("algorithm") not in GBDT_ALGOS),
    ("排除DL别名", lambda r: r.get("algorithm") not in DL_ALGOS),
    ("排除AutoSklearn", lambda r: r.get("kb_source") != "AutoSklearn"),
    ("排除A1+A2+AskL", lambda r: r.get("algorithm") not in GBDT_ALGOS
                                   and r.get("algorithm") not in DL_ALGOS
                                   and r.get("kb_source") != "AutoSklearn"),
]:
    f = [r for r in completed if filt(r)]
    if len(f) > 1:
        o = [r["original_score"] for r in f]
        n = [r["avg_score"] for r in f]
        c = np.corrcoef(o, n)[0, 1]
        print(f"  {name:<25s} ({len(f):3d}): corr = {c:.4f}")

print()

# Top 20 with cause
print("  差异最大的20个配置 (含根因代码):")
for r in sorted(completed, key=lambda r: abs(r.get("score_diff", 0)), reverse=True)[:20]:
    causes = get_root_causes(r)
    codes = "+".join(c[0] for c in causes)
    ds = r.get("dataset_name", "")
    sz = dataset_sizes.get(ds, "?")
    print(f"  |diff|={abs(r['score_diff']):.4f} [{codes}] {r['config_id'][:20]:20s} "
          f"orig={r['original_score']:.4f} reval={r['avg_score']:.4f} "
          f"algo={r['algorithm'][:18]:18s} rows={sz}")

print()
print("结论: 主要差异源是配置映射误差(算法别名、参数clamping、参数drop)，")
print("其次是评估协议差异(AutoSklearn时间预算)。降采样和PCA影响较小。")
