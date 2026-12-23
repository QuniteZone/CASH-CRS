#!/usr/bin/env python
"""从试次级产物里提取“各方法为什么好 / 为什么差”的行为证据。

对 35 数据集 v2 实验的每个 (方法, 数据集) run，读取
  <run_root>/<METHOD>/<dataset>/seed_42/attempt_*/result/*.csv.gz        （每 trial 一行）
  <run_root>/<METHOD>/<dataset>/seed_42/attempt_*/result/*.final.csv.gz  （被选中的那一行）
计算：
  * 预算消耗：trial 数、成功数、崩溃数、去重后配置数
  * 搜索广度：覆盖的算法族数、树模型试次占比、首次试到树模型的轮次
  * 收敛速度：达到本次 run 最优验分所需的轮次
  * 相对“全场最优验分”的差距与首次追上的轮次
  * 时间成本：单次 fit 平均秒数

CASH-CRS 用新配方（`cash_crs_tuning_fusion_final{,_reg}`），
五个基线用 `cash_comparison_35ds_v2_b100c50`；两者预算不同（50 vs 100），
表里并排列出。

输出 analysis/why_methods_35ds.csv，并打印按方法的汇总。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CMP = "cash_comparison_35ds_v2_b100c50"
PER_DS = ROOT / "results" / CMP / "aggregate" / "per_dataset.csv"
PER_DS_CASH = (ROOT / "results" / "cash_crs_tuning_fusion_final_all"
               / "aggregate" / "per_dataset.csv")
OUT = ROOT / "analysis" / "why_methods_35ds.csv"

# (run 根目录, {目录名: 汇总表方法名}, 只收该任务的数据集或 None)
# CASH-CRS 新配方分两个目录重跑（分类 / 回归），每个目录里都留着另一任务的
# 旧 run，必须按任务过滤，否则同一 (方法, 数据集) 会出现两行、把名次算错。
SOURCES = [
    (ROOT / "runs" / CMP,
     {"RS": "RS", "BO": "BO", "AC": "AC", "AMG": "AMG", "LLMCASH": "LLM-CASH"},
     None),
    (ROOT / "runs" / "cash_crs_tuning_fusion_final",
     {"CASH-CRS": "CASH-CRS"}, "classification"),
    (ROOT / "runs" / "cash_crs_tuning_fusion_final_reg",
     {"CASH-CRS": "CASH-CRS"}, "regression"),
]

TREE = {"xgboost", "lightgbm", "catboost", "random_forest", "extra_trees",
        "hist_gradient_boosting", "gradient_boosting", "decision_tree"}
LINEAR = {"ridge", "linear_model", "elastic_net", "sgd", "liblinear_svc",
          "libsvm_svc", "passive_aggressive"}
NEIGH = {"k_nearest_neighbors", "gaussian_nb", "bernoulli_nb", "qda", "lda"}

SCORES: dict[tuple[str, str], np.ndarray] = {}


def pick(attempts: list[Path]) -> Path | None:
    """同一 run 可能有多个 attempt，取结果文件最新的那个。"""
    best, best_t = None, -1.0
    for a in attempts:
        fin = sorted(a.glob("result/*.final.csv.gz"))
        if not fin:
            continue
        t = fin[-1].stat().st_mtime
        if t > best_t:
            best, best_t = a, t
    return best


def first_pos_at(scores: np.ndarray, target: float, tol: float = 0.02) -> float:
    """首次进入 target 的 2% 容差带所需的轮次（1 起）；没达到记 NaN。"""
    hit = np.where(scores <= target * (1 + tol))[0]
    return float(hit[0] + 1) if len(hit) else np.nan


def one(method: str, dataset: str, attempt: Path) -> dict:
    trials = [p for p in attempt.glob("result/*.csv.gz")
              if not p.name.endswith(".final.csv.gz")]
    if not trials:
        return {}
    t = pd.read_csv(trials[0])
    fin = pd.read_csv(sorted(attempt.glob("result/*.final.csv.gz"))[-1])

    t["pos"] = np.arange(1, len(t) + 1)
    ok = t[t["status"] == "SUCCESS"].copy()
    if ok.empty:
        return {}

    best_i = ok["score"].idxmin()
    best_val = float(ok.loc[best_i, "score"])
    span = float(ok["score"].max() - best_val) or 1.0

    algo = ok["algorithm"].astype(str)
    SCORES[(method, dataset)] = ok["score"].to_numpy(dtype=float)
    tree_mask = algo.isin(TREE)

    return {
        "method": method, "dataset": dataset,
        "n_trials": len(t), "n_ok": len(ok), "n_crash": len(t) - len(ok),
        "n_algo": int(algo.nunique()),
        "n_unique_cfg": int(ok["config"].nunique()),
        "tree_share": float(tree_mask.mean()),
        "linear_share": float(algo.isin(LINEAR).mean()),
        "neigh_share": float(algo.isin(NEIGH).mean()),
        "first_tree_pos": (int(ok.loc[tree_mask, "pos"].min())
                           if tree_mask.any() else np.nan),
        "best_val": best_val,
        "best_val_pos": int(ok.loc[best_i, "pos"]),
        "hit1pct_pos": int(ok.loc[ok["score"] <= best_val + 0.01 * span,
                                "pos"].min()),
        "best_algo": str(ok.loc[best_i, "algorithm"]),
        "final_algo": str(fin.loc[0, "algorithm"]),
        "final_val": float(fin.loc[0, "validation_score"]),
        "final_test": float(fin.loc[0, "score"]),
        "mean_fit_s": float(ok["elapsed_seconds"].mean()),
    }


def test_scores() -> pd.DataFrame:
    """六方法的测试集分数（基线来自对比实验，CASH-CRS 来自新配方重跑）。"""
    a = pd.read_csv(PER_DS)
    a = a[a["kind"] == "method"][["dataset", "task_type", "entity", "score"]]
    # 对比实验目录里的 CASH-CRS 是旧配方，下面用新配方重跑的结果覆盖
    a = a[a["entity"] != "CASH-CRS"]
    a = a.rename(columns={"entity": "method"})
    b = pd.read_csv(PER_DS_CASH)
    b = b[b["kind"] == "method"][["dataset", "task_type", "entity",
                                  "score", "r2", "accuracy"]]
    b = b[b["entity"] == "CASH-CRS"].rename(columns={"entity": "method"})
    b = b[["dataset", "task_type", "method", "score"]]
    return pd.concat([a, b], ignore_index=True)


def llm_stats() -> pd.DataFrame:
    """从 AMG / LLM-CASH 的运行日志里取“提议是否真的来自 LLM”。

    AMG 每个迭代一次调用；LLM-CASH 每 10 个配置一次查询。
    两个方法都会在 LLM 提议不可用时用随机配置兜底，兜底比例直接决定
    “知识/LLM 驱动”这条卖点要打几折，因此单独统计。
    """
    import ast
    import re

    root = ROOT / "runs" / CMP
    rows = []
    for mdir, label in (("AMG", "AMG"), ("LLMCASH", "LLM-CASH")):
        for f in sorted((root / mdir).glob("*/seed_42/attempt_*/logs/*.log")):
            ds = f.relative_to(root / mdir).parts[0]
            txt = f.read_text(errors="ignore")
            # 日志里每轮都打一次累计统计，只有最后一条是整轮 run 的结果
            m = re.findall(r"AMG cumulative stats: (\{[^}]*\})", txt)
            r = re.findall(r"llm_config_rate=([\d.]+)", txt)
            q = re.findall(r"第 (\d+) 次查询", txt)
            if m:
                st = ast.literal_eval(m[-1])
                rows.append({"method": label, "dataset": ds,
                             "n_call": st["n_ask"],
                             "fallback_rate": st["random_fallback_rate"],
                             "parse_fail_rate": st["parse_fail_rate"]})
            elif r:
                rows.append({"method": label, "dataset": ds,
                             "n_call": int(max(q)) if q else np.nan,
                             "fallback_rate": 1 - float(r[-1]),
                             "parse_fail_rate": 0.0})
    # 同一数据集可能有多个 attempt；取调用次数最多的那条（= 真正跑完的）
    d = (pd.DataFrame(rows)
         .sort_values("n_call")
         .drop_duplicates(["method", "dataset"], keep="last"))
    d.to_csv(ROOT / "analysis" / "why_methods_llm.csv", index=False)
    return d


def main() -> int:
    ts = test_scores()
    task_of = dict(zip(ts["dataset"], ts["task_type"]))

    rows = []
    for root, mapping, only_task in SOURCES:
        if not root.is_dir():
            continue
        for ddir in sorted(root.glob("*/")):
            name = ddir.name
            if name not in mapping:
                continue
            for d in sorted(ddir.iterdir()):
                if not d.is_dir():
                    continue
                if only_task is not None and task_of.get(d.name) != only_task:
                    continue
                att = pick(sorted(d.glob("seed_42/attempt_*")))
                if att is None:
                    continue
                r = one(mapping[name], d.name, att)
                if r:
                    rows.append(r)
    df = pd.DataFrame(rows)

    df = df.merge(ts, on=["dataset", "method"], how="inner", suffixes=("", "_ts"))

    # 名次沿用汇总表口径：每个数据集内对可用方法排名，并列取平均名次。
    def rk(s: pd.Series) -> pd.Series:
        return s.rank(method="average", ascending=True)

    df["agg_rank"] = df.groupby("dataset")["score"].transform(rk)
    df["agg_score"] = df["score"]
    df = df.drop(columns=["score", "score_ts"], errors="ignore")

    # ── 相对“全场最优”的差距与速度 ──
    # boss = 六方法里该数据集上验分最好的那个。验证分是每个方法自己优化的
    # 目标，所以这是“可搜索上限”的代理：gap_to_boss 大 = 没找好，
    # pos_reach_boss2pct 大 / NaN = 找得慢或根本没找到。
    boss_by_ds = df.groupby("dataset")["best_val"].min()
    df["gap_to_boss"] = ((df["best_val"] - df["dataset"].map(boss_by_ds))
                         / df["dataset"].map(boss_by_ds).abs().clip(lower=1e-12))
    df["pos_reach_boss2pct"] = [
        first_pos_at(SCORES[(m, d)], boss_by_ds[d])
        for m, d in zip(df["method"], df["dataset"])]

    df = df.sort_values(["dataset", "method"]).reset_index(drop=True)
    df.to_csv(OUT, index=False)

    pd.set_option("display.width", 220)
    g = df.groupby("method").agg(
        n=("dataset", "size"),
        rank=("agg_rank", "mean"),
        trials=("n_trials", "mean"),
        ok=("n_ok", "mean"),
        crash=("n_crash", "mean"),
        uniq=("n_unique_cfg", "mean"),
        algo=("n_algo", "mean"),
        tree=("tree_share", "mean"),
        first_tree=("first_tree_pos", "median"),
        best_pos=("best_val_pos", "median"),
        pos_boss=("pos_reach_boss2pct", "median"),
        gap_boss=("gap_to_boss", "median"),
        fit_s=("mean_fit_s", "mean"),
    ).round(3)
    print(g.to_string())

    lm = llm_stats()
    print("\n=== LLM 提议的可用率（1 - 随机兜底比例）")
    print(lm.groupby("method").agg(
        n=("dataset", "size"), calls=("n_call", "median"),
        fallback=("fallback_rate", "median"),
        fallback_max=("fallback_rate", "max")).round(3).to_string())

    print(f"\nwrote {OUT} 与 analysis/why_methods_llm.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
