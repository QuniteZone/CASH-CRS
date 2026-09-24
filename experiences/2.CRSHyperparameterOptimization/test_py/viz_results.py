"""
viz_results.py — CRS 推荐结果可视化

生成 4 张分析图，保存到 temp_datasets/ 目录。
"""

import os, json, math
import numpy as np
from collections import Counter, OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

plt.rcParams["font.family"] = "WenQuanYi Micro Hei"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_datasets")
OUT = BASE
DATASETS = ["biomed_481", "breast_45669", "kc2_1063", "mfeat-karhunen_16"]

ALPHA_CMAP = plt.cm.viridis


def load(name):
    p = os.path.join(BASE, f"{name}_crs_test.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def build_weight_stats(data):
    """为每个权重组提取统计量"""
    rows = []
    for wid, w in data["weights"].items():
        items = w["top_50"]
        n_items = len(items)
        n_sources = len(set(it["dataset_name"] for it in items))
        algo_cnt = Counter(it["algorithm_type"] for it in items)
        rows.append({
            "wid": wid,
            "alpha": w["alpha"],
            "beta": w["beta"],
            "gamma": w["gamma"],
            "n_items": n_items,
            "n_sources": n_sources,
            "n_algos": len(algo_cnt),
        })
    return rows


def fig1_rec_count_by_alpha(all_stats):
    """图1: 不同α值下，各权重组实际推荐条数"""
    n = len(all_stats)
    cols = min(n, 3)
    rows = math.ceil(n / 3)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)
    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63"]

    for idx, (ds_name, stats) in enumerate(all_stats):
        ax = axes[idx // cols][idx % cols]
        alphas = sorted(set(s["alpha"] for s in stats))

        for a in alphas:
            group = [s for s in stats if s["alpha"] == a]
            vals = [s["n_items"] for s in group]
            ax.scatter([a] * len(vals), vals, s=15, alpha=0.5,
                       color=colors[idx % len(colors)], zorder=3)
            ax.plot([a] * len(vals), vals, color=colors[idx % len(colors)],
                    alpha=0.15, linewidth=0.5)

        means = [np.mean([s["n_items"] for s in stats if s["alpha"] == a])
                 for a in alphas]
        ax.plot(alphas, means, color="black", linewidth=1.5,
                marker="o", markersize=4, label="均值")

        ax.set_xlabel("α")
        ax.set_ylabel("推荐条数")
        ax.set_title(f"{ds_name}")
        ax.set_ylim(0, 55)
        ax.axhline(y=50, color="gray", linestyle="--", alpha=0.3, label="目标50条")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    # 隐藏多余的子图
    for idx in range(len(all_stats), rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("图1: 不同 α 下各权重组的实际推荐条数（同源约束=2）",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_rec_count_by_alpha.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig1_rec_count_by_alpha.png")


def fig2_source_diversity(all_stats):
    """图2: 不同α值下，推荐列表中的源数据集数"""
    n = len(all_stats)
    cols = min(n, 3)
    rows = math.ceil(n / 3)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)

    for idx, (ds_name, stats) in enumerate(all_stats):
        ax = axes[idx // cols][idx % cols]
        alphas = sorted(set(s["alpha"] for s in stats))

        for a in alphas:
            group = [s for s in stats if s["alpha"] == a]
            vals = [s["n_sources"] for s in group]
            ax.scatter([a] * len(vals), vals, s=15, alpha=0.5, zorder=3)

        means = [np.mean([s["n_sources"] for s in stats if s["alpha"] == a])
                 for a in alphas]
        ax.plot(alphas, means, color="black", linewidth=1.5,
                marker="o", markersize=4)

        ax.set_xlabel("α")
        ax.set_ylabel("源数据集数")
        ax.set_title(f"{ds_name}")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, alpha=0.2)

    for idx in range(len(all_stats), rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("图2: 不同 α 下各权重组的源数据集多样性",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_source_diversity.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig2_source_diversity.png")


def fig3_alpha_group_diversity(all_data):
    """图3: 各α组的去重配置数"""
    fig, ax = plt.subplots(figsize=(12, 5))

    x = np.arange(len(DATASETS))
    width = 0.08
    alpha_vals = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    colors_a = [ALPHA_CMAP(v / 1.0) for v in alpha_vals]

    for ai, a in enumerate(alpha_vals):
        vals = []
        for ds_name in DATASETS:
            data = load(ds_name)
            if data is None:
                vals.append(0)
                continue
            aa = data.get("alpha_group_analysis", {})
            key = f"α={a}"
            vals.append(aa.get(key, {}).get("unique_configs", 0))
        ax.bar(x + ai * width, vals, width, label=f"α={a}",
               color=colors_a[ai], edgecolor="white", linewidth=0.3)

    # 总唯一配置数
    total_vals = []
    for ds_name in DATASETS:
        data = load(ds_name)
        if data is None:
            total_vals.append(0)
        else:
            total_vals.append(data["summary"]["unique_configs_after_dedup"])
    ax.bar(x + len(alpha_vals) * width + width / 2, total_vals, width * 1.5,
           label="总计(唯一)", color="#F44336", edgecolor="white", alpha=0.8)

    ax.set_xticks(x + (len(alpha_vals) * width + width / 2 + width * 0.75) / 2)
    ax.set_xticklabels([d.replace("_", "\n") for d in DATASETS])
    ax.set_ylabel("配置数")
    ax.set_title("图3: 各 α 族在不同数据集上的唯一配置数")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(True, alpha=0.2, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_alpha_group_diversity.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig3_alpha_group_diversity.png")


def fig4_summary_heatmap(all_data):
    """图4: 汇总 — 唯一配置数 + 汇总表"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # 唯一配置数柱状图
    ax = axes[0]
    vals = []
    lbls = []
    colors_bar = []
    for ds_name, data in all_data:
        s = data["summary"]
        vals.append(s["unique_configs_after_dedup"])
        lbls.append(ds_name.replace("_", "\n"))
        colors_bar.append("#4CAF50" if s["unique_configs_after_dedup"] > 50 else "#FF9800")

    bars = ax.bar(range(len(vals)), vals, color=colors_bar, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                str(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(lbls)
    ax.set_ylabel("唯一配置数")
    ax.set_title("各数据集唯一配置数（231组权重去重后）")
    ax.grid(True, alpha=0.2, axis="y")

    # 汇总表
    ax = axes[1]
    ax.axis("off")
    headers = ["数据集", "唯一配置", "α=0唯一", "β=0平均条数"]
    table_data = []
    for ds_name, data in all_data:
        s = data["summary"]
        aa = data.get("alpha_group_analysis", {}).get("α=0.0", {}).get("unique_configs", 0)
        weights = data["weights"]
        beta0_items = [len(w["top_50"]) for wid, w in weights.items() if w["beta"] == 0.0]
        avg_beta0 = np.mean(beta0_items) if beta0_items else 0
        table_data.append([ds_name, s["unique_configs_after_dedup"], aa, f"{avg_beta0:.1f}"])

    if table_data:
        tbl = ax.table(cellText=table_data, colLabels=headers,
                       loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.8)
        for (i, j), cell in tbl.get_celld().items():
            if i == 0:
                cell.set_facecolor("#1976D2")
                cell.set_text_props(color="white", weight="bold")

    fig.suptitle("图4: 各数据集关键指标汇总", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_summary.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig4_summary.png")


def fig5_distinct_sources_heatmap(all_data, all_stats):
    """图5: 每个数据集 × 每个α值的平均源数据系数"""
    fig, ax = plt.subplots(figsize=(10, 5))

    ds_names_clean = []
    alpha_vals = sorted(set(s["alpha"] for s in all_stats[0][1])) if all_stats else []
    n_alpha = len(alpha_vals)

    # 构建矩阵: datasets × alphas
    matrix = []
    for ds_name, stats in all_stats:
        row = []
        for a in alpha_vals:
            group = [s for s in stats if s["alpha"] == a]
            avg_src = np.mean([s["n_sources"] for s in group]) if group else 0
            row.append(avg_src)
        matrix.append(row)
        ds_names_clean.append(ds_name.replace("_", "\n"))

    matrix = np.array(matrix)

    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val > matrix.max() * 0.6 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=10, color=color)

    ax.set_xticks(range(n_alpha))
    ax.set_xticklabels([f"{a:.2f}" for a in alpha_vals], rotation=45)
    ax.set_yticks(range(len(ds_names_clean)))
    ax.set_yticklabels(ds_names_clean)
    ax.set_xlabel("α")
    ax.set_ylabel("数据集")
    ax.set_title("图5: (数据集, α) 平均源数据系数（值越大越多样）")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("平均源数据系数")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig5_sources_heatmap.png"),
                bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("  [✓] fig5_sources_heatmap.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    print("[*] 加载数据...")

    all_data = []
    all_stats = []
    for ds_name in DATASETS:
        data = load(ds_name)
        if data is None:
            print(f"  [!] {ds_name} 不存在，跳过")
            continue
        all_data.append((ds_name, data))
        stats = build_weight_stats(data)
        all_stats.append((ds_name, stats))
        print(f"  [✓] {ds_name}: {len(stats)} 个权重组")

    if not all_data:
        print("[!] 没有可用数据！")
        return

    print("[*] 生成图表...")
    fig1_rec_count_by_alpha(all_stats)
    fig2_source_diversity(all_stats)
    fig3_alpha_group_diversity(all_data)
    fig4_summary_heatmap(all_data)
    fig5_distinct_sources_heatmap(all_data, all_stats)

    print(f"\n[✓] 全部完成！图表保存至: {OUT}")
    print("  fig1_rec_count_by_alpha.png  — 推荐条数 vs α")
    print("  fig2_source_diversity.png     — 源数据集多样性 vs α")
    print("  fig3_alpha_group_diversity.png — α族去重配置数")
    print("  fig4_summary.png              — 各数据集汇总")
    print("  fig5_sources_heatmap.png       — (数据集,α)源数据系数热力图")


if __name__ == "__main__":
    main()
