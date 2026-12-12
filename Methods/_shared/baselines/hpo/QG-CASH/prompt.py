"""QG-CASH 的提示词：只给证据，不给候选表。

设计原则（全部来自实测教训）：

1. **只给证据，不给候选表。** 输出是完整配置，不是 ``candidate_id``；
   V4 已证明“从候选里挑”的收益上界等于候选生成器本身。
2. **边界必须显式。** 每族的参数名、类型、区间、默认值全部列出；条件
   参数的开关由代码补齐，提示词明确要求不要写 ``*_mode``。
3. **证据按证据量排序。** 排行榜同时给 ``n``、``best``、``median``，
   避免 LLM 把 1 条好记录当成结论。
4. **参考队列必须标注来源与“本数据集尚未评估”。** 否则 LLM 会把跨
   数据集的 ``crs_score`` 当成本数据集成绩。
5. **槽位目的写在提示词里，代码不替 LLM 做族选择。** ``switch`` 槽只
   限定“从哪些族里选”，选哪个由 LLM 决定。
6. **一次改多参数是默认动作。** 单参数微调是 v6 FREE 退化的形态。
"""
from __future__ import annotations

import json
from typing import Any, Mapping

SYSTEM_PROMPT = """你是 CASH（联合算法选择与超参数优化）的配置生成器。你的唯一任务：\
为给定数据集写出一条**从未评估过的、可直接运行的**完整算法配置。

你会看到七块信息：任务与预算、数据画像、搜索空间、族排行榜、当前最优、\
最近实测记录、参考队列。它们是**证据**，不是模板，也不是候选清单。

工作原则：

1. 可执行优先。参数名必须来自搜索空间中该族的清单；数值必须落在区间内；\
整数参数给整数；类别参数只能取列出的值。不要写族名前缀（写 max_depth，\
不要写 random_forest__max_depth），不要写以 _mode 结尾的开关——它们由\
系统自动补齐，你写了反而会被丢弃。
2. 用本任务的实测证据做决定。族排行榜告诉你哪些族在这个数据集上真的好，\
这是任何其他数据集都给不了的信息；当前最优告诉你已经走到哪里；最近的\
实测告诉你哪些方向刚被试过且无效。
3. 一次同时修改多个相互关联的参数是默认做法，不是例外。学习率与迭代轮数、\
深度与最小叶样本、正则强度与子采样率、树数与学习率，这些组合单改一个\
通常不是好答案。但每处改动都要能说出理由。
4. 不要复述。不要给出与“已评估配置”或“本轮已提出”完全相同的配置；与当前\
最优相比，至少三个参数不同才算有意义的探索（精修槽可以只改一个，探索槽\
的硬性要求见第 8 段）。
5. 参考队列来自其他数据集，它们在这个数据集上未必好。可以用它的结构当起点，\
但必须用自己的判断改写；不要因为 crs_score 高就原样照抄。
6. 只输出一个 JSON 对象，不要解释、不要 Markdown 围栏、不要注释。"""


def build_system_prompt() -> str:
    return SYSTEM_PROMPT


def _num(value: Any, digits: int = 5) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number or number in (float("inf"), float("-inf")):
        return str(value)
    text = f"{number:.{digits}f}".rstrip("0").rstrip(".")
    return text or "0"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _param_lines(params: list[str]) -> str:
    return "\n".join(f"    {line}" for line in params)


def _family_blocks(context: Mapping[str, Any]) -> str:
    blocks = []
    for row in context.get("families") or []:
        family = row["family"]
        stats = row.get("stats") or {}
        if stats.get("n_success"):
            head = (f"- {family}（已评估 {stats.get('n_evals', 0)} 次，"
                    f"最好损失 {_num(stats.get('best_loss'))}，"
                    f"中位 {_num(stats.get('median_loss'))}）")
        elif stats.get("n_evals"):
            head = f"- {family}（已评估 {stats.get('n_evals')} 次，全部失败）"
        else:
            head = f"- {family}（尚未评估）"
        blocks.append(head + "\n" + _param_lines(row.get("params") or []))
    return "\n".join(blocks)


def _leaderboard(context: Mapping[str, Any]) -> str:
    rows = context.get("leaderboard") or []
    lines = ["- 族 | 已评估 n | 成功 n | 最好损失 | 中位损失 | 最近 3 条"]
    if not rows:
        lines.append("- （还没有任何已评估的族）")
    for row in rows:
        last3 = ", ".join(_num(value) for value in row.get("last3") or [])
        # 全部失败的族没有 best/median，写成 “—” 而不是 “None”。
        best = "—" if row.get("best_loss") is None else _num(row.get("best_loss"))
        median = ("—" if row.get("median_loss") is None
                  else _num(row.get("median_loss")))
        lines.append(f"- {row['family']} | {row.get('n_evals', 0)} | "
                     f"{row.get('n_success', 0)} | "
                     f"{best} | {median} | {last3 or '—'}")
    untested = context.get("untested_families") or []
    if untested:
        lines.append(f"- （未评估）{', '.join(untested)}")
    return "\n".join(lines)


def _best_block(context: Mapping[str, Any]) -> str:
    best = context.get("best")
    if not best:
        return "（还没有成功评估的配置；这条提议就是本任务的第一个参照点）"
    return _json(best)


def _recent_block(context: Mapping[str, Any]) -> str:
    lines = []
    for row in context.get("recent") or []:
        status = row.get("status") or ""
        loss = ("FAILED" if row.get("loss") is None
                else f"loss={_num(row.get('loss'))}")
        if status and status != "SUCCESS":
            loss = f"FAILED: {status}"
        lines.append(f"- {row.get('slot')} | {row.get('action')} | "
                     f"{row.get('family')} | {loss} | "
                     f"{_json(row.get('hyperparameters') or {})}")
    if not lines:
        lines.append("- （还没有实测记录）")
    for row in context.get("pending") or []:
        lines.append(f"- （本轮已提出、尚待评估）{_json(row)}")
    return "\n".join(lines)


def _queue_block(context: Mapping[str, Any]) -> str:
    lines = []
    for row in context.get("queue_reference") or []:
        lines.append(
            f"- queue_index={row.get('queue_index')} | {row.get('family')} | "
            f"来源 {row.get('source_dataset') or '未知'} | "
            f"crs_score={_num(row.get('crs_score'), 3)} | "
            f"{_json(row.get('hyperparameters') or {})}")
    if not lines:
        lines.append("- （队列余项已用完）")
    return "\n".join(lines)


def _slot_section(context: Mapping[str, Any]) -> str:
    slot = context.get("slot") or {}
    kind = str(slot.get("type") or "explore")
    allowed = context.get("allowed_families") or []
    best = context.get("best") or {}
    best_family = best.get("family")
    listing = "、".join(allowed) if allowed else "（无可用族）"

    if kind == "exploit" and best_family:
        return (
            f"- 以当前最优所在族（{best_family}）为起点，写出 1 条该族的完整配置。\n"
            "- 允许只改 1 个参数，但改动必须针对一个具体怀疑点（过拟合、欠拟合、"
            "训练太慢、正则不足）。\n"
            "- 不要重复“最近实测记录”里已出现过的同一个参数 + 同一个值。")
    if kind == "exploit":
        # WARM 全部失败时还没有“当前最优”，否则提示词会印出“（None）”。
        return (
            f"- 还没有成功评估的配置，精修槽退化为“从以下族中选一个”：{listing}\n"
            "- 写 1 条该族的完整配置；优先选数据画像看起来最匹配的族。\n"
            "- 不要重复“最近实测记录”里已出现过的同一个参数 + 同一个值。")
    if kind == "switch":
        return (
            f"- 从以下族中选一个：{listing}\n"
            "  （排行榜中有记录但不是最优的族，加上尚未评估的族。）\n"
            "- 写 1 条该族的完整配置。不要沿用当前最优所在族的参数习惯。\n"
            "- 如果选的是尚未评估的族，优先给出该族一个“接近教科书默认但适配本"
            "数据规模”的配置，而不是极端取值。")
    return (
        f"- 从以下族中选一个：{listing}\n"
        "  （本任务已评估 ≤1 次的族。）\n"
        f"- 写 1 条该族的完整配置，且与当前最优相比至少 "
        f"{int(context.get('explore_novelty') or 3)} 个参数不同。\n"
        "- 这条配置的目的是检验该族在这个数据集上是否有被低估的潜力。")


def build_free_prompt(context: Mapping[str, Any]) -> str:
    """九段式用户提示词（设计方案 §步骤三 ②）。"""
    task = context.get("task") or {}
    slot = context.get("slot") or {}
    parts = [
        "## 1. 任务",
        f"数据集：{task.get('dataset')}",
        f"任务类型：{task.get('task_type')}",
        f"验证指标：{task.get('metric')}（损失 = {task.get('loss_name')}，越小越好）",
        f"总预算：{task.get('budget')}，已评估：{task.get('served')}，"
        f"剩余：{task.get('remaining')}",
        f"本次调用：第 {slot.get('call')} 个生成槽，周期 {slot.get('cycle_index')} "
        f"第 {slot.get('position')}/{slot.get('slots_per_cycle')} 条，"
        f"槽位类型：{slot.get('type')}",
        "",
        "## 2. 数据画像（仅训练分区，不含测试集）",
        _json(context.get("meta") or {}),
        "",
        "## 3. 搜索空间（只能从这里取族与参数）",
        f"可用族（{len(context.get('families') or [])}）："
        + "、".join(row["family"] for row in context.get("families") or []),
        "",
        _family_blocks(context),
        "",
        "未写出的参数取默认值。写一个不属于该族的参数，整条提议会被作废。",
        "不要写以 _mode 结尾的开关，它们由系统自动设置。",
        "",
        "## 4. 族排行榜（本数据集的实测；按收缩后的可信度排序，不是按最好分）",
        _leaderboard(context),
        "",
        "## 5. 当前最优",
        _best_block(context),
        "",
        "## 6. 最近实测记录（按时间顺序；损失越小越好）",
        _recent_block(context),
        "",
        "## 7. 参考队列（CASH-CRS 从历史数据集中检索所得；按推荐顺序；"
        "**本数据集尚未评估**）",
        _queue_block(context),
        "",
        "## 8. 本轮要求",
        _slot_section(context),
        "",
        "## 9. 输出",
        "只输出一个 JSON 对象：",
        '{"family": "<族名>",',
        ' "hyperparameters": {"<参数名>": <值>, ...},',
        ' "base": "queue_index=<n> | current_best | free",',
        ' "changes": ["一句话：改了什么，为什么"],',
        ' "expectation": "expected_better | similar | expected_worse"}',
    ]
    return "\n".join(parts)


def build_repair_prompt(user: str, raw: str, errors: list[str]) -> str:
    problems = "\n".join(f"- {error}" for error in errors)
    return (f"你上一次的输出没有通过可执行性检查。原始回复：\n{raw}\n\n"
            f"问题：\n{problems}\n\n"
            "请只修正上述问题，重新输出完整的 JSON 对象。"
            "不要解释，不要省略未改动的字段。\n\n"
            "（原始请求如下，供对照）\n" + str(user))
