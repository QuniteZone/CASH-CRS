"""KTG-CASH 提示词渲染。

四部分固定（实现规划 §4.4）：任务信息 → 激活地形（节点/邻域边/依赖/未测
节点）→ 历史与预算 → 输出契约。超出字符预算时先砍未测节点，再砍
``unadjusted`` 边。
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .schema import PROMPT_LIMITS

SYSTEM_PROMPT = """你是 KTG-CASH 的配置生成器。你在一张**离线历史地形图**上工作：
每个算法族在若干源数据集上都有“参数区间组合 → 相对质量 z”的地形块。

你每轮必须生成 {n_total} 条**完整可执行**的候选：
{mode_requirements}

可用的动作模式：
- same_family：在当前活动节点的邻域里沿一条**可用边**移动一档（edits 里的
  from/to 就是该边两端的区间键）；
- same_family_coarse：同族粗粒度移动，至少改 2 个活跃参数；
- cross_family：换到预指定族的入口节点（edits 可改该族参数，也可留空底座）；
- explore：至少改 2 个参数，不要求引用边，用来覆盖地形空白。

硬性要求：
1. 参数名必须是该族搜索空间里的名字（不带族前缀），区间键形如 "b0"/"c:value"；
2. 只能引用本轮上下文中出现过的节点、边或未测节点；
3. same_family / same_family_coarse 的 base_node 必须是活动块里的节点键；
4. 不要重复生成已评估过的配置：块里的 tested_nodes 是本任务已测节点，
   recent_edits 是最近在该块做过的编辑（含 cost）；不要重复相同的
   base_node + param + to 组合；
5. z 是块内相对质量，越大越好；Δz = z(src) − z(dst)；
6. 依赖告警表示两个参数的效果不独立（pooled），改一个参数时考虑另一个。

只输出 JSON，不要输出解释性文字。"""

OUTPUT_CONTRACT = """输出格式（严格遵守）：
{
 "round": %(round)d,
 "candidates": [
  {"mode": "same_family|same_family_coarse|cross_family|explore",
   "family": "族名",
   "landscape_id": "活动块 id（来自上下文）",
   "base_node": "节点键（来自上下文）",
   "edits": [{"param": "参数名", "from": "b0", "to": "b1",
              "reference": "E(...) 或 D(...) 或 null", "reason": "一句话"}],
   "hypothesis": "这条候选验证什么",
   "question": "结果能回答什么问题"}
 ],
 "next_round_family": {"family": "下一轮跨族预指定族", "reason": "一句话"}
}"""

# v5：LLM 负责族仲裁时的输出契约（多一个 same_family_choice）。
FAMILY_CHOICE_CONTRACT = """输出格式（严格遵守）：
{
 "round": %(round)d,
 "same_family_choice": {"family": "下一轮 same_family 深化哪个族", "reason": "一句话"},
 "candidates": [
  {"mode": "same_family|same_family_coarse|cross_family|explore",
   "family": "族名",
   "landscape_id": "活动块 id（来自上下文）",
   "base_node": "节点键（来自上下文）",
   "edits": [{"param": "参数名", "from": "b0", "to": "b1",
              "reference": "E(...) 或 D(...) 或 null", "reason": "一句话"}],
   "hypothesis": "这条候选验证什么",
   "question": "结果能回答什么问题"}
 ],
 "next_round_family": {"family": "下一轮跨族预指定族", "reason": "一句话"}
}"""

FAMILY_CHOICE_RULES = """
本轮额外规则（族仲裁由你负责）：
- history.family_leaderboard 是每个已试算法族的战绩：n 为已评估条数，
  best_cost / median_cost 为内层验证损失（越小越好），last_costs 是最近
  3 条，score 是做过小样本收缩后的排序依据。用它判断该在哪个族继续深化。
- 本轮 blocks[0] 是你本轮要深化的同族块（见 same_family_family）；
  same_family / same_family_coarse 候选请在该族内推进。
- 在 same_family_choice 里指定**下一轮**要深化的族。当前族若已明显落后，
  就换；不要因为“它是最优配置所在的族”而默认留在原地。
- cross_family 候选的 family 由你决定，不要求与上一轮相同；用它去验证
  排行榜里尚未充分尝试的族。"""


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=1, default=str)


def mode_requirements(plan: Mapping[str, int], classification: bool) -> str:
    parts = []
    same = int(plan.get("same_family", 0))
    if same:
        if classification and same >= 2:
            parts.append(f"{same - 1} 条 same_family + 1 条 same_family_coarse")
        else:
            parts.append(f"{same} 条 same_family")
    if plan.get("cross_family"):
        parts.append(f"{int(plan['cross_family'])} 条 cross_family")
    if plan.get("explore"):
        parts.append(f"{int(plan['explore'])} 条 explore")
    return "、".join(parts)


def build_system_prompt(plan: Mapping[str, int], classification: bool,
                        family_choice: bool = False) -> str:
    total = sum(int(value) for value in plan.values())
    text = SYSTEM_PROMPT.format(
        n_total=total,
        mode_requirements="- " + mode_requirements(plan, classification))
    if family_choice:
        text += FAMILY_CHOICE_RULES
    return text


def _edge_rows(edges: Sequence[Mapping[str, Any]]) -> list[dict]:
    rows = []
    for edge in edges:
        row = {
            "edge_id": edge.get("edge_id") or (
                f"E({edge['src']}->{edge['dst']})"),
            "param": edge["param"],
            "from": edge["src"],
            "to": edge["dst"],
            "from_label": edge.get("src_label"),
            "to_label": edge.get("dst_label"),
            "dz": round(float(edge["dz"]), 4),
            "n_src": edge["n_src"], "n_dst": edge["n_dst"],
            "sign_agreement": round(float(edge.get("sign_agreement") or 0.0), 2),
            "usable": bool(edge.get("usable")),
        }
        if edge.get("balance_status") != "adjusted":
            row["balance"] = edge.get("balance_status")
        if edge.get("online"):
            row["online"] = True
        rows.append(row)
    return rows


def build_user_prompt(context: Mapping[str, Any], round_index: int,
                      plan: Mapping[str, int]) -> str:
    blocks = []
    for block in context.get("blocks") or []:
        summary = {
            "landscape_id": block["landscape_id"],
            "family": block["family"],
            "role": block.get("role", "same_family"),
            "composite": block.get("composite", False),
            "prior_only": block.get("prior_only", False),
            "n_nodes": len(block.get("nodes") or {}),
            "n_edges": len(block.get("edges") or []),
            "n_usable_edges": sum(1 for edge in block.get("edges") or []
                                  if edge.get("usable")),
            "sources": block.get("sources") or [],
            "online_updated": block.get("online_updated", False),
        }
        entry = {"summary": summary}
        current = block.get("current_node")
        if current:
            entry["current_node"] = current
        entry["neighborhood"] = _edge_rows(block.get("neighborhood") or [])
        if block.get("untested_nodes"):
            entry["untested_nodes"] = block["untested_nodes"]
        if block.get("dependence"):
            entry["dependence"] = block["dependence"]
        blocks.append(entry)

    family_choice = bool(context.get("family_choice_enabled"))
    payload = {
        "task": context.get("task", {}),
        "budget": context.get("budget", {}),
        "history": context.get("history", {}),
        "mode_quota": {
            "same_family": plan.get("same_family", 0),
            "cross_family": plan.get("cross_family", 0),
            "explore": plan.get("explore", 0),
            "pre_specified_family": context.get("pre_specified_family"),
        },
        "blocks": blocks,
    }
    if family_choice:
        payload["same_family_family"] = context.get("same_family_family")
    contract = FAMILY_CHOICE_CONTRACT if family_choice else OUTPUT_CONTRACT
    text = ("以下是本轮地形上下文（JSON）：\n" + _json(payload)
            + "\n\n" + contract % {"round": round_index})
    return _truncate(text, payload, round_index, contract)


def _truncate(text: str, payload: dict, round_index: int,
              contract: str = OUTPUT_CONTRACT) -> str:
    """超出字符预算时按 §4.4 的顺序砍内容。"""
    budget = int(PROMPT_LIMITS["max_tokens"]) * 3
    if len(text) <= budget:
        return text
    for block in payload.get("blocks") or []:
        block.pop("untested_nodes", None)
    text = ("以下是本轮地形上下文（JSON）：\n" + _json(payload)
            + "\n\n" + contract % {"round": round_index})
    if len(text) <= budget:
        return text
    for block in payload.get("blocks") or []:
        neighborhood = block.get("neighborhood") or []
        block["neighborhood"] = [edge for edge in neighborhood if edge.get("usable")]
    return ("以下是本轮地形上下文（JSON）：\n" + _json(payload)
            + "\n\n" + contract % {"round": round_index})


def build_repair_prompt(original_user: str, raw_reply: str,
                        errors: Sequence[str]) -> str:
    return (
        original_user
        + "\n\n你上一次的输出没有被接受。原始回复：\n"
        + str(raw_reply)[:3000]
        + "\n\n校验错误：\n- " + "\n- ".join(errors)
        + "\n\n请修正后重新输出完整 JSON（不要解释，不要省略任何候选）。"
    )


# ══════════════════════════════════════════════════════════════════════
#  v6 FREE：LLM 直接写完整配置
# ══════════════════════════════════════════════════════════════════════
FREE_SYSTEM_PROMPT = """你是 CASH（联合算法选择与超参优化）的配置提议器。

你会看到：任务类型与训练集元特征、允许使用的算法族及其**全部**超参数的
名称与取值区间、最近若干次试验的完整配置与验证损失、以及若干条来自历史
数据集的配置及其验证损失。历史配置只是参考，不是模板。

你的任务是**直接写出一个新配置**，而不是在候选表里挑选。要求：

1. 只能使用给定族与给定参数名；不要写 "族名__参数名" 前缀，直接写参数名。
2. 数值必须落在给定区间内；整数参数给整数；类别参数只能取列出的值。
   没写到的参数会取默认值，所以只写你真正想设定的参数。
3. **鼓励一次同时修改多个相互关联的参数**。例如学习率与迭代轮数、深度与
   叶子数、正则强度与最小叶样本、子采样率与树数。只微调一个参数通常不是
   最好的答案；但也不要为了多改而改，每次改动都要有理由。
4. 低学习率必须搭配足够多的迭代轮数；高容量模型必须搭配正则化或更多
   数据，否则会过拟合。历史配置的损失可以用来判断哪些组合在这类数据集
   上更可靠。
5. 输出必须是 JSON，不要解释、不要 Markdown 围栏。

输出格式：
{"family": "<族名>", "hyperparameters": {"<参数名>": <值>, ...}}
"""

FREE_OUTPUT_CONTRACT = (
    '只输出一个 JSON 对象：{{"family": "<族名>", '
    '"hyperparameters": {{"<参数名>": <值>, ...}}}}')


def build_free_system_prompt() -> str:
    return FREE_SYSTEM_PROMPT


def _free_family_block(item: Mapping[str, Any]) -> list[str]:
    best = item.get("best_cost")
    head = (f"- {item.get('family')}: 已评估 {item.get('n_evals', 0)} 次，"
            f"最好验证损失 {best if best is not None else '（尚未评估）'}")
    lines = [head, "  参数空间："]
    lines.extend(f"    {row}" for row in (item.get("params") or []))
    return lines


def _free_trial_block(rows: Sequence[Mapping[str, Any]], title: str) -> list[str]:
    if not rows:
        return []
    lines = [title]
    for row in rows:
        label = row.get("source_dataset") or row.get("slot") or "?"
        cost = row.get("cost")
        cost_text = "待评估" if cost is None else str(cost)
        lines.append(
            f"- {label} | 族={row.get('family')} | 验证损失={cost_text} | "
            f"配置={_json(row.get('hyperparameters') or {})}")
    return lines


def build_free_prompt(context: Mapping[str, Any]) -> str:
    task = context.get("task") or {}
    meta = context.get("meta") or {}
    lines = [
        "## 任务",
        f"数据集: {task.get('dataset')}",
        f"任务类型: {task.get('task_type')}",
        f"评估指标: {task.get('metric')}",
    ]
    if meta:
        lines.append("训练集统计: " + _json(meta))
    if context.get("evaluated") is not None:
        lines.append(f"进度: 已评估 {context['evaluated']} / "
                     f"{context.get('budget')} 条配置")

    lines.append("\n## 允许的算法族与参数空间")
    for item in context.get("families") or []:
        lines.extend(_free_family_block(item))

    best = context.get("best") or {}
    if best.get("hyperparameters"):
        lines.append("\n## 当前最优")
        lines.append(
            f"- 族={best.get('family')} | 验证损失={best.get('cost')} | "
            f"配置={_json(best.get('hyperparameters') or {})}")

    lines.extend(_free_trial_block(
        context.get("recent") or [], "\n## 最近的试验（按时间顺序）"))
    lines.extend(_free_trial_block(
        context.get("pending") or [],
        "\n## 本轮已提出、尚未评估的配置（不要重复）"))
    lines.extend(_free_trial_block(
        context.get("examples") or [],
        "\n## 历史数据集上的配置（仅供参考，来源数据集写在行首）"))

    lines.append("\n## 输出")
    lines.append(FREE_OUTPUT_CONTRACT)
    return "\n".join(lines)
