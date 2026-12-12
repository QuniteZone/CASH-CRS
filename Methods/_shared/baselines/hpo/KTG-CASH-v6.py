"""KTG-CASH v6：两阶段 50/50（Stage A 全队列 + Stage B 生成式深挖 + 晋级门）。

底本：``baselines.hpo.KTG-CASH``（P7'@100）。本模块**只做增量**，不改原文件：

* ``_stage2_settings`` 覆写 Stage A 的结构参数（不做覆盖、队列按顺序取完、
  队列阶段不插深挖），使前 50 槽正好是完整的 CASH-CRS 推荐队列；
* ``selection_gate`` 在最后给出"队列最优"这条下界，由 runner 决定是否接受
  Stage B 的替换；
* 其余行为（检索、FREE 提议、地形、审计字段）完全继承。

设计依据见 ``文档资料/KTG-CASH v6 两阶段50-50设计说明.md``：

1. P7'@100 实际只评估了 50 条推荐队列中的 22 条（``coverage_evals=12`` 截断），
   剩下 63 次全给了 LLM；
2. 分类上 P7' 与队列同族时 5 胜 2 负、换族时 1 胜 8 负——"验证分更好就换"
   在分类上是抛硬币（13 次触发，测试 6 胜 6 负）；回归上是 14:2；
3. 因此：Stage A 必须评估完整个队列；Stage B 的替换必须要求相对验证改善
   超过 margin（分类 0.02，回归 0）。

启用方式：``Config/methods/ktg_cash_v6.yaml`` 里写 ``second_stage.engine: v6``。
没有这个键时 ``load_hpo_method`` 仍加载原来的 ``KTGCASH``，P7' 行为逐位不变。
"""
from __future__ import annotations

import json
import math
from typing import Optional

from importlib import import_module

# 模块名含连字符，不能用 import 语句。
_KTG = import_module("baselines.hpo.KTG-CASH")
KTGCASH = _KTG.KTGCASH


class KTGV6(KTGCASH):
    """两阶段 KTG-CASH。

    预算形状（预算 100）::

        Stage A  50 槽：10 初始 + 40 队列，按检索顺序取完整个队列
        Stage B  50 槽：40 FREE + 10 确定性（SCALE 优先，联合算子兜底）

    Stage A 的四个结构参数是**强制**的，不受 YAML 影响——v6 的语义就是
    "先把 CASH-CRS 的 50 个证据点全部评估"，允许被 YAML 改回去只会制造
    配置歧义。Stage B 的规模（``n_free`` / ``free_families``）留给 YAML。
    """

    #: 队列阶段每轮取几条；等于每轮候选数，保证每轮 100% 给队列。
    _V6_QUEUE_PER_ROUND = 5
    #: Stage A 的初始条数（沿用 P7'）。
    _V6_N_INITIAL = 10

    # ── 第二阶段设置 ──────────────────────────────────────────────
    def _stage2_settings(self):
        settings = super()._stage2_settings()

        # Stage A：关闭 v4 覆盖截断，队列按检索顺序一直取到耗尽。
        settings["coverage_evals"] = 0
        settings["coverage_family_cap"] = 0
        settings["coverage_all_families"] = False
        settings["n_queue_per_round"] = self._V6_QUEUE_PER_ROUND
        settings["n_perturb_per_round"] = 0
        settings["n_candidates_per_round"] = self._V6_QUEUE_PER_ROUND
        # 队列耐心必须关闭，否则队列会被提前关闭，Stage A 就取不满。
        settings["queue_patience"] = 0
        settings["n_initial"] = min(self._V6_N_INITIAL, settings["budget"])

        budget = int(settings["budget"])
        settings["n_rounds"] = int(math.ceil(
            max(0, budget - settings["n_initial"]) / self._V6_QUEUE_PER_ROUND))
        return settings

    # ── 晋级门 ────────────────────────────────────────────────────
    @property
    def promotion_margin(self) -> float:
        raw = dict((self._resolved_config or {}).get("second_stage") or {})
        value = raw.get("promotion_margin", 0.02)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("promotion_margin 必须是数字")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("promotion_margin 必须是非负有限数")
        if value > 0 and self.exp_config.task_type == "regression":
            # 回归的验证→测试传导率是 14:2，门控会挡掉真收益。
            return 0.0
        return value

    def selection_gate(self) -> Optional[dict]:
        """返回 Stage A（队列来源）的成员清单，作为最终选择的**下界**。

        runner 只在 Stage B 的验证分相对改善超过 ``margin`` 时才允许替换；
        否则退回 Stage A 内**由 runner 自己挑出**的最优配置。

        这里刻意只给出成员清单、不给出"最优配置"：runner 的选择键是
        ``(loss, log_loss/mae)``，而优化器只看得到主指标。若由优化器按
        纯 ``cost`` 挑一个"队列最优"，验证精度并列时会与 runner 的次级
        指标去偏结果冲突，反而把更好的并列点换掉。成员清单把选择权留在
        runner 手里，门控只负责"限制到 Stage A"。

        没有队列试次（理论上不会发生）或 margin=0 时返回 None。
        """
        margin = self.promotion_margin
        rows = [
            row for row in self._served_candidates
            if str(row.get("action", "")).upper() in {"INITIAL", "QUEUE"}
            and isinstance(row.get("cost"), (int, float))
            and not isinstance(row.get("cost"), bool)
            and math.isfinite(float(row["cost"]))
        ]
        if not rows or margin <= 0:
            return None
        floor = min(rows, key=lambda row: float(row["cost"]))
        return {
            "margin": margin,
            "n_stage_a": len(rows),
            "stage_a": [
                {"key": json.dumps(dict(row["config"]), sort_keys=True,
                                   default=str),
                 "slot": row["slot"], "family": row["family"]}
                for row in rows
            ],
            # 仅作审计参考：按纯 cost 的最小值（不做次级指标去偏）。
            "floor_cost": float(floor["cost"]),
            "floor_slot": floor["slot"],
            "floor_family": floor["family"],
            "rule": ("stage B 必须相对改善 > margin 才可替换队列最优"),
        }

    # ── 审计 ──────────────────────────────────────────────────────
    def _update_stage2_diagnostics(self):
        super()._update_stage2_diagnostics()
        if not self._stage2_ready:
            return
        gate = self.selection_gate()
        self._stage2_audit["promotion_gate"] = (
            None if gate is None else
            {key: gate[key] for key in
             ("floor_cost", "floor_slot", "floor_family", "margin",
              "n_stage_a", "rule")})
        self.diagnostics["promotion_gate"] = self._stage2_audit["promotion_gate"]
        if isinstance(self.recommendation, dict):
            self.recommendation["promotion_gate"] = self._stage2_audit["promotion_gate"]
