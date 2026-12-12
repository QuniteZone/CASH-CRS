"""runner 侧晋级门的单元测试（KTG-CASH v6）。

门控的**成员清单**由优化器给出，但"队列最优"必须由 runner 用自己
``(loss, log_loss/mae)`` 的选择键在成员内重算。这里直接测这个纯函数，
不依赖任何数据集或优化器实现。
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from baselines.evaluation.runner import _apply_selection_gate


def _cfg(family: str, marker: int) -> dict:
    return {"__choice__": family, "marker": marker}


def _value(cost: float, secondary: float) -> SimpleNamespace:
    # runner 的选择键是 (default, log_loss/mae)，都是越小越好。
    return SimpleNamespace(default=cost, log_loss=secondary, mae=secondary)


def _gate(stage_a, margin=0.02):
    return {
        "margin": margin,
        "n_stage_a": len(stage_a),
        "stage_a": [
            {"key": json.dumps(cfg, sort_keys=True, default=str),
             "slot": slot, "family": cfg["__choice__"]}
            for cfg, slot in stage_a
        ],
        # runner 不信任优化器给的 floor_cost，它会自己重算；这里留 None 即可。
        "floor_cost": None,
        "floor_slot": None,
        "floor_family": None,
        "rule": "test",
    }


def _key(item):
    value = item[1]
    secondary = value.log_loss
    return (float(value.default), float(secondary))


def test_reverts_when_improvement_within_margin():
    queue_best, queue_other = _cfg("rf", 1), _cfg("xgb", 2)
    stage_b_best = _cfg("lr", 3)
    successful = [(queue_best, _value(0.200, 0.30)),
                  (queue_other, _value(0.300, 0.50)),
                  (stage_b_best, _value(0.199, 0.90))]
    gate = _gate([(queue_best, 0), (queue_other, 1)])

    config, value, decision = _apply_selection_gate(
        successful, gate, _key, stage_b_best, _value(0.199, 0.90))

    assert config is queue_best
    assert value.default == pytest.approx(0.200)
    assert decision["reverted"] is True
    assert decision["accepted"] is False
    assert decision["threshold"] == pytest.approx(0.196)
    assert decision["stage_b_family"] == "lr"
    assert decision["floor_family"] == "rf"


def test_accepts_when_improvement_exceeds_margin():
    queue_best = _cfg("rf", 1)
    stage_b_best = _cfg("lr", 3)
    successful = [(queue_best, _value(0.200, 0.30)),
                  (stage_b_best, _value(0.150, 0.90))]
    gate = _gate([(queue_best, 0)])

    config, value, decision = _apply_selection_gate(
        successful, gate, _key, stage_b_best, _value(0.150, 0.90))

    assert config is stage_b_best
    assert value.default == pytest.approx(0.150)
    assert decision["accepted"] is True
    assert decision["reverted"] is False


def test_floor_uses_runner_tie_break_not_optimizer_cost():
    """主指标并列时，回退必须落在次级指标更好的那条上。

    这正是 diabetic-retinopathy 上归档 CASH-CRS(0.7913) 与 v6(0.7826)
    分歧的机制：优化器按纯 cost 取第一条，runner 用 log_loss 去偏。
    """
    tidier = _cfg("rf", 1)     # cost 并列，log_loss 更好
    worse = _cfg("rf", 2)      # cost 并列，log_loss 更差
    stage_b_best = _cfg("lr", 3)
    successful = [(worse, _value(0.200, 0.40)),
                  (tidier, _value(0.200, 0.30)),
                  (stage_b_best, _value(0.199, 0.90))]
    gate = _gate([(worse, 34), (tidier, 35)])

    config, _, decision = _apply_selection_gate(
        successful, gate, _key, stage_b_best, _value(0.199, 0.90))

    assert config is tidier
    assert decision["reverted"] is True
    assert decision["floor_slot"] == 35


def test_argmin_already_in_stage_a_is_not_a_revert():
    queue_best = _cfg("rf", 1)
    stage_b_other = _cfg("lr", 3)
    successful = [(queue_best, _value(0.100, 0.30)),
                  (stage_b_other, _value(0.150, 0.90))]
    gate = _gate([(queue_best, 0)])

    config, _, decision = _apply_selection_gate(
        successful, gate, _key, queue_best, _value(0.100, 0.30))

    assert config is queue_best
    assert decision["stage_b_is_floor"] is True
    assert decision["reverted"] is False
    assert decision["accepted"] is False


def test_missing_stage_a_never_overrides():
    stage_b_best = _cfg("lr", 3)
    successful = [(stage_b_best, _value(0.100, 0.90))]
    gate = _gate([(_cfg("rf", 9), 0)])  # 清单里的配置没有成功试次

    config, value, decision = _apply_selection_gate(
        successful, gate, _key, stage_b_best, _value(0.100, 0.90))

    assert config is stage_b_best
    assert value.default == pytest.approx(0.100)
    assert decision["floor_cost"] == float("inf")
    assert decision["reverted"] is False
