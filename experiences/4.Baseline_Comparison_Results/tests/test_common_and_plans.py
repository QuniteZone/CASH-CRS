"""公共工具与两个运行计划的单元测试。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import yaml

import common
import run_method_comparison as method_runner


# ══════════════════════════════════════════════════════════════════════════
#  common.py
# ══════════════════════════════════════════════════════════════════════════

def test_safe_component_keeps_expected_characters():
    assert common.safe_component("meta_stream_intervals.arff_279") == \
        "meta_stream_intervals.arff_279"
    assert common.safe_component("KRG-CASH/实验 1") == "KRG-CASH_1"
    assert common.safe_component("..") == "unnamed"


def test_parse_csv_list_deduplicates_and_keeps_order():
    assert common.parse_csv_list("RS, BO;RS,AC") == ["RS", "BO", "AC"]
    assert common.parse_csv_list(None) == []
    assert common.parse_csv_list(" , ; ") == []


def test_format_yaml_scalar_is_single_line():
    assert common.format_yaml_scalar(40) == "40"
    assert common.format_yaml_scalar(True) == "true"
    assert common.format_yaml_scalar(None) == "null"
    # 旧实现会返回 "0.1\n...\n"，导致 --set 参数被截断。
    assert "\n" not in common.format_yaml_scalar(0.1)


def test_format_yaml_scalar_preserves_long_unicode_path():
    path = "/home/用户/很长的中文项目路径/" + "很深的子目录/" * 12 + "权重系数.json"
    text = common.format_yaml_scalar(path)
    assert "\n" not in text
    assert "\\u" not in text and "..." not in text
    # 必须能被 CLI 端重新解析成原始路径，长度与内容都不变。
    assert yaml.safe_load(text) == path


def test_benchmark_catalog_has_35_datasets():
    catalog = common.load_catalog()
    assert len(catalog) == 35
    assert catalog["ionosphere_59"]["task_type"] == "classification"
    assert catalog["pol_201"]["task_type"] == "regression"


def test_select_datasets_rejects_unknown_names():
    catalog = common.load_catalog()
    with pytest.raises(KeyError, match="不存在"):
        common.select_datasets(catalog, ["not_a_dataset"])
    assert common.select_datasets(catalog, ["ionosphere_59"]) == ["ionosphere_59"]


# ══════════════════════════════════════════════════════════════════════════
#  多方法计划
# ══════════════════════════════════════════════════════════════════════════

def test_canonical_plan_maps_llm_cash_name():
    methods, defaults, llm = method_runner._canonical_plan({
        "methods": {"RS": {}, "LLM-CASH": {}},
        "default_methods": ["RS"],
        "llm_methods": ["LLM-CASH"],
    })
    assert "LLMCASH" in methods
    assert defaults == ["RS"]
    assert llm == ["LLMCASH"]


def test_llm_methods_require_both_confirmation_flags():
    methods = {"RS": {}, "LLMCASH": {}}
    args = argparse.Namespace(
        methods="LLM-CASH", include_llm=True, confirm_llm_cost=False,
    )
    with pytest.raises(RuntimeError, match="confirm-llm-cost"):
        method_runner._select_methods(methods, ["RS"], ["LLMCASH"], args)

    args.confirm_llm_cost = True
    assert method_runner._select_methods(methods, ["RS"], ["LLMCASH"], args) == ["LLMCASH"]

    args.include_llm = False
    with pytest.raises(RuntimeError, match="include-llm"):
        method_runner._select_methods(methods, ["RS"], ["LLMCASH"], args)


def test_ac_overrides_rejects_true_anywhere():
    config = {"overrides": [
        "method_options.allow_target_overlap=false",
        "method_options.allow_target_overlap=true",
    ]}
    with pytest.raises(ValueError, match="破坏公平对比"):
        method_runner._ac_overrides(config)


def test_ac_overrides_keeps_exactly_one_false():
    config = {"overrides": [
        "method_options.allow_target_overlap=true".replace("true", "false"),
        "method_options.allow_target_overlap=0",
        "method_options.n_estimators=10",
    ]}
    overrides = method_runner._ac_overrides(config)
    matches = [
        item for item in overrides
        if item.replace(" ", "").startswith("method_options.allow_target_overlap=")
    ]
    assert matches == ["method_options.allow_target_overlap=false"]
    assert "method_options.n_estimators=10" in overrides


def test_method_specs_skip_ac_on_regression():
    catalog = {
        "d_cls": {"task_type": "classification"},
        "d_reg": {"task_type": "regression"},
    }
    args = argparse.Namespace(timeout=None)
    specs, skipped = method_runner._build_specs(
        experiment="unit_test",
        methods=["RS", "AC", "KRG-CASH"],
        method_configs={
            "RS": {"max_iterations": 5},
            "AC": {"max_iterations": 5, "overrides": []},
            "KRG-CASH": {"max_iterations": 5, "profile": "krg_cash"},
        },
        llm_methods=[],
        catalog=catalog,
        datasets=["d_cls", "d_reg"],
        seeds=[42],
        args=args,
    )
    assert {(spec.method, spec.dataset) for spec in specs} == {
        ("RS", "d_cls"), ("RS", "d_reg"),
        ("AC", "d_cls"),
        ("KRG-CASH", "d_cls"), ("KRG-CASH", "d_reg"),
    }
    assert len(skipped) == 1
    assert skipped[0]["method"] == "AC"
    assert skipped[0]["dataset"] == "d_reg"

    ac_spec = next(spec for spec in specs if spec.method == "AC")
    assert "method_options.allow_target_overlap=false" in ac_spec.overrides
    assert ac_spec.tags["task_type"] == "classification"
