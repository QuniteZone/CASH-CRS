"""公共工具与两个运行计划的单元测试。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import yaml

import common
import run_cash_crs_configs as cash_runner
import run_method_comparison as method_runner


# ══════════════════════════════════════════════════════════════════════════
#  common.py
# ══════════════════════════════════════════════════════════════════════════

def test_safe_component_keeps_expected_characters():
    assert common.safe_component("meta_stream_intervals.arff_279") == \
        "meta_stream_intervals.arff_279"
    assert common.safe_component("CASH-CRS/实验 1") == "CASH-CRS_1"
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
#  CASH-CRS 候选矩阵
# ══════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def cash_plan():
    path = cash_runner.DEFAULT_PLAN_PATH
    return yaml.safe_load(path.read_text(encoding="utf-8")), path


def test_cash_crs_candidate_names_are_unique(cash_plan):
    plan, _ = cash_plan
    names = cash_runner._resolve_candidate_names(plan["candidates"], None)
    assert len(names) == len(set(names))
    assert "base_40_50_2_2" in names


def test_cash_crs_missing_retrieval_key_is_rejected(cash_plan):
    plan, _ = cash_plan
    candidate = {
        "name": "broken",
        "retrieval": {"top_k_sim": 10, "top_k_config": 10, "n_push": 1},
    }
    with pytest.raises(ValueError, match="algorithm_n_push"):
        cash_runner._merged_retrieval(candidate, plan["defaults"])


def test_cash_crs_budget_priority(cash_plan):
    plan, _ = cash_plan
    candidate = {
        "name": "c",
        "retrieval": {
            "top_k_sim": 20, "top_k_config": 30,
            "n_push": 2, "algorithm_n_push": None,
        },
    }
    retrieval = cash_runner._merged_retrieval(candidate, plan["defaults"])
    assert cash_runner._budget_for(candidate, retrieval, "fixed", 25) == 25
    assert cash_runner._budget_for(candidate, retrieval, "full", 25) == 30
    candidate["budget"] = 7
    assert cash_runner._budget_for(candidate, retrieval, "full", 25) == 7


def test_cash_crs_specs_expand_candidates_datasets_seeds(cash_plan):
    plan, _ = cash_plan
    candidates = plan["candidates"][:2]
    specs = cash_runner._build_specs(
        experiment="unit_test",
        candidates=candidates,
        selected_names=[item["name"] for item in candidates],
        datasets=["ionosphere_59", "pol_201"],
        seeds=[42, 43],
        defaults=plan["defaults"],
        budget_mode="fixed",
        fixed_budget=12,
        timeout=99,
    )
    assert len(specs) == 2 * 2 * 2
    assert {spec.label for spec in specs} == {item["name"] for item in candidates}
    assert all(spec.max_iterations == 12 for spec in specs)
    assert all(spec.timeout == 99 for spec in specs)
    # 每个检索参数都必须以 --set retrieval.* 的形式出现。
    first = specs[0]
    joined = " ".join(first.overrides)
    for key in ("retrieval.top_k_sim=", "retrieval.top_k_config=",
                "retrieval.n_push=", "retrieval.algorithm_n_push=",
                "retrieval.leave_one_out=", "retrieval.similarity_decay="):
        assert key in joined


# ══════════════════════════════════════════════════════════════════════════
#  相似度对比矩阵
# ══════════════════════════════════════════════════════════════════════════

SIMILARITY_PLAN_PATH = (
    cash_runner.EXPERIENCE_ROOT / "configs" / "cash_crs_similarity_candidates.yaml"
)


@pytest.fixture()
def similarity_plan():
    return yaml.safe_load(SIMILARITY_PLAN_PATH.read_text(encoding="utf-8"))


def _candidate(**retrieval):
    base = {
        "top_k_sim": 40, "top_k_config": 50,
        "n_push": 2, "algorithm_n_push": 2,
    }
    base.update(retrieval)
    return {"name": "unit", "retrieval": base}


def test_similarity_plan_is_controlled_and_complete(similarity_plan):
    candidates = similarity_plan["candidates"]
    names = [item["name"] for item in candidates]
    assert len(candidates) == 13
    assert len(names) == len(set(names))
    # 固定队列参数，确保差异只来自相似度计算方式。
    for candidate in candidates:
        retrieval = candidate["retrieval"]
        assert (retrieval["top_k_sim"], retrieval["top_k_config"],
                retrieval["n_push"], retrieval["algorithm_n_push"]) == (40, 50, 2, 2)

    modes = [item["retrieval"]["similarity_mode"] for item in candidates]
    assert modes.count("multi_view") == 2
    assert modes.count("weighted_linear_diff") == 11

    for candidate in candidates:
        retrieval = cash_runner._merged_retrieval(candidate, similarity_plan["defaults"])
        if retrieval["similarity_mode"] == "weighted_linear_diff":
            path = Path(retrieval["similarity_coeff_path"])
            assert path.is_absolute() and path.is_file()
        else:
            assert retrieval["similarity_coeff_path"] is None


def test_similarity_overrides_emit_mode_coeff_path_and_view_weights(similarity_plan):
    candidates = {item["name"]: item for item in similarity_plan["candidates"]}
    weighted = cash_runner._merged_retrieval(
        candidates["wls_first_OLS_All_Features_18th"], similarity_plan["defaults"],
    )
    overrides = cash_runner._retrieval_overrides(weighted)
    assert "retrieval.similarity_mode=weighted_linear_diff" in overrides
    assert "retrieval.similarity_coeff_path=" + common.format_yaml_scalar(
        weighted["similarity_coeff_path"]) in overrides
    assert not any(item.startswith("meta_features.weights=") for item in overrides)

    untuned = cash_runner._merged_retrieval(
        candidates["multi_view_untuned"], similarity_plan["defaults"],
    )
    overrides = cash_runner._retrieval_overrides(untuned)
    assert "retrieval.similarity_mode=multi_view" in overrides
    assert not any(item.startswith("retrieval.similarity_coeff_path=")
                   for item in overrides)
    weights = next(item for item in overrides
                   if item.startswith("meta_features.weights="))
    assert yaml.safe_load(weights.split("=", 1)[1]) == \
        [0.15, 0.25, 0.10, 0.10, 0.25, 0.15]


def test_similarity_validation_rejects_conflicting_options(similarity_plan):
    defaults = similarity_plan["defaults"]
    coeff = str(common.PROJECT_ROOT / "Config/assets/weight_configs/first_Ridge_1.json")

    with pytest.raises(ValueError, match="需要 similarity_coeff_path"):
        cash_runner._merged_retrieval(
            _candidate(similarity_mode="weighted_linear_diff"), defaults,
        )
    with pytest.raises(ValueError, match="只能与"):
        cash_runner._merged_retrieval(
            _candidate(similarity_mode="multi_view",
                       similarity_coeff_path=coeff), defaults,
        )
    with pytest.raises(ValueError, match="只能用于 multi_view"):
        cash_runner._merged_retrieval(
            _candidate(similarity_mode="weighted_linear_diff",
                       similarity_coeff_path=coeff,
                       view_weights=[0.1, 0.2]), defaults,
        )
    with pytest.raises(ValueError, match="必须是"):
        cash_runner._merged_retrieval(
            _candidate(similarity_mode="cosine"), defaults,
        )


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
        methods=["RS", "AC", "CASH-CRS"],
        method_configs={
            "RS": {"max_iterations": 5},
            "AC": {"max_iterations": 5, "overrides": []},
            "CASH-CRS": {"max_iterations": 5, "profile": "default"},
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
        ("CASH-CRS", "d_cls"), ("CASH-CRS", "d_reg"),
    }
    assert len(skipped) == 1
    assert skipped[0]["method"] == "AC"
    assert skipped[0]["dataset"] == "d_reg"

    ac_spec = next(spec for spec in specs if spec.method == "AC")
    assert "method_options.allow_target_overlap=false" in ac_spec.overrides
    assert ac_spec.tags["task_type"] == "classification"
