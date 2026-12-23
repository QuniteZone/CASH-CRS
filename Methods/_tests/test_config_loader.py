"""Config/ 配置层测试：继承、数据集解析、方法参数与 KRG-CASH 检索 profile。"""

from pathlib import Path

import pytest
import yaml

from baselines.core.config import (
    apply_overrides,
    build_effective_payload,
    canonical_method_name,
    deep_merge,
    load_config_file,
    load_dataset_catalog,
    load_method_config,
    prepare_run,
)

METHODS = ["RS", "BO", "HB", "AC", "AMG", "LLM-CASH", "LB-MCTS", "KRG-CASH"]


# ── YAML 继承与覆盖 ──────────────────────────────────────────────────────

def test_deep_merge_replaces_scalars_and_lists():
    base = {"a": {"x": 1, "y": [1, 2]}, "b": 1}
    override = {"a": {"y": [3], "z": 2}}
    merged = deep_merge(base, override)
    assert merged == {"a": {"x": 1, "y": [3], "z": 2}, "b": 1}
    # 不修改输入
    assert base["a"]["y"] == [1, 2]


def test_extends_chain_and_env_substitution(tmp_path, monkeypatch):
    monkeypatch.setenv("CASH_TEST_VALUE", "from-env")
    (tmp_path / "base.yaml").write_text(
        "experiment:\n  seed: 1\n  metric: null\nvalue: ${CASH_TEST_VALUE}\n",
        encoding="utf-8",
    )
    (tmp_path / "middle.yaml").write_text(
        "extends: base.yaml\nexperiment:\n  metric: accuracy\n",
        encoding="utf-8",
    )
    (tmp_path / "child.yaml").write_text(
        "extends: middle.yaml\nexperiment:\n  seed: 7\n",
        encoding="utf-8",
    )

    config = load_config_file(tmp_path / "child.yaml")
    assert config["experiment"] == {"seed": 7, "metric": "accuracy"}
    assert config["value"] == "from-env"
    assert config["__config_path__"].endswith("child.yaml")


def test_extends_cycle_is_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="循环"):
        load_config_file(tmp_path / "a.yaml")


def test_apply_overrides_parses_types_and_nested_keys():
    config = {"method_options": {"kappa": 2.5}}
    updated = apply_overrides(
        config, ["method_options.kappa=1.96", "experiment.seed=7",
                 "experiment.metric=accuracy", "method_options.flag=true"],
    )
    assert updated["method_options"]["kappa"] == 1.96
    assert updated["method_options"]["flag"] is True
    assert updated["experiment"] == {"seed": 7, "metric": "accuracy"}
    assert config["method_options"]["kappa"] == 2.5


# ── 数据集目录 ────────────────────────────────────────────────────────────

def test_dataset_catalog_entries_point_to_existing_files():
    catalog = load_dataset_catalog()
    assert len(catalog) == 30
    assert {"scene_312", "pol_201", "concrete_compressive_strength_44959"} <= set(catalog)
    for name, entry in catalog.items():
        path = Path(entry["path"])
        assert path.is_file(), f"{name}: {path} 不存在"
        assert entry["metric"]
        assert entry["task_type"] in {"classification", "regression", "auto"}


def test_cli_dataset_catalog_switches_catalog(tmp_path):
    """--dataset-catalog 应能切换到默认目录之外的基准数据集清单。"""
    scene = load_dataset_catalog()["scene_312"]
    catalog_path = tmp_path / "benchmark.yaml"
    catalog_path.write_text(
        yaml.safe_dump({
            "datasets": {
                "bench_scene": {
                    "path": scene["path"],
                    "target": scene["target"],
                    "metric": "accuracy",
                    "task_type": "classification",
                },
            },
        }, allow_unicode=True),
        encoding="utf-8",
    )

    prepared = prepare_run(
        "RS",
        ["--dataset", "bench_scene", "--dataset-catalog", str(catalog_path),
         "--print-config"],
    )
    assert prepared["experiment"].dataset == "bench_scene"
    assert Path(prepared["experiment"].csv_path) == Path(scene["path"])
    assert prepared["experiment"].metric == "accuracy"
    assert prepared["experiment"].task_type == "classification"


def test_cli_dataset_catalog_error_names_the_actual_file(tmp_path):
    """未知数据集报错时应指出实际使用的目录，而不是固定写 datasets.yaml。"""
    catalog_path = tmp_path / "benchmark.yaml"
    catalog_path.write_text(
        "datasets:\n  only_one:\n    path: DATA/Storage/dummy.csv\n",
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="benchmark.yaml"):
        prepare_run(
            "RS",
            ["--dataset", "missing", "--dataset-catalog", str(catalog_path),
             "--print-config"],
        )


# ── 方法配置与 CLI ────────────────────────────────────────────────────────

@pytest.mark.parametrize("method", METHODS)
def test_method_configs_build_valid_experiment(method):
    prepared = prepare_run(method, ["--print-config"])
    exp = prepared["experiment"]
    assert exp.hpo_method == canonical_method_name(method)
    assert exp.max_iterations > 0
    assert 0 < exp.test_size < 1
    assert 0 < exp.validation_size < 1
    assert Path(exp.csv_path).is_file()
    assert prepared["config_path"].is_file()
    assert prepared["output_dir"]


def test_method_config_inherits_common_and_method_overrides():
    config, path = load_method_config("BO")
    assert path.name == "main_7methods_30ds_b100_qwen4.yaml"
    assert config["experiment"]["seed"] == 42
    assert config["method_options"]["kappa"] == 2.576


def test_cli_overrides_take_precedence():
    prepared = prepare_run(
        "RS",
        ["--dataset", "scene_312", "--max-iterations", "3", "--seed", "7",
         "--test-size", "0.3", "--validation-size", "0.5",
         "--set", "experiment.search_space.include=[random_forest]"],
    )
    exp = prepared["experiment"]
    assert exp.dataset == "scene_312"
    assert exp.max_iterations == 3
    assert exp.random_state == 7
    assert exp.test_size == 0.3
    assert exp.validation_size == 0.5
    assert exp.search_space_include == ["random_forest"]


def test_invalid_sizes_are_rejected():
    with pytest.raises(ValueError, match="test_size"):
        prepare_run("RS", ["--test-size", "1.5"])


# ── KRG-CASH 检索 profile ────────────────────────────────────────────────

def test_krg_cash_profile_is_composed():
    prepared = prepare_run("KRG-CASH", ["--profile", "krg_cash", "--print-config"])
    profile = prepared["profile"]
    assert prepared["profile_path"].name == "krg_cash.yaml"
    retrieval = profile["retrieval"]
    assert retrieval["similarity_mode"] == "multi_view"
    assert retrieval["top_k_sim"] == 50
    assert retrieval["top_k_config"] == 50
    assert retrieval["n_push"] == 2
    assert retrieval["algorithm_n_push"] == 15
    assert retrieval["leave_one_out"] is True
    assert retrieval["similarity_decay"] == 0.1
    assert retrieval["cross_task"] is True
    assert retrieval["selection_mode"] == "fusion"
    assert retrieval["task_overrides"]["classification"]["diversity_slots"] == 8
    # profile 继承 Config/default.yaml 的全局设置
    assert profile["paths"]["sqlite_db"] == "DATA/Storage/cash_kb.db"
    assert profile["meta_features"]["weights"]


def test_krg_cash_profile_can_be_overridden():
    prepared = prepare_run(
        "KRG-CASH",
        ["--profile", "krg_cash", "--print-config",
         "--set", "retrieval.top_k_sim=7"],
    )
    profile = prepared["profile"]
    assert prepared["profile_path"].name == "krg_cash.yaml"
    assert profile["retrieval"]["top_k_sim"] == 7
    # 方法参数层收到组合后的 profile
    assert prepared["constructor_options"]["config"]["retrieval"]["top_k_sim"] == 7


def test_krg_cash_unknown_profile_lists_available():
    with pytest.raises(FileNotFoundError, match="可用"):
        prepare_run("KRG-CASH", ["--profile", "does_not_exist", "--print-config"])


# ── 快照与敏感信息 ────────────────────────────────────────────────────────

def test_effective_payload_redacts_secrets():
    prepared = prepare_run("RS", ["--print-config"])
    config = dict(prepared["config"])
    config["method_options"] = {"api_key": "sk-should-not-leak"}
    payload = build_effective_payload(
        "RS", config, prepared["config_path"], prepared["experiment"],
        prepared["dataset"], prepared["constructor_options"],
        llm_diagnostics={"api_key": "sk-should-not-leak"},
    )
    assert payload["method_options"]["api_key"] == "***"
    assert payload["llm"]["api_key"] == "***"
    assert "sk-should-not-leak" not in yaml.safe_dump(payload, allow_unicode=True)
