"""加权线性差分相似度（weighted_linear_diff）的单元与集成测试。

覆盖：
- 单配置系数文件加载、``diff_`` 前缀去除、多结果文件拒绝；
- composite 越小越相似，以及内部 ``-composite`` 降序接口；
- 缺失/NaN 特征按 0.0、排除目标与同系列数据集；
- KB 缺失的 ``task_type`` 从归一化缓存补齐，非法值报错；
- 真实 CASHCRS 队列的审计字段与排序结果。
"""
from __future__ import annotations

import importlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import yaml

from baselines.core.search_space import build_search_space
from baselines.core.types import ExperimentConfig

crs = importlib.import_module("baselines.hpo.CASH-CRS")

VIEWS = {"feature_nums": 3, "size": {"feature": "x, missing"},
         "shape": {"feature": "y"}}


def _write_single(path: Path, payload: dict) -> Path:
    path.write_text(
        json.dumps({"model_weight_coeff": payload}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


# ══════════════════════════════════════════════════════════════════════════
#  系数文件加载
# ══════════════════════════════════════════════════════════════════════════

def test_load_single_config_strips_diff_prefix_and_keeps_metadata(tmp_path: Path):
    path = _write_single(tmp_path / "coeff.json", {
        "name": "unit_config",
        "type": "linear_weighted_sum",
        "intercept": -0.25,
        "r": 0.42,
        "coefficients": {"diff_x": 1.5, "y": -2.0},
    })
    config = crs.load_weight_coefficient_config(path)
    assert config["name"] == "unit_config"
    assert config["coefficients"] == {"x": 1.5, "y": -2.0}
    assert config["intercept"] == pytest.approx(-0.25)
    assert config["metadata"]["r"] == 0.42
    assert config["path"].endswith("coeff.json")


def test_load_rejects_multi_result_file(tmp_path: Path):
    path = tmp_path / "multi.json"
    path.write_text(json.dumps({
        "model_weight_coeff": {"coefficients": {"diff_x": 1.0}},
        "model_weight_coeff_2": {"coefficients": {"diff_x": 2.0}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="decompose_weight_configs"):
        crs.load_weight_coefficient_config(path)


def test_load_rejects_view_stacking_and_non_finite_values(tmp_path: Path):
    stacking = _write_single(tmp_path / "stacking.json", {
        "type": "view_stacking",
        "coefficients": {"diff_x": 1.0},
    })
    with pytest.raises(ValueError, match="linear_weighted_sum"):
        crs.load_weight_coefficient_config(stacking)

    non_finite = tmp_path / "nan.json"
    non_finite.write_text(
        '{"model_weight_coeff": {"type": "linear_weighted_sum", '
        '"coefficients": {"diff_x": NaN}}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        crs.load_weight_coefficient_config(non_finite)


def test_load_rejects_conflicting_duplicate_feature_names(tmp_path: Path):
    path = _write_single(tmp_path / "conflict.json", {
        "coefficients": {"diff_x": 1.0, "x": 2.0},
    })
    with pytest.raises(ValueError, match="Conflicting"):
        crs.load_weight_coefficient_config(path)


# ══════════════════════════════════════════════════════════════════════════
#  相似度计算
# ══════════════════════════════════════════════════════════════════════════

def test_weighted_similarity_direction_missing_values_ties_and_exclusions():
    datasets = {
        "zero": {},
        "missing_nan": {"a": None, "b": float("nan")},
        "one": {"a": 1.0},
        "negative_one": {"a": -1.0},
        "three": {"a": 1.0, "b": 1.0},
        "target_1": {"a": 0.0},
        "target_2": {"a": 0.0},
    }
    target = {"a": 0.0, "b": 0.0}
    result = crs.compute_sim_weighted(
        target, datasets, {"a": 1.0, "b": 2.0}, intercept=0.0,
        excluded_names={"target_1"}, excluded_series={"target"},
    )
    names = [name for name, _, _ in result]
    # 缺失/NaN 都按 0.0 处理，与 zero 完全相同；Python 稳定排序保留插入顺序。
    assert names[:2] == ["zero", "missing_nan"]
    # |a| 相同的一对保持输入顺序，且 composite 越大 s_sim 越小。
    assert names.index("one") < names.index("negative_one")
    assert names.index("negative_one") < names.index("three")
    assert "target_1" not in names and "target_2" not in names
    scores = {name: score for name, score, _ in result}
    assert scores["zero"] == pytest.approx(0.0)
    assert scores["one"] == pytest.approx(-1.0)
    assert scores["negative_one"] == pytest.approx(-1.0)
    assert scores["three"] == pytest.approx(-3.0)
    assert scores["three"] == min(scores.values())


def test_weighted_similarity_uses_intercept_and_absolute_difference():
    result = crs.compute_sim_weighted(
        {"x": 10.0},
        {"a": {"x": 12.0}, "b": {"x": 8.0}},
        {"x": 0.5}, intercept=2.0,
    )
    assert [name for name, _, _ in result] == ["a", "b"]
    assert result[0][1] == pytest.approx(-(2.0 + 0.5 * 2.0))
    assert result[1][1] == pytest.approx(-(2.0 + 0.5 * 2.0))


# ══════════════════════════════════════════════════════════════════════════
#  KB 特征补齐
# ══════════════════════════════════════════════════════════════════════════

def test_attach_cached_features_adds_task_type():
    datasets = {"d1": {"x": 1.0}, "d2": {"x": 2.0}}
    cache = {"d1": {"task_type": 0.5, "x": 9.0}, "d2": {"task_type": 0.0}}
    enriched, diagnostics = crs._attach_cached_features(
        datasets, cache, ["task_type"], cache_path=Path("cache.json"),
    )
    assert enriched["d1"]["task_type"] == 0.5
    assert enriched["d2"]["task_type"] == 0.0
    # 缓存中的 x 不应覆盖 KB 自己的 x。
    assert enriched["d1"]["x"] == 1.0
    assert diagnostics["feature_enrichment"]["attached_counts"] == {"task_type": 2}


def test_attach_cached_features_rejects_missing_or_invalid_task_type():
    datasets = {"d1": {"x": 1.0}, "d2": {"x": 2.0}}
    with pytest.raises(ValueError, match="lacks task_type"):
        crs._attach_cached_features(
            datasets, {"d1": {"task_type": 0.5}}, ["task_type"],
            cache_path=Path("cache.json"),
        )
    with pytest.raises(ValueError, match="0.0 .*0.5"):
        crs._attach_cached_features(
            datasets,
            {"d1": {"task_type": 0.5}, "d2": {"task_type": 1.0}},
            ["task_type"], cache_path=Path("cache.json"),
        )


def test_attach_cached_features_records_unavailable_optional_feature():
    datasets = {"d1": {"x": 1.0}}
    enriched, diagnostics = crs._attach_cached_features(
        datasets, {"d1": {}}, ["new_feature"], cache_path=Path("cache.json"),
    )
    assert "new_feature" not in enriched["d1"]
    assert diagnostics["feature_enrichment"]["unavailable_counts"] == {"new_feature": 1}


# ══════════════════════════════════════════════════════════════════════════
#  真实 CASHCRS 集成
# ══════════════════════════════════════════════════════════════════════════

class TestWeightedIntegration:
    @pytest.fixture(autouse=True)
    def fixture(self, tmp_path: Path):
        self.directory = tmp_path
        self.db = tmp_path / "tiny.sqlite"
        entries = [
            ("first", "alpha", .9, "gaussian_nb", {"var_smoothing": 1e-9}, 0),
            ("skip", "beta", .8, "libsvm_svc", {"C": 0.0}, 1),
            ("third", "gamma", .7, "decision_tree", {"max_depth_factor": 1.5}, 2),
            ("reserve", "delta", .6, "gaussian_nb", {"var_smoothing": 1e-8}, 3),
            ("self", "target_1", 1.0, "gaussian_nb", {}, 4),
            ("sibling", "target_2", .99, "gaussian_nb", {}, 5),
        ]
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)")
            for key, dataset, quality, algorithm, params, index in entries:
                record = {
                    "Dataset_Meta_Info": {
                        "Name": dataset,
                        "Meta_Features": {"Explicit": {"x": index}},
                    },
                    "Performance_Outcomes": {
                        "Config_Quality": quality, "Rank_Score": index,
                    },
                    "Algorithm_Configuration": {
                        "Algorithm": algorithm, "Hyperparameters": params,
                    },
                    "Source": "",
                }
                connection.execute(
                    "INSERT INTO kv_store VALUES (?, ?)", (key, json.dumps(record)),
                )
        self.config_path = tmp_path / "retrieval.yaml"
        self.config_path.write_text(yaml.safe_dump({
            "paths": {
                "sqlite_db": str(self.db),
                # task_type 补齐场景需要该路径；本测试故意指向不存在的文件。
                "meta_norm_cache": str(tmp_path / "missing_cache.json"),
            },
            "meta_features": {"feature_views": VIEWS, "weights": [0.6, 0.4]},
            "feature_selection": {"enabled": False},
        }, sort_keys=False), encoding="utf-8")
        self.coeff_path = _write_single(tmp_path / "coeff.json", {
            "name": "unit_weighted",
            "type": "linear_weighted_sum",
            "intercept": 0.0,
            "coefficients": {"diff_x": 1.0},
        })
        self.cs = build_search_space(seed=0, task_type="classification")

    def optimizer(self, **kwargs):
        options = dict(
            target_features={"x": 8.0},
            similarity_mode="weighted_linear_diff",
            similarity_coeff_path=self.coeff_path,
            # decision_tree 的 max_depth_factor 需要 n_features 才能适配。
            raw_training_data=(np.zeros((4, 10)), np.array([0, 1, 0, 1])),
            top_k_sim=4, top_k_config=3, n_push=2, algorithm_n_push=None,
        )
        options.update(kwargs)
        return crs.CASHCRS(
            history=Mock(), cs=self.cs,
            exp_config=ExperimentConfig(
                dataset="target_1.csv", task_type="classification", random_state=17,
            ),
            config_path=self.config_path, index_path=False,
            **options,
        )

    def test_weighted_queue_ranking_and_audit(self):
        optimizer = self.optimizer()
        optimizer.ask()
        recommendation = optimizer.recommendation
        diagnostics = optimizer.diagnostics

        selected = recommendation["selected_datasets"]
        assert [item["name"] for item in selected] == [
            "delta", "gamma", "beta", "alpha",
        ]
        assert [item["s_sim"] for item in selected] == [-5.0, -6.0, -7.0, -8.0]
        assert recommendation["retrieval_parameters"]["similarity_mode"] == \
            "weighted_linear_diff"
        assert recommendation["retrieval_parameters"]["similarity_decay"] is None
        assert recommendation["retrieval_parameters"]["similarity_coeff_name"] == \
            "unit_weighted"
        assert "s_sim = -composite" in recommendation["similarity_score_definition"]

        assert diagnostics["similarity_mode"] == "weighted_linear_diff"
        assert diagnostics["similarity_ranking_direction"] == "lower_composite_first"
        assert diagnostics["similarity_coeff_name"] == "unit_weighted"
        assert diagnostics["coefficient_count"] == 1
        assert diagnostics["coefficient_nonzero_count"] == 1
        assert diagnostics["coefficient_features_missing_from_kb"] == []
        assert diagnostics["feature_selection_applied"] is False
        assert (diagnostics["ranked_count"], diagnostics["examined_count"],
                diagnostics["queued_count"], diagnostics["skipped_count"],
                diagnostics["unexamined_count"]) == (4, 4, 3, 1, 0)
        assert diagnostics["skip_reasons"] == {"adaptation_failed": 1}
        assert diagnostics["queue_filled"] is True
        assert [r["config_id"] for r in recommendation["recommended_configs"]] == [
            "first", "third", "reserve",
        ]

    def test_weighted_requires_target_task_type_when_coefficient_uses_it(self):
        coeff = _write_single(self.directory / "coeff_task.json", {
            "name": "with_task",
            "type": "linear_weighted_sum",
            "intercept": 0.0,
            "coefficients": {"diff_x": 1.0, "diff_task_type": 0.5},
        })
        optimizer = self.optimizer(similarity_coeff_path=coeff)
        with pytest.raises(ValueError, match="no task_type"):
            optimizer.ask()

    def test_weighted_accepts_normalized_task_type_target(self):
        coeff = _write_single(self.directory / "coeff_task.json", {
            "name": "with_task",
            "type": "linear_weighted_sum",
            "intercept": 0.0,
            "coefficients": {"diff_x": 1.0, "diff_task_type": 0.5},
        })
        optimizer = self.optimizer(
            similarity_coeff_path=coeff, target_features={"x": 8.0, "task_type": 0.5},
        )
        # 测试 KB 没有 task_type，且未提供归一化缓存，因此补齐阶段会明确报错。
        with pytest.raises(FileNotFoundError, match="normalized metadata cache"):
            optimizer.ask()

    def test_multi_view_rejects_coefficient_path(self):
        optimizer = self.optimizer(similarity_mode="multi_view")
        with pytest.raises(ValueError, match="only valid with"):
            optimizer.ask()

    def test_cache_task_type_guard_rejects_wrong_branch(self):
        """缓存任务类型与当前任务不一致时不能复用元特征。"""
        optimizer = self.optimizer()
        # 分类：归一化缓存 0.5 与原始缓存 1.0 都接受。
        assert optimizer._cache_task_type_matches({"task_type": 0.5})[0]
        assert optimizer._cache_task_type_matches({"task_type": 1.0})[0]
        # 回归分支的缓存条目必须被拒绝。
        matches, cached = optimizer._cache_task_type_matches({"task_type": 0.0})
        assert not matches and cached == 0.0
        # 缺少 task_type 时保持向后兼容。
        assert optimizer._cache_task_type_matches({})[0]

        optimizer.exp_config = ExperimentConfig(
            dataset="target_1.csv", task_type="regression", random_state=17,
        )
        assert optimizer._cache_task_type_matches({"task_type": 0.0})[0]
        assert not optimizer._cache_task_type_matches({"task_type": 0.5})[0]

    def test_target_metadata_reextracts_on_cache_task_type_mismatch(self):
        """缓存 task_type 错误时必须回退到实时抽取。"""
        cache_path = self.directory / "metadata_cache.json"
        cache_path.write_text(
            json.dumps({"target_1.csv": {"task_type": 0.0, "x": 1.0}}),
            encoding="utf-8",
        )
        # 关闭调用方注入的特征，强制走缓存 → 校验 → 实时抽取路径。
        optimizer = self.optimizer(target_features=None)
        optimizer.meta_cache_path = str(cache_path)
        with pytest.warns(RuntimeWarning, match="does not match"), \
             patch.object(
                 optimizer, "_extract_target_metadata",
                 return_value=(
                     {"x": 2.0},
                     {"metadata_source": "extracted_train_split"},
                 ),
             ):
            features, diagnostics = optimizer._target_metadata(
                "target_1.csv", {"meta_norm_cache": str(cache_path)},
            )
        assert features == {"x": 2.0}
        assert diagnostics["metadata_source"] == "extracted_train_split"
        assert diagnostics["cache_miss"]["cache_rejected_reason"] == \
            "task_type_mismatch"
        assert diagnostics["cache_miss"]["cache_task_type"] == 0.0
