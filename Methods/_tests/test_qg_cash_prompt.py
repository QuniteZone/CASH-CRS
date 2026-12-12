"""QG-CASH 提示词：九段齐全、搜索空间不截断、槽位要求可执行化。"""
import importlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))

prompt = importlib.import_module("baselines.hpo.QG-CASH.prompt")


def make_context(**overrides):
    context = {
        "task": {"dataset": "iris_61", "task_type": "classification",
                 "metric": "accuracy", "loss_name": "1 - accuracy",
                 "budget": 100, "served": 15, "remaining": 85},
        "meta": {"n_train": 120, "n_features": 4, "n_classes": 3},
        "families": [
            {"family": "random_forest",
             "stats": {"n_evals": 3, "n_success": 3, "best_loss": 0.02,
                       "median_loss": 0.05},
             "params": ["n_estimators: int [10, 1000] 默认 100",
                        "max_depth: int [1, 20] 默认 3"]},
            {"family": "xgboost", "stats": None,
             "params": ["learning_rate: float [1e-05, 100.0] (log) 默认 0.1"]},
        ],
        "leaderboard": [
            {"family": "random_forest", "n_evals": 3, "n_success": 3,
             "best_loss": 0.02, "median_loss": 0.05, "last3": [0.02, 0.05]},
        ],
        "untested_families": ["xgboost"],
        "best": {"family": "random_forest", "loss": 0.02,
                 "source": "queue_index=4",
                 "hyperparameters": {"n_estimators": 100}},
        "recent": [
            {"slot": "T1", "action": "FREE", "family": "random_forest",
             "loss": 0.02, "status": "SUCCESS", "hyperparameters": {}},
            {"slot": "T2", "action": "QUEUE", "family": "xgboost",
             "loss": None, "status": "FAILED", "hyperparameters": {}},
        ],
        "pending": [{"family": "xgboost",
                     "hyperparameters": {"n_estimators": 300}}],
        "queue_reference": [
            {"queue_index": 20, "family": "xgboost",
             "source_dataset": "source_a", "crs_score": 0.91,
             "hyperparameters": {"n_estimators": 500}},
        ],
        "allowed_families": ["random_forest"],
        "slot": {"type": "exploit", "position": 1, "slots_per_cycle": 5,
                 "cycle_index": 1, "call": 1},
        "explore_novelty": 3,
        "task_type": "classification",
    }
    context.update(overrides)
    return context


class FreePromptTest(unittest.TestCase):
    def _text(self, **overrides):
        return prompt.build_free_prompt(make_context(**overrides))

    def test_all_nine_sections_present(self):
        text = self._text()
        for index, title in enumerate([
                "## 1. 任务", "## 2. 数据画像", "## 3. 搜索空间", "## 4. 族排行榜",
                "## 5. 当前最优", "## 6. 最近实测记录", "## 7. 参考队列",
                "## 8. 本轮要求", "## 9. 输出"], start=1):
            self.assertIn(title, text)

    def test_every_parameter_is_listed_not_truncated(self):
        text = self._text()
        self.assertIn("n_estimators: int [10, 1000] 默认 100", text)
        self.assertIn("max_depth: int [1, 20] 默认 3", text)
        self.assertIn("learning_rate: float [1e-05, 100.0] (log) 默认 0.1", text)

    def test_mode_switches_are_forbidden_in_the_prompt(self):
        text = self._text()
        self.assertIn("不要写以 _mode 结尾的开关", text)

    def test_leaderboard_shows_untested_families(self):
        text = self._text()
        self.assertIn("（未评估）xgboost", text)

    def test_recent_failures_are_labelled(self):
        text = self._text()
        self.assertIn("FAILED: FAILED", text)
        self.assertIn("尚待评估", text)

    def test_queue_reference_is_labelled_not_evaluated(self):
        text = self._text()
        self.assertIn("**本数据集尚未评估**", text)
        self.assertIn("queue_index=20", text)
        self.assertIn("来源 source_a", text)

    def test_exploit_slot_names_the_best_family(self):
        text = self._text()
        self.assertIn("以当前最优所在族（random_forest）为起点", text)

    def test_switch_slot_lists_allowed_families(self):
        text = self._text(slot={"type": "switch", "position": 2,
                                "slots_per_cycle": 5, "cycle_index": 1,
                                "call": 2},
                          allowed_families=["xgboost", "mlp"])
        self.assertIn("从以下族中选一个：xgboost、mlp", text)
        self.assertIn("不要沿用当前最优所在族的参数习惯", text)

    def test_explore_slot_states_the_novelty_requirement(self):
        text = self._text(slot={"type": "explore", "position": 5,
                                "slots_per_cycle": 5, "cycle_index": 1,
                                "call": 5},
                          allowed_families=["xgboost"])
        self.assertIn("至少 3 个参数不同", text)

    def test_exploit_without_a_best_falls_back_to_a_family_list(self):
        # WARM 全部失败时还没有最优；旧提示词会印出“（None）”。
        text = self._text(best=None, allowed_families=["xgboost", "mlp"])
        self.assertNotIn("（None）", text)
        self.assertIn("还没有成功评估的配置，精修槽退化", text)
        self.assertIn("xgboost、mlp", text)

    def test_all_failed_family_shows_dashes_not_none(self):
        text = self._text(leaderboard=[
            {"family": "xgboost", "n_evals": 2, "n_success": 0,
             "best_loss": None, "median_loss": None, "last3": []}])
        self.assertIn("xgboost | 2 | 0 | — | —", text)
        self.assertNotIn("None", text)

    def test_empty_history_is_handled(self):
        text = self._text(best=None, leaderboard=[], untested_families=[],
                          recent=[], pending=[], queue_reference=[])
        self.assertIn("还没有成功评估的配置", text)
        self.assertIn("还没有实测记录", text)
        self.assertIn("队列余项已用完", text)

    def test_output_contract_is_json_only(self):
        text = self._text()
        self.assertIn('"family": "<族名>"', text)
        self.assertIn('"hyperparameters"', text)
        self.assertIn('"expectation"', text)


class SystemPromptTest(unittest.TestCase):
    def test_six_principles_are_stated(self):
        text = prompt.build_system_prompt()
        for keyword in ("可执行优先", "用本任务的实测证据做决定",
                        "一次同时修改多个相互关联的参数", "不要复述",
                        "参考队列", "只输出一个 JSON 对象"):
            self.assertIn(keyword, text)

    def test_repeats_the_structural_contract(self):
        text = prompt.build_system_prompt()
        self.assertIn("不要写族名前缀", text)
        self.assertIn("_mode", text)


class RepairPromptTest(unittest.TestCase):
    def test_repair_prompt_contains_every_concrete_error(self):
        text = prompt.build_repair_prompt(
            "USER", '{"family": "rf"}',
            ["nope 不是族 random_forest 的参数", "learning_rate: 对数尺度的参数必须 > 0"])
        self.assertIn("nope 不是族 random_forest 的参数", text)
        self.assertIn("learning_rate: 对数尺度的参数必须 > 0", text)
        self.assertIn('{"family": "rf"}', text)
        self.assertIn("USER", text)


if __name__ == "__main__":
    unittest.main()
