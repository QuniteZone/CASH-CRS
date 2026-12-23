"""Regression tests for failure semantics and held-out evaluation isolation."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd
from ConfigSpace import ConfigurationSpace, CategoricalHyperparameter

from baselines.core.data import preprocess_train_test, load_csv_dataset, _build_preprocessor
from baselines.core.types import ExperimentConfig, RunValue, StopWatch, TrialInfo
from baselines.core.history import TrialHistory
from baselines.core.trainer import train_model, _compute_regression_metrics
from baselines.evaluation import runner
from baselines.hpo.bo import BayesianOptimization


class EvaluationIsolationTests(unittest.TestCase):
    def test_failure_values(self):
        for loss in [np.inf, -np.inf, np.nan]:
            value = RunValue(default=loss)
            self.assertEqual(value.status, 'CRASHED')
            self.assertEqual(value.default, np.inf)
            self.assertTrue(value.error_msg)
        value = RunValue(default=0.1, error_msg='original error')
        self.assertEqual(value.default, np.inf)
        self.assertEqual(value.error_msg, 'original error')
        value = _compute_regression_metrics(np.array([0., 1.]), np.array([np.nan, 1.]), 1.)
        self.assertEqual(value.status, 'CRASHED')
        value = _compute_regression_metrics(np.array([0., 1.]), np.array([1e5, 1e5]), 1.)
        self.assertGreater(value.default, 1e6)

    def test_early_training_exception(self):
        job = SimpleNamespace(seed=1, task_type='classification')
        with patch('baselines.core.trainer.enable_numpy_reproduce', side_effect=ValueError('early failure')):
            result = train_model(job)
        self.assertEqual(result.status, 'CRASHED')
        self.assertEqual(result.default, np.inf)
        self.assertIn('early failure', result.error_msg)

    def test_preprocessing_training_only(self):
        train = pd.DataFrame({'number': list(range(20)) + [np.nan], 'category': ['known'] * 21})
        heldout = pd.DataFrame({'number': [np.nan, 10000.], 'category': ['new', 'known']})
        x, y, xt, yt = preprocess_train_test(train, pd.Series(['a', 'b', 'c'] * 7),
                                           heldout, pd.Series(['b', 'c']), 'classification')
        self.assertAlmostEqual(xt[0, 0], 9.5)
        # The shared preprocessing stage is model-agnostic and must not clip.
        self.assertEqual(xt[1, 0], 10000.0)
        self.assertEqual(xt[0, 1], -1)
        np.testing.assert_array_equal(yt, [1, 2])
        # Model-adaptive clipping (MFAP) is applied in the model-adaptation
        # layer using the numeric feature slice recorded by feature_layout.
        from baselines.core.data import feature_layout
        from baselines.core.mfap import apply_mfap_clipping
        layout = feature_layout(train)
        _, xt_clipped, info = apply_mfap_clipping(
            x, xt, choice='linear_model', variant='default',
            numeric_feature_count=layout['numeric_feature_count'])
        self.assertTrue(info['clipped'])
        self.assertLess(xt_clipped[1, 0], 100)

    def test_legacy_loader_splits_before_fit(self):
        from sklearn.model_selection import train_test_split
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.csv'
            frame = pd.DataFrame({'x': np.arange(100, dtype=float), 'target': np.arange(100, dtype=float)})
            train_ids, test_ids = train_test_split(np.arange(100), test_size=0.3, random_state=45)
            frame.loc[test_ids, 'x'] = 1e9
            frame.to_csv(path, index=False)
            with patch('baselines.core.data._build_preprocessor', wraps=_build_preprocessor) as build:
                result = load_csv_dataset(str(path), seed=42, fold_index=3, task_type='regression')
            self.assertEqual(set(build.call_args.args[0].index), set(train_ids))
            # Global preprocessing no longer clips; test outliers stay visible
            # until the model-adaptation layer applies its MFAP policy.
            self.assertGreaterEqual(result[2].max(), 1e9)

    def test_raw_splits_reproducible_and_stratified(self):
        from baselines.core.data import load_csv_raw_dataset
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.csv'
            pd.DataFrame({'x': np.arange(240), 'target': np.tile(np.arange(12), 20)}).to_csv(path, index=False)
            first = load_csv_raw_dataset(str(path), seed=44, test_size=0.2, task_type='classification')
            same = load_csv_raw_dataset(str(path), seed=44, test_size=0.2, task_type='classification')
            other = load_csv_raw_dataset(str(path), seed=45, test_size=0.2, task_type='classification')
            self.assertEqual(list(first[1].index), list(same[1].index))
            self.assertNotEqual(set(first[1].index), set(other[1].index))
            self.assertTrue((first[3].value_counts() == 4).all())

    def test_split_keeps_singleton_classes_in_train(self):
        """单样本类别不能被分到测试集，否则标签编码会报未见标签。"""
        from baselines.core.data import split_train_test
        X = pd.DataFrame({'x': np.arange(92, dtype=float)})
        y = pd.Series(list(np.repeat(np.arange(9), 10)) + ['rare_a', 'rare_b'])
        X_train, X_test, y_train, y_test = split_train_test(
            X, y, test_size=0.2, random_state=42, task_type='classification',
        )
        self.assertEqual(len(X_train) + len(X_test), len(y))
        # 测试集的每个类别都必须在训练集中出现。
        self.assertFalse(set(y_test) - set(y_train))
        # 两个单样本类别只能留在训练集。
        self.assertTrue({'rare_a', 'rare_b'}.issubset(set(y_train)))
        self.assertNotIn('rare_a', set(y_test))
        self.assertNotIn('rare_b', set(y_test))

    def test_split_singleton_classes_reproducible(self):
        from baselines.core.data import split_train_test
        X = np.arange(40, dtype=float).reshape(-1, 1)
        y = np.array([0] * 19 + [1] * 19 + [2, 3])
        first = split_train_test(
            X, y, test_size=0.25, random_state=7, task_type='classification',
        )
        same = split_train_test(
            X, y, test_size=0.25, random_state=7, task_type='classification',
        )
        for left, right in zip(first, same):
            np.testing.assert_array_equal(left, right)

    def test_nonfinite_classification_objective(self):
        from baselines.core.trainer import _compute_classification_metrics
        with patch('baselines.core.trainer.get_metric', return_value=SimpleNamespace(
                compute_loss=lambda *args: np.nan)):
            result = _compute_classification_metrics(np.array([0, 1]), np.array([0, 1]), None, 'accuracy', 1.)
        self.assertEqual(result.status, 'CRASHED')
        self.assertEqual(result.default, np.inf)
        self.assertIn('Non-finite', result.error_msg)

    def test_bo_filters_failed_observations(self):
        cs = ConfigurationSpace(seed=3)
        cs.add_hyperparameter(CategoricalHyperparameter('__choice__', ['a', 'b']))
        history = TrialHistory(cs, 3, StopWatch(), ExperimentConfig())
        for value in [RunValue(2.), RunValue(3.), RunValue(np.inf)]:
            history.add(cs.sample_configuration(), value)
        legacy = RunValue(0.)
        legacy.status = 'CRASHED'
        history.add(cs.sample_configuration(), legacy)
        bo = BayesianOptimization(history, cs, ExperimentConfig(), n_warmup=0, n_candidate_samples=2)
        bo._gp = Mock()
        bo._gp.predict.return_value = (np.array([0., 1.]), np.ones(2))
        bo.ask()
        np.testing.assert_array_equal(bo._gp.fit.call_args.args[1], [-2., -3.])

    def test_runner_validation_final_and_all_failed(self):
        for all_failed in [False, True]:
            with self.subTest(all_failed=all_failed), tempfile.TemporaryDirectory() as tmp:
                csv = Path(tmp) / 'data.csv'
                pd.DataFrame({'x': np.arange(100), 'target': np.tile([0, 1], 50)}).to_csv(csv, index=False)
                cs = ConfigurationSpace(seed=1)
                cs.add_hyperparameter(CategoricalHyperparameter('__choice__', ['a', 'b']))
                configs = [cs.sample_configuration() for _ in range(3)]
                calls, fits, told, captured = [], [], [], {}
                original_preprocess = runner.preprocess_train_test
                def preprocess(x, y, xt, yt, task):
                    fits.append((set(x.index), set(xt.index)))
                    return original_preprocess(x, y, xt, yt, task)
                def factory(name, **kwargs):
                    captured.update(kwargs)
                    sequence = iter(configs)
                    return SimpleNamespace(ask=lambda: TrialInfo(next(sequence)),
                                           tell=lambda info, value: told.append(value))
                def train(job):
                    calls.append(job)
                    if all_failed or len(calls) == 1:
                        return RunValue(np.inf, error_msg='failed')
                    return RunValue(0.4 if len(calls) == 2 else 0.2)
                config = ExperimentConfig(csv_path=str(csv), metric='accuracy', max_iterations=3, fold_index=2)
                with patch.object(runner, 'build_search_space', return_value=cs), \
                     patch.object(runner, 'load_hpo_method', side_effect=factory), \
                     patch.object(runner, 'train_model', side_effect=train), \
                     patch.object(runner, 'preprocess_train_test', side_effect=preprocess):
                    path = runner.run_experiment(config, tmp)
                self.assertEqual(config.task_type, 'auto')
                self.assertEqual(captured['exp_config'].task_type, 'classification')
                self.assertEqual(captured['training_data'][0].shape[0], 60)
                raw_x, raw_y = captured['raw_training_data']
                self.assertIsInstance(raw_x, pd.DataFrame)
                self.assertIsInstance(raw_y, pd.Series)
                self.assertEqual(set(raw_x.index), fits[0][0])
                self.assertTrue(raw_x.index.equals(raw_y.index))
                self.assertFalse(set(raw_x.index) & fits[0][1])
                self.assertEqual(len(told), 3)
                self.assertEqual(told[0].status, 'CRASHED')
                self.assertEqual(told[0].additional_info['error_msg'], 'failed')
                self.assertEqual(captured['history'].count, 3)
                frame = pd.read_csv(path)
                self.assertTrue(frame.validation.all())
                self.assertTrue((frame['split'] == 'validation').all())
                self.assertEqual(frame.status.iloc[0], 'CRASHED')
                self.assertEqual(frame.error_msg.iloc[0], 'failed')
                self.assertEqual(len(calls), 3 if all_failed else 4)
                finals = list(Path(tmp).glob('*.final.csv.gz'))
                self.assertEqual(len(finals), 0 if all_failed else 1)
                self.assertEqual(len(fits), 1 if all_failed else 2)
                self.assertEqual(len(fits[0][0]), 60)
                self.assertEqual(len(fits[0][1]), 20)
                self.assertFalse(fits[0][0] & fits[0][1])
                if not all_failed:
                    self.assertEqual(fits[1][0], fits[0][0] | fits[0][1])
                    self.assertFalse(fits[1][0] & fits[1][1])
                    self.assertEqual(len(fits[1][1]), 20)
                    self.assertEqual(calls[-1].config, configs[2])
                    self.assertEqual(calls[-1].X_train.shape[0], 80)
                    self.assertEqual(pd.read_csv(finals[0])['split'].iloc[0], 'test')
                result = load_csv_dataset(str(csv), seed=42)
                self.assertEqual(len(result), 5)
                self.assertEqual(result[0].shape[0], 70)


if __name__ == '__main__':
    unittest.main()
