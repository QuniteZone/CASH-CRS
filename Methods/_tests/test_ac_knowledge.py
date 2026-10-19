"""Tests for independent AC statistics and the provisional read-only audit."""
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from baselines.hpo.ac_repro.build_kb import audit, record_gate
from baselines.hpo.ac_repro.meta_features import (
    compute_meta_features, compute_training_features, meta_feature_vector,
)


class ACFeatureTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({
            'number': [0, 1, 0, 1],
            'category': ['a', 'b', None, 'c'],
            'flag': [True, False, True, False],
        })
        self.y = pd.Series(['yes', 'yes', 'yes', 'no'])

    def test_hand_calculated_features(self):
        expected = dict(mf0=2., mf2=.75, mf4=1., mf6=1 / 3,
                        mf7=3., mf9=2., mf13=3.)
        self.assertEqual(compute_training_features(self.X, self.y), expected)
        frame = self.X.assign(outcome=self.y)
        self.assertEqual(compute_meta_features(frame, 'outcome'), expected)
        np.testing.assert_array_equal(meta_feature_vector(frame, 'outcome'),
                                      list(expected.values()))

    def test_explicit_category_and_numeric_low_cardinality(self):
        numeric = self.X[['number']]
        self.assertEqual(compute_training_features(numeric, self.y)['mf4'], 1.)
        features = compute_training_features(numeric, self.y, ['number'])
        self.assertEqual(features['mf4'], 0.)
        self.assertEqual(features['mf9'], 2.)
        self.assertEqual(features['mf13'], 2.)
        self.assertEqual(compute_training_features(numeric, self.y)['mf9'], 0.)

    def test_missing_categories_excluded(self):
        X = pd.DataFrame({'empty': [None] * 4, 'category': ['a', None, 'b', 'a']})
        features = compute_training_features(X, self.y)
        self.assertEqual(features['mf9'], 0.)
        self.assertEqual(features['mf13'], 2.)

    def test_invalid_inputs(self):
        for X, y, categories in [
            (self.X.iloc[:0], [], ()),
            (self.X, self.y.iloc[:2], ()),
            (self.X, ['a', None, 'b', 'a'], ()),
            (self.X, self.y, ('absent',)),
            (pd.DataFrame([[1, 2]], columns=['x', 'x']), ['a'], ()),
        ]:
            with self.subTest(categories=categories, shape=X.shape):
                with self.assertRaises(ValueError):
                    compute_training_features(X, y, categories)


class ACPriorityTests(unittest.TestCase):
    def test_encoded_importances_are_aggregated_to_original_parameter(self):
        from baselines.hpo.ac import PotentialPriority
        configs = [{'alpha': float(i), 'fit_prior': ['a', 'b', 'c'][i % 3]}
                   for i in range(6)]
        with patch('baselines.hpo.ac.RandomForestRegressor') as factory:
            factory.return_value.feature_importances_ = np.array([.1, .3, .3, .3])
            selected = PotentialPriority().compute_for_pair(
                'history', 'bernoulli_nb', configs, [0., .1, .2, .3, .4, .5])
            self.assertIn('fit_prior', selected)
            self.assertEqual(factory.return_value.fit.call_args.args[0].shape, (6, 4))

    def test_constant_cq_returns_all_parameters(self):
        from baselines.hpo.ac import PotentialPriority
        priority = PotentialPriority()
        result = priority.compute_for_pair('history', 'bernoulli_nb',
                                           [{'alpha': float(i + 1)} for i in range(6)],
                                           [0.] * 6)
        self.assertEqual(result, priority._get_all_hp_names('bernoulli_nb'))

    def test_fallback_uses_classification_subspace(self):
        from baselines.core.search_space import _build_model_subspace, build_search_space
        from baselines.hpo.ac import GAConfig, GAHPO, PotentialPriority

        for algorithm in ('adaboost', 'libsvm_svc', 'sgd'):
            subspace = _build_model_subspace(algorithm, 'classification')
            default = dict(subspace.get_default_configuration())
            cs = build_search_space(include=[algorithm], task_type='classification')
            for reason, qualities in (
                ('few_configs', [0., 1.]),
                ('constant_cq', [0.] * 6),
                ('zero_importance', [i / 10 for i in range(6)]),
            ):
                with self.subTest(algorithm=algorithm, reason=reason):
                    selected = PotentialPriority().compute_for_pair(
                        'history', algorithm, [dict(default) for _ in qualities], qualities)
                    self.assertEqual(set(selected), set(subspace.keys()))
                    mask = {f'{algorithm}__{name}' for name in selected}
                    ga = GAHPO(cs, GAConfig(), fixed_algorithm=algorithm, mutable_hps=mask)
                    self.assertEqual(ga.mutable_hps, mask)

    def test_mixed_conditional_parameters(self):
        from baselines.hpo.ac import PotentialPriority
        configs = [{'alpha': None if i % 2 else i + 1., 'fit_prior': bool(i % 2)}
                   for i in range(8)]
        result = PotentialPriority().compute_for_pair(
            'history', 'bernoulli_nb', configs, [i / 10 for i in range(8)])
        self.assertTrue(result)
        self.assertTrue(set(result).issubset({'alpha', 'fit_prior'}))

    def test_invalid_quality_rejected(self):
        from baselines.hpo.ac import PotentialPriority
        for qualities in [[-1.], [np.nan], []]:
            with self.assertRaises(ValueError):
                PotentialPriority().compute_for_pair(
                    'history', 'bernoulli_nb', [{'alpha': 1.}], qualities)


class ACAuditTests(unittest.TestCase):
    @staticmethod
    def record(cq=0.):
        return {'Source': 'PMLB', 'Dataset_Meta_Info': {'Name': 'toy'},
                'Algorithm_Configuration': {'Algorithm': 'BernoulliNB',
                                            'Hyperparameters': {'alpha': 1.}},
                'Performance_Outcomes': {'Config_Quality': cq,
                                         'Original_Metric': 'macrof1'}}

    def test_cq_zero_passes_quality_gate(self):
        for cq in [0, 0., 1.]:
            self.assertIsNone(record_gate(self.record(cq)))
        for cq in [None, True, '0']:
            self.assertEqual(record_gate(self.record(cq)), 'missing_or_non_numeric_cq')
        for cq in [-1, np.inf, -np.inf, np.nan]:
            self.assertEqual(record_gate(self.record(cq)), 'negative_or_nonfinite_cq')

    def test_malformed_records(self):
        self.assertEqual(record_gate([]), 'invalid_record_object')
        self.assertEqual(record_gate({}), 'missing_performance_outcomes')
        record = self.record()
        record['Algorithm_Configuration']['Hyperparameters'] = []
        self.assertEqual(record_gate(record), 'invalid_configuration_object')

    def test_bounded_readonly_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.db'
            with sqlite3.connect(path) as conn:
                conn.execute('CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)')
                conn.executemany('INSERT INTO kv_store VALUES (?, ?)', [
                    ('pmlb_001', json.dumps(self.record())),
                    ('pmlb_002', 'not json'),
                    ('pmlb_003', json.dumps(self.record(-1))),
                    ('pmlbX001', json.dumps(self.record())),
                ])
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            result = audit(path, 2)
            self.assertEqual(result['sampled_records'], 2)
            self.assertEqual(result['source_counts'], {'PMLB': 2})
            self.assertEqual(result['rejection_counts'], {
                'accepted_transfer_evidence': 1, 'invalid_json': 1})
            self.assertFalse(result['assets_published'])
            self.assertTrue(result['source_file_stat_unchanged'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            with self.assertRaises(ValueError):
                audit(path, 0)

    def test_audit_counts_malformed_nested_objects_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.db'
            records = []
            for field in ('Performance_Outcomes', 'Algorithm_Configuration'):
                for value in (None, [], 'invalid', 7):
                    record = self.record()
                    record[field] = value
                    records.append(record)
            with sqlite3.connect(path) as conn:
                conn.execute('CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)')
                conn.executemany('INSERT INTO kv_store VALUES (?, ?)', [
                    (f'pmlb_{i:03d}', json.dumps(record))
                    for i, record in enumerate(records)
                ])
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            result = audit(path, len(records))
            self.assertEqual(result['sampled_records'], 8)
            self.assertEqual(result['rejection_counts'], {
                'missing_performance_outcomes': 4, 'invalid_configuration_object': 4})
            self.assertEqual(sum(result['source_metric_algorithm_counts'].values()), 8)
            self.assertFalse(result['assets_published'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_invalid_rebuild_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            pointer = Path(tmp) / 'CURRENT'
            pointer.write_text('previous-version', encoding='utf-8')
            with self.assertRaises(FileNotFoundError):
                from baselines.hpo.ac_repro.build_kb import build_assets
                build_assets({'database': str(Path(tmp) / 'missing.db'),
                              'metadata_cache': str(Path(tmp) / 'missing.json'),
                              'source_dir': str(Path(tmp)),
                              'output_root': str(Path(tmp) / 'assets')})
            self.assertEqual(pointer.read_text(encoding='utf-8'), 'previous-version')
            self.assertEqual(list(Path(tmp).iterdir()), [pointer])


if __name__ == '__main__':
    unittest.main()
