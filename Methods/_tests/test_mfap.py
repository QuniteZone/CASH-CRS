"""Unit tests for model-family-adaptive preprocessing (MFAP)."""
import unittest

import numpy as np
import pandas as pd

from baselines.core.data import feature_layout, preprocess_train_test
from baselines.core.mfap import (
    TREE_MODEL_FAMILIES,
    apply_mfap_clipping,
    normalize_variant,
    resolve_clip_policy,
    should_clip,
)


class MFAPTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({
            'number': list(range(20)) + [np.nan],
            'category': ['known'] * 21,
        })
        self.heldout = pd.DataFrame({
            'number': [np.nan, 10000.0],
            'category': ['new', 'known'],
        })
        self.x, _, self.xt, _ = preprocess_train_test(
            self.train, pd.Series(list(range(21))),
            self.heldout, pd.Series([0, 1]), 'regression')
        self.n_numeric = feature_layout(self.train)['numeric_feature_count']

    def test_variant_aliases_and_policies(self):
        self.assertEqual(normalize_variant(None), 'default')
        self.assertEqual(normalize_variant('mfap'), 'mfap')
        self.assertEqual(normalize_variant('noclip'), 'no_clip')
        self.assertEqual(normalize_variant('smart_clip'), 'mfap')
        self.assertEqual(resolve_clip_policy('mlp', 'mfap'), 'non_tree')
        self.assertEqual(resolve_clip_policy('lightgbm', 'mfap'), 'none')
        self.assertEqual(resolve_clip_policy('lightgbm', 'no_clip'), 'none')
        self.assertEqual(resolve_clip_policy('lightgbm', 'default'), 'all')
        self.assertTrue(should_clip('lightgbm', 'default'))
        self.assertFalse(should_clip('lightgbm', 'mfap'))
        self.assertTrue(should_clip('mlp', 'mfap'))
        self.assertIn('lightgbm', TREE_MODEL_FAMILIES)
        with self.assertRaises(ValueError):
            normalize_variant('unknown_policy')

    def test_default_clips_all_models_on_numeric_columns_only(self):
        for choice in ('lightgbm', 'mlp'):
            _, xt, info = apply_mfap_clipping(
                self.x, self.xt, choice=choice, variant='default',
                numeric_feature_count=self.n_numeric)
            self.assertTrue(info['clipped'])
            self.assertEqual(info['policy'], 'all')
            self.assertLess(xt[1, 0], 100)
            self.assertEqual(xt[0, 1], -1)

    def test_smart_clip_skips_trees_and_clips_non_trees(self):
        _, xt_tree, tree_info = apply_mfap_clipping(
            self.x, self.xt, choice='lightgbm', variant='mfap',
            numeric_feature_count=self.n_numeric)
        self.assertFalse(tree_info['clipped'])
        self.assertEqual(tree_info['policy'], 'none')
        self.assertEqual(xt_tree[1, 0], 10000.0)

        _, xt_mlp, mlp_info = apply_mfap_clipping(
            self.x, self.xt, choice='mlp', variant='mfap',
            numeric_feature_count=self.n_numeric)
        self.assertTrue(mlp_info['clipped'])
        self.assertEqual(mlp_info['policy'], 'non_tree')
        self.assertLess(xt_mlp[1, 0], 100)

    def test_no_clip_and_alias_equivalence(self):
        _, xt_no, no_info = apply_mfap_clipping(
            self.x, self.xt, choice='mlp', variant='no_clip',
            numeric_feature_count=self.n_numeric)
        self.assertFalse(no_info['clipped'])
        self.assertEqual(xt_no[1, 0], 10000.0)

        _, xt_a, info_a = apply_mfap_clipping(
            self.x, self.xt, choice='linear_model', variant='mfap',
            numeric_feature_count=self.n_numeric)
        _, xt_b, info_b = apply_mfap_clipping(
            self.x, self.xt, choice='linear_model', variant='mfap',
            numeric_feature_count=self.n_numeric)
        self.assertEqual(info_a['variant'], 'mfap')
        self.assertEqual(info_b['variant'], 'mfap')
        np.testing.assert_array_equal(xt_a, xt_b)

    def test_clipper_is_fit_on_training_data_only(self):
        # Changing held-out values must not move the clipping bounds.
        xt_extreme = self.xt.copy()
        xt_extreme[1, 0] = 1e12
        _, xt_a, _ = apply_mfap_clipping(
            self.x, self.xt, choice='mlp', variant='mfap',
            numeric_feature_count=self.n_numeric)
        _, xt_b, _ = apply_mfap_clipping(
            self.x, xt_extreme, choice='mlp', variant='mfap',
            numeric_feature_count=self.n_numeric)
        self.assertEqual(xt_b[0, 0], xt_a[0, 0])
        self.assertAlmostEqual(xt_b[1, 0], xt_a[1, 0])


if __name__ == '__main__':
    unittest.main()
