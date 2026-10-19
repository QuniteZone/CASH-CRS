"""Offline contracts for caller-owned search spaces across CASH baselines."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from ConfigSpace import (ConfigurationSpace, CategoricalHyperparameter,
                         UniformIntegerHyperparameter, EqualsCondition,
                         ForbiddenAndConjunction, ForbiddenEqualsClause)
from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.core.history import TrialHistory
from baselines.core.models import get_model_names_for_task
from baselines.core.search_space import build_search_space
from baselines.core.types import ExperimentConfig, RunValue, StopWatch
from baselines.evaluation import runner
from baselines.hpo import load_hpo_method
from baselines.hpo import ac, amg
from baselines.hpo.bo import BayesianOptimization
from baselines.hpo.llm_cash import LLMCASH
from baselines.hpo.rs import RandomSearch


class SharedSpaceContractTests(unittest.TestCase):
    def make_inputs(self, task='classification'):
        cs = build_search_space(
            include=['decision_tree', 'random_forest'], task_type=task, seed=17,
        )
        exp = ExperimentConfig(
            dataset='shared_contract_target', task_type=task, random_state=17,
            max_iterations=4, bo_n_warmup=2, bo_kappa=2.0,
        )
        history = TrialHistory(cs, exp.random_state, StopWatch(), exp)
        return cs, exp, history

    def assert_candidate(self, config, cs):
        self.assertIs(config.config_space, cs)
        cs.check_configuration(config)
        self.assertEqual(config.get_array().shape, (len(cs),))
        self.assertIn(config['__choice__'], cs['__choice__'].choices)
        self.assertTrue(set(config).issubset(cs.keys()))

    def test_factory_preserves_space_experiment_and_training_data(self):
        classes = {
            'RS': RandomSearch, 'BO': BayesianOptimization,
            'AMG': amg.AutoMHSGPT, 'AC': ac.AutoCASH, 'LLMCASH': LLMCASH,
        }
        for task in ('classification', 'regression'):
            for method, expected_class in classes.items():
                with self.subTest(task=task, method=method):
                    cs, exp, history = self.make_inputs(task)
                    raw = (
                        pd.DataFrame({'x': np.arange(20, dtype=float)}),
                        pd.Series(np.tile([0, 1], 10) if task == 'classification'
                                  else np.arange(20, dtype=float)),
                    )
                    training = (raw[0].to_numpy(), raw[1].to_numpy())
                    options = ({'llm_cash_options': {
                        'mode': 'zero_shot', 'save_prompt': False,
                    }} if method == 'LLMCASH' else {})
                    # Keep constructors real, but prevent history/prompt I/O.
                    with patch.object(LLMCASH, '_prepare_meta_tasks', return_value=None), \
                         patch.object(LLMCASH, '_save_prompt_if_enabled'):
                        optimizer = load_hpo_method(
                            method, history=history, cs=cs, exp_config=exp,
                            training_data=training, raw_training_data=raw, **options,
                        )
                    self.assertIsInstance(optimizer, expected_class)
                    self.assertIs(optimizer.cs, cs)
                    self.assertIs(optimizer.history, history)
                    self.assertIs(history.cs, cs)
                    self.assertIs(optimizer.exp_config, exp)
                    self.assertEqual(optimizer.exp_config.task_type, task)
                    if method == 'AMG':
                        self.assertIs(optimizer.training_data, training)
                        self.assertEqual(set(optimizer._known_models), set(cs['__choice__'].choices))
                    if method in ('AC', 'LLMCASH'):
                        self.assertIs(optimizer.raw_training_data, raw)
                    if method == 'LLMCASH':
                        self.assertEqual(optimizer._task_type, task)
                        self.assertEqual(set(optimizer._model_names), set(cs['__choice__'].choices))
                    if method == 'BO':
                        self.assertEqual(optimizer.n_warmup, exp.bo_n_warmup)
                        self.assertEqual(optimizer.kappa, exp.bo_kappa)

    def test_rs_candidates_are_legal_full_space_configurations(self):
        for task in ('classification', 'regression'):
            with self.subTest(task=task):
                cs, exp, history = self.make_inputs(task)
                optimizer = load_hpo_method('RS', history, cs, exp)
                for _ in range(8):
                    trial = optimizer.ask()
                    self.assert_candidate(trial.config, cs)
                    self.assertEqual(trial.seed, exp.random_state)

    def test_bo_warmup_and_real_ucb_acquisition(self):
        for task in ('classification', 'regression'):
            with self.subTest(task=task):
                cs, exp, history = self.make_inputs(task)
                optimizer = BayesianOptimization(
                    history, cs, exp, n_warmup=2, n_candidate_samples=3, kappa=2.0,
                )
                gp = Mock()
                gp.predict.return_value = (np.array([0., 1., 0.]), np.array([0., 0., 1.]))
                optimizer._gp = gp
                for index, loss in enumerate((0.4, 0.2)):
                    trial = optimizer.ask()
                    self.assertIs(trial.config, optimizer._warmup_configs[index])
                    self.assert_candidate(trial.config, cs)
                    history.add(trial.config, RunValue(default=loss))
                gp.fit.assert_not_called()
                gp.predict.assert_not_called()
                self.assertEqual(history.count, 2)

                candidates = []
                for model, leaf in [('decision_tree', 1), ('random_forest', 2),
                                    ('decision_tree', 3)]:
                    values = {hp.name: hp.default_value for hp in cs.values()}
                    values.update({'__choice__': model, model + '__min_samples_leaf': leaf})
                    candidates.append(deactivate_inactive_hyperparameters(values, cs))
                for candidate in candidates:
                    self.assert_candidate(candidate, cs)
                # Only GP and sampling are mocked: ask, acquisition and encoder run.
                with patch.object(cs, 'sample_configuration', return_value=candidates) as sample:
                    trial = optimizer.ask()
                sample.assert_called_once_with(size=3)  # No random fallback draw.
                self.assertIs(trial.config, candidates[2])
                self.assert_candidate(trial.config, cs)
                self.assertEqual(trial.seed, exp.random_state)
                gp.fit.assert_called_once()
                gp.predict.assert_called_once()
                train_x, targets = gp.fit.call_args.args
                candidate_x = gp.predict.call_args.args[0]
                np.testing.assert_array_equal(targets, [-0.4, -0.2])
                self.assertEqual(train_x.shape[0], 2)
                self.assertEqual(candidate_x.shape, (3, train_x.shape[1]))
                self.assertGreater(train_x.shape[1], 0)
                self.assertTrue(np.isfinite(train_x).all())
                self.assertTrue(np.isfinite(candidate_x).all())
                self.assertEqual(gp.predict.call_args.kwargs, {'return_std': True})

    def test_public_builder_include_and_exclude_respect_task(self):
        requested = {'decision_tree', 'gaussian_nb', 'elastic_net'}
        for task, expected in (
            ('classification', {'decision_tree', 'gaussian_nb'}),
            ('regression', {'decision_tree', 'elastic_net'}),
        ):
            with self.subTest(task=task):
                included = build_search_space(include=sorted(requested), task_type=task)
                self.assertEqual(set(included['__choice__'].choices), expected)
                excluded = build_search_space(exclude=sorted(requested), task_type=task)
                self.assertEqual(
                    set(excluded['__choice__'].choices),
                    set(get_model_names_for_task(task)) - requested,
                )
                self.assertTrue(set(excluded['__choice__'].choices).isdisjoint(requested))
                wrong_task = 'elastic_net' if task == 'classification' else 'gaussian_nb'
                self.assertNotIn(wrong_task, excluded['__choice__'].choices)
                for cs in (included, excluded):
                    allowed = set(cs['__choice__'].choices)
                    self.assertTrue(all(name == '__choice__' or name.split('__', 1)[0] in allowed
                                        for name in cs.keys()))
                    self.assert_candidate(cs.sample_configuration(), cs)

    def test_amg_offline_candidate_uses_supplied_space(self):
        for task in ('classification', 'regression'):
            with self.subTest(task=task):
                cs, exp, history = self.make_inputs(task)
                optimizer = load_hpo_method('AMG', history, cs, exp)
                with patch.object(amg, '_call_llm', return_value=(
                    '{"model": "decision_tree", "hyperparameters": {}}'
                )) as llm:
                    trial = optimizer.ask()
                llm.assert_called_once()
                self.assert_candidate(trial.config, cs)
                self.assertEqual(trial.config['__choice__'], 'decision_tree')
                self.assertEqual(optimizer.stats()['random_fallback'], 0)
                self.assertEqual(optimizer.stats()['build_ok'], 1)

    def test_ac_real_initialization_selects_only_actual_choices(self):
        cs, exp, history = self.make_inputs()
        raw = (pd.DataFrame({'x': [0., 1., 2., 3.]}), pd.Series([0, 1, 0, 1]))
        optimizer = load_hpo_method('AC', history, cs, exp, raw_training_data=raw)
        path = Path('/unused/shared-space-contract-assets')
        meta = dict.fromkeys(ac.META_FEATURE_NAMES, 0.)
        manifest = {'task_type': 'classification', 'training_datasets': ['unrelated_history']}
        learner = Mock()
        learner.predict_proba.return_value = {
            'gaussian_nb': 0.9, 'decision_tree': 0.08, 'random_forest': 0.02,
        }
        priority = Mock()
        priority._data = {}
        priority.get_important_hps.return_value = ['min_samples_split']
        self.assertNotIn('gaussian_nb', cs['__choice__'].choices)
        with patch.object(optimizer, '_resolve_assets', return_value=path) as resolve, \
             patch.object(optimizer, '_load_manifest', return_value=manifest), \
             patch.object(ac, 'compute_meta_features', return_value=meta) as features, \
             patch.object(ac, 'RFMetaLearner', return_value=learner), \
             patch.object(optimizer, '_transfer_seed', return_value=None) as transfer, \
             patch.object(ac, 'PotentialPriority', return_value=priority):
            trial = optimizer.ask()
        resolve.assert_called_once_with(exp.ac_assets_path)
        features.assert_called_once()
        self.assertIs(features.call_args.args[0], raw[0])
        self.assertIs(features.call_args.args[1], raw[1])
        transfer.assert_called_once_with(path, meta, 'decision_tree', {'unrelated_history'})
        priority.get_important_hps.assert_called_once_with('', 'decision_tree')
        self.assertEqual(optimizer.predicted_algorithm, 'decision_tree')
        self.assertIs(optimizer.pruned_space, cs)
        self.assertIs(optimizer._ga.cs, cs)
        self.assertEqual(optimizer.diagnostics['target_leakage_check'], 'passed_dataset_and_family')
        mask = optimizer._ga.mutable_hps
        self.assertEqual(mask, {'decision_tree__min_samples_split'})
        self.assertTrue(mask <= {name for name in cs.keys() if name.startswith('decision_tree__')})
        self.assertEqual(optimizer.diagnostics['mutable_hps'], sorted(mask))
        self.assert_candidate(trial.config, cs)
        for individual in optimizer._ga.population:
            self.assert_candidate(individual.config, cs)
            self.assertEqual(individual.config['__choice__'], 'decision_tree')

    def test_ac_ga_preserves_space_through_variation_and_evolution(self):
        cs, _, _ = self.make_inputs()
        before = str(cs)
        seed = ac._legal_configuration(cs, {'__choice__': 'decision_tree'})
        cfg = ac.GAConfig(population_size=4, crossover_prob=0., mutation_prob=0.)
        ga = ac.GAHPO(cs, cfg, fixed_algorithm='decision_tree', baseline_config=seed,
                      mutable_hps={'decision_tree__min_samples_leaf'})
        ga.initialize_population(seed)
        for operation in (lambda: ga._crossover(seed, seed), lambda: ga._mutate(seed)):
            candidate = operation()
            self.assert_candidate(candidate, cs)
            self.assertEqual(dict(candidate), dict(seed))
        cfg.crossover_prob = cfg.mutation_prob = 1.
        with patch.object(ga, '_configuration', side_effect=ValueError('forbidden')):
            self.assert_candidate(ga._crossover(seed, seed), cs)
            self.assert_candidate(ga._mutate(seed), cs)
        for _ in range(3):
            for individual in ga.population:
                self.assert_candidate(individual.config, cs)
                individual.fitness = 1.
            for candidate in ga.evolve():
                self.assert_candidate(candidate, cs)
                self.assertEqual(candidate['__choice__'], 'decision_tree')
                for name, value in seed.items():
                    if name not in ga.mutable_hps:
                        self.assertEqual(candidate[name], value)
        self.assertEqual(str(cs), before)

    def test_ac_ga_respects_conditions_forbidden_and_fixed_baseline(self):
        cs = ConfigurationSpace(seed=17)
        choice = CategoricalHyperparameter('__choice__', ['other', 'rf'])
        mode = CategoricalHyperparameter('rf__mode', ['off', 'on'])
        depth = UniformIntegerHyperparameter('rf__depth', 1, 20, default_value=2)
        fixed = UniformIntegerHyperparameter('rf__fixed', 1, 9, default_value=3)
        cs.add_hyperparameters([choice, mode, depth, fixed])
        cs.add_condition(EqualsCondition(mode, choice, 'rf'))
        cs.add_condition(EqualsCondition(fixed, choice, 'rf'))
        cs.add_condition(EqualsCondition(depth, mode, 'on'))
        cs.add_forbidden_clause(ForbiddenAndConjunction(
            ForbiddenEqualsClause(mode, 'on'), ForbiddenEqualsClause(depth, 20),
        ))
        before = str(cs)
        seed = ac._legal_configuration(cs, {
            '__choice__': 'rf', 'rf__mode': 'off', 'rf__fixed': 7,
        })
        cfg = ac.GAConfig(population_size=6, crossover_prob=1., mutation_prob=1.)
        ga = ac.GAHPO(cs, cfg, seed=17, fixed_algorithm='rf', baseline_config=seed,
                      mutable_hps={'rf__mode'})
        active = ga._configuration({'rf__mode': 'on', 'rf__depth': 9, 'rf__fixed': 1})
        self.assert_candidate(active, cs)
        self.assertEqual(active['rf__depth'], 2)  # Immutable child uses its baseline default.
        self.assertEqual(active['rf__fixed'], 7)
        inactive = ga._configuration({'rf__mode': 'off'})
        self.assert_candidate(inactive, cs)
        self.assertNotIn('rf__depth', dict(inactive))
        other = ac._legal_configuration(cs, {'__choice__': 'other', 'rf__mode': 'on'})
        self.assert_candidate(other, cs)
        self.assertEqual(dict(other), {'__choice__': 'other'})

        ga = ac.GAHPO(cs, cfg, seed=17, fixed_algorithm='rf', baseline_config=seed,
                      mutable_hps={'rf__mode', 'rf__depth'})
        with self.assertRaises(ValueError):
            ga._configuration({'rf__mode': 'on', 'rf__depth': 20})
        inactive = ga._configuration({'rf__mode': 'off', 'rf__depth': 20})
        self.assert_candidate(inactive, cs)
        self.assertNotIn('rf__depth', dict(inactive))
        ga.initialize_population(seed)
        for _ in range(4):
            for individual in ga.population:
                candidate = individual.config
                self.assert_candidate(candidate, cs)
                self.assertEqual(candidate['__choice__'], 'rf')
                self.assertEqual(candidate['rf__fixed'], 7)
                if candidate['rf__mode'] == 'off':
                    self.assertNotIn('rf__depth', dict(candidate))
                else:
                    self.assertIn('rf__depth', dict(candidate))
                    self.assertNotEqual(candidate['rf__depth'], 20)
                individual.fitness = 1.
            ga.evolve()
        for individual in ga.population:
            self.assert_candidate(individual.config, cs)
            self.assertEqual(individual.config['rf__fixed'], 7)
        self.assertEqual(str(cs), before)

    def test_ac_regression_first_ask_rejects_before_asset_access(self):
        cs, exp, history = self.make_inputs('regression')
        optimizer = load_hpo_method(
            'AC', history, cs, exp, raw_training_data=(np.arange(4).reshape(-1, 1), np.arange(4)),
        )
        with patch.object(optimizer, '_resolve_assets') as resolve:
            with self.assertRaisesRegex(ValueError, 'classification only'):
                optimizer.ask()
        resolve.assert_not_called()
        self.assertFalse(optimizer._initialized)

    def test_runner_shares_space_with_history_optimizer_and_all_jobs(self):
        cs, _, _ = self.make_inputs()
        captured, jobs = {}, []

        def factory(method, **kwargs):
            optimizer = load_hpo_method(method, **kwargs)
            captured.update(kwargs, optimizer=optimizer)
            return optimizer

        def train(job):
            jobs.append(job)
            return RunValue(default=0.4)

        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / 'data.csv'
            pd.DataFrame({'x': np.arange(100), 'target': np.tile([0, 1], 50)}).to_csv(csv, index=False)
            exp = ExperimentConfig(
                csv_path=str(csv), hpo_method='RS', metric='accuracy', max_iterations=2,
            )
            with patch.object(runner, 'build_search_space', return_value=cs), \
                 patch.object(runner, 'load_hpo_method', side_effect=factory), \
                 patch.object(runner, 'train_model', side_effect=train):
                runner.run_experiment(exp, tmp)
        self.assertIs(captured['cs'], cs)
        self.assertIs(captured['history'].cs, cs)
        self.assertIs(captured['optimizer'].cs, cs)
        self.assertIs(captured['optimizer'].history, captured['history'])
        self.assertIs(captured['optimizer'].exp_config, captured['exp_config'])
        self.assertEqual(captured['exp_config'].task_type, 'classification')
        self.assertEqual(captured['history'].count, 2)
        self.assertEqual(len(jobs), 3)  # Two validation trials and the final refit.
        for job in jobs:
            self.assertIs(job.cs, cs)
            self.assertEqual(job.task_type, 'classification')
            self.assert_candidate(job.config, cs)
        self.assertEqual(jobs[-1].X_train.shape[0], 80)


if __name__ == '__main__':
    unittest.main()
