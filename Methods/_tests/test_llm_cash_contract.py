"""CQ history contracts using temporary SQLite only; no training or LLM calls."""
import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
from baselines.hpo import llm_cash as cash


class SharedSpaceTests(unittest.TestCase):
    @staticmethod
    def space():
        from ConfigSpace import (ConfigurationSpace, CategoricalHyperparameter,
                                 UniformIntegerHyperparameter, Constant)
        from ConfigSpace.conditions import EqualsCondition, AndConjunction, OrConjunction
        from ConfigSpace.forbidden import ForbiddenEqualsClause, ForbiddenInClause

        cs = ConfigurationSpace(seed=42)
        choice = CategoricalHyperparameter('__choice__', ['toy'])
        mode = CategoricalHyperparameter('toy__mode', ['off', 'on'])
        gate = CategoricalHyperparameter('toy__gate', ['off', 'on'])
        child = CategoricalHyperparameter('toy__child', ['off', 'on'])
        leaf = UniformIntegerHyperparameter('toy__leaf', 1, 7, default_value=3)
        either = UniformIntegerHyperparameter('toy__either', 1, 7, default_value=3)
        n = UniformIntegerHyperparameter('toy__n', 1, 7, default_value=3)
        fixed = Constant('toy__fixed', 'keep')
        cs.add_hyperparameters([choice, mode, gate, child, leaf, either, n, fixed])
        cs.add_conditions([
            AndConjunction(EqualsCondition(child, mode, 'on'),
                           EqualsCondition(child, choice, 'toy')),
            EqualsCondition(leaf, child, 'on'),
            OrConjunction(EqualsCondition(either, mode, 'on'),
                          EqualsCondition(either, gate, 'on')),
        ])
        cs.add_forbidden_clauses([ForbiddenEqualsClause(n, 7),
                                  ForbiddenInClause(n, [5, 6])])
        return cs

    def test_prompt_and_columns_use_supplied_space(self):
        import pandas as pd
        cs = self.space()
        before = str(cs)
        exp = SimpleNamespace(dataset='target', random_state=42,
                              task_type='classification', metric='accuracy')
        with patch.object(cash, 'get_model_subspace',
                          side_effect=AssertionError('canonical space rebuilt')):
            opt = cash.LLMCASH(
                history=None, cs=cs, exp_config=exp, mode=cash.MODE_ZERO_SHOT,
                raw_training_data=(pd.DataFrame({'x': range(12)}), pd.Series([0, 1] * 6)),
                save_prompt=False,
            )
        columns = opt._skeleton['models']['toy']['columns']
        self.assertEqual(set(columns), {'mode', 'gate', 'child', 'leaf', 'either', 'n'})
        _, prompt = opt.prompt_text()
        self.assertIn('n(int,1-7)', prompt)
        self.assertIn('fixed(fixed=keep)', prompt)
        self.assertIn('toy: ' + json.dumps(columns), prompt)
        self.assertIn('&&', prompt)
        self.assertIn('||', prompt)
        self.assertIn('Forbidden', prompt)
        self.assertEqual(str(cs), before)

    def test_compound_conditions_and_cascading_activation(self):
        cs = self.space()
        for params, active in [
            ({'mode': 'on', 'child': 'on', 'leaf': 4}, {'child', 'leaf', 'either'}),
            ({'mode': 'on', 'child': 'off'}, {'child', 'either'}),
            ({'mode': 'off', 'gate': 'on'}, {'either'}),
            ({'mode': 'off', 'gate': 'off'}, set()),
        ]:
            with self.subTest(params=params):
                config, status, reasons = cash.build_configuration(
                    cs, 'toy', list(params), list(params.values()))
                self.assertIsNotNone(config, reasons)
                cs.check_configuration(config)
                self.assertEqual(status, 'ok', reasons)
                self.assertEqual({name for name in ('child', 'leaf', 'either')
                                  if 'toy__' + name in dict(config)}, active)
                self.assertEqual(len(config.get_array()), len(cs))
                for name, value in params.items():
                    self.assertEqual(config['toy__' + name], value)

    def test_discarded_inactive_values_are_audited(self):
        cs = self.space()
        config, status, reasons = cash.build_configuration(
            cs, 'toy', ['mode', 'child', 'leaf'], ['off', 'on', 4])
        self.assertIsNotNone(config, reasons)
        cs.check_configuration(config)
        self.assertNotIn('toy__child', dict(config))
        self.assertNotIn('toy__leaf', dict(config))
        self.assertEqual(status, 'partial')
        for name in ('toy__child', 'toy__leaf'):
            self.assertTrue(any(name in reason for reason in reasons))

    def test_single_and_membership_forbidden_are_repaired(self):
        cs = self.space()
        for value in (5, 6, 7):
            with self.subTest(value=value):
                config, status, reasons = cash.build_configuration(cs, 'toy', ['n'], [value])
                self.assertIsNotNone(config, reasons)
                cs.check_configuration(config)
                self.assertEqual(config['toy__n'], 3)
                self.assertEqual(status, 'partial')
                self.assertTrue(reasons)

    def test_nonfinite_integer_recommendations_are_audited(self):
        cs = self.space()
        for value in (float('inf'), -float('inf'), float('nan'), '1e9999'):
            with self.subTest(value=value):
                config, status, reasons = cash.build_configuration(cs, 'toy', ['n'], [value])
                self.assertIsNotNone(config, reasons)
                cs.check_configuration(config)
                self.assertEqual(status, 'partial')

    def test_canonical_legal_round_trips(self):
        from baselines.core.search_space import build_search_space
        for task in ('classification', 'regression'):
            cs = build_search_space(task_type=task, seed=42)
            before = str(cs)
            for model in cs['__choice__'].choices:
                local = cash.get_model_subspace(model, task)
                local.seed(42)
                for source in [local.get_default_configuration(), *local.sample_configuration(3)]:
                    with self.subTest(task=task, model=model, source=dict(source)):
                        supplied = {name: value for name, value in dict(source).items()
                                    if cash.is_tunable(local[name])}
                        config, status, reasons = cash.build_configuration(
                            cs, model, list(supplied), list(supplied.values()))
                        self.assertIsNotNone(config, reasons)
                        cs.check_configuration(config)
                        self.assertEqual(status, 'ok', reasons)
                        self.assertEqual(len(config.get_array()), len(cs))
                        self.assertEqual(dict(config), {'__choice__': model, **{
                            model + '__' + name: value for name, value in dict(source).items()}})
            self.assertEqual(str(cs), before)


class CQHistoryTests(unittest.TestCase):
    def task(self, name='history', quality=0):
        return cash.TaskRecord(name, 'classification', {
            'dataset': {'name': name, 'prediction_type': 'classification', 'num_instances': 20}
        }, [cash.ConfigRecord('toy', {'n': 3}, quality)])

    def optimizer(self, records, mode=cash.MODE_META_INFORMED, **kwargs):
        # Exercise history preparation without metadata extraction or model construction.
        opt = object.__new__(cash.LLMCASH)
        opt.mode = mode
        opt.exp_config = SimpleNamespace(dataset='target_42', random_state=42)
        opt._task_type = 'classification'
        opt._task_meta = self.task('target').metadata
        opt.history_pool = cash.HistoryPool(records)
        opt.retrieval_k = 2
        opt.context_random_n = 10
        opt.retrieval_strategy = cash.RETRIEVAL_ALL
        for key, value in kwargs.items():
            setattr(opt, key, value)
        return opt

    def test_optimizer_dispatches_local_and_catalog_history(self):
        pool = cash.HistoryPool([self.task()])
        catalog = {'history': {'source': 'fixture'}}
        adapter = lambda raw: None
        for local in (True, False):
            with self.subTest(local=local):
                opt = self.optimizer(
                    [], history_pool=None, history_kb_path='history.db',
                    history_dataset_dir='datasets' if local else None,
                    history_dataset_catalog=catalog,
                    history_configuration_adapter=adapter,
                    history_excluded_task_ids=('excluded_1',),
                    history_max_records=123,
                )
                with patch.object(cash, 'build_local_history_pool', return_value=pool) as local_loader, \
                        patch.object(cash, 'build_history_pool_from_kb', return_value=pool) as catalog_loader:
                    records = opt._prepare_meta_tasks()
                selected, unused = ((local_loader, catalog_loader) if local
                                    else (catalog_loader, local_loader))
                selected.assert_called_once()
                unused.assert_not_called()
                args, kwargs = selected.call_args
                self.assertEqual(args, ('history.db', 'datasets') if local else ('history.db',))
                self.assertEqual(kwargs['task_type'], 'classification')
                self.assertEqual(kwargs['excluded_task_ids'], ['excluded_1', 'target_42'])
                self.assertEqual(kwargs['max_records'], 123)
                self.assertEqual(kwargs['max_tasks'], 2 if local else 10)
                self.assertEqual(kwargs['max_configs_per_task'], opt.history_max_configs_per_task)
                if not local:
                    self.assertIs(kwargs['dataset_catalog'], catalog)
                    self.assertIs(kwargs['configuration_adapter'], adapter)
                self.assertEqual(records, [self.task().to_prompt_record()])

    def test_quality_contract(self):
        for quality in (0, 0.2, 2):
            self.assertEqual(self.task(quality=quality).configs[0].to_prompt_dict(), {
                'model': 'toy', 'hyperparameters': {'n': 3}, 'config_quality': quality
            })
        for quality in (None, True, False, -1, float('nan'), float('inf')):
            with self.subTest(quality=quality), self.assertRaises(cash.HistoryPoolError):
                self.task(quality=quality).to_prompt_record()

    def test_provenance_is_nested_and_survives_prompt_round_trip(self):
        task = self.task()
        config = task.configs[0]
        config.provenance = {
            'record_id': 'source_1', 'model': 'not_authoritative', 'config_quality': 99,
            'omitted_preprocessing': {'imputation': 'mean'},
        }
        prompt = config.to_prompt_dict()
        self.assertEqual(prompt['model'], 'toy')
        self.assertEqual(prompt['config_quality'], 0)
        self.assertEqual(prompt['hyperparameters'], {'n': 3})
        self.assertEqual(prompt['provenance'], config.provenance)
        self.assertIsNot(prompt['provenance'], config.provenance)
        restored = cash.HistoryPool.from_records([task.to_prompt_record()])
        self.assertEqual(restored.records[0].configs[0].to_prompt_dict(), prompt)

    def test_historical_modes_disclose_original_pipeline_cq(self):
        for mode in (cash.MODE_META_INFORMED, cash.MODE_CONTEXT_RANDOM):
            with self.subTest(mode=mode):
                prompt = cash.get_system_prompt(mode, 10)
                self.assertIn('original historical configuration and pipeline', prompt)
                self.assertIn('not remeasured after adaptation or omission', prompt)
                self.assertIn('not tunable parameters', prompt)
                self.assertIn('source parameters may differ from the recommendation space', prompt)

    def test_json_parser_requires_cq_not_legacy_loss(self):
        raw = {'metadata': self.task().metadata,
               'configs': [{'model': 'toy', 'hyperparameters': {'n': 3}, 'config_quality': 0}]}
        parsed = cash.HistoryPool.from_records([raw])
        self.assertEqual(parsed.records[0].configs[0].config_quality, 0)
        for config in ({'model': 'toy', 'loss': 0.1},
                       {'model': 'toy', 'config_quality': True},
                       {'model': 'toy', 'config_quality': float('nan')}):
            with self.subTest(config=config), self.assertRaises(cash.HistoryPoolError):
                cash.HistoryPool.from_records([{**raw, 'configs': [config]}])

    def test_empty_pool_and_zero_shot(self):
        with self.assertRaises(cash.HistoryPoolError):
            self.optimizer([])._prepare_meta_tasks()
        with patch.object(cash.sqlite3, 'connect', side_effect=AssertionError('database access')):
            self.assertIsNone(self.optimizer([], cash.MODE_ZERO_SHOT)._prepare_meta_tasks())

    def test_isolation_bounds_and_reproducibility(self):
        records = [self.task(n) for n in ('target_99', 'a', 'b', 'c')]
        for mode in (cash.MODE_META_INFORMED, cash.MODE_CONTEXT_RANDOM):
            first = self.optimizer(records, mode)
            second = self.optimizer(records, mode)
            result = first._prepare_meta_tasks()
            self.assertEqual(result, second._prepare_meta_tasks())
            self.assertLessEqual(len(result), 2)
            self.assertNotIn('target_99', json.dumps(result))
            self.assertNotIn('loss', json.dumps(result))
            self.assertNotIn('percentile', json.dumps(result))
            self.assertEqual(len(first.history_injected_sources), 2)
        with self.assertRaises(cash.HistoryPoolError):
            self.optimizer(records, history_max_chars=1)._prepare_meta_tasks()

    def test_per_task_top_ten_without_mutating_explicit_pool(self):
        records = [self.task(name) for name in ('alpha', 'beta')]
        for record in records:
            record.configs = [cash.ConfigRecord('toy', {'n': i}, i)
                              for i in range(12)]
            record.configs.append(cash.ConfigRecord(
                'toy', {'n': 0}, 20, provenance={'record_id': 'best_duplicate'}))
        before = [record.to_prompt_record() for record in records]
        opt = self.optimizer(records)
        result = opt._prepare_meta_tasks()
        self.assertEqual([len(task['configs']) for task in result], [10, 10])
        for task in result:
            self.assertEqual([c['config_quality'] for c in task['configs']],
                             [20] + list(range(11, 2, -1)))
            self.assertEqual(task['configs'][0]['hyperparameters'], {'n': 0})
        self.assertEqual([record.to_prompt_record() for record in records], before)
        self.assertEqual(len(opt.history_injected_sources), 20)
        self.assertEqual(opt.history_injected_sources[0]['record_id'], 'best_duplicate')

    def test_stable_ties_and_short_support_without_padding(self):
        record = self.task('alpha')
        record.configs = [cash.ConfigRecord('toy', {'n': n}, quality)
                          for n, quality in ((3, 0), (2, 2), (1, 2), (2, 2))]
        opt = self.optimizer([record])
        result = opt._prepare_meta_tasks()
        self.assertEqual([c['hyperparameters']['n'] for c in result[0]['configs']],
                         [2, 1, 3])
        self.assertEqual(len(opt.history_injected_sources), 3)
        self.assertIn("'alpha': 3", opt._pool_note)

    def test_history_budget_failure_preserves_audit_and_selected_support(self):
        record = self.task('alpha')
        record.configs = [cash.ConfigRecord(
            'toy', {'n': i}, i, provenance={'record_id': str(i), 'source': 'fixture'})
            for i in range(10)]
        opt = self.optimizer([record])
        selected = opt._prepare_meta_tasks()
        self.assertEqual(selected[0]['configs'][0]['provenance']['record_id'], '9')
        exact_size = len(json.dumps(selected, ensure_ascii=False))
        opt.history_max_chars = exact_size
        self.assertEqual(opt._prepare_meta_tasks(), selected)
        previous_sources = opt.history_injected_sources
        opt.history_max_chars = exact_size - 1
        with self.assertRaisesRegex(cash.HistoryPoolError, '不会截断'):
            opt._prepare_meta_tasks()
        self.assertIs(opt.history_injected_sources, previous_sources)
        self.assertEqual(len(previous_sources), 10)

    def test_duplicate_tasks_and_authoritative_audit_fields(self):
        with self.assertRaises(cash.HistoryPoolError):
            self.optimizer([self.task('a'), self.task('a')])._prepare_meta_tasks()
        record = self.task('a')
        record.configs[0].provenance = {'task_id': 'incorrect', 'config_quality': 99}
        opt = self.optimizer([record])
        opt._prepare_meta_tasks()
        self.assertEqual(opt.history_injected_sources[0]['task_id'], 'a')
        self.assertEqual(opt.history_injected_sources[0]['config_quality'], 0)

    def test_factory_forwards_history_options(self):
        from baselines.hpo import load_hpo_method
        pool = cash.HistoryPool([self.task()])
        raw_training_data = (object(), object())
        options = {'history_pool': pool, 'mode': cash.MODE_META_INFORMED}
        with patch.object(cash, 'LLMCASH') as constructor:
            load_hpo_method('LLMCASH', None, None, None,
                            raw_training_data=raw_training_data,
                            llm_cash_options=options)
        self.assertIs(constructor.call_args.kwargs['history_pool'], pool)
        self.assertEqual(constructor.call_args.kwargs['mode'], cash.MODE_META_INFORMED)
        self.assertIs(constructor.call_args.kwargs['raw_training_data'], raw_training_data)
        with self.assertRaises(ValueError):
            load_hpo_method('RS', None, None, None, llm_cash_options=options)
        with self.assertRaises(ValueError):
            load_hpo_method('LLMCASH', None, None, None,
                            raw_training_data=raw_training_data,
                            llm_cash_options={**options, 'raw_training_data': raw_training_data})

    def test_target_metadata_uses_only_raw_training_partition(self):
        import pandas as pd
        from ConfigSpace import ConfigurationSpace, CategoricalHyperparameter
        cs = ConfigurationSpace(seed=42)
        cs.add_hyperparameter(CategoricalHyperparameter('__choice__', ['decision_tree']))
        # More than ten unique values exercises the numeric-column branch.
        train_x = pd.DataFrame({'x': [float(i) for i in range(12)], 'cat': ['a', 'b'] * 6})
        train_y = pd.Series([0, 1] * 6, name='target')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'target.csv'
            full = pd.concat([
                train_x.assign(target=train_y),
                pd.DataFrame({'x': [4.0, 5.0], 'cat': ['a', 'b'], 'target': [0, 1]}),
            ], ignore_index=True)
            full.to_csv(path, index=False)
            exp = SimpleNamespace(
                csv_path=str(path), dataset='target_42', random_state=42,
                task_type='classification', metric='accuracy',
            )
            options = dict(
                history=None, cs=cs, exp_config=exp, mode=cash.MODE_META_INFORMED,
                history_pool=cash.HistoryPool([self.task('source_history')]),
                raw_training_data=(train_x, train_y), save_prompt=False,
            )
            with patch.object(cash, 'describe_search_space', return_value='toy search space'), \
                 patch.object(cash.pd, 'read_csv', side_effect=AssertionError('target CSV read')), \
                 patch.object(cash, 'compute_task_metadata', side_effect=AssertionError('full CSV metadata')):
                first = cash.LLMCASH(**options)
                # Keep the split fixed; change validation/test features and labels only.
                full.loc[12:, 'x'] = [10000.0, -10000.0]
                full.loc[12:, 'cat'] = ['validation-only', 'test-only']
                full.loc[12:, 'target'] = [999, 888]
                full.to_csv(path, index=False)
                second = cash.LLMCASH(**options)
                path.unlink()
                missing_csv = cash.LLMCASH(**options)
                changed_x = train_x.copy()
                changed_x.loc[0, 'x'] = 100.0
                changed = cash.LLMCASH(**{**options, 'raw_training_data': (changed_x, train_y)})
                changed_y = train_y.copy()
                changed_y.iloc[0] = 2
                changed_target = cash.LLMCASH(**{**options, 'raw_training_data': (train_x, changed_y)})
            self.assertEqual(first._task_meta, second._task_meta)
            self.assertEqual(first.prompt_text(), second.prompt_text())
            self.assertEqual(first.prompt_text(), missing_csv.prompt_text())
            self.assertEqual(first._task_meta['dataset']['n_train'], 12)
            self.assertEqual(first._task_meta['dataset']['total_samples'], 12)
            self.assertEqual(first._task_meta['dataset']['features']['numerical_range_avg'], 11.0)
            self.assertEqual(first._task_meta['dataset']['target_distribution']['n_classes'], 2)
            self.assertNotIn('n_test', first._task_meta['dataset'])
            self.assertNotIn('train_test_ratio', first._task_meta['dataset'])
            self.assertNotEqual(changed._task_meta, first._task_meta)
            self.assertNotEqual(changed.prompt_text(), first.prompt_text())
            self.assertNotEqual(changed_target._task_meta, first._task_meta)
            self.assertNotEqual(changed_target.prompt_text(), first.prompt_text())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_training_metadata_regression_uses_train_rows(self):
        import pandas as pd
        exp = SimpleNamespace(dataset='regression', task_type='regression', metric='mse')
        metadata = cash.compute_task_metadata_from_training_data(
            exp,
            (pd.DataFrame({'x': [1.0, 3.0]}), pd.Series([2.0, 4.0])),
        )
        self.assertEqual(metadata['dataset']['n_train'], 2)
        self.assertEqual(metadata['dataset']['target_values']['target_min'], 2.0)
        self.assertEqual(metadata['dataset']['target_values']['target_max'], 4.0)

    def test_constructor_prompt_and_tell_preserve_online_loss(self):
        from ConfigSpace import ConfigurationSpace, CategoricalHyperparameter
        cs = ConfigurationSpace(seed=42)
        cs.add_hyperparameter(CategoricalHyperparameter('__choice__', ['decision_tree']))
        record = self.task('source_history', quality=0.5)
        record.configs[0].model = 'decision_tree'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'target.csv'
            path.write_text('x,y\n1,0\n2,1\n')
            exp = SimpleNamespace(csv_path=str(path), dataset='target_42', random_state=42)
            with patch.object(cash, 'compute_task_metadata', return_value=self.task('target').metadata):
                with patch.object(cash, 'describe_search_space', return_value='toy search space'):
                    opt = cash.LLMCASH(history=None, cs=cs, exp_config=exp,
                                       mode=cash.MODE_META_INFORMED,
                                       history_pool=cash.HistoryPool([record]), save_prompt=False)
            self.assertEqual(opt.retrieval_k, cash.DEFAULT_RETRIEVAL_K)
            before = opt.prompt_text()
            self.assertIn('Higher CQ is better', before[0])
            self.assertIn('source_history', before[1])
            self.assertIn('"config_quality": 0.5', before[1])
            self.assertNotIn('best performing', before[1])
            self.assertNotIn('"loss"', json.dumps(opt._meta_tasks))
            value = cash.TrialValue(cost=0.125, time=0.1, status='SUCCESS')
            opt.tell(cash.TrialInfo(config=cs.get_default_configuration(), seed=42), value)
            self.assertEqual(value.cost, 0.125)
            self.assertEqual(before, opt.prompt_text())
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_sqlite_admission_limits_and_adapter_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'history.db'
            catalog = {name: {
                'task_type': 'classification', 'metadata': self.task(name).metadata,
                'source': 'fixture', 'metric_name': 'accuracy', 'protocol': 'synthetic fixture',
            } for name in ('target_99', 'a', 'b')}
            rows = [
                ('target_99', 'fixture', 'accuracy'),
                ('unknown', 'fixture', 'accuracy'),
                ('a', 'other', 'accuracy'),
                ('a', 'fixture', 'f1'),
                ('a', 'fixture', 'accuracy'),
                ('a', 'fixture', 'accuracy'),
                ('b', 'fixture', 'accuracy'),
            ]
            with sqlite3.connect(path) as connection:
                connection.execute('CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)')
                for index, (name, source, metric) in enumerate(rows):
                    raw = {
                        'Dataset_Meta_Info': {'Name': name}, 'Source': source,
                        'Performance_Outcomes': {'Config_Quality': 0, 'Original_Metric': metric},
                        'Algorithm_Configuration': {'Algorithm': 'toy', 'Hyperparameters': {'n': 3}},
                    }
                    connection.execute('INSERT INTO kv_store VALUES (?, ?)', (str(index), json.dumps(raw)))
            connection.close()
            options = dict(
                task_type='classification', excluded_task_ids=['target_42'],
                dataset_catalog=catalog,
                configuration_adapter=lambda raw: cash.ConfigRecord('toy', {'n': 3}),
            )
            pool = cash.build_history_pool_from_kb(
                str(path), **options, max_tasks=1, max_configs_per_task=1,
            )
            self.assertEqual([task.task_id for task in pool.records], ['a'])
            for reason, count in {
                'scanned': 7, 'excluded_task': 1, 'missing_catalog_or_task_type': 1,
                'unsupported_source_metric_protocol': 2, 'accepted': 1,
                'duplicate_configuration': 1, 'config_limit': 0, 'task_limit': 1,
            }.items():
                self.assertEqual(pool.diagnostics[reason], count, reason)
            bounded = cash.build_history_pool_from_kb(str(path), **options, max_records=4)
            self.assertEqual(bounded.records, [])
            self.assertEqual(bounded.diagnostics['scanned'], 4)
            self.assertTrue(bounded.diagnostics['scan_limit_reached'])
            refused = cash.build_history_pool_from_kb(str(path), **{
                **options, 'configuration_adapter': lambda raw: None,
            })
            self.assertEqual(refused.records, [])
            self.assertEqual(refused.diagnostics['unverified_configuration'], 3)
            adapter = unittest.mock.Mock(side_effect=RuntimeError('adapter bug'))
            with self.assertRaisesRegex(RuntimeError, 'adapter bug'):
                cash.build_history_pool_from_kb(str(path), **{
                    **options, 'configuration_adapter': adapter,
                })

    def test_both_sqlite_loaders_select_late_top_ten_and_best_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'history.db'
            (root / 'history.csv').write_text('x,Class\n1,0\n2,1\n3,0\n4,1\n')
            entries = [(i / 20, i) for i in range(12)] + [(0.0, 20)]
            with sqlite3.connect(path) as connection:
                connection.execute('CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)')
                for index, (param, quality) in enumerate(entries):
                    raw = {
                        'Dataset_Meta_Info': {'Name': 'history'}, 'Source': 'fixture',
                        'Performance_Outcomes': {
                            'Config_Quality': quality, 'Original_Metric': 'accuracy'},
                        'Algorithm_Configuration': {
                            'Algorithm': 'qda', 'Hyperparameters': {'reg_param': param}},
                    }
                    connection.execute('INSERT INTO kv_store VALUES (?, ?)',
                                       (f'{index:03d}', json.dumps(raw)))
            connection.close()
            before = hashlib.sha256(path.read_bytes()).digest()
            catalog = {'history': {
                'task_type': 'classification', 'metadata': self.task().metadata,
                'source': 'fixture', 'metric_name': 'accuracy', 'protocol': 'synthetic fixture',
            }}
            options = dict(task_type='classification', excluded_task_ids=[])
            for loader in ('local', 'catalog'):
                with self.subTest(loader=loader):
                    connect = cash.sqlite3.connect
                    with patch.object(cash.sqlite3, 'connect', wraps=connect) as spy:
                        if loader == 'local':
                            pool = cash.build_local_history_pool(str(path), str(root), **options)
                        else:
                            pool = cash.build_history_pool_from_kb(
                                str(path), **options, dataset_catalog=catalog,
                                configuration_adapter=lambda raw: cash.ConfigRecord(
                                    'qda', raw['Algorithm_Configuration']['Hyperparameters']),
                            )
                        self.assertTrue(spy.call_args.args[0].endswith('?mode=ro'))
                        self.assertTrue(spy.call_args.kwargs['uri'])
                    configs = pool.records[0].configs
                    self.assertEqual([c.config_quality for c in configs],
                                     [20] + list(range(11, 2, -1)))
                    self.assertEqual(configs[0].hyperparameters, {'reg_param': 0.0})
                    self.assertEqual(configs[0].provenance['record_id'], '012')
                    self.assertEqual(pool.diagnostics['scanned'], 13)
                    self.assertEqual(pool.diagnostics['duplicate_configuration'], 1)
                    self.assertEqual(pool.diagnostics['config_limit'], 2)
                    self.assertEqual(pool.diagnostics['accepted'], 10)
                    self.assertEqual(before, hashlib.sha256(path.read_bytes()).digest())

    def test_sqlite_read_only_cq_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'history.db'
            connection = sqlite3.connect(path)
            connection.execute('CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT)')
            for index, quality in enumerate((0, 0.5, None, True, -1)):
                raw = {'Dataset_Meta_Info': {'Name': 'history'}, 'Source': 'fixture',
                       'Performance_Outcomes': {'Config_Quality': quality, 'Original_Metric': 'accuracy'},
                       'Algorithm_Configuration': {'Algorithm': 'toy', 'Hyperparameters': {'n': 3}}}
                connection.execute('INSERT INTO kv_store VALUES (?, ?)', (str(index), json.dumps(raw)))
            connection.commit()
            connection.close()
            before = hashlib.sha256(path.read_bytes()).digest()
            catalog = {'history': {'task_type': 'classification', 'metadata': self.task().metadata,
                                   'source': 'fixture', 'metric_name': 'accuracy', 'protocol': 'synthetic fixture'}}
            connect = cash.sqlite3.connect
            with patch.object(cash.sqlite3, 'connect', wraps=connect) as spy:
                pool = cash.build_history_pool_from_kb(
                    str(path), task_type='classification', excluded_task_ids=[], dataset_catalog=catalog,
                    configuration_adapter=lambda raw: cash.ConfigRecord(
                        'toy', {'n': 3}, 99, provenance={
                            'record_id': 'wrong', 'source': 'wrong',
                            'metric_name': 'wrong', 'protocol': 'wrong',
                            'adaptation': 'fixture mapping',
                        }))
                self.assertTrue(spy.call_args.args[0].endswith('?mode=ro'))
                self.assertTrue(spy.call_args.kwargs['uri'])
            tasks = pool.tasks_for('classification')
            self.assertEqual(len(tasks), 1)
            self.assertEqual([c.config_quality for c in tasks[0].configs], [0.5])
            self.assertEqual(tasks[0].configs[0].to_prompt_dict()['provenance'], {
                'record_id': '1', 'source': 'fixture', 'metric_name': 'accuracy',
                'protocol': 'synthetic fixture', 'adaptation': 'fixture mapping',
            })
            self.assertEqual(pool.diagnostics['duplicate_configuration'], 1)
            self.assertEqual(pool.diagnostics['invalid_cq'], 3)
            self.assertEqual(before, hashlib.sha256(path.read_bytes()).digest())


class LocalKnowledgeTests(unittest.TestCase):
    def test_fresh_metadata_no_catalog_and_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / 'history.db'
            csv = root / 'history.csv'
            csv.write_text('x,Class\n1,0\n2,1\n3,0\n4,1\n')
            with sqlite3.connect(db) as conn:
                conn.execute('CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)')
                for i, name in enumerate(('target_99', 'missing', 'history', 'history')):
                    record = {
                        'Dataset_Meta_Info': {'Name': name, 'Meta_Features': {'total_samples': 999}},
                        'Algorithm_Configuration': {'Algorithm': 'qda', 'Hyperparameters': {
                            'reg_param': i / 10, 'imputation': 'mean', 'rescaling_strategy': 'standard'}},
                        'Performance_Outcomes': {'Config_Quality': 0 if i == 2 else 0.5},
                    }
                    conn.execute('INSERT INTO kv_store VALUES (?, ?)', (str(i), json.dumps(record)))
            before = hashlib.sha256(db.read_bytes()).digest()
            options = dict(task_type='classification', excluded_task_ids=['target_42'], max_tasks=1)
            with patch.object(cash, 'compute_task_metadata', wraps=cash.compute_task_metadata) as extract:
                pool = cash.build_local_history_pool(str(db), str(root), **options)
                self.assertEqual(extract.call_count, 1)
            self.assertEqual(len(pool.records), 1)
            task = pool.records[0]
            self.assertEqual(task.metadata['dataset']['total_samples'], 4)
            self.assertNotIn('n_train', task.metadata['dataset'])
            self.assertEqual(len(task.configs), 2)
            self.assertEqual([c.config_quality for c in task.configs], [0.5, 0])
            self.assertEqual(task.configs[0].hyperparameters, {'reg_param': 0.3})
            self.assertEqual(task.configs[1].hyperparameters, {'reg_param': 0.2})
            for config in task.configs:
                self.assertEqual(config.to_prompt_dict()['provenance']['omitted_preprocessing'], {
                    'imputation': 'mean', 'rescaling_strategy': 'standard',
                })
            self.assertEqual(pool.diagnostics['missing_raw_dataset'], 1)
            csv.write_text('x,Class\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n')
            refreshed = cash.build_local_history_pool(str(db), str(root), **options)
            self.assertEqual(refreshed.records[0].metadata['dataset']['total_samples'], 6)
            self.assertEqual(before, hashlib.sha256(db.read_bytes()).digest())

    def test_local_history_preserves_unmapped_source_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / 'history.db'
            (root / 'history.csv').write_text('x,Class\n1,0\n2,1\n3,0\n4,1\n')
            source_params = {'source_only_parameter': 123, 'reg_param': 2.0}
            raw = {
                'Dataset_Meta_Info': {'Name': 'history'}, 'Source': 'fixture',
                'Algorithm_Configuration': {'Algorithm': 'qda', 'Hyperparameters': source_params},
                'Performance_Outcomes': {'Config_Quality': 0, 'Original_Metric': 'accuracy'},
            }
            with sqlite3.connect(db) as conn:
                conn.execute('CREATE TABLE kv_store(key TEXT PRIMARY KEY, value TEXT)')
                conn.execute('INSERT INTO kv_store VALUES (?, ?)', ('source', json.dumps(raw)))
            with patch.object(cash, 'build_history_pool_from_kb',
                              side_effect=AssertionError('catalog loader called')):
                pool = cash.build_local_history_pool(
                    str(db), str(root), task_type='classification', excluded_task_ids=[])
            config = pool.records[0].configs[0].to_prompt_dict()
            self.assertEqual(config['hyperparameters'], source_params)
            self.assertEqual(config['config_quality'], 0)
            self.assertNotIn('omitted_preprocessing', config['provenance'])

    def test_unknown_parameter_is_rejected_without_configspace_membership_crash(self):
        from ConfigSpace import ConfigurationSpace, CategoricalHyperparameter
        cs = ConfigurationSpace(seed=42)
        cs.add_hyperparameter(CategoricalHyperparameter('__choice__', ['decision_tree']))
        config, status, rejected = cash.build_configuration(
            cs, 'decision_tree', ['unknown_parameter'], [3]
        )
        self.assertIsNotNone(config)
        self.assertEqual(status, 'partial')
        self.assertTrue(any('unknown_parameter' in item for item in rejected))


class GenerationBatchTests(unittest.TestCase):
    def optimizer(self, strict=True):
        from ConfigSpace import ConfigurationSpace
        opt = object.__new__(cash.LLMCASH)
        opt._stats = {'n_query': 0, 'duplicate_skipped': 0,
                      'random_refill_exhausted': 0}
        opt._queue = []
        opt._seen_configs = set()
        opt.cs = ConfigurationSpace(seed=42)
        opt.n_configs_per_query = 10
        opt.require_llm_candidates = strict
        return opt

    def response(self, count):
        return {'models': {'toy': {'columns': ['n'], 'values': [[i] for i in range(count)]}}}

    def test_strict_short_batches_preserve_queue_without_sampling(self):
        responses = [None, self.response(0), self.response(9), self.response(10)]
        for response, usable in zip(responses, (0, 0, 9, 9)):
            with self.subTest(response=response):
                opt = self.optimizer()
                existing = (object(), 'llm', {'status': 'ok'})
                opt._queue.append(existing)
                queue = opt._queue
                builds = [(object(), {'status': 'ok'}) for _ in range(usable)]
                if response is not None and len(response['models']['toy']['values']) > usable:
                    builds.insert(0, None)
                with patch.object(cash.LLMCASH, '_query_llm', return_value=response), \
                     patch.object(cash.LLMCASH, '_build_one', side_effect=builds), \
                     patch.object(opt.cs, 'sample_configuration') as sample:
                    with self.assertRaisesRegex(RuntimeError, f'{usable}/10.*整批拒绝'):
                        opt._refill_queue()
                    sample.assert_not_called()
                self.assertIs(opt._queue, queue)
                self.assertEqual(opt._queue, [existing])
                self.assertEqual(opt._stats['n_query'], 1)

    def test_strict_full_batch_accepts_only_quota_without_sampling(self):
        for count in (10, 12):
            with self.subTest(count=count):
                opt = self.optimizer()
                builds = [(object(), {'status': 'ok'}) for _ in range(10)]
                with patch.object(cash.LLMCASH, '_query_llm', return_value=self.response(count)), \
                     patch.object(cash.LLMCASH, '_build_one', side_effect=builds) as build, \
                     patch.object(opt.cs, 'sample_configuration') as sample:
                    opt._refill_queue()
                    self.assertEqual(build.call_count, 10)
                    sample.assert_not_called()
                self.assertEqual(opt._queue, [(cfg, 'llm', meta) for cfg, meta in builds])

    def test_rejected_candidate_does_not_consume_quota(self):
        opt = self.optimizer()
        builds = [(object(), {'status': 'ok'}) for _ in range(10)]
        with patch.object(cash.LLMCASH, '_query_llm', return_value=self.response(11)), \
             patch.object(cash.LLMCASH, '_build_one', side_effect=[None] + builds) as build, \
             patch.object(opt.cs, 'sample_configuration') as sample:
            opt._refill_queue()
            self.assertEqual(build.call_count, 11)
            sample.assert_not_called()
        self.assertEqual(opt._queue, [(cfg, 'llm', meta) for cfg, meta in builds])

    def test_non_strict_padding_is_labeled_random(self):
        for count in (0, 3):
            with self.subTest(count=count):
                opt = self.optimizer(strict=False)
                builds = [(object(), {'status': 'ok'}) for _ in range(count)]
                parsed = self.response(count) if count else None
                random_configs = [object() for _ in range(10 - count)]
                with patch.object(cash.LLMCASH, '_query_llm', return_value=parsed), \
                     patch.object(cash.LLMCASH, '_build_one', side_effect=builds), \
                     patch.object(opt.cs, 'sample_configuration',
                                  side_effect=random_configs) as sample:
                    opt._refill_queue()
                    self.assertEqual(sample.call_count, 10 - count)
                self.assertEqual(len(opt._queue), 10)
                self.assertEqual(opt._queue[:count], [(cfg, 'llm', meta) for cfg, meta in builds])
                reason = ('llm_rows_insufficient_or_unusable' if count
                          else 'llm_call_fail_or_parse_fail')
                for (cfg, source, meta), expected in zip(opt._queue[count:], random_configs):
                    self.assertIs(cfg, expected)
                    self.assertEqual(source, 'random')
                    self.assertEqual(meta, {'model': None, 'status': 'random', 'reason': reason})


if __name__ == '__main__':
    unittest.main()
