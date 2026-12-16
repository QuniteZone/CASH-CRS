"""AMG contract tests; no network access or dataset file reads."""
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from ConfigSpace import (ConfigurationSpace, CategoricalHyperparameter,
                         UniformFloatHyperparameter, UniformIntegerHyperparameter, Constant)
from ConfigSpace.conditions import EqualsCondition, AndConjunction
from ConfigSpace.forbidden import ForbiddenAndConjunction, ForbiddenEqualsClause

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_shared"))
from baselines.hpo import amg, load_hpo_method
from baselines.core.search_space import build_search_space


def space():
    cs = ConfigurationSpace(seed=42)
    choice = CategoricalHyperparameter('__choice__', ['toy'])
    mode = CategoricalHyperparameter('toy__mode', ['off', 'on'])
    n = UniformIntegerHyperparameter('toy__n', 1, 10, default_value=3)
    rate = UniformFloatHyperparameter('toy__rate', 0.01, 1.0, default_value=0.2)
    child = UniformFloatHyperparameter('toy__child', 0.0, 1.0)
    fixed = Constant('toy__fixed', 'keep')
    p = CategoricalHyperparameter('toy__p', [1, 2])
    cs.add_hyperparameters([choice, mode, n, rate, child, fixed, p])
    cs.add_condition(AndConjunction(EqualsCondition(child, mode, 'on'),
                                    EqualsCondition(child, choice, 'toy')))
    cs.add_forbidden_clause(ForbiddenAndConjunction(ForbiddenEqualsClause(mode, 'on'),
                                                  ForbiddenEqualsClause(n, 10)))
    return cs


class AMGContractTests(unittest.TestCase):
    def config(self, task='classification'):
        return SimpleNamespace(dataset='train-only', task_type=task,
                               csv_path='/must/not/read.csv', random_state=42)

    def optimizer(self, **kwargs):
        return amg.AutoMHSGPT(history=None, cs=kwargs.pop('cs', space()),
                             exp_config=kwargs.pop('exp_config', self.config()), **kwargs)

    def ask(self, params, model='toy', **kwargs):
        opt = self.optimizer(**kwargs)
        with patch.object(amg, '_call_llm', return_value=json.dumps(
                {'model': model, 'hyperparameters': params})):
            info = opt.ask()
        opt.cs.check_configuration(info.config)
        return opt, dict(info.config)

    def test_training_data_only_and_real_task(self):
        X = pd.DataFrame({'x': [1, 2, 3], 'cat': ['a', 'b', 'a']})
        with patch.object(pd, 'read_csv', side_effect=AssertionError('CSV read')):
            meta = amg._compute_meta_features(self.config(), (X, [0, 0, 1]))
            self.assertEqual(meta['mf0'], 2)
            self.assertEqual(meta['mf2'], 2 / 3)
            self.assertEqual(meta['mf7'], 2)
            self.assertEqual(meta['mf4'], 1)
            reg = amg._compute_meta_features(self.config('regression'), (X, [0, 0, 1]))
            self.assertEqual(reg['task_type'], 'regression')
            self.assertNotIn('mf0', reg)
            self.assertAlmostEqual(reg['mf_target_mean'], 1 / 3)
            opt = self.optimizer(exp_config=self.config('regression'))
        self.assertIn('Task type: regression', opt._prompt)
        self.assertIn('statistics unavailable', opt._prompt)
        self.assertNotIn('Target value mean', opt._prompt)

    def test_prompt_uses_actual_space(self):
        opt = self.optimizer()
        self.assertIn('Models: ["toy"]', opt._prompt)
        self.assertNotIn('random_forest', opt._prompt)
        for hp in opt.cs.values():
            self.assertIn(str(hp), opt._prompt)
        for condition in opt.cs.get_conditions():
            self.assertIn(str(condition), opt._prompt)
        for clause in opt.cs.forbidden_clauses:
            self.assertIn(str(clause), opt._prompt)

    def test_factory_current_settings_and_training_data(self):
        data = (np.ones((3, 2)), np.array([0, 1, 1]))
        with patch.object(amg, 'LLM_TEMPERATURE', 0.83), patch.object(amg, 'LLM_MODEL_NAME', 'deepseek-flash'):
            opt = load_hpo_method('AMG', None, space(), self.config(), training_data=data)
            self.assertIs(opt.training_data, data)
            with patch.object(amg, '_call_llm', return_value='{"model":"toy"}') as call:
                opt.ask()
                self.assertEqual(call.call_args.kwargs, {'temperature': 0.83, 'model': 'deepseek-flash'})
        rs = load_hpo_method('RS', None, space(), self.config(), training_data=data)
        self.assertFalse(hasattr(rs, 'training_data'))
        load_hpo_method('RS', None, space(), self.config())

    def test_raw_and_converted_success(self):
        opt, cfg = self.ask({'n': 7, 'rate': 0.23, 'mode': 'on', 'child': 0.8, 'fixed': 'keep'})
        self.assertEqual(opt.audit_records()[0]['status'], 'raw_success')
        self.assertEqual(cfg['toy__n'], 7)
        self.assertEqual(cfg['toy__child'], 0.8)
        opt, cfg = self.ask({'n': '7.0', 'rate': '2.3e-1', 'p': '2'})
        self.assertEqual(cfg['toy__n'], 7)
        self.assertAlmostEqual(cfg['toy__rate'], 0.23)
        self.assertEqual(cfg['toy__p'], 2)
        self.assertEqual(opt.audit_records()[0]['status'], 'converted_success')
        self.assertIn('n:', opt.audit_records()[0]['note'])

    def test_invalid_values_always_random_fallback(self):
        invalid = [{'n': v} for v in ['nonsense', 'NaN', 'Infinity', '1e9999',
                                      1.5, -1, True, None, {}, [], '3.00000000000000001']]
        invalid += [{'rate': v} for v in ['sqrt', 'auto', 'none', float('nan'),
                                         float('inf'), -1, 2, {}, []]]
        invalid += [{'mode': 'invalid'}, {'fixed': 'changed'}, {'unknown': 3},
                    {'mode': 'off', 'child': 0.2}, {'mode': 'on', 'n': 10}]
        for params in invalid:
            with self.subTest(params=params):
                opt, _ = self.ask(params)
                self.assertEqual(opt.stats()['random_fallback'], 1)
                record = opt.audit_records()[0]
                self.assertEqual(record['status'], 'random_fallback')
                self.assertEqual(record['reason'], 'build_fail')
                self.assertTrue(record['note'])

    def test_unknown_model_no_fuzzy_or_default(self):
        for model in ['unknown', 'toyy', 'bayesian_ridge']:
            with self.subTest(model=model):
                opt, _ = self.ask({}, model=model)
                self.assertEqual(opt.stats()['alias_miss'], 1)
                self.assertEqual(opt.stats()['random_fallback'], 1)
                self.assertEqual(opt.stats()['build_ok'], 0)

    def test_one_shot_all_paths(self):
        responses = [('{"model":"toy"}', 'raw_success'),
                     ('{"model":"TOY","hyperparameters":{"n":"5"}}', 'converted_success'),
                     ('{"model":"unknown"}', 'random_fallback'),
                     ('{"model":"toy","hyperparameters":{"n":[]}}', 'random_fallback'),
                     ('{"model":"toy","hyperparameters":[]}', 'random_fallback'),
                     ('not JSON', 'random_fallback'), (None, 'random_fallback'),
                     (RuntimeError('network failed'), 'random_fallback')]
        for response, status in responses:
            with self.subTest(response=response):
                opt = self.optimizer(one_shot=True)
                kwargs = {'side_effect': response} if isinstance(response, Exception) else {'return_value': response}
                with patch.object(amg, '_call_llm', **kwargs) as call, patch.object(
                        opt.cs, 'sample_configuration', wraps=opt.cs.sample_configuration) as sample:
                    first = opt.ask()
                    second = opt.ask()
                    self.assertIs(first.config, second.config)
                    self.assertEqual(call.call_count, 1)
                    self.assertEqual(sample.call_count, int(status == 'random_fallback'))
                self.assertEqual(opt.audit_records()[0]['status'], status)
                self.assertEqual(opt.stats()['one_shot_reuse'], 1)
                self.assertEqual(opt.stats()['random_fallback_rate'], float(status == 'random_fallback'))

    def test_real_spaces_defaults_all_models(self):
        for task in ('classification', 'regression'):
            cs = build_search_space(task_type=task)
            opt = self.optimizer(cs=cs, exp_config=self.config(task))
            for model in cs['__choice__'].choices:
                with self.subTest(task=task, model=model):
                    cfg, conversions = opt._make_gpt_config(cs, model, {})
                    cs.check_configuration(cfg)
                    self.assertEqual(cfg['__choice__'], model)
                    self.assertEqual(conversions, [])

    def test_out_of_space_loss_is_rejected(self):
        cs = build_search_space(include=['gradient_boosting'], task_type='classification')
        opt, _ = self.ask({'loss': 'exponential'}, model='gradient_boosting', cs=cs)
        self.assertEqual(opt.stats()['random_fallback'], 1)
        record = opt.audit_records()[0]
        self.assertEqual(record['reason'], 'build_fail')
        self.assertIn('gradient_boosting__loss', record['note'])

    def test_former_fixups_do_not_change_legal_values(self):
        cases = [('extra_trees', {'max_features': 0.7}),
                 ('gradient_boosting', {'loss': 'log_loss'})]
        for model, params in cases:
            with self.subTest(model=model):
                cs = build_search_space(include=[model], task_type='classification')
                opt, cfg = self.ask(params, model=model, cs=cs)
                self.assertEqual(opt.stats()['random_fallback'], 0)
                for key, value in params.items():
                    self.assertEqual(cfg[model + '__' + key], value)

    def test_feedback_block_uses_unprefixed_parameter_names(self):
        """反馈示例必须用无族前缀参数名，否则 LLM 照抄带前缀 key 会 build_fail。"""
        opt = self.optimizer(use_feedback=True)
        opt._feedback = [({'__choice__': 'toy', 'toy__n': 5,
                           'toy__rate': 0.3}, 0.25)]
        block = opt._feedback_block()
        self.assertIn('"n": 5', block)
        self.assertIn('"rate": 0.3', block)
        self.assertNotIn('toy__n', block)
        self.assertNotIn('toy__rate', block)

    def test_call_llm_requests_identity_encoding(self):
        """中转站响应在 httpx2 下解压失败；AMG 直连客户端必须显式要求不压缩。"""
        captured = {}

        class FakeClient:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create))

            @staticmethod
            def _create(**kwargs):
                message = SimpleNamespace(content='{"model":"toy"}')
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message)], usage=None)

        with patch('openai.OpenAI', FakeClient), \
                patch.object(amg, 'LLM_BASE_URL', 'http://relay.example/v1'), \
                patch.dict(os.environ, {"CASH_LLM_USAGE_LOG": "",
                                        "CASH_LLM_PROMPT_DIR": ""}, clear=False):
            raw = amg._call_llm('hello', model='deepseek-flash')
        self.assertEqual(raw, '{"model":"toy"}')
        self.assertEqual(captured.get('default_headers'),
                         {'Accept-Encoding': 'identity'})
        # SDK 内层重试必须关闭，只保留 AMG 自己的 LLM_MAX_RETRIES 次外层重试。
        self.assertEqual(captured.get('max_retries'), 0)
        self.assertEqual(captured.get('base_url'), 'http://relay.example/v1')

    def test_call_llm_omits_empty_base_url(self):
        """默认不再硬编码服务地址：LLM_BASE_URL 为空时不传 base_url。"""
        captured = {}

        class FakeClient:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create))

            @staticmethod
            def _create(**kwargs):
                message = SimpleNamespace(content='{}')
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message)], usage=None)

        with patch('openai.OpenAI', FakeClient), \
                patch.object(amg, 'LLM_BASE_URL', ''), \
                patch.dict(os.environ, {"CASH_LLM_USAGE_LOG": "",
                                        "CASH_LLM_PROMPT_DIR": ""}, clear=False):
            amg._call_llm('hello')
        self.assertNotIn('base_url', captured)
        self.assertEqual(captured.get('max_retries'), 0)
        self.assertEqual(amg.LLM_BASE_URL, '')


if __name__ == '__main__':
    unittest.main()
