"""Search-space contracts against real estimators; no network or dataset files.

Run with ``PYTHONNOUSERSITE=1 PYTHONPATH=Methods <python> -m unittest
baselines.hpo.test.test_search_space -v``. Uses unittest because the experiment
Python need not have pytest. Expensive historical configurations are constructed
and validated, not fitted. Default fits keep their actual iteration budgets.
"""
import inspect
import unittest
import warnings

import numpy as np
from ConfigSpace import Configuration
from ConfigSpace.util import deactivate_inactive_hyperparameters
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from baselines.core.models import (
    _filter_params_for_task, build_model_from_config, get_model_class,
    get_model_names_for_task, get_model_threads,
)
from baselines.core.search_space import build_search_space


TASKS = ('classification', 'regression')
SHARED = {
    'adaboost', 'decision_tree', 'extra_trees', 'gradient_boosting',
    'hist_gradient_boosting', 'k_nearest_neighbors', 'liblinear_svc',
    'libsvm_svc', 'mlp', 'random_forest', 'ridge', 'sgd', 'xgboost',
    'lightgbm', 'catboost', 'linear_model', 'passive_aggressive',
}
EXPECTED = {
    'classification': SHARED | {'bernoulli_nb', 'gaussian_nb', 'multinomial_nb',
                                'lda', 'qda'},
    'regression': SHARED | {'elastic_net'},
}
THIRD_PARTY = {'xgboost', 'lightgbm', 'catboost'}
TREES = ('decision_tree', 'extra_trees', 'random_forest')


class SearchSpaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spaces = {task: build_search_space(task_type=task, seed=42)
                      for task in TASKS}
        cls.single = {(task, model): build_search_space(
            include=[model], task_type=task, seed=42)
            for task in TASKS for model in sorted(EXPECTED[task])}
        rng = np.random.RandomState(42)
        cls.X = rng.uniform(0.1, 1.1, size=(120, 6))
        score = 3 * cls.X[:, 0] + 2 * cls.X[:, 1] + cls.X[:, 2]
        cls.targets = {
            2: (score > np.median(score)).astype(int),
            3: np.digitize(score, np.quantile(score, [1 / 3, 2 / 3])),
            None: 2 + score + rng.normal(0, 0.01, size=120),
        }

    def configuration(self, task, model, **overrides):
        cs = self.single[task, model]
        values = {hp.name: hp.default_value for hp in cs.values()}
        values.update({model + '__' + key: value
                       for key, value in overrides.items()})
        config = deactivate_inactive_hyperparameters(values, cs)
        cs.check_configuration(config)
        return config

    def build(self, task, model, config, n_classes=3):
        prefix = model + '__'
        params = {key[len(prefix):]: value for key, value in dict(config).items()
                  if key.startswith(prefix)}
        before = params.copy()
        estimator = build_model_from_config(
            model, params, seed=42, task_type=task, n_features=6,
            n_classes=n_classes if task == 'classification' else None)
        self.assertEqual(params, before, 'Builder must not mutate caller parameters')
        return estimator

    def validate(self, model, estimator):
        params = estimator.get_params(deep=False)
        self.assertIsInstance(params, dict)
        self.assertFalse(any(key.endswith('_mode') for key in params))
        # XGBoost/LightGBM inherit _validate_params but do not supply sklearn's
        # constraint table. Their constructor/get_params is the available check;
        # real fit/predict below supplies the stronger default smoke coverage.
        if model not in THIRD_PARTY or hasattr(estimator, '_parameter_constraints'):
            estimator._validate_params()
        else:
            rebuilt = type(estimator)(**params)
            self.assertEqual(rebuilt.get_params(deep=False), params)
        if model == 'adaboost' and params.get('estimator') is not None:
            params['estimator']._validate_params()

    def assert_decoded(self, task, model, config, **expected):
        estimator = self.build(task, model, config)
        actual = estimator.get_params(deep=False)
        for key, value in expected.items():
            self.assertEqual(actual[key], value, key)
        self.validate(model, estimator)
        return estimator

    def fit_predict(self, task, model, config, n_classes):
        estimator = self.build(task, model, config, n_classes=n_classes)
        # Resource/output controls only: do not reduce default tree/iteration
        # counts or repair sampled/decoded hyperparameters to make a fit pass.
        if 'n_jobs' in estimator.get_params(deep=False):
            estimator.set_params(n_jobs=1)
        if model == 'catboost':
            estimator.set_params(thread_count=1, allow_writing_files=False)
        y = self.targets[n_classes]
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            estimator.fit(self.X[:100], y[:100])
            prediction = np.asarray(estimator.predict(self.X[100:])).reshape(-1)
        self.assertEqual(prediction.shape, (20,))
        self.assertTrue(np.isfinite(prediction).all())
        if task == 'classification':
            self.assertTrue(set(prediction).issubset(set(y[:100])))

    def test_task_model_inventory_and_parent_conditions(self):
        for task, count in [('classification', 22), ('regression', 18)]:
            with self.subTest(task=task):
                cs = self.spaces[task]
                self.assertEqual(len(cs['__choice__'].choices), count)
                self.assertEqual(set(cs['__choice__'].choices), EXPECTED[task])
                self.assertEqual(set(get_model_names_for_task(task)), EXPECTED[task])
                for model in sorted(EXPECTED[task]):
                    config = self.configuration(task, model)
                    full = Configuration(cs, values=dict(config))
                    cs.check_configuration(full)
                    self.assertEqual(full['__choice__'], model)
                    self.assertTrue(all(key == '__choice__' or
                                        key.startswith(model + '__') for key in full))

    def test_default_and_eight_random_configurations_per_model(self):
        for task in TASKS:
            for model in sorted(EXPECTED[task]):
                cs = self.single[task, model]
                cs.seed(20260923)
                configs = [cs.get_default_configuration()] + list(cs.sample_configuration(8))
                for index, config in enumerate(configs):
                    with self.subTest(task=task, model=model, sample=index):
                        cs.check_configuration(config)
                        self.spaces[task].check_configuration(Configuration(
                            self.spaces[task], values=dict(config)))
                        self.validate(model, self.build(task, model, config))

    def test_depth_and_leaf_modes(self):
        for task in TASKS:
            for model, parameter in (
                [(m, 'max_depth') for m in TREES + ('hist_gradient_boosting',)] +
                [(m, 'max_leaf_nodes') for m in TREES]
            ):
                for mode, expected in [('None', None), ('value', 50)]:
                    with self.subTest(task=task, model=model, parameter=parameter, mode=mode):
                        config = self.configuration(task, model, **{
                            parameter + '_mode': mode, parameter: 50})
                        self.assertEqual(model + '__' + parameter in dict(config), mode == 'value')
                        self.assert_decoded(task, model, config, **{parameter: expected})

    def test_max_features_modes(self):
        for task in TASKS:
            for model in TREES + ('gradient_boosting',):
                for mode, expected in [('fraction', 0.7), ('sqrt', 'sqrt'),
                                       ('log2', 'log2'), ('None', None)]:
                    with self.subTest(task=task, model=model, mode=mode):
                        config = self.configuration(task, model,
                            max_features_mode=mode, max_features=0.7)
                        self.assertEqual(model + '__max_features' in dict(config), mode == 'fraction')
                        self.assert_decoded(task, model, config, max_features=expected)

    def test_gamma_modes_and_kernel_conditions(self):
        for task in TASKS:
            for kernel in ('rbf', 'poly', 'sigmoid', 'linear'):
                for mode, expected in [('value', 0.25), ('scale', 'scale'), ('auto', 'auto')]:
                    with self.subTest(task=task, kernel=kernel, mode=mode):
                        config = self.configuration(task, 'libsvm_svc',
                            kernel=kernel, gamma_mode=mode, gamma=0.25)
                        self.assertEqual('libsvm_svc__gamma_mode' in dict(config), kernel != 'linear')
                        self.assertEqual('libsvm_svc__gamma' in dict(config),
                                         kernel != 'linear' and mode == 'value')
                        self.assertEqual('libsvm_svc__degree' in dict(config), kernel == 'poly')
                        self.assertEqual('libsvm_svc__coef0' in dict(config),
                                         kernel in ('poly', 'sigmoid'))
                        estimator = self.build(task, 'libsvm_svc', config)
                        if kernel != 'linear':
                            self.assertEqual(estimator.gamma, expected)
                        self.validate('libsvm_svc', estimator)

    def test_mlp_batch_modes_and_early_stopping_conditions(self):
        for task in TASKS:
            for mode, batch in [('auto', 'auto'), ('value', 64)]:
                for stopping, expected in [('valid', True), ('train', False)]:
                    with self.subTest(task=task, mode=mode, stopping=stopping):
                        config = self.configuration(task, 'mlp', batch_size_mode=mode,
                            batch_size=64, early_stopping=stopping,
                            hidden_layer_depth=3, num_nodes_per_layer=16)
                        self.assertEqual('mlp__batch_size' in dict(config), mode == 'value')
                        self.assertEqual('mlp__validation_fraction' in dict(config), expected)
                        self.assert_decoded(task, 'mlp', config, batch_size=batch,
                            early_stopping=expected, hidden_layer_sizes=(16, 16, 16))

    def test_historical_depth_factor_and_explicit_depth_precedence(self):
        cases = [({'max_depth_factor': 1.5}, 6, 9),
                 ({'max_depth_factor': 0.01}, 6, 1),
                 ({'max_depth_factor': 0}, 6, None),
                 ({'max_depth_factor': None}, 6, None),
                 ({'max_depth_factor': 0}, None, None),
                 ({'max_depth_factor': None}, None, None),
                 ({'max_depth_factor': 2, 'max_depth': 50}, 6, 50),
                 ({'max_depth_factor': 2, 'max_depth': None}, 6, None),
                 ({'max_depth_factor': 2, 'max_depth': 50}, None, 50),
                 ({'max_depth_factor': 2, 'max_depth': None}, None, None)]
        for task in TASKS:
            for params, n_features, expected in cases:
                with self.subTest(task=task, params=params, n_features=n_features):
                    before = params.copy()
                    estimator = build_model_from_config('decision_tree', params, 42,
                        task_type=task, n_features=n_features)
                    self.assertEqual(params, before)
                    self.assertEqual(estimator.max_depth, expected)
                    self.validate('decision_tree', estimator)

    def test_positive_depth_factor_requires_feature_count(self):
        for task in TASKS:
            for n_features in (None, 0, -1):
                with self.subTest(task=task, n_features=n_features):
                    params = {'max_depth_factor': 2.5}
                    before = params.copy()
                    with self.assertRaisesRegex(ValueError,
                                                'max_depth_factor requires positive n_features'):
                        build_model_from_config('decision_tree', params, 42,
                            task_type=task, n_features=n_features)
                    self.assertEqual(params, before)

    def test_explicit_mlp_sizes_and_legacy_stopping_are_preserved(self):
        for task in TASKS:
            for stopping, expected in [('valid', True), ('train', False),
                                       (False, False), ('False', False), (True, True)]:
                with self.subTest(task=task, stopping=stopping):
                    params = {'hidden_layer_sizes': (64, 32, 16),
                              'hidden_layer_depth': 2, 'num_nodes_per_layer': 8,
                              'early_stopping': stopping}
                    before = params.copy()
                    estimator = build_model_from_config('mlp', params, 42, task_type=task)
                    self.assertEqual(params, before)
                    self.assertEqual(estimator.hidden_layer_sizes, (64, 32, 16))
                    self.assertIs(estimator.early_stopping, expected)
                    self.validate('mlp', estimator)

    def test_historical_mlp_integer_params_are_coerced(self):
        """历史配置把整数超参存成浮点时仍能构造出合法估计器。

        知识库中的旧配置会把 ``n_iter_no_change`` / ``max_iter`` /
        ``batch_size`` 序列化成 ``32.0`` 这类浮点数；sklearn 的参数校验
        只接受 int，未转换时会在 fit 阶段抛 ``InvalidParameterError``。
        """
        for task in TASKS:
            with self.subTest(task=task):
                params = {'n_iter_no_change': 32.0, 'max_iter': 200.0,
                          'batch_size': 128.0}
                before = params.copy()
                estimator = build_model_from_config('mlp', params, 42,
                                                    task_type=task)
                self.assertEqual(params, before)
                self.assertIs(type(estimator.n_iter_no_change), int)
                self.assertEqual(estimator.n_iter_no_change, 32)
                self.assertIs(type(estimator.max_iter), int)
                self.assertEqual(estimator.max_iter, 200)
                self.assertIs(type(estimator.batch_size), int)
                self.assertEqual(estimator.batch_size, 128)
                self.validate('mlp', estimator)

    def test_task_specific_losses_and_criteria_are_not_silently_corrected(self):
        cases = [
            ('decision_tree', 'criterion', ['gini', 'entropy', 'log_loss'],
             ['squared_error', 'absolute_error', 'friedman_mse']),
            ('extra_trees', 'criterion', ['gini', 'entropy', 'log_loss'],
             ['squared_error', 'absolute_error', 'friedman_mse']),
            ('random_forest', 'criterion', ['gini', 'entropy', 'log_loss'],
             ['squared_error', 'absolute_error']),
            ('gradient_boosting', 'loss', ['log_loss'],
             ['squared_error', 'huber', 'absolute_error', 'quantile']),
            ('gradient_boosting', 'criterion', ['friedman_mse', 'squared_error'],
             ['friedman_mse', 'squared_error']),
            ('hist_gradient_boosting', 'loss', ['log_loss'],
             ['squared_error', 'absolute_error']),
            ('sgd', 'loss', ['hinge', 'log_loss', 'modified_huber', 'squared_hinge', 'perceptron'],
             ['squared_error', 'huber', 'epsilon_insensitive', 'squared_epsilon_insensitive']),
            ('liblinear_svc', 'loss', ['hinge', 'squared_hinge'],
             ['epsilon_insensitive', 'squared_epsilon_insensitive']),
            ('passive_aggressive', 'loss', ['hinge', 'squared_hinge'],
             ['epsilon_insensitive', 'squared_epsilon_insensitive']),
        ]
        for model, parameter, classification, regression in cases:
            for task, choices in zip(TASKS, (classification, regression)):
                with self.subTest(task=task, model=model, parameter=parameter):
                    cs = self.single[task, model]
                    self.assertEqual(set(cs[model + '__' + parameter].choices), set(choices))
                for value in choices:
                    with self.subTest(task=task, model=model, parameter=parameter, value=value):
                        overrides = {parameter: value}
                        if model == 'liblinear_svc' and task == 'classification' and value == 'hinge':
                            overrides['dual'] = 'True'
                        config = self.configuration(task, model, **overrides)
                        self.assert_decoded(task, model, config, **{parameter: value})

    def test_invalid_explicit_task_parameters_are_rejected(self):
        cases = [
            (model, task, 'criterion', 'gini' if task == 'regression' else 'squared_error')
            for model in TREES for task in TASKS
        ] + [
            ('gradient_boosting', 'classification', 'loss', 'squared_error'),
            ('gradient_boosting', 'regression', 'loss', 'log_loss'),
            ('gradient_boosting', 'classification', 'criterion', 'gini'),
            ('gradient_boosting', 'regression', 'criterion', 'absolute_error'),
            ('sgd', 'classification', 'loss', 'epsilon_insensitive'),
            ('sgd', 'regression', 'loss', 'hinge'),
            ('liblinear_svc', 'classification', 'loss', 'epsilon_insensitive'),
            ('liblinear_svc', 'regression', 'loss', 'squared_hinge'),
            ('hist_gradient_boosting', 'classification', 'loss', 'squared_error'),
            ('hist_gradient_boosting', 'regression', 'loss', 'log_loss'),
            ('adaboost', 'classification', 'algorithm', 'SAMME.R'),
            ('adaboost', 'regression', 'loss', 'log_loss'),
            ('passive_aggressive', 'classification', 'loss', 'epsilon_insensitive'),
            ('passive_aggressive', 'regression', 'loss', 'hinge'),
        ]
        for model, task, parameter, invalid in cases:
            for value in (invalid, 'not_a_valid_value', None, 'None'):
                with self.subTest(model=model, task=task, parameter=parameter, value=value):
                    params = {parameter: value}
                    before = params.copy()
                    with self.assertRaisesRegex(ValueError, parameter + '='):
                        build_model_from_config(model, params, 42, task_type=task)
                    self.assertEqual(params, before)

    def test_missing_task_parameters_use_estimator_defaults(self):
        models = TREES + ('gradient_boosting', 'sgd', 'liblinear_svc',
                          'hist_gradient_boosting', 'adaboost', 'passive_aggressive')
        for model in models:
            for task in TASKS:
                cases = [{}]
                if model == 'liblinear_svc':
                    cases.append({'tol': 0.001})
                if model == 'gradient_boosting':
                    defaults = get_model_class(model, task)().get_params(deep=False)
                    cases.extend({key: defaults[key]} for key in ('loss', 'criterion'))
                for params in cases:
                    with self.subTest(model=model, task=task, params=params):
                        before = params.copy()
                        self.assertEqual(_filter_params_for_task(model, params, task), params)
                        estimator = build_model_from_config(model, params, 42, task_type=task)
                        expected = get_model_class(model, task)(
                            random_state=42, **params).get_params(deep=False)
                        # 线程预算由 build_model_from_config 统一注入，
                        # 参考估计器需按同一口径补齐后才能比较其余默认值。
                        if model in {"random_forest", "extra_trees",
                                     "k_nearest_neighbors"}:
                            expected["n_jobs"] = get_model_threads()
                        self.assertEqual(estimator.get_params(deep=False), expected)
                        self.assertEqual(params, before)
                        self.validate(model, estimator)

    def test_gradient_boosting_exponential_is_binary_only(self):
        params = {'loss': 'exponential'}
        for n_classes in (2, None):
            with self.subTest(n_classes=n_classes):
                estimator = build_model_from_config('gradient_boosting', params, 42,
                    task_type='classification', n_classes=n_classes)
                self.assertEqual(estimator.loss, 'exponential')
                self.validate('gradient_boosting', estimator)
        for n_classes in (3, 10):
            with self.subTest(n_classes=n_classes):
                with self.assertRaisesRegex(ValueError, 'exponential.*binary'):
                    build_model_from_config('gradient_boosting', params, 42,
                        task_type='classification', n_classes=n_classes)
        self.assertEqual(params, {'loss': 'exponential'})

    def test_linear_svr_dual_is_preserved_and_invalid_combinations_rejected(self):
        model = 'liblinear_svc'
        for loss in ('epsilon_insensitive', 'squared_epsilon_insensitive'):
            with self.subTest(loss=loss, sampled_dual=True):
                config = self.configuration('regression', model, loss=loss)
                self.assertEqual(config[model + '__dual'], 'True')
                self.assert_decoded('regression', model, config, loss=loss, dual=True)
                self.fit_predict('regression', model, config, None)
            for dual in (True, False, 'True', 'False', 'auto'):
                with self.subTest(loss=loss, dual=dual):
                    params = {'loss': loss, 'dual': dual}
                    before = params.copy()
                    if loss == 'epsilon_insensitive' and dual in (False, 'False'):
                        with self.assertRaisesRegex(ValueError, 'dual=False'):
                            build_model_from_config(model, params, 42, task_type='regression')
                    else:
                        estimator = build_model_from_config(model, params, 42,
                                                            task_type='regression')
                        self.assertEqual(estimator.dual,
                            {'True': True, 'False': False}.get(dual, dual))
                        self.assertEqual(estimator.loss, loss)
                        self.validate(model, estimator)
                        with threadpool_limits(limits=1), warnings.catch_warnings():
                            warnings.simplefilter('ignore', ConvergenceWarning)
                            estimator.fit(self.X, self.targets[None])
                    self.assertEqual(params, before)
        # Omitting loss still uses LinearSVR's epsilon_insensitive default.
        for dual in (False, 'False'):
            with self.subTest(default_loss=True, dual=dual):
                with self.assertRaisesRegex(ValueError, 'dual=False'):
                    build_model_from_config(model, {'dual': dual}, 42,
                                            task_type='regression')

    def test_legal_explicit_task_parameters_are_preserved(self):
        # Compatibility values need not be sampled by the narrower task spaces.
        for model, task, params in (
            ('hist_gradient_boosting', 'regression', {'loss': 'poisson'}),
            ('adaboost', 'classification', {'algorithm': 'SAMME'}),
        ):
            with self.subTest(model=model, task=task, params=params):
                self.assertEqual(_filter_params_for_task(model, params, task), params)
                estimator = build_model_from_config(model, params, 42, task_type=task)
                accepted = inspect.signature(type(estimator).__init__).parameters
                for key, value in params.items():
                    if key not in accepted:
                        # sklearn >= 1.6 removed AdaBoostClassifier.algorithm;
                        # the compatibility value is validated, then dropped.
                        continue
                    self.assertEqual(estimator.get_params(deep=False)[key], value)
                self.validate(model, estimator)

    def test_no_dead_task_specific_dimensions(self):
        absent = {
            'classification': {'adaboost': {'loss'}, 'liblinear_svc': {'epsilon'},
                               'libsvm_svc': {'epsilon'}, 'sgd': {'epsilon'}},
            'regression': {'adaboost': {'algorithm'},
                           'liblinear_svc': {'penalty', 'multi_class'}},
        }
        for task in TASKS:
            for model, names in absent[task].items():
                with self.subTest(task=task, model=model):
                    cs = self.single[task, model]
                    for name in names:
                        self.assertNotIn(model + '__' + name, set(cs.keys()))
        cs = self.single['regression', 'linear_model']
        self.assertEqual(set(cs.keys()), {'__choice__', 'linear_model__fit_intercept'})
        for value, expected in [('True', True), ('False', False)]:
            config = self.configuration('regression', 'linear_model', fit_intercept=value)
            self.assert_decoded('regression', 'linear_model', config, fit_intercept=expected)
        for loss in ('linear', 'square', 'exponential'):
            config = self.configuration('regression', 'adaboost', loss=loss)
            self.assert_decoded('regression', 'adaboost', config, loss=loss)

    def test_conditional_regression_epsilon_and_hist_validation_fraction(self):
        for loss in ('squared_error', 'huber', 'epsilon_insensitive', 'squared_epsilon_insensitive'):
            config = self.configuration('regression', 'sgd', loss=loss)
            self.assertEqual('sgd__epsilon' in dict(config), loss != 'squared_error')
        for task in TASKS:
            for stopping, expected in [('auto', 'auto'), ('True', True), ('False', False)]:
                with self.subTest(task=task, stopping=stopping):
                    config = self.configuration(task, 'hist_gradient_boosting',
                                                early_stopping=stopping)
                    self.assertEqual('hist_gradient_boosting__validation_fraction' in dict(config),
                                     stopping != 'False')
                    self.assert_decoded(task, 'hist_gradient_boosting', config,
                                        early_stopping=expected)

    def test_linear_solver_and_penalty_forbidden_combinations(self):
        for penalty in ('l1', 'l2', 'elasticnet'):
            for solver in ('lbfgs', 'sag', 'saga', 'newton-cg', 'newton-cholesky'):
                with self.subTest(penalty=penalty, solver=solver):
                    if penalty != 'l2' and solver != 'saga':
                        with self.assertRaises(ValueError):
                            self.configuration('classification', 'linear_model',
                                               penalty=penalty, solver=solver)
                    else:
                        config = self.configuration('classification', 'linear_model',
                                                    penalty=penalty, solver=solver)
                        self.assertEqual('linear_model__l1_ratio' in dict(config),
                                         penalty == 'elasticnet')
                        self.assert_decoded('classification', 'linear_model', config,
                                            penalty=penalty, solver=solver)
        for penalty in ('l1', 'l2'):
            for loss in ('hinge', 'squared_hinge'):
                for dual in ('True', 'False'):
                    with self.subTest(penalty=penalty, loss=loss, dual=dual):
                        illegal = ((penalty == 'l1' and (loss == 'hinge' or dual == 'True')) or
                                   (loss == 'hinge' and dual == 'False'))
                        if illegal:
                            with self.assertRaises(ValueError):
                                self.configuration('classification', 'liblinear_svc',
                                                   penalty=penalty, loss=loss, dual=dual)
                        else:
                            config = self.configuration('classification', 'liblinear_svc',
                                                       penalty=penalty, loss=loss, dual=dual)
                            self.assert_decoded('classification', 'liblinear_svc', config,
                                                penalty=penalty, loss=loss, dual=dual == 'True')

    def test_historical_numeric_values_are_legal_and_preserved_without_fitting(self):
        cases = [
            ('xgboost', dict(n_estimators=2000, max_depth=50, min_child_weight=0.25,
                            gamma=50.0, reg_alpha=100.0, reg_lambda=100.0,
                            subsample=0.1, colsample_bytree=0.3, learning_rate=0.001)),
            ('xgboost', dict(min_child_weight=0.0, reg_lambda=0.0)),
            ('random_forest', dict(n_estimators=2000, max_depth_mode='value', max_depth=50,
                                  max_leaf_nodes_mode='value', max_leaf_nodes=65536,
                                  max_features_mode='fraction', max_features=0.01,
                                  min_samples_split=100, min_samples_leaf=200,
                                  min_impurity_decrease=0.5)),
            ('extra_trees', dict(n_estimators=2000, max_depth_mode='value', max_depth=50,
                                max_leaf_nodes_mode='value', max_leaf_nodes=65536)),
            ('decision_tree', dict(max_depth_mode='value', max_depth=50)),
            ('gradient_boosting', dict(n_estimators=2000, max_depth=20, subsample=0.5)),
            ('hist_gradient_boosting', dict(max_iter=2000, max_depth_mode='value',
                                           max_depth=50, max_bins=255, l2_regularization=10.0)),
            ('lightgbm', dict(n_estimators=2000, max_depth=-1, num_leaves=255,
                             min_child_samples=200, subsample=0.5)),
            ('catboost', dict(iterations=2000, depth=10, border_count=255)),
            ('libsvm_svc', dict(C=32768.0, kernel='poly', degree=5,
                               gamma_mode='value', gamma=100.0, max_iter=10000)),
            ('mlp', dict(hidden_layer_depth=5, num_nodes_per_layer=512,
                         batch_size_mode='value', batch_size=512, max_iter=1000)),
            ('k_nearest_neighbors', dict(n_neighbors=100)),
            ('adaboost', dict(n_estimators=500, max_depth=10, learning_rate=2.0)),
        ]
        for task in TASKS:
            for model, overrides in cases:
                with self.subTest(task=task, model=model, overrides=overrides):
                    config = self.configuration(task, model, **overrides)
                    estimator = self.build(task, model, config)
                    actual = estimator.get_params(deep=False)
                    for key, value in overrides.items():
                        self.assertEqual(config[model + '__' + key], value)
                        if key.endswith('_mode') or key in ('hidden_layer_depth', 'num_nodes_per_layer'):
                            continue
                        if model == 'adaboost' and key == 'max_depth':
                            self.assertEqual(actual['estimator'].max_depth, value)
                        else:
                            self.assertEqual(actual[key], value)
                    if model == 'mlp':
                        self.assertEqual(actual['hidden_layer_sizes'], (512,) * 5)
                    self.validate(model, estimator)

    def test_adapted_numeric_bounds_defaults_and_rejected_values(self):
        # Test both endpoints with conditional dimensions explicitly activated.
        # Keep estimator decoding separate from the shared search-space contract.
        cases = [
            ('mlp', 'num_nodes_per_layer', 8, 1024, 32, True, {}, (7, 1025)),
            ('mlp', 'alpha', 1e-8, 1.0, 1e-4, True, {}, (0.0, 1.01)),
            ('mlp', 'batch_size', 4, 1024, 200, False,
             {'batch_size_mode': 'value'}, (3, 1025)),
            ('xgboost', 'learning_rate', 1e-5, 100.0, 0.1, True,
             {}, (1e-6, 100.01)),
            ('xgboost', 'colsample_bytree', 0.1, 1.0, 1.0, False,
             {}, (0.09, 1.01)),
            ('xgboost', 'reg_lambda', 0.0, 1024.0, 1.0, False,
             {}, (-0.01, 1024.01)),
            ('libsvm_svc', 'C', 0.0078125, 32768.0, 1.0, True,
             {}, (0.007, 32769.0)),
            ('libsvm_svc', 'coef0', -1.0, 100.0, 0.0, False,
             {'kernel': 'poly'}, (-1.01, 100.01)),
            ('lightgbm', 'reg_alpha', 0.0, 1.0, 1e-8, False,
             {}, (-0.01, 1.01)),
            ('lightgbm', 'reg_lambda', 0.0, 1.0, 1.0, False,
             {}, (-0.01, 1.01)),
            ('hist_gradient_boosting', 'l2_regularization', 0.0, 10.0, 1e-8,
             False, {}, (-0.01, 10.01)),
            ('gradient_boosting', 'max_leaf_nodes', 2, 65536, 31, False,
             {'max_leaf_nodes_mode': 'value'}, (1, 65537)),
            ('gradient_boosting', 'n_iter_no_change', 1, 100, 10, False,
             {'n_iter_no_change_mode': 'value'}, (0, 101)),
            ('gradient_boosting', 'validation_fraction', 0.05, 0.3, 0.1, False,
             {'n_iter_no_change_mode': 'value'}, (0.049, 0.301)),
        ]
        for task in TASKS:
            for model, parameter, lower, upper, default, log, active, rejected in cases:
                with self.subTest(task=task, model=model, parameter=parameter):
                    hp = self.single[task, model][model + '__' + parameter]
                    self.assertEqual((hp.lower, hp.upper), (lower, upper))
                    self.assertEqual(hp.default_value, default)
                    self.assertEqual(hp.log, log)
                for value in (lower, upper):
                    with self.subTest(task=task, model=model, parameter=parameter, value=value):
                        config = self.configuration(task, model,
                            **dict(active, **{parameter: value}))
                        self.assertEqual(config[model + '__' + parameter], value)
                        self.spaces[task].check_configuration(Configuration(
                            self.spaces[task], values=dict(config)))
                for value in rejected:
                    with self.subTest(task=task, model=model, parameter=parameter, rejected=value):
                        with self.assertRaises(ValueError):
                            self.configuration(task, model,
                                **dict(active, **{parameter: value}))

    def test_adapted_boolean_string_choices(self):
        for task in TASKS:
            for model, parameter, default in (
                ('liblinear_svc', 'fit_intercept', 'True'),
                ('lightgbm', 'extra_trees', 'False'),
            ):
                with self.subTest(task=task, model=model, parameter=parameter):
                    hp = self.single[task, model][model + '__' + parameter]
                    self.assertEqual(tuple(hp.choices), ('True', 'False'))
                    self.assertEqual(hp.default_value, default)
                for value in ('True', 'False'):
                    with self.subTest(task=task, model=model, parameter=parameter, value=value):
                        config = self.configuration(task, model, **{parameter: value})
                        self.assert_decoded(task, model, config, **{parameter: value == 'True'})
                for value in ('true', 'false', 'auto'):
                    with self.subTest(task=task, model=model, parameter=parameter, rejected=value):
                        with self.assertRaises(ValueError):
                            self.configuration(task, model, **{parameter: value})

    def test_gradient_boosting_leaf_and_early_stopping_conditions(self):
        model = 'gradient_boosting'
        prefix = model + '__'
        for task in TASKS:
            cs = self.single[task, model]
            default = dict(cs.get_default_configuration())
            for mode in ('max_leaf_nodes_mode', 'n_iter_no_change_mode'):
                with self.subTest(task=task, mode=mode):
                    self.assertEqual(tuple(cs[prefix + mode].choices), ('None', 'value'))
                    self.assertEqual(default[prefix + mode], 'None')
                    with self.assertRaises(ValueError):
                        self.configuration(task, model, **{mode: 'auto'})
            for child in ('max_leaf_nodes', 'n_iter_no_change', 'validation_fraction'):
                with self.subTest(task=task, inactive_default=child):
                    self.assertNotIn(prefix + child, default)
            for leaf_mode in ('None', 'value'):
                for stopping_mode in ('None', 'value'):
                    with self.subTest(task=task, leaves=leaf_mode, stopping=stopping_mode):
                        config = self.configuration(task, model,
                            max_leaf_nodes_mode=leaf_mode,
                            n_iter_no_change_mode=stopping_mode)
                        values = dict(config)
                        self.spaces[task].check_configuration(Configuration(
                            self.spaces[task], values=values))
                        for child, active, expected in (
                            ('max_leaf_nodes', leaf_mode == 'value', 31),
                            ('n_iter_no_change', stopping_mode == 'value', 10),
                            ('validation_fraction', stopping_mode == 'value', 0.1),
                        ):
                            key = prefix + child
                            self.assertEqual(key in values, active, key)
                            if active:
                                self.assertEqual(values[key], expected)
                                invalid = {k: v for k, v in values.items() if k != key}
                            else:
                                invalid = dict(values, **{key: expected})
                            # Do not deactivate here: explicitly supplying an inactive
                            # child or omitting an active child must be rejected.
                            with self.assertRaises(ValueError):
                                Configuration(cs, values=invalid)

    def test_unapproved_expansions_remain_rejected(self):
        for task in TASKS:
            with self.subTest(task=task, parameter='mlp__max_iter'):
                hp = self.single[task, 'mlp']['mlp__max_iter']
                self.assertEqual((hp.lower, hp.upper, hp.default_value), (1, 1000, 200))
            for model, overrides in (
                ('mlp', {'max_iter': 1001}),
                ('mlp', {'solver': 'sgd'}),
                ('random_forest', {'n_estimators': 9}),
                ('gradient_boosting', {'loss': 'exponential'}),
            ):
                with self.subTest(task=task, model=model, overrides=overrides):
                    with self.assertRaises(ValueError):
                        self.configuration(task, model, **overrides)
        with self.assertRaises(ValueError):
            self.configuration('classification', 'linear_model', solver='liblinear')

    def test_all_default_models_fit_predict_binary_multiclass_and_regression(self):
        self.assertEqual(self.X.shape, (120, 6))
        self.assertTrue((self.X > 0).all())
        # 22 binary + 22 multiclass + 18 regression = 62 actual fits, covering
        # all 40 task/model pairs. subTest keeps failures from hiding later fits.
        for task in TASKS:
            for model in sorted(EXPECTED[task]):
                for n_classes in ((2, 3) if task == 'classification' else (None,)):
                    with self.subTest(task=task, model=model, n_classes=n_classes):
                        config = self.single[task, model].get_default_configuration()
                        self.fit_predict(task, model, config, n_classes)

    def test_selected_random_configurations_fit_without_budget_clipping(self):
        # No random 2000-tree ensembles or 5x512 neural networks in a smoke test.
        # These six seeded fits exercise task losses/linear constraints cheaply.
        for task in TASKS:
            for model in ('linear_model', 'liblinear_svc', 'passive_aggressive'):
                with self.subTest(task=task, model=model):
                    cs = self.single[task, model]
                    cs.seed(73)
                    config = cs.sample_configuration()
                    self.fit_predict(task, model, config,
                                     3 if task == 'classification' else None)


if __name__ == '__main__':
    unittest.main()
