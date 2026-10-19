import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from ConfigSpace import (ConfigurationSpace, CategoricalHyperparameter,
                         UniformIntegerHyperparameter, EqualsCondition,
                         ForbiddenAndConjunction, ForbiddenEqualsClause)
from baselines.hpo import ac


def space():
    cs = ConfigurationSpace()
    choice = CategoricalHyperparameter('__choice__', ['other', 'rf'])
    mode = CategoricalHyperparameter('rf__mode', ['off', 'on'])
    depth = UniformIntegerHyperparameter('rf__depth', 1, 20, default_value=2)
    fixed = UniformIntegerHyperparameter('rf__fixed', 1, 9, default_value=3)
    cs.add_hyperparameters([choice, mode, depth, fixed])
    cs.add_conditions([EqualsCondition(mode, choice, 'rf'), EqualsCondition(fixed, choice, 'rf'),
                       EqualsCondition(depth, mode, 'on')])
    cs.add_forbidden_clause(ForbiddenAndConjunction(ForbiddenEqualsClause(mode, 'on'),
                                                   ForbiddenEqualsClause(depth, 20)))
    return cs


def optimizer(cs, budget=8):
    return ac.AutoCASH(history=None, cs=cs, exp_config=SimpleNamespace(
        max_iterations=budget, random_state=42, task_type='classification',
        dataset='heldout', ac_assets_path=None),
        raw_training_data=([0], [0]))


def assets(tmp_path):
    meta = dict.fromkeys(ac.META_FEATURE_NAMES, 0.)
    pd.DataFrame([{'dataset': name, **dict.fromkeys(meta, distance)}
                  for name, distance in [('missing', 0), ('illegal', 1), ('usable', 2)]]).to_csv(
                      tmp_path / 'meta_features.csv', index=False)
    data = {'illegal:::rf': [{'mode': 'on', 'depth': 20, 'label': 1}],
            'usable:::rf': [{'mode': 'on', 'depth': 7, 'fixed': 8, 'label': .9},
                           {'mode': 'off', 'fixed': 4, 'label': .2}]}
    (tmp_path / 'all_data.pkl').write_bytes(pickle.dumps(data))
    (tmp_path / 'select_features.pkl').write_bytes(pickle.dumps({'usable:::rf': ['mode', 'depth']}))
    return meta


def test_online_features_accept_raw_X_and_y():
    X = pd.DataFrame({'numeric': [1., 2., 3.], 'category': ['a', 'b', 'a']})
    result = ac.compute_meta_features(X, pd.Series([0, 1, 0]))
    assert result['mf0'] == 2
    assert result['mf7'] == 2
    assert result['mf4'] == 1
    assert result['mf9'] == 2


def test_online_rf_seed_neighbor_and_priority(tmp_path, monkeypatch):
    meta = assets(tmp_path)
    opt = optimizer(space())
    monkeypatch.setattr(opt, '_resolve_assets', lambda _: tmp_path)
    monkeypatch.setattr(opt, '_load_manifest', lambda _: {'task_type': 'classification',
                      'training_datasets': ['missing', 'illegal', 'usable']})
    monkeypatch.setattr(ac, 'compute_meta_features', lambda *args: meta)
    monkeypatch.setattr(ac, 'RFMetaLearner', lambda *args: SimpleNamespace(
        predict_proba=lambda _: {'other': .1, 'rf': .9}))
    opt._ensure_ready()
    assert opt.pruned_space is opt.cs
    assert opt.diagnostics['neighbor'] == 'usable'
    assert dict(opt._ga.population[0].config) == {'__choice__': 'rf', 'rf__mode': 'on',
                                                 'rf__depth': 7, 'rf__fixed': 8}
    assert opt._ga.mutable_hps == {'rf__mode', 'rf__depth'}
    for _ in range(8):
        for item in opt._ga.population:
            opt.cs.check_configuration(item.config)
            assert item.config['__choice__'] == 'rf'
            assert item.config['rf__fixed'] == 8
            item.fitness = 1.
        opt._ga.evolve()


@pytest.mark.parametrize('target', ['train_1', 'TRAIN_2.csv', ''])
def test_target_leakage_rejected_before_feature_computation(tmp_path, monkeypatch, target):
    opt = optimizer(space())
    opt.exp_config.dataset = target
    monkeypatch.setattr(opt, '_resolve_assets', lambda _: tmp_path)
    monkeypatch.setattr(opt, '_load_manifest', lambda _: {
        'task_type': 'classification', 'training_datasets': ['train_1']})
    compute = Mock()
    monkeypatch.setattr(ac, 'compute_meta_features', compute)
    with pytest.raises(ValueError, match='identity|overlaps'):
        opt._ensure_ready()
    compute.assert_not_called()


def test_conditional_activation_and_forbidden():
    cs = space()
    seed = ac._legal_configuration(cs, {'__choice__': 'rf', 'rf__mode': 'off'})
    ga = ac.GAHPO(cs, ac.GAConfig(), fixed_algorithm='rf', baseline_config=seed,
                 mutable_hps=['rf__mode'])
    active = ga._configuration({'rf__mode': 'on'})
    assert active['rf__depth'] == 2
    assert 'rf__depth' not in dict(ga._configuration({'rf__mode': 'off'}))
    with pytest.raises(ValueError):
        ac._legal_configuration(cs, {'__choice__': 'rf', 'rf__mode': 'on', 'rf__depth': 20})


def test_full_space_deactivates_unselected_algorithm_descendants():
    cs = ac.build_search_space(seed=42, task_type='classification')
    for algorithm in cs['__choice__'].choices:
        config = ac._legal_configuration(cs, {'__choice__': algorithm})
        cs.check_configuration(config)
        assert all(name == '__choice__' or name.startswith(algorithm + '__')
                   for name in config)


def test_pending_duplicates_cache_and_attempt_budget():
    cs = space()
    opt = optimizer(cs, budget=2)
    opt._initialized = True
    opt._ga_config.n_generations = 10
    a = ac._legal_configuration(cs, {'__choice__': 'rf'})
    b = ac._legal_configuration(cs, {'__choice__': 'rf', 'rf__fixed': 4})
    c = ac._legal_configuration(cs, {'__choice__': 'rf', 'rf__fixed': 5})
    opt._ga = ac.GAHPO(cs, opt._ga_config)
    opt._ga.population = [ac.Individual(x) for x in [a, a, b, c]]
    first = opt.ask()
    opt.tell(first, SimpleNamespace(status='SUCCESS', cost=.4))
    assert all(i.fitness == -.4 for i in opt._ga.population[:2])
    second = opt.ask()
    assert dict(second.config) == dict(b)
    assert opt._generation == 1
    opt.tell(second, SimpleNamespace(status='SUCCESS', cost=.2))
    with pytest.raises(StopIteration): opt.ask()
    assert opt._attempts == 2


@pytest.mark.parametrize('status,cost', [('SUCCESS', .5), ('FAILED', np.inf)])
def test_duplicate_exhaustion_and_failures(status, cost):
    cs = space()
    opt = optimizer(cs, 10)
    opt._initialized = True
    opt._ga_config = ac.GAConfig(population_size=3, n_generations=4)
    seed = ac._legal_configuration(cs, {'__choice__': 'rf'})
    opt._ga = ac.GAHPO(cs, opt._ga_config, fixed_algorithm='rf', baseline_config=seed, mutable_hps=[])
    opt._ga.initialize_population(seed)
    info = opt.ask()
    opt.tell(info, SimpleNamespace(status=status, cost=cost))
    with pytest.raises(StopIteration): opt.ask()
    assert opt._attempts == 1
    assert opt._ga_done
    assert all(i.fitness is not None for i in opt._ga.population)


def test_no_seed_diagnostic_and_malformed_assets(tmp_path):
    meta = assets(tmp_path)
    opt = optimizer(space())
    assert opt._transfer_seed(tmp_path, meta, 'rf', {'missing'}) is None
    assert 'seed_fallback' in opt.diagnostics
    (tmp_path / 'all_data.pkl').write_bytes(b'not a pickle')
    with pytest.raises(pickle.UnpicklingError):
        opt._transfer_seed(tmp_path, meta, 'rf', {'usable'})
