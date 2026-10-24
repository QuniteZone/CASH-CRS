"""AutoCASH online transfer and GA search (classification only)."""
from __future__ import annotations

import hashlib
import logging
import os
import pickle
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from ConfigSpace import (
    CategoricalHyperparameter,
    Configuration,
    ConfigurationSpace,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
    Constant,
)
from ConfigSpace.util import deactivate_inactive_hyperparameters
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from baselines.hpo.base import HPO
from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue
from baselines.core.utils import derive_dataset_seed
from baselines.core.search_space import _SUBSPACE_BUILDERS, _build_model_subspace, build_search_space
from baselines.hpo.ac_repro.config import META_FEATURE_NAMES
from baselines.hpo.ac_repro.meta_features import compute_training_features as compute_meta_features

log = logging.getLogger(__name__)
ROOT = Path(__file__).parent
ASSET_FILES = ("meta_learner.pkl", "select_features.pkl", "meta_features.csv", "all_data.pkl")


class RFMetaLearner:
    """Load the historical RF contract and expose probabilities."""
    def __init__(self, model_path: Optional[Path] = None):
        self.model = None; self._label_encoder = None; self._is_fitted = False
        if model_path is not None: self.load(model_path)
    def load(self, path: Path):
        with path.open("rb") as f: data = pickle.load(f)
        self.model = data["model"]; self._label_encoder = data["label_encoder"]
        self._is_fitted = True; return self
    def predict_proba(self, x):
        if not self._is_fitted: raise RuntimeError("RF meta learner is not fitted")
        probs = self.model.predict_proba(np.asarray(x).reshape(1, -1))[0]
        return {
            self._label_encoder[int(class_id)]: float(p)
            for class_id, p in zip(self.model.classes_, probs)
        }


class PotentialPriority:
    """Historical Potential Priority implementation; its fitting contract is preserved."""
    def __init__(self, theta_ratio=.3, random_state=42, precomputed_path=None,
                 rf_n_estimators=100):
        self.theta_ratio = theta_ratio; self.random_state = random_state; self._data = {}
        self.rf_n_estimators = rf_n_estimators
        if precomputed_path is not None: self.load(precomputed_path)
    def compute_for_pair(self, dataset_name, model_name, configs, performances):
        if len(configs) != len(performances): raise ValueError("Configuration and CQ counts must match")
        y = np.asarray(performances, dtype=float)
        if not np.isfinite(y).all() or (y < 0).any(): raise ValueError("Historical CQ must be finite and nonnegative")
        if len(configs) < 5 or np.ptp(y) == 0: return self._get_all_hp_names(model_name)
        df = pd.DataFrame(configs); excluded={"label","dataset","model","fold_index","random_state","error_msg"}
        cols=[c for c in df.columns if c not in excluded]
        blocks=[]; owners=[]
        for name in cols:
            col=df[name]
            if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
                numeric=pd.to_numeric(col).astype(float)
                if np.isinf(numeric).any(): raise ValueError(f"Nonfinite historical parameter: {name}")
                block=numeric.fillna(numeric.median() if numeric.notna().any() else 0.).to_numpy().reshape(-1,1)
                if numeric.isna().any(): block=np.column_stack([block,numeric.isna().to_numpy(float)])
            else:
                block=pd.get_dummies(col.map(lambda v:f"{type(v).__name__}:{v!r}"),dtype=float).to_numpy()
            blocks.append(block); owners.extend([name]*block.shape[1])
        rf=RandomForestRegressor(n_estimators=self.rf_n_estimators,random_state=self.random_state).fit(np.column_stack(blocks),y)
        imp=dict.fromkeys(cols,0.)
        for name,value in zip(owners,rf.feature_importances_): imp[name]+=float(value)
        maximum=max(imp.values())
        if maximum==0: return self._get_all_hp_names(model_name)
        result=[n for n in cols if imp[n] > self.theta_ratio*maximum]
        return result or [max(imp,key=imp.get)]
    def compute_all(self, all_data):
        for key, rows in all_data.items():
            if ":::" not in key: continue
            ds,alg=key.split(":::",1); clean=[]; scores=[]
            for row in rows:
                if row.get("label") is not None: scores.append(float(row["label"])); clean.append({k:v for k,v in row.items() if k!="label"})
            self._data[key]=self.compute_for_pair(ds,alg,clean,scores) if clean else []
        return self
    def get_important_hps(self, ds, alg): return self._data.get(f"{ds}:::{alg}")
    def has_pair(self, ds, alg): return f"{ds}:::{alg}" in self._data
    def load(self,path):
        with open(path,"rb") as f: self._data=pickle.load(f)
        return self
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f: pickle.dump(self._data, f, protocol=pickle.HIGHEST_PROTOCOL)
        return self
    def _get_all_hp_names(self, model_name):
        if model_name not in _SUBSPACE_BUILDERS: return []
        return list(_build_model_subspace(model_name, 'classification').keys())


def _fingerprint(config):
    return hashlib.sha256(repr(sorted(dict(config).items())).encode()).hexdigest()


@dataclass
class Individual:
    config: Configuration
    fitness: Optional[float] = None


def _mutable_cardinality(cs, names) -> int:
    """Estimate the number of distinct values the mutable set can express.

    The historical priority mask can collapse to a single binary parameter
    (e.g. only ``lightgbm__extra_trees``).  Two unique configurations cannot
    fill a 50- or 100-trial budget, so we use this estimate to detect and
    repair that degeneration instead of silently stopping after two trials.
    """
    total = 1
    for name in names:
        hp = cs[name]
        if isinstance(hp, CategoricalHyperparameter):
            total *= max(1, len(hp.choices))
        elif isinstance(hp, UniformIntegerHyperparameter):
            total *= max(1, int(hp.upper) - int(hp.lower) + 1)
        elif isinstance(hp, UniformFloatHyperparameter):
            total *= 1000
        if total >= 1_000_000:
            return total
    return total


def _legal_configuration(cs, values):
    """Fill conditional defaults, then validate only the active configuration."""
    try:
        return Configuration(cs, values=values)
    except ValueError:
        pass  # Partial configurations still need defaults and inactive-value removal.
    complete = {hp.name: hp.default_value for hp in cs.values()}
    complete.update(values)
    unknown = set(complete) - set(cs.keys())
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {sorted(unknown)}")
    config = deactivate_inactive_hyperparameters(complete, cs)
    cs.check_configuration(config)
    return config


class GAHPO:
    def __init__(self, cs, cfg, seed=42, fixed_algorithm=None, baseline_config=None, mutable_hps=None):
        self.cs=cs; self.cfg=cfg; self.rng=random.Random(seed); self.population=[]; self.index=0
        self.np_rng = np.random.RandomState(seed)
        self.fixed_algorithm = fixed_algorithm
        self.baseline = {hp.name: hp.default_value for hp in cs.values()}
        if baseline_config is not None:
            self.baseline.update(dict(baseline_config))
        if fixed_algorithm is not None:
            self.baseline['__choice__'] = fixed_algorithm
        eligible = {name for name in cs.keys() if name != '__choice__' and
                    (fixed_algorithm is None or name.startswith(fixed_algorithm + '__'))}
        self.mutable_hps = eligible if mutable_hps is None else set(mutable_hps)
        if not self.mutable_hps <= eligible:
            raise ValueError('Priority mask contains parameters outside the selected algorithm')
    def _configuration(self, values):
        merged = dict(self.baseline)
        merged.update({name: value for name, value in values.items() if name in self.mutable_hps})
        return _legal_configuration(self.cs, merged)
    def _sample(self):
        for _ in range(100):
            values = {}
            for name in sorted(self.mutable_hps):
                hp = self.cs[name]
                if isinstance(hp, Constant):
                    values[name] = hp.default_value
                else:
                    values[name] = hp.sample(self.np_rng)
            try:
                return self._configuration(values)
            except ValueError:
                continue  # A sampled combination may violate a forbidden clause.
        return self._configuration({})
    def initialize_population(self, seed_config=None):
        values=[]
        if seed_config is not None:
            self.cs.check_configuration(seed_config)
            if dict(self._configuration(dict(seed_config))) != dict(seed_config):
                raise ValueError('Historical seed does not match the fixed baseline')
            values.append(seed_config)
            for _ in range(max(0,int(self.cfg.population_size*self.cfg.init_from_history_ratio)-1)): values.append(self._mutate(seed_config))
        while len(values)<self.cfg.population_size: values.append(self._sample())
        self.population=[Individual(c) for c in values]; self.index=0; return values
    def next(self):
        if self.index>=len(self.population): return None
        c=self.population[self.index].config; self.index+=1; return c
    def tell(self, fitness):
        self.population[self.index-1].fitness=fitness
    def evolve(self):
        valid=[i for i in self.population if i.fitness is not None and np.isfinite(i.fitness)]
        if not valid: raise StopIteration("no finite GA parents")
        valid.sort(key=lambda i:i.fitness,reverse=True); elite=max(1,int(self.cfg.population_size*self.cfg.elite_ratio))
        new=[Individual(Configuration(self.cs, values=dict(i.config)), i.fitness) for i in valid[:elite]]
        while len(new)<self.cfg.population_size:
            p1=self._tournament(valid).config; p2=self._tournament(valid).config
            child=self._crossover(p1,p2); child=self._mutate(child); new.append(Individual(child))
        self.population=new; self.index=0; return [i.config for i in new]
    def _tournament(self, valid): return max(self.rng.sample(valid,min(self.cfg.tournament_size,len(valid))),key=lambda i:i.fitness)
    def _crossover(self,a,b):
        if self.rng.random()>self.cfg.crossover_prob:return Configuration(self.cs, values=dict(a))
        vals=dict(a); other=dict(b)
        for name in sorted(self.mutable_hps):
            if self.rng.random()<.5:
                vals[name] = other.get(name, self.baseline[name])
        try:return self._configuration(vals)
        except ValueError:return Configuration(self.cs, values=dict(a))
    def _mutate(self,c):
        if self.rng.random()>self.cfg.mutation_prob:return Configuration(self.cs, values=dict(c))
        vals=dict(c)
        for name in sorted(self.mutable_hps):
            hp = self.cs[name]
            if isinstance(hp, Constant):
                continue
            if self.rng.random()>.3: continue
            vals[name]=hp.sample(self.np_rng)
        try:return self._configuration(vals)
        except ValueError:return Configuration(self.cs, values=dict(c))


@dataclass
class GAConfig:
    population_size:int=20; n_generations:int=20; tournament_size:int=3; crossover_prob:float=.8; mutation_prob:float=.2; elite_ratio:float=.1; init_from_history_ratio:float=.6; priority_theta_ratio:float=.3


@dataclass
class AutoCASH(HPO):
    raw_training_data: Optional[tuple] = None
    selected_algorithm: Optional[str] = None
    # 来自 Config/methods/ac.yaml 的 method_options。
    ga: Optional[dict] = None
    priority_theta_ratio: float = 0.3
    rf_n_estimators: int = 100
    _initialized: bool=False; _ga_done: bool=False; _predicted_algorithm:Optional[str]=None; _pruned_cs:Optional[ConfigurationSpace]=None; _ga:Optional[GAHPO]=None
    _pending: list=field(default_factory=list); _generation:int=0; _attempts:int=0; _refill_attempts:int=0; _fitness_cache:dict=field(default_factory=dict); _best_fitness:float=-float('inf'); _seen:set=field(default_factory=set); diagnostics:dict=field(default_factory=dict)
    def __post_init__(self):
        ga_values = dict(self.ga or {})
        population = ga_values.pop("population_size", None)
        generations = ga_values.pop("n_generations", None)
        if population is None:
            population = min(10, max(1, self.exp_config.max_iterations))
        if generations is None:
            generations = max(1, self.exp_config.max_iterations // max(1, population))
        self._ga_config = GAConfig(
            population_size=int(population), n_generations=int(generations), **ga_values,
        )
    def ask(self):
        self._ensure_ready()
        while True:
            if self._attempts >= self.exp_config.max_iterations:
                self._ga_done=True; raise StopIteration('AC attempt budget exhausted')
            if self._pending:
                c=self._pending.pop(0); fp=_fingerprint(c)
                if fp not in self._seen:
                    self._seen.add(fp); self._attempts += 1
                    return TrialInfo(c,seed=self.exp_config.random_state)
                continue
            if not self._ga_done and self._generation < self._ga_config.n_generations:
                if self._generation:
                    try:
                        self._ga.evolve()
                    except StopIteration:
                        # No finite parents: keep the budget usable instead of
                        # returning 2 trials on a dataset where the GA collapsed.
                        self._ga_done=True
                        self.diagnostics['exhaustion']='no finite GA parents'
                        self.diagnostics['budget_fallback'] = (
                            'random refill with the selected algorithm after GA parent exhaustion'
                        )
                if not self._ga_done:
                    for individual in self._ga.population:
                        fp = _fingerprint(individual.config)
                        if fp in self._fitness_cache: individual.fitness = self._fitness_cache[fp]
                    self._pending=list(i.config for i in self._ga.population); self._generation+=1
                    continue
            if not self._ga_done:
                self._ga_done=True
                self.diagnostics['budget_fallback'] = (
                    'GA generations exhausted; random refill with the selected algorithm'
                )
            # Refill from the selected algorithm's subspace (not the full model
            # space): AC's meta-learner still chooses one algorithm per dataset.
            config = self._ga._sample()
            fp = _fingerprint(config)
            if fp in self._seen:
                self._refill_attempts += 1
                if self._refill_attempts > max(1000, self.exp_config.max_iterations * 20):
                    raise StopIteration('AC candidate space exhausted during refill')
                continue
            self._seen.add(fp); self._attempts += 1
            return TrialInfo(config, seed=self.exp_config.random_state)
    def tell(self, info, value, save=True):
        if self._ga_done:
            return
        fitness = -float(value.cost) if value.status == "SUCCESS" and np.isfinite(value.cost) else -float("inf")
        if self._ga:
            wanted = _fingerprint(info.config)
            cached = self._fitness_cache.get(wanted)
            if cached is not None: fitness = cached
            else: self._fitness_cache[wanted] = fitness
            for individual in self._ga.population:
                if _fingerprint(individual.config) == wanted and individual.fitness is None:
                    individual.fitness = fitness
        if np.isfinite(fitness):
            self._best_fitness = max(self._best_fitness, fitness)
    def _ensure_ready(self):
        if self._initialized:return
        if self.exp_config.task_type not in (None,"auto","classification"): raise ValueError("AutoCASH supports classification only")
        if not self.raw_training_data: raise RuntimeError("AC requires raw_training_data")
        path=self._resolve_assets(self.exp_config.ac_assets_path)
        self.diagnostics["asset_version"]=path.name
        manifest=self._load_manifest(path)
        if manifest.get("task_type")!="classification": raise ValueError("Incompatible AC asset task")
        from baselines.hpo.ac_repro.build_kb import dataset_family
        targets = {Path(value).stem for value in (
            getattr(self.exp_config, 'dataset', None),
            getattr(self.exp_config, 'csv_path', None),
        ) if value}
        if not targets:
            raise ValueError('AC requires target dataset identity for leakage checks')
        overrides = manifest.get('family_overrides', {})
        training_names = [str(name) for name in manifest.get('training_datasets', [])]
        histories = {Path(name).stem.casefold() for name in training_names}
        families = {dataset_family(name, overrides) for name in training_names}
        families.update(manifest.get('training_families', []))
        overlap = [name for name in targets
                   if name.casefold() in histories or dataset_family(name, overrides) in families]
        if overlap:
            if not getattr(self.exp_config, 'allow_target_overlap', False):
                raise ValueError('AC target dataset or family overlaps asset training data')
            self.diagnostics['target_leakage_check'] = 'overridden_target_overlap'
            self.diagnostics['leaked_targets'] = sorted(overlap)
            # 即使显式放行，也不拿目标自身（或同族数据集）的历史配置当 GA 种子。
            blocked = {name.casefold() for name in overlap}
            blocked_families = {dataset_family(name, overrides) for name in overlap}
            training_names = [name for name in training_names
                              if name.casefold() not in blocked
                              and dataset_family(name, overrides) not in blocked_families]
        else:
            self.diagnostics['target_leakage_check'] = 'passed_dataset_and_family'
        X,y=self.raw_training_data; meta=compute_meta_features(X,y)
        learner=RFMetaLearner(path/'meta_learner.pkl'); probs=learner.predict_proba([meta[n] for n in META_FEATURE_NAMES])
        choices=set(self.cs.get_hyperparameter('__choice__').choices)
        histories=set(training_names)
        labels=set(probs) & choices
        if not labels: raise ValueError("No compatible RF algorithm label")
        alg=max(labels,key=probs.get); self._predicted_algorithm=alg; self.diagnostics['selected_algorithm']=alg
        self._pruned_cs=self.cs
        seed=self._transfer_seed(path,meta,alg,histories)
        ga_seed = derive_dataset_seed(self.exp_config.random_state, self.exp_config.dataset)
        priority = PotentialPriority(theta_ratio=self.priority_theta_ratio,
                                     random_state=ga_seed,
                                     precomputed_path=path/'select_features.pkl',
                                     rf_n_estimators=self.rf_n_estimators)
        if not isinstance(priority._data, dict):
            raise ValueError('Malformed priority asset: expected a pair mapping')
        mutable = priority.get_important_hps(self.diagnostics.get('neighbor', ''), alg)
        if mutable is None:
            mutable = [name for name in self.cs.keys() if name.startswith(alg + '__')]
            self.diagnostics['priority_fallback'] = 'No priority pair; all selected-algorithm HPs are mutable'
        else:
            if not isinstance(mutable, (list, tuple)) or not all(isinstance(n, str) for n in mutable):
                raise ValueError('Malformed priority mask: expected parameter names')
            mutable = [alg + '__' + name for name in mutable]
        unknown = [name for name in mutable if name not in self.cs.keys()]
        if unknown:
            raise ValueError(f'Priority mask contains unknown parameters: {sorted(unknown)}')
        mutable = [name for name in mutable
                   if not isinstance(self.cs[name], Constant)]
        estimated = _mutable_cardinality(self.cs, mutable)
        if estimated < self.exp_config.max_iterations:
            selected = sorted(
                name for name in self.cs.keys()
                if name.startswith(alg + '__')
                and not isinstance(self.cs[name], Constant)
            )
            self.diagnostics['priority_expansion'] = {
                'reason': 'estimated mutable cardinality below trial budget',
                'budget': int(self.exp_config.max_iterations),
                'estimated_before': int(estimated),
                'original': sorted(mutable),
                'expanded_to': selected,
            }
            mutable = selected
        self.diagnostics['mutable_hps'] = sorted(mutable)
        self._ga=GAHPO(self.cs,self._ga_config,ga_seed, alg, seed, mutable); self._ga.initialize_population(seed)
        self.diagnostics['seed_hit']=seed is not None; self._initialized=True
    def _resolve_assets(self, raw):
        p=Path(raw) if raw else ROOT
        from baselines.hpo.ac_repro.build_kb import resolve_assets, validate_assets
        p=Path(resolve_assets(p))
        validate_assets(p)
        if not all((p/f).exists() for f in ASSET_FILES): raise FileNotFoundError(f"Missing AC assets in {p}")
        return p
    def _load_manifest(self,p):
        for name in ('manifest.json','manifest.yaml'):
            if (p/name).exists():
                import json
                return json.loads((p/name).read_text())
        raise FileNotFoundError(f"Missing AC manifest in {p}")
    def _transfer_seed(self,p,meta,alg,histories):
        mf=pd.read_csv(p/'meta_features.csv')
        with open(p/'all_data.pkl','rb') as f:data=pickle.load(f)
        legal = {}
        for ds in mf.dataset.astype(str):
            if ds not in histories: continue
            rows=[]
            for row in data.get(f"{ds}:::{alg}",[]):
                if row.get('label') is None or not np.isfinite(float(row['label'])): continue
                values={'__choice__': alg}
                for key, value in row.items():
                    if key in ('label', 'dataset', 'model') or key.startswith('_'): continue
                    values[key if key.startswith(alg + '__') else alg + '__' + key] = value
                try: rows.append((_legal_configuration(self.cs, values), float(row['label'])))
                except (TypeError, ValueError): continue
            if rows: legal[ds] = rows
        mf=mf[mf.dataset.astype(str).isin(legal)]
        if mf.empty:
            self.diagnostics['seed_fallback'] = 'No legal historical configuration for selected algorithm'
            return None
        vec=np.array([meta[n] for n in META_FEATURE_NAMES]); distances=((mf[META_FEATURE_NAMES].to_numpy(float)-vec)**2).sum(1)
        ds=str(mf.iloc[int(np.argmin(distances))].dataset)
        row=max(legal[ds],key=lambda item:item[1])[0]
        self.diagnostics['neighbor']=ds
        self.diagnostics['seed_source']='legal historical best'
        return row
    @property
    def predicted_algorithm(self):return self._predicted_algorithm
    @property
    def best_fitness(self):return self._best_fitness
    @property
    def pruned_space(self):return self._pruned_cs
