"""Knowledge-guided local/GP-EI helpers for V11 (copied kernel/encoder ideas from LB-MCTS)."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    NormalFloatHyperparameter,
    NormalIntegerHyperparameter,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Hyperparameter, Kernel, Matern


class AlgoEncoder:
    """Encode one family's active parameters as numeric+ordinal vector."""

    def __init__(self, cs, family: str):
        self.cs = cs
        self.family = str(family)
        prefix = self.family + "__"
        self.hps = []
        for hp in cs.values():
            name = str(hp.name)
            if not name.startswith(prefix) or name.endswith("_mode"):
                continue
            if isinstance(hp, Constant):
                continue
            self.hps.append(hp)
        self.hps.sort(key=lambda hp: hp.name)
        self.num_hps = [hp for hp in self.hps
                        if hasattr(hp, "lower") and hasattr(hp, "upper")
                        and not hasattr(hp, "choices")]
        self.cat_hps = [hp for hp in self.hps if hasattr(hp, "choices")]
        self.n_num = len(self.num_hps)
        self.n_cat = len(self.cat_hps)

    @property
    def dim(self) -> int:
        return max(1, len(self.hps))

    @staticmethod
    def _encode(hp, value) -> float:
        if hasattr(hp, "choices"):
            choices = list(hp.choices)
            count = len(choices)
            if count <= 1:
                return 0.0
            idx = next((i for i, c in enumerate(choices)
                        if c == value or str(c) == str(value)), 0)
            return float(idx) / float(count - 1)
        if hasattr(hp, "lower") and hasattr(hp, "upper"):
            lower, upper = float(hp.lower), float(hp.upper)
            if upper <= lower:
                return 0.0
            try:
                v = float(value)
            except (TypeError, ValueError):
                v = float(hp.default_value)
            if getattr(hp, "log", False) and lower > 0 and v > 0:
                return float(np.clip(
                    (math.log(v) - math.log(lower)) /
                    (math.log(upper) - math.log(lower)), 0.0, 1.0))
            return float(np.clip((v - lower) / (upper - lower), 0.0, 1.0))
        return 0.0

    @staticmethod
    def _encode_cat(hp, value) -> float:
        choices = list(hp.choices)
        if len(choices) <= 1:
            return 0.0
        return float(next((i for i, c in enumerate(choices)
                           if c == value or str(c) == str(value)), 0))

    def transform(self, configs, mixed: bool = True) -> np.ndarray:
        if isinstance(configs, Mapping):
            configs = [configs]
        rows = []
        for cfg in configs:
            values = dict(cfg)
            row: list[float] = []
            if mixed:
                for hp in self.num_hps:
                    row.append(self._encode(hp, values.get(hp.name, hp.default_value)))
                for hp in self.cat_hps:
                    row.append(self._encode_cat(hp, values.get(hp.name, hp.default_value)))
            else:
                for hp in self.hps:
                    row.append(self._encode(hp, values.get(hp.name, hp.default_value)))
            rows.append(row or [0.0])
        return np.asarray(rows, dtype=float)


class MixedKernel(Kernel):
    """Matern-5/2 (numeric) x Hamming (categorical) product kernel."""

    def __init__(self, n_num: int, n_cat: int, nu: float = 2.5,
                 matern_length_scale: float = 1.0,
                 hamming_length_scale: float = 1.0,
                 length_scale_bounds=(1e-2, 1e3)):
        self.n_num = int(n_num)
        self.n_cat = int(n_cat)
        self.nu = float(nu)
        self.matern_length_scale = float(matern_length_scale)
        self.hamming_length_scale = float(hamming_length_scale)
        self.length_scale_bounds = length_scale_bounds

    def get_params(self, deep=True):
        return {
            "n_num": self.n_num, "n_cat": self.n_cat, "nu": self.nu,
            "matern_length_scale": self.matern_length_scale,
            "hamming_length_scale": self.hamming_length_scale,
            "length_scale_bounds": self.length_scale_bounds,
        }

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    @property
    def hyperparameters(self):
        return [
            Hyperparameter("matern_length_scale", "numeric", self.length_scale_bounds),
            Hyperparameter("hamming_length_scale", "numeric", self.length_scale_bounds),
        ]

    def __call__(self, X, Y=None, eval_gradient=False):
        Y_was_none = Y is None
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Y = X if Y is None else np.atleast_2d(np.asarray(Y, dtype=float))
        n, m = X.shape[0], Y.shape[0]
        Xn, Xc = X[:, :self.n_num], X[:, self.n_num:]
        Yn, Yc = Y[:, :self.n_num], Y[:, self.n_num:]
        if self.n_num > 0:
            matern = Matern(length_scale=self.matern_length_scale, nu=self.nu,
                            length_scale_bounds=self.length_scale_bounds)
            if eval_gradient:
                Km, dKm = matern(Xn, None if Y_was_none else Yn, eval_gradient=True)
                dKm = dKm[..., 0]
            else:
                Km = matern(Xn, Yn)
                dKm = np.zeros((n, m))
        else:
            Km = np.ones((n, m))
            dKm = np.zeros((n, m))
        if self.n_cat > 0:
            distance = np.mean(Xc[:, None, :] != Yc[None, :, :], axis=2, dtype=float)
            scale = max(self.hamming_length_scale, 1e-12)
            Kh = np.exp(-distance / scale)
            dKh = Kh * distance / scale if eval_gradient else np.zeros((n, m))
        else:
            Kh = np.ones((n, m))
            dKh = np.zeros((n, m))
        K = Km * Kh
        if not eval_gradient:
            return K
        grad = np.stack([dKm * Kh, Km * dKh], axis=-1)
        return K, grad

    def diag(self, X):
        return np.ones(np.atleast_2d(X).shape[0])

    def is_stationary(self):
        return False


def fit_family_gp(cs, family: str, rows: Sequence[Mapping[str, Any]],
                  *, alpha: float = 1e-3, seed: int = 42):
    """Fit a mixed-kernel GP on successful family observations (perf=-cost)."""
    good = []
    for row in rows:
        if str(row.get("family") or "") != family:
            continue
        if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
            continue
        try:
            cost = float(row.get("cost"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(cost):
            continue
        good.append(row)
    if len(good) < 2:
        return None, None, None
    encoder = AlgoEncoder(cs, family)
    try:
        X = encoder.transform([row.get("config") or {} for row in good], mixed=True)
        y = np.asarray([-float(row["cost"]) for row in good], dtype=float)
    except Exception:
        return None, None, None
    if not np.all(np.isfinite(y)) or float(np.ptp(y)) <= 1e-12:
        return None, None, None
    if (encoder.n_num + encoder.n_cat) <= 0:
        kernel = Matern(nu=2.5)
    else:
        kernel = MixedKernel(n_num=encoder.n_num, n_cat=encoder.n_cat,
                             nu=2.5, hamming_length_scale=1.0)
    try:
        gp = GaussianProcessRegressor(
            kernel=kernel, alpha=float(alpha), normalize_y=True,
            n_restarts_optimizer=0, random_state=int(seed),
        ).fit(X, y)
    except Exception:
        return None, None, None
    return gp, y, encoder


def ei_pick(gp, y, encoder: AlgoEncoder, configs: Sequence[Mapping[str, Any]]) -> int | None:
    """Return index of max EI candidate among valid config dicts."""
    if gp is None or y is None or not configs:
        return None
    try:
        Xc = encoder.transform(configs, mixed=True)
        mu, std = gp.predict(Xc, return_std=True)
    except Exception:
        return None
    mu = np.asarray(mu, dtype=float).ravel()
    std = np.asarray(std, dtype=float).ravel()
    if not np.any(np.isfinite(mu)):
        return None
    best = float(np.max(y))
    sigma = np.where(np.isfinite(std) & (std > 1e-12), std, 1e-12)
    z = (mu - best) / sigma
    ei = (mu - best) * norm.cdf(z) + sigma * norm.pdf(z)
    ei = np.where(np.isfinite(ei), ei, -math.inf)
    if not np.any(np.isfinite(ei)):
        return None
    return int(np.nanargmax(ei))


def local_configs(cs, family: str, base_config: Mapping[str, Any],
                  rng: np.random.Generator, count: int = 24,
                  radius: float = 0.20) -> list[dict]:
    """Generate valid local perturbations around ``base_config`` in the family."""
    from . import qg_instantiate as _QG
    prefix = family + "__"
    hps = [hp for hp in cs.values()
           if str(hp.name).startswith(prefix)
           and not str(hp.name).endswith("_mode")
           and not isinstance(hp, Constant)]
    if not hps:
        return []
    short: dict[str, Any] = {}
    for hp in hps:
        if hp.name in base_config:
            short[hp.name[len(prefix):]] = base_config[hp.name]
    out: list[dict] = []
    seen: set[str] = set()
    for _ in range(max(1, count) * 4):
        if len(out) >= count:
            break
        values = dict(short)
        k = 1 if len(hps) == 1 else int(rng.choice([1, 1, 2]))
        indices = rng.choice(len(hps), size=min(k, len(hps)), replace=False)
        for idx in np.atleast_1d(indices):
            hp = hps[int(idx)]
            short_name = hp.name[len(prefix):]
            current = values.get(short_name, getattr(hp, "default_value", None))
            if hasattr(hp, "choices"):
                choices = [c for c in hp.choices
                           if str(c) != str(current) and c != current]
                if choices:
                    values[short_name] = choices[int(rng.integers(len(choices)))]
                continue
            if not (hasattr(hp, "lower") and hasattr(hp, "upper")):
                continue
            lower, upper = float(hp.lower), float(hp.upper)
            if upper <= lower:
                continue
            try:
                cur = float(current)
            except (TypeError, ValueError):
                cur = float(getattr(hp, "default_value", lower))
            norm_cur = AlgoEncoder._encode(hp, cur)
            target = float(np.clip(norm_cur + rng.uniform(-radius, radius), 0.0, 1.0))
            if getattr(hp, "log", False) and lower > 0:
                val = math.exp(math.log(lower) + target * (math.log(upper) - math.log(lower)))
            else:
                val = lower + target * (upper - lower)
            if isinstance(hp, (UniformIntegerHyperparameter,
                               NormalIntegerHyperparameter)):
                val = int(round(val))
            else:
                val = float(val)
            values[short_name] = val
        try:
            cfg, errors = _QG.build_config(cs, family, values)
        except Exception:
            cfg, errors = None, ["build failed"]
        if errors or cfg is None:
            continue
        import json
        key = json.dumps(dict(cfg), sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(cfg))
    return out
