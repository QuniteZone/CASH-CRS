"""
HPO 工厂 - 根据名称动态加载 HPO 方法。
"""

from __future__ import annotations

import dataclasses

from ConfigSpace import ConfigurationSpace

from baselines.core.history import TrialHistory
from baselines.core.types import ExperimentConfig
from baselines.hpo.base import HPO

_ALIASES = {
    "random": "RS",
    "bayesianoptimization": "BO",
    "hyperband": "HB",
    "autocash": "AC",
    "automhs_gpt": "AMG",
    "actr": "ACTR",
    "autoctr": "ACTR",
    "llm_cash": "LLMCASH",
    "llm-cash": "LLMCASH",
    "llmcash": "LLMCASH",
    "cash-crs": "CASH-CRS",
    "cash_crs": "CASH-CRS",
    "cashcrs": "CASH-CRS",
    "kt-cash": "KT-CASH",
    "kt_cash": "KT-CASH",
    "ktcash": "KT-CASH",
    "ktg-cash": "KTG-CASH",
    "ktg_cash": "KTG-CASH",
    "ktgcash": "KTG-CASH",
    "qg-cash": "QG-CASH",
    "qg_cash": "QG-CASH",
    "qgcash": "QG-CASH",
    "qgen-cash": "QG-CASH",
    "qgen_cash": "QG-CASH",
    "qg-cash-v2": "QG-CASH-V2",
    "qg_cash_v2": "QG-CASH-V2",
    "qgcashv2": "QG-CASH-V2",
    "qgen-cash-v2": "QG-CASH-V2",
    "kamg-cash": "KAMG-CASH",
    "kamg_cash": "KAMG-CASH",
    "kamgcash": "KAMG-CASH",
    "kamg-cash-v8": "KAMG-CASH-V8",
    "kamg_cash_v8": "KAMG-CASH-V8",
    "kamgcashv8": "KAMG-CASH-V8",
    "kamg-cash-8": "KAMG-CASH-V8",
    "cash-crs-kamg-v9": "CASH-CRS-KAMG-V9",
    "cash_crs_kamg_v9": "CASH-CRS-KAMG-V9",
    "cashcrskamgv9": "CASH-CRS-KAMG-V9",
    "cash-crs-kamg": "CASH-CRS-KAMG-V9",
    "cash_crs_kamg": "CASH-CRS-KAMG-V9",
    "cash-crs-kamg-v10": "CASH-CRS-KAMG-V10",
    "cash_crs_kamg_v10": "CASH-CRS-KAMG-V10",
    "cashcrskamgv10": "CASH-CRS-KAMG-V10",
    "cash-crs-kamg-v11": "CASH-CRS-KAMG-V11",
    "cash_crs_kamg_v11": "CASH-CRS-KAMG-V11",
    "cashcrskamgv11": "CASH-CRS-KAMG-V11",
    "krg-cash": "KRG-CASH",
    "krg_cash": "KRG-CASH",
    "krgcash": "KRG-CASH",
    "lb-mcts": "LB-MCTS",
    "lb_mcts": "LB-MCTS",
    "lbmcts": "LB-MCTS",
}


def _constructor_options(cls, options: dict | None) -> dict:
    """只保留目标 dataclass 的 init 字段，忽略配置层专用键。

    测试中可能把目标类替换成 mock；此时无法枚举 dataclass 字段，原样转发，
    避免静默丢弃调用方显式传入的参数。
    """
    options = dict(options or {})
    if not dataclasses.is_dataclass(cls):
        return options
    allowed = {
        field.name for field in dataclasses.fields(cls) if field.init
    }
    return {key: value for key, value in options.items() if key in allowed}


def load_hpo_method(
    method_name: str,
    history: TrialHistory,
    cs: ConfigurationSpace,
    exp_config: ExperimentConfig,
    training_data: tuple | None = None,
    *,
    llm_cash_options: dict | None = None,
    cash_crs_options: dict | None = None,
    raw_training_data: tuple | None = None,
) -> HPO:
    """工厂函数：根据名称实例化 HPO 方法。

    支持别名:
        "random" / "RS"           → 随机搜索 (Random Search)
        "bo" / "bayesianoptimization" / "BO"  → 贝叶斯优化 (Bayesian Optimization)
        "hb" / "hyperband" / "HB"            → Hyperband
        "ac" / "autocash" / "AC"             → AutoCASH（元学习算法选择 + 空间剪枝）
        "amg" / "automhs_gpt" / "AMG"        → AutoMHS-GPT（GPT 推荐）
        "actr" / "autoctr" / "ACTR"          → AutoCTR（元学习 CASH）
        "llm_cash" / "llmcash" / "LLMCASH"   → LLM-CASH（LLM 上下文内元学习）

    ``llm_cash_options`` 将历史池、只读知识库参数及模式显式传给 LLMCASH。
    未指定的选项沿用该类及模块默认值；其他方法不接受此参数。
    """
    resolved = _ALIASES.get(method_name, method_name)
    if llm_cash_options is not None and resolved != "LLMCASH":
        raise ValueError("llm_cash_options 仅适用于 LLMCASH")

    if cash_crs_options is not None and resolved != "CASH-CRS":
        raise ValueError("cash_crs_options 仅适用于 CASH-CRS")
    method_options = dict(getattr(exp_config, "method_options", None) or {})

    if resolved == "LB-MCTS":
        from importlib import import_module
        options = dict(method_options)
        options.pop("config", None)
        cls = import_module("baselines.hpo.LB-MCTS").LBMCTS
        return cls(history=history, cs=cs, exp_config=exp_config,
                   training_data=training_data,
                   **_constructor_options(cls, options))
    if resolved == "CASH-CRS":
        from importlib import import_module
        options = dict(method_options)
        options.update(cash_crs_options or {})
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("baselines.hpo.CASH-CRS").CASHCRS
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "KT-CASH":
        from importlib import import_module
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("baselines.hpo.KT-CASH").KTCASH
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "KTG-CASH":
        from importlib import import_module
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        # v6 两阶段引擎由 second_stage.engine 选择；不写这个键时行为与
        # P7'@100 逐位相同（仍加载原来的 KTGCASH）。
        engine = str(
            ((options.get("config") or {}).get("second_stage") or {}).get("engine")
            or "").strip().lower()
        if engine == "v6":
            cls = import_module("baselines.hpo.KTG-CASH-v6").KTGV6
        elif engine in {"", "p7"}:
            cls = import_module("baselines.hpo.KTG-CASH").KTGCASH
        else:
            raise ValueError(
                f"未知的 second_stage.engine={engine!r}；可选 'v6' 或留空")
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "QG-CASH":
        from importlib import import_module
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("baselines.hpo.QG-CASH").QGCASH
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "QG-CASH-V2":
        from importlib import import_module
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("baselines.hpo.QG-CASH-v2").QGCASHV2
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "KAMG-CASH":
        from importlib import import_module
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("baselines.hpo.KAMG-CASH").KAMGCASH
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "KAMG-CASH-V8":
        from importlib import import_module
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("baselines.hpo.KAMG-CASH-v8").KAMGCASHV8
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "KRG-CASH":
        from importlib import import_module
        import sys
        from pathlib import Path
        method_dir = Path(__file__).resolve().parents[3] / "KRG-CASH"
        if str(method_dir) not in sys.path:
            sys.path.insert(0, str(method_dir))
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        cls = import_module("krg_cash.optimizer").KRGCASH
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved in {"CASH-CRS-KAMG-V9", "CASH-CRS-KAMG-V10", "CASH-CRS-KAMG-V11"}:
        from importlib import import_module
        options = dict(method_options)
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入")
        if resolved == "CASH-CRS-KAMG-V9":
            pkg, attr = "baselines.hpo.CASH-CRS-KAMG-v9", "CASHCRSKAMGV9"
        elif resolved == "CASH-CRS-KAMG-V10":
            pkg, attr = "baselines.hpo.CASH-CRS-KAMG-v10", "CASHCRSKAMGV10"
        else:
            pkg, attr = "baselines.hpo.CASH-CRS-KAMG-v11", "CASHCRSKAMGV11"
        cls = getattr(import_module(pkg), attr)
        return cls(history=history, cs=cs, exp_config=exp_config,
                   raw_training_data=raw_training_data,
                   **_constructor_options(cls, options))
    if resolved == "RS":
        from baselines.hpo.rs import RandomSearch
        return RandomSearch(history=history, cs=cs, exp_config=exp_config)
    elif resolved == "BO":
        from baselines.hpo.bo import BayesianOptimization
        options = {
            "backend": "gp",
            "n_warmup": exp_config.bo_n_warmup,
            "kappa": exp_config.bo_kappa,
            "n_candidate_samples": 2000,
            "gp_kernel_nu": 2.5,
            "gp_alpha": 1e-3,
            "gp_n_restarts_optimizer": 2,
        }
        options.update({
            key: value for key, value in method_options.items() if key in options
        })
        return BayesianOptimization(
            history=history, cs=cs, exp_config=exp_config, **options,
        )
    elif resolved == "HB":
        from baselines.hpo.hb import Hyperband
        return Hyperband(history=history, cs=cs, exp_config=exp_config,
                         **_constructor_options(Hyperband, method_options))
    elif resolved == "AC":
        from baselines.hpo.ac import AutoCASH
        return AutoCASH(history=history, cs=cs, exp_config=exp_config,
                        raw_training_data=raw_training_data,
                        **_constructor_options(AutoCASH, method_options))
    elif resolved == "AMG":
        from baselines.hpo import amg
        return amg.AutoMHSGPT(
            history=history, cs=cs, exp_config=exp_config,
            training_data=training_data,
            temperature=method_options.get("temperature", amg.LLM_TEMPERATURE),
            gpt_version=(method_options.get("gpt_version")
                         or method_options.get("model")
                         or amg.LLM_MODEL_NAME),
            one_shot=bool(method_options.get("one_shot", False)),
            use_feedback=bool(method_options.get("use_feedback", False)),
        )
    elif resolved in ("ACTR",):
        from baselines.hpo.aCTR import AutoCTR
        return AutoCTR(history=history, cs=cs, exp_config=exp_config)
    elif resolved == "LLMCASH":
        from baselines.hpo.llm_cash import LLMCASH
        options = dict(method_options)
        # 兼容用户在 --set 中直接写 method_options.model=...
        if "model" in options and "llm_model" not in options:
            options["llm_model"] = options.pop("model")
        options.update(llm_cash_options or {})
        if "raw_training_data" in options:
            raise ValueError("raw_training_data 必须由 runner 传入，不能放入 llm_cash_options")
        return LLMCASH(history=history, cs=cs, exp_config=exp_config,
                       raw_training_data=raw_training_data,
                       **_constructor_options(LLMCASH, options))
    else:
        raise ValueError(
            f"Unknown HPO method '{method_name}'. "
            f"Available: RS, BO, HB, AC, AMG, ACTR, LLMCASH, CASH-CRS, "
            f"KT-CASH, KTG-CASH, QG-CASH, QG-CASH-V2, KAMG-CASH, "
            f"KAMG-CASH-V8, CASH-CRS-KAMG-V9, CASH-CRS-KAMG-V10, CASH-CRS-KAMG-V11, "
            f"KRG-CASH "
            f"(aliases: {list(_ALIASES.keys())})"
        )
