"""AutoMHS-GPT 适配：迭代 LLM 推荐，支持 one-shot 缓存。

与原文的区别：向提示词注入实验实际搜索空间；默认每轮独立推荐。
仅使用调用方提供的训练数据提取元特征，不读取 CSV 或推断任务类型。
推荐只能进行无歧义的表示转换；非法推荐从实际空间随机回退并记录原因。
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Optional

import numpy as np
import pandas as pd
from ConfigSpace import (
    Configuration, ConfigurationSpace, CategoricalHyperparameter,
    UniformFloatHyperparameter, UniformIntegerHyperparameter,
)
from ConfigSpace.util import deactivate_inactive_hyperparameters

from baselines.hpo.base import HPO
from baselines.core.types import ExperimentConfig, TrialInfo, TrialValue
from baselines.core.utils import get_logger

log = get_logger()

LLM_API_KEY = os.environ.get("AMG_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
# 默认不硬编码服务地址；正式运行由 config.configure_llm_module 注入实验配置顶层 llm 段的
# api_base。留空时 call 使用 OPENAI_BASE_URL 环境变量或 SDK 默认端点。
LLM_BASE_URL = ""
LLM_MODEL_NAME = "deepseek-flash"
LLM_TIMEOUT = 120
LLM_MAX_RETRIES = 3
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 32768


def _compute_meta_features(exp_config: ExperimentConfig, training_data=None) -> dict:
    """只统计训练分区；没有训练数据时仅提供名称和真实任务类型。"""
    meta = {"data_name": exp_config.dataset, "task_type": exp_config.task_type}
    if training_data is None:
        return meta
    X, y = training_data
    X_df = pd.DataFrame(X)
    y = pd.Series(np.asarray(y).reshape(-1))
    total = X_df.shape[1]
    numeric = X_df.select_dtypes(include=[np.number]).shape[1]
    categorical = X_df.select_dtypes(include=["object", "category"])
    counts = [categorical[c].nunique() for c in categorical]
    meta.update(mf4=float(numeric), mf6=numeric / total if total else 0.0,
                mf7=float(total), mf9=float(min(counts)) if counts else 0.0,
                mf13=float(max(counts)) if counts else 0.0)
    if exp_config.task_type == "regression":
        meta.update(mf_target_mean=float(y.mean()), mf_target_std=float(y.std()),
                    mf_target_min=float(y.min()), mf_target_max=float(y.max()))
    elif exp_config.task_type == "classification":
        props = y.value_counts(normalize=True)
        meta.update(mf0=float(y.nunique()), mf2=float(props.iloc[0]) if len(props) else 0.0)
    return meta


def _meta_to_prompt(meta: dict) -> str:
    labels = {
        "mf0": "Class number in target attribute",
        "mf2": "Maximum proportion of single class in target attribute",
        "mf_target_mean": "Target value mean", "mf_target_std": "Target value std",
        "mf_target_min": "Target value min", "mf_target_max": "Target value max",
        "mf4": "Number of numeric attributes", "mf6": "Proportion of numeric attributes",
        "mf7": "Total number of attributes",
        "mf9": "Class number in category attribute with the least classes",
        "mf13": "Class number in category attribute with the most classes",
    }
    lines = [f"dataset name: {meta['data_name']}", f"Task type: {meta['task_type']}"]
    lines.extend(f"{label}: {meta[key]}" for key, label in labels.items() if key in meta)
    if "mf7" not in meta:
        lines.append("Training data statistics unavailable.")
    return "\n".join(lines)


def _build_search_space_description(cs: ConfigurationSpace) -> str:
    """直接渲染实际空间，保留组合条件/禁止项的 ConfigSpace 语义。"""
    lines = ["Models: " + json.dumps(list(cs["__choice__"].choices))]
    lines.extend(str(hp) for hp in cs.values())
    lines.append("conditions (use parameters only when active):")
    lines.extend(str(cond) for cond in cs.get_conditions())
    lines.append("forbidden combinations:")
    lines.extend(str(clause) for clause in cs.forbidden_clauses)
    return "\n".join(lines)


def _call_llm(prompt: str, temperature: float = 0.7, model: Optional[str] = None) -> str:
    """调用 LLM API，保留原有超时和重试设置。"""
    from openai import OpenAI
    # 与 baselines.core.llm_client 相同的传输层兼容处理：openai>=3 使用的
    # httpx2 在解压部分 OpenAI 兼容中转站的响应时会报
    # "incorrect header check"（被包装成 APIConnectionError: Connection error.），
    # 显式要求不压缩即可。仅影响 HTTP 传输，不改变提示词、模型参数或重试逻辑。
    # 同样关闭 SDK 内置重试（max_retries=0），避免“外层 LLM_MAX_RETRIES 次 ×
    # SDK 默认 2 次”在真实网络错误时最多发出 9 次请求、造成重复计费。
    client_kwargs = {
        "api_key": LLM_API_KEY,
        "timeout": LLM_TIMEOUT,
        "max_retries": 0,
        "default_headers": {"Accept-Encoding": "identity"},
    }
    if LLM_BASE_URL:
        client_kwargs["base_url"] = LLM_BASE_URL
    extra_body = None
    extra_body_raw = os.environ.get("CASH_LLM_EXTRA_BODY_JSON", "").strip()
    if extra_body_raw:
        try:
            extra_body = json.loads(extra_body_raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"CASH_LLM_EXTRA_BODY_JSON 不是合法 JSON: {exc}") from exc
        if not isinstance(extra_body, dict):
            raise RuntimeError("CASH_LLM_EXTRA_BODY_JSON 必须是 JSON 对象")
    client = OpenAI(**client_kwargs)
    last_error = None
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            request_kwargs = {
                "model": model or LLM_MODEL_NAME,
                "messages": [
                    {"role": "system", "content": "You are an AutoML assistant. "
                     "Recommend diverse models and hyperparameters for tabular data. "
                     "Explore different algorithm families across different queries."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": LLM_MAX_TOKENS,
            }
            if extra_body is not None:
                request_kwargs["extra_body"] = extra_body
            completion = client.chat.completions.create(**request_kwargs)
            content = completion.choices[0].message.content or ""
            try:
                from baselines.core.llm_client import record_usage, _save_exchange
                record_usage(completion, model=model or LLM_MODEL_NAME,
                             prompt=prompt, max_tokens=LLM_MAX_TOKENS)
                _save_exchange(
                    "You are an AutoML assistant. Recommend diverse models and "
                    "hyperparameters for tabular data. Explore different algorithm "
                    "families across different queries.",
                    prompt, content, model or LLM_MODEL_NAME)
            except Exception:  # noqa: BLE001 - usage logging must not break AMG
                pass
            return content
        except Exception as exc:
            last_error = exc
            if attempt < LLM_MAX_RETRIES:
                time.sleep(2 ** attempt)
    raise RuntimeError(
        f"LLM call failed after {LLM_MAX_RETRIES} retries. "
        f"Model: {model or LLM_MODEL_NAME}, Error: {last_error}"
    )


def _parse_llm_response(text: str) -> dict:
    if not isinstance(text, str):
        raise TypeError("LLM response must be text")
    candidates = [text]
    block = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if block:
        candidates.append(block.group(1))
    start = text.find("{")
    if start >= 0:
        # JSONDecoder handles braces inside quoted strings correctly.
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            candidates.append(json.dumps(obj))
        except ValueError:
            pass
    for candidate in candidates:
        try:
            result = json.loads(candidate)
        except ValueError:
            continue
        if (isinstance(result, dict) and isinstance(result.get("model"), str)
                and result["model"].strip()
                and isinstance(result.get("hyperparameters", {}), dict)):
            return result
    raise ValueError("Expected JSON object with model string and hyperparameters object")


# Only equivalent names, never fuzzy matching or a default-model substitution.
_ALIASES = {
    "ada_boost": "adaboost", "knn": "k_nearest_neighbors",
    "kneighborsclassifier": "k_nearest_neighbors",
    "kneighborsregressor": "k_nearest_neighbors",
    "k_nearest_neighbor": "k_nearest_neighbors",
    "nearest_neighbor": "k_nearest_neighbors",
    "hist_gradient_boost": "hist_gradient_boosting",
    "gradient_boost": "gradient_boosting",
    "linear_svc": "liblinear_svc", "linearsvc": "liblinear_svc",
    "linearsvr": "liblinear_svc", "svc": "libsvm_svc", "svr": "libsvm_svc",
    "logistic_regression": "linear_model", "linear_regression": "linear_model",
    "ols": "linear_model", "lineardiscriminantanalysis": "lda",
    "quadraticdiscriminantanalysis": "qda", "lgbm": "lightgbm",
    "lgbmclassifier": "lightgbm", "lgbmregressor": "lightgbm",
}


def _normalize_model_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _build_alias_map(known_models: list[str]) -> dict[str, str]:
    aliases = {}
    for model in known_models:
        key = _normalize_model_key(model)
        for suffix in ("", "classifier", "regressor"):
            aliases[key + suffix] = model
    for alias, target in _ALIASES.items():
        if target in known_models:
            aliases.setdefault(_normalize_model_key(alias), target)
    return aliases


def _resolve_model_name(raw_name: str, alias_map: dict[str, str]) -> Optional[str]:
    return alias_map.get(_normalize_model_key(raw_name))


def _convert_value(hp, value):
    """先保留合法原值，再尝试无歧义表示转换；绝不钳位/取整/替换默认值。"""
    if isinstance(value, (dict, list)) or value is None:
        # None is allowed only if the space explicitly declares it legal.
        if value is not None or not hp.is_legal(value):
            raise ValueError(f"{hp.name}: invalid value {value!r}")
    if isinstance(hp, (UniformFloatHyperparameter, UniformIntegerHyperparameter)):
        if isinstance(value, bool):
            raise ValueError(f"{hp.name}: boolean is not a numeric parameter")
        if not isinstance(value, (str, int, float)):
            raise TypeError(f"{hp.name}: expected a finite number")
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"{hp.name}: invalid numeric string {value!r}") from exc
        if not number.is_finite():
            raise ValueError(f"{hp.name}: non-finite number")
        if isinstance(hp, UniformIntegerHyperparameter):
            if number != number.to_integral_value():
                raise ValueError(f"{hp.name}: fractional integer")
            if not Decimal(str(hp.lower)) <= number <= Decimal(str(hp.upper)):
                raise ValueError(f"{hp.name}: out of range")
            converted = int(number)
        else:
            converted = float(number)
            if not math.isfinite(converted):
                raise ValueError(f"{hp.name}: non-finite float")
        if not hp.is_legal(converted):
            raise ValueError(f"{hp.name}: illegal value {value!r}")
        return converted
    if hp.is_legal(value):
        return value
    if isinstance(hp, CategoricalHyperparameter):
        matches = [choice for choice in hp.choices if str(choice) == str(value)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"{hp.name}: illegal value {value!r}")


_INPUT_ERRORS = (ValueError, TypeError, KeyError, OverflowError, InvalidOperation)


@dataclasses.dataclass
class AutoMHSGPT(HPO):
    temperature: float = dataclasses.field(default_factory=lambda: LLM_TEMPERATURE)
    gpt_version: str = ""
    one_shot: bool = False
    # 默认关闭以保持原论文“每轮独立推荐”的行为；实验计划可显式开启，
    # 让 LLM 看到最近的验证损失，避免纯先验枚举模型家族。
    use_feedback: bool = False
    training_data: Optional[tuple] = dataclasses.field(default=None, repr=False)
    _prompt: str = dataclasses.field(default="", init=False)
    _tried_models: list = dataclasses.field(default_factory=list, init=False)
    _feedback: list = dataclasses.field(default_factory=list, init=False)
    _audit: list = dataclasses.field(default_factory=list, init=False)
    _one_shot_config: Optional[Configuration] = dataclasses.field(default=None, init=False)
    _stats: dict = dataclasses.field(default_factory=lambda: {
        "n_ask": 0, "llm_call_fail": 0, "parse_fail": 0, "alias_miss": 0,
        "build_ok": 0, "build_fail": 0, "raw_success": 0, "converted_success": 0,
        "random_fallback": 0, "one_shot_reuse": 0,
    }, init=False)

    def __post_init__(self):
        meta = _compute_meta_features(self.exp_config, self.training_data)
        self._known_models = list(self.cs["__choice__"].choices)
        self._alias_map = _build_alias_map(self._known_models)
        self._prompt = self._build_prompt(
            self.exp_config.dataset, _build_search_space_description(self.cs), meta,
        )

    def _build_prompt(self, dataset: str, ss_desc: str, meta: dict) -> str:
        return (
            f"I have a {meta['task_type']} problem using dataset '{dataset}'. "
            "Recommend a model and its hyperparameters. Explore different models.\n\n"
            f"Actual experiment search space:\n{ss_desc}\n\n"
            "STAY INSIDE THE SPACE: only listed models, parameters and values. "
            "Use unprefixed parameter names in hyperparameters. Only provide active "
            "parameters; obey all conditions and forbidden combinations. "
            "Omitted active parameters use their declared defaults.\n\n"
            f"Training partition description:\n{_meta_to_prompt(meta)}\n\n"
            'Respond ONLY with JSON: {"model": "model_name", "hyperparameters": {"param": value}}'
        )

    def _make_gpt_config(self, cs, model, hpys):
        if model not in self._known_models:
            raise ValueError(f"Unknown model: {model}")
        if not isinstance(hpys, dict):
            raise TypeError("hyperparameters must be an object")
        prefix = model + "__"
        model_hps = {hp.name[len(prefix):]: hp for hp in cs.values()
                     if hp.name.startswith(prefix)}
        unknown = set(hpys) - set(model_hps)
        if unknown:
            raise ValueError(f"Unknown parameters: {sorted(unknown)}")
        supplied = {model_hps[name].name: _convert_value(model_hps[name], value)
                    for name, value in hpys.items()}
        values = {hp.name: hp.default_value for hp in cs.values()}
        values.update(supplied)
        values["__choice__"] = model
        # ConfigSpace solves nested AND/OR and cascading activation. Do not
        # silently discard a parameter explicitly supplied while inactive.
        config = deactivate_inactive_hyperparameters(values, cs)
        inactive = set(supplied) - set(config)
        if inactive:
            raise ValueError(f"Explicitly supplied inactive parameters: {sorted(inactive)}")
        cs.check_configuration(config)
        conversions = [f"{name}: {value!r} -> {config[prefix + name]!r}"
                       for name, value in hpys.items()
                       if type(value) is not type(supplied[prefix + name])
                       or value != supplied[prefix + name]]
        return config, conversions

    def _make_config_from_llm(self, model_name, hpys):
        try:
            config, conversions = self._make_gpt_config(self.cs, model_name, hpys)
            return config, "converted_success" if conversions else "raw_success", "; ".join(conversions)
        except _INPUT_ERRORS as exc:
            return self.cs.sample_configuration(), "random_fallback", f"build_fail: {exc}"

    def _feedback_block(self) -> str:
        lines = ["", "Validation feedback (lower loss is better; refine, do not repeat):"]
        for index, (values, cost) in enumerate(self._feedback, 1):
            model = values.get("__choice__", "unknown")
            prefix = str(model) + "__"
            # 反馈里的参数名必须与提示词要求一致（无族前缀），否则 LLM 会
            # 模仿反馈示例输出 `<family>__<param>`，被 _make_gpt_config 判为
            # 未知参数而整条作废（build_fail → 随机兜底）。
            hps = {key[len(prefix):]: value for key, value in values.items()
                   if key.startswith(prefix)}
            lines.append(
                f"- trial {index}: model={model}, loss={cost:.6f}, "
                f"hyperparameters={json.dumps(hps, sort_keys=True, default=str)}"
            )
        best = min(cost for _, cost in self._feedback)
        lines.append(f"Best validation loss so far: {best:.6f}.")
        return "\n".join(lines) + "\n"

    def ask(self) -> TrialInfo:
        self._stats["n_ask"] += 1
        iteration = self._stats["n_ask"]
        if self.one_shot and self._one_shot_config is not None:
            self._stats["one_shot_reuse"] += 1
            self._audit.append({"iteration": iteration, "status": "one_shot_reuse",
                                "source_status": self._audit[0]["status"],
                                "random_fallback": self._audit[0]["random_fallback"],
                                "note": "Reused cached first result; no LLM call or sampling"})
            return TrialInfo(config=self._one_shot_config, seed=self.exp_config.random_state)
        prompt = self._prompt
        if self.use_feedback and self._feedback:
            prompt += self._feedback_block()
        if self._tried_models and len(set(self._tried_models)) < len(self._known_models):
            prompt += f"\nPreviously recommended models: {sorted(set(self._tried_models))}. Choose a DIFFERENT model."
        raw = None
        raw_model = model = None
        reason = note = ""
        try:
            raw = _call_llm(prompt, temperature=self.temperature,
                            model=self.gpt_version or LLM_MODEL_NAME)
        except Exception as exc:  # Network/authentication/SDK errors, not input validation.
            reason, note = "llm_call_fail", str(exc)
        if not reason:
            try:
                parsed = _parse_llm_response(raw)
            except _INPUT_ERRORS as exc:
                reason, note = "parse_fail", str(exc)
        if not reason:
            raw_model = parsed["model"]
            model = _resolve_model_name(raw_model, self._alias_map)
            if model is None:
                reason, note = "alias_miss", f"Unknown model: {raw_model}"
            else:
                self._tried_models.append(model)
                try:
                    config, conversions = self._make_gpt_config(
                        self.cs, model, parsed.get("hyperparameters", {}),
                    )
                    if raw_model != model:
                        conversions.insert(0, f"model: {raw_model!r} -> {model!r}")
                    status = "converted_success" if conversions else "raw_success"
                    note = "; ".join(conversions)
                except _INPUT_ERRORS as exc:
                    reason, note = "build_fail", str(exc)
        if reason:
            self._stats[reason] += 1
            self._stats["random_fallback"] += 1
            config = self.cs.sample_configuration()
            status = "random_fallback"
            log.warning("AMG[iter=%d] %s: %s", iteration, reason, note)
        else:
            self._stats["build_ok"] += 1
            self._stats[status] += 1
        self._audit.append({"iteration": iteration, "raw_rec": repr(raw)[:200],
                            "raw_model": raw_model, "model": model, "status": status,
                            "reason": reason, "note": note, "random_fallback": bool(reason)})
        if self.one_shot:
            self._one_shot_config = config
        log.info("AMG[iter=%d] status=%s reason=%s note=%s", iteration, status, reason, note)
        return TrialInfo(config=config, seed=self.exp_config.random_state)

    def tell(self, info: TrialInfo, value: TrialValue, save: bool = True) -> None:
        """记录验证反馈（可选）；默认仍不改变提示词，仅输出审计统计。"""
        if (self.use_feedback and value.status == "SUCCESS"
                and np.isfinite(value.cost)):
            self._feedback.append((dict(info.config), float(value.cost)))
            if len(self._feedback) > 10:
                self._feedback = self._feedback[-10:]
        log.info("AMG cumulative stats: %s", self.stats())

    def stats(self) -> dict:
        stats = dict(self._stats)
        # Cached asks are not fresh recommendations or random draws.
        n = max(stats["n_ask"] - stats["one_shot_reuse"], 1)
        for key in ("random_fallback", "parse_fail", "alias_miss", "build_fail"):
            stats[key + "_rate"] = stats[key] / n
        return stats

    def audit_records(self) -> list:
        return list(self._audit)
