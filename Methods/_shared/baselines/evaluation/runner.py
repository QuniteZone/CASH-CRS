"""Run validation-only HPO, then evaluate the selected configuration on test once."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import math
import signal
from typing import Optional

import numpy as np
import pandas as pd

from baselines.core.data import (
    feature_layout, load_csv_raw_dataset, preprocess_train_test, split_train_test,
)
from baselines.core.mfap import apply_mfap_clipping, normalize_variant
from baselines.core.history import TrialHistory
from baselines.core.search_space import build_search_space
from baselines.core.trainer import predict_with_config, train_model
from baselines.core.types import (
    ExperimentConfig, RunJob, RunValue, StopWatch, Steps, TrialValue,
)
from baselines.core.utils import derive_dataset_seed, enable_numpy_reproduce, get_logger
from baselines.hpo import load_hpo_method

log = get_logger()


@contextmanager
def _trial_deadline(seconds):
    """Opt-in per-trial wall-clock deadline.

    Only enabled when ``method_options.max_trial_seconds`` is set (LB-MCTS
    uses it to stop pathological MLP/RF fits on large regression datasets).
    Other methods keep the historical behavior exactly: no signal, no timer.
    """
    try:
        limit = float(seconds) if seconds is not None else 0.0
    except (TypeError, ValueError):
        limit = 0.0
    if limit <= 0:
        yield
        return

    def _handler(signum, frame):  # noqa: ARG001
        raise TimeoutError(f"trial exceeded {limit:g}s")

    try:
        previous = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, limit)
    except (ValueError, OSError):  # not main thread / unsupported
        yield
        return
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


def _config_key(config) -> str:
    return json.dumps(dict(config), sort_keys=True, default=str)


def _selection_key_for(task_type: str, rule: str):
    """最终选择的排序键。

    默认（``loss_first``）与历史口径逐位相同：主指标 ``default``，分类用
    log_loss、回归用 MAE 打破并列。``logloss_first`` / ``one_se`` 只改变
    **分类**的主键顺序，由优化器显式请求（QG-CASH v2 的 selection_policy），
    其它方法拿不到这个钩子，行为完全不变。
    """
    rule = str(rule or "").strip().lower()

    def key(item):
        value = item[1]
        if task_type == "classification" and rule in {"logloss_first", "one_se"}:
            primary = float(value.log_loss)
            if not np.isfinite(primary):
                return (float("inf"), float(value.default))
            return (primary, float(value.default))
        secondary = (float(value.log_loss) if task_type == "classification"
                     else float(value.mae))
        if not np.isfinite(secondary):
            secondary = float("inf")
        return (float(value.default), secondary)

    return key


def _apply_selection_band(candidates, task_type: str, rule: str, n_val: int):
    """1-SE 规则：先按主指标取最优，再在 ``best + 1 SE`` 带内重排。

    分类准确率在小验证集上是离散量：100 次 argmin 容易选中“碰巧多对两个
    样本”的配置。1-SE 把主指标的容忍度显式化为一个标准误，带内再交给
    log_loss（proper scoring rule）决断。
    """
    if (str(rule or "").strip().lower() != "one_se"
            or task_type != "classification" or not candidates):
        return candidates
    try:
        n = int(n_val)
    except (TypeError, ValueError):
        return candidates
    if n <= 0:
        return candidates
    floor = min(float(item[1].default) for item in candidates)
    accuracy = max(0.0, min(1.0, 1.0 - floor))
    se = math.sqrt(max(accuracy * (1.0 - accuracy), 0.0) / n)
    banded = [item for item in candidates
              if float(item[1].default) <= floor + se]
    return banded or candidates


def _paired_statistic(floor_config, best_config, paired_ctx) -> float:
    """同一验证集上的配对检验统计量。

    分类：McNemar ``z = (c - b) / sqrt(b + c)``，正数表示 best 更好；
    回归：逐样本平方误差差的配对 t，正数表示 best 的 MSE 更低。
    """
    predict = lambda cfg: predict_with_config(
        cfg, paired_ctx["X_train"], paired_ctx["y_train"],
        paired_ctx["X_val"], paired_ctx["y_val"], paired_ctx["task_type"],
        paired_ctx["seed"], paired_ctx["dataset"],
        method_options=paired_ctx.get("method_options"),
        numeric_feature_count=paired_ctx.get("numeric_feature_count"))
    pf, yf = predict(floor_config)
    pb, yb = predict(best_config)
    if paired_ctx["task_type"] == "classification":
        correct_floor = pf == yf
        correct_best = pb == yb
        b = int(np.sum(correct_floor & ~correct_best))
        c = int(np.sum(~correct_floor & correct_best))
        return (c - b) / math.sqrt(b + c) if (b + c) else 0.0
    diff = (yf - pf) ** 2 - (yb - pb) ** 2
    if len(diff) < 2:
        return 0.0
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff)) / (sd / math.sqrt(len(diff))) if sd > 0 else 0.0


def _apply_selection_gate(successful, selection_gate, selection_key,
                          best_config, best_value, paired_ctx=None):
    """把优化器给的"Stage A 成员清单"落成最终选择。

    ``selection_gate`` 只提供 Stage A 的成员（key/slot/family）与 margin；
    **队列最优必须由 runner 用自己的 ``selection_key`` 在 Stage A 内重算**。
    优化器看不到 log_loss/MAE，若它按纯 cost 指定一个"队列最优"，主指标
    并列时就会与 runner 的次级指标去偏结果冲突，反而把更好的并列点换掉。

    返回 ``(best_config, best_value, gate_decision)``。调用方应只在
    ``selection_gate`` 为真时调用；否则保持原选择不变。
    """
    margin = float(selection_gate.get("margin", 0.0) or 0.0)
    stage_a_meta = {
        row["key"]: row for row in (selection_gate.get("stage_a") or [])
    }
    stage_a_items = [
        item for item in successful if _config_key(item[0]) in stage_a_meta
    ]
    if stage_a_items:
        floor_item = min(stage_a_items, key=selection_key)
        floor_cost = float(floor_item[1].default)
        floor_meta = stage_a_meta[_config_key(floor_item[0])]
        floor_slot = floor_meta.get("slot")
        floor_family = floor_meta.get("family")
    else:
        floor_item = None
        floor_cost = float("inf")
        floor_slot = selection_gate.get("floor_slot")
        floor_family = selection_gate.get("floor_family")
    # 全局 argmin 本身可能就落在 Stage A 上（最优点从未被替代）。那种情况
    # 不算"门控回退"，必须区分，否则报告会把并列误读成"门控救回一堆数据集"。
    stage_b_is_floor = _config_key(best_config) in stage_a_meta
    accepted = (floor_item is not None
                and float(best_value.default) < floor_cost * (1.0 - margin))
    gate_decision = {
        "margin": margin,
        "floor_cost": floor_cost,
        "floor_slot": floor_slot,
        "floor_family": floor_family,
        "stage_b_best_cost": float(best_value.default),
        "threshold": floor_cost * (1.0 - margin),
        "accepted": bool(accepted),
        "stage_b_is_floor": bool(stage_b_is_floor),
        "stage_b_family": str(best_config.get("__choice__")),
        "paired": False,
        "paired_stat": None,
        "paired_z": None,
        "reverted": False,
    }
    # paired 模式：用同一验证集重训 floor/best，做配对检验。统计量不足
    # z_crit 就回退；拟合失败时退回 margin 判定，绝不让门控拖垮主流程。
    if (paired_ctx and selection_gate.get("paired") and floor_item is not None
            and not stage_b_is_floor):
        try:
            stat = _paired_statistic(floor_item[0], best_config, paired_ctx)
            z_crit = float(selection_gate.get("z_crit") or 1.96)
            accepted = bool(stat >= z_crit)
            gate_decision.update(
                paired=True, paired_stat=float(stat), paired_z=z_crit,
                accepted=accepted)
        except Exception as exc:  # noqa: BLE001 - 配对检验失败不得影响主流程
            log.warning("Paired gate failed (%s); keeping margin decision", exc)
    if floor_item is not None and not accepted:
        if not stage_b_is_floor:
            best_config, best_value = floor_item
            gate_decision["reverted"] = True
            log.info(
                "Promotion gate: reverted Stage B (%s %.6g) to queue best "
                "(%s %.6g, margin=%.3g)",
                gate_decision["stage_b_family"],
                gate_decision["stage_b_best_cost"],
                floor_family, floor_cost, margin)
        else:
            log.info("Promotion gate: queue best remains the argmin "
                     "(%.6g, margin=%.3g)", floor_cost, margin)
    elif floor_item is not None:
        log.info(
            "Promotion gate: accepted Stage B (%s %.6g < %.6g)",
            gate_decision["stage_b_family"],
            gate_decision["stage_b_best_cost"],
            gate_decision["threshold"])
    return best_config, best_value, gate_decision


def run_experiment(
    exp_config: ExperimentConfig, output_dir: Optional[str] = None,
    *, llm_cash_options: Optional[dict] = None,
    cash_crs_options: Optional[dict] = None,
) -> str:
    """Return validation history path; write held-out results to *.final.csv.gz."""
    enable_numpy_reproduce(exp_config.random_state)
    watch = StopWatch()
    watch.start(Steps.DATA_PROCESSING)
    split_seed = exp_config.random_state + exp_config.fold_index
    data_audit: dict = {}
    X_dev, X_test_raw, y_dev, y_test_raw, task_type = load_csv_raw_dataset(
        csv_path=exp_config.csv_path, seed=split_seed, test_size=exp_config.test_size,
        target_col=exp_config.csv_target_col, drop_cols=exp_config.csv_drop_cols,
        task_type=exp_config.task_type, audit=data_audit,
    )
    X_train_raw, X_val_raw, y_train_raw, y_val_raw = split_train_test(
        X_dev, y_dev, test_size=exp_config.validation_size,
        random_state=split_seed, task_type=task_type,
        context="inner validation split",
    )
    log.info("Raw split (test=%.2f, validation=%.2f): train=%d validation=%d test=%d | task=%s",
             exp_config.test_size, exp_config.validation_size,
             len(X_train_raw), len(X_val_raw), len(X_test_raw), task_type)
    layout = feature_layout(X_train_raw)
    numeric_feature_count = int(layout["numeric_feature_count"])
    method_options = dict(getattr(exp_config, "method_options", None) or {})
    preprocess_variant = normalize_variant(method_options.get("preprocess_variant", "default"))
    log.info(
        "Preprocessing: shared=impute+ordinal encode | MFAP variant=%s | "
        "numeric_features=%d/%d (clipping deferred to model adaptation)",
        preprocess_variant, numeric_feature_count, int(layout["n_features"]),
    )
    X_train, y_train, X_val, y_val = preprocess_train_test(
        X_train_raw, y_train_raw, X_val_raw, y_val_raw, task_type,
    )
    # Optimizers such as AMG/LB-MCTS inspect training_data for meta-features.
    # Under the historical default policy the optimizer used to see the
    # globally clipped array; recreate that view for the optimizer only.
    optimizer_training_x = X_train
    if preprocess_variant == "default":
        optimizer_training_x, _, _ = apply_mfap_clipping(
            X_train, X_val, choice="__default_all_models__",
            variant="default",
            clip_factor=method_options.get("clip_factor", 1.5),
            numeric_feature_count=numeric_feature_count,
        )
    exp_config = replace(exp_config, task_type=task_type)
    watch.stop(Steps.DATA_PROCESSING)
    # Seed the proposal stream per dataset.  A shared ConfigurationSpace seed
    # makes RS (and the warm-up phase of every other sampler) propose the same
    # configurations on all datasets, so the 20 datasets are not independent.
    search_space_seed = derive_dataset_seed(exp_config.random_state, exp_config.dataset)
    log.info("Proposal stream seed: base=%d dataset=%s -> %d",
             exp_config.random_state, exp_config.dataset, search_space_seed)
    cs = build_search_space(
        include=exp_config.search_space_include or None,
        exclude=exp_config.search_space_exclude or None,
        seed=search_space_seed, task_type=task_type,
    )
    history = TrialHistory(cs=cs, seed=search_space_seed,
                           stop_watch=watch, exp_config=exp_config)
    optimizer = load_hpo_method(
        exp_config.hpo_method, history=history, cs=cs, exp_config=exp_config,
        training_data=(optimizer_training_x, y_train),
        raw_training_data=(X_train_raw, y_train_raw),
        **({"llm_cash_options": llm_cash_options} if llm_cash_options is not None else {}),
        **({"cash_crs_options": cash_crs_options} if cash_crs_options is not None else {}),
    )
    # 数据依赖的晋级门（QG-CASH v2 的 1-SE）需要验证集大小；其它方法没有
    # 这个属性，写入也不会改变行为。
    try:
        setattr(optimizer, "_n_val", int(len(y_val)))
    except Exception:
        pass
    watch.start(Steps.OPTIMIZATION)
    for iteration in range(exp_config.max_iterations):
        try:
            info = optimizer.ask()
        except StopIteration:
            from baselines.hpo.ac import AutoCASH
            is_crs = exp_config.hpo_method.lower() in {
                "cash-crs", "cash_crs", "cashcrs",
                "kt-cash", "kt_cash", "ktcash",
                "ktg-cash", "ktg_cash", "ktgcash",
                # QG-CASH 在队列与生成槽都耗尽时会提前 StopIteration，
                # 这是预算缺口（审计会记录），不应让整个 run 崩掉。
                "qg-cash", "qg_cash", "qgcash",
                "qg-cash-v2", "qg_cash_v2", "qgcashv2",
                "kamg-cash", "kamg_cash", "kamgcash",
                "kamg-cash-v8", "kamg_cash_v8", "kamgcashv8",
                "cash-crs-kamg-v9", "cash_crs_kamg_v9",
                "cash-crs-kamg-v10", "cash_crs_kamg_v10", "cashcrskamgv10",
                "cash-crs-kamg-v11", "cash_crs_kamg_v11", "cashcrskamgv11",
                "krg-cash", "krg_cash", "krgcash"}
            if not isinstance(optimizer, AutoCASH) and not is_crs:
                raise
            log.info("%s search stopped: budget or candidate exhaustion", exp_config.hpo_method)
            break
        run_job = RunJob(
            X_train=X_train, y_train=y_train, X_test=X_val, y_test=y_val,
            metric=exp_config.metric, config=info.config, cs=cs,
            seed=exp_config.random_state, exp_config=exp_config, task_type=task_type,
            numeric_feature_count=numeric_feature_count,
        )
        max_trial_seconds = (
            (getattr(exp_config, "method_options", None) or {})
            .get("max_trial_seconds"))
        try:
            with _trial_deadline(max_trial_seconds):
                run_value = train_model(run_job)
        except TimeoutError as exc:
            run_value = RunValue(
                default=float("inf"), status="CRASHED", error_msg=str(exc))
            log.warning(
                "Trial timed out after %ss (iteration %d); marked CRASHED",
                max_trial_seconds, iteration + 1)
        history.add(info.config, run_value)
        optimizer.tell(info, TrialValue(
            cost=run_value.default, time=run_value.elapsed_seconds,
            status=run_value.status, additional_info={"error_msg": run_value.error_msg},
        ))
        if (iteration + 1) % 10 == 0:
            log.info("Iter %d/%d | best loss=%s", iteration + 1,
                     exp_config.max_iterations, min(t.default for t in history.targets))
    watch.stop(Steps.OPTIMIZATION)
    # 方法可以给出“最终该在哪个族里选”的约束（KTG-CASH v5 的
    # selection_hint）。它只收窄候选族，族内仍沿用下面的 (loss, secondary)
    # 口径；没有这个方法的方法行为完全不变。
    selection_hint = None
    hint_getter = getattr(optimizer, "selection_hint", None)
    if callable(hint_getter):
        try:
            selection_hint = hint_getter()
        except Exception as exc:  # noqa: BLE001 - 提示失败不得影响主流程
            log.warning("selection_hint failed: %s", exc)
            selection_hint = None
    # KTG-CASH v6 的晋级门：优化器给出"队列最优"这条下界，只有当最终候选
    # 的相对验证改善超过 margin 时才允许替换它。没有 selection_gate 的方法
    # 行为完全不变。
    selection_gate = None
    gate_getter = getattr(optimizer, "selection_gate", None)
    if callable(gate_getter):
        try:
            selection_gate = gate_getter()
        except Exception as exc:  # noqa: BLE001 - 门控失败不得影响主流程
            log.warning("selection_gate failed: %s", exc)
            selection_gate = None
    # 最终选择口径的**可选**钩子：优化器可以声明“分类按 log_loss 或 1-SE
    # 选”。没有这个方法的优化器返回 None，下面的选择与历史实现逐位相同。
    selection_policy = None
    policy_getter = getattr(optimizer, "selection_policy", None)
    if callable(policy_getter):
        try:
            selection_policy = policy_getter()
        except Exception as exc:  # noqa: BLE001 - 口径提示失败不得影响主流程
            log.warning("selection_policy failed: %s", exc)
            selection_policy = None
    selection_rule = str((selection_policy or {}).get("rule")
                         or "loss_first").lower()
    gate_decision = None
    if exp_config.hpo_method.upper() == 'AC':
        log.info('AC diagnostics: %s', json.dumps(optimizer.diagnostics, ensure_ascii=False))
        log.info('AC actual validation attempts: %d', len(history.targets))
    out_path = history.save(exp_config, output_dir=output_dir)

    successful = [(cfg, value) for cfg, value in zip(history.configs, history.targets)
                  if value.status == "SUCCESS" and np.isfinite(value.default)]
    n_unique = len({json.dumps(dict(cfg), sort_keys=True, default=str)
                   for cfg in history.configs})
    log.info("Search audit: trials=%d unique_configs=%d successful=%d budget=%d",
             len(history.targets), n_unique, len(successful), exp_config.max_iterations)
    if successful:
        # Accuracy/MSE are discrete on small validation splits and produce many
        # exact ties.  Selecting the first minimum makes the result depend on
        # proposal order, not on model quality.  Break ties with a smooth
        # secondary metric computed on the same validation predictions.
        _selection_key = _selection_key_for(task_type, selection_rule)

        candidates = successful
        if selection_hint and selection_hint.get("family"):
            family = selection_hint["family"]
            hinted = [item for item in successful
                      if str(item[0].get("__choice__")) == family]
            if hinted:
                candidates = hinted
                log.info(
                    "Selection hint: family=%s candidates=%d/%d band=%.6g",
                    family, len(hinted), len(successful),
                    float(selection_hint.get("tol", float("nan"))))
        if selection_rule in {"logloss_first", "one_se"}:
            log.info("Selection rule: %s (classification only)", selection_rule)
        candidates = _apply_selection_band(
            candidates, task_type, selection_rule, len(y_val))
        best_config, best_value = min(candidates, key=_selection_key)
        if selection_gate:
            best_config, best_value, gate_decision = _apply_selection_gate(
                successful, selection_gate, _selection_key,
                best_config, best_value,
                paired_ctx={
                    "X_train": X_train, "y_train": y_train,
                    "X_val": X_val, "y_val": y_val,
                    "task_type": task_type,
                    "seed": exp_config.random_state,
                    "dataset": exp_config.dataset,
                    "method_options": method_options,
                    "numeric_feature_count": numeric_feature_count,
                })
        # Refit from raw train+validation rows, never from search-transformed arrays.
        full_layout = feature_layout(X_dev)
        full_numeric_feature_count = int(full_layout["numeric_feature_count"])
        X_full, y_full, X_test, y_test = preprocess_train_test(
            X_dev, y_dev, X_test_raw, y_test_raw, task_type,
        )
        final_value = train_model(RunJob(
            X_train=X_full, y_train=y_full, X_test=X_test, y_test=y_test,
            metric=exp_config.metric, config=best_config, cs=cs,
            seed=exp_config.random_state, exp_config=exp_config, task_type=task_type,
            numeric_feature_count=full_numeric_feature_count,
        ))
        unique_configs = {
            json.dumps(dict(cfg), sort_keys=True, default=str)
            for cfg in history.configs
        }
        final_row = {
            **asdict(final_value), "score": final_value.default,
            "dataset": exp_config.dataset, "fold_index": exp_config.fold_index,
            "seed": exp_config.random_state, "metric": exp_config.metric,
            "task_type": task_type, "hpo_method": exp_config.hpo_method,
            "preprocess_variant": preprocess_variant,
            "numeric_feature_count": full_numeric_feature_count,
            "algorithm": best_config.get("__choice__", "unknown"),
            "config": json.dumps(dict(best_config), sort_keys=True, default=str),
            "validation_score": best_value.default, "validation": False,
            "split": "test",
            # Audit fields: how much of the budget was actually consumed and
            # whether the sampler proposed distinct configurations.
            "n_evals": len(history.targets),
            "n_unique_configs": len(unique_configs),
            "n_successful": len(successful),
            "search_space_seed": search_space_seed,
            "n_rows_before_dedup": data_audit.get("n_rows_before_dedup"),
            "n_rows_after_dedup": data_audit.get("n_rows_after_dedup"),
            "n_duplicates_removed": data_audit.get("n_duplicates_removed"),
            # 最终选择口径（默认 loss_first = 历史行为）。
            "selection_rule": selection_rule,
        }
        final_path = out_path.removesuffix(".csv.gz") + ".final.csv.gz"
        pd.DataFrame([final_row]).to_csv(final_path, index=False, compression="gzip")
        log.info("Final test result saved: %s", final_path)
    else:
        log.warning("No successful finite validation trial; skipping final training")
    # 审计文件放在最终选择之后写，这样能把晋级门的决策一并落盘。
    if exp_config.hpo_method.lower() in {
            "cash-crs", "cash_crs", "cashcrs", "kt-cash", "kt_cash", "ktcash",
            "ktg-cash", "ktg_cash", "ktgcash", "qg-cash", "qg_cash", "qgcash",
            "qg-cash-v2", "qg_cash_v2", "qgcashv2",
            "kamg-cash", "kamg_cash", "kamgcash",
            "kamg-cash-v8", "kamg_cash_v8", "kamgcashv8",
            "cash-crs-kamg-v9", "cash_crs_kamg_v9", "cashcrskamgv9",
            "cash-crs-kamg-v10", "cash_crs_kamg_v10", "cashcrskamgv10",
            "cash-crs-kamg-v11", "cash_crs_kamg_v11", "cashcrskamgv11",
            "krg-cash", "krg_cash", "krgcash"}:
        audit_path = out_path.removesuffix(".csv.gz") + ".recommendation.json"
        with open(audit_path, "w", encoding="utf-8") as stream:
            json.dump({"recommendation": optimizer.recommendation,
                       "selection_hint": selection_hint,
                       "selection_gate": (None if gate_decision is None else {
                           **{key: selection_gate.get(key) for key in
                              ("margin", "paired", "z_crit", "floor_cost",
                               "floor_slot", "floor_family", "n_stage_a",
                               "rule")},
                           **gate_decision,
                       }),
                       "diagnostics": optimizer.diagnostics}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        log.info("Recommendation audit saved: %s", audit_path)
    return out_path
