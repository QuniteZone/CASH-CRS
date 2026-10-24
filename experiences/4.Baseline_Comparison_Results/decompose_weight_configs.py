#!/usr/bin/env python
"""把多配置的权重系数文件拆成“一个文件一个配置”。

背景
----
`Config/assets/model_weight_coeff.first_OLS_All_Features.json` 与
`Config/assets/model_weight_coeff.json` 是历史实验留下的聚合文件：前者只有
一个配置，后者包含 4 个配置。CASH-CRS 的新加权线性差分相似度一次只应加载
一个配置，否则“第一个 key”这种隐式选择会让实验无法复现。

本脚本做三件事：

1. 逐个读取顶层配置，解析 ``same_as_*`` 引用；
2. 把 ``view_stacking`` 展平成等价的 ``linear_weighted_sum``；
3. 为每个配置写一个独立 JSON（顶层仍保留 ``model_weight_coeff`` 兼容键），
   并生成 ``index.yaml`` 记录来源、哈希、系数数量与取值范围。

默认只拆解用户指定的两个文件。``--include-18th`` 还会拆解第十八次实验中
的 `权重组合_模型系数.json`，并给配置名加 ``_18th`` 后缀，避免与当前文件
中的同名配置混淆。

重要说明
--------
`model_weight_coeff.first_OLS_All_Features.json` 存在来源不一致：

- 文件中的 ``r`` 是第十八次实验的 0.477291；
- 文件中的 ``intercept`` 与系数范围（约 ±8.2）却对应第二十次实验的拟合
  （r≈0.5166）。

本脚本不会篡改原始数值，只在 ``index.yaml`` 中记录 ``r``、``intercept``
和系数范围，便于实验时识别。要测试第十八次实验的真实系数，请使用
``--include-18th`` 生成 ``first_OLS_All_Features_18th``。

用法
----
::

    cd <项目根目录>

    # 只拆解用户指定的两个文件
    python experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py

    # 同时拆解第十八次实验的权重文件（推荐，便于对照）
    python experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py \
        --include-18th

    # 查看将写出的文件，不落盘
    python experiences/4.Baseline_Comparison_Results/decompose_weight_configs.py --dry-run

输出目录默认是 ``Config/assets/weight_configs``。已存在且内容相同的文件会
跳过；内容不同则拒绝覆盖，除非显式传入 ``--force``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "Config" / "assets" / "weight_configs"

DEFAULT_SOURCES: Tuple[Path, ...] = (
    PROJECT_ROOT / "Config" / "assets" / "model_weight_coeff.first_OLS_All_Features.json",
    PROJECT_ROOT / "Config" / "assets" / "model_weight_coeff.json",
)

# 第十八次实验的真实系数文件；其中 first_OLS_All_Features 的系数与当前
# 独立文件不同，必须用后缀区分。
EIGHTEENTH_SOURCE = (
    PROJECT_ROOT
    / "experiences"
    / "2.CRSHyperparameterOptimization"
    / "test_原因分析与改进"
    / "8.元特征情况分析"
    / "第18次结果数据"
    / "权重组合_模型系数.json"
)

_SUPPORTED_TYPES = {"linear_weighted_sum", "view_stacking"}


def _display_path(path: Path) -> str:
    """优先记录相对项目根目录的路径，避免 index.yaml 绑定本机绝对路径。"""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except (ValueError, OSError):
        return str(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_filename(name: str) -> str:
    """把配置名变成安全的单层文件名（不改变 ASCII 名称本身）。"""
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", str(name)).strip("._")
    return value or "unnamed"


def _as_finite_float(value: Any, *, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context} 必须是数值，不能是布尔值: {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} 不是数值: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{context} 必须是有限数值: {value!r}")
    return number


def _resolve_same_as(
    value: Any,
    configs_by_name: Mapping[str, Mapping[str, Any]],
    *,
    field: str,
    owner: str,
) -> Any:
    """解析 ``same_as_<name>`` 引用，并检测缺失与循环引用。"""
    seen: List[str] = []
    current = value
    while isinstance(current, str) and current.startswith("same_as_"):
        reference = current[len("same_as_"):]
        if reference not in configs_by_name:
            raise ValueError(
                f"配置 {owner!r} 的 {field} 引用了不存在的配置 {reference!r}"
            )
        if reference in seen:
            chain = " -> ".join(seen + [reference])
            raise ValueError(f"配置 {owner!r} 的 {field} 出现循环引用: {chain}")
        seen.append(reference)
        current = configs_by_name[reference].get(field)
    if current is None:
        raise ValueError(f"配置 {owner!r} 的 {field} 解析后为空")
    return current


def _normalize_coefficients(
    raw: Mapping[str, Any],
    configs_by_name: Mapping[str, Mapping[str, Any]],
    *,
    owner: str,
) -> Dict[str, float]:
    resolved = _resolve_same_as(
        raw.get("coefficients"), configs_by_name, field="coefficients", owner=owner,
    )
    if not isinstance(resolved, Mapping) or not resolved:
        raise ValueError(f"配置 {owner!r} 的 coefficients 必须是非空映射")
    coefficients: Dict[str, float] = {}
    for key, value in resolved.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"配置 {owner!r} 存在非法系数名: {key!r}")
        coefficients[key] = _as_finite_float(
            value, context=f"配置 {owner!r} 的系数 {key!r}",
        )
    return dict(sorted(coefficients.items()))


def _flatten_view_stacking(
    raw: Mapping[str, Any],
    configs_by_name: Mapping[str, Mapping[str, Any]],
    *,
    owner: str,
) -> Tuple[Dict[str, float], float, Dict[str, Any]]:
    """把跨视图 Stacking 展平成等价的单层线性模型。

    设视图 v 的线性预测为 ``a_v + Σ c_vf * diff_f``，Stacking 输出为
    ``b + Σ w_v * (a_v + Σ c_vf * diff_f)``，则展平后：

    - ``intercept = b + Σ w_v * a_v``
    - ``coefficient_f = Σ w_v * c_vf``

    这一步不改变预测值，只是让 CASH-CRS 的加权差分检索可以直接复用。
    """
    views = raw.get("views")
    if not isinstance(views, Sequence) or isinstance(views, (str, bytes)) or not views:
        raise ValueError(f"配置 {owner!r} 的 view_stacking 缺少非空 views 列表")

    stacking_intercept = _as_finite_float(
        raw.get("stacking_intercept", 0.0),
        context=f"配置 {owner!r} 的 stacking_intercept",
    )
    combined: Dict[str, float] = {}
    flat_intercept = stacking_intercept
    source_views: List[Dict[str, Any]] = []
    for index, view in enumerate(views):
        if not isinstance(view, Mapping):
            raise ValueError(f"配置 {owner!r} 的第 {index} 个视图不是映射")
        weight = _as_finite_float(
            view.get("stacking_weight", view.get("weight")),
            context=f"配置 {owner!r} 的第 {index} 个视图 stacking_weight",
        )
        view_coefficients = _normalize_coefficients(
            view, configs_by_name, owner=f"{owner}.views[{index}]",
        )
        view_intercept = _as_finite_float(
            view.get("intercept", 0.0),
            context=f"配置 {owner!r} 的第 {index} 个视图 intercept",
        )
        flat_intercept += weight * view_intercept
        for key, value in view_coefficients.items():
            combined[key] = combined.get(key, 0.0) + weight * value
        source_views.append({
            "name": view.get("name", f"view_{index}"),
            "stacking_weight": weight,
            "intercept": view_intercept,
            "n_coefficients": len(view_coefficients),
        })

    # 保留完整来源视图，便于审计；体积不大（本次 4 个视图）。
    provenance = {
        "source_stacking_intercept": stacking_intercept,
        "source_views": source_views,
        "source_view_coefficients": {
            str(view.get("name", f"view_{index}")): _normalize_coefficients(
                view, configs_by_name, owner=f"{owner}.views[{index}]",
            )
            for index, view in enumerate(views)
        },
    }
    return dict(sorted(combined.items())), flat_intercept, provenance


def _normalize_config(
    raw: Mapping[str, Any],
    configs_by_name: Mapping[str, Mapping[str, Any]],
    *,
    source_key: str,
    source_path: Path,
    forced_name: str,
) -> Dict[str, Any]:
    """把一个原始配置转换成单层线性加权差分配置。"""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{source_path} 的配置 {source_key!r} 不是映射")

    original_type = str(raw.get("type") or "linear_weighted_sum").strip()
    if original_type not in _SUPPORTED_TYPES:
        raise ValueError(
            f"{source_path} 的配置 {source_key!r} 类型 {original_type!r} 不受支持；"
            f"仅支持 {sorted(_SUPPORTED_TYPES)}"
        )

    if original_type == "view_stacking":
        coefficients, intercept, provenance = _flatten_view_stacking(
            raw, configs_by_name, owner=forced_name,
        )
    else:
        coefficients = _normalize_coefficients(
            raw, configs_by_name, owner=forced_name,
        )
        intercept = _as_finite_float(
            _resolve_same_as(
                raw.get("intercept", 0.0), configs_by_name,
                field="intercept", owner=forced_name,
            ),
            context=f"配置 {forced_name!r} 的 intercept",
        )
        provenance = {}

    # 先复制原始元数据，再覆盖核心字段；这样 Win-Rate、N_Datasets 等
    # 历史字段不会丢失，同时保证 loader 只看 coefficients/intercept。
    normalized: Dict[str, Any] = dict(raw)
    normalized.pop("views", None)
    normalized.pop("stacking_intercept", None)
    normalized.update({
        "name": forced_name,
        "type": "linear_weighted_sum",
        "original_type": original_type,
        "coefficients": coefficients,
        "intercept": intercept,
        "source_file": str(source_path.relative_to(PROJECT_ROOT)),
        "source_key": source_key,
    })
    if raw.get("name") and str(raw["name"]) != forced_name:
        normalized["source_name"] = str(raw["name"])
    normalized.update(provenance)
    return normalized


def _unique_name(
    base_name: str,
    *,
    suffix: str,
    source_key: str,
    source_path: Path,
    used: Mapping[str, str],
) -> str:
    """生成跨来源唯一的配置名。"""
    candidate = f"{base_name}{suffix}"
    if candidate not in used:
        return candidate
    candidate = f"{base_name}{suffix}__{source_key}"
    if candidate not in used:
        return candidate
    candidate = f"{base_name}{suffix}__{source_path.stem}"
    if candidate not in used:
        return candidate
    index = 2
    while f"{candidate}_{index}" in used:
        index += 1
    return f"{candidate}_{index}"


def decompose_sources(
    sources: Sequence[Tuple[Path, str, bool]],
    output_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """拆解多个来源文件并写出独立配置与索引。

    参数
    ----
    sources:
        ``(path, name_suffix, requested)`` 列表。``name_suffix`` 会追加到配置名
        与文件名；``requested`` 标记该来源是否属于用户最初指定的两个文件。
    output_dir:
        输出目录。
    force:
        内容不同是否允许覆盖。
    dry_run:
        只计算与打印，不写盘。

    返回
    ----
    dict
        manifest（同时写入 ``index.yaml``）。
    """
    output_dir = output_dir.resolve()
    manifests: List[Dict[str, Any]] = []
    configs: List[Dict[str, Any]] = []
    used_names: Dict[str, str] = {}

    for source_path, suffix, requested in sources:
        source_path = source_path.resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"权重系数文件不存在: {source_path}")
        with source_path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, Mapping) or not payload:
            raise ValueError(f"{source_path} 顶层必须是非空映射")
        configs_by_name = {
            str(raw.get("name") or key): raw
            for key, raw in payload.items()
            if isinstance(raw, Mapping)
        }
        source_names: List[str] = []
        for source_key, raw in payload.items():
            if not isinstance(raw, Mapping):
                raise ValueError(f"{source_path} 的配置 {source_key!r} 不是映射")
            base_name = str(raw.get("name") or source_key).strip()
            if not base_name:
                raise ValueError(f"{source_path} 的配置 {source_key!r} 缺少 name")
            forced_name = _unique_name(
                base_name,
                suffix=suffix,
                source_key=str(source_key),
                source_path=source_path,
                used=used_names,
            )
            used_names[forced_name] = str(source_path)
            normalized = _normalize_config(
                raw,
                configs_by_name,
                source_key=str(source_key),
                source_path=source_path,
                forced_name=forced_name,
            )
            filename = f"{_safe_filename(forced_name)}.json"
            output_path = output_dir / filename
            coefficients = normalized["coefficients"]
            nonzero = sum(1 for value in coefficients.values() if value != 0.0)
            values = list(coefficients.values())
            record = {
                "name": forced_name,
                "file": filename,
                "path": _display_path(output_path),
                "source_file": str(source_path.relative_to(PROJECT_ROOT)),
                "source_sha256": _sha256(source_path),
                "source_key": str(source_key),
                "original_name": str(raw.get("name") or source_key),
                "description": str(raw.get("description") or ""),
                "type": "linear_weighted_sum",
                "original_type": normalized["original_type"],
                "r": raw.get("r"),
                "intercept": normalized["intercept"],
                "n_coefficients": len(coefficients),
                "n_nonzero": nonzero,
                "coefficient_min": min(values) if values else None,
                "coefficient_max": max(values) if values else None,
                "requested": bool(requested),
            }
            configs.append(record)
            source_names.append(forced_name)

            output_payload = {"model_weight_coeff": normalized}
            text = json.dumps(output_payload, ensure_ascii=False, indent=2) + "\n"
            output_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            record["sha256"] = output_sha
            if dry_run:
                print(f"[dry-run] {output_path}  <- {source_path.name}:{source_key}")
            else:
                output_dir.mkdir(parents=True, exist_ok=True)
                if output_path.exists():
                    existing = output_path.read_text(encoding="utf-8")
                    if existing == text:
                        print(f"[skip]    {output_path}（内容相同）")
                    elif not force:
                        raise FileExistsError(
                            f"{output_path} 已存在且内容不同；确认后加 --force 覆盖"
                        )
                    else:
                        output_path.write_text(text, encoding="utf-8")
                        print(f"[write]   {output_path}（覆盖）")
                else:
                    output_path.write_text(text, encoding="utf-8")
                    print(f"[write]   {output_path}")

        manifests.append({
            "path": str(source_path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(source_path),
            "requested": bool(requested),
            "suffix": suffix,
            "configs": source_names,
        })

    manifest = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
        "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
        "n_configs": len(configs),
        "sources": manifests,
        "configs": configs,
        "notes": [
            "每个 JSON 顶层仍使用 model_weight_coeff 键，兼容单配置 loader。",
            "系数键保留 diff_ 前缀；计算时由 CASH-CRS 剥离前缀。",
            "r 与 coefficients 可能来自不同次拟合，实验时应同时记录 intercept 与系数范围。",
            "first_OLS_All_Features 的 r=0.477291（第18次）但系数对应第20次拟合（r≈0.5166）。",
        ],
    }
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        index_path = output_dir / "index.yaml"
        index_text = yaml.safe_dump(
            manifest, allow_unicode=True, sort_keys=False, default_flow_style=False,
        )
        index_path.write_text(index_text, encoding="utf-8")
        print(f"[write]   {index_path}")
    else:
        print("[dry-run] 不写 index.yaml")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把多配置权重系数文件拆成一个文件一个配置",
    )
    parser.add_argument(
        "--sources", nargs="*", default=None,
        help="自定义来源 JSON；默认使用用户指定的两个文件。",
    )
    parser.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUT_DIR),
        help=f"输出目录；默认 {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--include-18th", action="store_true",
        help="额外拆解第十八次实验的 权重组合_模型系数.json，配置名加 _18th 后缀。",
    )
    parser.add_argument("--force", action="store_true", help="允许覆盖内容不同的已有文件")
    parser.add_argument("--dry-run", action="store_true", help="只打印，不写盘")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    sources: List[Tuple[Path, str, bool]] = []
    if args.sources:
        sources.extend((Path(item).expanduser(), "", False) for item in args.sources)
    else:
        sources.extend((path, "", True) for path in DEFAULT_SOURCES)
    if args.include_18th:
        sources.append((EIGHTEENTH_SOURCE, "_18th", False))

    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (PROJECT_ROOT / output_dir).resolve()

    manifest = decompose_sources(
        sources, output_dir, force=args.force, dry_run=args.dry_run,
    )
    print("=" * 72)
    print(f"配置数: {manifest['n_configs']}")
    print(
        f"{'name':38s} {'r':>9s} {'intercept':>12s} {'nonzero':>8s} "
        f"{'range':>24s}  来源"
    )
    for item in manifest["configs"]:
        r_value = item["r"]
        r_text = f"{float(r_value):9.4f}" if isinstance(r_value, (int, float)) else f"{str(r_value):>9s}"
        value_range = (
            f"[{item['coefficient_min']:.4f}, {item['coefficient_max']:.4f}]"
            if item["coefficient_min"] is not None else "-"
        )
        print(
            f"{item['name']:38s} {r_text} {item['intercept']:12.6f} "
            f"{item['n_nonzero']:4d}/{item['n_coefficients']:<3d} "
            f"{value_range:>24s}  {item['source_key']}"
        )
    print("=" * 72)
    print("下一步: 运行 CASH-CRS 相似度对比计划，见 README 的“相似度计算方式对比”一节。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
