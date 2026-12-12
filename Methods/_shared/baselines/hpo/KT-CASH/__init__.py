"""KT-CASH 运行期辅助包：规则表、账本、候选策略、LLM 决策。

目录布局（由用户指定）::

    baselines/hpo/
    ├── KT-CASH.py          # 优化器主体（KTCASH，复制自 CASH-CRS 后改造）
    └── KT-CASH/
        ├── __init__.py     # 本文件：显式加载外层 KT-CASH.py 并导出 KTCASH
        ├── rules.py        # 规则表加载、当前桶判定、ADJUST 应用
        ├── ledger.py       # 任务账本：局部 Δz、收缩效应、局部冲突
        ├── policy.py       # 每轮候选池、贪心兜底、消融开关
        └── llm.py          # LLM 调用与 JSON 解析

**为什么需要这个 `__init__.py`**：同目录下同时存在 ``KT-CASH.py`` 与
``KT-CASH/`` 时，Python 的导入系统会优先把目录当成包，因此
``baselines.hpo.KT-CASH`` 解析到本包而不是那个文件。为了让
``import_module("baselines.hpo.KT-CASH").KTCASH`` 仍然可用，本文件显式按
文件路径加载外层 ``KT-CASH.py``，并以
``baselines.hpo.KT-CASH._runtime`` 的名字注册到 ``sys.modules``。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PACKAGE = "baselines.hpo.KT-CASH"
_RUNTIME_NAME = f"{_PACKAGE}._runtime"
_RUNTIME_FILE = Path(__file__).resolve().parent.parent / "KT-CASH.py"

if _RUNTIME_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_FILE)
    if _spec is None or _spec.loader is None:  # pragma: no cover - 文件缺失时明确报错
        raise ImportError(f"无法加载 KT-CASH 运行模块: {_RUNTIME_FILE}")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = _module
    _spec.loader.exec_module(_module)

KTCASH = sys.modules[_RUNTIME_NAME].KTCASH

__all__ = ["KTCASH"]
