"""QG-CASH（QGen-CASH）运行期辅助包：槽位、提示词、实例化、生成。

目录布局::

    baselines/hpo/
    ├── QG-CASH.py         # 优化器主体（QGCASH，派生自 KTGCASH）
    └── QG-CASH/
        ├── __init__.py     # 显式加载外层 QG-CASH.py 并导出 QGCASH
        ├── slots.py        # 槽位调度（精修/换族/探索）
        ├── prompt.py       # 9 段式提示词
        ├── generate.py     # LLM 调用 / 解析 / 修复（复用 KTG 调用层）
        └── instantiate.py  # 候选 → ConfigSpace 配置

与 ``KTG-CASH`` 包的分工相同，但**不含地形/节点/边**：上下文只有本任务
的实测证据（族排行榜、当前最优、最近实测）与检索队列余项。

**为什么需要这个 `__init__.py`**：同目录下同时存在 ``QG-CASH.py`` 与
``QG-CASH/`` 时，Python 会优先把目录当成包；本文件按文件路径加载外层
运行模块，并以 ``baselines.hpo.QG-CASH._runtime`` 注册到 ``sys.modules``。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PACKAGE = "baselines.hpo.QG-CASH"
_RUNTIME_NAME = f"{_PACKAGE}._runtime"
_RUNTIME_FILE = Path(__file__).resolve().parent.parent / "QG-CASH.py"

if _RUNTIME_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_FILE)
    if _spec is None or _spec.loader is None:  # pragma: no cover
        raise ImportError(f"无法加载 QG-CASH 运行模块: {_RUNTIME_FILE}")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = _module
    _spec.loader.exec_module(_module)

QGCASH = sys.modules[_RUNTIME_NAME].QGCASH

__all__ = ["QGCASH", "prompt", "slots", "instantiate", "generate"]
