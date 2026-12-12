"""KTG-CASH 运行期辅助包：地形层、提示词、生成、实例化、任务账本。

目录布局::

    baselines/hpo/
    ├── KTG-CASH.py         # 优化器主体（KTGCASH，派生自 KT-CASH 第一阶段）
    └── KTG-CASH/
        ├── __init__.py     # 显式加载外层 KTG-CASH.py 并导出 KTGCASH
        ├── schema.py       # LLM 输出契约与校验
        ├── landscape.py    # 块加载、激活、复合块、节点定位
        ├── prompt.py       # 提示词渲染与截断
        ├── generate.py     # LLM 调用 / 解析 / 修复
        ├── instantiate.py  # 候选 → ConfigSpace 配置
        └── taskledger.py   # 在线任务层（收缩后的节点得分）

**为什么需要这个 `__init__.py`**：同目录下同时存在 ``KTG-CASH.py`` 与
``KTG-CASH/`` 时，Python 会优先把目录当成包；本文件按文件路径加载外层
运行模块，并以 ``baselines.hpo.KTG-CASH._runtime`` 注册到 ``sys.modules``。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_PACKAGE = "baselines.hpo.KTG-CASH"
_RUNTIME_NAME = f"{_PACKAGE}._runtime"
_RUNTIME_FILE = Path(__file__).resolve().parent.parent / "KTG-CASH.py"

if _RUNTIME_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_RUNTIME_NAME, _RUNTIME_FILE)
    if _spec is None or _spec.loader is None:  # pragma: no cover
        raise ImportError(f"无法加载 KTG-CASH 运行模块: {_RUNTIME_FILE}")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_RUNTIME_NAME] = _module
    _spec.loader.exec_module(_module)

KTGCASH = sys.modules[_RUNTIME_NAME].KTGCASH

__all__ = ["KTGCASH"]
