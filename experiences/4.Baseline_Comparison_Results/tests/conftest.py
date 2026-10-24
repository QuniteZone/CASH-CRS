"""让测试可以直接 import 本目录的入口脚本。"""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIENCE_ROOT = Path(__file__).resolve().parents[1]
if str(EXPERIENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPERIENCE_ROOT))
