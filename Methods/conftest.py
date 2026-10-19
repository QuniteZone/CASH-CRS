"""让 ``_tests`` 和入口脚本无需额外配置即可导入共享实现包。"""

import os
import sys

_SHARED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared")
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)
