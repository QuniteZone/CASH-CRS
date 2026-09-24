
import sys
import os
from pathlib import Path

hpobench_dir = r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\参考、阅读论文\HPOBench\HPOBench"
print(f"HPOBench Dir: {hpobench_dir}")
print(f"Exists: {os.path.exists(hpobench_dir)}")

def _extend_sys_path(hpobench_dir: str):
    path = Path(hpobench_dir)
    if (path / "hpobench").exists():
        print(f"Found hpobench package in {path}")
        sys.path.insert(0, str(path))
    else:
        print(f"Did not find hpobench package in {path}, trying parent")
        sys.path.insert(0, str(path.parent))

_extend_sys_path(hpobench_dir)
print(f"Sys Path: {sys.path[0]}")

try:
    import hpobench
    print(f"Successfully imported hpobench from {hpobench.__file__}")
except ImportError as e:
    print(f"Failed to import hpobench: {e}")

data_dir = r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\tools\4.HPOBench\ModelData"
print(f"Data Dir: {data_dir}")
print(f"Exists: {os.path.exists(data_dir)}")

# Check one file
lr_path = Path(data_dir) / "lr"
if lr_path.exists():
    print(f"LR dir exists with {len(list(lr_path.iterdir()))} items")
else:
    print("LR dir missing")
