#!/usr/bin/env python3
"""Print one compact progress line for the offline selection replay."""
from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiences/7.QG_CASH_Results/results/qg_selection_replay"
LOG = ROOT / "experiences/7.QG_CASH_Results/analysis/replay_full.log"


def main() -> None:
    now = time.strftime("%H:%M:%S")
    parts = [f"[{now}]"]
    if not LOG.exists():
        print(" ".join(parts + ["waiting for replay log"]))
        return
    text = LOG.read_text(encoding="utf-8", errors="replace")
    current = "starting"
    matches = re.findall(r"\[(\d+)/(\d+)\]\s+(\S+)", text)
    if matches:
        number, total, dataset = matches[-1]
        current = f"{number}/{total} {dataset}"
    rows = 0
    refits = {"logloss_first": 0, "one_se": 0}
    try:
        frame = pd.read_csv(RESULTS / "per_dataset.csv")
        rows = len(frame)
        for rule in refits:
            column = f"{rule}_test_loss"
            if column in frame:
                refits[rule] = int(frame[column].notna().sum())
    except Exception:  # noqa: BLE001 - 文件正在写入时可能暂时不可读
        pass
    errors = text.count("ERROR ")
    done = "[replay] done." in text
    parts.append(f"current={current}")
    parts.append(f"rows_done={rows}/18")
    parts.append(f"refits logloss={refits['logloss_first']} one_se={refits['one_se']}")
    parts.append(f"errors={errors}")
    parts.append(f"status={'DONE' if done else 'RUNNING'}")
    print(" ".join(parts))


if __name__ == "__main__":
    main()
