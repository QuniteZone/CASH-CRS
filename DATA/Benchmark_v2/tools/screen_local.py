#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Screen the local OpenML CSV snapshot for large / high-dimensional datasets
that are absent from the CASH knowledge base.

Only metadata is read: the file name gives the OpenML id, the header gives the
feature count, and ``wc -l`` gives an upper bound on the row count.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
SRC = PROJECT / "DATA" / "SourceDatasets"
KB = PROJECT / "DATA" / "Storage" / "cash_kb.db"
OUT = Path(__file__).resolve().parents[1] / "local_screen.csv"


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def main() -> int:
    con = sqlite3.connect(KB)
    names, ids = set(), set()
    for (value,) in con.execute(
        "SELECT value FROM kv_store WHERE json_extract(value,'$.Dataset_Meta_Info.Name') IS NOT NULL"
    ):
        meta = json.loads(value)["Dataset_Meta_Info"]
        name = str(meta.get("Name", ""))
        names.add(norm(name))
        match = re.search(r"_(\d+)$", name)
        if match:
            ids.add(int(match.group(1)))
    con.close()
    print(f"KB: {len(names)} names, {len(ids)} ids")

    rows = []
    for path in sorted(SRC.glob("*.csv")):
        stem = path.stem
        match = re.match(r"^(?P<name>.+)_(?P<id>\d+)$", stem)
        if not match:
            continue
        name, oid = match.group("name"), int(match.group("id"))
        in_kb = oid in ids or norm(name) in names
        try:
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                header = next(csv.reader(fh))
            n_features = len(header) - 1
        except Exception:
            continue
        # wc -l is an upper bound: quoted fields may contain newlines.
        with path.open("rb") as fh:
            n_lines = sum(1 for _ in fh)
        rows.append(
            {
                "stem": stem,
                "openml_id": oid,
                "in_kb": in_kb,
                "n_features": n_features,
                "n_rows_upper": n_lines - 1,
                "mb": round(path.stat().st_size / 1e6, 1),
            }
        )

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    cand = df[(~df.in_kb) & (df.n_features >= 50) & (df.n_rows_upper >= 1000)]
    cand = cand.sort_values(["n_features", "n_rows_upper"], ascending=False)
    print(f"scanned {len(df)} CSVs; {int((~df.in_kb).sum())} outside KB")
    print(cand.head(40).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
