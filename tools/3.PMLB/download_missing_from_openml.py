import argparse
import os
import re
from typing import Optional

import openml
import pandas as pd


DEFAULT_MISSING_NAMES = [
    "cars1",
    "liver-disorder",
    "promoters",
]


def default_output_dir() -> str:
    return r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\tools\3.PMLB\data"


def default_cache_dir() -> str:
    return r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\tools\3.PMLB\openml_cache"


def sanitize_filename(name: str) -> str:
    s = name.strip()
    s = re.sub(r"[\\/:*?\"<>|]", "_", s)
    return s


def normalize_name(s: str) -> str:
    s = s.strip().lower()
    s = s.replace("_", "-")
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"[^a-z0-9\-\+]+", "", s)
    return s


def choose_candidate(candidates: pd.DataFrame) -> int:
    cols = candidates.columns
    for c in ["NumberOfInstances", "number_of_instances", "n_instances"]:
        if c in cols:
            candidates = candidates.sort_values(by=c, ascending=False)
            break
    return int(candidates.iloc[0]["did"])


def resolve_openml_did_by_name(dataset_name: str, datasets: pd.DataFrame) -> Optional[int]:
    exact = datasets[datasets["name"] == dataset_name]
    if not exact.empty:
        return choose_candidate(exact)

    exact_ci = datasets[datasets["name"].str.lower() == dataset_name.lower()]
    if not exact_ci.empty:
        return choose_candidate(exact_ci)

    n = normalize_name(dataset_name)
    datasets_norm = datasets.assign(_norm=datasets["name"].astype(str).map(normalize_name))
    norm_exact = datasets_norm[datasets_norm["_norm"] == n]
    if not norm_exact.empty:
        return choose_candidate(norm_exact)

    variants = {n}
    variants.add(n.replace("-", ""))
    if n.endswith("s"):
        variants.add(n[:-1])
    else:
        variants.add(n + "s")

    norm_loose = datasets_norm[datasets_norm["_norm"].isin(variants)]
    if not norm_loose.empty:
        return choose_candidate(norm_loose)

    contains = datasets_norm[datasets_norm["_norm"].str.contains(re.escape(n), na=False)]
    if not contains.empty:
        return choose_candidate(contains)

    return None


def download_openml_dataset_by_name(dataset_name: str, output_dir: str, datasets: pd.DataFrame) -> Optional[str]:
    did = resolve_openml_did_by_name(dataset_name, datasets)
    if did is None:
        return None

    dataset = openml.datasets.get_dataset(did, download_data=True)
    target = dataset.default_target_attribute
    X, y, _, _ = dataset.get_data(target=target, dataset_format="dataframe")

    df = X.copy()
    if y is not None and target is not None:
        target_name = str(target)
        if target_name in df.columns:
            target_name = f"{target_name}_target"
        df[target_name] = y

    out_path = os.path.join(output_dir, f"{sanitize_filename(dataset_name)}.csv")
    df.to_csv(out_path, index=False)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", dest="output_dir", default=default_output_dir())
    parser.add_argument("--cache-dir", dest="cache_dir", default=default_cache_dir())
    parser.add_argument("--names", dest="names", default="")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    openml.config.set_root_cache_directory(args.cache_dir)

    names = DEFAULT_MISSING_NAMES
    if str(args.names).strip():
        names = [x.strip() for x in str(args.names).split(",") if x.strip()]

    missing = []
    downloaded = []

    print("Listing OpenML datasets...")
    datasets = openml.datasets.list_datasets(output_format="dataframe")

    for name in names:
        out = os.path.join(args.output_dir, f"{sanitize_filename(name)}.csv")
        if os.path.exists(out):
            downloaded.append(out)
            continue
        path = download_openml_dataset_by_name(name, args.output_dir, datasets)
        if path is None:
            missing.append(name)
        else:
            downloaded.append(path)

    if missing:
        print("Not found on OpenML (exact name match):")
        for m in missing:
            print(m)
    print(f"Downloaded/exists: {len(downloaded)}")


if __name__ == "__main__":
    main()
