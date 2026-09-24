import argparse
import csv
import gzip
import os
import re
from typing import Optional


DEFAULT_DATASETS_TO_EXPORT = [
    "monk3",
    "chess",
    "wdbc",
    "cars1",
    "parity5+5",
    "segmentation",
    "prnn_synth",
    "hungarian",
    "flare",
    "cloud",
    "heart-statlog",
    "led7",
    "saheart",
    "spectf",
    "movement_libras",
    "mfeat-pixel",
    "GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_75_EDM-2_001",
    "Hill_Valley_with_noise",
    "heart-h",
    "car-evaluation",
    "analcatdata_cyyoung9302",
    "GAMETES_Epistasis_2-Way_20atts_0.4H_EDM-1_1",
    "iris",
    "liver-disorder",
    "allhyper",
    "analcatdata_dmft",
    "Hill_Valley_without_noise",
    "mofn-3-7-10",
    "wine-quality-red",
    "balance-scale",
    "waveform-40",
    "mfeat-fourier",
    "mfeat-karhunen",
    "colic",
    "corral",
    "mfeat-morphological",
    "analcatdata_boxing2",
    "crx",
    "fars",
    "dermatology",
    "banana",
    "profb",
    "schizo",
    "splice",
    "cmc",
    "lupus",
    "solar-flare_2",
    "hypothyroid",
    "kddcup",
    "wine-recognition",
    "optdigits",
    "magic",
    "satimage",
    "house-votes-84",
    "irish",
    "mux6",
    "hayes-roth",
    "wine-quality-white",
    "promoters",
    "credit-a",
    "krkopt",
    "analcatdata_bankruptcy",
    "contraceptive",
    "auto",
    "allbp",
    "pima",
    "new-thyroid",
    "horse-colic",
    "vehicle",
    "collins",
    "postoperative-patient-data",
    "letter",
    "glass2",
    "parity5",
    "dis",
    "threeOf9",
    "analcatdata_fraud",
    "pendigits",
    "breast-cancer",
    "hepatitis",
    "flags",
    "australian",
    "agaricus-lepiota",
    "cars",
    "churn",
    "confidence",
    "biomed",
    "heart-c",
    "monk2",
    "mushroom",
    "analcatdata_happiness",
    "ionosphere",
    "calendarDOW",
    "german",
    "spambase",
    "analcatdata_boxing1",
    "analcatdata_asbestos",
    "molecular-biology_promoters",
    "cleve",
    "analcatdata_aids",
    "GAMETES_Epistasis_3-Way_20atts_0.2H_EDM-1_1",
    "phoneme",
    "clean1",
    "ring",
    "kr-vs-kp",
    "monk1",
    "solar-flare_1",
    "prnn_fglass",
    "GAMETES_Epistasis_2-Way_20atts_0.1H_EDM-1_1",
    "glass",
    "analcatdata_japansolvent",
    "twonorm",
    "vowel",
    "cleveland-nominal",
    "yeast",
    "breast-w",
    "waveform-21",
    "GAMETES_Heterogeneity_20atts_1600_Het_0.4_0.2_50_EDM-2_001",
    "tokyo1",
    "car",
    "ann-thyroid",
    "breast",
    "mfeat-factors",
    "mfeat-zernike",
    "analcatdata_cyyoung8092",
    "vote",
    "cleveland",
    "nursery",
    "bupa",
    "backache",
    "allhypo",
    "labor",
    "shuttle",
    "texture",
    "connect-4",
    "sonar",
    "xd6",
    "appendicitis",
    "breast-cancer-wisconsin",
    "coil2000",
    "clean2",
    "haberman",
    "page-blocks",
    "analcatdata_lawsuit",
    "analcatdata_germangss",
    "tic-tac-toe",
    "lymphography",
    "spect",
    "allrep",
    "led24",
    "dna",
    "buggyCrx",
    "soybean",
    "titanic",
    "ecoli",
    "tae",
    "analcatdata_authorship",
    "analcatdata_creditscore",
    "adult",
    "GAMETES_Epistasis_2-Way_1000atts_0.4H_EDM-1_EDM-1_1",
    "sleep",
    "diabetes",
    "prnn_crabs",
    "credit-g",
]


def default_pmlb_datasets_root() -> str:
    return r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\参考、阅读论文\PMLB\pmlb\datasets"


def default_export_dir() -> str:
    return r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\tools\3.PMLB\data"


def normalize_dataset_name(name: str) -> str:
    s = name.strip().lower()
    s = s.replace("_", "-")
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"[^a-z0-9\-\+]+", "", s)
    return s


def build_dataset_dir_index(datasets_root: str) -> dict:
    index: dict[str, list[str]] = {}
    for entry in os.scandir(datasets_root):
        if not entry.is_dir():
            continue
        norm = normalize_dataset_name(entry.name)
        index.setdefault(norm, []).append(entry.path)
        if norm.startswith("-deprecated-"):
            index.setdefault(norm.replace("-deprecated-", ""), []).append(entry.path)
        if norm.startswith("deprecated-"):
            index.setdefault(norm.replace("deprecated-", ""), []).append(entry.path)
    return index


def find_dataset_file(dataset_id: str, index: dict) -> Optional[str]:
    candidates = [dataset_id, dataset_id.replace("_", "-"), dataset_id.replace("-", "_")]
    for c in candidates:
        norm = normalize_dataset_name(c)
        for d in index.get(norm, []):
            base = os.path.basename(d)
            preferred = os.path.join(d, f"{base}.tsv.gz")
            if os.path.exists(preferred):
                return preferred
            preferred2 = os.path.join(d, f"{base}.tsv")
            if os.path.exists(preferred2):
                return preferred2
            for fname in sorted(os.listdir(d)):
                if fname.endswith(".tsv.gz"):
                    return os.path.join(d, fname)
            for fname in sorted(os.listdir(d)):
                if fname.endswith(".tsv"):
                    return os.path.join(d, fname)
    return None


def convert_tsv_to_csv(input_path: str, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if input_path.endswith(".gz"):
        f_in = gzip.open(input_path, "rt", encoding="utf-8", errors="replace", newline="")
    else:
        f_in = open(input_path, "rt", encoding="utf-8", errors="replace", newline="")

    try:
        reader = csv.reader(f_in, delimiter="\t")
        with open(output_path, "w", encoding="utf-8", newline="") as f_out:
            writer = csv.writer(f_out)
            for row in reader:
                writer.writerow(row)
    finally:
        f_in.close()


def export_datasets_to_csv(datasets_root: str, export_dir: str, dataset_ids: list[str]) -> dict:
    index = build_dataset_dir_index(datasets_root)
    stats = {"requested": len(dataset_ids), "exported": 0, "missing": 0}
    missing: list[str] = []

    for ds in dataset_ids:
        ds = str(ds).strip()
        if not ds:
            continue

        src = find_dataset_file(ds, index)
        if src is None:
            stats["missing"] += 1
            missing.append(ds)
            continue

        dst = os.path.join(export_dir, f"{ds}.csv")
        convert_tsv_to_csv(src, dst)
        stats["exported"] += 1

    if missing:
        print(f"Missing datasets ({len(missing)}):")
        for m in missing:
            print(m)

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", dest="datasets_root", default=default_pmlb_datasets_root())
    parser.add_argument("--export-dir", dest="export_dir", default=default_export_dir())
    parser.add_argument("--datasets", dest="datasets", default="")
    args = parser.parse_args()

    dataset_ids = DEFAULT_DATASETS_TO_EXPORT
    if str(args.datasets).strip():
        dataset_ids = [x.strip() for x in str(args.datasets).split(",") if x.strip()]

    stats = export_datasets_to_csv(
        datasets_root=args.datasets_root,
        export_dir=args.export_dir,
        dataset_ids=dataset_ids,
    )

    print(
        " ".join(
            [
                "Export done.",
                f"requested={stats['requested']}",
                f"exported={stats['exported']}",
                f"missing={stats['missing']}",
                f"export_dir={args.export_dir}",
            ]
        )
    )


if __name__ == "__main__":
    main()

