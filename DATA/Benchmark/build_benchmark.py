#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the CASH-CRS cold-start benchmark in one pass.

What this script does
---------------------
1. Downloads the 35 benchmark datasets from OpenML by ``data_id`` (if missing).
2. Profiles every dataset: rows, columns, feature types, discrete/continuous
   counts, missing values, duplicates, target distribution, cleaned description
   and official quality metadata.
3. Writes one ``metadata.json`` per dataset, plus consolidated
   ``dataset_index.csv``, ``dataset_index.json`` and ``dataset_overview.md``.
4. Validates the intended composition (21 classification + 14 regression) and
   the row/feature limits.

Dataset descriptions are stored in ``CLEAN_DESCRIPTIONS`` below. They were
rewritten from the OpenML text to remove author/citation/URL boilerplate and
per-attribute listings, keeping only what the dataset is and what the task is.

Usage
-----
    python3 build_benchmark.py                    # download missing + profile all
    python3 build_benchmark.py --force-download   # re-download everything
    python3 build_benchmark.py --skip-download    # profile existing data.csv only
    python3 build_benchmark.py --only 59,312      # subset
    python3 build_benchmark.py --no-api           # skip OpenML qualities/version/licence

Only ``data.csv`` and ``metadata.json`` are kept per dataset. The OpenML cache
lives in the hidden ``.openml_cache/`` directory and can be deleted at any time.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml


# ---------------------------------------------------------------------------
# Benchmark definition
# ---------------------------------------------------------------------------

# Integer features with at most this many distinct values are counted as
# discrete; integer features above it are counted as continuous.
DISCRETE_INT_MAX_UNIQUE = 20

OPENML_QUALITIES = [
    "NumberOfInstances",
    "NumberOfFeatures",
    "NumberOfClasses",
    "NumberOfNumericFeatures",
    "NumberOfSymbolicFeatures",
    "NumberOfBinaryFeatures",
    "NumberOfMissingValues",
    "NumberOfInstancesWithMissingValues",
    "PercentageOfMissingValues",
    "PercentageOfBinaryFeatures",
    "MajorityClassSize",
    "MinorityClassSize",
    "MajorityClassPercentage",
    "MinorityClassPercentage",
    "ClassEntropy",
]

DATASETS: list[dict[str, Any]] = [
    # ---------------- classification (19) ----------------
    {"openml_id": 59, "name": "ionosphere", "label": "ionosphere_59",
     "task_type": "classification", "domain": "物理/雷达",
     "target_column": "class", "notes": "雷达电离层；二分类。"},
    {"openml_id": 336, "name": "SPECT", "label": "SPECT_336",
     "task_type": "classification", "domain": "医学影像",
     "target_column": "OVERALL_DIAGNOSIS", "notes": "SPECT 医学影像；二分类。"},
    {"openml_id": 826, "name": "sensory", "label": "sensory_826",
     "task_type": "classification", "domain": "食品感官",
     "target_column": "binaryClass", "notes": "sensory 的 binaryClass 版本；原始目标为连续评分。"},
    {"openml_id": 40682, "name": "thyroid-new", "label": "thyroid-new_40682",
     "task_type": "classification", "domain": "医学",
     "target_column": "class", "notes": "甲状腺；3 类多分类。"},
    {"openml_id": 40663, "name": "calendarDOW", "label": "calendarDOW_40663",
     "task_type": "classification", "domain": "时间/日历",
     "target_column": "class", "notes": "星期几预测；5 类多分类。"},
    {"openml_id": 951, "name": "arsenic-male-lung", "label": "arsenic-male-lung_951",
     "task_type": "classification", "domain": "毒理学",
     "target_column": "binaryClass", "notes": "events 计数目标的 binaryClass 版本；二分类。"},
    {"openml_id": 40693, "name": "xd6", "label": "xd6_40693",
     "task_type": "classification", "domain": "合成/人工",
     "target_column": "class", "notes": "合成/人工数据；二分类。"},
    {"openml_id": 451, "name": "irish", "label": "irish_451",
     "task_type": "classification", "domain": "教育",
     "target_column": "Leaving_Certificate", "notes": "爱尔兰离校证书；低维二分类。"},
    {"openml_id": 450, "name": "analcatdata_lawsuit", "label": "analcatdata_lawsuit_450",
     "task_type": "classification", "domain": "法律",
     "target_column": "Laid.off", "notes": "法律诉讼；低维二分类。"},
    {"openml_id": 312, "name": "scene", "label": "scene_312",
     "task_type": "classification", "domain": "图像",
     "target_column": "Urban",
     "drop_from_features": ["Beach", "Sunset", "FallFoliage", "Field", "Mountain"],
     "notes": "多标签 scene 数据集，本次固定目标为 Urban；另外 5 个标签不作为特征。"},
    {"openml_id": 40713, "name": "dis", "label": "dis_40713",
     "task_type": "classification", "domain": "医学",
     "target_column": "class", "notes": "疾病/医学；二分类。"},
    {"openml_id": 57, "name": "hypothyroid", "label": "hypothyroid_57",
     "task_type": "classification", "domain": "医学",
     "target_column": "Class", "notes": "甲状腺；4 类多分类。"},
    {"openml_id": 728, "name": "analcatdata_supreme", "label": "analcatdata_supreme_728",
     "task_type": "classification", "domain": "人工/统计",
     "target_column": "binaryClass", "notes": "analcatdata_supreme 的 binaryClass 版本；二分类。"},
    {"openml_id": 4552, "name": "BachChoralHarmony", "label": "BachChoralHarmony_4552",
     "task_type": "classification", "domain": "音乐",
     "target_column": "V17", "notes": "巴赫合唱和声；102 类高基数、长尾，建议单独报告。"},
    {"openml_id": 40666, "name": "clean2", "label": "clean2_40666",
     "task_type": "classification", "domain": "合成/高维",
     "target_column": "class", "notes": "168 维高维；二分类。"},
    {"openml_id": 803, "name": "delta_ailerons", "label": "delta_ailerons_803",
     "task_type": "classification", "domain": "航空控制",
     "target_column": "binaryClass", "notes": "ailerons 回归数据的 binaryClass 版本；二分类。"},
    {"openml_id": 761, "name": "cpu_act", "label": "cpu_act_761",
     "task_type": "classification", "domain": "计算机性能",
     "target_column": "binaryClass", "notes": "cpu_act 回归数据的 binaryClass 版本；二分类。"},
    {"openml_id": 42477, "name": "default-of-credit-card-clients",
     "label": "default-of-credit-card-clients_42477",
     "task_type": "classification", "domain": "金融/信用",
     "target_column": "y", "notes": "信用卡违约；二分类。"},
    {"openml_id": 279, "name": "meta_stream_intervals.arff",
     "label": "meta_stream_intervals.arff_279",
     "task_type": "classification", "domain": "流数据",
     "target_column": "class", "notes": "流数据；11 类多分类。"},

    # ---------------- classification (2) ----------------
    {"openml_id": 1506, "name": "thoracic-surgery", "label": "thoracic-surgery_1506",
     "task_type": "classification", "domain": "医学",
     "target_column": "Class", "notes": "胸外科手术；二分类。"},
    {"openml_id": 1511, "name": "wholesale-customers", "label": "wholesale-customers_1511",
     "task_type": "classification", "domain": "商业",
     "target_column": "Channel", "notes": "批发客户渠道；二分类。"},

    # ---------------- regression (3) ----------------
    {"openml_id": 44962, "name": "forest_fires", "label": "forest_fires_44962",
     "task_type": "regression", "domain": "环境",
     "target_column": "area", "notes": "森林火灾面积；目标 area 零膨胀（247/517 为 0）。"},
    {"openml_id": 44960, "name": "energy_efficiency", "label": "energy_efficiency_44960",
     "task_type": "regression", "domain": "建筑/能源",
     "target_column": "heating_load", "drop_from_features": ["cooling_load"],
     "notes": "建筑能耗；固定目标 heating_load；cooling_load 不作为特征。"},
    {"openml_id": 44959, "name": "concrete_compressive_strength",
     "label": "concrete_compressive_strength_44959",
     "task_type": "regression", "domain": "材料/工程",
     "target_column": "strength", "notes": "混凝土抗压强度；连续目标。"},

    # ---------------- regression (11) ----------------
    {"openml_id": 541, "name": "socmob", "label": "socmob_541",
     "task_type": "regression", "domain": "社会科学",
     "target_column": "counts_for_sons_current_occupation", "notes": "社会流动；连续目标。"},
    {"openml_id": 44957, "name": "airfoil_self_noise", "label": "airfoil_self_noise_44957",
     "task_type": "regression", "domain": "工程/声学",
     "target_column": "sound_pressure", "notes": "翼型自噪声；连续目标。"},
    {"openml_id": 688, "name": "visualizing_soil", "label": "visualizing_soil_688",
     "task_type": "regression", "domain": "环境/土壤",
     "target_column": "track", "notes": "土壤可视化；连续目标。"},
    {"openml_id": 201, "name": "pol", "label": "pol_201",
     "task_type": "regression", "domain": "商业",
     "target_column": "foo", "notes": "波兰公司；OpenML 官方回归任务，目标 foo 仅 11 个取值。"},
    {"openml_id": 216, "name": "elevators", "label": "elevators_216",
     "task_type": "regression", "domain": "控制工程",
     "target_column": "Goal", "notes": "电梯控制；连续目标。"},
    {"openml_id": 537, "name": "houses", "label": "houses_537",
     "task_type": "regression", "domain": "房地产",
     "target_column": "median_house_value", "notes": "加州房价；连续目标。"},
    {"openml_id": 43174, "name": "superconduct", "label": "superconduct_43174",
     "task_type": "regression", "domain": "材料",
     "target_column": "critical_temp", "notes": "超导临界温度；81 维连续目标。"},
    {"openml_id": 574, "name": "house_16H", "label": "house_16H_574",
     "task_type": "regression", "domain": "房地产",
     "target_column": "price", "notes": "房价；连续目标。"},
    {"openml_id": 42495, "name": "delays_zurich_transport",
     "label": "delays_zurich_transport_42495",
     "task_type": "regression", "domain": "交通",
     "target_column": "delay", "notes": "苏黎世交通延误；连续目标。"},
    {"openml_id": 215, "name": "2dplanes", "label": "2dplanes_215",
     "task_type": "regression", "domain": "合成",
     "target_column": "y", "notes": "合成数据；目标几乎全唯一。"},
    {"openml_id": 42496, "name": "seattlecrime6", "label": "seattlecrime6_42496",
     "task_type": "regression", "domain": "城市/犯罪",
     "target_column": "Reported_Time", "notes": "西雅图犯罪；目标 29 个取值。"},
]

# Cleaned descriptions: rewritten from the raw OpenML descriptions to remove
# author/source/citation/licence boilerplate, URLs, per-attribute lists and
# other non-descriptive material. Keep them factual and dataset-specific.
CLEAN_DESCRIPTIONS: dict[int, str] = {
    57: "该数据集为甲状腺疾病记录，目标变量 Class 为四类多分类，包含正常及多种甲状腺功能减退类别。特征涵盖年龄、性别、用药、手术、甲状腺激素检测和转诊来源等临床信息。用于甲状腺疾病分类。",
    59: "该数据集为雷达电离层回波数据，来自 Goose Bay 雷达系统。任务是根据由复电磁信号自相关处理得到的特征，将雷达回波划分为二分类，目标变量 class 表示回波是否显示电离层结构。用于电离层回波识别与分类建模。",
    201: "该数据集为某商业电信应用的回归数据，目标变量 foo 为连续变量但仅取 11 个值。数据包含约 15000 个案例和 48 个建模特征，源自商业回归问题。用于回归建模与算法评估。",
    215: "该数据集为人工合成回归数据，目标变量 y 为连续变量。10 个属性按离散概率生成，目标由两条线性规则根据 X1 取值决定并加入噪声。包含 40768 个案例，用于回归算法测试。",
    216: "该数据集为电梯控制回归数据，目标变量 Goal 为连续变量，与飞机升降舵控制动作相关。数据来自 F16 飞机控制任务，但目标变量和属性与 ailerons 域不同。用于控制系统回归预测。",
    279: "该数据集为流式区间分类数据，目标变量 class 为 11 类多分类。样本以流式区间形式组织，用于评估流式或增量分类方法。",
    312: "该数据集为场景识别图像数据，原始问题包含 Beach、Sunset、Urban 等 6 个多标签场景。当前版本仅以 Urban 为目标做二分类，判断图像是否属于城市场景；包含 2407 个样本和 294 个 0 到 1 的数值特征，无缺失值。用于图像场景分类。",
    336: "该数据集为心脏 SPECT 影像诊断数据，包含 267 名患者的影像特征。任务是将患者判为正常或异常，目标变量 OVERALL_DIAGNOSIS 为二分类；特征由原始 SPECT 图像提取并处理为 22 个二值模式。用于心脏病辅助诊断分类。",
    450: "该数据集为法律诉讼相关的低维分类数据，目标变量 Laid.off 为二分类，预测个体是否被裁员。属于分类数据分析案例，特征维度较低。可用于二分类建模与案例分析。",
    451: "该数据集为爱尔兰教育过渡数据，样本为 1967 年 11 岁学童。目标变量 Leaving_Certificate 表示是否参加离校证书考试，为二分类；特征涉及性别、言语推理测试、教育水平、父亲职业声望和学校类型。用于教育结果预测。",
    537: "该数据集为加州房价回归数据，目标变量 median_house_value 为连续变量，基于 1990 年人口普查街区组数据。包含约 20640 个观测，特征涉及地理位置、人口密度和住房市场变量。用于房价中位数预测。",
    541: "该数据集为社会流动数据，目标变量 counts_for_sons_current_occupation 为连续计数，描述儿子当前职业的加权频数。数据以父亲职业、儿子职业、家庭结构和种族交叉表形式组织。用于社会流动与家庭结构影响的回归分析。",
    574: "该数据集为美国 1990 年人口普查衍生的房价回归数据，目标变量 price 为连续变量，预测区域房屋中位价格。包含 22784 个案例和 16 个建模特征，特征为人口组成和住房市场指标。属于较高难度的 House 16H 版本。",
    688: "该数据集为土壤可视化案例中的回归数据，目标变量 track 为连续值。数据包含土壤相关测量特征，主要用于回归建模和图形化探索分析。",
    728: "该数据集是 analcatdata_supreme 的二值化版本，目标变量 binaryClass 为二分类。原始数值目标按均值阈值转换为 P 和 N 两类。用于分类任务与算法评估。",
    761: "该数据集是 cpu_act 回归数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类。用于分类实验。",
    803: "该数据集是 ailerons 回归数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类。用于分类建模与算法比较。",
    826: "该数据集是原始 sensory 数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类，均值以下样本标为正类。用于分类算法实验。",
    951: "该数据集为男性肺癌砷暴露相关数据的二值化版本，目标变量 binaryClass 为二分类。原始事件计数目标按均值阈值转换为 P 和 N 两类。用于医学与暴露相关分类建模。",
    1506: "该数据集为胸外科肺癌手术数据，目标变量 Class 为二分类，预测患者术后一年内是否死亡。数据来自接受主要肺切除的患者，特征包括诊断、肺功能、术前症状和年龄等。用于术后生存预测。",
    1511: "该数据集为批发客户数据，目标变量 Channel 为二分类，区分 Horeca 酒店餐饮渠道与零售渠道。特征为客户在生鲜、奶制品、杂货、冷冻、洗涤纸品和熟食等品类的年支出，并包含区域信息。用于客户渠道分类。",
    4552: "该数据集为巴赫合唱和声数据，包含 60 首合唱曲的 5665 个事件。目标变量 V17 为和弦标签，共 102 类；每个事件由音高类别、低音和节拍等特征描述。用于高基数、长尾的和弦识别分类。",
    40663: "该数据集用于日历星期几预测，目标变量 class 为五类多分类。任务是根据日期相关特征判断样本对应的星期几，属于日历与日期模式分类问题。可用于多分类算法评估。",
    40666: "该数据集由 Musk 数据衍生而来，为 168 维高维二分类数据，目标变量 class 为二分类。任务是根据高维特征判断样本类别，适合用于高维分类实验。",
    40682: "该数据集为甲状腺相关医学分类数据，目标变量 class 为三类多分类。任务是根据临床或检验特征预测甲状腺状态类别，属于医学诊断场景。可用于甲状腺疾病的多分类建模。",
    40693: "该数据集为合成或人工分类数据，目标变量 class 为二分类。数据包含 9 个建模特征，其中一个与目标无关，目标由其余属性的析取范式公式加噪生成。常用于测试分类算法对噪声和无关特征的鲁棒性。",
    40713: "该数据集为疾病或医学相关分类数据，目标变量 class 为二分类。任务是根据样本特征预测疾病状态或医学类别，可用于二分类医学建模。",
    42477: "该数据集为台湾信用卡客户违约数据，目标变量 y 为二分类，预测客户下月是否违约。特征包括信用额度、性别、教育、婚姻、年龄、还款历史、账单金额和还款金额等。用于信用风险与违约预测。",
    42495: "该数据集为苏黎世公共交通延误数据，目标变量 delay 为连续变量，预测交通延误。数据覆盖 2016 年末的公共交通记录，包含时间与线路相关特征，并经过清洗和降采样。用于交通延误回归。",
    42496: "该数据集为西雅图犯罪报告数据，目标变量 Reported_Time 为时间相关变量，预测犯罪报告时间。数据来自西雅图警方犯罪记录，包含事件、日期和地点等特征，并经过降采样与特征编码。用于犯罪时间回归分析。",
    43174: "该数据集为超导材料数据，目标变量 critical_temp 为连续变量，预测超导临界温度。包含 21263 个超导体样本，前 81 列为提取的特征。用于材料科学中的超导性能回归。",
    44957: "该数据集为 NASA 翼型自噪声数据，目标变量 sound_pressure 为连续变量，预测翼型自噪声声压级。特征包括频率、攻角、弦长、自由流速和位移厚度，来自风洞声学测试。用于气动噪声回归。",
    44959: "该数据集为混凝土抗压强度数据，目标变量 strength 为连续变量，预测混凝土抗压强度。特征包括水泥、高炉矿渣、粉煤灰、水、减水剂、粗细骨料用量和龄期。用于土木工程材料性能回归。",
    44960: "该数据集为建筑能耗数据，目标变量 heating_load 为连续变量，预测建筑供暖负荷。样本为 768 种模拟建筑形状，特征包括相对紧凑度、表面积、墙体与屋顶面积、高度、朝向和玻璃面积等。用于建筑能效回归。",
    44962: "该数据集为葡萄牙东北部森林火灾数据，目标变量 area 为连续变量，预测过火面积。特征包括 Montesinho 公园坐标、月份、星期以及 FWI 气象指数、温度、湿度、风速和降雨等。目标零膨胀且明显偏斜，建模时常考虑对数变换。",
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")
    return slug or "dataset"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)


def clean_text(value: Any) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def short_text(value: Any, limit: int = 300) -> str:
    text = clean_text(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def to_number(value: Any) -> Any:
    """Convert OpenML quality strings to int/float when possible."""
    if isinstance(value, (list, dict)) or value is None or value == "":
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else number


def http_json(url: str, cache_path: Path, retries: int = 3, timeout: int = 40) -> Any:
    """GET JSON with a small on-disk cache and retries."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "CASH-CRS-Benchmark/1.0"}
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            cache_path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            return payload
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(min(10.0, 1.5 ** attempt))

    print(f"  WARN OpenML API failed: {url} ({type(last_error).__name__}: {last_error})")
    return None


def fetch_openml_info(dataset_id: int, cache_dir: Path) -> dict[str, Any]:
    """Fetch description + selected official qualities from the OpenML REST API."""
    data_payload = http_json(
        f"https://www.openml.org/api/v1/json/data/{dataset_id}",
        cache_dir / f"data_{dataset_id}.json",
    )
    qualities_payload = http_json(
        f"https://www.openml.org/api/v1/json/data/qualities/{dataset_id}",
        cache_dir / f"qualities_{dataset_id}.json",
    )

    description = data_payload.get("data_set_description", {}) if data_payload else {}
    qualities: dict[str, Any] = {}
    if qualities_payload:
        for item in qualities_payload.get("data_qualities", {}).get("quality", []):
            name = item.get("name")
            if name in OPENML_QUALITIES:
                qualities[name] = to_number(item.get("value"))

    return {
        "description": description.get("description", ""),
        "citation": description.get("citation", ""),
        "creator": description.get("creator", ""),
        "licence": description.get("licence", ""),
        "url": description.get("url", ""),
        "parquet_url": description.get("parquet_url", ""),
        "version": to_number(description.get("version")),
        "format": description.get("format", ""),
        "upload_date": description.get("upload_date", ""),
        "collection_date": description.get("collection_date", ""),
        "language": description.get("language", ""),
        "tags": description.get("tag", []),
        "paper_url": description.get("paper_url", ""),
        "original_data_url": description.get("original_data_url", ""),
        "default_target_attribute": description.get("default_target_attribute", ""),
        "md5_checksum": description.get("md5_checksum", ""),
        "qualities": qualities,
    }


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def dataset_folder(root: Path, entry: dict[str, Any]) -> Path:
    """Reuse an existing folder for the same OpenML ID, else create a new one."""
    existing = sorted((root / "datasets").glob(f"{int(entry['openml_id']):05d}_*"))
    if existing:
        return existing[0]
    return root / "datasets" / f"{int(entry['openml_id']):05d}_{slugify(entry['name'])}"


def download_dataset(
    entry: dict[str, Any],
    root: Path,
    force: bool,
    delay: float,
) -> Path:
    ds_dir = dataset_folder(root, entry)
    data_path = ds_dir / "data.csv"
    ds_dir.mkdir(parents=True, exist_ok=True)

    if data_path.exists() and not force:
        print(f"  reuse {data_path.relative_to(root)}")
        return ds_dir

    dataset_id = int(entry["openml_id"])
    print(f"  downloading OpenML data_id={dataset_id} ...")
    bunch = fetch_openml(
        data_id=dataset_id,
        as_frame=True,
        data_home=str(root / ".openml_cache"),
        parser="auto",
        n_retries=3,
        delay=1.0,
    )
    frame = bunch.frame.copy() if bunch.frame is not None else None
    if frame is None:
        raise RuntimeError("fetch_openml returned no DataFrame")

    target = entry["target_column"]
    if target not in frame.columns:
        # Some OpenML datasets return the target only in bunch.target.
        target_series = bunch.target
        if isinstance(target_series, pd.DataFrame):
            target_series = target_series[target]
        frame[target] = target_series

    frame.to_csv(data_path, index=False, encoding="utf-8")
    print(f"  saved  {data_path.relative_to(root)} ({frame.shape[0]} x {frame.shape[1]})")
    time.sleep(max(0.0, delay))
    return ds_dir


# ---------------------------------------------------------------------------
# Profiling
# ---------------------------------------------------------------------------

def profile_feature(series: pd.Series) -> dict[str, Any]:
    name = str(series.name)
    dtype = str(series.dtype)
    missing = int(series.isna().sum())
    n_unique = int(series.nunique(dropna=True))
    profile: dict[str, Any] = {
        "name": name,
        "dtype": dtype,
        "n_unique": n_unique,
        "missing": missing,
        "missing_pct": round(100.0 * missing / max(1, len(series)), 4),
        "is_binary": n_unique == 2,
        "is_constant": n_unique <= 1,
    }

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if len(numeric):
            values = numeric.to_numpy(dtype=float)
            integer_like = bool(np.all(np.isclose(values, np.round(values))))
        else:
            integer_like = False

        kind = "integer" if integer_like else "float"
        is_discrete = kind == "integer" and n_unique <= DISCRETE_INT_MAX_UNIQUE
        profile.update(
            kind=kind,
            is_discrete=is_discrete,
            is_continuous=not is_discrete,
            min=float(numeric.min()) if len(numeric) else None,
            max=float(numeric.max()) if len(numeric) else None,
            mean=float(numeric.mean()) if len(numeric) else None,
            std=float(numeric.std()) if len(numeric) > 1 else None,
            median=float(numeric.median()) if len(numeric) else None,
        )
    else:
        profile.update(
            kind="categorical",
            is_discrete=True,
            is_continuous=False,
            sample_values=[str(v) for v in series.dropna().unique()[:5]],
        )

    return profile


def profile_target(series: pd.Series, task_type: str) -> dict[str, Any]:
    missing = int(series.isna().sum())
    n_unique = int(series.nunique(dropna=True))
    profile: dict[str, Any] = {
        "name": str(series.name),
        "dtype": str(series.dtype),
        "n_unique": n_unique,
        "missing": missing,
        "missing_pct": round(100.0 * missing / max(1, len(series)), 4),
    }

    if task_type == "classification":
        counts = series.value_counts(dropna=False)
        total = int(counts.sum())
        profile["kind"] = "binary" if n_unique == 2 else "multiclass"
        profile["class_counts"] = {str(k): int(v) for k, v in counts.items()}
        if len(counts):
            profile["majority_class"] = str(counts.index[0])
            profile["majority_count"] = int(counts.iloc[0])
            profile["majority_pct"] = round(100.0 * int(counts.iloc[0]) / max(1, total), 4)
            profile["minority_class"] = str(counts.index[-1])
            profile["minority_count"] = int(counts.iloc[-1])
            profile["minority_pct"] = round(100.0 * int(counts.iloc[-1]) / max(1, total), 4)
            profile["imbalance_ratio"] = (
                round(float(counts.iloc[0]) / float(counts.iloc[-1]), 4)
                if counts.iloc[-1] > 0
                else None
            )
        probabilities = counts[counts > 0] / max(1, total)
        profile["entropy"] = round(float(-(probabilities * np.log2(probabilities)).sum()), 6)
    else:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        integer_like = False
        if len(numeric):
            values = numeric.to_numpy(dtype=float)
            integer_like = bool(np.all(np.isclose(values, np.round(values))))
        profile["kind"] = (
            "discrete_numeric"
            if integer_like and n_unique <= DISCRETE_INT_MAX_UNIQUE
            else "continuous"
        )
        if len(numeric):
            profile.update(
                min=float(numeric.min()),
                max=float(numeric.max()),
                mean=float(numeric.mean()),
                std=float(numeric.std()) if len(numeric) > 1 else None,
                median=float(numeric.median()),
            )
        profile["zero_count"] = int((numeric == 0).sum()) if len(numeric) else 0
        profile["zero_pct"] = (
            round(100.0 * int((numeric == 0).sum()) / max(1, len(numeric)), 4)
            if len(numeric)
            else 0.0
        )

    return profile


def target_summary(target: dict[str, Any], task_type: str) -> str:
    if task_type == "classification":
        counts = target.get("class_counts", {})
        parts = [f"{key}={value}" for key, value in counts.items()]
        return f"{target.get('kind')}; {target.get('n_unique')} classes; " + ", ".join(parts)
    return (
        f"{target.get('kind')}; min={target.get('min')}, max={target.get('max')}, "
        f"mean={target.get('mean')}"
    )


def profile_dataset(
    entry: dict[str, Any],
    ds_dir: Path,
    root: Path,
    openml_info: dict[str, Any] | None,
) -> dict[str, Any]:
    data_path = ds_dir / "data.csv"
    frame = pd.read_csv(data_path)
    target = entry["target_column"]
    if target not in frame.columns:
        raise KeyError(f"target {target!r} not found in {data_path}")

    drop_present = [
        column
        for column in entry.get("drop_from_features", [])
        if column in frame.columns and column != target
    ]
    feature_columns = [
        column for column in frame.columns
        if column != target and column not in set(drop_present)
    ]
    if not feature_columns:
        raise ValueError(f"no feature columns in {data_path}")

    features = [profile_feature(frame[column]) for column in feature_columns]
    target_profile = profile_target(frame[target], entry["task_type"])

    n_numeric = sum(1 for f in features if f["kind"] in {"integer", "float"})
    n_categorical = sum(1 for f in features if f["kind"] == "categorical")
    n_integer = sum(1 for f in features if f["kind"] == "integer")
    n_float = sum(1 for f in features if f["kind"] == "float")
    n_discrete = sum(1 for f in features if f["is_discrete"])
    n_continuous = sum(1 for f in features if f["is_continuous"])
    n_binary = sum(1 for f in features if f["is_binary"])
    n_constant = sum(1 for f in features if f["is_constant"])
    n_missing_cells = int(frame.isna().sum().sum())
    n_duplicate_rows = int(frame.duplicated().sum())

    info = openml_info or {}
    openml = {
        "id": int(entry["openml_id"]),
        "name": info.get("name", entry["name"]),
        "version": info.get("version"),
        "citation": info.get("citation", ""),
        "creator": info.get("creator", ""),
        "licence": info.get("licence", ""),
        "url": info.get("url", ""),
        "parquet_url": info.get("parquet_url", ""),
        "format": info.get("format", ""),
        "upload_date": info.get("upload_date", ""),
        "collection_date": info.get("collection_date", ""),
        "language": info.get("language", ""),
        "tags": jsonable(info.get("tags", [])),
        "paper_url": info.get("paper_url", ""),
        "original_data_url": info.get("original_data_url", ""),
        "default_target_attribute": info.get("default_target_attribute", ""),
        "md5_checksum": info.get("md5_checksum", ""),
        "official_qualities": info.get("qualities", {}),
    }

    dataset_id = int(entry["openml_id"])
    if dataset_id in CLEAN_DESCRIPTIONS:
        description = CLEAN_DESCRIPTIONS[dataset_id]
        description_source = "llm_cleaned"
    else:
        description = clean_text(info.get("description", "")) or entry.get("notes", "")
        description_source = "openml" if info.get("description") else "curated_note"

    metadata: dict[str, Any] = {
        "metadata_version": 1,
        "profiled_at": now_iso(),
        "openml_id": dataset_id,
        "openml_name": openml["name"],
        "label": entry["label"],
        "task_type": entry["task_type"],
        "domain": entry.get("domain", ""),
        "description": description,
        "description_source": description_source,
        "notes": entry.get("notes", ""),
        "n_rows": int(frame.shape[0]),
        "n_columns": int(frame.shape[1]),
        "n_features": len(feature_columns),
        "n_auxiliary_labels": len(drop_present),
        "target_column": target,
        "feature_columns": feature_columns,
        "auxiliary_label_columns": drop_present,
        "dropped_from_features": drop_present,
        "feature_type_counts": {
            "numeric": n_numeric,
            "categorical": n_categorical,
            "integer": n_integer,
            "float": n_float,
            "discrete": n_discrete,
            "continuous": n_continuous,
            "binary": n_binary,
            "constant": n_constant,
        },
        "discrete_continuous_definition": (
            f"categorical/object/string/bool features are discrete; integer numeric "
            f"features with <= {DISCRETE_INT_MAX_UNIQUE} unique values are discrete; "
            f"all other numeric features are continuous"
        ),
        "n_missing_cells": n_missing_cells,
        "missing_cell_pct": round(100.0 * n_missing_cells / max(1, frame.size), 4),
        "n_duplicate_rows": n_duplicate_rows,
        "target": target_profile,
        "features": features,
        "openml": openml,
        "constraints": {
            "max_rows": 100_000,
            "max_features": 1_500,
            "rows_ok": int(frame.shape[0]) <= 100_000,
            "features_ok": len(feature_columns) <= 1_500,
        },
        "files": {
            "data.csv": {
                "path": str(data_path.relative_to(root)),
                "bytes": data_path.stat().st_size,
                "sha256": sha256_file(data_path),
            }
        },
    }
    return metadata


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def summary_row(metadata: dict[str, Any]) -> dict[str, Any]:
    target = metadata["target"]
    counts = metadata["feature_type_counts"]
    return {
        "openml_id": metadata["openml_id"],
        "name": metadata["openml_name"],
        "label": metadata["label"],
        "task_type": metadata["task_type"],
        "domain": metadata["domain"],
        "n_rows": metadata["n_rows"],
        "n_features": metadata["n_features"],
        "n_numeric_features": counts["numeric"],
        "n_categorical_features": counts["categorical"],
        "n_integer_features": counts["integer"],
        "n_float_features": counts["float"],
        "n_discrete_features": counts["discrete"],
        "n_continuous_features": counts["continuous"],
        "n_binary_features": counts["binary"],
        "n_constant_features": counts["constant"],
        "n_auxiliary_labels": metadata["n_auxiliary_labels"],
        "n_missing_cells": metadata["n_missing_cells"],
        "n_duplicate_rows": metadata["n_duplicate_rows"],
        "target_column": metadata["target_column"],
        "target_kind": target.get("kind"),
        "target_n_unique": target.get("n_unique"),
        "target_summary": target_summary(target, metadata["task_type"]),
        "description_short": short_text(metadata.get("description", "")),
        "openml_url": f"https://www.openml.org/d/{metadata['openml_id']}",
        "folder": str(Path(metadata["files"]["data.csv"]["path"]).parent),
    }


def write_outputs(
    metadata_list: list[dict[str, Any]], root: Path, suffix: str = ""
) -> None:
    # One metadata.json per dataset.
    for metadata in metadata_list:
        rel = metadata["files"]["data.csv"]["path"]
        ds_dir = root / Path(rel).parent
        (ds_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # Consolidated JSON.
    (root / f"dataset_index{suffix}.json").write_text(
        json.dumps(metadata_list, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Consolidated CSV.
    rows = [summary_row(m) for m in metadata_list]
    summary = pd.DataFrame(rows).sort_values(
        ["task_type", "openml_id"], ascending=[True, True]
    )
    summary.to_csv(root / f"dataset_index{suffix}.csv", index=False, encoding="utf-8")

    # Human-readable overview.
    lines: list[str] = [
        "# 冷启动基准数据集概览",
        "",
        f"> 自动生成时间：{now_iso()}",
        "",
        "## 组合",
        "",
        f"- 数据集总数：**{len(metadata_list)}**",
        f"- 分类：**{sum(m['task_type'] == 'classification' for m in metadata_list)}**；"
        f"回归：**{sum(m['task_type'] == 'regression' for m in metadata_list)}**",
        f"- 最大行数：**{max((m['n_rows'] for m in metadata_list), default=0):,}**",
        f"- 最大建模特征数：**{max((m['n_features'] for m in metadata_list), default=0):,}**",
        "",
        "## 字段说明",
        "",
        "- **数值/类别**：按 pandas dtype 统计；数值 = integer + float，类别 = object/category/string/bool。",
        f"- **离散/连续**：类别特征计为离散；整数数值特征若唯一值 ≤ {DISCRETE_INT_MAX_UNIQUE} 计为离散，"
        "其余数值特征计为连续。",
        "- **目标类型**：分类为 binary/multiclass；回归为 continuous 或 discrete_numeric。",
        "- **缺失/重复**：缺失按整个数据表的单元格统计；重复按整行统计。",
        "- 每个数据集的特征级明细（min/max/mean/std、唯一值、缺失、类型）见该目录下的 `metadata.json`。",
        "",
        "## 汇总表",
        "",
        "| ID | 数据集 | 任务 | 行数 | 特征 | 数值/类别 | 离散/连续 | 目标 | 目标类型 | 缺失 | 描述 |",
        "|---:|---|---|---:|---:|---|---|---|---|---:|---|",
    ]
    for m in metadata_list:
        c = m["feature_type_counts"]
        t = m["target"]
        desc = short_text(m.get("description", ""), 80).replace("|", "/")
        lines.append(
            f"| {m['openml_id']} | {m['openml_name']} | {m['task_type']} | "
            f"{m['n_rows']:,} | {m['n_features']} | {c['numeric']}/{c['categorical']} | "
            f"{c['discrete']}/{c['continuous']} | `{m['target_column']}` | "
            f"{t.get('kind')} ({t.get('n_unique')}) | {m['n_missing_cells']} | {desc} |"
        )

    lines += ["", "## 逐数据集元信息", ""]
    for m in metadata_list:
        c = m["feature_type_counts"]
        t = m["target"]
        lines += [
            f"### {m['openml_id']} · {m['openml_name']}",
            "",
            f"- **任务**：{m['task_type']}（{m['domain']}）",
            f"- **OpenML**：<https://www.openml.org/d/{m['openml_id']}>；版本 {m['openml'].get('version')}；"
            f"许可证 {m['openml'].get('licence') or '未知'}",
            f"- **规模**：{m['n_rows']:,} 行 × {m['n_features']} 个建模特征"
            f"（原表 {m['n_columns']} 列，辅助标签 {m['n_auxiliary_labels']} 个）",
            f"- **特征类型**：数值 {c['numeric']}（整数 {c['integer']} / 浮点 {c['float']}），"
            f"类别 {c['categorical']}；离散 {c['discrete']} / 连续 {c['continuous']}；"
            f"二值 {c['binary']}；常量 {c['constant']}",
            f"- **目标**：`{m['target_column']}`；{target_summary(t, m['task_type'])}；缺失 {t.get('missing')}",
            f"- **缺失/重复**：缺失单元格 {m['n_missing_cells']}；重复行 {m['n_duplicate_rows']}",
        ]
        qualities = m["openml"].get("official_qualities") or {}
        if qualities:
            q = ", ".join(f"{k}={v}" for k, v in qualities.items())
            lines.append(f"- **OpenML 官方质量**：{q}")
        description = clean_text(m.get("description", ""))
        if description:
            source = {
                "llm_cleaned": "LLM 整理",
                "openml": "OpenML",
                "curated_note": "人工整理",
            }.get(m.get("description_source"), "整理")
            lines.append(f"- **描述**（{source}）：{short_text(description, 500)}")
        if m.get("notes") and m["notes"] != m.get("description"):
            lines.append(f"- **备注**：{m['notes']}")
        lines.append("")

    (root / f"dataset_overview{suffix}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(metadata_list: list[dict[str, Any]], subset: bool) -> list[str]:
    problems: list[str] = []
    ids = [m["openml_id"] for m in metadata_list]
    if len(ids) != len(set(ids)):
        problems.append("duplicate OpenML IDs")

    for m in metadata_list:
        if not m["constraints"]["rows_ok"]:
            problems.append(f"{m['openml_id']}: rows {m['n_rows']} > 100000")
        if not m["constraints"]["features_ok"]:
            problems.append(f"{m['openml_id']}: features {m['n_features']} > 1500")
        if m["target"]["missing"] == m["n_rows"]:
            problems.append(f"{m['openml_id']}: target is entirely missing")

    if not subset:
        if len(metadata_list) != 35:
            problems.append(f"expected 35 datasets, got {len(metadata_list)}")
        n_c = sum(m["task_type"] == "classification" for m in metadata_list)
        n_r = sum(m["task_type"] == "regression" for m in metadata_list)
        if (n_c, n_r) != (21, 14):
            problems.append(f"expected 21 classification + 14 regression, got {n_c} + {n_r}")
    return problems


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent),
        help="Benchmark root (default: script directory).",
    )
    parser.add_argument("--only", default=None, help="Comma/space separated OpenML IDs.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument(
        "--no-api",
        action="store_true",
        help="Skip OpenML API calls (official qualities/version/licence).",
    )
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    (root / "datasets").mkdir(parents=True, exist_ok=True)
    api_cache = root / ".openml_cache" / "api"

    only: set[int] | None = None
    if args.only:
        only = {
            int(token)
            for token in re.split(r"[,\s]+", args.only.strip())
            if token
        }
    entries = [
        entry for entry in DATASETS
        if only is None or int(entry["openml_id"]) in only
    ]
    if not entries:
        print("No datasets selected.", file=sys.stderr)
        return 2

    print(f"Benchmark root: {root}")
    print(f"Selected: {len(entries)} dataset(s)")
    if args.skip_download and any(
        not (dataset_folder(root, e) / "data.csv").exists() for e in entries
    ):
        missing = [
            int(e["openml_id"]) for e in entries
            if not (dataset_folder(root, e) / "data.csv").exists()
        ]
        print(f"--skip-download given but data.csv is missing for: {missing}", file=sys.stderr)
        return 2

    metadata_list: list[dict[str, Any]] = []
    errors: list[str] = []

    for index, entry in enumerate(entries, start=1):
        did = int(entry["openml_id"])
        print(f"\n[{index}/{len(entries)}] {did} {entry['name']}")
        try:
            if args.skip_download:
                ds_dir = dataset_folder(root, entry)
            else:
                ds_dir = download_dataset(
                    entry, root, force=args.force_download, delay=args.delay
                )

            info = None if args.no_api else fetch_openml_info(did, api_cache)
            metadata = profile_dataset(entry, ds_dir, root, info)
            metadata_list.append(metadata)

            c = metadata["feature_type_counts"]
            print(
                f"  OK {metadata['n_rows']:,} rows x {metadata['n_features']} features; "
                f"numeric/categorical={c['numeric']}/{c['categorical']}; "
                f"discrete/continuous={c['discrete']}/{c['continuous']}; "
                f"target={metadata['target_column']} ({metadata['target'].get('kind')})"
            )
        except Exception as exc:
            errors.append(f"{did} {entry['name']}: {type(exc).__name__}: {exc}")
            print(f"  FAIL {type(exc).__name__}: {exc}")

    if metadata_list:
        suffix = "_subset" if only is not None else ""
        write_outputs(metadata_list, root, suffix=suffix)
        problems = validate(metadata_list, subset=only is not None)
        print("\n" + "=" * 78)
        print(f"Profiled: {len(metadata_list)} dataset(s)")
        print(f"Classification: {sum(m['task_type'] == 'classification' for m in metadata_list)}")
        print(f"Regression:     {sum(m['task_type'] == 'regression' for m in metadata_list)}")
        print(f"Max rows:       {max(m['n_rows'] for m in metadata_list):,}")
        print(f"Max features:   {max(m['n_features'] for m in metadata_list)}")
        print(f"Outputs: {root / f'dataset_index{suffix}.csv'}")
        print(f"         {root / f'dataset_index{suffix}.json'}")
        print(f"         {root / f'dataset_overview{suffix}.md'}")
        if problems:
            print("\nValidation problems:")
            for problem in problems:
                print(f"  - {problem}")
        else:
            print("\nValidation: OK")
        print("=" * 78)

    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"  - {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
