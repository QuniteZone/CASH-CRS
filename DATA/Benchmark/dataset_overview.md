# 冷启动基准数据集概览

> 自动生成时间：2026-10-19T20:35:50+08:00

## 组合

- 数据集总数：**35**
- 分类：**21**；回归：**14**
- 最大行数：**52,358**
- 最大建模特征数：**294**

## 字段说明

- **数值/类别**：按 pandas dtype 统计；数值 = integer + float，类别 = object/category/string/bool。
- **离散/连续**：类别特征计为离散；整数数值特征若唯一值 ≤ 20 计为离散，其余数值特征计为连续。
- **目标类型**：分类为 binary/multiclass；回归为 continuous 或 discrete_numeric。
- **缺失/重复**：缺失按整个数据表的单元格统计；重复按整行统计。
- 每个数据集的特征级明细（min/max/mean/std、唯一值、缺失、类型）见该目录下的 `metadata.json`。

## 汇总表

| ID | 数据集 | 任务 | 行数 | 特征 | 数值/类别 | 离散/连续 | 目标 | 目标类型 | 缺失 | 描述 |
|---:|---|---|---:|---:|---|---|---|---|---:|---|
| 59 | ionosphere | classification | 351 | 34 | 34/0 | 2/32 | `class` | binary (2) | 0 | 该数据集为雷达电离层回波数据，来自 Goose Bay 雷达系统。任务是根据由复电磁信号自相关处理得到的特征，将雷达回波划分为二分类，目标变量 class... |
| 336 | SPECT | classification | 267 | 22 | 22/0 | 22/0 | `OVERALL_DIAGNOSIS` | binary (2) | 0 | 该数据集为心脏 SPECT 影像诊断数据，包含 267 名患者的影像特征。任务是将患者判为正常或异常，目标变量 OVERALL_DIAGNOSIS 为二分... |
| 826 | sensory | classification | 576 | 11 | 11/0 | 11/0 | `binaryClass` | binary (2) | 0 | 该数据集是原始 sensory 数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类，均值以下样本... |
| 40682 | thyroid-new | classification | 215 | 5 | 5/0 | 0/5 | `class` | multiclass (3) | 0 | 该数据集为甲状腺相关医学分类数据，目标变量 class 为三类多分类。任务是根据临床或检验特征预测甲状腺状态类别，属于医学诊断场景。可用于甲状腺疾病的多分... |
| 40663 | calendarDOW | classification | 399 | 32 | 32/0 | 25/7 | `class` | multiclass (5) | 0 | 该数据集用于日历星期几预测，目标变量 class 为五类多分类。任务是根据日期相关特征判断样本对应的星期几，属于日历与日期模式分类问题。可用于多分类算法评估。 |
| 951 | arsenic-male-lung | classification | 559 | 4 | 4/0 | 0/4 | `binaryClass` | binary (2) | 0 | 该数据集为男性肺癌砷暴露相关数据的二值化版本，目标变量 binaryClass 为二分类。原始事件计数目标按均值阈值转换为 P 和 N 两类。用于医学与暴... |
| 40693 | xd6 | classification | 973 | 9 | 9/0 | 9/0 | `class` | binary (2) | 0 | 该数据集为合成或人工分类数据，目标变量 class 为二分类。数据包含 9 个建模特征，其中一个与目标无关，目标由其余属性的析取范式公式加噪生成。常用于测... |
| 451 | irish | classification | 500 | 5 | 2/3 | 3/2 | `Leaving_Certificate` | binary (2) | 32 | 该数据集为爱尔兰教育过渡数据，样本为 1967 年 11 岁学童。目标变量 Leaving_Certificate 表示是否参加离校证书考试，为二分类；特... |
| 450 | analcatdata_lawsuit | classification | 264 | 4 | 4/0 | 1/3 | `Laid.off` | binary (2) | 0 | 该数据集为法律诉讼相关的低维分类数据，目标变量 Laid.off 为二分类，预测个体是否被裁员。属于分类数据分析案例，特征维度较低。可用于二分类建模与案例分析。 |
| 312 | scene | classification | 2,407 | 294 | 294/0 | 0/294 | `Urban` | binary (2) | 0 | 该数据集为场景识别图像数据，原始问题包含 Beach、Sunset、Urban 等 6 个多标签场景。当前版本仅以 Urban 为目标做二分类，判断图像是... |
| 40713 | dis | classification | 3,772 | 29 | 29/0 | 23/6 | `class` | binary (2) | 0 | 该数据集为疾病或医学相关分类数据，目标变量 class 为二分类。任务是根据样本特征预测疾病状态或医学类别，可用于二分类医学建模。 |
| 57 | hypothyroid | classification | 3,772 | 29 | 7/22 | 22/7 | `Class` | multiclass (4) | 6064 | 该数据集为甲状腺疾病记录，目标变量 Class 为四类多分类，包含正常及多种甲状腺功能减退类别。特征涵盖年龄、性别、用药、手术、甲状腺激素检测和转诊来源等... |
| 728 | analcatdata_supreme | classification | 4,052 | 7 | 7/0 | 6/1 | `binaryClass` | binary (2) | 0 | 该数据集是 analcatdata_supreme 的二值化版本，目标变量 binaryClass 为二分类。原始数值目标按均值阈值转换为 P 和 N 两... |
| 4552 | BachChoralHarmony | classification | 5,665 | 16 | 2/14 | 15/1 | `V17` | multiclass (102) | 0 | 该数据集为巴赫合唱和声数据，包含 60 首合唱曲的 5665 个事件。目标变量 V17 为和弦标签，共 102 类；每个事件由音高类别、低音和节拍等特征描... |
| 40666 | clean2 | classification | 6,598 | 168 | 168/0 | 0/168 | `class` | binary (2) | 0 | 该数据集由 Musk 数据衍生而来，为 168 维高维二分类数据，目标变量 class 为二分类。任务是根据高维特征判断样本类别，适合用于高维分类实验。 |
| 803 | delta_ailerons | classification | 7,129 | 5 | 5/0 | 0/5 | `binaryClass` | binary (2) | 0 | 该数据集是 ailerons 回归数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类。用于分类建... |
| 761 | cpu_act | classification | 8,192 | 21 | 21/0 | 0/21 | `binaryClass` | binary (2) | 0 | 该数据集是 cpu_act 回归数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类。用于分类实验。 |
| 42477 | default-of-credit-card-clients | classification | 30,000 | 23 | 23/0 | 9/14 | `y` | binary (2) | 0 | 该数据集为台湾信用卡客户违约数据，目标变量 y 为二分类，预测客户下月是否违约。特征包括信用额度、性别、教育、婚姻、年龄、还款历史、账单金额和还款金额等。... |
| 279 | meta_stream_intervals.arff | classification | 45,164 | 74 | 74/0 | 8/66 | `class` | multiclass (11) | 0 | 该数据集为流式区间分类数据，目标变量 class 为 11 类多分类。样本以流式区间形式组织，用于评估流式或增量分类方法。 |
| 1506 | thoracic-surgery | classification | 470 | 16 | 16/0 | 13/3 | `Class` | binary (2) | 0 | 该数据集为胸外科肺癌手术数据，目标变量 Class 为二分类，预测患者术后一年内是否死亡。数据来自接受主要肺切除的患者，特征包括诊断、肺功能、术前症状和年... |
| 1511 | wholesale-customers | classification | 440 | 8 | 8/0 | 2/6 | `Channel` | binary (2) | 0 | 该数据集为批发客户数据，目标变量 Channel 为二分类，区分 Horeca 酒店餐饮渠道与零售渠道。特征为客户在生鲜、奶制品、杂货、冷冻、洗涤纸品和熟... |
| 44962 | forest_fires | regression | 517 | 12 | 10/2 | 4/8 | `area` | continuous (251) | 0 | 该数据集为葡萄牙东北部森林火灾数据，目标变量 area 为连续变量，预测过火面积。特征包括 Montesinho 公园坐标、月份、星期以及 FWI 气象指... |
| 44960 | energy_efficiency | regression | 768 | 8 | 8/0 | 2/6 | `heating_load` | continuous (587) | 0 | 该数据集为建筑能耗数据，目标变量 heating_load 为连续变量，预测建筑供暖负荷。样本为 768 种模拟建筑形状，特征包括相对紧凑度、表面积、墙体... |
| 44959 | concrete_compressive_strength | regression | 1,030 | 8 | 8/0 | 1/7 | `strength` | continuous (938) | 0 | 该数据集为混凝土抗压强度数据，目标变量 strength 为连续变量，预测混凝土抗压强度。特征包括水泥、高炉矿渣、粉煤灰、水、减水剂、粗细骨料用量和龄期。... |
| 541 | socmob | regression | 1,156 | 5 | 1/4 | 4/1 | `counts_for_sons_current_occupation` | continuous (361) | 0 | 该数据集为社会流动数据，目标变量 counts_for_sons_current_occupation 为连续计数，描述儿子当前职业的加权频数。数据以父亲... |
| 44957 | airfoil_self_noise | regression | 1,503 | 5 | 5/0 | 0/5 | `sound_pressure` | continuous (1456) | 0 | 该数据集为 NASA 翼型自噪声数据，目标变量 sound_pressure 为连续变量，预测翼型自噪声声压级。特征包括频率、攻角、弦长、自由流速和位移厚... |
| 688 | visualizing_soil | regression | 8,641 | 4 | 4/0 | 1/3 | `track` | continuous (40) | 0 | 该数据集为土壤可视化案例中的回归数据，目标变量 track 为连续值。数据包含土壤相关测量特征，主要用于回归建模和图形化探索分析。 |
| 201 | pol | regression | 15,000 | 48 | 48/0 | 22/26 | `foo` | discrete_numeric (11) | 0 | 该数据集为某商业电信应用的回归数据，目标变量 foo 为连续变量但仅取 11 个值。数据包含约 15000 个案例和 48 个建模特征，源自商业回归问题。... |
| 216 | elevators | regression | 16,599 | 18 | 18/0 | 0/18 | `Goal` | continuous (61) | 0 | 该数据集为电梯控制回归数据，目标变量 Goal 为连续变量，与飞机升降舵控制动作相关。数据来自 F16 飞机控制任务，但目标变量和属性与 ailerons... |
| 537 | houses | regression | 20,640 | 8 | 8/0 | 0/8 | `median_house_value` | continuous (3842) | 0 | 该数据集为加州房价回归数据，目标变量 median_house_value 为连续变量，基于 1990 年人口普查街区组数据。包含约 20640 个观测，... |
| 43174 | superconduct | regression | 21,263 | 81 | 81/0 | 2/79 | `critical_temp` | continuous (3007) | 0 | 该数据集为超导材料数据，目标变量 critical_temp 为连续变量，预测超导临界温度。包含 21263 个超导体样本，前 81 列为提取的特征。用于... |
| 574 | house_16H | regression | 22,784 | 16 | 16/0 | 0/16 | `price` | continuous (2045) | 0 | 该数据集为美国 1990 年人口普查衍生的房价回归数据，目标变量 price 为连续变量，预测区域房屋中位价格。包含 22784 个案例和 16 个建模特... |
| 42495 | delays_zurich_transport | regression | 27,327 | 17 | 16/1 | 5/12 | `delay` | continuous (853) | 657 | 该数据集为苏黎世公共交通延误数据，目标变量 delay 为连续变量，预测交通延误。数据覆盖 2016 年末的公共交通记录，包含时间与线路相关特征，并经过清... |
| 215 | 2dplanes | regression | 40,768 | 10 | 10/0 | 10/0 | `y` | continuous (40368) | 0 | 该数据集为人工合成回归数据，目标变量 y 为连续变量。10 个属性按离散概率生成，目标由两条线性规则根据 X1 取值决定并加入噪声。包含 40768 个案... |
| 42496 | seattlecrime6 | regression | 52,358 | 7 | 2/5 | 6/1 | `Reported_Time` | continuous (29) | 650 | 该数据集为西雅图犯罪报告数据，目标变量 Reported_Time 为时间相关变量，预测犯罪报告时间。数据来自西雅图警方犯罪记录，包含事件、日期和地点等特... |

## 逐数据集元信息

### 59 · ionosphere

- **任务**：classification（物理/雷达）
- **OpenML**：<https://www.openml.org/d/59>；版本 1；许可证 Public
- **规模**：351 行 × 34 个建模特征（原表 35 列，辅助标签 0 个）
- **特征类型**：数值 34（整数 2 / 浮点 32），类别 0；离散 2 / 连续 32；二值 1；常量 1
- **目标**：`class`；binary; 2 classes; g=225, b=126；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 1
- **OpenML 官方质量**：ClassEntropy=0.9418285354475157, MajorityClassPercentage=64.1025641025641, MajorityClassSize=225, MinorityClassPercentage=35.8974358974359, MinorityClassSize=126, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=35, NumberOfInstances=351, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=34, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=2.857142857142857, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为雷达电离层回波数据，来自 Goose Bay 雷达系统。任务是根据由复电磁信号自相关处理得到的特征，将雷达回波划分为二分类，目标变量 class 表示回波是否显示电离层结构。用于电离层回波识别与分类建模。
- **备注**：雷达电离层；二分类。

### 336 · SPECT

- **任务**：classification（医学影像）
- **OpenML**：<https://www.openml.org/d/336>；版本 1；许可证 Public
- **规模**：267 行 × 22 个建模特征（原表 23 列，辅助标签 0 个）
- **特征类型**：数值 22（整数 22 / 浮点 0），类别 0；离散 22 / 连续 0；二值 22；常量 0
- **目标**：`OVERALL_DIAGNOSIS`；binary; 2 classes; 1=212, 0=55；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 39
- **OpenML 官方质量**：ClassEntropy=0.7337524087989603, MajorityClassPercentage=79.40074906367042, MajorityClassSize=212, MinorityClassPercentage=20.59925093632959, MinorityClassSize=55, NumberOfBinaryFeatures=23, NumberOfClasses=2, NumberOfFeatures=23, NumberOfInstances=267, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=0, NumberOfSymbolicFeatures=23, PercentageOfBinaryFeatures=100, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为心脏 SPECT 影像诊断数据，包含 267 名患者的影像特征。任务是将患者判为正常或异常，目标变量 OVERALL_DIAGNOSIS 为二分类；特征由原始 SPECT 图像提取并处理为 22 个二值模式。用于心脏病辅助诊断分类。
- **备注**：SPECT 医学影像；二分类。

### 826 · sensory

- **任务**：classification（食品感官）
- **OpenML**：<https://www.openml.org/d/826>；版本 2；许可证 Public
- **规模**：576 行 × 11 个建模特征（原表 12 列，辅助标签 0 个）
- **特征类型**：数值 11（整数 11 / 浮点 0），类别 0；离散 11 / 连续 0；二值 4；常量 0
- **目标**：`binaryClass`；binary; 2 classes; P=337, N=239；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=0.9790170528907756, MajorityClassPercentage=58.50694444444444, MajorityClassSize=337, MinorityClassPercentage=41.49305555555556, MinorityClassSize=239, NumberOfBinaryFeatures=5, NumberOfClasses=2, NumberOfFeatures=12, NumberOfInstances=576, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=0, NumberOfSymbolicFeatures=12, PercentageOfBinaryFeatures=41.66666666666667, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集是原始 sensory 数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类，均值以下样本标为正类。用于分类算法实验。
- **备注**：sensory 的 binaryClass 版本；原始目标为连续评分。

### 40682 · thyroid-new

- **任务**：classification（医学）
- **OpenML**：<https://www.openml.org/d/40682>；版本 1；许可证 public
- **规模**：215 行 × 5 个建模特征（原表 6 列，辅助标签 0 个）
- **特征类型**：数值 5（整数 1 / 浮点 4），类别 0；离散 0 / 连续 5；二值 0；常量 0
- **目标**：`class`；multiclass; 3 classes; 1=150, 2=35, 3=30；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=1.1851490029117324, MajorityClassPercentage=69.76744186046511, MajorityClassSize=150, MinorityClassPercentage=13.953488372093023, MinorityClassSize=30, NumberOfBinaryFeatures=0, NumberOfClasses=3, NumberOfFeatures=6, NumberOfInstances=215, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=5, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为甲状腺相关医学分类数据，目标变量 class 为三类多分类。任务是根据临床或检验特征预测甲状腺状态类别，属于医学诊断场景。可用于甲状腺疾病的多分类建模。
- **备注**：甲状腺；3 类多分类。

### 40663 · calendarDOW

- **任务**：classification（时间/日历）
- **OpenML**：<https://www.openml.org/d/40663>；版本 1；许可证 public
- **规模**：399 行 × 32 个建模特征（原表 33 列，辅助标签 0 个）
- **特征类型**：数值 32（整数 32 / 浮点 0），类别 0；离散 25 / 连续 7；二值 2；常量 0
- **目标**：`class`；multiclass; 5 classes; 4=96, 3=95, 2=83, 5=81, 1=44；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 166
- **OpenML 官方质量**：ClassEntropy=2.2764258958309638, MajorityClassPercentage=24.06015037593985, MajorityClassSize=96, MinorityClassPercentage=11.027568922305765, MinorityClassSize=44, NumberOfBinaryFeatures=2, NumberOfClasses=5, NumberOfFeatures=33, NumberOfInstances=399, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=12, NumberOfSymbolicFeatures=21, PercentageOfBinaryFeatures=6.0606060606060606, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集用于日历星期几预测，目标变量 class 为五类多分类。任务是根据日期相关特征判断样本对应的星期几，属于日历与日期模式分类问题。可用于多分类算法评估。
- **备注**：星期几预测；5 类多分类。

### 951 · arsenic-male-lung

- **任务**：classification（毒理学）
- **OpenML**：<https://www.openml.org/d/951>；版本 2；许可证 Public
- **规模**：559 行 × 4 个建模特征（原表 5 列，辅助标签 0 个）
- **特征类型**：数值 4（整数 3 / 浮点 1），类别 0；离散 0 / 连续 4；二值 0；常量 0
- **目标**：`binaryClass`；binary; 2 classes; P=546, N=13；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=0.15935006268563445, MajorityClassPercentage=97.67441860465115, MajorityClassSize=546, MinorityClassPercentage=2.3255813953488373, MinorityClassSize=13, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=5, NumberOfInstances=559, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=3, NumberOfSymbolicFeatures=2, PercentageOfBinaryFeatures=20, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为男性肺癌砷暴露相关数据的二值化版本，目标变量 binaryClass 为二分类。原始事件计数目标按均值阈值转换为 P 和 N 两类。用于医学与暴露相关分类建模。
- **备注**：events 计数目标的 binaryClass 版本；二分类。

### 40693 · xd6

- **任务**：classification（合成/人工）
- **OpenML**：<https://www.openml.org/d/40693>；版本 1；许可证 public
- **规模**：973 行 × 9 个建模特征（原表 10 列，辅助标签 0 个）
- **特征类型**：数值 9（整数 9 / 浮点 0），类别 0；离散 9 / 连续 0；二值 9；常量 0
- **目标**：`class`；binary; 2 classes; 0=651, 1=322；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 461
- **OpenML 官方质量**：ClassEntropy=0.9158790625676119, MajorityClassPercentage=66.90647482014388, MajorityClassSize=651, MinorityClassPercentage=33.093525179856115, MinorityClassSize=322, NumberOfBinaryFeatures=10, NumberOfClasses=2, NumberOfFeatures=10, NumberOfInstances=973, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=0, NumberOfSymbolicFeatures=10, PercentageOfBinaryFeatures=100, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为合成或人工分类数据，目标变量 class 为二分类。数据包含 9 个建模特征，其中一个与目标无关，目标由其余属性的析取范式公式加噪生成。常用于测试分类算法对噪声和无关特征的鲁棒性。
- **备注**：合成/人工数据；二分类。

### 451 · irish

- **任务**：classification（教育）
- **OpenML**：<https://www.openml.org/d/451>；版本 1；许可证 Public
- **规模**：500 行 × 5 个建模特征（原表 6 列，辅助标签 0 个）
- **特征类型**：数值 2（整数 2 / 浮点 0），类别 3；离散 3 / 连续 2；二值 1；常量 0
- **目标**：`Leaving_Certificate`；binary; 2 classes; not_taken=278, taken=222；缺失 0
- **缺失/重复**：缺失单元格 32；重复行 30
- **OpenML 官方质量**：ClassEntropy=0.99093240356837, MajorityClassPercentage=55.60000000000001, MajorityClassSize=278, MinorityClassPercentage=44.4, MinorityClassSize=222, NumberOfBinaryFeatures=2, NumberOfClasses=2, NumberOfFeatures=6, NumberOfInstances=500, NumberOfInstancesWithMissingValues=32, NumberOfMissingValues=32, NumberOfNumericFeatures=2, NumberOfSymbolicFeatures=4, PercentageOfBinaryFeatures=33.33333333333333, PercentageOfMissingValues=1.0666666666666667
- **描述**（LLM 整理）：该数据集为爱尔兰教育过渡数据，样本为 1967 年 11 岁学童。目标变量 Leaving_Certificate 表示是否参加离校证书考试，为二分类；特征涉及性别、言语推理测试、教育水平、父亲职业声望和学校类型。用于教育结果预测。
- **备注**：爱尔兰离校证书；低维二分类。

### 450 · analcatdata_lawsuit

- **任务**：classification（法律）
- **OpenML**：<https://www.openml.org/d/450>；版本 1；许可证 Public
- **规模**：264 行 × 4 个建模特征（原表 5 列，辅助标签 0 个）
- **特征类型**：数值 4（整数 2 / 浮点 2），类别 0；离散 1 / 连续 3；二值 1；常量 0
- **目标**：`Laid.off`；binary; 2 classes; 0=245, 1=19；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 1
- **OpenML 官方质量**：ClassEntropy=0.3732315518923251, MajorityClassPercentage=92.8030303030303, MajorityClassSize=245, MinorityClassPercentage=7.196969696969697, MinorityClassSize=19, NumberOfBinaryFeatures=2, NumberOfClasses=2, NumberOfFeatures=5, NumberOfInstances=264, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=3, NumberOfSymbolicFeatures=2, PercentageOfBinaryFeatures=40, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为法律诉讼相关的低维分类数据，目标变量 Laid.off 为二分类，预测个体是否被裁员。属于分类数据分析案例，特征维度较低。可用于二分类建模与案例分析。
- **备注**：法律诉讼；低维二分类。

### 312 · scene

- **任务**：classification（图像）
- **OpenML**：<https://www.openml.org/d/312>；版本 1；许可证 Public
- **规模**：2,407 行 × 294 个建模特征（原表 300 列，辅助标签 5 个）
- **特征类型**：数值 294（整数 0 / 浮点 294），类别 0；离散 0 / 连续 294；二值 0；常量 0
- **目标**：`Urban`；binary; 2 classes; 0=1976, 1=431；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 7
- **OpenML 官方质量**：ClassEntropy=0.6780187068738636, MajorityClassPercentage=82.09389281262983, MajorityClassSize=1976, MinorityClassPercentage=17.90610718737017, MinorityClassSize=431, NumberOfBinaryFeatures=6, NumberOfClasses=2, NumberOfFeatures=300, NumberOfInstances=2407, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=294, NumberOfSymbolicFeatures=6, PercentageOfBinaryFeatures=2, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为场景识别图像数据，原始问题包含 Beach、Sunset、Urban 等 6 个多标签场景。当前版本仅以 Urban 为目标做二分类，判断图像是否属于城市场景；包含 2407 个样本和 294 个 0 到 1 的数值特征，无缺失值。用于图像场景分类。
- **备注**：多标签 scene 数据集，本次固定目标为 Urban；另外 5 个标签不作为特征。

### 40713 · dis

- **任务**：classification（医学）
- **OpenML**：<https://www.openml.org/d/40713>；版本 1；许可证 public
- **规模**：3,772 行 × 29 个建模特征（原表 30 列，辅助标签 0 个）
- **特征类型**：数值 29（整数 29 / 浮点 0），类别 0；离散 23 / 连续 6；二值 19；常量 2
- **目标**：`class`；binary; 2 classes; 1=3714, 0=58；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 61
- **OpenML 官方质量**：ClassEntropy=0.11462655853364578, MajorityClassPercentage=98.46235418875928, MajorityClassSize=3714, MinorityClassPercentage=1.5376458112407212, MinorityClassSize=58, NumberOfBinaryFeatures=20, NumberOfClasses=2, NumberOfFeatures=30, NumberOfInstances=3772, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=6, NumberOfSymbolicFeatures=24, PercentageOfBinaryFeatures=66.66666666666666, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为疾病或医学相关分类数据，目标变量 class 为二分类。任务是根据样本特征预测疾病状态或医学类别，可用于二分类医学建模。
- **备注**：疾病/医学；二分类。

### 57 · hypothyroid

- **任务**：classification（医学）
- **OpenML**：<https://www.openml.org/d/57>；版本 1；许可证 Public
- **规模**：3,772 行 × 29 个建模特征（原表 30 列，辅助标签 0 个）
- **特征类型**：数值 7（整数 1 / 浮点 6），类别 22；离散 22 / 连续 7；二值 20；常量 2
- **目标**：`Class`；multiclass; 4 classes; negative=3481, compensated_hypothyroid=194, primary_hypothyroid=95, secondary_hypothyroid=2；缺失 0
- **缺失/重复**：缺失单元格 6064；重复行 61
- **OpenML 官方质量**：ClassEntropy=0.46661759698663374, MajorityClassPercentage=92.28525980911984, MajorityClassSize=3481, MinorityClassPercentage=0.05302226935312832, MinorityClassSize=2, NumberOfBinaryFeatures=20, NumberOfClasses=4, NumberOfFeatures=30, NumberOfInstances=3772, NumberOfInstancesWithMissingValues=3772, NumberOfMissingValues=6064, NumberOfNumericFeatures=7, NumberOfSymbolicFeatures=23, PercentageOfBinaryFeatures=66.66666666666666, PercentageOfMissingValues=5.358784022622834
- **描述**（LLM 整理）：该数据集为甲状腺疾病记录，目标变量 Class 为四类多分类，包含正常及多种甲状腺功能减退类别。特征涵盖年龄、性别、用药、手术、甲状腺激素检测和转诊来源等临床信息。用于甲状腺疾病分类。
- **备注**：甲状腺；4 类多分类。

### 728 · analcatdata_supreme

- **任务**：classification（人工/统计）
- **OpenML**：<https://www.openml.org/d/728>；版本 2；许可证 Public
- **规模**：4,052 行 × 7 个建模特征（原表 8 列，辅助标签 0 个）
- **特征类型**：数值 7（整数 7 / 浮点 0），类别 0；离散 6 / 连续 1；二值 5；常量 0
- **目标**：`binaryClass`；binary; 2 classes; N=3081, P=971；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 3479
- **OpenML 官方质量**：ClassEntropy=0.794432350758128, MajorityClassPercentage=76.0365251727542, MajorityClassSize=3081, MinorityClassPercentage=23.963474827245804, MinorityClassSize=971, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=8, NumberOfInstances=4052, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=7, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=12.5, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集是 analcatdata_supreme 的二值化版本，目标变量 binaryClass 为二分类。原始数值目标按均值阈值转换为 P 和 N 两类。用于分类任务与算法评估。
- **备注**：analcatdata_supreme 的 binaryClass 版本；二分类。

### 4552 · BachChoralHarmony

- **任务**：classification（音乐）
- **OpenML**：<https://www.openml.org/d/4552>；版本 1；许可证 Public
- **规模**：5,665 行 × 16 个建模特征（原表 17 列，辅助标签 0 个）
- **特征类型**：数值 2（整数 2 / 浮点 0），类别 14；离散 15 / 连续 1；二值 12；常量 0
- **目标**：`V17`；multiclass; 102 classes;  D_M=503,  G_M=489,  C_M=488,  F_M=389,  A_M=352,  BbM=312,  E_M=295,  A_m=258,  E_m=241,  B_m=217,  G_m=179,  D_m=165,  EbM=146,  C_m=144,  F#m=143,  B_M=143,  F#M=90,  C_M7=66,  D_M7=58,  A_M7=56,  G_M7=52,  B_M7=46,  E_M7=43,  F_m=42,  C#M=39,  F_M7=38,  AbM=37,  F#M7=34,  D_m7=33,  Bbm=26,  E_m7=24,  C#m=24,  DbM=21,  C_m7=20,  F#m7=19,  B_m7=19,  G_m7=18,  C_m6=17,  B_d=17,  C_M4=16,  A_M4=16,  D_M4=16,  C#d7=15,  F#d=14,  E_m6=14,  E_M4=14,  F_M4=14,  D_m6=12,  F#M4=12,  A_m7=11,  G#d=11,  A_m6=10,  C#d=10,  C#m7=9,  G_M4=8,  B_d7=8,  D#d=7,  C#M7=7,  F_m7=7,  F#m6=7,  G#d7=6,  E_d=6,  Bbm6=6,  G#m=6,  C_M6=6,  A#d=5,  A_d=5,  Bbd=5,  A#d7=4,  F_M6=4,  D_d7=4,  Dbm=4,  D#d7=4,  G_m6=3,  D_M6=3,  F_d=3,  B_M4=3,  F_m6=3,  G_M6=3,  Dbm7=3,  BbM7=3,  G_d=3,  A_m4=2,  B_m6=2,  C_d6=2,  A_M6=2,  C_d7=2,  Dbd7=2,  Dbd=2,  Abm=2,  D#m=2,  D#M=2,  C#d6=2,  C#M4=2,  EbM7=1,  F#d7=1,  Abd=1,  Ebd=1,  DbM7=1,  F_d7=1,  G#M=1,  D#d6=1；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=4.970367640442073, MajorityClassPercentage=8.879082082965578, MajorityClassSize=503, MinorityClassPercentage=0.0176522506619594, MinorityClassSize=1, NumberOfBinaryFeatures=12, NumberOfClasses=102, NumberOfFeatures=17, NumberOfInstances=5665, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=2, NumberOfSymbolicFeatures=15, PercentageOfBinaryFeatures=70.58823529411765, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为巴赫合唱和声数据，包含 60 首合唱曲的 5665 个事件。目标变量 V17 为和弦标签，共 102 类；每个事件由音高类别、低音和节拍等特征描述。用于高基数、长尾的和弦识别分类。
- **备注**：巴赫合唱和声；102 类高基数、长尾，建议单独报告。

### 40666 · clean2

- **任务**：classification（合成/高维）
- **OpenML**：<https://www.openml.org/d/40666>；版本 1；许可证 public
- **规模**：6,598 行 × 168 个建模特征（原表 169 列，辅助标签 0 个）
- **特征类型**：数值 168（整数 168 / 浮点 0），类别 0；离散 0 / 连续 168；二值 0；常量 0
- **目标**：`class`；binary; 2 classes; 0=5581, 1=1017；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=0.620098559013088, MajorityClassPercentage=84.58623825401637, MajorityClassSize=5581, MinorityClassPercentage=15.413761745983631, MinorityClassSize=1017, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=169, NumberOfInstances=6598, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=168, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=0.591715976331361, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集由 Musk 数据衍生而来，为 168 维高维二分类数据，目标变量 class 为二分类。任务是根据高维特征判断样本类别，适合用于高维分类实验。
- **备注**：168 维高维；二分类。

### 803 · delta_ailerons

- **任务**：classification（航空控制）
- **OpenML**：<https://www.openml.org/d/803>；版本 1；许可证 Public
- **规模**：7,129 行 × 5 个建模特征（原表 6 列，辅助标签 0 个）
- **特征类型**：数值 5（整数 0 / 浮点 5），类别 0；离散 0 / 连续 5；二值 0；常量 0
- **目标**：`binaryClass`；binary; 2 classes; P=3783, N=3346；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=0.9972877951195075, MajorityClassPercentage=53.06494599523075, MajorityClassSize=3783, MinorityClassPercentage=46.93505400476925, MinorityClassSize=3346, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=6, NumberOfInstances=7129, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=5, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=16.666666666666664, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集是 ailerons 回归数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类。用于分类建模与算法比较。
- **备注**：ailerons 回归数据的 binaryClass 版本；二分类。

### 761 · cpu_act

- **任务**：classification（计算机性能）
- **OpenML**：<https://www.openml.org/d/761>；版本 3；许可证 Public
- **规模**：8,192 行 × 21 个建模特征（原表 22 列，辅助标签 0 个）
- **特征类型**：数值 21（整数 9 / 浮点 12），类别 0；离散 0 / 连续 21；二值 0；常量 0
- **目标**：`binaryClass`；binary; 2 classes; N=5715, P=2477；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=0.8841664897438648, MajorityClassPercentage=69.76318359375, MajorityClassSize=5715, MinorityClassPercentage=30.23681640625, MinorityClassSize=2477, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=22, NumberOfInstances=8192, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=21, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=4.545454545454546, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集是 cpu_act 回归数据的二值化版本，目标变量 binaryClass 为二分类。原始连续目标按均值阈值转换为 P 和 N 两类。用于分类实验。
- **备注**：cpu_act 回归数据的 binaryClass 版本；二分类。

### 42477 · default-of-credit-card-clients

- **任务**：classification（金融/信用）
- **OpenML**：<https://www.openml.org/d/42477>；版本 1；许可证 CC0
- **规模**：30,000 行 × 23 个建模特征（原表 24 列，辅助标签 0 个）
- **特征类型**：数值 23（整数 23 / 浮点 0），类别 0；离散 9 / 连续 14；二值 1；常量 0
- **目标**：`y`；binary; 2 classes; 0=23364, 1=6636；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 35
- **OpenML 官方质量**：MajorityClassPercentage=77.88000000000001, MajorityClassSize=23364, MinorityClassPercentage=22.12, MinorityClassSize=6636, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=24, NumberOfInstances=30000, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=23, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=4.166666666666666, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为台湾信用卡客户违约数据，目标变量 y 为二分类，预测客户下月是否违约。特征包括信用额度、性别、教育、婚姻、年龄、还款历史、账单金额和还款金额等。用于信用风险与违约预测。
- **备注**：信用卡违约；二分类。

### 279 · meta_stream_intervals.arff

- **任务**：classification（流数据）
- **OpenML**：<https://www.openml.org/d/279>；版本 1；许可证 Public
- **规模**：45,164 行 × 74 个建模特征（原表 75 列，辅助标签 0 个）
- **特征类型**：数值 74（整数 16 / 浮点 58），类别 0；离散 8 / 连续 66；二值 0；常量 0
- **目标**：`class`；multiclass; 11 classes; moa.LeveragingBag_HoeffdingTree(1)=23021, moa.OzaBag_HoeffdingTree(1)=5909, moa.OzaBoost_HoeffdingTree(1)=5548, moa.LeveragingBag_kNN(1)=3276, moa.NaiveBayes(1)=2642, moa.kNN(1)=1637, moa.SPegasos(1)=1157, moa.WEKAClassifier_SMO_PolyKernel(1)=1040, moa.WEKAClassifier_OneR(1)=784, moa.WEKAClassifier_J48(1)=77, moa.HoeffdingTree(1)=73；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=2.3315729152494553, MajorityClassPercentage=50.97201310778496, MajorityClassSize=23021, MinorityClassPercentage=0.16163315915330795, MinorityClassSize=73, NumberOfBinaryFeatures=0, NumberOfClasses=11, NumberOfFeatures=75, NumberOfInstances=45164, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=74, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为流式区间分类数据，目标变量 class 为 11 类多分类。样本以流式区间形式组织，用于评估流式或增量分类方法。
- **备注**：流数据；11 类多分类。

### 1506 · thoracic-surgery

- **任务**：classification（医学）
- **OpenML**：<https://www.openml.org/d/1506>；版本 1；许可证 Public
- **规模**：470 行 × 16 个建模特征（原表 17 列，辅助标签 0 个）
- **特征类型**：数值 16（整数 14 / 浮点 2），类别 0；离散 13 / 连续 3；二值 10；常量 0
- **目标**：`Class`；binary; 2 classes; 2=400, 1=70；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=0.6071716548713029, MajorityClassPercentage=85.1063829787234, MajorityClassSize=400, MinorityClassPercentage=14.893617021276595, MinorityClassSize=70, NumberOfBinaryFeatures=11, NumberOfClasses=2, NumberOfFeatures=17, NumberOfInstances=470, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=3, NumberOfSymbolicFeatures=14, PercentageOfBinaryFeatures=64.70588235294117, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为胸外科肺癌手术数据，目标变量 Class 为二分类，预测患者术后一年内是否死亡。数据来自接受主要肺切除的患者，特征包括诊断、肺功能、术前症状和年龄等。用于术后生存预测。
- **备注**：胸外科手术；二分类。

### 1511 · wholesale-customers

- **任务**：classification（商业）
- **OpenML**：<https://www.openml.org/d/1511>；版本 1；许可证 Public
- **规模**：440 行 × 8 个建模特征（原表 9 列，辅助标签 0 个）
- **特征类型**：数值 8（整数 8 / 浮点 0），类别 0；离散 2 / 连续 6；二值 0；常量 0
- **目标**：`Channel`；binary; 2 classes; 1=298, 2=142；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=0.9073226451896848, MajorityClassPercentage=67.72727272727272, MajorityClassSize=298, MinorityClassPercentage=32.27272727272727, MinorityClassSize=142, NumberOfBinaryFeatures=1, NumberOfClasses=2, NumberOfFeatures=9, NumberOfInstances=440, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=7, NumberOfSymbolicFeatures=2, PercentageOfBinaryFeatures=11.11111111111111, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为批发客户数据，目标变量 Channel 为二分类，区分 Horeca 酒店餐饮渠道与零售渠道。特征为客户在生鲜、奶制品、杂货、冷冻、洗涤纸品和熟食等品类的年支出，并包含区域信息。用于客户渠道分类。
- **备注**：批发客户渠道；二分类。

### 44962 · forest_fires

- **任务**：regression（环境）
- **OpenML**：<https://www.openml.org/d/44962>；版本 9；许可证 CC BY 4.0
- **规模**：517 行 × 12 个建模特征（原表 13 列，辅助标签 0 个）
- **特征类型**：数值 10（整数 3 / 浮点 7），类别 2；离散 4 / 连续 8；二值 0；常量 0
- **目标**：`area`；continuous; min=0.0, max=1090.84, mean=12.847292069632493；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 4
- **OpenML 官方质量**：MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=13, NumberOfInstances=517, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=11, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为葡萄牙东北部森林火灾数据，目标变量 area 为连续变量，预测过火面积。特征包括 Montesinho 公园坐标、月份、星期以及 FWI 气象指数、温度、湿度、风速和降雨等。目标零膨胀且明显偏斜，建模时常考虑对数变换。
- **备注**：森林火灾面积；目标 area 零膨胀（247/517 为 0）。

### 44960 · energy_efficiency

- **任务**：regression（建筑/能源）
- **OpenML**：<https://www.openml.org/d/44960>；版本 9；许可证 CC BY 4.0
- **规模**：768 行 × 8 个建模特征（原表 9 列，辅助标签 0 个）
- **特征类型**：数值 8（整数 2 / 浮点 6），类别 0；离散 2 / 连续 6；二值 1；常量 0
- **目标**：`heating_load`；continuous; min=6.01, max=43.1, mean=22.3071953125；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=9, NumberOfInstances=768, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=9, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为建筑能耗数据，目标变量 heating_load 为连续变量，预测建筑供暖负荷。样本为 768 种模拟建筑形状，特征包括相对紧凑度、表面积、墙体与屋顶面积、高度、朝向和玻璃面积等。用于建筑能效回归。
- **备注**：建筑能耗；固定目标 heating_load；cooling_load 不作为特征。

### 44959 · concrete_compressive_strength

- **任务**：regression（材料/工程）
- **OpenML**：<https://www.openml.org/d/44959>；版本 7；许可证 CC BY 4.0
- **规模**：1,030 行 × 8 个建模特征（原表 9 列，辅助标签 0 个）
- **特征类型**：数值 8（整数 1 / 浮点 7），类别 0；离散 1 / 连续 7；二值 0；常量 0
- **目标**：`strength`；continuous; min=2.331807832, max=82.5992248, mean=35.8178358261136；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 25
- **OpenML 官方质量**：MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=9, NumberOfInstances=1030, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=9, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为混凝土抗压强度数据，目标变量 strength 为连续变量，预测混凝土抗压强度。特征包括水泥、高炉矿渣、粉煤灰、水、减水剂、粗细骨料用量和龄期。用于土木工程材料性能回归。
- **备注**：混凝土抗压强度；连续目标。

### 541 · socmob

- **任务**：regression（社会科学）
- **OpenML**：<https://www.openml.org/d/541>；版本 1；许可证 Public
- **规模**：1,156 行 × 5 个建模特征（原表 6 列，辅助标签 0 个）
- **特征类型**：数值 1（整数 0 / 浮点 1），类别 4；离散 4 / 连续 1；二值 2；常量 0
- **目标**：`counts_for_sons_current_occupation`；continuous; min=0.0, max=414.0, mean=18.21280276816609；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=[], MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=2, NumberOfClasses=0, NumberOfFeatures=6, NumberOfInstances=1156, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=2, NumberOfSymbolicFeatures=4, PercentageOfBinaryFeatures=33.33333333333333, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为社会流动数据，目标变量 counts_for_sons_current_occupation 为连续计数，描述儿子当前职业的加权频数。数据以父亲职业、儿子职业、家庭结构和种族交叉表形式组织。用于社会流动与家庭结构影响的回归分析。
- **备注**：社会流动；连续目标。

### 44957 · airfoil_self_noise

- **任务**：regression（工程/声学）
- **OpenML**：<https://www.openml.org/d/44957>；版本 8；许可证 CC BY 4.0
- **规模**：1,503 行 × 5 个建模特征（原表 6 列，辅助标签 0 个）
- **特征类型**：数值 5（整数 1 / 浮点 4），类别 0；离散 0 / 连续 5；二值 0；常量 0
- **目标**：`sound_pressure`；continuous; min=103.38, max=140.987, mean=124.83594278110448；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=6, NumberOfInstances=1503, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=6, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为 NASA 翼型自噪声数据，目标变量 sound_pressure 为连续变量，预测翼型自噪声声压级。特征包括频率、攻角、弦长、自由流速和位移厚度，来自风洞声学测试。用于气动噪声回归。
- **备注**：翼型自噪声；连续目标。

### 688 · visualizing_soil

- **任务**：regression（环境/土壤）
- **OpenML**：<https://www.openml.org/d/688>；版本 1；许可证 Public
- **规模**：8,641 行 × 4 个建模特征（原表 5 列，辅助标签 0 个）
- **特征类型**：数值 4（整数 1 / 浮点 3），类别 0；离散 1 / 连续 3；二值 1；常量 0
- **目标**：`track`；continuous; min=1.0, max=40.0, mean=16.86332600393473；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=[], MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=1, NumberOfClasses=0, NumberOfFeatures=5, NumberOfInstances=8641, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=4, NumberOfSymbolicFeatures=1, PercentageOfBinaryFeatures=20, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为土壤可视化案例中的回归数据，目标变量 track 为连续值。数据包含土壤相关测量特征，主要用于回归建模和图形化探索分析。
- **备注**：土壤可视化；连续目标。

### 201 · pol

- **任务**：regression（商业）
- **OpenML**：<https://www.openml.org/d/201>；版本 1；许可证 Public
- **规模**：15,000 行 × 48 个建模特征（原表 49 列，辅助标签 0 个）
- **特征类型**：数值 48（整数 48 / 浮点 0），类别 0；离散 22 / 连续 26；二值 0；常量 22
- **目标**：`foo`；discrete_numeric; min=0.0, max=100.0, mean=28.945333333333334；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 42
- **OpenML 官方质量**：ClassEntropy=[], MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=49, NumberOfInstances=15000, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=49, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为某商业电信应用的回归数据，目标变量 foo 为连续变量但仅取 11 个值。数据包含约 15000 个案例和 48 个建模特征，源自商业回归问题。用于回归建模与算法评估。
- **备注**：波兰公司；OpenML 官方回归任务，目标 foo 仅 11 个取值。

### 216 · elevators

- **任务**：regression（控制工程）
- **OpenML**：<https://www.openml.org/d/216>；版本 1；许可证 Public
- **规模**：16,599 行 × 18 个建模特征（原表 19 列，辅助标签 0 个）
- **特征类型**：数值 18（整数 4 / 浮点 14），类别 0；离散 0 / 连续 18；二值 0；常量 0
- **目标**：`Goal`；continuous; min=0.012, max=0.078, mean=0.02162497740827761；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=[], MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=19, NumberOfInstances=16599, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=19, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为电梯控制回归数据，目标变量 Goal 为连续变量，与飞机升降舵控制动作相关。数据来自 F16 飞机控制任务，但目标变量和属性与 ailerons 域不同。用于控制系统回归预测。
- **备注**：电梯控制；连续目标。

### 537 · houses

- **任务**：regression（房地产）
- **OpenML**：<https://www.openml.org/d/537>；版本 1；许可证 Public
- **规模**：20,640 行 × 8 个建模特征（原表 9 列，辅助标签 0 个）
- **特征类型**：数值 8（整数 5 / 浮点 3），类别 0；离散 0 / 连续 8；二值 0；常量 0
- **目标**：`median_house_value`；continuous; min=14999.0, max=500001.0, mean=206855.81690891474；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=[], MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=9, NumberOfInstances=20640, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=9, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为加州房价回归数据，目标变量 median_house_value 为连续变量，基于 1990 年人口普查街区组数据。包含约 20640 个观测，特征涉及地理位置、人口密度和住房市场变量。用于房价中位数预测。
- **备注**：加州房价；连续目标。

### 43174 · superconduct

- **任务**：regression（材料）
- **OpenML**：<https://www.openml.org/d/43174>；版本 1；许可证 CC BY 4.0
- **规模**：21,263 行 × 81 个建模特征（原表 82 列，辅助标签 0 个）
- **特征类型**：数值 81（整数 3 / 浮点 78），类别 0；离散 2 / 连续 79；二值 0；常量 0
- **目标**：`critical_temp`；continuous; min=0.00021, max=185.0, mean=34.421219135352494；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 66
- **OpenML 官方质量**：MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=82, NumberOfInstances=21263, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=82, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为超导材料数据，目标变量 critical_temp 为连续变量，预测超导临界温度。包含 21263 个超导体样本，前 81 列为提取的特征。用于材料科学中的超导性能回归。
- **备注**：超导临界温度；81 维连续目标。

### 574 · house_16H

- **任务**：regression（房地产）
- **OpenML**：<https://www.openml.org/d/574>；版本 1；许可证 Public
- **规模**：22,784 行 × 16 个建模特征（原表 17 列，辅助标签 0 个）
- **特征类型**：数值 16（整数 1 / 浮点 15），类别 0；离散 0 / 连续 16；二值 0；常量 0
- **目标**：`price`；continuous; min=0.0, max=500001.0, mean=50074.43978230337；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 1
- **OpenML 官方质量**：ClassEntropy=[], MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=17, NumberOfInstances=22784, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=17, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为美国 1990 年人口普查衍生的房价回归数据，目标变量 price 为连续变量，预测区域房屋中位价格。包含 22784 个案例和 16 个建模特征，特征为人口组成和住房市场指标。属于较高难度的 House 16H 版本。
- **备注**：房价；连续目标。

### 42495 · delays_zurich_transport

- **任务**：regression（交通）
- **OpenML**：<https://www.openml.org/d/42495>；版本 2；许可证 CCZero
- **规模**：27,327 行 × 17 个建模特征（原表 18 列，辅助标签 0 个）
- **特征类型**：数值 16（整数 10 / 浮点 6），类别 1；离散 5 / 连续 12；二值 2；常量 0
- **目标**：`delay`；continuous; min=-2430.0, max=2130.0, mean=54.97672631463388；缺失 0
- **缺失/重复**：缺失单元格 657；重复行 2
- **OpenML 官方质量**：MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=1, NumberOfClasses=0, NumberOfFeatures=18, NumberOfInstances=27327, NumberOfInstancesWithMissingValues=657, NumberOfMissingValues=657, NumberOfNumericFeatures=13, NumberOfSymbolicFeatures=5, PercentageOfBinaryFeatures=5.555555555555555, PercentageOfMissingValues=0.13356753394079116
- **描述**（LLM 整理）：该数据集为苏黎世公共交通延误数据，目标变量 delay 为连续变量，预测交通延误。数据覆盖 2016 年末的公共交通记录，包含时间与线路相关特征，并经过清洗和降采样。用于交通延误回归。
- **备注**：苏黎世交通延误；连续目标。

### 215 · 2dplanes

- **任务**：regression（合成）
- **OpenML**：<https://www.openml.org/d/215>；版本 1；许可证 Public
- **规模**：40,768 行 × 10 个建模特征（原表 11 列，辅助标签 0 个）
- **特征类型**：数值 10（整数 10 / 浮点 0），类别 0；离散 10 / 连续 0；二值 1；常量 0
- **目标**：`y`；continuous; min=-12.6943, max=12.2026, mean=0.009558489702757066；缺失 0
- **缺失/重复**：缺失单元格 0；重复行 0
- **OpenML 官方质量**：ClassEntropy=[], MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=11, NumberOfInstances=40768, NumberOfInstancesWithMissingValues=0, NumberOfMissingValues=0, NumberOfNumericFeatures=11, NumberOfSymbolicFeatures=0, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0
- **描述**（LLM 整理）：该数据集为人工合成回归数据，目标变量 y 为连续变量。10 个属性按离散概率生成，目标由两条线性规则根据 X1 取值决定并加入噪声。包含 40768 个案例，用于回归算法测试。
- **备注**：合成数据；目标几乎全唯一。

### 42496 · seattlecrime6

- **任务**：regression（城市/犯罪）
- **OpenML**：<https://www.openml.org/d/42496>；版本 2；许可证 CC0
- **规模**：52,358 行 × 7 个建模特征（原表 8 列，辅助标签 0 个）
- **特征类型**：数值 2（整数 2 / 浮点 0），类别 5；离散 6 / 连续 1；二值 0；常量 0
- **目标**：`Reported_Time`；continuous; min=0.0, max=1403.0, mean=756.7816379540853；缺失 0
- **缺失/重复**：缺失单元格 650；重复行 10623
- **OpenML 官方质量**：MajorityClassPercentage=[], MajorityClassSize=[], MinorityClassPercentage=[], MinorityClassSize=[], NumberOfBinaryFeatures=0, NumberOfClasses=0, NumberOfFeatures=8, NumberOfInstances=52358, NumberOfInstancesWithMissingValues=327, NumberOfMissingValues=650, NumberOfNumericFeatures=3, NumberOfSymbolicFeatures=5, PercentageOfBinaryFeatures=0, PercentageOfMissingValues=0.15518163413422972
- **描述**（LLM 整理）：该数据集为西雅图犯罪报告数据，目标变量 Reported_Time 为时间相关变量，预测犯罪报告时间。数据来自西雅图警方犯罪记录，包含事件、日期和地点等特征，并经过降采样与特征编码。用于犯罪时间回归分析。
- **备注**：西雅图犯罪；目标 29 个取值。

