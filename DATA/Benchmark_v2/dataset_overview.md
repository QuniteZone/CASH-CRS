# CASH benchmark v2 — 35 datasets

Classification: 18 · Regression: 17

| # | label | task | rows | features | domain | source |
|---:|---|---|---:|---:|---|---|
| 1 | `scene_312` | classification | 2,407 | 294 | 图像 | scene |
| 2 | `BachChoralHarmony_4552` | classification | 5,665 | 16 | 音乐 | BachChoralHarmony |
| 3 | `cpu_act_761` | classification | 8,192 | 21 | 计算机性能 | cpu_act |
| 4 | `delta_ailerons_803` | classification | 7,129 | 5 | 航空控制 | delta_ailerons |
| 5 | `default-of-credit-card-clients_42477` | classification | 30,000 | 23 | 金融/信用 | default-of-credit-card-clients |
| 6 | `pol_201` | regression | 15,000 | 48 | 商业 | pol |
| 7 | `elevators_216` | regression | 16,599 | 18 | 控制工程 | elevators |
| 8 | `houses_537` | regression | 20,640 | 8 | 房地产 | houses |
| 9 | `socmob_541` | regression | 1,156 | 5 | 社会科学 | socmob |
| 10 | `house_16H_574` | regression | 22,784 | 16 | 房地产 | house_16H |
| 11 | `delays_zurich_transport_42495` | regression | 27,327 | 17 | 交通 | delays_zurich_transport |
| 12 | `superconduct_43174` | regression | 21,263 | 81 | 材料 | superconduct |
| 13 | `airfoil_self_noise_44957` | regression | 1,503 | 5 | 工程/声学 | airfoil_self_noise |
| 14 | `concrete_compressive_strength_44959` | regression | 1,030 | 8 | 材料/工程 | concrete_compressive_strength |
| 15 | `dota2` | classification | 102,944 | 115 | 游戏 | UCI 367 Dota2 Games Results |
| 16 | `2dplanes-cls` | classification | 26,714 | 10 | 合成/线性 | OpenML 727 2dplanes (binary) |
| 17 | `dry-bean` | classification | 13,543 | 16 | 农业 | UCI 602 Dry Bean |
| 18 | `in-vehicle-coupon` | classification | 12,610 | 25 | 市场营销 | UCI 603 In-Vehicle Coupon |
| 19 | `support2` | classification | 9,105 | 42 | 医疗 | UCI 880 SUPPORT2 |
| 20 | `qsar-oral` | classification | 8,515 | 1,024 | 化学/毒理 | UCI 508 QSAR Oral Toxicity |
| 21 | `students-dropout` | classification | 4,424 | 36 | 教育 | UCI 697 Students' Dropout |
| 22 | `iranian-churn` | classification | 2,850 | 13 | 电信 | UCI 563 Iranian Churn |
| 23 | `obesity` | classification | 2,087 | 16 | 健康 | UCI 544 Obesity Levels |
| 24 | `ova-breast` | classification | 1,545 | 10,935 | 生物/基因 | OpenML 1128 OVA Breast |
| 25 | `raisin` | classification | 900 | 7 | 农业/食品 | UCI 850 Raisin |
| 26 | `diabetic-retinopathy` | classification | 1,146 | 21 | 医疗 | UCI 329 Diabetic Retinopathy |
| 27 | `online-shoppers` | classification | 12,205 | 17 | 电子商务 | UCI 468 Online Shoppers Purchasing Intention |
| 28 | `gas-turbine` | regression | 36,726 | 9 | 能源 | UCI 551 Gas Turbine CO/NOx |
| 29 | `beijing-pm25` | regression | 41,757 | 11 | 环境 | UCI 381 Beijing PM2.5 |
| 30 | `seoul-bike` | regression | 8,760 | 11 | 交通 | UCI 560 Seoul Bike Sharing Demand |
| 31 | `tetouan-power` | regression | 52,416 | 5 | 能源 | UCI 849 Tetouan City Power |
| 32 | `apartment-rent` | regression | 91,923 | 13 | 房产 | UCI 555 Apartment for Rent |
| 33 | `wine-reviews` | regression | 70,444 | 6 | 食品 | OpenML 43259 Wine Reviews |
| 34 | `appliances-energy` | regression | 19,735 | 27 | 能源 | UCI 374 Appliances Energy |
| 35 | `parkinsons-telemonitoring` | regression | 5,875 | 19 | 医疗 | UCI 189 Parkinsons Telemonitoring |

## Size buckets

| bucket | n |
|---|---:|
| <1k | 1 |
| 1k–5k | 9 |
| 5k–20k | 13 |
| >20k | 12 |

## Feature buckets

| bucket | n |
|---|---:|
| <20 | 22 |
| 20–49 | 8 |
| 50–99 | 1 |
| ≥100 | 4 |

## Provenance

- OpenML was unreachable from this host; new datasets come from UCI
  (`ucimlrepo` / static archives) and the local OpenML CSV snapshot
  corpus, screened against the 344 datasets already in the CASH KB.
- `kept_v1` rows are copied unchanged from `DATA/Benchmark`.
- New rows have missing labels and exact duplicate rows removed before
  writing; this is recorded in each `metadata.json`.
