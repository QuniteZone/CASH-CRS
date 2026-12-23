# 三随机种子对比：QG-CASH-V2 与五个基线（进行中）

- 生成时间：2026-11-10
- 数据集：Benchmark v2 全部 35 个（18 分类 / 17 回归）
- 随机种子：42 / 43 / 44；同一 `(dataset, seed)` 下所有方法共享完全相同的 60/20/20 数据划分。
- 预算：每方法每数据集 100 次评估。
- 当前状态：**RS / BO / AC / AMG 已完成；QG-CASH-V2 已完成（105/105）；LLM-CASH 运行中。**
- 因此本文的排名、名次与胜负统计**在 RS / BO / AC / AMG / QG 五个方法之间计算**；LLM-CASH 列保留占位（`—`），完成后补入并重算。

## 1. 口径与格式

- 单元格为 **三次运行的均值 ± 样本标准差（ddof=1）**。
- 分类指标为 Accuracy（表中以 % 显示，2 位小数）；回归指标为 R²（4 位小数），越高越好。
- **加粗**：该数据集当前可用方法中的最优均值；**下划线**：次优；并列最优全部加粗。
- `(n=2)` 表示该单元格只有 2 个有效 seed（另一次运行超时/无最终结果）。
- AC 只支持分类，回归表不列 AC。
- `—` 表示该方法尚未完成或该任务类型不适用；LLM-CASH 暂不参与最优/次优判定。

### 1.1 未完成与缺失说明

- **BO**：`beijing-pm25` seed43、`in-vehicle-coupon` seed44 超时（10 小时上限），对应单元格为 `n=2`。
- **AC**：`obesity` 三个 seed 均无最终结果（`no_final`），该格为 `—`；`2dplanes-cls` seed44 超时，该格为 `n=2`。
- **QG-CASH-V2**：105/105 成功；`ova-breast/seed43` 单次 24754 秒（6h53m），仍在上限内。
- **AMG**：105 个 `(dataset, seed)` 组合中 104 个成功；`ova-breast` seed44 超时（8 小时上限），该格为 `n=2`。
- **LLM-CASH**：运行中（截至本文档生成时 15/105 成功），尚未纳入排名。

## 2. 数据集级结果

### 2.1 分类（Accuracy，%，18 个数据集）

<table style="min-width: 200px;">
<colgroup><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"><col style="min-width: 25px;"></colgroup><tbody><tr><th colspan="1" rowspan="1"><p>数据集</p></th><th colspan="1" rowspan="1"><p>行数</p></th><th colspan="1" rowspan="1"><p>RS</p></th><th colspan="1" rowspan="1"><p>BO</p></th><th colspan="1" rowspan="1"><p>AC</p></th><th colspan="1" rowspan="1"><p>AMG</p></th><th colspan="1" rowspan="1"><p>LLM-CASH</p></th><th colspan="1" rowspan="1"><p>QG-CASH-V2</p></th></tr><tr><td colspan="1" rowspan="1"><p>dota2</p></td><td colspan="1" rowspan="1"><p>102944</p></td><td colspan="1" rowspan="1"><p>60.04 ± 0.22</p></td><td colspan="1" rowspan="1"><p>60.09 ± 0.17</p></td><td colspan="1" rowspan="1"><p><strong>60.24 ± 0.41</strong></p></td><td colspan="1" rowspan="1"><p><u>60.20 ± 0.13</u></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>60.06 ± 0.16</p></td></tr><tr><td colspan="1" rowspan="1"><p>default-of-credit-card-clients_42477</p></td><td colspan="1" rowspan="1"><p>30000</p></td><td colspan="1" rowspan="1"><p><strong>81.72 ± 0.12</strong></p></td><td colspan="1" rowspan="1"><p><u>81.54 ± 0.07</u></p></td><td colspan="1" rowspan="1"><p>81.37 ± 0.22</p></td><td colspan="1" rowspan="1"><p><strong>81.72 ± 0.18</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>81.41 ± 0.63</p></td></tr><tr><td colspan="1" rowspan="1"><p>2dplanes-cls</p></td><td colspan="1" rowspan="1"><p>26714</p></td><td colspan="1" rowspan="1"><p>90.77 ± 0.53</p></td><td colspan="1" rowspan="1"><p><u>90.85 ± 0.22</u></p></td><td colspan="1" rowspan="1"><p>90.72 ± 0.21 (n=2)</p></td><td colspan="1" rowspan="1"><p>90.77 ± 0.23</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><strong>90.90 ± 0.42</strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>dry-bean</p></td><td colspan="1" rowspan="1"><p>13543</p></td><td colspan="1" rowspan="1"><p>92.53 ± 0.37</p></td><td colspan="1" rowspan="1"><p>92.36 ± 0.35</p></td><td colspan="1" rowspan="1"><p>92.07 ± 0.48</p></td><td colspan="1" rowspan="1"><p><strong>92.58 ± </strong></p><p><strong>0.45</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><u>92.57 ± 0.31</u></p></td></tr><tr><td colspan="1" rowspan="1"><p>in-vehicle-coupon</p></td><td colspan="1" rowspan="1"><p>12610</p></td><td colspan="1" rowspan="1"><p>75.81 ± 0.48</p></td><td colspan="1" rowspan="1"><p>76.67 ± 0.98 (n=2)</p></td><td colspan="1" rowspan="1"><p><strong>76.93 ± 0.63</strong></p></td><td colspan="1" rowspan="1"><p><u>76.87 ± 0.19</u></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>76.43 ± 0.82</p></td></tr><tr><td colspan="1" rowspan="1"><p>online-shoppers</p></td><td colspan="1" rowspan="1"><p>12205</p></td><td colspan="1" rowspan="1"><p>84.30 ± 0.06</p></td><td colspan="1" rowspan="1"><p>84.46 ± 0.49</p></td><td colspan="1" rowspan="1"><p><u>84.51 ± 0.52</u></p></td><td colspan="1" rowspan="1"><p><strong>84.69 ± 0.35</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><strong>84.69 ± 0.13</strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>support2</p></td><td colspan="1" rowspan="1"><p>9105</p></td><td colspan="1" rowspan="1"><p>78.25 ± 0.95</p></td><td colspan="1" rowspan="1"><p>78.22 ± 0.84</p></td><td colspan="1" rowspan="1"><p>77.91 ± 1.03</p></td><td colspan="1" rowspan="1"><p><u>78.36 ± 1.08</u></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><strong>78.49 ± 1.17</strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>qsar-oral</p></td><td colspan="1" rowspan="1"><p>8515</p></td><td colspan="1" rowspan="1"><p><u>94.27 ± 0.34</u></p></td><td colspan="1" rowspan="1"><p>93.64 ± 0.66</p></td><td colspan="1" rowspan="1"><p>93.88 ± 0.22</p></td><td colspan="1" rowspan="1"><p><strong>94.40 ± 0.30</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>94.17 ± 0.17</p></td></tr><tr><td colspan="1" rowspan="1"><p>cpu_act_761</p></td><td colspan="1" rowspan="1"><p>8192</p></td><td colspan="1" rowspan="1"><p><u>93.51 ± 0.64</u></p></td><td colspan="1" rowspan="1"><p>92.66 ± 0.78</p></td><td colspan="1" rowspan="1"><p>92.94 ± 0.35</p></td><td colspan="1" rowspan="1"><p><strong>93.65 ± 0.48</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>93.06 ± 0.52</p></td></tr><tr><td colspan="1" rowspan="1"><p>delta_ailerons_803</p></td><td colspan="1" rowspan="1"><p>7129</p></td><td colspan="1" rowspan="1"><p>93.88 ± 0.59</p></td><td colspan="1" rowspan="1"><p><strong>94.34 ± 0.39</strong></p></td><td colspan="1" rowspan="1"><p><strong>94.34 ± 0.89</strong></p></td><td colspan="1" rowspan="1"><p><strong>94.34 ± 1.01</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><u>94.30 ± 0.59</u></p></td></tr><tr><td colspan="1" rowspan="1"><p>BachChoralHarmony_4552</p></td><td colspan="1" rowspan="1"><p>5665</p></td><td colspan="1" rowspan="1"><p>76.38 ± 2.24</p></td><td colspan="1" rowspan="1"><p>77.99 ± 0.36</p></td><td colspan="1" rowspan="1"><p>75.58 ± 1.15</p></td><td colspan="1" rowspan="1"><p><strong>78.99 ± 1.02</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><u>78.05 ± 0.58</u></p></td></tr><tr><td colspan="1" rowspan="1"><p>students-dropout</p></td><td colspan="1" rowspan="1"><p>4424</p></td><td colspan="1" rowspan="1"><p>76.80 ± 1.36</p></td><td colspan="1" rowspan="1"><p><strong>77.51 ± 0.57</strong></p></td><td colspan="1" rowspan="1"><p>76.23 ± 1.09</p></td><td colspan="1" rowspan="1"><p><u>77.21 ± 0.85</u></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>77.02 ± 0.58</p></td></tr><tr><td colspan="1" rowspan="1"><p>iranian-churn</p></td><td colspan="1" rowspan="1"><p>2850</p></td><td colspan="1" rowspan="1"><p><u>95.44 ± 0.80</u></p></td><td colspan="1" rowspan="1"><p>95.26 ± 1.06</p></td><td colspan="1" rowspan="1"><p>95.38 ± 0.79</p></td><td colspan="1" rowspan="1"><p>95.15 ± 0.51</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><strong>95.96 ± 1.23</strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>scene_312</p></td><td colspan="1" rowspan="1"><p>2407</p></td><td colspan="1" rowspan="1"><p>88.59 ± 0.36</p></td><td colspan="1" rowspan="1"><p><strong>90.39 ± 1.38</strong></p></td><td colspan="1" rowspan="1"><p><u>90.04 ± 1.85</u></p></td><td colspan="1" rowspan="1"><p>88.94 ± 0.64</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>89.00 ± 1.85</p></td></tr><tr><td colspan="1" rowspan="1"><p>obesity</p></td><td colspan="1" rowspan="1"><p>2087</p></td><td colspan="1" rowspan="1"><p><strong>97.69 ± 0.37</strong></p></td><td colspan="1" rowspan="1"><p>96.97 ± 0.73</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>97.05 ± 0.69</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><u>97.29 ± 0.97</u></p></td></tr><tr><td colspan="1" rowspan="1"><p>ova-breast</p></td><td colspan="1" rowspan="1"><p>1545</p></td><td colspan="1" rowspan="1"><p>96.76 ± 0.65</p></td><td colspan="1" rowspan="1"><p><u>96.77 ± 0.56</u></p></td><td colspan="1" rowspan="1"><p>95.79 ± 1.68</p></td><td colspan="1" rowspan="1"><p>96.44 ± 0.45 (n=2)</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><strong>96.87 ± 0.19</strong></p></td></tr><tr><td colspan="1" rowspan="1"><p>diabetic-retinopathy</p></td><td colspan="1" rowspan="1"><p>1146</p></td><td colspan="1" rowspan="1"><p><strong>74.20 ± 1.33</strong></p></td><td colspan="1" rowspan="1"><p>72.61 ± 3.99</p></td><td colspan="1" rowspan="1"><p>68.84 ± 1.33</p></td><td colspan="1" rowspan="1"><p>70.87 ± 2.85</p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p><u>73.04 ± 5.70</u></p></td></tr><tr><td colspan="1" rowspan="1"><p>raisin</p></td><td colspan="1" rowspan="1"><p>900</p></td><td colspan="1" rowspan="1"><p>87.04 ± 1.70</p></td><td colspan="1" rowspan="1"><p>87.41 ± 1.40</p></td><td colspan="1" rowspan="1"><p><u>87.97 ± 2.25</u></p></td><td colspan="1" rowspan="1"><p><strong>88.70 ± 3.06</strong></p></td><td colspan="1" rowspan="1"><p>—</p></td><td colspan="1" rowspan="1"><p>87.41 ± 2.74</p></td></tr></tbody>
</table>

### 2.2 回归（R²，17 个数据集）

| 数据集 | 行数 | RS | BO | AMG | LLM-CASH | QG-CASH-V2 |
| --- | --- | --- | --- | --- | --- | --- |
| apartment-rent | 91923 | 0.6156 ± 0.0530 | 0.6329 ± 0.0613 | <u>0.6617 ± 0.0845</u> | — | **0.6673 ± 0.0809** |
| wine-reviews | 70444 | 0.4117 ± 0.0017 | 0.4152 ± 0.0058 | **0.4215 ± 0.0051** | — | <u>0.4195 ± 0.0019</u> |
| tetouan-power | 52416 | 0.5024 ± 0.0052 | 0.4927 ± 0.0562 | **0.6104 ± 0.0024** | — | <u>0.6103 ± 0.0013</u> |
| beijing-pm25 | 41757 | 0.8281 ± 0.0304 | 0.8256 ± 0.0779 (n=2) | <u>0.8862 ± 0.0173</u> | — | **0.8868 ± 0.0161** |
| gas-turbine | 36726 | 0.8928 ± 0.0036 | 0.8964 ± 0.0075 | <u>0.9094 ± 0.0035</u> | — | **0.9112 ± 0.0021** |
| delays_zurich_transport_42495 | 27327 | 0.1799 ± 0.0096 | 0.1953 ± 0.0236 | **0.2154 ± 0.0146** | — | <u>0.2148 ± 0.0172</u> |
| house_16H_574 | 22784 | 0.6631 ± 0.0157 | <u>0.6702 ± 0.0180</u> | **0.6746 ± 0.0189** | — | 0.6699 ± 0.0181 |
| superconduct_43174 | 21263 | 0.9203 ± 0.0083 | 0.9263 ± 0.0037 | **0.9304 ± 0.0044** | — | <u>0.9292 ± 0.0040</u> |
| houses_537 | 20640 | 0.8386 ± 0.0037 | 0.8340 ± 0.0186 | **0.8542 ± 0.0083** | — | <u>0.8534 ± 0.0076</u> |
| appliances-energy | 19735 | 0.5261 ± 0.0232 | 0.5468 ± 0.0608 | <u>0.6157 ± 0.0147</u> | — | **0.6277 ± 0.0040** |
| elevators_216 | 16599 | 0.8642 ± 0.0006 | 0.8785 ± 0.0115 | **0.8847 ± 0.0069** | — | <u>0.8827 ± 0.0069</u> |
| pol_201 | 15000 | 0.8699 ± 0.0157 | <u>0.8784 ± 0.0151</u> | **0.8791 ± 0.0145** | — | 0.8774 ± 0.0136 |
| seoul-bike | 8760 | 0.7782 ± 0.0238 | 0.7821 ± 0.0229 | **0.7958 ± 0.0154** | — | <u>0.7845 ± 0.0092</u> |
| parkinsons-telemonitoring | 5875 | 0.9647 ± 0.0106 | 0.9517 ± 0.0186 | <u>0.9731 ± 0.0069</u> | — | **0.9787 ± 0.0037** |
| airfoil_self_noise_44957 | 1503 | 0.9414 ± 0.0063 | 0.9236 ± 0.0335 | **0.9576 ± 0.0047** | — | <u>0.9563 ± 0.0058</u> |
| socmob_541 | 1156 | 0.6051 ± 0.0261 | **0.6833 ± 0.0298** | 0.6610 ± 0.0320 | — | <u>0.6683 ± 0.0391</u> |
| concrete_compressive_strength_44959 | 1030 | 0.9215 ± 0.0220 | 0.8934 ± 0.0505 | **0.9325 ± 0.0157** | — | <u>0.9236 ± 0.0136</u> |

## 3. 方法级汇总（当前 5 方法）

### 3.1 分类

| 方法 | 数据集数 | 主指标均值 ± 数据集间std | 平均名次 | 严格第一 | 并列第一 | 耗时/数据集(分钟) |
| --- | --- | --- | --- | --- | --- | --- |
| AMG | 18 | 85.61 ± 10.22 | 2.31 | 5 | 8 | 100.3 |
| QG-CASH-V2 | 18 | 85.60 ± 10.18 | 2.50 | 4 | 5 | 38.3 |
| BO | 18 | 85.54 ± 10.10 | 3.14 | 2 | 3 | 26.3 |
| RS | 18 | 85.44 ± 10.21 | 3.33 | 2 | 3 | 22.7 |
| AC | 17 | 84.40 ± 10.41 | 3.65 | 2 | 3 | 29.0 |
| LLM-CASH | — | 运行中（约 15/105） | — | — | — | — |

### 3.2 回归

| 方法 | 数据集数 | 主指标均值 ± 数据集间std | 平均名次 | 严格第一 | 并列第一 | 耗时/数据集(分钟) |
| --- | --- | --- | --- | --- | --- | --- |
| AMG | 17 | 0.7567 ± 0.2095 | 1.41 | 11 | 11 | 130.8 |
| QG-CASH-V2 | 17 | 0.7566 ± 0.2087 | 1.82 | 5 | 5 | 43.2 |
| BO | 17 | 0.7310 ± 0.2145 | 3.12 | 1 | 1 | 35.7 |
| RS | 17 | 0.7249 ± 0.2223 | 3.65 | 0 | 0 | 103.8 |
| LLM-CASH | — | 运行中（约 15/105） | — | — | — | — |

说明：LLM-CASH 尚未完成，本文**不使用其部分数据**，LLM-CASH 列仅占位。 AC 只支持分类且 `obesity` 无最终结果，因此 AC 的数据集数为 17，其均值、名次只在 17 个有结果的数据集上计算。

## 4. QG-CASH-V2 与各基线的逐数据集胜负

按数据集的三 seed 均值比较；`胜/平/负` 为 QG 相对该方法的计数（分类 18 个、回归 17 个数据集）。

| 任务 | 对比方法 | QG 胜 | 平 | QG 负 | QG 平均差值 |
| --- | --- | --- | --- | --- | --- |
| 分类 | RS | 13 | 0 | 5 | +0.15 pp |
| 分类 | BO | 11 | 1 | 6 | +0.06 pp |
| 分类 | AC | 12 | 0 | 5 | +0.51 pp |
| 分类 | AMG | 7 | 1 | 10 | \-0.01 pp |
| 回归 | RS | 17 | 0 | 0 | +0.0316 |
| 回归 | BO | 14 | 0 | 3 | +0.0256 |
| 回归 | AMG | 6 | 0 | 11 | \-0.0001 |
| 分类 | 最优基线（RS/BO/AC/AMG） | 4 | 1 | 13 | \-0.37 pp |
| 回归 | 最优基线（RS/BO/AMG） | 5 | 0 | 12 | \-0.0014 |

## 5. 关键观察（自动统计）

### 5.1 分类

- 平均名次排序：AMG 2.31 &lt; QG-CASH-V2 2.50 &lt; BO 3.14 &lt; RS 3.33 &lt; AC 3.65。
- QG-CASH-V2 平均名次 **2.50**，严格第一 **4/18**，并列第一 **5/18**，数据集均值 **85.60% ± 10.18 pp**。
- 对 RS：QG 13 胜 / 0 平 / 5 负。
- 对 BO：QG 11 胜 / 1 平 / 6 负。
- 对 AC：QG 12 胜 / 0 平 / 5 负。
- 对 AMG：QG 7 胜 / 1 平 / 10 负。
- 与逐数据集最优基线相比：QG **4 胜 / 1 平 / 13 负**，平均差值 **-0.37 pp**。QG 在多数数据集上稳定接近最优，但严格超过逐数据集最强基线的场次较少。
- QG 自身最好的三个数据集：`obesity` 97.29%、`ova-breast` 96.87%、`iranian-churn` 95.96%。
- QG 自身最弱的三个数据集：`dota2` 60.06%、`diabetic-retinopathy` 73.04%、`in-vehicle-coupon` 76.43%。

### 5.2 回归

- 平均名次排序：AMG 1.41 &lt; QG-CASH-V2 1.82 &lt; BO 3.12 &lt; RS 3.65。
- QG-CASH-V2 平均名次 **1.82**，严格第一 **5/17**，并列第一 **5/17**，数据集均值 **0.7566 ± 0.2087**。
- 对 RS：QG 17 胜 / 0 平 / 0 负。
- 对 BO：QG 14 胜 / 0 平 / 3 负。
- 对 AMG：QG 6 胜 / 0 平 / 11 负。
- 与逐数据集最优基线相比：QG **5 胜 / 0 平 / 12 负**，平均差值 **-0.0014**。
- QG 自身最好的三个数据集：`parkinsons-telemonitoring` 0.9787、`airfoil_self_noise_44957` 0.9563、`superconduct_43174` 0.9292。
- QG 自身最弱的三个数据集：`delays_zurich_transport_42495` 0.2148、`wine-reviews` 0.4195、`tetouan-power` 0.6103。

### 5.3 种子稳定性与耗时

- classification / RS: 数据集内 seed std 中位数 0.0056，最大 0.0224。
- classification / BO: 数据集内 seed std 中位数 0.0061，最大 0.0399。
- classification / AC: 数据集内 seed std 中位数 0.0079，最大 0.0225。
- classification / AMG: 数据集内 seed std 中位数 0.0049，最大 0.0306。
- classification / QG-CASH-V2: 数据集内 seed std 中位数 0.0059，最大 0.0570。
- regression / RS: 数据集内 seed std 中位数 0.0106，最大 0.0530。
- regression / BO: 数据集内 seed std 中位数 0.0229，最大 0.0779。
- regression / AMG: 数据集内 seed std 中位数 0.0145，最大 0.0845。
- regression / QG-CASH-V2: 数据集内 seed std 中位数 0.0076，最大 0.0809。
- 耗时（分钟/数据集，三 seed 平均）：分类 QG 38.3、AMG 100.3、AC 29.0、BO 26.3、RS 22.7；回归 QG 43.2、AMG 130.8、BO 35.7、RS 103.8。

### 5.4 阶段性结论

- 在目前完成的 5 个方法中，QG 分类平均名次 **2.50**（第二）、回归 **1.82**（第二）；两项第一均为 **AMG**（分类 2.31、回归 1.41）。
- 但 QG 与 AMG 的主指标几乎持平：分类均值 **85.60% vs 85.61%**（差 -0.01 pp），回归 **0.7566 vs 0.7567**（差 -0.0001）。逐数据集看，分类 QG 对 AMG 7 胜 1 平 10 负、平均差 -0.01 pp；回归 6 胜 0 平 11 负、平均差 -0.0001。即 AMG 在更多数据集上小幅领先，而 QG 的胜场幅度更大，两种口径下均值相当。
- 分类：QG 对 RS 13 胜 0 平 5 负（+0.15 pp）、对 BO 11 胜 1 平 6 负（+0.06 pp）；严格第一 4/18；对逐数据集最优基线为 4 胜 1 平 13 负（平均 -0.37 pp），说明分类优势主要来自“稳定接近最优”，而不是每个数据集都最强。
- 回归：QG 对 RS 17 胜 0 负、对 BO 14 胜 3 负，严格第一 5/17；对逐数据集最优基线为 5 胜 0 平 12 负（平均 -0.0014），差异同样主要是与 AMG 的小幅差距。
- 以上名次与胜负均未做多重比较校正；显著性结论应在 LLM-CASH 完成后统一给出。

## 6. 待补充（LLM-CASH）

LLM-CASH 完成后，需要：

1. 重跑 `aggregate_results.py`，把 LLM-CASH 全部 105 个 `(dataset, seed)` 结果并入本实验的 `aggregate/per_run.csv`。
2. 将 LLM-CASH 加入 `AVAILABLE`，重新计算本文所有表：最优/次优标记、平均名次、严格/并列第一、与 QG 的胜负都会随新方法加入而变化。
3. 补做全方法 Wilcoxon signed-rank + Holm 校正、Friedman / Nemenyi CD（当前 5 方法样本量下检验功效有限，暂不给出结论）。

## 7. 数据与复现

- QG-CASH-V2：`results/qg_cash_v2_35ds_3seeds_b100/`（105/105 成功）
- 五基线：`results/baseline_5methods_35ds_3seeds_b100/`（RS/BO/AC/AMG 已完成；LLM-CASH 运行中）
- 本文由 `aggregate/per_run.csv` 直接汇总；重跑聚合：

  ```bash
  python aggregate_results.py --kind method --experiment <experiment> \
    --catalog Config/datasets_benchmark_v2.yaml
  ```
- 误差为同一方法同一数据集在 3 个 seed 上的样本标准差，不是数据集间标准差；方法级汇总表的 ± 是数据集间标准差。