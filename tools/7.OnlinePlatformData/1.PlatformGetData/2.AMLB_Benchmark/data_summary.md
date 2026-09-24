# AMLB 数据采集报告
生成时间: 2026-07-17 20:32:56

## 采集概览

### Tasks
- 分类任务 (Suite 271): 71 个
- 回归任务 (Suite 269): 33 个

### Datasets
共 104 个唯一数据集

### 任务列表
     task_id  dataset_id                            dataset_name       task_type  n_instances  n_features  n_classes
0       2073         181                                   yeast  classification       1484.0         9.0       10.0
1       3945        1111                      KDDCup09_appetency  classification      50000.0       231.0        2.0
2       7593        1596                               covertype  classification     581012.0        55.0        7.0
3      10090        1457                 amazon-commerce-reviews  classification       1500.0     10001.0       50.0
4     146818       40981                              Australian  classification        690.0        15.0        2.0
5     146820       40983                                    wilt  classification       4839.0         6.0        2.0
6     167120       23517                             numerai28.6  classification      96320.0        22.0        2.0
7     168350        1489                                 phoneme  classification       5404.0         6.0        2.0
8     168757          31                                credit-g  classification       1000.0        21.0        2.0
9     168784       40982                      steel-plates-fault  classification       1941.0        28.0        7.0
10    168868       41138                              APSFailure  classification      76000.0       171.0        2.0
11    168909       41163                                 dilbert  classification      10000.0      2001.0        5.0
12    168910       41164                                  fabert  classification       8237.0       801.0        7.0
13    168911       41143                                 jasmine  classification       2984.0       145.0        2.0
14    189354        1169                                airlines  classification     539383.0         8.0        2.0
15    189355       41167                                  dionis  classification     416188.0        61.0      355.0
16    189356       41147                                  albert  classification     425240.0        79.0        2.0
17    189922       41158                                    gina  classification       3153.0       971.0        2.0
18    190137        1487                         ozone-level-8hr  classification       2534.0        73.0        2.0
19    190146          54                                 vehicle  classification        846.0        19.0        4.0
20    190392       41144                                madeline  classification       3140.0       260.0        2.0
21    190410       41145                              philippine  classification       5832.0       309.0        2.0
22    190411       41156                                     ada  classification       4147.0        49.0        2.0
23    190412       41157                                  arcene  classification        100.0     10001.0        2.0
24    211979       41168                                  jannis  classification      83733.0        55.0        4.0
25    211986        4541                           Diabetes130US  classification     101766.0        50.0        3.0
26    359953        1515                              micro-mass  classification        571.0      1301.0       20.0
27    359954         188                              eucalyptus  classification        736.0        20.0        5.0
28    359955        1464        blood-transfusion-service-center  classification        748.0         5.0        2.0
29    359956        1494                             qsar-biodeg  classification       1055.0        42.0        2.0
30    359957        1468                                  cnae-9  classification       1080.0       857.0        9.0
31    359958        1049                                     pc4  classification       1458.0        38.0        2.0
32    359959          23                                     cmc  classification       1473.0        10.0        3.0
33    359960       40975                                     car  classification       1728.0         7.0        4.0
34    359961          12                           mfeat-factors  classification       2000.0       217.0       10.0
35    359962        1067                                     kc1  classification       2109.0        22.0        2.0
36    359963       40984                                 segment  classification       2310.0        20.0        7.0
37    359964       40670                                     dna  classification       3186.0       181.0        3.0
38    359965           3                                kr-vs-kp  classification       3196.0        37.0        2.0
39    359966       40978                 Internet-Advertisements  classification       3279.0      1559.0        2.0
40    359967        4134                             Bioresponse  classification       3751.0      1777.0        2.0
41    359968       40701                                   churn  classification       5000.0        21.0        2.0
42    359969        1475             first-order-theorem-proving  classification       6118.0        52.0        6.0
43    359970        4538       GesturePhaseSegmentationProcessed  classification       9873.0        33.0        5.0
44    359971        4534                        PhishingWebsites  classification      11055.0        31.0        2.0
45    359972       41146                                 sylvine  classification       5124.0        21.0        2.0
46    359973       41142                               christine  classification       5418.0      1637.0        2.0
47    359974       40498                      wine-quality-white  classification       4898.0        12.0        7.0
48    359975       40900                               Satellite  classification       5100.0        37.0        2.0
49    359976       40996                           Fashion-MNIST  classification      70000.0       785.0       10.0
50    359977       40668                               connect-4  classification      67557.0        43.0        3.0
51    359979        4135                  Amazon_employee_access  classification      32769.0        10.0        2.0
52    359980        1486                                   nomao  classification      34465.0       119.0        2.0
53    359981       41027  jungle_chess_2pcs_raw_endgame_complete  classification      44819.0         7.0        3.0
54    359982        1461                          bank-marketing  classification      45211.0        17.0        2.0
55    359983        1590                                   adult  classification      48842.0        15.0        2.0
56    359984       41169                                  helena  classification      65196.0        28.0      100.0
57    359985       41166                                 volkert  classification      58310.0       181.0       10.0
58    359986       41165                                  robert  classification      10000.0      7201.0       10.0
59    359987       40685                                 shuttle  classification      58000.0        10.0        7.0
60    359988       41159                               guillermo  classification      20000.0      4297.0        2.0
61    359989       41161                                riccardo  classification      20000.0      4297.0        2.0
62    359990       41150                               MiniBooNE  classification     130064.0        51.0        2.0
63    359991       41162                                    kick  classification      72983.0        33.0        2.0
64    359992       42733                  Click_prediction_small  classification      39948.0        12.0        2.0
65    359993       42734                            okcupid-stem  classification      50789.0        20.0        3.0
66    359994       42732                     sf-police-incidents  classification    2215023.0         9.0        2.0
67    360112       42746                                KDDCup99  classification    4898431.0        42.0       23.0
68    360113       42742                            porto-seguro  classification     595212.0        58.0        2.0
69    360114       42769                                   Higgs  classification    1000000.0        29.0        2.0
70    360975       43072                      KDDCup09-Upselling  classification      50000.0     14892.0        2.0
71    167210       41021                               Moneyball      regression       1232.0        15.0        0.0
72    233211       42225                                diamonds      regression      53940.0        10.0        0.0
73    233212       42571                Allstate_Claims_Severity      regression     188318.0       131.0        0.0
74    233213        4549               Buzzinsocialmedia_Twitter      regression     583250.0        78.0        0.0
75    233214       42572             Santander_transaction_value      regression       4459.0      4992.0        0.0
76    233215       42570     Mercedes_Benz_Greener_Manufacturing      regression       4209.0       377.0        0.0
77    317614       42705                                 Yolanda      regression     400000.0       101.0        0.0
78    359929       42728                   Airlines_DepDelay_10M      regression   10000000.0        10.0        0.0
79    359930         550                                   quake      regression       2178.0         4.0        0.0
80    359931         546                                 sensory      regression        576.0        12.0        0.0
81    359932         541                                  socmob      regression       1156.0         6.0        0.0
82    359933         507                                space_ga      regression       3107.0         7.0        0.0
83    359934         505                                 tecator      regression        240.0       125.0        0.0
84    359935         287                            wine_quality      regression       6497.0        12.0        0.0
85    359936         216                               elevators      regression      16599.0        19.0        0.0
86    359937       41540                            black_friday      regression     166821.0        10.0        0.0
87    359938       42688                        Brazilian_houses      regression      10692.0        13.0        0.0
88    359939         422                                topo_2_1      regression       8885.0       267.0        0.0
89    359940         416                               yprop_4_1      regression       8885.0       252.0        0.0
90    359941       42724                    OnlineNewsPopularity      regression      39644.0        60.0        0.0
91    359942       42727                                colleges      regression       7063.0        45.0        0.0
92    359943       42729                 nyc-taxi-green-dec-2016      regression     581835.0        19.0        0.0
93    359944       42726                                 abalone      regression       4177.0         9.0        0.0
94    359945       42730                                us_crime      regression       1994.0       127.0        0.0
95    359946         201                                     pol      regression      15000.0        49.0        0.0
96    359948       41980           SAT11-HAND-runtime-regression      regression       4440.0       117.0        0.0
97    359949       42731                             house_sales      regression      21613.0        22.0        0.0
98    359950         531                                  boston      regression        506.0        14.0        0.0
99    359951       42563                    house_prices_nominal      regression       1460.0        80.0        0.0
100   359952         574                               house_16H      regression      22784.0        17.0        0.0
101   360932        3050                             QSAR-TID-11      regression       5742.0      1026.0        0.0
102   360933        3277                          QSAR-TID-10980      regression       5766.0      1026.0        0.0
103   360945       43071                     MIP-2016-regression      regression       1090.0       145.0        0.0

---
## 重要说明 (2024-07-17)

### ✅ 可用的 OpenML API
OpenML Python API 可以正常工作，可获取：
- AMLB 任务定义和数据集信息
- 社区提交的算法评估结果（非 AMLB 团队专属结果）

### ❌ 不可用：MinIO 存储桶
openml1.win.tue.nl/automlbenchmark2023 受 TU/e 的 FortiWeb WAF 保护，
外部直接访问被拦截。AMLB 9大框架的完整运行结果存储于此。

### 获取完整 AMLB 结果的途径
1. 联系作者（Pieter Gijsbers / TU/e）申请访问
2. 使用 VPN 接入 TU/e 内部网络
3. 自行运行 AMLB Benchmark（在本地环境复现）
