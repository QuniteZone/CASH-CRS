# KTG-CASH

知识地形引导的生成式 CASH（方案 A）。第一阶段与 CASH-CRS 相同：按多视图
相似度检索知识库，推荐队列提供初始 `n_initial=10` 条配置。第二阶段把离线
历史压成**地形块**，由 LLM 生成完整候选、确定性代码实例化与校验，真实评估
结果只更新本次运行的任务层。

## 与 KT-CASH 的区别

| | KT-CASH（方案 B） | KTG-CASH（方案 A） |
|---|---|---|
| 知识表示 | 单参数规则表 + 任务账本 | 地形块 (V/E/Q/D)：节点、邻域边、质量、参数依赖 |
| LLM 角色 | 在候选表里选 `candidate_id` | 生成完整候选（模式 + 底座节点 + 编辑） |
| 跨族 | 规则表给出的族级跳转 | 预指定族 + 该族入口节点 |
| 稀疏处理 | 无 | 稀疏主块与同族近邻合成复合块 |
| 在线更新 | 规则效应收缩 | 节点得分收缩（λ=3），符号回退 |

两者预算语义相同：`max_iterations` 是**评估次数**，失败试次计入预算，队列
耗尽也不会提前停止。

## 预算

```
50 = 10 初始 + 10 轮 × 4
第 1 轮：3 同族 + 0 跨族 + 1 探索
第 2 轮起：2 同族 + 1 跨族 + 1 探索
分类任务：把 1 条同族换成同族粗粒度移动（至少改 2 个活跃参数）
```

## 地形块

* **节点 V**：每个活跃参数（族内记录覆盖最高的 3–4 个）落一个区间组合；
  节点记录数、块内平均 z、代表配置、百分位。
* **边 E**：相邻节点（只差一个参数一档），双向，`Δz = z̄(src) − z̄(dst)`；
  端点记录数 ≥3 且控制变量平衡（SMD ≤ 0.2）才算可用边。
* **质量 Q**：块内记录数 ≥3 的最佳节点及其百分位。
* **依赖 D**：两个参数效果不独立（分层非可加性），只在族级聚合。

稀疏块（记录 <200、可用边 <3 或可估参数 <2）在运行期与同族、相似度最近的
3 个来源合成**复合块**：节点按组合对齐、记录数加权平均 z，边按可用计数
加权。

## 数据

地形库由 `DATA/Knowledge/ktg_cash/build/build_blocks.py` 离线构建：

```bash
cd DATA/Knowledge/ktg_cash/build
python build_blocks.py            # 全量 + holdout 变体
python validate_blocks.py         # 结构断言
```

运行期默认读取 holdout 变体（构建时排除 35 个基准数据集）：

```
DATA/Knowledge/ktg_cash/v1/blocks.holdout.db
DATA/Knowledge/ktg_cash/v1/family_prior.json
DATA/Knowledge/ktg_cash/v1/family_dependence.json
DATA/Knowledge/ktg_cash/families.yaml
DATA/Knowledge/ktg_cash/intervals.yaml
```

## 运行

```bash
set -a; source Config/.env.local; set +a
cd Methods
python KTG-CASH/run.py --dataset wine --max-iterations 50
```

LLM 只从环境变量读取密钥（`DEEPSEEK_API_KEY` / `KTG_CASH_API_KEY` /
`OPENAI_API_KEY`）。`require_llm: true` 时缺 key 直接报错；`on_llm_failure`
控制轮次失败时中止还是退化为地形兜底。

## 审计

每次运行在结果目录写出 `*.recommendation.json`，第二阶段字段包括：

* `landscape`：库路径、构建 manifest、族数、先验/依赖行数；
* `initial_selection`：队列下标、族与来源；
* `activations`：每轮激活的块（单块/复合块、主来源、复合来源）；
* `rounds`：LLM 调用、校验错误、候选与编辑；
* `task_layer`：块内任务均值/方差、节点更新数（不写回地形库）；
* `trials`：每条候选的族、块、节点、成本与动作。
