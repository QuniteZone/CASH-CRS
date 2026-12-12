# KT-CASH（方案 B：规则表引导的知识迁移 CASH）

KT-CASH 在 CASH-CRS（方案 A）的检索队列之上加一个**在线配置优化闭环**：
检索队列负责“从哪个算法族、从哪个配置开始”，规则表与任务账本负责
“接下来往哪个方向调”，LLM 只在每轮的候选表上做**选择**，不生成配置。

```
第一阶段（与 CASH-CRS 相同）        第二阶段（每轮 4 条候选，共 10 轮）
┌───────────────────────────┐      ┌──────────────────────────────────┐
│ 多视图相似度检索             │      │ C1,C2  ADJUST/VERIFY  规则推进一档 │
│  → 推荐队列（50 条配置）     │ ───> │ C3     JUMP           换算法族     │
│  → 直接评估前 n_initial 条   │      │ C4     EXPLORE        随机/扰动   │
└───────────────────────────┘      │ LLM 在候选表上选 candidate_id      │
                                    │ 评估结果写回任务账本，更新效应 E    │
                                    └──────────────────────────────────┘
```

预算 50 = 10 条初始 + 10 轮 × 4 条。`n_rounds` 由
`ceil((max_iterations - n_initial) / n_candidates_per_round)` 自动计算，
预算一定跑满；LLM 不可用时用确定性贪心补位。

## 目录

```
Methods/KT-CASH/
└── run.py                     # 薄入口：run_method_cli("KT-CASH")

Methods/_shared/baselines/hpo/
├── KT-CASH.py                 # 运行期主体（KTCASH：ask/tell、预算切分、审计）
└── KT-CASH/
    ├── __init__.py            # 包标记；KT-CASH.py 通过显式路径重导出 _runtime
    ├── rules.py               # 规则表加载、当前桶判定、单步 ADJUST
    ├── ledger.py              # 任务账本：收缩效应、局部冲突、状态标签
    ├── policy.py              # 候选池、消融、LLM 选择校验与补齐
    └── llm.py                 # 单次 chat 调用 + JSON 解析（只做选择）
```

知识层（离线产物，纯统计，不调用 LLM）：

```
DATA/Knowledge/kt_cash/
├── intervals.yaml             # 23 个算法族的参数分桶定义
├── v1/rule_table.holdout.json # 冻结规则表（已排除基准数据集）
└── build/                     # 构建脚本与中间产物
```

## 运行

在项目根目录：

```bash
# 真实 LLM（付费）；密钥只从环境变量读取
set -a; source Config/.env.local; set +a
python Methods/KT-CASH/run.py --dataset ionosphere_59 --max-iterations 50

# 只验证通路：不调用 LLM，规则表照用，贪心选择
python Methods/KT-CASH/run.py --dataset ionosphere_59 --max-iterations 50 \
  --set second_stage.rule_policy=greedy

# 查看合并后的配置 / 可用检索档
python Methods/KT-CASH/run.py --print-config
python Methods/KT-CASH/run.py --list-profiles
```

命令行覆盖：

```bash
python Methods/KT-CASH/run.py --profile wide_recall
python Methods/KT-CASH/run.py --set second_stage.n_initial=20
python Methods/KT-CASH/run.py --set second_stage.ablation=no_knowledge
```

## 关键概念

**规则**（冻结表一行）：

```json
{
  "rule_id": "random_forest|max_depth|b2>b3",
  "family": "random_forest", "param": "max_depth",
  "from_bucket": "b2", "to_bucket": "b3",
  "effect_z": 0.42,          // 跨数据集效应中位数（z 标准化）
  "status": "confirmed",     // confirmed | tentative | conflicted | no_rule
  "support_datasets": 37, "sign_consistency": 0.81
}
```

条件规则在 `rule_id` 后加 `@dim:label`（如 `@nr_inst:mid`），只对元特征
落在相应分位区间的任务生效。

**账本效应**（运行期收缩）：

```
E = n0/(n0+n) · effect_z + n/(n0+n) · mean_local_delta
```

局部证据与先验方向相反两次 → `locally_conflicted`，`E *= conflict_penalty`，
候选降级为 VERIFY（仍然花预算验证，但不作为 ADJUST 主推）。
`E <= min_rule_effect` 的规则不产生动作——方向不明时宁可不动。

**动作**：

| 动作 | 来源 | 说明 |
|------|------|------|
| ADJUST | 规则表 + 账本 | 当前配置在某参数上推进/回退一个区间 |
| VERIFY | 同上（tentative/conflicted） | 证据不足时的验证性推进 |
| JUMP | 推荐队列 | 换到尚未评估的算法族配置 |
| EXPLORE | 随机/扰动 | 保证不偏离随机搜索的可比基线 |

**消融**（`second_stage.ablation`）：

| 值 | 含义 |
|----|------|
| `none` | 完整方案 |
| `no_knowledge` | 不用规则表、不调用 LLM，4 条全部随机/队列 |
| `no_llm` | 规则表照用，贪心代替 LLM 选择 |
| `shuffle_rules` | 结构不变，随机置换 `effect_z`（检验方向信息本身） |
| `family_only` | 只保留 JUMP + EXPLORE，不做参数级 ADJUST |

## 审计

运行结束后的 `recommendation.json` / effective-config 快照包含
`second_stage` 块：

- `budget`、`n_initial`、`n_candidates_per_round`、`n_rounds`、各动作配额
- `rule_summary`：规则总数、族数、状态分布、条件层
- `progress`：已服务/已评估/唯一配置数
- `action_counts`、`family_attempts`
- `llm_calls`、`llm_failures`、每轮 `mode`（`llm` / `greedy` / `llm_fallback`）
- `ledger`：每条规则的观测数、局部均值、冲突标记

`api_key_set` 只记录布尔值，不记录密钥。

## 实现口径与已知边界

已冻结的实现参数见 `Config/methods/kt_cash.yaml` 的 `second_stage`：
`n_initial=10`、每轮 4 条（2 规则 + 1 跳转 + 1 探索）、`n0=3.0`、
`min_local_obs=3`、`conflict_penalty=0.35`、`min_rule_effect=0.05`。
规则表 v1：652 条（`confirmed=51` / `tentative=16` / `no_rule=547` /
条件规则 38），23 个族、330 个数据集，其中 15/23 个族有方向规则。

当前实现的已知边界（不影响正确性，但影响方法效果）：

- 初始 10 条按推荐队列顺序取，未做覆盖度选点（同族≤2、至少 2 族）；
- 规则只在当前参数值落在 `from_bucket` 时触发，先导实测中规则动作只占
  第二阶段名额的 5%–12.5%，JUMP 占 45%–58%；
- `VERIFY` 是可评估的推进候选，不是"只取回证据"；
- 分类与回归使用相同配额，未按验证—测试相关性差异化；
- LLM 解析失败不重试：`require_llm=true` 直接报错，否则当轮贪心补位；
- 提示词只有 `task` / `budget` / `history` / `candidates` 四块，不含检索来源
  （`queue_index`、来源数据集、`s_config_quality`）、族内参数覆盖区间与
  "未测方向"归纳；`save_prompt: true` 需同时配置 `second_stage.prompt_dir`
  才会落盘。

## 测试

```bash
pytest Methods/_tests/test_kt_cash_rules.py \
       Methods/_tests/test_kt_cash_ledger.py \
       Methods/_tests/test_kt_cash_policy.py \
       Methods/_tests/test_kt_cash_contract.py -q
```

契约测试用 `StubKTCASH` 跳过检索、注入固定队列，第二阶段仍使用真实规则表
与真实搜索空间，因此不依赖知识库索引或网络。
