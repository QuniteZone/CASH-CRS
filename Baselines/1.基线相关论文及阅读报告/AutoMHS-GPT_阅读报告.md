# AutoMHS-GPT: Automated Model and Hyperparameter Selection with Generative Pre-Trained Model 论文阅读报告

## 基本信息

- **题目**：AutoMHS-GPT: Automated Model and Hyperparameter Selection with Generative Pre-Trained Model
- **简称**：AutoMHS-GPT
- **作者**：Lucas Airam Castro de Souza, Matteo Sammarco, Nadjib Achir, Miguel Elias Mitre Campista, Luís Henrique Maciel Kosmalski Costa
- **单位**：Universidade Federal do Rio de Janeiro (UFRJ, 巴西)、INRIA（法国）、Stellantis（汽车制造商）
- **会议**：IEEE CloudNet 2024（IEEE International Conference on Cloud Networking）
- **DOI**：hal-04739249（HAL 预印本）
- **源代码**：**未公开**。论文中未提供 GitHub 仓库链接，也未提及代码开源计划。

---

## 一、论文核心思想

AutoMHS-GPT 提出了一种**利用生成式 AI（ChatGPT）替代传统 AutoML 搜索过程**的 CASH 解决方法。其核心思路极其简洁：不再使用贝叶斯优化、随机搜索等传统的 HPO 技术，而是直接将问题描述输入 ChatGPT，由大语言模型直接返回"最适合该任务的模型及其超参数"，然后立即用这些超参数训练模型。

### 与传统 AutoML 的本质区别

| 维度 | 传统 AutoML（如 Auto-Sklearn, AutoKeras） | AutoMHS-GPT |
|------|-----------------------------------------|-------------|
| **搜索方式** | 在搜索空间中迭代采样 → 评估 → 反馈 | **一步到位**：LLM 直接生成推荐结果 |
| **时间成本** | 数小时到数天（需要训练大量候选模型） | **~30 分钟**（仅需训练最终模型） |
| **知识来源** | 在线搜索中获得的评估反馈 | GPT 的**预训练知识**（论文、文档、代码中的先验知识） |
| **搜索保证** | 有理论保证（如 BO 的 regret bound） | **无保证**，依赖 GPT 的知识覆盖范围 |
| **适应性** | 更换问题后需重新搜索 | 只需修改 prompt，零成本切换 |

---

## 二、主要方法

### 1. 系统架构

AutoMHS-GPT 包含三个核心服务：

```
用户请求（自然语言描述问题）
        ↓
(1) 智能服务（Intelligence Service）
   └─ 调用 ChatGPT API，传入 prompt
   └─ ChatGPT 返回 "模型名 + 超参数"
        ↓
(2) 模型训练服务（ML Model Training Service）
   └─ 将 GPT 返回的文本转为代码
   └─ 使用 scikit-learn 训练模型
        ↓
(3) 车辆安全服务（Vehicle Safety Service）
   └─ 将训练好的模型部署到车辆进行威胁检测
```

### 2. Prompt 设计

论文使用的 prompt 示例（英译中）：
> "我有一个分类问题，使用的是 VeReMi 数据集，我想知道哪个模型及其超参数最适合这个任务。数据集是表格数据，我只想得到一个模型和它的超参数。"

ChatGPT 返回的推荐结果：
- **模型**：Random Forest（随机森林）
- **超参数**：n_estimators=150, min_samples_split=2, min_samples_leaf=1
- 其余超参数使用 scikit-learn 默认值

### 3. 与传统 AutoML 对比实验设置

| 框架 | 配置参数 |
|------|---------|
| **AutoMHS-GPT** | ChatGPT API，单次查询 |
| **AutoKeras** | StructuredDataClassifier，30 次尝试，每模型 100 epochs |
| **Auto-Sklearn** | AutoSklearnClassifier，总搜索时间 1725 分钟（~29 小时），单次超时 573 分钟 |

### 4. 数据集

**VeReMi（Vehicular Reference Misbehavior Dataset）**：车联网异常行为数据集
- V1：6 类（5 种攻击 + 正常）
- Extension 版本：20 类（19 种攻击 + 正常）
- 攻击类型包括：位置伪造、速度伪造、DoS、Sybil、数据重放、延迟消息等
- 数据为表格数据（tabular data），类别不平衡（正常类占多数）

---

## 三、实验结果

### 分类性能（VeReMi V1，6 类）

| 指标 | AutoMHS-GPT | Auto-Sklearn | AutoKeras |
|------|:-----------:|:-----------:|:---------:|
| **Accuracy** | **最高** | 低 0.62% | 低 11.48% |
| **Precision** | **99.99%** | 99.76% | 77.73% |
| **Recall** | **99.94%** | 97.97% | 71% |
| **F1-Score** | **最高** | 接近 | 低 |

### 分类性能（VeReMi Extension，20 类）

| 指标 | AutoMHS-GPT | Auto-Sklearn | AutoKeras |
|------|:-----------:|:-----------:|:---------:|
| **Accuracy** | **最高** | 低 1.35% | 低 3.99% |
| **Precision** | **90.74%** | 89.65% | 79.44% |
| **Recall** | **最高** | 次高 | 最低 |
| **F1-Score** | **最高** | 次高 | 最低 |

### 执行时间对比

| 框架 | 执行时间 | 相对比例 |
|------|---------|:-------:|
| **AutoMHS-GPT** | **~30 分钟** | **1×** |
| Auto-Sklearn | ~29 小时 | ~58× |
| AutoKeras | ~3 天 | ~144× |

### 关键结论

1. AutoMHS-GPT 在所有分类指标上均优于或接近 Auto-Sklearn，**显著优于** AutoKeras
2. 执行时间仅为传统 AutoML 框架的 **1/58 到 1/144**
3. Auto-Sklearn 性能最接近 AutoMHS-GPT，但需要 **41 倍以上的时间**

---

## 四、优缺点分析

### 优点

1. **极致的效率**：将 CASH 问题的时间成本从天级别压缩到分钟级别，在车联网等延迟敏感场景中价值显著
2. **方法极其简洁**：无需实现复杂的搜索算法（BO、进化算法等），只需调用 GPT API
3. **零成本迁移**：更换数据集或任务时只需修改 prompt，无需重新搜索
4. **验证了一个重要假设**：LLM 的预训练知识确实包含了"什么模型适合什么任务"的先验知识——这对 CASH 问题的研究路径有启发意义

### 缺点

1. **方法过于简陋**：本质上只是用 ChatGPT 做了一次"模型咨询"，没有任何搜索或迭代优化过程
2. **无理论保证**：不提供任何性能 guarantee，完全依赖 GPT 的知识。若 GPT 不了解某个新型数据集或领域，推荐质量无法保证
3. **领域局限**：仅在车联网入侵检测场景的 VeReMi 数据集上测试，泛化性未验证
4. **模型选择单一**：GPT 始终推荐 Random Forest，可能只是因为 RF 是表格数据的"默认安全选项"，未必是最优选择
5. **ChatGPT 依赖**：依赖外部 API，存在数据隐私风险（车载数据上传到 OpenAI），且 API 调用有成本
6. **对比基线弱**：AutoKeras 配置不合理（30 次尝试太少），且只对比了 2 个 AutoML 框架，未对比 SMAC、TPE、Hyperopt 等经典 HPO 方法
7. **实验规模小**：只有一个数据集（VeReMi 的两个版本），分类类别也只有 6 和 20 类，说服力有限

---

## 五、与同组 CASH 论文的对比

| 维度 | Auto-Model (ICDE'20) | Auto-TSF (ICDE'25) | AutoCTR (ICDE'25) | **AutoMHS-GPT (CloudNet'24)** |
|------|:---:|:---:|:---:|:---:|
| **知识来源** | 论文实验数据 | 代理模型测试 | 元信息三元组 | **GPT 预训练知识** |
| **搜索策略** | SNA + BO/GA | RF 元学习器 + APHPO | MetaPredictor + 交替优化 | **单次 GPT 查询** |
| **搜索效率** | 分钟级 | 分钟级 | 小时级 | **~30 分钟（最快）** |
| **领域范围** | 通用分类 | 时间序列预测 | CTR 预测 | **车联网入侵检测** |
| **方法复杂度** | 高 | 高 | 高 | **极低** |
| **可复现性** | ❌ 无源码 | ❌ 无源码 | ✅ 有源码 | ❌ 无源码 |
| **理论深度** | 中 | 高 | 高 | **低** |

### 对 CASH 研究方法的启示

AutoMHS-GPT 代表了一种**完全不同的 CASH 解决范式**——用 LLM 的先验知识替代传统的搜索优化。虽然方法在理论上不够严谨，但它指出了一个重要趋势：**大语言模型可以作为 CASH 问题的"快捷方式"**，在传统方法需要数天搜索的场景下，LLM 可以在几秒内给出一个"还不错"的方案。

这与你正在研究的 CRS（配置推荐系统）有潜在的结合点：
- CRS 可以考虑引入 LLM 作为**冷启动推荐器**：当 KB 中缺乏历史记录时，用 LLM 的通用知识做初始推荐
- 但 LLM 推荐不能替代精确的检索/排序算法——AutoMHS-GPT 的方法可以作为**初始化**或**启发式**，而非最终解决方案

---

## 六、复现性分析

| 维度 | 评估 |
|------|------|
| **源代码** | **未公开**。论文未提供代码链接，无开源仓库 |
| **硬件需求** | **低**。仅需 CPU 即可完成实验（scikit-learn 模型），GPT API 调用在云端完成 |
| **环境依赖** | Python + scikit-learn + ChatGPT API（需 OpenAI 账号和 API Key）|
| **数据依赖** | VeReMi 数据集公开可用（需从官方源下载） |
| **复现难度** | ⭐⭐ **低-中**。方法简单，但依赖 ChatGPT API，且 prompt 的细节（temperature、system message 等）未完全公开，可能导致结果波动 |
| **可行复现路径** | 1. 申请 OpenAI API Key → 2. 下载 VeReMi 数据集 → 3. 设计 prompt 调用 GPT → 4. 用 scikit-learn 训练 RF 模型 → 5. 对比 Auto-Sklearn / AutoKeras |
| **预计耗时** | 1-2 天（主要为数据下载和 API 调试） |

---

## 七、结论

AutoMHS-GPT 是一篇**思路新颖但方法简单**的短文。它的核心贡献不在于提出了新的搜索算法或理论框架，而是**验证了 LLM 可以直接用于自动化模型选择和超参数推荐**这一想法的可行性。在车联网入侵检测这一具体场景下，它用极低的时间成本取得了优于传统 AutoML 工具的效果。

但从 CASH 问题的研究角度来看，AutoMHS-GPT 的方法论价值有限：它没有解决 CASH 问题的核心挑战（如何在大型搜索空间中高效找到最优解），而是用 LLM 的先验知识绕过了搜索过程。这种方法在天真的应用场景（如表格数据的默认分类器通常是 RF 或 XGBoost）中表现尚可，但在需要精细调参或模型定制的复杂场景中难以保证效果。

对于你的 CASH/CRS 研究，AutoMHS-GPT 的主要启示是：**LLM 可以作为 CASH 的辅助工具（冷启动、启发式推荐），但不能替代系统化的搜索和优化方法**。
