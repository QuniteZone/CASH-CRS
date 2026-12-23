# Benchmark

固定 30 个数据集（14 分类 / 16 回归），全部位于 CASH 知识库之外，覆盖多领域、多规模与多特征维度。
选择规则与数据来源记录见 `文档资料/2026-12-12 benchmark_v3_30数据集选择说明.md`。

所有基线与消融实验统一使用 `Config/datasets.yaml` 中的 30 数据集目录；本目录下的
`dataset_index.csv` / `dataset_index.json` 记录各数据集路径、任务类型与元信息。
