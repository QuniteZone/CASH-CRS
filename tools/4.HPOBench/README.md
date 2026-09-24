# HPOBench Tabular Data 提取器

该工具用于从 HPOBench Tabular Benchmarks 中提取预计算的 CASH（联合算法选择与超参数优化）记录。提取的数据将以 JSON 格式输出，兼容其他 CASH 知识库工具。

## 前置要求

1. Python 3.6+
2. HPOBench 依赖库:
   ```bash
   pip install ConfigSpace pandas openml scikit-learn pyarrow
   ```

## 使用方法

使用以下参数运行脚本 `extract_cash_runs.py`:

```bash
python extract_cash_runs.py \
    --hpobench_dir "path/to/HPOBench" \
    --out_file "output.json" \
    --data_dir "path/to/data_dir" \
    --models lr svm rf xgb nn \
    --download
```

### 参数说明:

- `--hpobench_dir`: HPOBench 仓库的根目录路径（包含 `hpobench` 包）。
- `--out_file`: 输出 JSON 文件的路径。
- `--data_dir`: (可选) HPOBench 存储数据的目录。如果未指定，默认为 `~/.hpobench/TabularData` 或类似路径。
- `--models`: 要提取的模型列表 (默认: `rf xgb lr svm nn`)。
- `--task_ids`: (可选) 指定要提取的任务ID。如果未提供，将扫描数据目录中可用的任务。
- `--splits`: 提取分数的划分集 (默认: `val test`)。
- `--max_rows`: (可选) 每个任务提取的最大行数（主要用于测试）。
- `--seed`: 随机种子 (默认: 1)。
- `--download`: 标志位，如果数据缺失则尝试自动下载。

## 数据下载

如果指定了 `--download`，脚本会尝试自动下载数据。但是，如果您处于代理环境或遇到连接问题，可能需要手动下载数据。

### 手动下载链接:

- **线性回归 (LR)**: [https://ndownloader.figshare.com/files/30379038](https://ndownloader.figshare.com/files/30379038)
- **支持向量机 (SVM)**: [https://ndownloader.figshare.com/files/30379359](https://ndownloader.figshare.com/files/30379359)
- **随机森林 (RF)**: [https://ndownloader.figshare.com/files/30469089](https://ndownloader.figshare.com/files/30469089)
- **XGBoost**: [https://ndownloader.figshare.com/files/30469920](https://ndownloader.figshare.com/files/30469920)
- **神经网络 (NN)**: [https://ndownloader.figshare.com/files/30379005](https://ndownloader.figshare.com/files/30379005)

### 安装步骤:

1. 下载所需模型的 zip 文件。
2. 将其解压到您的 `data_dir` 下的 `TabularData/<model>/` 目录中。
   - 目录结构示例:
     ```
     data_dir/
       TabularData/
         lr/
           10101/
             lr_10101_data.parquet.gzip
             lr_10101_metadata.json
           ...
         rf/
           ...
     ```

## 输出格式

输出是一个包含记录的 JSON 数组:

```json
[
    {
        "algorithm": "lr",
        "configuration": {
            "alpha": 0.001,
            "l1_ratio": 0.5,
            ...
        },
        "performance_score": 0.854,
        "metric": "accuracy",
        "dataset_id": "10101"
    },
    ...
]
```

此格式旨在方便加载到 CASH 知识库或元学习系统中。
