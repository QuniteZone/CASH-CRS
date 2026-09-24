import openml
import pandas as pd


def download_dataset_by_name(name):
    """
    根据数据集名称，从OpenML下载数据集。

    参数:
    name (str): 数据集名称

    返回:
    openml.datasets.OpenMLDataset对象，包含数据集及相关信息
    """
    # 搜索数据集，返回满足条件的数据集列表（OpenML中可能有重名的）
    datasets = openml.datasets.list_datasets(output_format='dataframe')
    # 在数据集中匹配名称（不区分大小写）
    matched = datasets[datasets['name'].str.lower() == name.lower()]

    if matched.empty:
        raise ValueError(f"没有找到名称为 '{name}' 的数据集")

    # 选择第一个匹配的数据集ID
    dataset_id = int(matched.iloc[0]['did'])

    print(f"找到数据集 '{name}'，ID: {dataset_id}，开始下载...")

    # 下载数据集
    dataset = openml.datasets.get_dataset(dataset_id)


    print(dataset)

    # task = openml.tasks.get_task(dataset_id)
    # target = task.target_name  ## 要预测的变量
    # print(f"数据集 '{name}' 载入完成，样本数: {dataset.num_instances}, 特征数: {dataset.num_features}, 目标变量: {target}")

    return dataset


# 举例使用
if __name__ == "__main__":
    dataset_name = "run_or_walk_information"
    dataset = download_dataset_by_name(dataset_name)
    
    # 载入数据部分，明确指定返回dataframe格式
    X, y, _, _ = dataset.get_data(
        target=dataset.default_target_attribute,
        dataset_format='dataframe'
    )

    data = X.copy()
    data[dataset.default_target_attribute] = y
        
    print("\n合并后的数据 data (前5行):")
    print(data.head())
    print(f"\n数据集 '{dataset_name}' 载入完成，样本数: {data.shape[0]}, 特征数: {data.shape[1]}")
#