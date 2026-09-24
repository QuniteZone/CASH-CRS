import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

class DatasetFormatter:
    def __init__(self, output_dir="data_temp"):
        """
        初始化 DatasetFormatter 类
        
        Args:
            output_dir (str): 转换后数据保存的根目录，默认为 "data_temp"
        """
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def process_data(self, X, y, task_type=None, test_size=0.2, val_size=0.2, random_state=42):
        """
        处理内存中的数据 (X, y) 并生成 folds 和 validation_folds

        Args:
            X (pd.DataFrame or np.array): 特征矩阵
            y (pd.Series or np.array): 标签向量
            task_type (int or None): 任务类型。1 表示分类，0 表示回归。
            test_size (float): 测试集比例
            val_size (float): 验证集比例
            random_state (int): 随机种子

        Returns:
            X, y, folds, validation_folds
        """
        # 确保 X 是 DataFrame, y 是 Series (方便处理)
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if not isinstance(y, pd.Series):
            y = pd.Series(y)

        # 确保标签是数值型编码 (Dataset2Vec 通常需要数值标签)
        # 根据 task_type 处理
        if task_type == 0:  # 回归任务
            # print(f"  - 任务类型: 回归 (将执行标签离散化)")
            # 使用 qcut 进行分箱，默认 10 个箱
            n_bins = 10
            # 如果样本量过少，减少箱数
            if len(y) < n_bins:
                n_bins = max(2, len(y) // 2)
            
            try:
                # 尝试等频分箱
                y = pd.qcut(y, q=n_bins, labels=False, duplicates='drop')
            except Exception as e:
                print(f"  - qcut 分箱失败，尝试 cut 等宽分箱: {e}")
                # 回退到等宽分箱
                y = pd.cut(y, bins=n_bins, labels=False)
            y = pd.Series(y)
            
        elif task_type == 1 or (task_type is None): # 分类任务或默认
            if y.dtype == 'object' or isinstance(y.iloc[0], str):
                y = pd.factorize(y)[0]
                y = pd.Series(y)

        # 获取样本总数
        n_samples = len(X)
        
        # 创建 folds 和 validation_folds
        # 初始化所有为 0 (训练集)
        folds = np.zeros(n_samples, dtype=int)
        validation_folds = np.zeros(n_samples, dtype=int)

        # 划分索引
        indices = np.arange(n_samples)
        
        # 1. 划分出测试集 (folds = 1)
        if n_samples >= 5: # 只有样本数足够才划分
            train_val_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=random_state)
            folds[test_idx] = 1
            
            # 2. 从剩余的训练集中划分出验证集 (validation_folds = 1)
            if val_size > 0:
                train_idx, val_idx = train_test_split(train_val_idx, test_size=val_size / (1 - test_size), random_state=random_state)
                validation_folds[val_idx] = 1
        else:
             # 样本太少，全部作为训练集
             pass
             
        return X, y, folds, validation_folds

    def process_dataset(self, dataset_path, target_column=-1, sep=',', header=0, test_size=0.2, val_size=0.2, random_state=42, task_type=None):
        """
        读取并处理单个数据集
        """
        dataset_name = os.path.splitext(os.path.basename(dataset_path))[0]
        
        try:
            # 读取数据集
            df = pd.read_csv(dataset_path, sep=sep, header=header)
            
            # 处理标签列
            if isinstance(target_column, int):
                target_col_name = df.columns[target_column]
            else:
                target_col_name = target_column

            # 分离特征和标签
            y = df[target_col_name]
            X = df.drop(columns=[target_col_name])
            
            # 调用通用处理逻辑
            return self.process_data(X, y, task_type, test_size, val_size, random_state)

        except Exception as e:
            print(f"读取数据集 {dataset_name} 时出错: {str(e)}")
            return None, None, None, None

    def datasets_save(self, X, y, folds, validation_folds, dataset_name):
        """
        保存数据集到指定目录
        """
        dataset_output_dir = os.path.join(self.output_dir, "data", dataset_name)
        if not os.path.exists(dataset_output_dir):
            os.makedirs(dataset_output_dir)

        # 保存文件
        # 1. MyData_py.dat : 特征矩阵 (X)
        X.to_csv(os.path.join(dataset_output_dir, f"{dataset_name}_py.dat"), 
                 header=False, index=False, sep=',')
        
        # 2. labels_py.dat : 标签向量 (y)
        y.to_csv(os.path.join(dataset_output_dir, "labels_py.dat"), 
                 header=False, index=False, sep=',')
        
        # 3. folds_py.dat : 划分指示文件
        pd.DataFrame(folds).to_csv(os.path.join(dataset_output_dir, "folds_py.dat"), 
                                   header=False, index=False, sep=',')
        
        # 4. validation_folds_py.dat : 验证集指示文件
        pd.DataFrame(validation_folds).to_csv(os.path.join(dataset_output_dir, "validation_folds_py.dat"), 
                                              header=False, index=False, sep=',')
        
        print(f"成功转换数据集: {dataset_name}")
        print(f"  - 输出目录: {dataset_output_dir}")


    def process_directory(self, input_dir, target_column=-1, sep=',', header=0, test_size=0.2, val_size=0.2, random_state=42, task_type=None):
        """
        自动遍历目录下的所有数据集并进行转换
        
        Args:
            input_dir (str): 包含数据集的输入目录
            target_column (str or int): 标签列的名称或索引
            sep (str): 分隔符
            header (int or None): 标题行索引
            test_size (float): 测试集比例
            val_size (float): 验证集比例
            random_state (int): 随机种子
            task_type (int or None): 任务类型 (1=分类, 0=回归)
        """
        if not os.path.exists(input_dir):
            print(f"输入目录不存在: {input_dir}")
            return

        print(f"开始遍历目录: {input_dir}")
        
        supported_extensions = ['.csv', '.txt', '.data']
        count = 0
        
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                file_ext = os.path.splitext(file)[1].lower()
                if file_ext in supported_extensions:
                    file_path = os.path.join(root, file)
                    dataset_name = os.path.splitext(file)[0]
                    print(f"\n正在处理: {file_path}")
                    
                    # 1. 处理数据
                    X, y, folds, validation_folds = self.process_dataset(
                        file_path, target_column, sep, header, test_size, val_size, random_state, task_type
                    )
                    
                    if X is not None:
                        # 2. 保存数据集
                        self.datasets_save(X, y, folds, validation_folds, dataset_name)
                        count += 1
        
        print(f"\n处理完成! 共处理 {count} 个数据集。")
        
        # 生成元数据配置
        self.generate_metadata_config(input_dir, supported_extensions)

    def generate_metadata_config(self, input_dir, supported_extensions=['.csv']):
        """
        生成元数据配置文件
        1. 在 meta 目录下为每个数据集生成伪造的元数据文件 ({dataset}.txt)
        2. 更新 searchspace-a-splits.csv，将所有新数据集加入到测试集划分中
        """
        meta_dir = os.path.join(self.output_dir, "meta")
        if not os.path.exists(meta_dir):
            os.makedirs(meta_dir)
            
        # 伪造的元数据内容 (参考 iris.txt 的格式)
        # 11 列数据，最后一列通常是性能指标，前 10 列是超参数配置
        # 这里生成 10 行伪数据
        fake_metadata = np.random.rand(10, 11)
        
        # 收集所有数据集名称
        dataset_names = []
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                if os.path.splitext(file)[1].lower() in supported_extensions:
                    dataset_name = os.path.splitext(file)[0]
                    dataset_names.append(dataset_name)
                    
                    # 1. 生成伪造的元数据文件
                    np.savetxt(os.path.join(meta_dir, f"{dataset_name}.txt"), fake_metadata, delimiter=",", fmt="%.4f")
        
        print(f"\n已在 {meta_dir} 生成 {len(dataset_names)} 个元数据文件。")
        
        # 2. 生成 splits.csv
        # 创建一个空的 DataFrame，列名参考原始 splits.csv
        # 假设我们使用 split-0 作为默认划分
        columns = ['train-0', 'test-0', 'valid-0', 
                   'train-1', 'test-1', 'valid-1',
                   'train-2', 'test-2', 'valid-2',
                   'train-3', 'test-3', 'valid-3',
                   'train-4', 'test-4', 'valid-4']
        
        # 为了演示，我们将所有新数据集放入 'test-0' 列，其他列留空或填入占位符
        # 实际使用中，您可能需要根据具体需求分配训练/测试集
        
        # 创建一个足够长的 DataFrame
        n_rows = len(dataset_names)
        splits_df = pd.DataFrame(index=range(n_rows), columns=columns)

        # 将所有数据集填入 test-0 (用于提取元特征)
        # 注意：如果用于训练提取器，应该填入 train-0
        # 根据用户之前的描述 "用来训练特征提取器，并用来提取这些数据集的元特征"
        # 我们可以将数据集同时放入 train-0 (用于训练) 和 test-0 (用于提取)
        # 或者简单的全部放入 train-0，因为训练集也会被提取特征
        
        # 这里我们将数据集均匀填入 train-0 (作为训练集)
        splits_df['train-0'] = dataset_names

        # 另外，为了防止 test-0 为空导致的问题，我们也可以复制一份到 test-0
        # 但通常 dataset2vec 的逻辑是 train 用于训练，test 用于评估
        # 如果目的是提取特征，放在 train 或 test 都可以，取决于具体的提取脚本如何读取
        splits_df['test-0'] = dataset_names

        splits_csv_path = os.path.join(meta_dir, "searchspace-a-splits.csv")
        splits_df.to_csv(splits_csv_path)
        print(f"已生成元数据集划分文件: {splits_csv_path}")
        print("注意: 请将该文件内容合并到项目原始的 splits.csv 中，或者直接替换使用(如果仅针对这批数据)。")

if __name__ == "__main__":
    # 配置
    input_datasets_dir = "/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/DATA/datasets"
    output_temp_dir = "data_temp"
    
    # 初始化并运行
    formatter = DatasetFormatter()
    formatter.process_directory(input_datasets_dir)
