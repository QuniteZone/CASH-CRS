import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder
from model import Model
from dataFormate import DatasetFormatter

# 设置随机种子
tf.random.set_seed(0)
np.random.seed(42)

class Dataset2VecExtractor:
    def __init__(self, checkpoint_dir, rootdir):
        """
        初始化 Dataset2Vec 提取器
        
        参数:
        checkpoint_dir: 模型检查点目录，包含 configuration.txt 和权重文件
        rootdir: 项目根目录
        """
        self.checkpoint_dir = checkpoint_dir
        self.rootdir = rootdir
        self.model = self._load_model()
        
    def _load_model(self):
        """加载模型配置和权重"""
        # 加载配置
        config_path = os.path.join(self.checkpoint_dir, "configuration.txt")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"未找到配置文件: {config_path}")
            
        with open(config_path, 'r') as f:
            self.config = json.load(f)
            
        # 强制 batch_size 为 1，以便进行单次推理 (1个 triplet)
        # 原始模型可能使用 batch_size > 1 进行训练，但权重是兼容的
        self.config['batch_size'] = self.config.get('inference_batch_size', 1)
            
        # 初始化模型
        # for_eval=True 防止创建新目录
        model_instance = Model(self.config, rootdir=self.rootdir, for_eval=True)
        
        # 加载权重
        # 尝试查找权重文件
        weights_path = os.path.join(self.checkpoint_dir, "iteration-2", "weights", "weights.weights.h5")
        if not os.path.exists(weights_path):
             # 尝试递归查找
             for root, dirs, files in os.walk(self.checkpoint_dir):
                 if "weights.weights.h5" in files:
                     weights_path = os.path.join(root, "weights.weights.h5")
                     break
        
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"在 {self.checkpoint_dir} 中未找到权重文件")
            
        # print(f"正在加载权重: {weights_path}")
        model_instance.model.load_weights(weights_path)
        return model_instance

    def _flatten(self, x, y):
        '''
        将特征和标签展平为模型输入格式 (feature_val, label)
        '''
        x_stack = []
        # y shape: (n_samples, n_classes) - one hot encoded
        for c in range(y.shape[1]):
            c_label = np.tile(y[:,c],reps=[x.shape[1]]).transpose().reshape(-1,1)
            x_stack.append(np.concatenate([x.transpose().reshape(-1,1),c_label],axis=-1))
        return np.vstack(x_stack)

    def _sample_batch(self, data, labels, ninstanc, nclasses, nfeature):
        """采样一个批次的数据"""
        # 如果尚未 One-Hot 编码，则进行编码
        ohc = OneHotEncoder(sparse_output=False)
        labels_reshaped = labels.reshape(-1, 1)
        labels_oh = ohc.fit_transform(labels_reshaped)
        
        # 采样索引
        n_samples = data.shape[0]
        n_feats = data.shape[1]
        n_cls = labels_oh.shape[1]
        
        idx_inst = np.random.choice(n_samples, size=min(ninstanc, n_samples), replace=False)
        idx_feat = np.random.choice(n_feats, size=min(nfeature, n_feats), replace=False)
        idx_cls = np.random.choice(n_cls, size=min(nclasses, n_cls), replace=False)
        
        # 选择数据
        sub_data = data[idx_inst][:, idx_feat]
        sub_labels = labels_oh[idx_inst][:, idx_cls]
        
        return sub_data, sub_labels

    def _create_triplet_input(self, X_train, y_train, X_valid, y_valid):
        """构造 Triplet 输入"""
        ninstanc = self.config['ninstanc']
        nclasses = self.config['nclasses']
        nfeature = self.config['nfeature']
        
        # Anchor (训练集)
        x_anc, y_anc = self._sample_batch(X_train, y_train, ninstanc, nclasses, nfeature)
        flat_anc = self._flatten(x_anc, y_anc)
        info_anc = (x_anc.shape + (y_anc.shape[1],)) # (n_inst, n_feat, n_cls)
        
        # Positive (验证集) - 如果验证集为空，回退到训练集
        if len(X_valid) > 0:
            x_pos, y_pos = self._sample_batch(X_valid, y_valid, ninstanc, nclasses, nfeature)
        else:
            x_pos, y_pos = self._sample_batch(X_train, y_train, ninstanc, nclasses, nfeature)
        flat_pos = self._flatten(x_pos, y_pos)
        info_pos = (x_pos.shape + (y_pos.shape[1],))

        # Negative (Dummy - 复用训练集)
        x_neg, y_neg = self._sample_batch(X_train, y_train, ninstanc, nclasses, nfeature)
        flat_neg = self._flatten(x_neg, y_neg)
        info_neg = (x_neg.shape + (y_neg.shape[1],))
        
        # 堆叠输入
        x_in = np.vstack([flat_anc, flat_pos, flat_neg])
        
        # 元信息
        ninstance = np.array([info_anc[0], info_pos[0], info_neg[0]]).reshape(-1, 1)
        nfeature_in = np.array([info_anc[1], info_pos[1], info_neg[1]]).reshape(-1, 1)
        nclasses_in = np.array([info_anc[2], info_pos[2], info_neg[2]]).reshape(-1, 1)
        
        return x_in, ninstance, nfeature_in, nclasses_in

    def extract(self, X, y, task_type):
        """
        提取元特征
        
        参数:
        X: 特征矩阵 (numpy array 或 pandas DataFrame)
        y: 标签向量 (numpy array 或 pandas Series)
        task_type: 任务类型 (0: 回归, 1: 分类)
        
        返回:
        meta_features: 提取的元特征向量 (numpy array)
        """
        # 使用 DatasetFormatter 进行统一的数据处理
        formatter = DatasetFormatter(output_dir=".") # 这里的 output_dir 不重要，因为我们只用内存处理
        
        # 调用 process_data 获取处理后的数据和划分
        # 注意：process_data 返回的是 (X, y, folds, validation_folds)
        X_processed, y_processed, folds, validation_folds = formatter.process_data(
            X, y, task_type=task_type
        )
        
        # 将 DataFrame/Series 转换为 numpy array 以供后续使用
        if hasattr(X_processed, 'values'):
            X_processed = X_processed.values
        if hasattr(y_processed, 'values'):
            y_processed = y_processed.values
            
        # 根据 folds 和 validation_folds 划分 Train/Valid
        # Train: folds==0 且 validation_folds==0
        # Valid: validation_folds==1
        train_mask = (folds == 0) & (validation_folds == 0)
        valid_mask = (validation_folds == 1)
        
        X_train = X_processed[train_mask]
        y_train = y_processed[train_mask]
        
        X_valid = X_processed[valid_mask]
        y_valid = y_processed[valid_mask]
        
        # 如果验证集为空（样本太少），则使用训练集作为验证集
        if len(X_valid) == 0:
            X_valid = X_train
            y_valid = y_train
        
        # 2. 采样并提取特征
        meta_feats_list = []
        # 采样 5 次取平均
        for _ in range(5): 
            x_in, n_inst, n_feat, n_cls = self._create_triplet_input(X_train, y_train, X_valid, y_valid)
            
            # 构造输入 Tensor
            inputs = [
                tf.convert_to_tensor(x_in, dtype=tf.float32),
                tf.convert_to_tensor(n_cls.T, dtype=tf.int32),
                tf.convert_to_tensor(n_feat.T, dtype=tf.int32),
                tf.convert_to_tensor(n_inst.T, dtype=tf.int32)
            ]
            
            mf = self.model.getmetafeatures(inputs)
            meta_feats_list.append(mf.numpy())
            
        # 平均
        avg_mf = np.mean(np.vstack(meta_feats_list), axis=0)
        return avg_mf

if __name__ == "__main__":
    # 示例用法
    # 读取数据 (注意 header=0，因为文件包含标题)
    X = pd.read_csv("abalone.csv", header=0)
    y = X.iloc[:, -1]
    X = X.iloc[:, :-1]

    # 检查点路径 (请根据实际情况修改)
    checkpoint_dir = "checkpoints/searchspace-a/split-0/dataset2vec/vanilla/configuration-0/2026-01-23-15-22-34-506368"
    
    # 初始化提取器 (必须提供 rootdir)
    extractor = Dataset2VecExtractor(checkpoint_dir=checkpoint_dir, rootdir=".")
    meta_features = extractor.extract(X, y, task_type=0)
    print("提取的元特征:", meta_features)