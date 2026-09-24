#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建于 2020年5月25日 18:19:28

@作者: hsjomaa
"""

import pandas as pd
import numpy as np
from metadataset import Metadataset
from sklearn.preprocessing import OneHotEncoder
import os
np.random.seed(92)

def ptp(X):
    param_nos_to_extract = X.shape[1]
    domain = np.zeros((param_nos_to_extract, 2))
    for i in range(param_nos_to_extract):
        domain[i, 0] = np.min(X[:, i])
        domain[i, 1] = np.max(X[:, i])
    X = (X - domain[:, 0]) / np.ptp(domain, axis=1)
    return X

def flatten(x,y):
    '''
    生成 x_i, y_j 对于所有 i,j \in |x|

    Parameters
    ----------
    x : numpy.array
        预测变量; shape = (n,m)
    y : numpy.array
        目标变量; shape = (n,t)

    Returns
    -------
    numpy.array()
        shape ((n\times m\times t)\times 2).

    '''
    x_stack = []
    for c in range(y.shape[1]):
        c_label = np.tile(y[:,c],reps=[x.shape[1]]).transpose().reshape(-1,1)
        x_stack.append(np.concatenate([x.transpose().reshape(-1,1),c_label],axis=-1))
    return np.vstack(x_stack)

class Dataset(object):
    
    def __init__(self,configuration,rootdir,use_valid=False):
        # 数据集属性
        self.split = configuration['split']
        # 批次属性
        self.ninstanc = configuration['ninstanc']
        self.nclasses = configuration['nclasses']
        self.nfeature = configuration['nfeature']
        self.searchspace   = configuration['searchspace']
        self.minmax        = configuration['minmax']
        self.rootdir       = rootdir
        self.cardinality   = configuration['cardinality']
        self.D             = configuration['D']
        # 数据字典
        self.orig_data = {}
        # 标签字典
        self.orig_labl = {}
        self.orig_files = {}
        # 读取元划分
        splits_file = os.path.join(rootdir, "metadataset",f"searchspace-{configuration['searchspace']}",f"searchspace-{configuration['searchspace']}-splits.csv")
        metasplits  = pd.read_csv(splits_file,index_col=0)
        # 遍历元划分的 splits
        iterates = ['train','valid','test'] if use_valid else ['train','test']
        for split in iterates:
            # 临时数据列表
            data   = []
            # 临时标签列表
            labl   = []
            # 遍历 split 中的数据集
            # 数据集名称
            if use_valid:
                files = metasplits[f'{split}-{self.split}'].dropna().tolist()
            else:
                files = metasplits[f'{split}-{self.split}'].dropna().tolist() if split=='test'                else metasplits[f'{split}-{self.split}'].dropna().tolist() + metasplits[f'valid-{self.split}'].dropna().tolist()
            
            # 测试阶段：限制加载的数据集数量以加速启动  ########################################
            # 仅当 test_mode 为 True 或明确设置了 max_datasets 时生效 (默认 max_datasets 很大)
            max_ds = configuration.get('max_datasets', 100000)
            if len(files) > max_ds:
                print(f"[{split}] 数据集数量 {len(files)} > {max_ds}，执行截断...")
                files = files[:max_ds]

            for c,file in enumerate(files):
                # 读取数据集
                dataset = Metadataset(file,rootdir=rootdir,searchspace=configuration["searchspace"],split=self.split)
                # 添加数据到列表
                data.append(dataset.data)
                # 添加标签到列表
                labl.append(dataset.targets)
                
            self.orig_files.update({split:files})
            # 添加 split 列表的数据集到字典
            self.orig_data.update({split:data})
            # 添加 split 列表的标签到字典
            self.orig_labl.update({split:labl})
            
    def sample_batch(self,data,labels,ninstanc,nclasses,nfeature):
        '''
        从数据集中采样一个大小为 (ninstanc,nfeature) 的批次
        和对应的形状为 (ninstanc,nclasses) 的标签。

        Parameters
        ----------
        data : numpy.array
            数据集; shape (N,F) with N >= nisntanc and F >= nfeature
        labels : numpy.array
            分类标签; shape (N,) with N >= nisntanc
        ninstanc : int
            输出批次中的实例数。
        nclasses : int
            输出标签中的类别数。
        nfeature : int
            输出批次中的特征数。

        Returns
        -------
        data : numpy.array
            原始数据集的子集。
        labels : numpy.array
            子集中类别的 one-hot 编码标签表示
        '''
        # 创建 one-hot 编码器
        ohc           = OneHotEncoder(categories = [range(len(np.unique(labels)))],sparse_output=False)
        d = {ni: indi for indi, ni in enumerate(np.unique(labels))}
        # 处理标签
        labels        = np.asarray([d[ni] for ni in labels.reshape(-1)]).reshape(-1)
        # 将标签转换为 one-hot 编码
        labels        = ohc.fit_transform(labels.reshape(-1,1))
        # ninstance 应该小于或等于数据集大小
        ninstanc            = np.random.choice(np.arange(0,data.shape[0]),size=np.minimum(ninstanc,data.shape[0]),replace=False)
        # nfeature 应该小于或等于数据集大小
        nfeature         = np.random.choice(np.arange(0,data.shape[1]),size=np.minimum(nfeature,data.shape[1]),replace=False)
        # nclasses 应该小于或等于总标签数
        nclasses         = np.random.choice(np.arange(0,labels.shape[1]),size=np.minimum(nclasses,labels.shape[1]),replace=False)
        # 在选定的实例处提取数据
        data          = data[ninstanc]
        # 在选定的实例处提取标签
        labels        = labels[ninstanc]
        # 从数据中提取选定的特征
        data          = data[:,nfeature]
        # 从数据中提取选定的标签
        labels        = labels[:,nclasses]
        return data,labels

    def _instance(self,targetdataset,split,fold,**kwags):
        data    = self.orig_data[split]
        # 选择标签列表
        labels  = self.orig_labl[split]
        # 从 pos 数据的 train-split 中采样批次
        x,y = self.sample_batch(data[targetdataset][fold],labels[targetdataset][fold],**kwags)        
        return x,y
    
    def instances(self,targetdataset,sourcedataset,split,ninstanc=None,nclasses=None,nfeature=None,sourcesplit=None):
        '''
        为模型构建一个实例（三元组）

        Parameters
        ----------
        pos : int
            正样本对的数据集索引。
        neg : int
            负样本对的数据集索引。
        surr : int
            代理任务的索引。
        split : int
            表示正样本批次采样来源的 split，即 train test 或 validation。
        ninstanc : int
            输出批次中的实例数。
        nclasses : int
            输出标签中的类别数。
        nfeature : int
            输出批次中的特征数。
        sourcesplit : int
            表示负样本批次采样来源的 split，即 train test 或 validation。

        Returns
        -------
        None.

        '''
        # 检查是否提供了 ninstance
        ninstanc = ninstanc if ninstanc is not None else self.ninstanc
        # 检查是否提供了 nclasses
        nclasses = nclasses if nclasses is not None else self.nclasses
        # 检查是否提供了 nfeature
        nfeature = nfeature if nfeature is not None else self.nfeature        
        # 检查是否提供了 neg batch
        sourcesplit = sourcesplit if sourcesplit is not None else split               
        # 准备占位符
        instance_x,instance_i = [],[]
        # 添加信息到占位符
        x,y = self._instance(targetdataset=targetdataset,split=split,fold='train',
                                      ninstanc=ninstanc,nclasses=nclasses,nfeature=nfeature)
        instance_i.append(x.shape+(y.shape[1],)+(targetdataset,))
        instance_x.append(flatten(x,y))
        # 删除 x,y
        del x,y
        # 从 pos 数据的 valid-split 中采样批次
        x,y = self._instance(targetdataset=targetdataset,split=split,fold='valid',
                                      ninstanc=ninstanc,nclasses=nclasses,nfeature=nfeature)
        # 添加信息到占位符
        instance_i.append(x.shape+(y.shape[1],)+(targetdataset,))
        instance_x.append(flatten(x,y))
        # 删除 x,y
        del x,y
        # 从 neg 数据的 train-split 中采样批次
        x,y = self._instance(targetdataset=sourcedataset,split=sourcesplit,fold='train',
                                      ninstanc=ninstanc,nclasses=nclasses,nfeature=nfeature)
        # 添加信息到占位符
        instance_i.append(x.shape+(y.shape[1],)+(sourcedataset,))
        instance_x.append(flatten(x,y))
        # 删除 x,y
        del x,y        
        # 堆叠 x 值
        x = np.vstack(instance_x)
        # 堆叠 ninstanc
        ninstance = np.vstack(instance_i)[:,0][:,None]
        # 堆叠 nfeatures
        nfeature = np.vstack(instance_i)[:,1][:,None]
        # 堆叠 nclasses
        nclasses = np.vstack(instance_i)[:,2][:,None]
        # 获取 surr 任务的描述
        return x,ninstance,nfeature,nclasses

    def get_cs(self):
        '''
        获取配置空间

        Returns
        -------
        cs : ConfigSpace.ConfigurationSpace
            配置空间。

        '''
        # 导入特定模块
        import ConfigSpace
        import json
        # 创建配置空间占位符
        cs = ConfigSpace.ConfigurationSpace()
        # 读取关联的 json 文件
        space_file = os.path.join(self.rootdir, "metadataset",f"searchspace-{self.searchspace}",f"searchspace-{self.searchspace}-configurationspace.txt")
        configuration = json.load(open(space_file,'r'))
        for config in configuration.keys():
            val = configuration[config]
            assert(len(val)>1)
            cs.add_hyperparameter(ConfigSpace.CategoricalHyperparameter(config, val))
        return cs
