#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建于 2020年9月25日 16:21:42

@作者: hsjomaa
"""

import tensorflow as tf
import pandas as pd
import random
import numpy as np
np.random.seed(318)
random.seed(3718)
tf.random.set_seed(0)
class Batch(object):
    
    def __init__(self,batch_size,fixed_shape = True):
        
        self.batch_size = batch_size
        self.fixed_shape = fixed_shape
        self.clear()
    
    def clear(self):
        # 展平的三元组
        self.x = []
        # 三元组中每项的实例数
        self.instances = []
        # 三元组中每项的特征数
        self.features = []
        # 三元组中每项的类别数
        self.classes = []
        # 模型输入
        self.input = None
        
    def append(self,instance):
        
        if len(self.x)==self.batch_size:
            
            self.clear()
            
        self.x.append(instance[0])
        self.instances.append(instance[1])
        self.features.append(instance[2])
        self.classes.append(instance[3])
        
    def collect(self):
        
        if len(self.x)!= self.batch_size and self.fixed_shape:
            raise(f'Batch formation incomplete!\n{len(self.x)}!={self.batch_size}')
        self.input = (tf.concat(self.x,axis=0),
                      tf.cast(tf.transpose(tf.concat(self.classes,axis=0)),dtype=tf.int32),
                      tf.cast(tf.transpose(tf.concat(self.features,axis=0)),dtype=tf.int32),
                      tf.cast(tf.transpose(tf.concat(self.instances,axis=0)),dtype=tf.int32),
                      )
        self.output = {'similaritytarget':tf.concat([tf.ones(self.batch_size),tf.zeros(self.batch_size)],axis=0)}

def pool(n,ntotal,shuffle):
    _pool = [_ for _ in list(range(ntotal)) if _!= n]
    if shuffle:
        random.shuffle(_pool)
    return _pool

class Sampling(object):
    def __init__(self,dataset):
        self.dataset          = dataset
        self.distribution     = pd.DataFrame(data=None,columns=['targetdataset','sourcedataset'])
        self.targetdataset   = None

    def sample(self,batch,split,sourcesplit):
        
        nsource  = len(self.dataset.orig_data[sourcesplit])
        ntarget  = len(self.dataset.orig_data[split])
        targetdataset = np.random.choice(ntarget,batch.batch_size)
        # 清空批次
        batch.clear() 
        # 查找 batch_size 大小的负样本数据集列表
        sourcedataset = []
        for target in targetdataset:
            if split==sourcesplit:
                swimmingpool  = pool(target,nsource,shuffle=True)  
            else:
                swimmingpool  = pool(-1,nsource,shuffle=True)
            sourcedataset.append(np.random.choice(swimmingpool))
        sourcedataset = np.asarray(sourcedataset).reshape(-1,)
        for target,source in zip(targetdataset,sourcedataset):
            # 构建实例
            instance = self.dataset.instances(target,source,split=split,sourcesplit=sourcesplit)
            batch.append(instance)
        
        distribution      = np.concatenate([targetdataset.reshape(-1,1),sourcedataset[:,None]],axis=1)
        self.distribution = pd.concat([self.distribution,\
                                       pd.DataFrame(distribution,columns=['targetdataset','sourcedataset'])],axis=0,ignore_index=True)
            
        self.targetdataset   = targetdataset  
        return batch
    
class TestSampling(object):
    def __init__(self,dataset):
        self.dataset          = dataset
        self.distribution     = pd.DataFrame(data=None,columns=['targetdataset','sourcedataset'])

    def sample(self,batch,split,sourcesplit,targetdataset):
        
        nsource  = len(self.dataset.orig_data[sourcesplit])
        # 清空批次
        batch.clear() 
        # 查找 batch_size 大小的负样本数据集列表
        swimmingpool  = pool(targetdataset,nsource,shuffle=True) if split==sourcesplit else pool(-1,nsource,shuffle=True)
        # 双重检查 batch_size 是否可整除
        sourcedataset = np.random.choice(swimmingpool,batch.batch_size,replace=False)
        # 遍历批次负样本数据集
        for source in sourcedataset:
            # 构建实例
            instance = self.dataset.instances(targetdataset,source,split=split,sourcesplit=sourcesplit)
            batch.append(instance)
        
        distribution      = np.concatenate([np.asarray(batch.batch_size*[targetdataset])[:,None],sourcedataset[:,None]],axis=1)
        self.distribution = pd.concat([self.distribution,\
                                       pd.DataFrame(distribution,columns=['targetdataset','sourcedataset'])],axis=0,ignore_index=True)    
            
        return batch

    def sample_from_one_dataset(self,batch):
        
        # 清空批次
        batch.clear() 
        # 遍历批次负样本数据集
        for _ in range(batch.batch_size):
            # 构建实例
            instance = self.dataset.instances()
            batch.append(instance)
        
        return batch
    