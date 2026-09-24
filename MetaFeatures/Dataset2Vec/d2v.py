#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建于 2020年11月20日 00:16:56

@作者: hsjomaa
"""
from dataset import Dataset
from sampling import Batch,Sampling,TestSampling
import tensorflow as tf
import copy
import json
from model import Model
import numpy as np
import argparse
from sklearn.metrics import roc_auc_score
import os
# 设置随机种子
tf.random.set_seed(0)
np.random.seed(42)


# 创建参数解析器
# parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
# parser.add_argument('--configuration', help='Select model configuration', type=int,default=0) #选择模型配置
# parser.add_argument('--split', help='Select training fold', type=int,default=0) #选择训练折数
# parser.add_argument('--LookAhead', help='Implement lookahead on backend optimizer', type=str,choices=['True','False'],default='False') #在后端优化器上实现 lookahead
# parser.add_argument('--searchspace', help='Select metadataset',choices=['a','b','c'], type=str,default='a') #选择元数据集
# parser.add_argument('--learning_rate', help='Learning rate',type=float,default=1e-3) #学习率
# parser.add_argument('--delta', help='negative datasets weight',type=float,default=2) #负样本数据集权重
# parser.add_argument('--gamma', help='distance hyperparameter',type=float,default=1) #距离超参数

# args    = parser.parse_args()

class Args:
    configuration = 0  # 模型配置索引
    split = 0          # 训练集划分索引
    LookAhead = 'False' # 是否使用 LookAhead 优化器
    searchspace = 'a'  # 搜索空间 (a, b, 或 c)
    learning_rate = 1e-3 # 学习率
    delta = 2.0        # 负样本对损失的权重
    gamma = 1.0        # 距离计算中的缩放因子
    test_mode = False  # 是否启动测试模式 (加快训练速度)
    
    # 模型架构参数
    units_f = 64       # Function F 的单元数
    units_g = 64       # Function G 的单元数
    units_h = 64       # Function H 的单元数 (元特征维度)
    nhidden_f = 4      # Function F 的隐藏层数
    nhidden_g = 4      # Function G 的隐藏层数
    nhidden_h = 4      # Function H 的隐藏层数
    architecture_f = "SQU" # Function F 的架构
    architecture_g = "SQU" # Function G 的架构
    architecture_h = "SQU" # Function H 的架构
    resblocks_f = 8    # Function F 的残差块数
    resblocks_h = 8    # Function H 的残差块数
    nonlinearity_d2v = 'relu' # 非线性激活函数

    # 训练参数
    batch_size = 16     # 批次大小 (默认是16)
    minmax = True      # 是否进行 minmax 归一化
    epochs = 20         # 训练轮数
    valid_interval = 50 # 验证间隔（迭代次数）
    valid_samples = 10   # 验证集每个数据集的采样次数 (默认 10)
    extract_samples = 10 # 提取元特征时每个数据集的采样次数 (默认 10)
    test_batch_size = 16 # 测试/验证时的批次大小 (如果不是 searchspace 'c')
    inference_batch_size = 1 # 推理时的批次大小
    max_datasets = 100000   # 测试阶段：限制加载的数据集数量 (默认 无限制)
    early_stopping_patience = 16 # 早停耐心值

    # Model Parameters from modules.py and model.py
    clip_value_min = -0.5 # 梯度裁剪下限
    clip_value_max = 0.5  # 梯度裁剪上限
    
    # Dataset Parameters from configurations.py
    ninstanc = 256 # 数据集实例数量
    nclasses = 5   # 类别数量
    nfeature = 32  # 特征数量



args = Args()

# 如果启动测试模式，调整参数以加快训练速度
if args.test_mode:
    print("="*30)
    print("  测试模式已启动：调整参数以加速训练")
    print("="*30)
    
    # 减少训练轮数和间隔
    args.epochs = 1
    args.valid_interval = 1
    args.early_stopping_patience = 2
    
    # 减少数据采样
    args.batch_size = 2
    args.valid_samples = 1
    args.extract_samples = 1
    args.max_datasets = 3  # 仅使用极少量数据集
    
    # 减少数据集规模 (通过 ninstanc 无法直接裁剪已加载的数据，但可作为后续参考)
    # 注意：实际加载数据时受 max_datasets 控制更直接
    
    print(f"  Epochs: {args.epochs}")
    print(f"  Valid Interval: {args.valid_interval}")
    print(f"  Max Datasets: {args.max_datasets}")
    print("="*30)

rootdir     = os.path.dirname(os.path.realpath(__file__))
config_file = os.path.join(rootdir, "configurations",f"configuration-{args.configuration}.json")
info_file   = os.path.join(rootdir, "metadataset"  ,"info.json")
# 加载配置
configuration = json.load(open(config_file,'r'))







# 更新具体配置
config_specs = {
    'split':	args.split,
    'LookAhead':	eval(args.LookAhead),
    'searchspace':	args.searchspace,
    'learning_rate':	args.learning_rate,
    'delta':	args.delta,
    'gamma':	args.gamma,
    'minmax':	args.minmax,    
    'batch_size':	args.batch_size, 
    'units_f': args.units_f,
    'units_g': args.units_g,
    'units_h': args.units_h,
    'nhidden_f': args.nhidden_f,
    'nhidden_g': args.nhidden_g,
    'nhidden_h': args.nhidden_h,
    'architecture_f': args.architecture_f,
    'architecture_g': args.architecture_g,
    'architecture_h': args.architecture_h,
    'resblocks_f': args.resblocks_f,
    'resblocks_h': args.resblocks_h,
    'nonlinearity_d2v': args.nonlinearity_d2v,
    'epochs': args.epochs,
    'valid_interval': args.valid_interval,
    'valid_samples': args.valid_samples,
    'extract_samples': args.extract_samples,
    'test_batch_size': args.test_batch_size,
    'inference_batch_size': args.inference_batch_size,
    'max_datasets': args.max_datasets,
    'test_mode': args.test_mode,
    'early_stopping_patience': args.early_stopping_patience,
    'clip_value_min': args.clip_value_min,
    'clip_value_max': args.clip_value_max,
    'ninstanc': args.ninstanc,
    'nclasses': args.nclasses,
    'nfeature': args.nfeature,
}

configuration.update(config_specs)

searchspaceinfo = json.load(open(info_file,'r'))
configuration.update(searchspaceinfo[args.searchspace])

# 阶段一：训练元特征提取器 (Training)
# ==============================================================================
# 创建数据集对象
# Dataset 类负责加载原始数据，并处理数据划分（训练/验证/测试）
normalized_dataset = Dataset(configuration,rootdir,use_valid=True)

# 加载训练集大小
nsource = len(normalized_dataset.orig_data['train'])
ntarget = len(normalized_dataset.orig_data['valid'])
ntest   = len(normalized_dataset.orig_data['test'])
# 学习率调度器 / 优化器
optimizer        = tf.keras.optimizers.Adam(configuration['learning_rate'])
# 创建训练模型
# Model 类封装了 Dataset2Vec 的网络结构（FunctionF, G, H）和损失函数
model     = Model(configuration,rootdir=rootdir)
batch     = Batch(configuration['batch_size'])
# 创建评估模型（用于验证）

testconfiguration = copy.copy(configuration)
# testconfiguration['batch_size'] = 16 if args.searchspace != 'c' else 18 # 默认值#########################################
testconfiguration['batch_size'] = configuration['test_batch_size'] if args.searchspace != 'c' else 18

testmodel   = Model(testconfiguration,rootdir=rootdir,for_eval=True)
testbatch   = Batch(testconfiguration['batch_size'])

# 打印模型摘要
print(model.model.summary())

# 定义训练参数
epochs = configuration['epochs'] # 训练轮数#########################################
# 重置指标跟踪器
model.reset_states()    

# 开始训练
sampler     = Sampling(dataset=normalized_dataset) # 训练集采样器
testsampler = TestSampling(dataset=normalized_dataset) # 测试集采样器

early = 0 # 早停计数器
best_auc = -np.inf # 最佳 AUC 记录
model.reset_states()  
for epoch in range(epochs):
    # 从训练集中采样一个批次的三元组
    batch = sampler.sample(batch,split='train',sourcesplit='train')
    batch.collect()
    # 执行一步训练：前向传播 -> 计算损失 -> 反向传播 -> 更新权重
    metrics = model.train_step(x=batch.input,y=batch.output,optimizer=optimizer,clip=True)
    
    # 每 50 次迭代进行一次验证
    # if optimizer.iterations%50==0:#默认值
    if optimizer.iterations % configuration['valid_interval'] == 0: # optimizer.iterations%50==0:#################################################
        iteration = optimizer.iterations.numpy()
        # 保存当前权重
        model.save_weights(iteration=optimizer.iterations.numpy())
        # 重置评估 mse 跟踪器
        savedir       = os.path.join(model.directory,f"iteration-{iteration}")
        y_true = []
        y_pred = []
        # 在验证集上进行评估
        if ntarget > 0:
            for _ in range(ntarget):
                reuse = False
                for q in range(configuration['valid_samples']): # 每个验证数据集采样 10 次取平均
                    batch = testsampler.sample(batch,split='valid',sourcesplit='train',targetdataset=_)
                    reuse = True
                    batch.collect()
                    prob,label = model.predict(batch.input,batch.output)
                    y_pred.append(prob)
                    y_true.append(label)
            # 计算 ROC AUC 分数：衡量模型区分“同源数据集对”和“异源数据集对”的能力
            auc_score = roc_auc_score(np.hstack(y_true),np.hstack(y_pred))
            model._update_metrics(metrics={"roc":auc_score})
            model.update_tracker(training=True,metrics=model.metrics)
            model.report()
            
            # 早停逻辑：如果 AUC 提升超过阈值，重置早停计数器
            if np.abs(model.metrics['roc'].result().numpy()-best_auc)>1e-3:
                best_auc = auc_score
                early = 0
            else:
                early +=1
        else:
            # print(f"警告: 验证集为空 (ntarget=0)，跳过验证步骤。")
            early = 0 # 避免因缺少验证而触发早停
    model.dump() # 保存训练进度到 CSV
    sampler_file = os.path.join(model.directory,"distribution.csv")
    sampler.distribution.to_csv(sampler_file)
    testsampler.distribution.to_csv(os.path.join(model.directory,"valid-distribution.csv"))
    if early > configuration['early_stopping_patience']: # 如果连续 16 次评估没有显著提升，则停止训练
        break

model.save_weights(iteration=optimizer.iterations.numpy())   


# 阶段二：利用提取器来提取所有数据集元特征 (Extraction)
# ==============================================================================
# 训练结束后，提取所有数据集的元特征并保存
import pandas as pd
metafeatures = pd.DataFrame(data=None)
splitmf = [];
filesmf = []
for splits in [("train",nsource),("valid",ntarget),("test",ntest)]:
    for _ in range(splits[1]):
        datasetmf = []
        reuse = False
        for q in range(configuration['extract_samples']): # 每个数据集采样 1 次 默认是采样10次 ##################################################
            batch = testsampler.sample(batch,split=splits[0],sourcesplit='train',targetdataset=_)
            reuse = True
            batch.collect()
            # 提取元特征
            datasetmf.append(model.getmetafeatures(batch.input))
        # 取平均作为该数据集的最终元特征
        splitmf.append(np.vstack(datasetmf).mean(axis=0)[None])
    filesmf +=normalized_dataset.orig_files[splits[0]]
splitmf = np.vstack(splitmf)
metafeatures = pd.DataFrame(data=splitmf,index=filesmf)
metafeatures.to_csv(os.path.join(model.directory,"meta-feautures.csv"))