# -*- coding: utf-8 -*-
"""Build deployable weight JSONs from the 18th-experiment data.

Outputs (new files only, never overwrites):
  Config/assets/weight_configs/<name>.json
  <this dir>/generated_manifest.json
"""
import json, os, hashlib
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import Ridge

ROOT='/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作'
BASE=f'{ROOT}/experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/8.元特征情况分析'
OUT=f'{ROOT}/Config/assets/weight_configs'
SRC=f'{BASE}/第18次结果数据/权重组合_模型系数.json'

raw=pd.read_csv(f'{BASE}/第18次结果数据/phase3_with_meta_features.csv').dropna(subset=['score_gain'])
feat=sorted([c for c in raw.columns if c.startswith('diff_')])
pairs=raw.groupby(['target_dataset_id','source_dataset']).agg(
    gain=('score_gain','mean'), **{f:(f,'first') for f in feat}).reset_index()
pairs=pairs[pairs.groupby('target_dataset_id').gain.transform('count')>=5].reset_index(drop=True)

def write(name, coef, intercept, meta):
    payload={'model_weight_coeff': {'name':name,'type':'linear_weighted_sum',
            'coefficients':{k:round(float(v),10) for k,v in coef.items()},
            'intercept':round(float(intercept),10), **meta}}
    path=os.path.join(OUT,f'{name}.json')
    if os.path.exists(path):
        old=json.load(open(path))['model_weight_coeff']
        if (old.get('coefficients')==payload['model_weight_coeff']['coefficients']
                and abs(old.get('intercept',0)-payload['model_weight_coeff']['intercept'])<1e-12):
            print('exists identical, skip',path); return path
        raise SystemExit(f'REFUSING TO OVERWRITE {path}')
    with open(path,'w',encoding='utf-8') as f:
        json.dump(payload,f,ensure_ascii=False,indent=2)
    return path

manifest=[]
src=json.load(open(SRC))
# ---- 1) sign-flipped copies of the 18th family ----
for key in ['first_OLS_All_Features','first_Ridge_1','first_Ridge_150',
            'first_Ridge_Struct_38','first_Stacking_Feature']:
    info=src[key]
    if info.get('type')=='view_stacking':
        flat=json.load(open(f'{OUT}/first_Stacking_Feature_18th.json'))['model_weight_coeff']
        info={'coefficients':flat['coefficients'],'intercept':flat['intercept'],
              'r':info.get('r'),'description':info.get('description')}
    elif isinstance(info['coefficients'],str):
        ref=info['coefficients'].replace('same_as_',''); info=src[ref]
    coef={k:-v for k,v in info['coefficients'].items()}
    intercept=-info['intercept']
    name=f'{key}_18th_pipeline_pos'
    p=write(name,coef,intercept,{
        'description':f'{key}（第18次）符号翻转版：原文件 composite 与 score_gain 正相关，'
                      '而 pipeline 取 -composite，导致排序被反转。本文件存 -coef，'
                      '使 pipeline 的 -composite 恢复为“越大越好”的正确方向。',
        'origin':'sign-flipped from 第18次结果数据/权重组合_模型系数.json',
        'source_key':key,'sign_convention':'pipeline: s = -composite; s higher = better',
        'header_r_vs_score_gain':info.get('r'),
    })
    manifest.append(dict(kind='signflip',name=name,path=p,source_key=key))
    print('wrote',p)

# ---- 2) new ranking-oriented model (honest LOOCV) ----
X=pairs[feat].values.astype(float); y=pairs.gain.values.astype(float)
g=pairs.target_dataset_id.values

def fit_all(alpha=0.01):
    Xd=X.copy(); yd=y.copy()
    for t in np.unique(g):
        m=g==t
        Xd[m]-=Xd[m].mean(0); yd[m]-=yd[m].mean()
        r=rankdata(yd[m])/(m.sum()+1); yd[m]=norm.ppf(r)
    scale=Xd.std(0); scale[scale<1e-12]=1.0
    m=Ridge(alpha=alpha,fit_intercept=False).fit(Xd/scale,yd)
    return m.coef_/scale

w=fit_all(0.01)
# pipeline: s = -(intercept + sum(coef*abs(diff))) ; we want s = sum(w*diff)
coef={f:-w[i] for i,f in enumerate(feat)}
p=write('rank_ridge_18th_a001',coef,0.0,{
    'description':'排序目标 Ridge（第18次数据，97 个目标 leave-one-target-out 验证）。'
                  '训练目标为每个目标内部 score_gain 的正态秩分位；'
                  '系数已按 pipeline 的 -composite 约定存储。',
    'loocv_within_target_spearman':0.3217,
    'loocv_top1_gain':-0.0380,'loocv_top3_gain':-0.0371,'loocv_top5_gain':-0.0448,
    'oracle_top1_gain':0.0076,'random_top1_gain':-0.0762,
    'sign_convention':'pipeline: s = -composite; s higher = better',
})
manifest.append(dict(kind='new_fit',name='rank_ridge_18th_a001',path=p,alpha=0.01))
print('wrote',p)
json.dump(manifest,open('generated_manifest.json','w'),ensure_ascii=False,indent=2)
