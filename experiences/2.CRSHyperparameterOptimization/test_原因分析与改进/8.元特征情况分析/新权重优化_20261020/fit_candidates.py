# -*- coding: utf-8 -*-
"""Fit ranking-oriented linear similarity weights (leave-one-target-out CV)."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata, norm
from sklearn.linear_model import Ridge, HuberRegressor
BASE='/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/8.元特征情况分析'

raw=pd.read_csv(f'{BASE}/第18次结果数据/phase3_with_meta_features.csv').dropna(subset=['score_gain'])
feat=[c for c in raw.columns if c.startswith('diff_')]
pairs=raw.groupby(['target_dataset_id','source_dataset']).agg(gain=('score_gain','mean'),**{f:(f,'first') for f in feat}).reset_index()
pairs=pairs[pairs.groupby('target_dataset_id').gain.transform('count')>=5].reset_index(drop=True)
X=pairs[feat].values.astype(float); y=pairs.gain.values.astype(float); g=pairs.target_dataset_id.values
targets=sorted(pairs.target_dataset_id.unique())
print('pairs',len(pairs),'targets',len(targets),'features',len(feat))

def transform_y(yv, kind):
    if kind=='raw': return yv
    if kind.startswith('winsor'):
        q=float(kind.split('_')[1])/100
        lo,hi=np.quantile(yv,[q,1-q]); return np.clip(yv,lo,hi)
    if kind=='rank':
        r=rankdata(yv)/(len(yv)+1); return norm.ppf(r)
    raise ValueError(kind)

def fit(Xtr,ytr,gtr,alpha,kind='raw'):
    Xd=Xtr.copy(); yd=ytr.copy()
    for t in np.unique(gtr):
        m=gtr==t
        Xd[m]-=Xd[m].mean(0); yd[m]-=yd[m].mean()
    if kind!='raw':
        # transform within target
        out=np.empty_like(yd)
        for t in np.unique(gtr):
            m=gtr==t; out[m]=transform_y(yd[m],kind)
        yd=out
    scale=Xd.std(0); scale[scale<1e-12]=1.0
    r=Ridge(alpha=alpha,fit_intercept=False).fit(Xd/scale,yd)
    return r.coef_/scale

def ev(pred):
    rs,tops,hit=[],{1:[],3:[],5:[]},{3:[],5:[]}
    for t in targets:
        m=g==t; gg=pairs.loc[m].copy(); gg['_p']=pred[m]
        if gg._p.nunique()<2 or gg.gain.nunique()<2: continue
        r=spearmanr(gg._p,gg.gain).correlation
        if not np.isnan(r): rs.append(r)
        o=gg.sort_values('_p',ascending=False).gain.values; b=gg.gain.max()
        for k in tops: tops[k].append(o[:k].mean())
        for k in (3,5): hit[k].append(np.isclose(o[:k].max(),b))
    return dict(r=np.mean(rs),top1=np.mean(tops[1]),top3=np.mean(tops[3]),top5=np.mean(tops[5]),
                hit3=np.mean(hit[3]),hit5=np.mean(hit[5]))

results={}
for kind in ['raw','winsor_5','winsor_2','rank']:
    for alpha in [0.01,0.1,1.0,10.0]:
        pred=np.full(len(pairs),np.nan)
        for t in targets:
            te=g==t; tr=~te
            w=fit(X[tr],y[tr],g[tr],alpha,kind)
            pred[te]=X[te]@w
        r=ev(pred); r.update(kind=kind,alpha=alpha)
        results[f'{kind}_a{alpha}']=r
        print(f'{kind:10s} a={alpha:<6} within_r={r["r"]:+.4f} top1={r["top1"]:+.4f} top3={r["top3"]:+.4f} top5={r["top5"]:+.4f} hit3={r["hit3"]:.3f} hit5={r["hit5"]:.3f}')
