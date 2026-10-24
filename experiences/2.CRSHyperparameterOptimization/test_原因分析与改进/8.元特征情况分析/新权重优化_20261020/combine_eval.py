import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
BASE='/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/test_原因分析与改进/8.元特征情况分析'
df=pd.read_csv(f'{BASE}/第18次结果数据/phase3_with_meta_features.csv').dropna(subset=['score_gain'])
agg=df.groupby(['target_dataset_id','source_dataset']).agg(
    gain=('score_gain','mean'), q=('avg_score','mean'),
    S_sim=('S_sim','first'),
    ols=('first_OLS_All_Features','first'), r1=('first_Ridge_1','first'),
    struct=('first_Ridge_Struct_38','first')).reset_index()
agg=agg[agg.groupby('target_dataset_id').gain.transform('count')>=5].reset_index(drop=True)

def znorm(s):
    return (s-s.mean())/(s.std()+1e-12)
def ev(col):
    rs,tops,hit=[],{1:[],3:[],5:[]},{3:[],5:[]}
    for t,g in agg.groupby('target_dataset_id'):
        if g[col].nunique()<2 or g.gain.nunique()<2: continue
        r=spearmanr(g[col],g.gain).correlation
        if not np.isnan(r): rs.append(r)
        o=g.sort_values(col,ascending=False).gain.values; b=g.gain.max()
        for k in tops: tops[k].append(o[:k].mean())
        for k in (3,5): hit[k].append(np.isclose(o[:k].max(),b))
    return np.mean(rs),np.mean(tops[1]),np.mean(tops[3]),np.mean(tops[5]),np.mean(hit[3]),np.mean(hit[5])

for base in ['ols','r1','struct','S_sim']:
    agg['_b']=agg.groupby('target_dataset_id')[base].transform(znorm)
    agg['_q']=agg.groupby('target_dataset_id')['q'].transform(znorm)
    print(f'\n--- base={base} (within-target z) ---')
    print('  w_q   within_r  top1    top3    top5    hit3  hit5')
    for wq in [0,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,1e9]:
        agg['_s']=agg['_b']+wq*agg['_q']
        r,t1,t3,t5,h3,h5=ev('_s')
        print(f'  {wq:6.2f} {r:+.4f} {t1:+.4f} {t3:+.4f} {t5:+.4f} {h3:.3f} {h5:.3f}')
