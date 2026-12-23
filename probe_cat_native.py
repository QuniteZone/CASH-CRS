import sys, warnings, time, json, glob
warnings.filterwarnings('ignore')
sys.path.insert(0,'Methods/_shared')
import numpy as np, pandas as pd, yaml
from baselines.core.data import load_csv_raw_dataset, split_train_test, _detect_categorical_columns
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
cat=yaml.safe_load(open('Config/datasets_benchmark_v3.yaml'))['datasets']

def prep(ds, seed=42):
    meta=cat[ds]
    X_dev,X_test,y_dev,y_test,tt=load_csv_raw_dataset(csv_path=meta['path'],seed=seed,test_size=0.2,target_col=meta['target'],drop_cols=meta.get('drop_columns') or [],task_type=meta['task_type'])
    if tt=='classification':
        from sklearn.preprocessing import LabelEncoder
        le=LabelEncoder().fit(pd.concat([y_dev,y_test]))
        y_dev=le.transform(y_dev); y_test=le.transform(y_test)
    else:
        y_dev=np.asarray(y_dev,dtype=float); y_test=np.asarray(y_test,dtype=float)
    return X_dev.reset_index(drop=True),pd.Series(y_dev).reset_index(drop=True),X_test.reset_index(drop=True),pd.Series(y_test).reset_index(drop=True),tt

def run(ds, seed=42):
    X_dev,y_dev,X_test,y_test,tt=prep(ds,seed)
    cat_cols=_detect_categorical_columns(X_dev)
    out={'ds':ds,'task':tt,'cat_cols':len(cat_cols)}
    Xc=X_dev.copy(); Xt=X_test.copy()
    for c in cat_cols:
        Xc[c]=Xc[c].astype(str).fillna('__NA__').astype('category')
        Xt[c]=Xt[c].astype(str).fillna('__NA__').astype('category')
        # align categories
        Xt[c]=Xt[c].cat.set_categories(Xc[c].cat.categories)
    # CatBoost
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
        t=time.time()
        cat_idx=[Xc.columns.get_loc(c) for c in cat_cols]
        Xcb=X_dev.copy(); Xtb=X_test.copy()
        for c in cat_cols:
            Xcb[c]=Xcb[c].astype(str).fillna('__NA__'); Xtb[c]=Xtb[c].astype(str).fillna('__NA__')
        if tt=='classification':
            m=CatBoostClassifier(iterations=600,depth=6,learning_rate=0.05,random_seed=seed,verbose=False,thread_count=4,cat_features=cat_idx)
        else:
            m=CatBoostRegressor(iterations=600,depth=6,learning_rate=0.05,random_seed=seed,verbose=False,thread_count=4,cat_features=cat_idx)
        m.fit(Xcb,y_dev); p=m.predict(Xtb)
        if tt=='classification':
            pred=p if p.ndim==1 else p.argmax(axis=1)
            out['catboost']=(accuracy_score(y_test,pred),time.time()-t)
        else:
            out['catboost']=(mean_squared_error(y_test,p),r2_score(y_test,p),time.time()-t)
    except Exception as e: out['catboost']=f'ERR {type(e).__name__}: {e}'
    # LightGBM native categorical
    try:
        import lightgbm as lgb
        t=time.time()
        if tt=='classification':
            m=lgb.LGBMClassifier(n_estimators=600,learning_rate=0.05,num_leaves=31,random_state=seed,n_jobs=4,verbose=-1)
        else:
            m=lgb.LGBMRegressor(n_estimators=600,learning_rate=0.05,num_leaves=31,random_state=seed,n_jobs=4,verbose=-1)
        m.fit(Xc,y_dev,categorical_feature=cat_cols if cat_cols else 'auto'); p=m.predict(Xt)
        if tt=='classification':
            out['lgbm']=(accuracy_score(y_test,p),time.time()-t)
        else:
            out['lgbm']=(mean_squared_error(y_test,p),r2_score(y_test,p),time.time()-t)
    except Exception as e: out['lgbm']=f'ERR {type(e).__name__}: {e}'
    return out

if __name__=='__main__':
    for ds in sys.argv[1:]:
        try: print(json.dumps(run(ds,42)),flush=True)
        except Exception as e: print(ds,'ERR',e,flush=True)
