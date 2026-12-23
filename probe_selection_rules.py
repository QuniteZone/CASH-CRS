import json, glob, sys, warnings
import pandas as pd, numpy as np, yaml
warnings.filterwarnings('ignore')
sys.path.insert(0,'Methods/_shared')
from baselines.core.data import load_csv_raw_dataset, split_train_test, preprocess_train_test
from baselines.core.trainer import preprocess_for_model, build_model_from_config, _extract_model_params, _class_count_stats
from baselines.core.utils import enable_numpy_reproduce
from sklearn.metrics import accuracy_score, log_loss
from scipy.stats import mode
cat=yaml.safe_load(open('Config/datasets_benchmark_v3.yaml'))['datasets']

def eval_cfg(ds, seed, cfg):
    meta=cat[ds]; ss=seed
    X_dev, X_test_raw, y_dev, y_test_raw, task_type = load_csv_raw_dataset(csv_path=meta['path'], seed=ss, test_size=0.2, target_col=meta['target'], drop_cols=meta.get('drop_columns') or [], task_type=meta['task_type'])
    X_full, y_full, X_test, y_test = preprocess_train_test(X_dev, y_dev, X_test_raw, y_test_raw, task_type)
    enable_numpy_reproduce(seed)
    choice=cfg.get('__choice__','random_forest'); params=_extract_model_params(cfg, choice)
    Xtr,Xte,params,ytr,yte=preprocess_for_model(choice,X_full,X_test,params,y_full,y_test,task_type=task_type,dataset=ds)
    ncl=_class_count_stats(ytr)[0] if task_type=='classification' else None
    model=build_model_from_config(choice,params,seed,task_type=task_type,n_features=Xtr.shape[1],n_classes=ncl)
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    try: pr=model.predict_proba(Xte)
    except Exception: pr=None
    acc=accuracy_score(y_test,pred)
    ll=float('nan')
    if pr is not None:
        try: ll=log_loss(y_test,pr,labels=list(range(pr.shape[1])))
        except Exception: pass
    return acc,ll,choice

def run(ds, seed=42):
    base=f'experiences/4.Baseline_Comparison_Results/runs/paper_30ds_3seeds_b100_qwen4_v9/CASH-CRS-KAMG-V9/{ds}/seed_{seed}/attempt_1/result'
    f=[p for p in glob.glob(base+'/*.csv.gz') if not p.endswith('.final.csv.gz')][0]
    fin=pd.read_csv([p for p in glob.glob(base+'/*.final.csv.gz')][0]).iloc[0]
    h=pd.read_csv(f); h=h[h.status=='SUCCESS'].copy(); h=h.sort_values(['score','log_loss'])
    acc_row=h.iloc[0]
    ll_row=h.sort_values(['log_loss','score']).iloc[0]
    # also simplest/high regularization? use family rules maybe
    rows={'acc_sel':acc_row,'logloss_sel':ll_row}
    out={'ds':ds,'base_final_acc':float(fin.accuracy),'base_val_acc':float(1-fin.validation_score)}
    seen=set()
    cands=[('acc_sel',acc_row),('logloss_sel',ll_row)]
    for name,row in cands:
        key=row['config']
        if key in seen: out[name]=out.get('acc_sel'); continue
        seen.add(key)
        a,l,c=eval_cfg(ds,seed,json.loads(row['config']))
        out[name]=(a,l,c,float(row['score']),float(row['log_loss']))
    return out

if __name__=='__main__':
    for ds in sys.argv[1:]:
        try: print(run(ds,42),flush=True)
        except Exception as e: print(ds,'ERR',e,flush=True)
