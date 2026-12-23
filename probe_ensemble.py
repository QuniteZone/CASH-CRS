import json, glob, sys, time, warnings
from pathlib import Path
import pandas as pd, numpy as np, yaml
warnings.filterwarnings('ignore')
sys.path.insert(0, 'Methods/_shared')
from baselines.core.data import load_csv_raw_dataset, split_train_test, preprocess_train_test
from baselines.core.trainer import preprocess_for_model, build_model_from_config, _extract_model_params, _class_count_stats
from baselines.core.utils import enable_numpy_reproduce
from sklearn.metrics import accuracy_score, log_loss, mean_squared_error, r2_score

cat=yaml.safe_load(open('Config/datasets_benchmark_v3.yaml'))['datasets']

def fit_predict(ds, seed, cfg, X_full, y_full, X_test, y_test):
    enable_numpy_reproduce(seed)
    choice=cfg.get('__choice__','random_forest')
    params=_extract_model_params(cfg, choice)
    Xtr, Xte, params, ytr, yte = preprocess_for_model(choice, X_full, X_test, params, y_full, y_test, task_type=cat[ds]['task_type'], dataset=ds)
    n_classes=_class_count_stats(ytr)[0] if cat[ds]['task_type']=='classification' else None
    model=build_model_from_config(choice, params, seed, task_type=cat[ds]['task_type'], n_features=Xtr.shape[1], n_classes=n_classes)
    model.fit(Xtr,ytr)
    pred=model.predict(Xte)
    proba=None
    try:
        if hasattr(model,'predict_proba'):
            proba=model.predict_proba(Xte)
    except Exception: pass
    return pred, proba

def run_ds(ds, seed=42, topk=3):
    meta=cat[ds]; split_seed=seed
    X_dev, X_test_raw, y_dev, y_test_raw, task_type = load_csv_raw_dataset(csv_path=meta['path'], seed=split_seed, test_size=0.2, target_col=meta['target'], drop_cols=meta.get('drop_columns') or [], task_type=meta['task_type'])
    X_tr_raw, X_val_raw, y_tr, y_val = split_train_test(X_dev, y_dev, test_size=0.25, random_state=split_seed, task_type=task_type)
    X_full, y_full, X_test, y_test = preprocess_train_test(X_dev, y_dev, X_test_raw, y_test_raw, task_type)
    run_dir=glob.glob(f'experiences/4.Baseline_Comparison_Results/runs/paper_30ds_3seeds_b100_qwen4_v9/CASH-CRS-KAMG-V9/{ds}/seed_{seed}/attempt_1/result')[0]
    f=[p for p in glob.glob(run_dir+'/*.csv.gz') if not p.endswith('.final.csv.gz')][0]
    h=pd.read_csv(f); h=h[h.status=='SUCCESS'].copy(); h=h.sort_values('score')
    # dedupe config; pick top distinct families up to k plus top overall
    chosen=[]; fams=set()
    for idx,row in h.iterrows():
        cfg=json.loads(row['config']); fam=cfg.get('__choice__')
        if len(chosen)==0 or fam not in fams:
            chosen.append((idx,row,cfg)); fams.add(fam)
        if len(chosen)>=topk: break
    # always include selected best config first (row 0)
    preds=[]; probas=[]; infos=[]
    for idx,row,cfg in chosen:
        t=time.time(); pred,proba=fit_predict(ds,seed,cfg,X_full,y_full,X_test,y_test)
        preds.append(pred); probas.append(proba); infos.append((idx,cfg.get('__choice__'),row['score'],time.time()-t))
    out={'ds':ds,'seed':seed,'task':task_type,'n':len(chosen),'infos':infos}
    if task_type=='classification':
        out['base_acc']=accuracy_score(y_test,preds[0])
        if all(p is not None for p in probas):
            P=np.mean([p if p.ndim==2 else np.column_stack([1-p,p]) for p in probas],axis=0)
            out['ens_acc']=accuracy_score(y_test,P.argmax(axis=1)); out['ens_ll']=float(log_loss(y_test,P,labels=list(range(P.shape[1]))))
            p0=probas[0] if probas[0].ndim==2 else np.column_stack([1-probas[0],probas[0]])
            out['base_ll']=float(log_loss(y_test,p0,labels=list(range(P.shape[1]))))
        else:
            out['ens_acc']=None
        if len(preds)>1:
            from scipy.stats import mode
            mv=mode(np.vstack(preds),axis=0).mode
            out['vote_acc']=accuracy_score(y_test,np.asarray(mv).ravel())
        else:
            out['vote_acc']=out['base_acc']
    else:
        P=np.mean(preds,axis=0)
        out['base_mse']=mean_squared_error(y_test,preds[0]); out['ens_mse']=mean_squared_error(y_test,P)
        out['base_r2']=r2_score(y_test,preds[0]); out['ens_r2']=r2_score(y_test,P)
        out['base_var']=float(np.var(preds[0])); out['ens_var']=float(np.var(P))
    return out

if __name__=='__main__':
    for ds in sys.argv[1:]:
        try:
            r=run_ds(ds,42,3); print(r, flush=True)
        except Exception as e:
            print(ds,'ERROR',type(e).__name__,e,flush=True)
