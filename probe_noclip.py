import sys, warnings, time, json, glob
warnings.filterwarnings('ignore')
sys.path.insert(0,'Methods/_shared')
import numpy as np, pandas as pd, yaml
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from baselines.core.data import load_csv_raw_dataset, split_train_test, _detect_categorical_columns, _transform_targets
from baselines.core.trainer import preprocess_for_model, build_model_from_config, _extract_model_params, _class_count_stats
from baselines.core.utils import enable_numpy_reproduce
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
cat=yaml.safe_load(open('Config/datasets_benchmark_v3.yaml'))['datasets']

def preprocess_variant(X_train,y_train,X_test,y_test,task_type,mode='noclip'):
    cat_cols=_detect_categorical_columns(X_train); num_cols=[c for c in X_train.columns if c not in cat_cols]
    transformers=[]
    if num_cols:
        num_steps=[('imputer',SimpleImputer(strategy='mean'))]
        if mode=='clip':
            from baselines.core.data import _OutlierClipper
            num_steps.append(('clipper',_OutlierClipper(factor=1.5)))
        transformers.append(('num',Pipeline(num_steps),num_cols))
    if cat_cols:
        transformers.append(('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('ordinal',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))]),cat_cols))
    pre=ColumnTransformer(transformers,remainder='drop') if transformers else None
    if pre is None:
        Xtr,Xte=X_train.values,X_test.values
    else:
        Xtr=pre.fit_transform(X_train); Xte=pre.transform(X_test)
    ytr,yte=_transform_targets(y_train,y_test,task_type)
    return Xtr,ytr,Xte,yte

def run(ds, seed=42, mode='noclip'):
    meta=cat[ds]
    X_dev,X_test_raw,y_dev,y_test_raw,task_type=load_csv_raw_dataset(csv_path=meta['path'],seed=seed,test_size=0.2,target_col=meta['target'],drop_cols=meta.get('drop_columns') or [],task_type=meta['task_type'])
    # get V10 seed42 final config/metric
    base=f'experiences/4.Baseline_Comparison_Results/runs/paper_30ds_3seeds_b100_qwen4_v10/CASH-CRS-KAMG-V10/{ds}/seed_{seed}/attempt_1'
    rec=glob.glob(base+'/result/*.final.csv.gz')
    if not rec: return {'ds':ds,'err':'no final'}
    fr=pd.read_csv(rec[0]).iloc[0]; cfg=json.loads(fr['config'])
    X_full,y_full,X_test,y_test=preprocess_variant(X_dev,y_dev,X_test_raw,y_test_raw,task_type,mode=mode)
    enable_numpy_reproduce(seed)
    choice=cfg.get('__choice__','random_forest'); params=_extract_model_params(cfg,choice)
    Xtr,Xte,params,ytr,yte=preprocess_for_model(choice,X_full,X_test,params,y_full,y_test,task_type=task_type,dataset=ds)
    ncl=_class_count_stats(ytr)[0] if task_type=='classification' else None
    t=time.time()
    model=build_model_from_config(choice,params,seed,task_type=task_type,n_features=Xtr.shape[1],n_classes=ncl)
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    if task_type=='classification':
        out={'ds':ds,'seed':seed,'mode':mode,'task':'cls','fam':choice,'base_acc':float(fr['accuracy']),'new_acc':float(accuracy_score(yte,pred)),'base_score':float(fr['score']),'new_score':float(1-accuracy_score(yte,pred)),'sec':round(time.time()-t,2)}
    else:
        mse=float(mean_squared_error(yte,pred))
        out={'ds':ds,'seed':seed,'mode':mode,'task':'reg','fam':choice,'base_r2':float(fr['r2']),'new_r2':float(r2_score(yte,pred)),'base_score':float(fr['score']),'new_score':mse,'sec':round(time.time()-t,2)}
    return out

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 and sys.argv[1] in ('clip','noclip') else 'noclip'
    args=sys.argv[2:] if len(sys.argv)>1 and sys.argv[1] in ('clip','noclip') else sys.argv[1:]
    for ds in args:
        if ':' in ds:
            ds_name, sd = ds.rsplit(':',1); seed=int(sd)
        else:
            ds_name, seed = ds, 42
        try: print(json.dumps(run(ds_name,seed,mode)),flush=True)
        except Exception as e: print(json.dumps({'ds':ds_name,'seed':seed,'err':f'{type(e).__name__}: {e}'}),flush=True)
