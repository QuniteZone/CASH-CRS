import sys,warnings,time,json,glob
warnings.filterwarnings('ignore')
sys.path.insert(0,'Methods/_shared')
import numpy as np,pandas as pd,yaml
from baselines.core.data import load_csv_raw_dataset,split_train_test,_detect_categorical_columns,_transform_targets,_OutlierClipper
from baselines.core.trainer import preprocess_for_model,build_model_from_config,_extract_model_params,_class_count_stats
from baselines.core.utils import enable_numpy_reproduce
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder,StandardScaler
from sklearn.metrics import accuracy_score,mean_squared_error,r2_score
cat=yaml.safe_load(open('Config/datasets_benchmark_v3.yaml'))['datasets']

def build(ds,seed,mode):
    meta=cat[ds]
    X_dev,X_test_raw,y_dev,y_test_raw,tt=load_csv_raw_dataset(csv_path=meta['path'],seed=seed,test_size=0.2,target_col=meta['target'],drop_cols=meta.get('drop_columns') or [],task_type=meta['task_type'])
    X_tr_raw,X_val_raw,y_tr,y_val=split_train_test(X_dev,y_dev,test_size=0.25,random_state=seed,task_type=tt)
    cat_cols=_detect_categorical_columns(X_tr_raw); num_cols=[c for c in X_tr_raw.columns if c not in cat_cols]
    ind = mode=='ind'
    num_pipe=Pipeline([('i',SimpleImputer(strategy='mean',add_indicator=ind))])
    cat_pipe=Pipeline([('i',SimpleImputer(strategy='most_frequent',add_indicator=ind)),('o',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))])
    pre=ColumnTransformer([('num',num_pipe,num_cols),('cat',cat_pipe,cat_cols)],remainder='drop') if (num_cols or cat_cols) else None
    # fit on dev for final refit test, and train/val for validation if needed
    X_full=pre.fit_transform(X_dev); X_test=pre.transform(X_test_raw)
    y_full,y_test=_transform_targets(y_dev,y_test_raw,tt)
    return X_full,y_full,X_test,y_test,tt

def run(ds,seed=42,mode='ind'):
    meta=cat[ds]; seed=seed
    base=f'experiences/4.Baseline_Comparison_Results/runs/paper_30ds_3seeds_b100_qwen4_v10/CASH-CRS-KAMG-V10/{ds}/seed_{seed}/attempt_1'
    fr=pd.read_csv(glob.glob(base+'/result/*.final.csv.gz')[0]).iloc[0]; cfg=json.loads(fr['config']); choice=cfg['__choice__']
    X_full,y_full,X_test,y_test,tt=build(ds,seed,mode)
    # apply smartclip rule: tree no clip
    TREE={'adaboost','decision_tree','extra_trees','gradient_boosting','random_forest','xgboost','lightgbm','catboost','hist_gradient_boosting'}
    enable_numpy_reproduce(seed); choice=cfg['__choice__']; params=_extract_model_params(cfg,choice)
    Xtr,Xte,params,ytr,yte=preprocess_for_model(choice,X_full,X_test,params,y_full,y_test,task_type=tt,dataset=ds)
    ncl=_class_count_stats(ytr)[0] if tt=='classification' else None
    m=build_model_from_config(choice,params,seed,task_type=tt,n_features=Xtr.shape[1],n_classes=ncl).fit(Xtr,ytr); p=m.predict(Xte)
    if tt=='classification': return {'ds':ds,'seed':seed,'mode':mode,'acc':float(accuracy_score(yte,p)),'base_acc':float(fr.accuracy)}
    return {'ds':ds,'seed':seed,'mode':mode,'r2':float(r2_score(yte,p)),'mse':float(mean_squared_error(yte,p)),'base_r2':float(fr.r2),'base_mse':float(fr.score)}

if __name__=='__main__':
    mode=sys.argv[1]; args=sys.argv[2:]
    for a in args:
        ds,seed=(a.rsplit(':',1) if ':' in a else (a,'42'))
        try: print(json.dumps(run(ds,int(seed),mode)),flush=True)
        except Exception as e: print(json.dumps({'ds':ds,'err':str(e)}),flush=True)
