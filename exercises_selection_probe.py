import json, glob, sys, time
from pathlib import Path
import pandas as pd, numpy as np, yaml
sys.path.insert(0, 'Methods/_shared')
from baselines.core.data import load_csv_raw_dataset, split_train_test, preprocess_train_test
from baselines.core.search_space import build_search_space
from baselines.core.trainer import train_model
from baselines.core.types import ExperimentConfig, RunJob

cat = yaml.safe_load(open('Config/datasets_benchmark_v3.yaml'))['datasets']

def eval_cfg(ds, seed, cfg):
    meta=cat[ds]
    split_seed=seed
    X_dev, X_test_raw, y_dev, y_test_raw, task_type = load_csv_raw_dataset(
        csv_path=meta['path'], seed=split_seed, test_size=0.2,
        target_col=meta['target'], drop_cols=meta.get('drop_columns') or [], task_type=meta['task_type'])
    X_train_raw, X_val_raw, y_train_raw, y_val_raw = split_train_test(
        X_dev, y_dev, test_size=0.25, random_state=split_seed, task_type=task_type)
    X_full, y_full, X_test, y_test = preprocess_train_test(X_dev, y_dev, X_test_raw, y_test_raw, task_type)
    ex=ExperimentConfig(dataset=ds, random_state=seed, metric=meta['metric'], task_type=task_type, hpo_method='PROBE')
    cs=build_search_space(task_type=task_type, seed=split_seed)
    rv=train_model(RunJob(X_train=X_full,y_train=y_full,X_test=X_test,y_test=y_test,metric=meta['metric'],config=cfg,cs=cs,seed=seed,exp_config=ex,task_type=task_type))
    return rv

if __name__=='__main__':
    ds=sys.argv[1] if len(sys.argv)>1 else 'obesity'
    seed=int(sys.argv[2]) if len(sys.argv)>2 else 42
    run_dir=glob.glob(f'experiences/4.Baseline_Comparison_Results/runs/paper_30ds_3seeds_b100_qwen4_v9/CASH-CRS-KAMG-V9/{ds}/seed_{seed}/attempt_1/result')[0]
    fs=[f for f in glob.glob(run_dir+'/*.csv.gz') if not f.endswith('.final.csv.gz')]
    h=pd.read_csv(fs[0])
    h=h[h.status=='SUCCESS'].copy()
    h=h.sort_values('score')
    for i,row in h.head(5).iterrows():
        cfg=json.loads(row['config'])
        t=time.time(); rv=eval_cfg(ds,seed,cfg)
        print(f"rank {row.name} alg={cfg.get('__choice__')} val={row['score']:.6g} test={rv.default:.6g} acc={rv.accuracy:.6g} ll={rv.log_loss:.6g} r2={rv.r2:.6g} sec={time.time()-t:.1f}")
