#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Leave-one-target-out evaluation of similarity-weight models for CASH-CRS.

Objective: rank the *candidate source datasets* of a target correctly by how
well their best configs transfer (mean score_gain).  This mirrors what the
pipeline actually uses similarity for (Phase-1 source selection), unlike the
global Pearson r used by the historical fits.
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, '第18次结果数据', 'phase3_with_meta_features.csv')
ALL_MODELS = ['S_sim', 'first_OLS_All_Features', 'first_Ridge_1', 'first_Ridge_150',
              'first_Ridge_Pair', 'first_Ridge_Struct_38', 'first_Stacking_Feature']


def load():
    df = pd.read_csv(DATA)
    feat = [c for c in df.columns if c.startswith('diff_')]
    d = df.dropna(subset=['score_gain'])
    agg = d.groupby(['target_dataset_id', 'source_dataset']).agg(
        gain=('score_gain', 'mean'),
        gain_max=('score_gain', 'max'),
        avg_score=('avg_score', 'mean'),
        **{m: (m, 'first') for m in ALL_MODELS},
        **{f: (f, 'first') for f in feat},
    ).reset_index()
    agg = agg[agg.groupby('target_dataset_id').gain.transform('count') >= 5].reset_index(drop=True)
    return agg, feat


def standardize_within(g):
    """z-score gain within a target (scale-free ranking target)."""
    v = g.gain.values
    s = v.std()
    return (v - v.mean()) / (s if s > 1e-12 else 1.0)


def fit_within_ridge(Xtr, ytr, groups, alpha):
    """Fixed-effects Ridge: demean X and y within target, then ridge."""
    Xd = Xtr.astype(float).copy()
    yd = ytr.astype(float).copy()
    for g in np.unique(groups):
        m = groups == g
        Xd[m] -= Xd[m].mean(axis=0)
        yd[m] -= yd[m].mean()
    # scale features by global std to make alpha meaningful
    scale = Xd.std(axis=0)
    scale[scale < 1e-12] = 1.0
    Xs = Xd / scale
    r = Ridge(alpha=alpha, fit_intercept=False)
    r.fit(Xs, yd)
    return r.coef_ / scale


def fit_pairwise_logit(Xtr, ytr, groups, C=1.0, norm=True, max_pairs=200000, seed=0):
    rng = np.random.default_rng(seed)
    diffs, labels = [], []
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        if len(idx) < 2:
            continue
        Xg = Xtr[idx]
        yg = ytr[idx]
        ii, jj = np.triu_indices(len(idx), k=1)
        dy = yg[ii] - yg[jj]
        keep = np.abs(dy) > 1e-12
        ii, jj, dy = ii[keep], jj[keep], dy[keep]
        d = Xg[ii] - Xg[jj]
        diffs.append(d)
        labels.append((dy > 0).astype(float))
    D = np.vstack(diffs)
    y = np.concatenate(labels)
    if len(D) > max_pairs:
        sel = rng.choice(len(D), max_pairs, replace=False)
        D, y = D[sel], y[sel]
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=2000, solver='lbfgs')
    lr.fit(D, y)
    return lr.coef_.ravel()


def eval_scores(pairs, col):
    """Metrics for a model score column (higher = more similar)."""
    rs, top, hit, n = [], {1: [], 3: [], 5: []}, {3: [], 5: []}, 0
    for _, g in pairs.groupby('target_dataset_id'):
        if g[col].nunique() < 2 or g.gain.nunique() < 2:
            continue
        n += 1
        r = spearmanr(g[col], g.gain).correlation
        if not np.isnan(r):
            rs.append(r)
        order = g.sort_values(col, ascending=False).gain.values
        best = g.gain.max()
        for k in top:
            top[k].append(order[:k].mean())
        for k in (3, 5):
            hit[k].append(1.0 if np.isclose(order[:k].max(), best) else 0.0)
    return dict(n=n, within_r=float(np.mean(rs)),
                top1=float(np.mean(top[1])), top3=float(np.mean(top[3])),
                top5=float(np.mean(top[5])), hit3=float(np.mean(hit[3])),
                hit5=float(np.mean(hit[5])))


def main():
    pairs, feat = load()
    print(f'pairs={len(pairs)} targets={pairs.target_dataset_id.nunique()} features={len(feat)}')
    targets = sorted(pairs.target_dataset_id.unique())

    # baselines (fixed historical models, no CV needed -> scores already present)
    print('\n=== fixed historical models (full-data scores, optimistic) ===')
    base_res = {}
    for m in ALL_MODELS:
        base_res[m] = eval_scores(pairs, m)
        r = base_res[m]
        print(f'{m:26s} r={r["within_r"]:+.4f} top1={r["top1"]:+.4f} '
              f'top3={r["top3"]:+.4f} top5={r["top5"]:+.4f} hit3={r["hit3"]:.3f} hit5={r["hit5"]:.3f}')

    # oracle / random
    orc = {k: [] for k in (1, 3, 5)}
    rnd = {k: [] for k in (1, 3, 5)}
    for _, g in pairs.groupby('target_dataset_id'):
        o = np.sort(g.gain.values)[::-1]
        for k in orc:
            orc[k].append(o[:k].mean())
            rnd[k].append(g.gain.sample(min(k, len(g)), random_state=0).mean())
    print('\nORACLE  ' + ' '.join(f'top{k}={np.mean(v):+.4f}' for k, v in orc.items()))
    print('RANDOM  ' + ' '.join(f'top{k}={np.mean(v):+.4f}' for k, v in rnd.items()))

    # ---- LOOCV over targets ----
    Xall = pairs[feat].values.astype(float)
    yall = pairs.gain.values.astype(float)
    gall = pairs.target_dataset_id.values

    configs = []
    for alpha in [0.1, 1, 10, 100, 1000, 10000]:
        configs.append(('within_ridge', f'ridge_a{alpha}', dict(kind='ridge', alpha=alpha)))
    for C in [0.01, 0.1, 1.0, 10.0]:
        configs.append(('pair_logit', f'pairlogit_C{C}', dict(kind='pair', C=C)))
    # sparse: top-k features selected per fold by within-target |corr|
    for k in [10, 20, 40, 80]:
        configs.append(('within_ridge_top', f'ridge_top{k}_a10', dict(kind='ridge_top', alpha=10, k=k)))

    print('\n=== LOOCV (train on 96 targets, score held-out target) ===')
    results = {}
    for family, name, cfg in configs:
        pred = np.full(len(pairs), np.nan)
        for t in targets:
            te = gall == t
            tr = ~te
            Xtr, ytr, gtr = Xall[tr], yall[tr], gall[tr]
            if cfg['kind'] == 'ridge':
                w = fit_within_ridge(Xtr, ytr, gtr, cfg['alpha'])
                pred[te] = Xall[te] @ w
            elif cfg['kind'] == 'ridge_top':
                # select features by training-only within-target correlation
                Xd, yd = Xtr.copy(), ytr.copy()
                for g in np.unique(gtr):
                    m = gtr == g
                    Xd[m] -= Xd[m].mean(axis=0)
                    yd[m] -= yd[m].mean()
                sc = np.abs((Xd * yd[:, None]).sum(axis=0) /
                            (np.sqrt((Xd ** 2).sum(axis=0) * (yd ** 2).sum()) + 1e-12))
                sel = np.argsort(-sc)[:cfg['k']]
                w = fit_within_ridge(Xtr[:, sel], ytr, gtr, cfg['alpha'])
                pred[te] = Xall[te][:, sel] @ w
            else:
                w = fit_pairwise_logit(Xtr, ytr, gtr, C=cfg['C'])
                pred[te] = Xall[te] @ w
        pairs['_pred'] = pred
        res = eval_scores(pairs, '_pred')
        results[name] = res
        print(f'{name:20s} r={res["within_r"]:+.4f} top1={res["top1"]:+.4f} '
              f'top3={res["top3"]:+.4f} top5={res["top5"]:+.4f} hit3={res["hit3"]:.3f} hit5={res["hit5"]:.3f}')

    # save
    out = dict(pairs=len(pairs), targets=len(targets), features=len(feat),
               baselines=base_res,
               oracle={str(k): float(np.mean(v)) for k, v in orc.items()},
               random={str(k): float(np.mean(v)) for k, v in rnd.items()},
               loocv=results)
    with open('rank_eval_results.json', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('\nwrote rank_eval_results.json')


if __name__ == '__main__':
    main()
