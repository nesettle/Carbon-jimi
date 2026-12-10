# -*- coding: utf-8 -*-
'''Acidic-electrolyte subset (4,758 of the 7,890 records), 5M only.

Methods: BiCM background x {single Gamma (A), two-Gamma MGPS (B)} at shape cap 150 (fitted through the cap ladder
50 -> 150 as in the main run) x {log_EBGM, log_EB05}. Baselines: pure popularity and the reduced paper cosine.
Metrics: T2 Spearman against T2_BiCM_EB rebuilt on the evaluation part, and Spearman with training popularity
(H = log n_i + log n_j from training counts, ten-edge mean for candidates).
Validations: time split (train <= 2024, evaluate >= 2025) and DOI-grouped 10-fold cross-validation.
Writes only to results/acid_subset/.  Run from the project root:  python scripts/acid_subset.py
'''
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import evaluation as EV
from src import posterior_scores as PS
from src.future_targets import build_targets
from src.train_fit import check_background, fit_configs, window_backgrounds
from split_experiments import baseline_matrices, doi_clusters
from cv10 import group_folds

ACID = Path('C:/Users/lbwnb/Desktop/7890中仅含酸性的数据.xlsx')
OUT = ROOT / 'results' / 'acid_subset'
CAP = 150
METHODS = {'A_BiCM_SG': 'single', 'B_BiCM_MGPS': 'double'}
TARGET = 'T2_BiCM_EB'


def load_acid(cfg):
    d = pd.read_excel(ACID, sheet_name='Sheet1')
    main = pd.read_excel(cfg['input']['path'], sheet_name=cfg['input']['sheet'])
    el = cfg['elements']
    names = list(el['metals']) + list(el['nonmetals'])
    cols = [el['column_prefix'] + e for e in names]
    if d['筛后记录ID'].duplicated().any() or not d['筛后记录ID'].isin(main['筛后记录ID']).all():
        raise ValueError('acid table is not a duplicate-free subset of the 7,890-record table')
    ref = main.set_index('筛后记录ID').loc[d['筛后记录ID'], cols].to_numpy()
    if not (ref == d[cols].to_numpy()).all():
        raise ValueError('element columns differ from the main table')
    X = d[cols].to_numpy(dtype=np.int64)
    if not np.isin(X, [0, 1]).all():
        raise ValueError('element columns are not 0/1')
    year = pd.to_numeric(d['年份'], errors='raise').to_numpy(dtype=np.int64)
    meta = d[['筛后记录ID', 'DOI']].copy()
    return X, year, meta, names, len(el['metals'])


def evaluate(Xtr, Xev, nm, cfg, edges):
    pc, bc, fc = cfg['prediction'], cfg['background'], cfg['future_targets']
    tr = window_backgrounds(Xtr, nm, bc)
    check_background(tr['diag'], bc)
    ok, _ = B.eligibility(tr['c'], tr['E'])
    pcx = dict(pc)
    pcx['shape_caps'] = [50, CAP]
    _, _, priors = fit_configs(tr, ok, pcx)
    scores = {}
    for mid, pk in METHODS.items():
        s = PS.score_pairs(tr['c'][ok], tr['E']['bicm'][ok], priors[('bicm', pk, CAP)], pc['eb05_quantile'])
        if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
            raise RuntimeError('EB05 root finding failed for ' + mid)
        for sc, key in (('log_EBGM', 'log_ebgm'), ('log_EB05', 'log_eb05')):
            v = np.full(len(ok), np.nan)
            v[ok] = s[key]
            scores[(mid, sc)] = v
    bl = baseline_matrices(Xtr, nm)
    for name in ('BL_Popularity', 'BL_PaperCosine'):
        v = bl[name][tr['pi'], tr['pj']].astype(float)
        v[~np.isfinite(v)] = np.nan
        scores[(name, 'raw')] = v
    n = Xtr.sum(0).astype(float)
    with np.errstate(divide='ignore'):
        H = np.log(n[tr['pi']]) + np.log(n[tr['pj']])
    ev = window_backgrounds(Xev, nm, bc)
    check_background(ev['diag'], bc)
    okev, _ = B.eligibility(ev['c'], ev['E'])
    pcf = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'], 'optimizer': pc['optimizer']}
    T, fsum, _ = build_targets(ev, okev, fc, pcf)
    t2 = T[TARGET]
    pm = ok & np.isfinite(t2)
    cm = pm[edges].all(1)
    ctrain = ok[edges].all(1)
    t2c, hc = K.edge_mean(t2, edges), K.edge_mean(H, edges)
    rows = []
    for (mid, sc), v in scores.items():
        cs = K.edge_mean(v, edges)
        rt, nt, wt = EV.spearman(cs[cm], t2c[cm])
        rp, npop, wp = EV.spearman(cs[ctrain], hc[ctrain])
        rows.append({'method_id': mid, 'score_type': sc, 't2_bicm_eb_rho': rt, 'n_t2': nt, 'popularity_rho': rp, 'n_pop': npop,
                     'status': (wt or 'ok') + '/' + (wp or 'ok')})
    fb = [r for r in fsum if r['background'] == 'bicm'][0]
    info = {'n_train': int(len(Xtr)), 'n_eval': int(len(Xev)), 'pairs_train_eligible': int(ok.sum()), 'pairs_common': int(pm.sum()),
            'candidates_t2': int(cm.sum()), 'candidates_pop': int(ctrain.sum()),
            'absent_in_train': int((Xtr.sum(0) == 0).sum()), 'absent_in_eval': int((Xev.sum(0) == 0).sum()),
            'train_prior_A_a': float(priors[('bicm', 'single', CAP)]['a']), 'train_prior_A_b': float(priors[('bicm', 'single', CAP)]['b']),
            'eval_prior_a': float(fb['a']), 'eval_prior_b': float(fb['b']),
            'iter_M': int(tr['diag']['iterations_M']), 'iter_X': int(tr['diag']['iterations_X'])}
    return rows, info


def main():
    t0 = time.time()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    X, year, meta, names, nm = load_acid(cfg)
    edges = K.build_5m(nm, len(names))[1]
    OUT.mkdir(parents=True, exist_ok=True)
    enc = {'index': False, 'encoding': 'utf-8-sig'}
    tr = year <= 2024
    rows, info = evaluate(X[tr], X[~tr], nm, cfg, edges)
    ts = pd.DataFrame(rows)
    ts.to_csv(OUT / 'time_split_5M.csv', float_format='%.12g', **enc)
    print('time split', info, '(%.0fs)' % (time.time() - t0), flush=True)
    clusters = doi_clusters(meta)
    fold = group_folds(clusters, 10, np.random.default_rng(cfg['prediction']['optimizer']['base_seed'] + 9000))
    cv_rows, cv_info = [], []
    for f in range(10):
        ev = fold == f
        if set(clusters[ev]) & set(clusters[~ev]):
            raise RuntimeError('a DOI group is split across folds')
        r, i = evaluate(X[~ev], X[ev], nm, cfg, edges)
        for x in r:
            x['fold'] = f
        cv_rows += r
        i['fold'] = f
        cv_info.append(i)
        print('fold', f, i, '(%.0fs)' % (time.time() - t0), flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(OUT / 'cv10_5M.csv', float_format='%.12g', **enc)
    pd.DataFrame([dict(info, split='time')] + [dict(i, split='cv10') for i in cv_info]).to_csv(OUT / 'splits_info.csv', **enc)
    g = cv.groupby(['method_id', 'score_type'])
    summ = pd.DataFrame({'t2_mean': g['t2_bicm_eb_rho'].mean(), 't2_sd': g['t2_bicm_eb_rho'].std(), 't2_min': g['t2_bicm_eb_rho'].min(),
                         't2_max': g['t2_bicm_eb_rho'].max(), 'pop_mean': g['popularity_rho'].mean(), 'pop_sd': g['popularity_rho'].std()}).reset_index()
    summ = summ.merge(ts[['method_id', 'score_type', 't2_bicm_eb_rho', 'popularity_rho']].rename(
        columns={'t2_bicm_eb_rho': 't2_time_split', 'popularity_rho': 'pop_time_split'}), on=['method_id', 'score_type'])
    summ.to_csv(OUT / 'summary_5M.csv', float_format='%.6g', **enc)
    with open(OUT / 'README.json', 'w', encoding='utf-8') as fh:
        json.dump({'input': str(ACID), 'input_sha256': hashlib.sha256(ACID.read_bytes()).hexdigest(), 'n_records': int(len(X)),
                   'year_column': '年份', 'methods': 'BiCM x {single Gamma, MGPS}, cap 150, log_EBGM and log_EB05',
                   'baselines': ['BL_Popularity', 'BL_PaperCosine (reduced, no carbon channel)'], 'task': '5M only',
                   'metrics': ['T2 Spearman vs T2_BiCM_EB rebuilt on the evaluation part', 'Spearman with training popularity'],
                   'validations': ['time split <=2024 / >=2025', 'DOI-grouped 10-fold CV (seed base+9000)'],
                   'main_results_modified': False}, fh, indent=1, ensure_ascii=False)
    print('done in %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
