# -*- coding: utf-8 -*-
'''Supplementary validation, 5M only: (1) DOI-cluster random 4:1 splits, (2) rolling time windows.

Every split repeats the full pipeline: training backgrounds, the four methods at shape cap 150 (fitted through the
cap ladder 50 -> 150 with the same seeds as the main run), the three baselines, the four T2 targets rebuilt on the
evaluation part with the main target code, and T2 Spearman over the 5M candidates whose ten edges are all scoreable.
Writes only to results/supplementary_splits/.
Run from the project root:  python scripts/split_experiments.py [--reps 100]
'''
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import evaluation as EV
from src import posterior_scores as PS
from src.future_targets import build_targets
from src.train_fit import check_background, fit_configs, window_backgrounds

METHODS = {'A_BiCM_SG': ('bicm', 'single'), 'B_BiCM_MGPS': ('bicm', 'double'),
           'C_Simple_SG': ('simple', 'single'), 'D_Simple_MGPS': ('simple', 'double')}
BASELINES = ('BL_PaperCosine', 'BL_BinaryCosine', 'BL_Popularity')
CAP = 150
OUT = ROOT / 'results' / 'supplementary_splits'
ROLLING = [(2016, 2017, 2018), (2018, 2019, 2020), (2020, 2021, 2022), (2022, 2023, 2024), (2024, 2025, 9999)]


def baseline_matrices(X, nm):
    '''Same formulas as src/baselines.py, but an element absent from the window gives NaN instead of an error.'''
    X = np.asarray(X, dtype=float)
    n = X.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        S = np.zeros((X.shape[1], X.shape[1]))
        for idx in (np.arange(nm), np.arange(nm, X.shape[1])):
            Bk = X[:, idx]
            nr = np.linalg.norm(Bk, axis=1, keepdims=True)
            U = np.divide(Bk, nr, out=np.zeros_like(Bk), where=nr > 0)
            cen = (X.T @ U) / n[:, None]
            S += cen @ cen.T
        C = X.T @ X
        lp = np.log(n)
        return {'BL_PaperCosine': S / 2.0, 'BL_BinaryCosine': C / np.sqrt(np.outer(n, n)), 'BL_Popularity': lp[:, None] + lp[None, :]}


def evaluate(Xtr, Xev, nm, cfg, edges):
    pc, bc, fc = cfg['prediction'], cfg['background'], cfg['future_targets']
    tr = window_backgrounds(Xtr, nm, bc)
    check_background(tr['diag'], bc)
    ok, _ = B.eligibility(tr['c'], tr['E'])
    pcx = dict(pc)
    pcx['shape_caps'] = [50, CAP]
    _, _, priors = fit_configs(tr, ok, pcx)
    scores = {}
    for mid, (bg, pk) in METHODS.items():
        s = PS.score_pairs(tr['c'][ok], tr['E'][bg][ok], priors[(bg, pk, CAP)], pc['eb05_quantile'])
        if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
            raise RuntimeError('EB05 root finding failed for ' + mid)
        for sc, key in (('log_EBGM', 'log_ebgm'), ('log_EB05', 'log_eb05')):
            v = np.full(len(ok), np.nan)
            v[ok] = s[key]
            scores[(mid, sc)] = v
    for name, M in baseline_matrices(Xtr, nm).items():
        v = M[tr['pi'], tr['pj']].astype(float)
        v[~np.isfinite(v)] = np.nan
        scores[(name, 'raw')] = v
    ev = window_backgrounds(Xev, nm, bc)
    check_background(ev['diag'], bc)
    okev, _ = B.eligibility(ev['c'], ev['E'])
    pcf = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'], 'optimizer': pc['optimizer']}
    T, _, _ = build_targets(ev, okev, fc, pcf)
    pm = EV.common_pair_mask(ok, T)
    cm = pm[edges].all(1)
    TC = {t: K.edge_mean(T[t], edges) for t in T}
    rows = []
    for (mid, sc), v in scores.items():
        cs = K.edge_mean(v, edges)
        for t in T:
            r, n, why = EV.spearman(cs[cm], TC[t][cm])
            rows.append({'method_id': mid, 'score_type': sc, 'target_id': t, 'n_candidates': n, 'rho': r, 'status': why or 'ok'})
    info = {'n_train': int(len(Xtr)), 'n_eval': int(len(Xev)), 'n_pairs_train_eligible': int(ok.sum()),
            'n_pairs_common': int(pm.sum()), 'n_5M_candidates_scored': int(cm.sum()),
            'absent_in_train': int((Xtr.sum(0) == 0).sum()), 'absent_in_eval': int((Xev.sum(0) == 0).sum())}
    return rows, info


def doi_clusters(meta):
    doi = meta['DOI'].astype('string').str.strip().str.lower()
    return np.array([d if isinstance(d, str) and d not in ('', 'nan', '<na>') else 'row_%d' % i for i, d in enumerate(doi.fillna(''))], dtype=object)


def random_split(clusters, rng, frac=0.2):
    uniq, inv, cnt = np.unique(clusters, return_inverse=True, return_counts=True)
    order = rng.permutation(len(uniq))
    take = np.zeros(len(uniq), dtype=bool)
    target, acc = frac * len(clusters), 0
    for g in order:
        if acc >= target:
            break
        take[g] = True
        acc += cnt[g]
    return take[inv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    rec = data_io.load_records(cfg)
    X, year, nm, names = rec['X'], rec['year'], rec['n_metal'], rec['names']
    edges = K.build_5m(nm, len(names))[1]
    if len(edges) != 15504:
        raise ValueError('unexpected 5M candidate count')
    OUT.mkdir(parents=True, exist_ok=True)
    enc = {'index': False, 'encoding': 'utf-8-sig'}

    roll_rows, roll_info = [], []
    for cut, lo, hi in ROLLING:
        tr, ev = year <= cut, (year >= lo) & (year <= hi)
        label = '<=%d -> %d-%s' % (cut, lo, 'later' if hi == 9999 else str(hi))
        try:
            rows, info = evaluate(X[tr], X[ev], nm, cfg, edges)
            for r in rows:
                r.update(window=label, train_cut=cut)
            roll_rows += rows
            info.update(window=label, status='ok')
        except Exception as exc:
            info = {'window': label, 'status': 'failed: %s' % exc, 'n_train': int(tr.sum()), 'n_eval': int(ev.sum())}
        roll_info.append(info)
        print('rolling', label, info, '(%.0fs)' % (time.time() - t0), flush=True)
    roll = pd.DataFrame(roll_rows)
    roll.to_csv(OUT / 'rolling_5M_t2.csv', float_format='%.12g', **enc)
    pd.DataFrame(roll_info).to_csv(OUT / 'rolling_windows_info.csv', **enc)

    main_t2 = pd.read_csv(ROOT / 'results' / 'metrics_t2_spearman.csv')
    main_t2 = main_t2[(main_t2.category == '5M') & (main_t2.shape_cap == CAP)][['method_id', 'score_type', 'target_id', 'rho']]
    base_t2 = pd.read_csv(ROOT / 'results' / 'baselines' / 'metrics_t2_spearman_baselines.csv')
    base_t2 = base_t2[base_t2.category == '5M'][['method_id', 'target_id', 'rho']].assign(score_type='raw')
    ref = pd.concat([main_t2, base_t2], ignore_index=True).rename(columns={'rho': 'rho_main_run'})
    last = roll[roll.train_cut == 2024].merge(ref, on=['method_id', 'score_type', 'target_id'], how='left')
    repro = float((last['rho'] - last['rho_main_run']).abs().max())
    print('reproduction of the main 5M T2 at cut 2024: max abs diff %.3g over %d rows' % (repro, len(last)), flush=True)

    clusters = doi_clusters(rec['meta'])
    rnd_rows, rnd_info = [], []
    for rep in range(args.reps):
        rng = np.random.default_rng(cfg['prediction']['optimizer']['base_seed'] + 7000 + rep)
        ev = random_split(clusters, rng)
        if any(len(set(clusters[ev]) & set(clusters[~ev])) for _ in [0]):
            raise RuntimeError('a DOI cluster is split across train and validation')
        try:
            rows, info = evaluate(X[~ev], X[ev], nm, cfg, edges)
            for r in rows:
                r['rep'] = rep
            rnd_rows += rows
            info.update(rep=rep, status='ok', eval_year_min=int(year[ev].min()), eval_year_max=int(year[ev].max()))
        except Exception as exc:
            info = {'rep': rep, 'status': 'failed: %s' % exc}
        rnd_info.append(info)
        if rep % 10 == 9:
            print('random reps done', rep + 1, '(%.0fs)' % (time.time() - t0), flush=True)
    rnd = pd.DataFrame(rnd_rows)
    rnd.to_csv(OUT / 'random_doi_split_5M_t2.csv', float_format='%.12g', **enc)
    pd.DataFrame(rnd_info).to_csv(OUT / 'random_doi_split_info.csv', **enc)

    g = rnd.groupby(['method_id', 'score_type', 'target_id'])['rho']
    summ = pd.DataFrame({'mean': g.mean(), 'sd': g.std(), 'p2.5': g.quantile(0.025), 'p97.5': g.quantile(0.975), 'n_reps': g.count()}).reset_index()
    summ = summ.merge(ref, on=['method_id', 'score_type', 'target_id'], how='left')
    summ.to_csv(OUT / 'random_doi_split_5M_summary.csv', float_format='%.6g', **enc)
    with open(OUT / 'README.json', 'w', encoding='utf-8') as f:
        json.dump({'scope': '5M only; four methods at shape cap 150 (log_EBGM, log_EB05) and three baselines; four T2 targets rebuilt on each evaluation part',
                   'random_split': 'DOI clusters (null DOI = own cluster) shuffled; clusters taken until 20%% of records are in validation; %d repetitions; all years pooled' % args.reps,
                   'rolling': [w[0] for w in ROLLING], 'rolling_eval': 'two years after the cut; the last window is 2025 and later (main split)',
                   'reproduction_max_abs_diff_cut2024': repro, 'main_results_modified': False}, f, indent=1, ensure_ascii=False)
    print('done in %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
