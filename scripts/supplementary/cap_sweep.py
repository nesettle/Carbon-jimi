# -*- coding: utf-8 -*-
'''Wider shape-cap sweep for the two-Gamma methods (B: BiCM + MGPS, D: independence + MGPS).

Re-fits the two-Gamma prior on the training window at caps 50 ... 1e6 and an effectively unbounded cap (1e9),
in ascending order with warm starts, scores all pairs, aggregates 5M / 4M1X candidates, and compares each cap with
the reference cap 150 (rank Spearman, top-20 overlap) and with the four fixed future T2 targets.
Writes only to results/cap_sweep/; the main result files are read, never written.
Run from the project root:  python scripts/cap_sweep.py
'''
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import evaluation as EV
from src import gamma_models as G
from src import posterior_scores as PS
from src.train_fit import check_background, window_backgrounds

CAPS = [50, 150, 500, 1000, 5000, 10000, 100000, 1000000, 1e9]
CAP_LABEL = {1e9: 'none(1e9)'}
REF = 150
METHODS = {'B_BiCM_MGPS': 'bicm', 'D_Simple_MGPS': 'simple'}
OUT = ROOT / 'results' / 'cap_sweep'


def label(cap):
    return CAP_LABEL.get(cap, str(int(cap)))


def top_overlap(a, b, k=20):
    return len(set(np.argsort(-a, kind='stable')[:k]) & set(np.argsort(-b, kind='stable')[:k])) / k


def main():
    t0 = time.time()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    rec = data_io.load_records(cfg)
    train, _ = data_io.split_masks(cfg, rec['year'])
    X, nm, names = rec['X'][train], rec['n_metal'], rec['names']
    ne = len(names)
    pc, bc = cfg['prediction'], cfg['background']
    win = window_backgrounds(X, nm, bc)
    check_background(win['diag'], bc)
    ok, _ = B.eligibility(win['c'], win['E'])
    c = win['c'][ok]
    main_fit = pd.read_csv(ROOT / 'results' / 'fit_summary_train.csv')
    long = pd.read_csv(ROOT / 'results' / 'pair_scores_train_long.csv')
    T = EV.target_arrays(pd.read_csv(ROOT / 'results' / 'pair_targets_future_long.csv'))
    pm = EV.common_pair_mask(ok, T)
    cand = {'5M': K.build_5m(nm, ne), '4M1X': K.build_4m1x(nm, ne)}
    cmask = {t: pm[e[1]].all(1) for t, e in cand.items()}
    TC = {(tid, t): K.edge_mean(T[tid], e[1]) for tid in T for t, e in cand.items()}
    kind = win['kind']

    fits, pair_rows, metric_rows, rank_rows = [], [], [], []
    for mid, bg in METHODS.items():
        e = win['E'][bg][ok]
        bi = 0 if bg == 'bicm' else 1
        warm = []
        scores = {}
        for ci, cap in enumerate(CAPS):
            seed = pc['optimizer']['base_seed'] + 1000 * bi + 100 * 1 + ci
            res, recs = G.fit_double(c, e, cap, pc, seed, extra=warm)
            warm = [res['x_log']]
            s = PS.score_pairs(c, e, G.as_prior(res), pc['eb05_quantile'])
            if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
                raise RuntimeError('EB05 root finding failed: %s cap %s' % (mid, label(cap)))
            row = {k: v for k, v in res.items() if k != 'x_log'}
            row.update(method_id=mid, background=bg, shape_cap=label(cap), cap_value=float(cap),
                       ebgm_gt_eb05_violations=int((s['log_eb05'] > s['log_ebgm'] + 1e-12).sum()),
                       min_eb05_cdf_resid=float(s['cdf_resid'].max()))
            if cap in (50, 150, 500):
                ref = main_fit[(main_fit.background == bg) & (main_fit.prior_kind == 'double') & (main_fit.shape_cap == cap)].iloc[0]
                row['main_nll'] = float(ref['nll'])
                row['nll_minus_main'] = float(res['nll'] - ref['nll'])
                mrow = long[(long.method_id == mid) & (long.shape_cap == cap) & long.eligible].sort_values('pair_id')
                row['max_abs_ebgm_diff_vs_main'] = float(np.abs(mrow['log_EBGM'].to_numpy() - s['log_ebgm']).max())
                row['max_abs_eb05_diff_vs_main'] = float(np.abs(mrow['log_EB05'].to_numpy() - s['log_eb05']).max())
            fits.append(row)
            full = {}
            for sc, key in (('log_EBGM', 'log_ebgm'), ('log_EB05', 'log_eb05')):
                v = np.full(len(ok), np.nan)
                v[ok] = s[key]
                full[sc] = v
                pair_rows.append(pd.DataFrame({'method_id': mid, 'shape_cap': label(cap), 'score_type': sc,
                                               'pair_id': np.arange(len(ok)), 'pair_kind': kind, 'value': v}))
            scores[cap] = full
            print('%-14s cap %-10s nll %.4f a2 %.4g w2 %.4f mean2 %.4f cv2 %.4f a2_at_hi %s  (%.0fs)' % (
                mid, label(cap), res['nll'], res['a2'], 1 - res['w'], res['mean2'], res['cv2'], res['a2_at_hi'], time.time() - t0))

        for sc in ('log_EBGM', 'log_EB05'):
            ref_pair = scores[REF][sc]
            ref_cand = {t: K.edge_mean(ref_pair, e[1]) for t, e in cand.items()}
            for cap in CAPS:
                p = scores[cap][sc]
                for cat in ('MM', 'MN'):
                    sel = pm & (kind == cat)
                    for tid in T:
                        r, n, why = EV.spearman(p[sel], T[tid][sel])
                        metric_rows.append({'method_id': mid, 'score_type': sc, 'shape_cap': label(cap), 'cap_value': float(cap),
                                            'category': cat, 'target_id': tid, 'n': n, 'rho': r})
                    rr = EV.spearman(p[sel], ref_pair[sel])[0]
                    rank_rows.append({'method_id': mid, 'score_type': sc, 'shape_cap': label(cap), 'cap_value': float(cap),
                                      'category': cat, 'rank_spearman_vs_cap150': rr,
                                      'top20_overlap_vs_cap150': top_overlap(np.where(sel, p, -np.inf), np.where(sel, ref_pair, -np.inf)),
                                      'max_abs_score_diff_vs_cap150': float(np.nanmax(np.abs(p[sel] - ref_pair[sel])))})
                for t, e in cand.items():
                    cs = K.edge_mean(p, e[1])
                    cm = cmask[t]
                    for tid in T:
                        r, n, why = EV.spearman(cs[cm], TC[(tid, t)][cm])
                        metric_rows.append({'method_id': mid, 'score_type': sc, 'shape_cap': label(cap), 'cap_value': float(cap),
                                            'category': t, 'target_id': tid, 'n': n, 'rho': r})
                    a, b = cs[cm], ref_cand[t][cm]
                    rank_rows.append({'method_id': mid, 'score_type': sc, 'shape_cap': label(cap), 'cap_value': float(cap),
                                      'category': t,
                                      'rank_spearman_vs_cap150': float(np.corrcoef(rankdata(np.round(a, 12)), rankdata(np.round(b, 12)))[0, 1]),
                                      'top20_overlap_vs_cap150': top_overlap(a, b),
                                      'max_abs_score_diff_vs_cap150': float(np.abs(a - b).max()),
                                      'top1_candidate_index': int(np.argmax(a))})

    OUT.mkdir(parents=True, exist_ok=True)
    enc = {'index': False, 'encoding': 'utf-8-sig'}
    pd.DataFrame(fits).to_csv(OUT / 'fit_by_cap.csv', **enc)
    pd.DataFrame(rank_rows).to_csv(OUT / 'rank_vs_cap150.csv', **enc)
    pd.DataFrame(metric_rows).to_csv(OUT / 't2_by_cap.csv', float_format='%.12g', **enc)
    pd.concat(pair_rows, ignore_index=True).to_csv(OUT / 'pair_scores_by_cap.csv', float_format='%.12g', **enc)
    with open(OUT / 'README.json', 'w', encoding='utf-8') as f:
        json.dump({'purpose': 'wider shape-cap sensitivity for the two-Gamma methods B and D (training window, ascending caps, warm starts)',
                   'caps': [label(c_) for c_ in CAPS], 'reference_cap': REF,
                   'note': 'none(1e9) uses a cap of 1e9 as an effectively unbounded shape; single-Gamma methods are not refitted because their shape never reaches a bound',
                   'main_results_modified': False}, f, indent=1, ensure_ascii=False)
    print('done in %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
