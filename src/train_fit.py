# -*- coding: utf-8 -*-
'''Stage 3a: training-window backgrounds, background acceptance checks and the 12 bounded prior fits.

Source mapping: C1 null_bicm / null_simple and C4 pair_stats (via backgrounds.py); C2 / C6 prior fitting (via gamma_models.py).
Each (background x prior kind x shape cap) is fitted separately on the same eligible pair pool. The cap ladder is fitted
in ascending order and the previous optimum is added as a warm start, so the nested-bound likelihood must not worsen.
'''
import json

import numpy as np

from src import backgrounds as B
from src import gamma_models as G

BGS = ('bicm', 'simple')
KINDS = ('single', 'double')
PAIR_TYPES = ('MM', 'MN', 'NN')


def window_backgrounds(X, nm, bc):
    ne = X.shape[1]
    pi, pj, kind = B.pair_arrays(ne, nm)
    C = B.cooccurrence(X)
    Es = B.simple_background(X)
    Eb, P, fits = B.bicm_background(X, nm, bc['bicm_tol'], bc['bicm_max_iter'])
    return {'pi': pi, 'pj': pj, 'kind': kind, 'n': X.sum(0), 'N': int(len(X)), 'c': C[pi, pj].astype(float),
            'E': {'bicm': Eb[pi, pj], 'simple': Es[pi, pj]}, 'diag': B.bicm_diagnostics(X, nm, Eb, P, fits)}


def check_background(d, bc):
    bad = []
    if not (d['converged_M'] and d['converged_X']):
        bad.append('BiCM not converged')
    if d['row_resid_max'] > bc['row_degree_residual_max']:
        bad.append('row degree residual %.3g' % d['row_resid_max'])
    if d['col_resid_max_std'] > bc['col_degree_residual_max']:
        bad.append('column degree residual %.3g' % d['col_resid_max_std'])
    for t in PAIR_TYPES:
        if d['pair_total_%s_rel_resid' % t] > bc['pair_total_residual_max']:
            bad.append('pair total ' + t)
    if not (d['all_finite'] and d['symmetric']):
        bad.append('E not finite or not symmetric')
    if bad:
        raise RuntimeError('background check failed: ' + '; '.join(bad))


def diag_rows(window, win, ok):
    c, kind = win['c'], win['kind']
    rows = []
    for bg in BGS:
        e = win['E'][bg]
        r = {'window': window, 'background': bg, 'n_records': win['N'], 'n_pairs': int(len(c)),
             'n_eligible': int(ok.sum()), 'n_C_zero_pairs': int((c == 0).sum()), 'min_E': float(e.min()),
             'n_E_zero': int((e == 0).sum()),
             'n_C_above_min_n': int((c > np.minimum(win['n'][win['pi']], win['n'][win['pj']])).sum())}
        for t in PAIR_TYPES:
            r['sumC_' + t] = float(c[kind == t].sum())
            r['sumE_' + t] = float(e[kind == t].sum())
        if bg == 'bicm':
            r.update(win['diag'])
        rows.append(r)
    return rows


def fit_configs(win, ok, pc):
    c = win['c'][ok]
    caps = sorted(pc['shape_caps'])
    seed0 = pc['optimizer']['base_seed']
    starts, summary, priors = [], [], {}
    for bi, bg in enumerate(BGS):
        e = win['E'][bg][ok]
        for ki, kind in enumerate(KINDS):
            fit = G.fit_single if kind == 'single' else G.fit_double
            warm, prev_nll = [], None
            for ci, amax in enumerate(caps):
                res, recs = fit(c, e, amax, pc, seed0 + 1000 * bi + 100 * ki + ci, extra=warm)
                nested = prev_nll is None or res['nll'] <= prev_nll + 1e-6
                if not nested:
                    print('WARNING nested-bound likelihood worsened:', bg, kind, amax, res['nll'], prev_nll)
                warm, prev_nll = [res['x_log']], res['nll']
                for r in recs:
                    starts.append({'window': 'train', 'background': bg, 'prior_kind': kind, 'shape_cap': amax,
                                   'start_id': r['start_id'], 'x0_log': json.dumps(r['x0']), 'x_log': json.dumps(r['x']),
                                   'nll': r['nll'], 'success': r['success'], 'nit': r['nit'], 'message': r['message'],
                                   'selected': r['start_id'] == res['best_start']})
                row = {k: v for k, v in res.items() if k != 'x_log'}
                row.update(window='train', background=bg, prior_kind=kind, shape_cap=amax, nested_nll_ok=bool(nested),
                           x_log=json.dumps(res['x_log']))
                summary.append(row)
                priors[(bg, kind, amax)] = G.as_prior(res)
    return starts, summary, priors
