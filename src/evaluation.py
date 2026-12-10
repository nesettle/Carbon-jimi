# -*- coding: utf-8 -*-
'''Stage 6a: shared evaluation helpers, T2 Spearman and training-popularity correlation (MM, MN, 5M, 4M1X).

Source mapping: C1 evaluate / _corr (rank-based Spearman). Changes: one common pair/candidate id set shared by every
method, the same ten-edge index for scores, targets and popularity, average ranks for ties, NaN with a reason instead of 0.
The runner that wires these functions together is src/run_evaluation.py.
'''
import hashlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src import candidates as K

METHODS = ['A_BiCM_SG', 'B_BiCM_MGPS', 'C_Simple_SG', 'D_Simple_MGPS']
SCORES = ['log_EBGM', 'log_EB05']
CATS = ['MM', 'MN', '5M', '4M1X']
TARGET_IDS = ['T2_BiCM_EB', 'T2_Simple_EB', 'T2_BiCM_c05', 'T2_Simple_c05']
WINDOW = 'future_2025plus_incl2027'


def spearman(a, b):
    a = np.round(np.asarray(a, dtype=float), 12)
    b = np.round(np.asarray(b, dtype=float), 12)
    if a.shape != b.shape:
        raise ValueError('score and target must be aligned by id')
    m = np.isfinite(a) & np.isfinite(b)
    n = int(m.sum())
    if n < 3:
        return np.nan, n, 'fewer than 3 valid items'
    ra, rb = rankdata(a[m]), rankdata(b[m])
    if ra.min() == ra.max():
        return np.nan, n, 'constant prediction'
    if rb.min() == rb.max():
        return np.nan, n, 'constant target'
    return float(np.corrcoef(ra, rb)[0, 1]), n, ''


def id_hash(ids):
    return hashlib.sha256(','.join(str(int(i)) for i in ids).encode('ascii')).hexdigest()


def by_pair(df, col):
    '''dict keyed by (method_id, shape_cap) -> array aligned to pair_id 0..350'''
    d = {}
    for (m, cap), g in df.groupby(['method_id', 'shape_cap']):
        g = g.sort_values('pair_id')
        if not np.array_equal(g['pair_id'].to_numpy(), np.arange(len(g))):
            raise ValueError('pair ids misaligned')
        d[(m, int(cap))] = g[col].to_numpy(float)
    return d


def target_arrays(tg):
    d = {}
    for t, g in tg.groupby('target_id'):
        g = g.sort_values('pair_id')
        if not np.array_equal(g['pair_id'].to_numpy(), np.arange(len(g))):
            raise ValueError('pair ids misaligned in targets')
        d[t] = g['T2'].to_numpy(float)
    return d


def common_pair_mask(train_eligible, T):
    ok = np.asarray(train_eligible, bool).copy()
    for t in T.values():
        ok &= np.isfinite(t)
    return ok


def t2_and_popularity(S, T, pm, te, H, kind, cand, cmask, ctrain, scores=None):
    '''S: {score: {(method, cap): pair scores}}; cand: {task: (elems, edges)}; returns (T2 rows, popularity rows).
    scores defaults to SCORES (log_EBGM, log_EB05); the supplementary baselines pass their own score label.'''
    TC = {(tid, task): K.edge_mean(T[tid], e[1]) for tid in T for task, e in cand.items()}
    t_rows, p_rows = [], []
    for score in (SCORES if scores is None else scores):
        for (mid, cap), s in S[score].items():
            cs = {task: K.edge_mean(s, e[1]) for task, e in cand.items()}
            for cat in CATS:
                if cat in ('MM', 'MN'):
                    sel_t = pm & (kind == cat)
                    sel_p = te & (kind == cat)
                    rh, nh, wh = spearman(s[sel_p], H[sel_p])
                else:
                    sel_t = None
                    hc = K.edge_mean(H, cand[cat][1])
                    rh, nh, wh = spearman(cs[cat][ctrain[cat]], hc[ctrain[cat]])
                p_rows.append({'method_id': mid, 'shape_cap': cap, 'score_type': score, 'category': cat,
                               'popularity_definition': 'log n_i + log n_j from training counts only; mean over ten edges for candidates',
                               'n': nh, 'rho': rh, 'status': wh or 'ok'})
                for tid in T:
                    if sel_t is not None:
                        r, n, why = spearman(s[sel_t], T[tid][sel_t])
                    else:
                        cm = cmask[cat]
                        r, n, why = spearman(cs[cat][cm], TC[(tid, cat)][cm])
                    t_rows.append({'window': WINDOW, 'target_id': tid, 'method_id': mid, 'shape_cap': cap,
                                   'score_type': score, 'category': cat, 'n': n, 'rho': r, 'status': why or 'ok'})
    return pd.DataFrame(t_rows), pd.DataFrame(p_rows)
