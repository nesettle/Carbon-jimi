# -*- coding: utf-8 -*-
'''Stage 6b: partner-ordering affinity (MM and MN separately, at least 4 valid partners, equal-weight macro average).

Source mapping: C5 seed_subsets / affinity. Changes: no support strata; the common valid seed list of each
(target, category) is shared by all 24 method x cap x score configurations; per-seed rho, validity reasons and list
counts are all written, nothing is silently dropped on one method only.
'''
import numpy as np
import pandas as pd

from src import candidates as K
from src.evaluation import SCORES, WINDOW, spearman


def partner_ids(n_metal, n_elem, cat):
    pid = K.pair_id_matrix(n_elem)
    out = {}
    for m in range(n_metal):
        partners = [a for a in range(n_metal) if a != m] if cat == 'MM' else list(range(n_metal, n_elem))
        out[m] = (np.array(partners), pid[m, partners])
    return out


def per_seed(S, T, pm, names, n_metal, n_elem, min_partners, scores=None):
    rows = []
    for cat in ('MM', 'MN'):
        part = partner_ids(n_metal, n_elem, cat)
        for tid in T:
            for score in (SCORES if scores is None else scores):
                for (mid, cap), s in S[score].items():
                    for m in range(n_metal):
                        partners, pids = part[m]
                        v = pm[pids]
                        nv = int(v.sum())
                        if nv < min_partners:
                            rho, why = np.nan, 'fewer than %d valid partners' % min_partners
                        else:
                            rho, _, why = spearman(s[pids[v]], T[tid][pids[v]])
                        rows.append({'window': WINDOW, 'target_id': tid, 'method_id': mid, 'shape_cap': cap,
                                     'score_type': score, 'category': cat, 'seed_metal': names[m],
                                     'n_partners_total': int(len(pids)), 'n_partners_valid': nv, 'rho': rho,
                                     'valid': bool(np.isfinite(rho)), 'reason': why or 'ok'})
    df = pd.DataFrame(rows)
    keys = ['target_id', 'category', 'seed_metal']
    df['in_common_list'] = df.groupby(keys)['valid'].transform('all')
    return df


def summarize(df, n_metal):
    cols = ['window', 'target_id', 'method_id', 'shape_cap', 'score_type', 'category']
    rows = []
    for key, g in df.groupby(cols):
        c = g[g['in_common_list']]
        r = dict(zip(cols, key))
        r.update(affinity_macro=float(c['rho'].mean()) if len(c) else np.nan, n_common_lists=int(len(c)),
                 n_valid_own=int(g['valid'].sum()), n_excluded_lists=int(n_metal - len(c)),
                 note='equal-weight macro average over seeds valid for every configuration of this target and category')
        rows.append(r)
    return pd.DataFrame(rows)
