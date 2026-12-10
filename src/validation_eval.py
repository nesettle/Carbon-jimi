# -*- coding: utf-8 -*-
'''Stage 7c: acceptance checks on the evaluation metrics (independent scipy recomputation) and on the independence
of the training-side predictions from the future records.'''
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import rankings as RK
from src import train_scores as TS
from src.validation_core import add, setup

SPOT = [('B_BiCM_MGPS', 150, 'log_EBGM', 'T2_BiCM_EB'), ('A_BiCM_SG', 50, 'log_EB05', 'T2_Simple_EB'),
        ('D_Simple_MGPS', 500, 'log_EB05', 'T2_Simple_c05'), ('C_Simple_SG', 150, 'log_EBGM', 'T2_BiCM_c05')]


def pick(df, **kw):
    m = np.ones(len(df), dtype=bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    return df[m]


def check_evaluation(cfg, out, rows):
    nm, ne, names = setup(cfg)
    s = json.load(open(out / 'evaluation_summary.json', encoding='utf-8'))
    got = (s['t2_rows'], s['popularity_rows'], s['affinity_seed_rows'], s['affinity_summary_rows'])
    na = s['t2_rows_not_ok'] + s['popularity_rows_not_ok'] + s['affinity_seed_rows_invalid']
    add(rows, 'metrics: row counts T2 384 / popularity 96 / affinity per seed 3840 / affinity summary 192, none NA', got == (384, 96, 3840, 192) and na == 0, got)
    m = json.load(open(out / 'evaluation_masks' / 'evaluation_masks.json', encoding='utf-8'))
    cp, cd = m['common_pairs'], m['candidates']
    ok = (cp['n'], cp['MM'], cp['MN'], cp['NN']) == (351, 190, 140, 21) and cd['5M']['n_common'] == cd['5M']['n_total'] == 15504 and cd['4M1X']['n_common'] == cd['4M1X']['n_total'] == 33915 and not m['seed_lists_below_min_partners']
    add(rows, 'evaluation ids: 351 common pairs (190 / 140 / 21), all 15,504 and 33,915 candidates common, no short seed list', ok, 'id hashes %s / %s / %s' % (cp['sha256'][:8], cd['5M']['sha256'][:8], cd['4M1X']['sha256'][:8]))
    aff = pd.read_csv(out / 'affinity_summary.csv')
    add(rows, 'affinity: 20 common seed lists in every MM and MN summary row (at least 4 partners each)', bool((aff['n_common_lists'] == 20).all() and (aff['n_excluded_lists'] == 0).all()), 'summary rows %d' % len(aff))
    long = pd.read_csv(out / 'pair_scores_train_long.csv')
    pt = pd.read_csv(out / 'pair_targets_future_long.csv')
    t2 = pd.read_csv(out / 'metrics_t2_spearman.csv')
    pop = pd.read_csv(out / 'popularity_correlation.csv')
    ps = pd.read_csv(out / 'affinity_per_seed.csv')
    _, _, kind = B.pair_arrays(ne, nm)
    edges = {'5M': K.build_5m(nm, ne)[1], '4M1X': K.build_4m1x(nm, ne)[1]}
    base = pick(long, method_id='A_BiCM_SG', shape_cap=150).sort_values('pair_id')
    H = np.log(base['n_i_train'].to_numpy(float)) + np.log(base['n_j_train'].to_numpy(float))
    w_t, w_p = 0.0, 0.0
    for mid, cap, st, tid in SPOT:
        s_ = pick(long, method_id=mid, shape_cap=cap).sort_values('pair_id')[st].to_numpy(float)
        T = pick(pt, target_id=tid).sort_values('pair_id')['T2'].to_numpy(float)
        for cat in ('MM', 'MN', '5M', '4M1X'):
            if cat in ('MM', 'MN'):
                sel = kind == cat
                a, b, h = s_[sel], T[sel], H[sel]
            else:
                a, b, h = s_[edges[cat]].mean(1), T[edges[cat]].mean(1), H[edges[cat]].mean(1)
            row_t = pick(t2, category=cat, target_id=tid, method_id=mid, shape_cap=cap, score_type=st)['rho'].iloc[0]
            row_p = pick(pop, category=cat, method_id=mid, shape_cap=cap, score_type=st)['rho'].iloc[0]
            w_t = max(w_t, abs(spearmanr(a, b)[0] - row_t))
            w_p = max(w_p, abs(spearmanr(a, h)[0] - row_p))
    add(rows, 'metrics: T2 Spearman recomputed with scipy.stats.spearmanr (average ranks) for 4 configurations x MM/MN/5M/4M1X', w_t <= 1e-6, 'max deviation %.3g' % w_t)
    add(rows, 'metrics: training-popularity correlation recomputed the same way, popularity from training counts only', w_p <= 1e-6, 'max deviation %.3g' % w_p)
    pidm = K.pair_id_matrix(ne)
    s_ = pick(long, method_id='B_BiCM_MGPS', shape_cap=150).sort_values('pair_id')['log_EBGM'].to_numpy(float)
    T = pick(pt, target_id='T2_BiCM_EB').sort_values('pair_id')['T2'].to_numpy(float)
    w_a = 0.0
    for cat in ('MM', 'MN'):
        vals = []
        for mi in range(nm):
            part = [a for a in range(nm) if a != mi] if cat == 'MM' else list(range(nm, ne))
            p = pidm[mi, part]
            ref = spearmanr(s_[p], T[p])[0]
            row = pick(ps, category=cat, target_id='T2_BiCM_EB', method_id='B_BiCM_MGPS', shape_cap=150, score_type='log_EBGM', seed_metal=names[mi])['rho'].iloc[0]
            w_a = max(w_a, abs(ref - row))
            vals.append(ref)
        macro = pick(aff, category=cat, target_id='T2_BiCM_EB', method_id='B_BiCM_MGPS', shape_cap=150, score_type='log_EBGM')['affinity_macro'].iloc[0]
        w_a = max(w_a, abs(float(np.mean(vals)) - macro))
    add(rows, 'metrics: per-seed affinity and the equal-weight macro average recomputed independently (MM and MN, 20 seeds each)', w_a <= 1e-6, 'max deviation %.3g' % w_a)


def check_independence(cfg, out, rows):
    rec = data_io.load_records(cfg)
    _, future = data_io.split_masks(cfg, rec['year'])
    junk = rec['X'].copy()
    junk[future] = np.random.default_rng(7).integers(0, 2, size=junk[future].shape)
    changed = int((junk[future] != rec['X'][future]).sum())
    orig = data_io.load_records
    with tempfile.TemporaryDirectory() as tmp:
        cfg2 = dict(cfg)
        cfg2['project_root'] = tmp
        p = Path(tmp) / 'cfg.yaml'
        p.write_text(yaml.safe_dump(cfg2, allow_unicode=True), encoding='utf-8')
        data_io.load_records = lambda c: dict(rec, X=junk)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                TS.run_predict(str(p))
                RK.run_rankings(str(p))
        finally:
            data_io.load_records = orig
        res = Path(tmp) / 'results'
        t_new = json.load(open(res / 'train_output_hashes.json', encoding='utf-8'))
        t_old = json.load(open(out / 'train_output_hashes.json', encoding='utf-8'))
        m_new = pd.read_csv(res / 'rankings' / 'ranking_manifest.csv')
        m_old = pd.read_csv(out / 'rankings' / 'ranking_manifest.csv')
        same_t = t_new == t_old
        same_r = len(m_new) == len(m_old) and bool((m_new['sha256'].to_numpy() == m_old['sha256'].to_numpy()).all())
    add(rows, 'isolation: replacing the content of all 2025+ records by random 0/1 changes neither the training outputs nor the 48 ranking files (SHA-256)', same_t and same_r and changed > 0, 'future cells changed %d, training files identical %s, ranking files identical %s' % (changed, same_t, same_r))
