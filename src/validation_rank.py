# -*- coding: utf-8 -*-
'''Stage 7b: acceptance checks on candidates, the 48 rankings and the future targets.'''
import json

import numpy as np
import pandas as pd
from scipy.special import digamma

from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import evaluation as EV
from src.validation_core import add, setup

COL = {'logEBGM': 'log_EBGM', 'logEB05': 'log_EB05'}


def edges_of(nm, ne):
    return {'5M': K.build_5m(nm, ne)[1], '4M1X': K.build_4m1x(nm, ne)[1]}


def check_rankings(cfg, out, rows):
    nm, ne, names = setup(cfg)
    cc = cfg['candidates']
    exp = {'5M': cc['expected_5M_count'], '4M1X': cc['expected_4M1X_count']}
    man = pd.read_csv(out / 'rankings' / 'ranking_manifest.csv')
    per = man.groupby('task').size().to_dict()
    add(rows, 'rankings: 48 full ranking files, 24 per task', len(man) == 48 and per == {'4M1X': 24, '5M': 24}, per)
    full = all(int(r['n_rows']) == exp[r['task']] and int(r['n_valid']) == int(r['n_rows']) for _, r in man.iterrows())
    add(rows, 'rankings: 15,504 (5M) and 33,915 (4M1X) rows per file, every candidate scoreable', full, exp)
    meta = json.load(open(out / 'candidate_index_hash.json', encoding='utf-8'))
    add(rows, 'candidates: counts, five distinct elements, no duplicates, ten distinct edges inside each candidate, 6 MM + 4 MN for 4M1X', all(all(v['checks'].values()) for v in meta.values()), {t: v['n'] for t, v in meta.items()})
    dev = float(man['weight_check_max_abs'].max())
    add(rows, 'rankings: 4M1X score equals 0.6 x MM mean + 0.4 x MN mean (max deviation <= 1e-12)', dev <= 1e-12, '%.2g' % dev)
    _, _, kind = B.pair_arrays(ne, nm)
    E = edges_of(nm, ne)
    ex = K.edge_mean(np.where(kind == 'MM', 1.0, 0.0), E['4M1X'])
    add(rows, 'candidates: hand example (six MM scores 1, four MN scores 0) gives 0.6 for every 4M1X candidate, not 0.2', bool(np.allclose(ex, 0.6)), 'min %.3f max %.3f' % (ex.min(), ex.max()))
    long = pd.read_csv(out / 'pair_scores_train_long.csv')
    pidx = pd.read_csv(out / 'pair_index.csv')
    pid = {'%s-%s' % (a, b): int(p) for a, b, p in zip(pidx['element_i'], pidx['element_j'], pidx['pair_id'])}
    w_sc, w_name, bad_order = 0.0, 0, 0
    for _, r in man.iterrows():
        g = long[(long['method_id'] == r['method_id']) & (long['shape_cap'] == r['shape_cap'])].sort_values('pair_id')
        s = g[COL[r['score_type']]].to_numpy(float)
        df = pd.read_csv(out / r['file'])
        i = df['candidate_id'].str.split('_').str[1].astype(int).to_numpy()
        sc = s[E[r['task']]]
        w_sc = max(w_sc, float(np.abs(df['score_log_mean'].to_numpy() - sc.mean(1)[i]).max()), float(np.abs(df['weakest_pair_log_score'].to_numpy() - sc.min(1)[i]).max()))
        named = s[[pid[n] for n in df['weakest_pair']]]
        w_name += int((np.abs(named - df['weakest_pair_log_score'].to_numpy()) > 1e-9).sum())
        d = df.sort_values('display_order')['score_log_mean'].to_numpy()
        bad_order += int((np.diff(np.round(d, 9)) > 1e-9).sum())
    add(rows, 'rankings: all 48 files recomputed from the training pair scores (mean of ten log scores, weakest-edge score)', w_sc <= 1e-9, 'max deviation %.3g' % w_sc)
    add(rows, 'rankings: the named weakest pair carries the stated weakest score, and display order is non-increasing in score', w_name == 0 and bad_order == 0, 'name mismatches %d, order violations %d' % (w_name, bad_order))


def check_future(cfg, out, rows):
    nm, ne, names = setup(cfg)
    pt = pd.read_csv(out / 'pair_targets_future_long.csv')
    ok = pt['target_id'].nunique() == 4 and len(pt) == 4 * 351 and bool(pt['valid'].all()) and pt['window'].unique().tolist() == [EV.WINDOW]
    add(rows, 'future: four fixed targets x 351 pairs, all valid, one window (2025+ including 2027)', ok, sorted(pt['target_id'].unique()))
    fs = pd.read_csv(out / 'fit_summary_future.csv').set_index('background')
    worst = 0.0
    for tid, bg in (('T2_BiCM_EB', 'bicm'), ('T2_Simple_EB', 'simple')):
        g = pt[pt['target_id'] == tid].sort_values('pair_id')
        ref = digamma(fs.loc[bg, 'a'] + g['C_future'].to_numpy(float)) - np.log(fs.loc[bg, 'b'] + g['E_future'].to_numpy(float))
        worst = max(worst, float(np.abs(ref - g['T2'].to_numpy()).max()))
    for tid in ('T2_BiCM_c05', 'T2_Simple_c05'):
        g = pt[pt['target_id'] == tid].sort_values('pair_id')
        ref = np.log((g['C_future'].to_numpy(float) + 0.5) / (g['E_future'].to_numpy(float) + 0.5))
        worst = max(worst, float(np.abs(ref - g['T2'].to_numpy()).max()))
    add(rows, 'future: EB targets = psi(a+C) - log(b+E) with the single cap-150 future prior; c=0.5 targets = log((C+0.5)/(E+0.5))', worst <= 1e-9, 'max deviation %.3g' % worst)
    rec = data_io.load_records(cfg)
    _, future = data_io.split_masks(cfg, rec['year'])
    Xf = rec['X'][future]
    pi, pj, kind = B.pair_arrays(ne, nm)
    Cf = (Xf.T @ Xf)[pi, pj]
    base = pt[pt['target_id'] == 'T2_BiCM_EB'].sort_values('pair_id')
    tot = {k: int(Cf[kind == k].sum()) for k in ('MM', 'MN', 'NN')}
    ok = bool(np.array_equal(base['C_future'].to_numpy(), Cf)) and len(Xf) == 1655
    add(rows, 'future: C_future equals the co-occurrence recomputed from the 1,655 Excel records dated 2025+; zero-co-occurrence pairs are kept', ok, 'records %d, pair totals %s, pairs with C=0: %d' % (len(Xf), tot, int((Cf == 0).sum())))
    ct = pd.read_csv(out / 'candidate_targets_future_long.csv')
    E = edges_of(nm, ne)
    err = 0.0
    for task in ('5M', '4M1X'):
        for tid in EV.TARGET_IDS:
            T = pt[pt['target_id'] == tid].sort_values('pair_id')['T2'].to_numpy(float)
            g = ct[(ct['task'] == task) & (ct['target_id'] == tid)].sort_values('candidate_id')
            err = max(err, float(np.abs(g['T2_mean_ten_edges'].to_numpy() - K.edge_mean(T, E[task])).max()))
    ok = len(ct) == 4 * (15504 + 33915) and bool(ct['valid'].all()) and err <= 1e-9
    add(rows, 'future: candidate targets are the mean of the same ten pair targets (5M 15,504 and 4M1X 33,915 candidates, four targets)', ok, 'rows %d, max deviation %.3g' % (len(ct), err))
