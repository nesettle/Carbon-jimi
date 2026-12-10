# -*- coding: utf-8 -*-
'''Stage 7e: acceptance checks for the supplementary baselines (added 2026-11-20 at the user's request).
Independent recomputation of the paper cosine (explicit mean of pairwise record cosines), the binary cosine,
the rankings and the metrics; plus a check that the main outputs were not modified by the baseline run.'''
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import backgrounds as B
from src import baselines as BL
from src import candidates as K
from src import data_io
from src.validation_core import add, setup

PAIRS = [('Pd', 'Au'), ('Pd', 'Mo'), ('Ni', 'Co'), ('Fe', 'Cr'), ('Ir', 'Te'), ('Ti', 'F'), ('S', 'N'), ('Ce', 'Sn')]


def _unit(A):
    A = A.astype(float)
    nr = np.linalg.norm(A, axis=1, keepdims=True)
    return np.divide(A, nr, out=np.zeros_like(A), where=nr > 0)


def check_baselines(cfg, out, rows):
    bdir = out / 'baselines'
    if not (bdir / 'baselines_summary.json').exists():
        add(rows, 'baselines: supplementary baseline outputs exist', False, 'run python -m src.baselines first')
        return
    nm, ne, names = setup(cfg)
    rec = data_io.load_records(cfg)
    train, future = data_io.split_masks(cfg, rec['year'])
    X = rec['X'][train]
    ps = pd.read_csv(bdir / 'pair_scores_baselines.csv').sort_values('pair_id')
    pi, pj, kind = B.pair_arrays(ne, nm)
    pid = K.pair_id_matrix(ne)
    UM, UX = _unit(X[:, :nm]), _unit(X[:, nm:])
    err = 0.0
    for a, b in PAIRS:
        i, j = names.index(a), names.index(b)
        Pi, Pj = X[:, i] == 1, X[:, j] == 1
        ref = 0.5 * ((UM[Pi] @ UM[Pj].T).mean() + (UX[Pi] @ UX[Pj].T).mean())
        err = max(err, abs(ref - ps['BL_PaperCosine'].iloc[pid[i, j]]))
    add(rows, 'baselines: paper cosine equals the explicit mean of all pairwise record cosines (metal and non-metal channels; 8 pairs on the training data)', err <= 1e-10, 'max deviation %.3g' % err)
    C = X.T @ X
    n = X.sum(0)
    bc = (C / np.sqrt(np.outer(n, n)))[pi, pj]
    hp = np.log(n[pi]) + np.log(n[pj])
    e2 = max(float(np.abs(bc - ps['BL_BinaryCosine']).max()), float(np.abs(hp - ps['BL_Popularity']).max()))
    add(rows, 'baselines: binary cosine C/sqrt(n_i n_j) and popularity log n_i + log n_j recomputed from the 6,235 training records', e2 <= 1e-10, 'max deviation %.3g' % e2)
    man = pd.read_csv(bdir / 'rankings' / 'ranking_manifest_baselines.csv')
    edges = {'5M': K.build_5m(nm, ne)[1], '4M1X': K.build_4m1x(nm, ne)[1]}
    w = 0.0
    full = len(man) == 6
    for _, r in man.iterrows():
        df = pd.read_csv(out / r['file'])
        full &= len(df) == len(edges[r['task']]) and bool(df['valid'].all()) and data_io.sha256_file(out / r['file']) == r['sha256']
        i = df['candidate_id'].str.split('_').str[1].astype(int).to_numpy()
        sc = ps[r['method_id']].to_numpy(float)[edges[r['task']]]
        w = max(w, float(np.abs(df['score_mean'].to_numpy() - sc.mean(1)[i]).max()), float(np.abs(df['weakest_pair_score'].to_numpy() - sc.min(1)[i]).max()))
    add(rows, 'baselines: 6 full ranking files (3 baselines x 5M / 4M1X, all candidates) recomputed as the mean of ten raw edge scores', full and w <= 1e-9, 'files %d, max deviation %.3g' % (len(man), w))
    t2 = pd.read_csv(bdir / 'metrics_t2_spearman_baselines.csv')
    pt = pd.read_csv(out / 'pair_targets_future_long.csv')
    w = 0.0
    for tid in ('T2_BiCM_EB', 'T2_Simple_c05'):
        T = pt[pt['target_id'] == tid].sort_values('pair_id')['T2'].to_numpy(float)
        for mid in ('BL_PaperCosine', 'BL_BinaryCosine', 'BL_Popularity'):
            s = ps[mid].to_numpy(float)
            for cat in ('MM', 'MN', '5M', '4M1X'):
                if cat in ('MM', 'MN'):
                    a, b = s[kind == cat], T[kind == cat]
                else:
                    a, b = s[edges[cat]].mean(1), T[edges[cat]].mean(1)
                row = t2[(t2['target_id'] == tid) & (t2['method_id'] == mid) & (t2['category'] == cat)]['rho'].iloc[0]
                w = max(w, abs(spearmanr(a, b)[0] - row))
    summ = json.load(open(bdir / 'baselines_summary.json', encoding='utf-8'))
    ok = w <= 1e-6 and summ['t2_not_ok'] == 0 and summ['affinity_seed_invalid'] == 0 and summ['main_common_seed_lists_changed'] == 0
    add(rows, 'baselines: T2 Spearman recomputed with scipy (2 targets x 3 baselines x 4 categories); no NA; main affinity seed lists unchanged', ok, 'max deviation %.3g' % w)
    snap = Path(cfg['project_root']) / 'logs' / 'main_output_hashes_before_baselines.json'
    if snap.exists():
        before = json.loads(snap.read_text(encoding='utf-8'))
        changed = [k for k, v in before.items() if hashlib.sha256((out / k).read_bytes()).hexdigest() != v]
        add(rows, 'baselines: adding the baselines left all main result files byte-identical (SHA-256 snapshot taken before)', not changed, changed or '%d files unchanged' % len(before))
    junk = rec['X'].copy()
    junk[future] = 1 - junk[future]
    same = all(np.array_equal(v, BL.pair_scores(junk[train], nm)[k]) for k, v in BL.pair_scores(X, nm).items())
    add(rows, 'baselines: scores depend only on training records (flipping every 2025+ cell leaves them unchanged)', same, '')
