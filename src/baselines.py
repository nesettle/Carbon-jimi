# -*- coding: utf-8 -*-
'''Supplementary baselines, added at the user's request on 2026-11-20 after the main run.

  BL_PaperCosine   CarbonCat paper cosine: S_ij = 1/2 (u_i^M . u_j^M + u_i^X . u_j^X), u_i^ch = mean over the records
                   that contain i of the unit-normalised metal (M) or non-metal (X) vector of each record; equivalent to
                   the mean pairwise record cosine. No carbon-structure channel (out of scope), no extra normalisation.
  BL_BinaryCosine  item-based CF cosine (Sarwar 2001): C_ij / sqrt(n_i n_j)
  BL_Popularity    pure popularity: log n_i + log n_j (no co-occurrence information)

Source mapping: C1 faithful, C4 m_paper, C3 m_binary_cos / m_popular. Changes: training window only, no top-level side
effects, element absent from training raises instead of using max(n,1). Candidate scores are the arithmetic mean of the
ten raw edge scores (as in the paper), built from the same ten-edge index as the main rankings. Baselines have no prior,
so they have no shape cap. They are reported next to the main methods and are not used to select anything.
Run from the project root:  python -m src.baselines config/experiment.yaml
'''
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import affinity as AF
from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import evaluation as EV
from src import rankings as RK
from src import run_evaluation as RE

BASELINES = {'BL_PaperCosine': 'raw_cosine', 'BL_BinaryCosine': 'raw_cosine', 'BL_Popularity': 'log_popularity'}
CAP = 'none'
ENC = {'index': False, 'encoding': 'utf-8-sig'}
RENAME = {'score_log_mean': 'score_mean', 'weakest_pair_log_score': 'weakest_pair_score',
          'MM_mean_log_score': 'MM_mean_score', 'MN_mean_log_score': 'MN_mean_score'}


def paper_cosine(X, nm):
    X = np.asarray(X, dtype=float)
    n = X.sum(0)
    if (n <= 0).any():
        raise ValueError('an element is absent from the training window')
    S = np.zeros((X.shape[1], X.shape[1]))
    for idx in (np.arange(nm), np.arange(nm, X.shape[1])):
        Bk = X[:, idx]
        nr = np.linalg.norm(Bk, axis=1, keepdims=True)
        U = np.divide(Bk, nr, out=np.zeros_like(Bk), where=nr > 0)
        cen = (X.T @ U) / n[:, None]
        S += cen @ cen.T
    return S / 2.0


def binary_cosine(X):
    C = B.cooccurrence(X)
    n = np.diag(C).astype(float)
    return C / np.sqrt(np.outer(n, n))


def popularity(X):
    v = np.log(np.asarray(X, dtype=np.int64).sum(0).astype(float))
    return v[:, None] + v[None, :]


def pair_scores(X, nm):
    pi, pj, _ = B.pair_arrays(X.shape[1], nm)
    return {'BL_PaperCosine': paper_cosine(X, nm)[pi, pj], 'BL_BinaryCosine': binary_cosine(X)[pi, pj],
            'BL_Popularity': popularity(X)[pi, pj]}


def write_rankings(out, scores, names, nm, ne):
    pi, pj, pkind = B.pair_arrays(ne, nm)
    pname = np.array(['%s-%s' % (names[i], names[j]) for i, j in zip(pi, pj)])
    saved = json.load(open(out / 'candidate_index_hash.json', encoding='utf-8'))
    man = []
    for task in ('5M', '4M1X'):
        elems, edges = K.build_5m(nm, ne) if task == '5M' else K.build_4m1x(nm, ne)
        if RK.edge_hash(elems, edges) != saved[task]['index_sha256']:
            raise RuntimeError('ten-edge index differs from the main rankings: ' + task)
        ids = K.candidate_ids(task, len(elems))
        nmet = 5 if task == '5M' else 4
        metals = [';'.join(names[i] for i in r[:nmet]) for r in elems]
        nonm = [''] * len(elems) if task == '5M' else [names[r[4]] for r in elems]
        d = out / 'baselines' / 'rankings' / task
        d.mkdir(parents=True, exist_ok=True)
        for mid, stype in BASELINES.items():
            df, wchk = RK.ranking_table(task, mid, CAP, stype, scores[mid], edges, pkind[edges], ids, metals, nonm, pname)
            df = df.drop(columns=['score_geometric_mean', 'weakest_pair_original_score']).rename(columns=RENAME)
            path = d / ('%s.csv' % mid)
            df.to_csv(path, float_format='%.12g', **ENC)
            t = df.iloc[0]
            man.append({'task': task, 'method_id': mid, 'score_type': stype, 'file': path.relative_to(out).as_posix(),
                        'n_rows': int(len(df)), 'n_valid': int(df['valid'].sum()), 'top_metals': t['metal_elements'],
                        'top_nonmetal': t['nonmetal_element'], 'top_score_mean': float(t['score_mean']),
                        'top_weakest_pair': t['weakest_pair'], 'weight_check_max_abs': wchk, 'sha256': data_io.sha256_file(path)})
    return pd.DataFrame(man)


def evaluate(cfg, out, scores):
    I = RE.load_inputs(cfg, out)
    if np.abs(scores['BL_Popularity'] - I['H']).max() > 1e-12:
        raise RuntimeError('popularity baseline differs from the popularity used in the main diagnostics')
    pm = EV.common_pair_mask(I['te'], I['T'])
    cmask = {t: pm[e[1]].all(1) for t, e in I['cand'].items()}
    ctrain = {t: I['te'][e[1]].all(1) for t, e in I['cand'].items()}
    S, stypes = {}, sorted(set(BASELINES.values()))
    for mid, st in BASELINES.items():
        S.setdefault(st, {})[(mid, CAP)] = scores[mid]
    t2, pop = EV.t2_and_popularity(S, I['T'], pm, I['te'], I['H'], I['kind'], I['cand'], cmask, ctrain, scores=stypes)
    seed = AF.per_seed(S, I['T'], pm, I['names'], I['nm'], I['ne'], cfg['evaluation']['affinity_min_partners'], scores=stypes)
    keys = ['target_id', 'category', 'seed_metal']
    main_seed = pd.read_csv(out / 'affinity_per_seed.csv')
    joint = pd.concat([main_seed[keys + ['valid']], seed[keys + ['valid']]]).groupby(keys)['valid'].all()
    seed['in_common_list'] = [bool(joint.loc[k]) for k in zip(seed['target_id'], seed['category'], seed['seed_metal'])]
    main_now = [bool(joint.loc[k]) for k in zip(main_seed['target_id'], main_seed['category'], main_seed['seed_metal'])]
    main_list_changed = int((np.array(main_now) != main_seed['in_common_list'].to_numpy(bool)).sum())
    return t2, pop, seed, AF.summarize(seed, I['nm']), main_list_changed


def comparison(out, cfg, t2, pop, aff):
    cap = cfg['prediction']['reference_shape_cap']
    mt = pd.read_csv(out / 'metrics_t2_spearman.csv')
    ma = pd.read_csv(out / 'affinity_summary.csv')
    mp = pd.read_csv(out / 'popularity_correlation.csv')
    rows = []
    for sec, m, b, val in (('t2_spearman', mt, t2, 'rho'), ('affinity', ma, aff, 'affinity_macro'), ('popularity', mp, pop, 'rho')):
        m = m[m['shape_cap'] == cap].copy()
        m['group'] = 'main (cap %d)' % cap
        b = b.copy()
        b['group'] = 'baseline'
        for df in (m, b):
            tid = df['target_id'] if 'target_id' in df else 'training popularity'
            rows.append(pd.DataFrame({'section': sec, 'group': df['group'], 'target_id': tid, 'method_id': df['method_id'],
                                      'score_type': df['score_type'], 'category': df['category'], 'value': df[val]}))
    return pd.concat(rows, ignore_index=True)


def run_baselines(cfg_path):
    cfg = data_io.load_config(cfg_path)
    out = Path(cfg['project_root']) / 'results'
    chk = RE.verify_prediction_files(out)
    rec = data_io.load_records(cfg)
    train, _ = data_io.split_masks(cfg, rec['year'])
    names, nm = rec['names'], rec['n_metal']
    ne = len(names)
    Xtr = rec['X'][train]
    scores = pair_scores(Xtr, nm)
    bdir = out / 'baselines'
    bdir.mkdir(parents=True, exist_ok=True)
    pi, pj, kind = B.pair_arrays(ne, nm)
    n = Xtr.sum(0)
    pd.DataFrame({'pair_id': np.arange(len(pi)), 'pair_kind': kind, 'element_i': [names[i] for i in pi],
                  'element_j': [names[j] for j in pj], 'C_train': B.cooccurrence(Xtr)[pi, pj], 'n_i_train': n[pi],
                  'n_j_train': n[pj], **scores}).to_csv(bdir / 'pair_scores_baselines.csv', float_format='%.12g', **ENC)
    man = write_rankings(out, scores, names, nm, ne)
    man.to_csv(bdir / 'rankings' / 'ranking_manifest_baselines.csv', **ENC)
    t2, pop, seed, aff, changed = evaluate(cfg, out, scores)
    t2.to_csv(bdir / 'metrics_t2_spearman_baselines.csv', float_format='%.12g', **ENC)
    pop.to_csv(bdir / 'popularity_correlation_baselines.csv', float_format='%.12g', **ENC)
    seed.to_csv(bdir / 'affinity_per_seed_baselines.csv', float_format='%.12g', **ENC)
    aff.to_csv(bdir / 'affinity_summary_baselines.csv', float_format='%.12g', **ENC)
    comp = comparison(out, cfg, t2, pop, aff)
    comp.to_csv(bdir / 'comparison_with_main.csv', float_format='%.12g', **ENC)
    summ = {'added': '2026-11-20, at the user request, after the main run', 'methods': BASELINES, 'shape_cap': CAP,
            'main_files_verified_before_run': chk, 'ranking_files': int(len(man)), 'ranking_rows': man.groupby('task')['n_rows'].first().to_dict(),
            't2_rows': int(len(t2)), 't2_not_ok': int((t2['status'] != 'ok').sum()), 'popularity_rows': int(len(pop)),
            'affinity_seed_rows': int(len(seed)), 'affinity_seed_invalid': int((~seed['valid']).sum()),
            'main_common_seed_lists_changed': changed}
    with open(bdir / 'baselines_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ))
    print(man[['task', 'method_id', 'top_metals', 'top_nonmetal', 'top_score_mean', 'top_weakest_pair']].to_string(index=False))


if __name__ == '__main__':
    run_baselines(sys.argv[1])
