# -*- coding: utf-8 -*-
'''Stage 4: candidate catalogues, the ten-edge index and the 48 full ranking tables.

Reads only the persisted training scores (pair_scores_train_long.csv); no future data is touched.
Run from the project root:  python -m src.rankings config/experiment.yaml
Ties: scores equal after rounding to 12 decimals share the average rank; display order breaks ties by candidate index.
'''
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src import backgrounds as B
from src import candidates as K
from src import data_io

SCORE_TYPES = {'logEBGM': 'log_EBGM', 'logEB05': 'log_EB05'}
METHOD_IDS = ['A_BiCM_SG', 'B_BiCM_MGPS', 'C_Simple_SG', 'D_Simple_MGPS']


def edge_hash(elems, edges):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(elems).tobytes())
    h.update(np.ascontiguousarray(edges).tobytes())
    return h.hexdigest()


def write_catalog(task, elems, edges, names, out):
    ids = K.candidate_ids(task, len(elems))
    nmet = 5 if task == '5M' else 4
    metals = [';'.join(names[i] for i in r[:nmet]) for r in elems]
    nonm = [''] * len(elems) if task == '5M' else [names[r[4]] for r in elems]
    pd.DataFrame({'candidate_id': ids, 'task': task, 'metal_elements': metals, 'nonmetal_element': nonm,
                  'pair_ids': [';'.join(str(int(x)) for x in r) for r in edges]}).to_csv(
        out / ('candidates_%s.csv' % task), index=False, encoding='utf-8-sig')
    return ids, metals, nonm


def ranking_table(task, mid, cap, stype, S, edges, kmat, ids, metals, nonm, pname):
    sc = S[edges]
    valid = np.isfinite(sc).all(1)
    mean = sc.mean(1)
    rounded = np.where(valid, np.round(mean, 12), np.nan)
    order = np.lexsort((np.arange(len(ids)), np.where(valid, -rounded, np.inf)))
    rank_avg = np.full(len(ids), np.nan)
    rank_avg[valid] = rankdata(-rounded[valid], method='average')
    disp = np.empty(len(ids), dtype=np.int64)
    disp[order] = np.arange(1, len(ids) + 1)
    we, ws = K.weakest_edge(S, edges)
    is_mm = kmat == 'MM'
    is_mn = ~is_mm
    mm = np.where(is_mm, sc, 0.0).sum(1) / is_mm.sum(1)
    mn = np.where(is_mn.any(1), np.where(is_mn, sc, 0.0).sum(1) / np.maximum(is_mn.sum(1), 1), np.nan)
    wchk = np.nan
    if valid.any():
        ref = (0.6 * mm + 0.4 * mn) if task == '4M1X' else mm
        wchk = float(np.abs(mean[valid] - ref[valid]).max())
    df = pd.DataFrame({
        'task': task, 'method_id': mid, 'shape_cap': cap, 'score_type': stype, 'candidate_id': ids,
        'metal_elements': metals, 'nonmetal_element': nonm,
        'score_log_mean': np.where(valid, mean, np.nan), 'score_geometric_mean': np.where(valid, np.exp(mean), np.nan),
        'rank_average': rank_avg, 'display_order': disp,
        'weakest_pair': np.where(valid, pname[we], ''), 'weakest_pair_log_score': np.where(valid, ws, np.nan),
        'weakest_pair_original_score': np.where(valid, np.exp(ws), np.nan),
        'MM_mean_log_score': np.where(valid, mm, np.nan), 'MN_mean_log_score': np.where(valid, mn, np.nan),
        'valid': valid, 'invalid_reason': np.where(valid, '', 'at least one of the ten edges has no score')})
    return df.iloc[order], wchk


def run_rankings(cfg_path):
    cfg = data_io.load_config(cfg_path)
    out = Path(cfg['project_root']) / 'results'
    el = cfg['elements']
    names = list(el['metals']) + list(el['nonmetals'])
    nm, ne = len(el['metals']), len(names)
    pi, pj, pkind = B.pair_arrays(ne, nm)
    pname = np.array(['%s-%s' % (names[i], names[j]) for i, j in zip(pi, pj)])
    long = pd.read_csv(out / 'pair_scores_train_long.csv')
    cc = cfg['candidates']
    expect = {'5M': cc['expected_5M_count'], '4M1X': cc['expected_4M1X_count']}
    caps = sorted(cfg['prediction']['shape_caps'])
    manifest, top, meta = [], [], {}
    for task in cc['tasks']:
        elems, edges = K.build_5m(nm, ne) if task == '5M' else K.build_4m1x(nm, ne)
        meta[task] = {'n': int(len(elems)), 'index_sha256': edge_hash(elems, edges),
                      'checks': K.validate(task, elems, edges, pi, pj, pkind, expect[task])}
        ids, metals, nonm = write_catalog(task, elems, edges, names, out)
        kmat = pkind[edges]
        (out / 'rankings' / task).mkdir(parents=True, exist_ok=True)
        for mid in METHOD_IDS:
            for cap in caps:
                sub = long[(long.method_id == mid) & (long.shape_cap == cap)].sort_values('pair_id')
                if not np.array_equal(sub.pair_id.to_numpy(), np.arange(len(pi))):
                    raise ValueError('pair ids misaligned: %s cap %s' % (mid, cap))
                for stype, col in SCORE_TYPES.items():
                    df, wchk = ranking_table(task, mid, cap, stype, sub[col].to_numpy(float), edges, kmat, ids, metals, nonm, pname)
                    path = out / 'rankings' / task / ('%s_cap%d_%s.csv' % (mid, cap, stype))
                    df.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g')
                    top.append(df.head(20))
                    t = df.iloc[0]
                    manifest.append({'task': task, 'method_id': mid, 'shape_cap': cap, 'score_type': stype,
                                     'file': str(path.relative_to(out)), 'n_rows': int(len(df)), 'n_valid': int(df['valid'].sum()),
                                     'top_candidate': t['candidate_id'], 'top_metals': t['metal_elements'],
                                     'top_nonmetal': t['nonmetal_element'], 'top_score_log_mean': t['score_log_mean'],
                                     'top_weakest_pair': t['weakest_pair'], 'weight_check_max_abs': wchk,
                                     'sha256': data_io.sha256_file(path)})
    enc = {'index': False, 'encoding': 'utf-8-sig'}
    pd.DataFrame(manifest).to_csv(out / 'rankings' / 'ranking_manifest.csv', **enc)
    pd.concat(top, ignore_index=True).to_csv(out / 'rankings' / 'top20_summary.csv', float_format='%.12g', **enc)
    with open(out / 'candidate_index_hash.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    m = pd.DataFrame(manifest)
    print('ranking files', len(m), m.groupby('task').size().to_dict(), 'rows', m.groupby('task')['n_rows'].first().to_dict(),
          'min valid', int(m['n_valid'].min()), 'max weight check %.3g' % m['weight_check_max_abs'].max())


if __name__ == '__main__':
    run_rankings(sys.argv[1])
