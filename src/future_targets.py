# -*- coding: utf-8 -*-
'''Stage 5: the four fixed future T2 targets, built once from all 1,655 records dated 2025+ (2027 included).

Source mapping: C1 targets() two-background x two-smoothing frame; C7 smoothed log-lift. Changes: the future single-Gamma
prior is fixed at shape cap 150 with the same bounds as the training fits and fitted once per background on the common
eligible pair pool (zero co-occurrence kept); the ten-edge index of the rankings is reused for the candidate targets.
Run from the project root:  python -m src.future_targets config/experiment.yaml
'''
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma

from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import gamma_models as G
from src.rankings import edge_hash
from src.train_fit import check_background, diag_rows, window_backgrounds

TARGETS = ['T2_BiCM_EB', 'T2_Simple_EB', 'T2_BiCM_c05', 'T2_Simple_c05']
WINDOW = 'future_2025plus_incl2027'


def merge_csv(path, new, window):
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[old['window'] != window], new], ignore_index=True)
    new.to_csv(path, index=False, encoding='utf-8-sig')


def build_targets(win, ok, fc, pc):
    c = win['c']
    out, summary, starts = {}, [], []
    for bi, (bg, tag) in enumerate((('bicm', 'BiCM'), ('simple', 'Simple'))):
        e = win['E'][bg]
        res, recs = G.fit_single(c[ok], e[ok], fc['fixed_shape_cap'], pc, pc['optimizer']['base_seed'] + 5000 + bi)
        t = np.full(len(c), np.nan)
        t[ok] = digamma(res['a'] + c[ok]) - np.log(res['b'] + e[ok])
        out['T2_%s_EB' % tag] = t
        s = np.full(len(c), np.nan)
        s[ok] = np.log((c[ok] + fc['smoothing_c']) / (e[ok] + fc['smoothing_c']))
        out['T2_%s_c05' % tag] = s
        row = {k: v for k, v in res.items() if k != 'x_log'}
        row.update(window='future', background=bg, prior_kind='single', shape_cap=fc['fixed_shape_cap'], x_log=json.dumps(res['x_log']))
        summary.append(row)
        for r in recs:
            starts.append({'window': 'future', 'background': bg, 'prior_kind': 'single', 'shape_cap': fc['fixed_shape_cap'], 'start_id': r['start_id'], 'x0_log': json.dumps(r['x0']), 'x_log': json.dumps(r['x']), 'nll': r['nll'], 'success': r['success'], 'nit': r['nit'], 'message': r['message'], 'selected': r['start_id'] == res['best_start']})
    return out, summary, starts


def run_future(cfg_path):
    cfg = data_io.load_config(cfg_path)
    out = Path(cfg['project_root']) / 'results'
    rec = data_io.load_records(cfg)
    _, future = data_io.split_masks(cfg, rec['year'])
    X, nm, names = rec['X'][future], rec['n_metal'], rec['names']
    n27 = int((rec['year'][future] == 2027).sum())
    sp = cfg['split']
    if len(X) != sp['expected_future_rows'] or n27 != sp['expected_future_year_counts'][2027]:
        raise ValueError('future window must hold all 2025+ records including the 2027 ones')
    bc, fc = cfg['background'], cfg['future_targets']
    pc = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'], 'optimizer': cfg['prediction']['optimizer']}
    win = window_backgrounds(X, nm, bc)
    check_background(win['diag'], bc)
    ok, why = B.eligibility(win['c'], win['E'])
    T, summary, starts = build_targets(win, ok, fc, pc)
    pi, pj, kind = win['pi'], win['pj'], win['kind']
    enc = {'index': False, 'encoding': 'utf-8-sig'}
    rows = []
    for tid in TARGETS:
        bg = 'bicm' if 'BiCM' in tid else 'simple'
        pri = 'future_single_cap%d_%s' % (fc['fixed_shape_cap'], bg) if tid.endswith('_EB') else 'none_c=0.5'
        rows.append(pd.DataFrame({'window': WINDOW, 'target_id': tid, 'pair_id': np.arange(len(pi)), 'pair_kind': kind, 'C_future': win['c'].astype(np.int64), 'E_future': win['E'][bg], 'T2': T[tid], 'prior_ref': pri, 'valid': np.isfinite(T[tid])}))
    pd.concat(rows, ignore_index=True).to_csv(out / 'pair_targets_future_long.csv', float_format='%.12g', **enc)
    ne = len(names)
    saved = json.load(open(out / 'candidate_index_hash.json', encoding='utf-8'))
    crow, cinfo = [], {}
    for task in cfg['candidates']['tasks']:
        elems, edges = K.build_5m(nm, ne) if task == '5M' else K.build_4m1x(nm, ne)
        if edge_hash(elems, edges) != saved[task]['index_sha256']:
            raise RuntimeError('ten-edge index differs from the ranking index: ' + task)
        ids = K.candidate_ids(task, len(elems))
        for tid in TARGETS:
            m = K.edge_mean(T[tid], edges)
            v = np.isfinite(m)
            crow.append(pd.DataFrame({'window': WINDOW, 'target_id': tid, 'task': task, 'candidate_id': ids, 'T2_mean_ten_edges': m, 'valid': v}))
            cinfo['%s/%s' % (task, tid)] = int(v.sum())
    pd.concat(crow, ignore_index=True).to_csv(out / 'candidate_targets_future_long.csv', float_format='%.12g', **enc)
    merge_csv(out / 'fit_diagnostics.csv', pd.DataFrame(starts), 'future')
    merge_csv(out / 'background_diagnostics.csv', pd.DataFrame(diag_rows('future', win, ok)), 'future')
    pd.DataFrame(summary).to_csv(out / 'fit_summary_future.csv', **enc)
    names_out = ('pair_targets_future_long.csv', 'candidate_targets_future_long.csv', 'fit_summary_future.csv')
    with open(out / 'future_output_hashes.json', 'w', encoding='utf-8') as f:
        json.dump({k: data_io.sha256_file(out / k) for k in names_out}, f, indent=1)
    th = json.load(open(out / 'train_output_hashes.json', encoding='utf-8'))
    same = all(data_io.sha256_file(out / k) == v for k, v in th.items())
    if not same:
        raise RuntimeError('training outputs changed during the future stage')
    print('future rows', len(X), 'year2027', n27, 'eligible', int(ok.sum()), '/', len(ok), 'C=0 pairs', int((win['c'] == 0).sum()))
    for r in summary:
        edge = [k for k, v in r.items() if k.endswith(('_at_lo', '_at_hi')) and v is True]
        print(r['background'], 'a %.4f b %.4f nll %.4f' % (r['a'], r['b'], r['nll']), 'edge', edge)
    print('valid pairs per target', {t: int(np.isfinite(T[t]).sum()) for t in TARGETS})
    print('valid candidates', cinfo)
    print('train outputs unchanged by the future stage:', same)


if __name__ == '__main__':
    run_future(sys.argv[1])
