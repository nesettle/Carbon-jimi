# -*- coding: utf-8 -*-
'''Stage 3b: scores of the 4 methods x 3 shape caps on the training window; persists the prediction-side files.

Run from the project root:  python -m src.train_scores config/experiment.yaml
Nothing here reads the content of 2025+ records: the future rows are only counted by split_masks.
'''
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import backgrounds as B
from src import data_io
from src import posterior_scores as PS
from src.train_fit import check_background, diag_rows, fit_configs, window_backgrounds

METHODS = {'A_BiCM_SG': ('bicm', 'single'), 'B_BiCM_MGPS': ('bicm', 'double'),
           'C_Simple_SG': ('simple', 'single'), 'D_Simple_MGPS': ('simple', 'double')}


def _put(v, ok):
    a = np.full(len(ok), np.nan)
    a[ok] = v
    return a


def score_all(win, ok, priors, pc, names):
    c, n, pi, pj, kind = win['c'], win['n'], win['pi'], win['pj'], win['kind']
    npair = len(c)
    long_rows, quant_rows = [], []
    for mid, (bg, pk) in METHODS.items():
        e = win['E'][bg]
        for amax in sorted(pc['shape_caps']):
            s = PS.score_pairs(c[ok], e[ok], priors[(bg, pk, amax)], pc['eb05_quantile'])
            if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
                raise RuntimeError('EB05 root finding failed or residual too large: %s cap %s' % (mid, amax))
            lg, l5 = _put(s['log_ebgm'], ok), _put(s['log_eb05'], ok)
            q = _put(s['Q'], ok) if s['Q'] is not None else np.full(npair, np.nan)
            long_rows.append(pd.DataFrame({
                'method_id': mid, 'shape_cap': amax, 'background': bg, 'prior_kind': pk,
                'prior_ref': '%s_%s_cap%d' % (bg, pk, amax), 'pair_id': np.arange(npair), 'pair_kind': kind,
                'element_i': [names[i] for i in pi], 'element_j': [names[j] for j in pj],
                'C_train': c.astype(np.int64), 'E_train': e, 'n_i_train': n[pi], 'n_j_train': n[pj],
                'log_EBGM': lg, 'EBGM': np.exp(lg), 'log_EB05': l5, 'EB05': np.exp(l5), 'Q': q,
                'eligible': ok, 'status': np.where(ok, 'ok', 'ineligible')}))
            quant_rows.append(pd.DataFrame({
                'method_id': mid, 'shape_cap': amax, 'pair_id': np.where(ok)[0], 'log_EB05': s['log_eb05'],
                'bracket_lo': s['bracket_lo'], 'bracket_hi': s['bracket_hi'], 'iterations': s['iterations'],
                'converged': s['converged'], 'cdf_resid': s['cdf_resid']}))
    return pd.concat(long_rows, ignore_index=True), pd.concat(quant_rows, ignore_index=True)


def run_predict(cfg_path):
    cfg = data_io.load_config(cfg_path)
    out = Path(cfg['project_root']) / 'results'
    out.mkdir(parents=True, exist_ok=True)
    rec = data_io.load_records(cfg)
    train, _ = data_io.split_masks(cfg, rec['year'])
    X, nm, names = rec['X'][train], rec['n_metal'], rec['names']
    pc, bc = cfg['prediction'], cfg['background']
    win = window_backgrounds(X, nm, bc)
    check_background(win['diag'], bc)
    ok, why = B.eligibility(win['c'], win['E'])
    starts, summary, priors = fit_configs(win, ok, pc)
    long, quant = score_all(win, ok, priors, pc, names)
    enc = {'index': False, 'encoding': 'utf-8-sig'}
    pd.DataFrame({'pair_id': np.arange(len(ok)), 'element_i': [names[i] for i in win['pi']],
                  'element_j': [names[j] for j in win['pj']], 'idx_i': win['pi'], 'idx_j': win['pj'],
                  'pair_kind': win['kind'], 'train_eligible': ok, 'ineligible_reason': why}).to_csv(out / 'pair_index.csv', **enc)
    pd.DataFrame(diag_rows('train', win, ok)).to_csv(out / 'background_diagnostics.csv', **enc)
    pd.DataFrame(starts).to_csv(out / 'fit_diagnostics.csv', **enc)
    pd.DataFrame(summary).to_csv(out / 'fit_summary_train.csv', **enc)
    long.to_csv(out / 'pair_scores_train_long.csv', **enc)
    quant.to_csv(out / 'quantile_diagnostics.csv', **enc)
    names_out = ('pair_index.csv', 'pair_scores_train_long.csv', 'quantile_diagnostics.csv', 'fit_summary_train.csv')
    with open(out / 'train_output_hashes.json', 'w', encoding='utf-8') as f:
        json.dump({k: data_io.sha256_file(out / k) for k in names_out}, f, indent=1)
    print('eligible %d/%d' % (int(ok.sum()), len(ok)), 'long rows', len(long), 'quantile rows', len(quant),
          'max cdf resid %.3g' % quant['cdf_resid'].max(), 'all converged', bool(quant['converged'].all()))
    for r in summary:
        edge = [k for k, v in r.items() if k.endswith(('_at_lo', '_at_hi')) and v is True]
        par = {k: round(r[k], 4) for k in ('a', 'b', 'a1', 'b1', 'a2', 'b2', 'w') if k in r and r[k] == r[k]}
        print(r['background'], r['prior_kind'], r['shape_cap'], 'nll %.4f' % r['nll'], 'nested_ok', r['nested_nll_ok'],
              'edge', edge, par)


if __name__ == '__main__':
    run_predict(sys.argv[1])
