# -*- coding: utf-8 -*-
'''Stage 7a: acceptance checks on data, sources, backgrounds, prior fits and EB05.
Reads persisted results only; every check appends (name, passed, detail) to rows.
'''
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy.stats import gamma as gd

from src import data_io
from src import posterior_scores as PS
from src import train_scores as TS

INV = {v: k for k, v in TS.METHODS.items()}


def add(rows, name, ok, detail=''):
    rows.append((name, bool(ok), str(detail)))


def setup(cfg):
    el = cfg['elements']
    names = list(el['metals']) + list(el['nonmetals'])
    return len(el['metals']), len(names), names


def prior_of(f):
    if f['prior_kind'] == 'single':
        return {'kind': 'single', 'a': float(f['a']), 'b': float(f['b'])}
    return {'kind': 'double', 'a1': float(f['a1']), 'b1': float(f['b1']), 'a2': float(f['a2']), 'b2': float(f['b2']), 'w': float(f['w'])}


def check_data(cfg, out, rows):
    aud = json.load(open(out / 'data_audit.json', encoding='utf-8'))
    add(rows, 'data: every audit check passes', aud['all_checks_pass'], aud['checks'])
    got = (aud['rows'], aud['train_rows'], aud['future_rows'], aud['future_rows_year_2027'])
    add(rows, 'data: rows / train / future / year-2027 = 7890 / 6235 / 1655 / 21', got == (7890, 6235, 1655, 21), got)
    order = list(cfg['elements']['metals']) + list(cfg['elements']['nonmetals'])
    add(rows, 'data: 7890 x 27 matrix with the fixed element order', aud['matrix_shape'] == [7890, 27] and aud['element_order'] == order, aud['matrix_shape'])
    add(rows, 'data: DOI audit (null DOIs are not grouped, no DOI union)', aud['doi_unique_nonnull'] == 7464 and aud['doi_null_rows'] == 5, 'unique non-null %d, null rows %d, DOIs with several records %d' % (aud['doi_unique_nonnull'], aud['doi_null_rows'], aud['doi_with_multiple_records']))
    y27 = pd.read_csv(out / 'year_2027_records.csv')
    add(rows, 'data: the 21 records dated 2027 are listed and flagged as included in the evaluation', len(y27) == 21 and bool(y27['included_in_evaluation'].all()), len(y27))
    legacy = ['records_' + 'dedup', 'np.lo' + 'ad(']
    hit = [p.name for p in sorted((Path(cfg['project_root']) / 'src').glob('*.py')) if any(k in p.read_text(encoding='utf-8') for k in legacy)]
    add(rows, 'data: no source file touches the legacy 8,815-record npz', not hit, hit or 'none')
    odd = [p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() and (any(k in p.name.lower() for k in ('boot' + 'strap', 'rolling'))
           or ('baseline' in p.name.lower() and 'baselines' not in p.relative_to(out).parts))]
    add(rows, 'scope: no bootstrap / rolling-window output; baseline outputs only in the supplementary results/baselines folder', not odd, odd or 'none')


def check_sources(cfg, rows):
    bad = [k for k, v in cfg['sources'].items() if not data_io.sha256_file(v['path']).startswith(v['sha256_prefix'])]
    add(rows, 'protection: documents D1-D2 and code C1-C7 are byte-identical to the recorded hashes', not bad, bad or '9 files unchanged')
    inp = cfg['input']
    add(rows, 'protection: the input Excel is byte-identical to the recorded hash', data_io.sha256_file(inp['path']).startswith(inp['expected_sha256_prefix']), inp['expected_sha256_prefix'])
    root = str(Path(cfg['project_root']).resolve()).lower()
    inside = [k for k, v in cfg['sources'].items() if root.startswith(str(Path(v['path']).resolve().parent).lower())]
    add(rows, 'protection: the new project does not live inside an original source folder', not inside, inside or 'separate tree')


def check_background(cfg, out, rows):
    bc = cfg['background']
    d = pd.read_csv(out / 'background_diagnostics.csv')
    tot = ['pair_total_MM_rel_resid', 'pair_total_NN_rel_resid', 'pair_total_MN_rel_resid']
    for w, g in d[d['background'] == 'bicm'].groupby('window'):
        r = g.iloc[0]
        ok = (r['row_resid_max'] <= bc['row_degree_residual_max'] and r['col_resid_max_std'] <= bc['col_degree_residual_max']
              and all(r[c] <= bc['pair_total_residual_max'] for c in tot) and bool(r['converged_M']) and bool(r['converged_X'])
              and bool(r['all_finite']) and bool(r['symmetric']))
        det = 'row %.2g, column %.2g, pair totals %.2g, iterations %d / %d' % (r['row_resid_max'], r['col_resid_max_std'], max(r[c] for c in tot), r['iterations_M'], r['iterations_X'])
        add(rows, 'background (%s): BiCM converged, degree residuals and MM/NN/MN pair totals within 1e-6, E finite and symmetric' % w, ok, det)
    ok = bool((d['n_eligible'] == 351).all() and (d['n_E_zero'] == 0).all() and (d['n_C_above_min_n'] == 0).all())
    zero = ', '.join('%s/%s C=0: %d' % (r['window'], r['background'], r['n_C_zero_pairs']) for _, r in d.iterrows())
    add(rows, 'background: all 351 pairs eligible in both windows and both backgrounds, no E = 0, no C above min(n_i, n_j)', ok, zero)


def check_fits(cfg, out, rows, info):
    pc, fc = cfg['prediction'], cfg['future_targets']
    fit = pd.read_csv(out / 'fit_summary_train.csv')
    keys = ['background', 'prior_kind', 'shape_cap']
    add(rows, 'fit: 12 training priors (2 backgrounds x 2 prior kinds x 3 shape caps)', len(fit) == 12 and fit.groupby(keys).ngroups == 12, len(fit))
    tol, bad = 1e-9, []
    for _, f in fit.iterrows():
        one = f['prior_kind'] == 'single'
        sh = [f['a']] if one else [f['a1'], f['a2']]
        rt = [f['b']] if one else [f['b1'], f['b2']]
        good = all(pc['shape_min'] - tol <= v <= f['shape_cap'] + tol for v in sh) and all(pc['rate_min'] - tol <= v <= pc['rate_max'] + tol for v in rt)
        if not one:
            good = good and pc['mixture_weight_min'] - tol <= f['w'] <= pc['mixture_weight_max'] + tol and f['mean1'] <= f['mean2'] + 1e-12
        if not good:
            bad.append('%s/%s/%d' % (f['background'], f['prior_kind'], f['shape_cap']))
    add(rows, 'fit: shape in [0.05, cap], rate in [0.001, 1000], weight in [0.01, 0.99], components ordered by prior mean', not bad, bad or 'all 12 inside the bounds')
    st = pd.read_csv(out / 'fit_diagnostics.csv')
    g = st.groupby(['window', 'background', 'prior_kind', 'shape_cap'])
    ok = bool((g.size() >= pc['multistart_count_min']).all() and (g['selected'].sum() == 1).all() and st[st['selected']]['success'].all())
    add(rows, 'fit: at least 4 starts per fit, exactly one selected start, and it converged', ok, 'fits %d, minimum starts %d' % (g.ngroups, g.size().min()))
    nest = []
    for _, h in fit.groupby(['background', 'prior_kind']):
        nest.append(bool((np.diff(h.sort_values('shape_cap')['nll'].to_numpy()) <= 1e-6).all()))
    add(rows, 'fit: nested bounds, the negative log-likelihood does not worsen as the cap grows', all(nest) and bool(fit['nested_nll_ok'].all()), nest)
    fs = pd.read_csv(out / 'fit_summary_future.csv')
    okf = len(fs) == 2 and bool((fs['shape_cap'] == fc['fixed_shape_cap']).all()) and bool(fs['a'].between(fc['shape_min'] - tol, fc['fixed_shape_cap'] + tol).all()) and bool(fs['b'].between(fc['rate_min'] - tol, fc['rate_max'] + tol).all())
    add(rows, 'future fit: two single-Gamma priors (one per background), cap fixed at 150, inside the bounds', okf, 'a = %s' % [round(float(v), 4) for v in fs['a']])
    flags = [c for c in fit.columns if c.endswith('_at_lo') or c.endswith('_at_hi')]
    touch = []
    for _, f in fit.iterrows():
        hit = [c for c in flags if f[c] == True]  # noqa: E712
        if hit:
            touch.append('%s/%s/cap%d: %s' % (f['background'], f['prior_kind'], f['shape_cap'], ','.join(hit)))
    info['fits_touching_a_bound'] = touch
    sg = fit[fit['prior_kind'] == 'single']
    info['single_gamma_parameters_identical_across_caps'] = bool(sg.groupby('background')[['a', 'b']].agg(lambda c: c.max() - c.min()).max().max() < 1e-6)


def check_quantiles(cfg, out, rows, info):
    pc = cfg['prediction']
    q = pd.read_csv(out / 'quantile_diagnostics.csv')
    ok = len(q) == 4212 and bool(q['converged'].all()) and float(q['cdf_resid'].max()) <= pc['eb05_cdf_residual_max']
    add(rows, 'EB05: 4,212 numerical root-finding records, all converged, CDF residual <= 1e-8', ok, 'max residual %.3g, max iterations %d' % (q['cdf_resid'].max(), q['iterations'].max()))
    inside = ((q['bracket_lo'] <= q['log_EB05'] + 1e-12) & (q['log_EB05'] <= q['bracket_hi'] + 1e-12)).all()
    add(rows, 'EB05: every root lies inside its stored adaptive bracket', bool(inside), 'widest bracket %.3g in log units' % (q['bracket_hi'] - q['bracket_lo']).max())
    long = pd.read_csv(out / 'pair_scores_train_long.csv')
    fit = pd.read_csv(out / 'fit_summary_train.csv')
    w_cdf, w_gm, above = 0.0, 0.0, {}
    for _, f in fit.iterrows():
        mid = INV[(f['background'], f['prior_kind'])]
        g = long[(long['method_id'] == mid) & (long['shape_cap'] == f['shape_cap'])].sort_values('pair_id')
        comps, _ = PS.components(g['C_train'].to_numpy(float), g['E_train'].to_numpy(float), prior_of(f))
        x = np.exp(g['log_EB05'].to_numpy(float))
        cdf = sum(w * gd.cdf(x, a=s, scale=1.0 / r) for w, s, r in comps)
        w_cdf = max(w_cdf, float(np.abs(cdf - 0.05).max()))
        gm = sum(w * (digamma(s) - np.log(r)) for w, s, r in comps)
        w_gm = max(w_gm, float(np.abs(gm - g['log_EBGM'].to_numpy(float)).max()))
        above['%s_cap%d' % (mid, f['shape_cap'])] = int((g['log_EB05'] > g['log_EBGM']).sum())
    add(rows, 'EB05: the posterior CDF recomputed with scipy.stats.gamma.cdf equals 0.05 at every stored quantile (12 configurations)', w_cdf <= 1e-8, 'max |F - 0.05| = %.3g' % w_cdf)
    add(rows, 'EBGM: stored log EBGM equals the posterior mean of log lambda (digamma form, not the arithmetic mean)', w_gm <= 1e-9, 'max deviation %.3g' % w_gm)
    info['pairs_with_EB05_above_EBGM_no_assertion_made'] = above
    f = fit[(fit['background'] == 'bicm') & (fit['prior_kind'] == 'double') & (fit['shape_cap'] == 150)].iloc[0]
    g = long[(long['method_id'] == 'B_BiCM_MGPS') & (long['shape_cap'] == 150) & (long['C_train'] > 0)].sort_values('pair_id').head(25)
    comps, _ = PS.components(g['C_train'].to_numpy(float), g['E_train'].to_numpy(float), prior_of(f))
    err = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for t in range(len(g)):
            v = sum(w[t] * gd.expect(np.log, args=(s[t],), scale=1.0 / r[t]) for w, s, r in comps)
            err = max(err, abs(v - float(g['log_EBGM'].iloc[t])))
    add(rows, 'EBGM: log EBGM equals the posterior expectation of log lambda by numerical integration (25 pairs, double Gamma, BiCM, cap 150)', err <= 1e-6, 'max deviation %.3g' % err)
