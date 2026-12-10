# -*- coding: utf-8 -*-
'''Fitted popularity background (time split), compared with BiCM and Simple backgrounds.

Background variants (training window <= 2024, 351 pairs):
  Simple        E = n_i n_j / N                                   (popularity background with slope fixed at 1)
  Pop-1slope    log E = b0[kind] + beta * (log n_i + log n_j)     Poisson regression of C, one slope, one
                                                                  intercept per pair kind (MM / MN / NN)
  Pop-kslope    log E = b0[kind] + beta[kind] * (log n_i + log n_j)   slope per pair kind
  BiCM          from results/ (main method A)
Each background gets the same single-Gamma prior (shape cap 150, src.gamma_models.fit_single, same bounds and
optimizer settings as the main run) and log EBGM / log EB05 posterior scores (src.posterior_scores).
Evaluation as in the main run: T2_BiCM_EB and T2_Simple_EB Spearman, popularity correlation, affinity
(5M: MM pair level; 4M1X: MN pair level; 4N1P and Pt-based: candidate level fixed non-noble metal).
results/ is only read. Output: supplementary/exp_pop_background/.
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data_io  # noqa: E402
from src import gamma_models as G  # noqa: E402
from src import posterior_scores as PS  # noqa: E402

RES = ROOT / 'results'
OUT = ROOT / 'supplementary' / 'exp_pop_background'
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
CAP, N_TRAIN = 150, 6235
KINDS = ['MM', 'MN', 'NN']


def rho(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])


def poisson_fit(c, h, kind, per_kind_slope):
    k = np.array([KINDS.index(x) for x in kind])
    ns = 3 if per_kind_slope else 1

    def unpack(t):
        return t[:3][k], (t[3:][k] if per_kind_slope else t[3])

    def nll(t):
        b0, b = unpack(t)
        eta = b0 + b * h
        return float(np.sum(np.exp(eta) - c * eta))

    def grad(t):
        b0, b = unpack(t)
        r = np.exp(b0 + b * h) - c
        g0 = np.array([r[k == j].sum() for j in range(3)])
        g1 = np.array([(r * h)[k == j].sum() for j in range(3)]) if per_kind_slope else np.array([(r * h).sum()])
        return np.r_[g0, g1]

    t0 = np.r_[np.full(3, -np.log(N_TRAIN)), np.ones(ns)]
    r = minimize(nll, t0, jac=grad, method='L-BFGS-B', options={'maxiter': 10000, 'gtol': 1e-10})
    if not r.success:
        raise RuntimeError('Poisson fit failed: ' + str(r.message))
    b0, b = unpack(r.x)
    return np.exp(b0 + b * h), r.x


def main():
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    pc = cfg['prediction']
    q = pd.read_csv(RES / 'pair_scores_train_long.csv')
    q = q[q.shape_cap == CAP]
    A = q[q.method_id == 'A_BiCM_SG'].sort_values('pair_id').reset_index(drop=True)
    Cs = q[q.method_id == 'C_Simple_SG'].sort_values('pair_id').reset_index(drop=True)
    c = A['C_train'].to_numpy(float)
    ni, nj = A['n_i_train'].to_numpy(float), A['n_j_train'].to_numpy(float)
    h = np.log(ni) + np.log(nj)
    kind = A['pair_kind'].to_numpy()
    E = {'BiCM': A['E_train'].to_numpy(float), 'Simple': Cs['E_train'].to_numpy(float)}
    E['Pop-1slope'], x1 = poisson_fit(c, h, kind, False)
    E['Pop-kslope'], xk = poisson_fit(c, h, kind, True)
    print('Pop-1slope: intercepts MM/MN/NN %s, slope %.3f' % (np.round(x1[:3], 3), x1[3]))
    print('Pop-kslope: intercepts MM/MN/NN %s, slopes %s' % (np.round(xk[:3], 3), np.round(xk[3:], 3)))
    for k in KINDS:
        m = kind == k
        print('  %s: sum C %.0f | sum E BiCM %.1f Simple %.1f Pop-1 %.1f Pop-k %.1f' % (
            k, c[m].sum(), E['BiCM'][m].sum(), E['Simple'][m].sum(), E['Pop-1slope'][m].sum(), E['Pop-kslope'][m].sum()))

    S, prior_rows = {}, []
    for bg, e in E.items():
        if (e <= 0).any() or not np.isfinite(e).all():
            raise ValueError('invalid background ' + bg)
        res, _ = G.fit_single(c, e, CAP, pc, pc['optimizer']['base_seed'] + 9000)
        s = PS.score_pairs(c, e, G.as_prior(res), pc['eb05_quantile'])
        if not s['converged'].all():
            raise RuntimeError('EB05 root finding failed for ' + bg)
        S[bg + ' EBGM'], S[bg + ' EB05'] = s['log_ebgm'], s['log_eb05']
        prior_rows.append({'background': bg, 'a': res['a'], 'b': res['b'], 'nll': res['nll'], 'a_at_cap': res['a_at_hi']})
    ref = A['log_EBGM'].to_numpy(float)
    print('check BiCM EBGM vs results/ max abs diff: %.2g' % np.abs(S['BiCM EBGM'] - ref).max())
    print(pd.DataFrame(prior_rows).round(4).to_string(index=False))
    bl = pd.read_csv(RES / 'baselines' / 'pair_scores_baselines.csv').sort_values('pair_id')
    S['余弦'] = bl['BL_PaperCosine'].to_numpy(float)
    S['纯热度'] = bl['BL_Popularity'].to_numpy(float)

    pt = pd.read_csv(RES / 'pair_targets_future_long.csv')
    T = {t: pt[pt.target_id == t].sort_values('pair_id')['T2'].to_numpy(float) for t in ('T2_BiCM_EB', 'T2_Simple_EB')}
    ei, ej = A['element_i'].to_numpy(), A['element_j'].to_numpy()
    nonm = sorted(set(ej[kind == 'MN']))
    metals = [m for m in dict.fromkeys(list(ei) + list(ej)) if m not in nonm]
    nonnoble = [m for m in metals if m not in NOBLE]
    pid = {}
    for k in range(len(A)):
        pid[(ei[k], ej[k])] = pid[(ej[k], ei[k])] = k
    cd5 = pd.read_csv(RES / 'candidates_5M.csv')
    ed5 = np.array([[int(x) for x in s.split(';')] for s in cd5['pair_ids']])
    cd4 = pd.read_csv(RES / 'candidates_4M1X.csv')
    ed4 = np.array([[int(x) for x in s.split(';')] for s in cd4['pair_ids']])
    els = cd5['metal_elements'].str.split(';')
    nn = els.apply(lambda s: len(set(s) & set(NOBLE))).to_numpy()
    m1 = nn == 1
    mpt = m1 & els.apply(lambda s: 'Pt' in s).to_numpy()
    fams = {'5M': (ed5, None), '4M+1X': (ed4, None), '4非贵+1贵': (ed5[m1], els[m1].reset_index(drop=True)),
            'Pt基五元': (ed5[mpt], els[mpt].reset_index(drop=True))}
    rows = []
    for lab, v in S.items():
        for fam, (edges, fe) in fams.items():
            cs, hc = v[edges].mean(1), h[edges].mean(1)
            r = {'方法': lab, '任务': fam, '热度相关': rho(cs, hc)}
            for tid, tp in T.items():
                tc = tp[edges].mean(1)
                r[tid] = rho(cs, tc)
                if tid != 'T2_BiCM_EB':
                    continue
                if fam in ('5M', '4M+1X'):
                    partners = metals if fam == '5M' else nonm
                    vals = [rho(v[[pid[(s, p)] for p in partners if p != s]], tp[[pid[(s, p)] for p in partners if p != s]]) for s in metals]
                else:
                    vals = [rho(cs[fe.apply(lambda x, m=m: m in x).to_numpy()], tc[fe.apply(lambda x, m=m: m in x).to_numpy()]) for m in nonnoble]
                r['affinity'] = float(np.nanmean(vals))
            rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'pop_background_time_split.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    pd.DataFrame(prior_rows).to_csv(OUT / 'priors.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    for fam in fams:
        print('\n==', fam)
        print(df[df['任务'] == fam][['方法', 'T2_BiCM_EB', 'T2_Simple_EB', '热度相关', 'affinity']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
