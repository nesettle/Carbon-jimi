# -*- coding: utf-8 -*-
'''PMI-family baselines (time split, training window <= 2024) against the main EBGM methods.

Pair scores from training counts only (results/pair_scores_train_long.csv, cap 150 rows; C, E and n are the same
for every cap). N = number of training records. Zero co-occurrence (39 of 351 pairs) is handled as follows:
  PMI        log((C + 0.5) / (E_simple + 0.5))           add-0.5 smoothing, E_simple = n_i n_j / N
  PPMI       max(PMI, 0)
  NPMI       log(p_ij / (p_i p_j)) / -log p_ij, with p = count / N; C = 0 -> -1 (standard convention)
  BiCM-PMI   log((C + 0.5) / (E_BiCM + 0.5))             BiCM background, no shrinkage
Candidate score = mean of the ten edge scores (as for all other methods). Target: T2_BiCM_EB (fixed, 2025+).
Metrics: T2 Spearman, popularity correlation (candidate level, H = log n_i + log n_j averaged over edges),
affinity (5M: pair level MM; 4M1X: pair level MN; 4N1P and Pt-based: candidate level, fixed non-noble metal).
results/ is only read. Output: supplementary/exp_pmi/.
'''
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / 'results'
OUT = ROOT / 'supplementary' / 'exp_pmi'
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
CAP = 150


def rho(a, b):
    r = spearmanr(a, b)[0]
    return float(r)


def main():
    q = pd.read_csv(RES / 'pair_scores_train_long.csv')
    q = q[q.shape_cap == CAP]
    A = q[q.method_id == 'A_BiCM_SG'].sort_values('pair_id').reset_index(drop=True)
    Cq = q[q.method_id == 'C_Simple_SG'].sort_values('pair_id').reset_index(drop=True)
    N = 6235
    c = A['C_train'].to_numpy(float)
    ni, nj = A['n_i_train'].to_numpy(float), A['n_j_train'].to_numpy(float)
    e_bicm, e_simple = A['E_train'].to_numpy(float), Cq['E_train'].to_numpy(float)
    if np.abs(e_simple - ni * nj / N).max() > 1e-6:
        raise ValueError('E_simple differs from n_i n_j / N: check N')
    pij, pi, pj = c / N, ni / N, nj / N
    pmi = np.log((c + 0.5) / (e_simple + 0.5))
    with np.errstate(divide='ignore', invalid='ignore'):
        npmi = np.where(c > 0, np.log(pij / (pi * pj)) / -np.log(pij), -1.0)
    S = {}
    for m, lab in (('A_BiCM_SG', 'A EBGM'), ('B_BiCM_MGPS', 'B EBGM')):
        S[lab] = q[q.method_id == m].sort_values('pair_id')['log_EBGM'].to_numpy(float)
    S['BiCM-PMI'] = np.log((c + 0.5) / (e_bicm + 0.5))
    S['PMI'] = pmi
    S['PPMI'] = np.maximum(pmi, 0.0)
    S['NPMI'] = npmi
    bl = pd.read_csv(RES / 'baselines' / 'pair_scores_baselines.csv').sort_values('pair_id')
    S['余弦'] = bl['BL_PaperCosine'].to_numpy(float)
    S['纯热度'] = bl['BL_Popularity'].to_numpy(float)
    H = np.log(ni) + np.log(nj)

    pt = pd.read_csv(RES / 'pair_targets_future_long.csv')
    pt = pt[pt.target_id == 'T2_BiCM_EB'].sort_values('pair_id')
    tp = pt['T2'].to_numpy(float)
    if not np.isfinite(tp).all():
        raise ValueError('pair target has missing values')
    ei, ej = A['element_i'].to_numpy(), A['element_j'].to_numpy()
    kind = A['pair_kind'].to_numpy()
    pid = {}
    for k in range(len(A)):
        pid[(ei[k], ej[k])] = pid[(ej[k], ei[k])] = k
    metals = list(dict.fromkeys([e for e, kk in zip(ei, kind) if kk in ('MM', 'MN')]))
    metals = [m for m in metals if (m, m) not in pid and any(pid.get((m, x)) is not None and kind[pid[(m, x)]] == 'MM' for x in metals if x != m)]
    nonm = sorted(set(ej[kind == 'MN']) | set(ei[kind == 'NN']) | set(ej[kind == 'NN']))
    metals = [m for m in set(ei) | set(ej) if m not in nonm]
    nonnoble = [m for m in metals if m not in NOBLE]

    def aff_pair(v, partner_pool):
        out = []
        for s in metals:
            ps = [pid[(s, p)] for p in partner_pool if p != s]
            out.append(rho(v[ps], tp[ps]))
        return float(np.nanmean(out))

    tasks = {}
    for t in ('5M', '4M1X'):
        cd = pd.read_csv(RES / ('candidates_%s.csv' % t))
        edges = np.array([[int(x) for x in s.split(';')] for s in cd['pair_ids']])
        tasks[t] = (cd, edges)
    cd5, ed5 = tasks['5M']
    els = cd5['metal_elements'].str.split(';')
    nnob = els.apply(lambda s: len(set(s) & set(NOBLE))).to_numpy()
    m4n1p = nnob == 1
    mpt = m4n1p & els.apply(lambda s: 'Pt' in s).to_numpy()
    fams = {'5M': (ed5, None, els), '4M+1X': (tasks['4M1X'][1], None, None),
            '4非贵+1贵': (ed5[m4n1p], None, els[m4n1p].reset_index(drop=True)),
            'Pt基五元': (ed5[mpt], None, els[mpt].reset_index(drop=True))}
    rows = []
    for lab, v in S.items():
        r = {'方法': lab}
        for fam, (edges, _, fe) in fams.items():
            cs, tc, hc = v[edges].mean(1), tp[edges].mean(1), H[edges].mean(1)
            r[fam + ' T2'] = rho(cs, tc)
            r[fam + ' 热度'] = rho(cs, hc)
            if fam == '5M':
                r[fam + ' aff'] = aff_pair(v, metals)
            elif fam == '4M+1X':
                r[fam + ' aff'] = aff_pair(v, nonm)
            else:
                vals = []
                for m in nonnoble:
                    mk = fe.apply(lambda s, m=m: m in s).to_numpy()
                    vals.append(rho(cs[mk], tc[mk]))
                r[fam + ' aff'] = float(np.mean(vals))
        rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'pmi_baselines_time_split_T2_BiCM_EB.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    pd.set_option('display.width', 260)
    pd.set_option('display.max_columns', 20)
    print('C=0 pairs:', int((c == 0).sum()), '| PPMI = 0 pairs:', int((S['PPMI'] == 0).sum()), 'of', len(c))
    for fam in fams:
        print('\n==', fam)
        print(df[['方法', fam + ' T2', fam + ' 热度', fam + ' aff']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
