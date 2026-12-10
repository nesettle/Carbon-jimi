# -*- coding: utf-8 -*-
'''Supplementary experiment: 4 non-noble metals + 1 noble metal (4N1P) and restricted variants such as 4 non-noble + Pt.

The family is a subset of the 5M candidates (exactly one noble metal, taken from --nobles), so nothing is refitted:
pair scores (training window, cap 150), the ten-edge mean and the fixed future target T2_BiCM_EB are reused from
results/. The script checks that the recomputed candidate scores equal the 5M ranking files and that the candidate
targets equal the mean of the ten pair targets, and that results/ is unchanged.

Metrics (all against T2_BiCM_EB, Spearman with average ranks, as in src/evaluation.py):
  T2         Spearman(candidate score, candidate target) over all candidates of the family.
  popularity Spearman(candidate score, mean of H = log n_i + log n_j over the ten edges), training counts only.
  affinity   (pair level, equal-weight mean over seeds, >= 4 partners per seed; NaN if not definable)
             NN->NN  seed = 13 non-noble metals, partners = the other 12 non-noble metals
             NN->P   seed = 13 non-noble metals, partners = the allowed noble metals (needs >= 4 of them)
             P->NN   seed = each allowed noble metal, partners = the 13 non-noble metals
             (candidate level)
             fixedP  for each allowed noble metal, Spearman over its candidates; mean (needs >= 2 noble metals)
             fixedNN for each non-noble metal, Spearman over the candidates that contain it; mean over 13
Baselines: BL_Popularity and BL_PaperCosine (training window, mean of ten raw edge scores).
Usage (project root):
  python scripts/exp_4N1P.py                                    (all 7 noble metals, methods A-D, out exp_4N1P)
  python scripts/exp_4N1P.py --nobles Pt --methods A_BiCM_SG,B_BiCM_MGPS --tag exp_4N_Pt
'''
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluation import spearman  # noqa: E402

RES = ROOT / 'results'
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
NONNOBLE = ['Ni', 'Mo', 'Co', 'Fe', 'Cu', 'W', 'Ti', 'Mn', 'V', 'Zn', 'Ce', 'Cr', 'Sn']
TARGET, CAP = 'T2_BiCM_EB', 150
ALL_METHODS = ['A_BiCM_SG', 'B_BiCM_MGPS', 'C_Simple_SG', 'D_Simple_MGPS']
SCORES = {'log_EBGM': 'logEBGM', 'log_EB05': 'logEB05'}
BASELINES = ['BL_Popularity', 'BL_PaperCosine']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(nobles, methods, tag):
    out = ROOT / 'supplementary' / tag
    bad = [p for p in nobles if p not in NOBLE] + [m for m in methods if m not in ALL_METHODS]
    if bad:
        raise ValueError('unknown noble metal or method: %s' % bad)
    before = {p.relative_to(RES).as_posix(): sha(p) for p in RES.rglob('*') if p.is_file()}
    cand = pd.read_csv(RES / 'candidates_5M.csv')
    cand['els'] = cand['metal_elements'].str.split(';')
    cand['n_noble'] = cand['els'].apply(lambda s: len(set(s) & set(NOBLE)))
    c = cand[cand['n_noble'] == 1].copy()
    c['noble'] = c['els'].apply(lambda s: [e for e in s if e in NOBLE][0])
    c = c[c['noble'].isin(nobles)].reset_index(drop=True)
    if len(c) != 715 * len(nobles):
        raise ValueError('expected %d candidates, got %d' % (715 * len(nobles), len(c)))
    edges = np.array([[int(i) for i in s.split(';')] for s in c['pair_ids']])
    pidx = pd.read_csv(RES / 'pair_index.csv').sort_values('pair_id')
    pname = (pidx['element_i'] + '-' + pidx['element_j']).to_numpy()
    if not ((pidx.loc[pidx.pair_id.isin(np.unique(edges)), 'pair_kind'] == 'MM').all()):
        raise ValueError('all edges must be metal-metal pairs')

    pt = pd.read_csv(RES / 'pair_targets_future_long.csv')
    pt = pt[pt.target_id == TARGET].sort_values('pair_id')
    tpair = pt['T2'].to_numpy(float)
    ct = pd.read_csv(RES / 'candidate_targets_future_long.csv')
    ct = ct[(ct.target_id == TARGET) & (ct.task == '5M')].set_index('candidate_id')['T2_mean_ten_edges']
    tcand = ct.reindex(c['candidate_id']).to_numpy(float)
    dev_t = float(np.abs(tcand - tpair[edges].mean(1)).max())
    if dev_t > 1e-9:
        raise ValueError('candidate target differs from the mean of ten pair targets: %g' % dev_t)

    q = pd.read_csv(RES / 'pair_scores_train_long.csv')
    q = q[q.shape_cap == CAP]
    first = q[q.method_id == ALL_METHODS[0]].sort_values('pair_id')
    H = (np.log(first['n_i_train']) + np.log(first['n_j_train'])).to_numpy(float)
    bl = pd.read_csv(RES / 'baselines' / 'pair_scores_baselines.csv').sort_values('pair_id')
    if np.abs(bl['BL_Popularity'].to_numpy(float) - H).max() > 1e-9:
        raise ValueError('popularity baseline differs from H')
    hc = H[edges].mean(1)

    pair_scores, cand_scores, labels, max_dev = {}, {}, {}, 0.0
    for m in methods:
        g = q[q.method_id == m].sort_values('pair_id')
        for s, ftag in SCORES.items():
            key = '%s|%s' % (m, s)
            v = g[s].to_numpy(float)
            pair_scores[key] = v
            cand_scores[key] = v[edges].mean(1)
            r = pd.read_csv(RES / 'rankings' / '5M' / ('%s_cap%d_%s.csv' % (m, CAP, ftag))).set_index('candidate_id')
            max_dev = max(max_dev, float(np.abs(r['score_log_mean'].reindex(c['candidate_id']).to_numpy(float) - cand_scores[key]).max()))
            labels[key] = '%s %s' % (m, s)
    for b in BASELINES:
        v = bl[b].to_numpy(float)
        pair_scores[b] = v
        cand_scores[b] = v[edges].mean(1)
        r = pd.read_csv(RES / 'baselines' / 'rankings' / '5M' / ('%s.csv' % b)).set_index('candidate_id')
        max_dev = max(max_dev, float(np.abs(r['score_mean'].reindex(c['candidate_id']).to_numpy(float) - cand_scores[b]).max()))
        labels[b] = b
    if max_dev > 1e-9:
        raise ValueError('recomputed candidate scores differ from the 5M ranking files: %g' % max_dev)

    pid = {}
    for k, (a, b2) in enumerate(zip(pidx['element_i'], pidx['element_j'])):
        pid[(a, b2)] = pid[(b2, a)] = int(pidx['pair_id'].iloc[k])

    def affinity(v, seeds, partners_of):
        rho = []
        for s in seeds:
            ps = [pid[(s, p)] for p in partners_of(s)]
            if len(ps) < 4:
                return np.nan, 0
            r, _, why = spearman(v[ps], tpair[ps])
            if not np.isfinite(r):
                raise ValueError('affinity undefined for %s: %s' % (s, why))
            rho.append(r)
        return float(np.mean(rho)), len(rho)

    def within(cs, groups):
        rho = []
        for mask in groups:
            r = spearman(cs[mask], tcand[mask])[0]
            if not np.isfinite(r):
                raise ValueError('within-group Spearman undefined')
            rho.append(r)
        return float(np.mean(rho)) if rho else np.nan, len(rho)

    gP = [(c['noble'] == p).to_numpy() for p in nobles] if len(nobles) >= 2 else []
    gNN = [c['els'].apply(lambda s, m=m: m in s).to_numpy() for m in NONNOBLE]
    rows = []
    for key, v in pair_scores.items():
        cs = cand_scores[key]
        t2, n, why = spearman(cs, tcand)
        pop = spearman(cs, hc)[0]
        a_nn, s1 = affinity(v, NONNOBLE, lambda s: [p for p in NONNOBLE if p != s])
        a_np, s2 = affinity(v, NONNOBLE, lambda s: nobles)
        a_pn, s3 = affinity(v, nobles, lambda s: NONNOBLE)
        fp, s4 = within(cs, gP)
        fnn, s5 = within(cs, gNN)
        rows.append({'method': labels[key], 'n_candidates': n, 'T2_BiCM_EB': t2, 'popularity_corr': pop,
                     'aff_NN_to_NN': a_nn, 'aff_NN_to_P': a_np, 'aff_P_to_NN': a_pn,
                     'aff_fixedP_candidates': fp, 'aff_fixedNN_candidates': fnn,
                     'seeds_NN_NN': s1, 'seeds_NN_P': s2, 'seeds_P_NN': s3, 'groups_fixedP': s4, 'groups_fixedNN': s5,
                     'status': why or 'ok'})
    met = pd.DataFrame(rows)

    out.mkdir(parents=True, exist_ok=True)
    met.to_csv(out / ('metrics_%s_T2_BiCM_EB_cap150.csv' % tag), index=False, encoding='utf-8-sig', float_format='%.6f')
    tg = pd.DataFrame({'candidate_id': c['candidate_id'], 'candidate': c['els'].str.join('-'), 'noble_metal': c['noble'], 'target_T2_BiCM_EB': tcand})
    tg = tg.sort_values(['target_T2_BiCM_EB', 'candidate_id'], ascending=[False, True], kind='stable').reset_index(drop=True)
    tg.insert(0, 'target_rank', np.arange(1, len(tg) + 1))
    trank = tg.set_index('candidate_id')['target_rank']
    ttop = set(tg.head(20)['candidate'])
    tops, full, summ = {}, [], []
    for key, cs in cand_scores.items():
        d = pd.DataFrame({'candidate_id': c['candidate_id'], 'candidate': c['els'].str.join('-'), 'noble_metal': c['noble'],
                          'score': cs, 'target_T2_BiCM_EB': tcand, 'H_mean': hc})
        e = pair_scores[key][edges]
        w = e.argmin(1)
        d['weakest_pair'] = pname[edges[np.arange(len(d)), w]]
        d['weakest_pair_score'] = e[np.arange(len(d)), w]
        d = d.sort_values(['score', 'candidate_id'], ascending=[False, True], kind='stable').reset_index(drop=True)
        d.insert(0, 'rank', np.arange(1, len(d) + 1))
        d['target_rank'] = trank.reindex(d['candidate_id']).to_numpy()
        d.insert(0, 'method', labels[key])
        full.append(d)
        tops[labels[key]] = d.head(20)
        t20 = d.head(20)
        summ.append({'method': labels[key], 'top1': t20['candidate'].iloc[0], 'top20_in_target_top20': len(set(t20['candidate']) & ttop),
                     'median_target_rank_of_top20': float(t20['target_rank'].median()), 'top20_score_min': float(t20['score'].min()),
                     'top20_score_max': float(t20['score'].max())})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / ('top20_summary_%s.csv' % tag), index=False, encoding='utf-8-sig', float_format='%.6f')
    pd.concat(full).to_csv(out / ('rankings_%s_cap150.csv' % tag), index=False, encoding='utf-8-sig', float_format='%.6f')
    with pd.ExcelWriter(out / ('top20_%s_cap150.xlsx' % tag)) as xw:
        met.to_excel(xw, sheet_name='metrics', index=False)
        summ.to_excel(xw, sheet_name='top20_summary', index=False)
        tg.head(20).to_excel(xw, sheet_name='target_T2_BiCM_EB_top20', index=False)
        for k, v in tops.items():
            v.to_excel(xw, sheet_name=k.replace('|', ' ')[:31], index=False)
    after = {p.relative_to(RES).as_posix(): sha(p) for p in RES.rglob('*') if p.is_file()}
    print('family', tag, '| nobles', nobles, '| candidates', len(c))
    print('max deviation: candidate score %.2g, candidate target %.2g' % (max_dev, dev_t))
    print('results/ unchanged:', before == after, '(%d files)' % len(after))
    pd.set_option('display.width', 260)
    pd.set_option('display.max_columns', 30)
    print(met.drop(columns=['n_candidates', 'status']).round(3).to_string(index=False))
    print(summ.round(3).to_string(index=False))
    print('target top20:', list(tg.head(20)['candidate']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--nobles', default=','.join(NOBLE))
    ap.add_argument('--methods', default=','.join(ALL_METHODS))
    ap.add_argument('--tag', default='exp_4N1P')
    a = ap.parse_args()
    main([x.strip() for x in a.nobles.split(',') if x.strip()], [x.strip() for x in a.methods.split(',') if x.strip()], a.tag)
