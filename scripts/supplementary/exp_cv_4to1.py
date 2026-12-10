# -*- coding: utf-8 -*-
'''Repeated random 4:1 split validation (10 independent splits), as an alternative to the time split.

Each split draws 20% of the 7,890 records as the test set (seeded, independent across splits) and uses the
other 80% for training. Per split everything is refitted from scratch:
  prediction (train): BiCM background, single / double Gamma priors at shape cap 150, posterior log EBGM and
                      log EB05 for methods A (BiCM+SG) and B (BiCM+MGPS); baselines PaperCosine and Popularity.
  target (test):      T2_BiCM_EB as in src/future_targets.py: BiCM background on the test records, single Gamma
                      prior at cap 150 fitted on the test records, T2 = digamma(a + C') - log(b + E') per pair.
Tasks: 5M, 4M1X, 4 non-noble + 1 noble (4N1P), Pt-based five-metal (4 non-noble + Pt).
Metrics (Spearman, average ranks):
  T2          candidate score vs candidate target (mean of ten edge targets), over valid candidates
  popularity  candidate score vs mean over edges of H = log n_i + log n_j (training counts of the split)
  affinity    5M: pair level MM (each metal as seed, other metals as partners); 4M1X: pair level MN (each metal
              as seed, non-metals as partners); 4N1P and Pt: candidate level, fixed non-noble metal, mean of 13
  top-k       (supplementary) share of predicted top-k inside the target top-k, k = 10, 20, 50, 100, 200
results/ is only read (checked by hash). Outputs: supplementary/exp_cv_4to1/.
Run from the project root:  python scripts/exp_cv_4to1.py
'''
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import backgrounds as B  # noqa: E402
from src import candidates as K  # noqa: E402
from src import data_io  # noqa: E402
from src import gamma_models as G  # noqa: E402
from src.baselines import paper_cosine, popularity  # noqa: E402
from src.train_fit import check_background, fit_configs, window_backgrounds  # noqa: E402
from src.train_scores import score_all  # noqa: E402

CAP = 150
N_SPLITS, TEST_FRAC, SEED = 10, 0.2, 20261127
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
METHODS = [('A_BiCM_SG', 'A'), ('B_BiCM_MGPS', 'B')]
KS = [10, 20, 50, 100, 200]
OUT = ROOT / 'supplementary' / 'exp_cv_4to1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rho(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b)[0])


def load_X(cfg):
    el = cfg['elements']
    names = list(el['metals']) + list(el['nonmetals'])
    cache = ROOT / 'supplementary' / 'cache' / 'X_all.npy'
    if cache.exists():
        X = np.load(str(cache))
    else:
        rec = data_io.load_records(cfg)
        X = rec['X']
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(cache), X)
    if X.shape != (cfg['input']['expected_rows'], len(names)) or not np.isin(X, [0, 1]).all():
        raise ValueError('cached matrix does not match the configured data')
    return X, names, len(el['metals'])


def test_target(Xte, nm, bc, fc, pc):
    win = window_backgrounds(Xte, nm, bc)
    check_background(win['diag'], bc)
    ok, _ = B.eligibility(win['c'], win['E'])
    e = win['E']['bicm']
    pcv = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'],
           'optimizer': pc['optimizer']}
    res, _ = G.fit_single(win['c'][ok], e[ok], fc['fixed_shape_cap'], pcv, pc['optimizer']['base_seed'] + 5000)
    t = np.full(len(win['c']), np.nan)
    t[ok] = digamma(res['a'] + win['c'][ok]) - np.log(res['b'] + e[ok])
    return t, res


def main():
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    before = {p.relative_to(ROOT / 'results').as_posix(): sha(p) for p in (ROOT / 'results').rglob('*') if p.is_file()}
    X, names, nm = load_X(cfg)
    ne = len(names)
    bc, fc = cfg['background'], cfg['future_targets']
    pc = dict(cfg['prediction'])
    pc['shape_caps'] = [CAP]
    pi, pj, kind = B.pair_arrays(ne, nm)
    pid = {}
    for k, (a, b) in enumerate(zip(pi, pj)):
        pid[(a, b)] = pid[(b, a)] = k
    metals, nonm = list(range(nm)), list(range(nm, ne))
    nonnoble = [i for i in metals if names[i] not in NOBLE]
    noble_idx = {names.index(p) for p in NOBLE}

    el5, ed5 = K.build_5m(nm, ne)
    el4, ed4 = K.build_4m1x(nm, ne)
    nnob = np.array([len(set(r) & noble_idx) for r in el5])
    m4n1p = nnob == 1
    mpt = m4n1p & np.array([names.index('Pt') in r for r in el5])
    tasks = {'5M': (el5, ed5), '4M+1X': (el4, ed4), '4非贵+1贵': (el5[m4n1p], ed5[m4n1p]),
             'Pt基五元': (el5[mpt], ed5[mpt])}
    print('candidates:', {t: len(e) for t, (e, _) in tasks.items()})

    rows, topk_rows, info = [], [], []
    for s in range(N_SPLITS):
        rng = np.random.default_rng(SEED + s)
        perm = rng.permutation(len(X))
        n_te = int(round(TEST_FRAC * len(X)))
        te, tr = np.sort(perm[:n_te]), np.sort(perm[n_te:])
        Xtr, Xte = X[tr], X[te]
        # prediction side
        win = window_backgrounds(Xtr, nm, bc)
        check_background(win['diag'], bc)
        ok, _ = B.eligibility(win['c'], win['E'])
        _, _, priors = fit_configs(win, ok, pc)
        long, _ = score_all(win, ok, priors, pc, names)
        S = {}
        for mid, lab in METHODS:
            g = long[(long.method_id == mid) & (long.shape_cap == CAP)].sort_values('pair_id')
            for col, sl in (('log_EBGM', 'EBGM'), ('log_EB05', 'EB05')):
                v = g[col].to_numpy(float).copy()
                v[~ok] = np.nan
                S['%s %s' % (lab, sl)] = v
        S['余弦'] = paper_cosine(Xtr, nm)[pi, pj]
        S['纯热度'] = popularity(Xtr)[pi, pj]
        ntr = Xtr.sum(0).astype(float)
        H = np.log(ntr[pi]) + np.log(ntr[pj])
        # target side
        tp, tres = test_target(Xte, nm, bc, fc, pc)
        info.append({'split': s, 'n_train': len(tr), 'n_test': len(te), 'train_eligible_pairs': int(ok.sum()),
                     'test_valid_pairs': int(np.isfinite(tp).sum()), 'target_prior_a': tres['a'], 'target_prior_b': tres['b'],
                     'elements_absent_in_test': [names[i] for i in np.where(Xte.sum(0) == 0)[0]]})
        pvalid = ok & np.isfinite(tp)

        for task, (els, edges) in tasks.items():
            cv = pvalid[edges].all(1)
            tc = tp[edges].mean(1)
            hc = H[edges].mean(1)
            for meth, v in S.items():
                cs = v[edges].mean(1)
                r = {'split': s, 'task': task, 'method': meth, 'n_candidates': int(cv.sum()),
                     'T2': rho(cs[cv], tc[cv]), 'popularity': rho(cs[cv], hc[cv])}
                if task in ('5M', '4M+1X'):
                    partners = metals if task == '5M' else nonm
                    vals = []
                    for sd in metals:
                        ps = [pid[(sd, p)] for p in partners if p != sd]
                        ps = [p for p in ps if pvalid[p]]
                        vals.append(rho(v[ps], tp[ps]))
                else:
                    vals = []
                    for m in nonnoble:
                        mk = cv & np.array([m in row for row in els])
                        vals.append(rho(cs[mk], tc[mk]))
                r['affinity'] = float(np.nanmean(vals))
                r['affinity_lists'] = int(np.isfinite(vals).sum())
                rows.append(r)
                idx = np.where(cv)[0]
                po = idx[np.argsort(-cs[idx], kind='stable')]
                to = idx[np.argsort(-tc[idx], kind='stable')]
                for k in KS:
                    if len(idx) >= k:
                        topk_rows.append({'split': s, 'task': task, 'method': meth, 'k': k,
                                          'topk': len(set(po[:k]) & set(to[:k])) / k})
        print('split %d: train %d, test %d, train eligible %d, test valid %d' % (
            s, len(tr), len(te), ok.sum(), np.isfinite(tp).sum()))

    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / 'cv4to1_raw.csv', index=False, encoding='utf-8-sig', float_format='%.6f')
    tk = pd.DataFrame(topk_rows)
    tk.to_csv(OUT / 'cv4to1_topk_raw.csv', index=False, encoding='utf-8-sig', float_format='%.6f')
    summ = raw.groupby(['task', 'method'], sort=False).agg(
        T2_mean=('T2', 'mean'), T2_sd=('T2', 'std'), popularity_mean=('popularity', 'mean'),
        popularity_sd=('popularity', 'std'), affinity_mean=('affinity', 'mean'), affinity_sd=('affinity', 'std'),
        n_candidates_min=('n_candidates', 'min')).reset_index()
    summ.to_csv(OUT / 'cv4to1_summary.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    tks = tk.groupby(['task', 'method', 'k'], sort=False)['topk'].agg(['mean', 'std']).reset_index()
    tks.to_csv(OUT / 'cv4to1_topk_summary.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    with open(OUT / 'cv4to1_split_info.json', 'w', encoding='utf-8') as f:
        json.dump({'n_splits': N_SPLITS, 'test_fraction': TEST_FRAC, 'seed_base': SEED, 'shape_cap': CAP,
                   'cached_matrix_sha256': sha(ROOT / 'supplementary' / 'cache' / 'X_all.npy'), 'splits': info},
                  f, ensure_ascii=False, indent=1)
    after = {p.relative_to(ROOT / 'results').as_posix(): sha(p) for p in (ROOT / 'results').rglob('*') if p.is_file()}
    print('results/ unchanged:', before == after)
    pd.set_option('display.width', 250)
    for task in tasks:
        a = summ[summ.task == task].copy()
        for m in ('T2', 'popularity', 'affinity'):
            a[m] = a['%s_mean' % m].map('{:.3f}'.format) + ' ± ' + a['%s_sd' % m].map('{:.3f}'.format)
        print('\n== %s (valid candidates >= %d)' % (task, a['n_candidates_min'].min()))
        print(a[['method', 'T2', 'popularity', 'affinity']].to_string(index=False))


if __name__ == '__main__':
    main()
