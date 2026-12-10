# -*- coding: utf-8 -*-
'''10-fold cross-validation (4:1 train/test split per fold) replacing the time split, for the top-k metric.

All 7,890 records are shuffled once (fixed seed) and split into 10 folds; each fold uses the other
8 as training (8/10) and itself as test (2/10 = 4:1 ratio). Per fold, the full prediction pipeline is
re-fit from scratch on the training records: BiCM background, single-/double-Gamma priors (shape cap 150
for A/B methods), posterior log-EBGM / log-EB05; baselines BL_PaperCosine and BL_Popularity are also
recomputed on the training records. The test-fold target is T2_BiCM_EB built exactly as in
src/future_targets.py: a single-Gamma prior fitted on the test fold (cap 150) and T2 =
digamma(a + C) - log(b + E) per pair.

Metrics per fold: Spearman over all 5M candidates (score vs target, on candidates whose ten edges are
eligible in both windows) and top-k hit rate at k = 10, 20, 50, 100, 200 for the 5M, 4N1P and
4N+Pt families (each family's target top-k is taken within the family). Results are averaged over
the 10 folds; results/ is not modified (all outputs go to supplementary/exp_cv10/).

Run from the project root:  python scripts/exp_cv_topk.py
'''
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
from src.baselines import paper_cosine, popularity  # noqa: E402
from src.train_fit import fit_configs, window_backgrounds  # noqa: E402
from src.train_scores import score_all  # noqa: E402

CAP = 150
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
KS = [10, 20, 50, 100, 200]
FOLDS, SEED = 10, 20261127
RUNS = [('A_BiCM_SG', 'single'), ('B_BiCM_MGPS', 'double')]


def fit_pair_stats(Xtr, nm, bc, pc, fc):
    '''Backgrounds + priors + posterior scores on the training records. Returns per-pair dict.'''
    win = window_backgrounds(Xtr, nm, bc)
    ok, _ = B.eligibility(win['c'], win['E'])
    _, _, priors = fit_configs(win, ok, pc)
    s = score_all(win, ok, priors, pc, names_idx(win))
    return win, ok, s


def names_idx(win):
    return None  # score_all needs names for element columns; provide below instead


def score_all_named(win, ok, priors, pc, names):
    return score_all(win, ok, priors, pc, names)


def build_target(Xte, nm, bc, fc, pc):
    '''T2_BiCM_EB target on the test records, as in future_targets.py (single Gamma, fixed cap).'''
    from src import gamma_models as G
    win = window_backgrounds(Xte, nm, bc)
    ok, _ = B.eligibility(win['c'], win['E'])
    e = win['E']['bicm']
    pcv = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'],
           'optimizer': pc['optimizer']}
    res, _ = G.fit_single(win['c'][ok], e[ok], fc['fixed_shape_cap'], pcv, pc['optimizer']['base_seed'] + 5000)
    t = np.full(len(win['c']), np.nan)
    t[ok] = digamma(res['a'] + win['c'][ok]) - np.log(res['b'] + e[ok])
    return t


def main():
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    out = ROOT / 'supplementary' / 'exp_cv10'
    out.mkdir(parents=True, exist_ok=True)
    # Load X from cached npy to avoid slow Excel re-read (cached by running load_records once)
    X_cache = ROOT / 'supplementary' / 'cache' / 'X_all.npy'
    if X_cache.exists():
        X = np.load(str(X_cache))
        import yaml
        raw = yaml.safe_load(open(ROOT / 'config' / 'experiment.yaml', encoding='utf-8'))
        el = raw['elements']
        names = list(el['metals']) + list(el['nonmetals'])
        nm = len(el['metals'])
    else:
        rec = data_io.load_records(cfg)
        names, nm = rec['names'], rec['n_metal']
        X = rec['X']
    ne = len(names)
    bc, pc, fc = cfg['background'], dict(cfg['prediction']), cfg['future_targets']
    pc = dict(pc)
    pc['shape_caps'] = [CAP]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X))
    fold_ids = np.array([i % FOLDS for i in range(len(X))])

    pi, pj, kind = B.pair_arrays(ne, nm)
    elems5M, edges5M = K.build_5m(nm, ne)
    ids5M = K.candidate_ids('5M', len(elems5M))
    n5 = len(elems5M)
    cand = pd.DataFrame({'candidate_id': ids5M, 'metal_elements': [';'.join(names[i] for i in r) for r in elems5M]})
    cand['n_noble'] = cand['metal_elements'].str.split(';').apply(lambda s: len(set(s) & set(NOBLE)))
    fam4N1P = set(cand.loc[cand['n_noble'] == 1, 'candidate_id'])
    fam4NPt = set(cand.loc[cand['metal_elements'].str.split(';').apply(lambda s: 'Pt' in s) & (cand['n_noble'] == 1), 'candidate_id'])
    is5M = np.ones(n5, dtype=bool)
    is4N1P = cand['n_noble'].to_numpy() == 1
    is4NPt = cand['metal_elements'].str.split(';').apply(lambda s: 'Pt' in s).to_numpy() & is4N1P
    print('families: 5M %d, 4N1P %d, 4N+Pt %d' % (is5M.sum(), is4N1P.sum(), is4NPt.sum()))

    pname = np.array(['%s-%s' % (names[i], names[j]) for i, j in zip(pi, pj)])
    rows = []
    for f in range(FOLDS):
        te = perm[fold_ids[perm] == f] if False else perm[f::FOLDS]  # stratified by position after shuffle
        tr = np.setdiff1d(perm, te, assume_unique=False)
        assert len(tr) + len(te) == len(X)
        Xtr, Xte = X[tr], X[te]
        # --- prediction side (train) ---
        win = window_backgrounds(Xtr, nm, bc)
        ok, _ = B.eligibility(win['c'], win['E'])
        _, _, priors = fit_configs(win, ok, pc)
        long, _ = score_all(win, ok, priors, pc, names)
        cos = paper_cosine(Xtr.astype(float), nm)[pi, pj]
        pop = popularity(Xtr)[pi, pj]
        # --- target side (test) ---
        tt = build_target(Xte, nm, bc, fc, pc)
        tval = tt[edges5M].mean(1)
        valid_t = np.isfinite(tval)

        scores = {}
        for m, _k in RUNS:
            g = long[(long.method_id == m) & (long.shape_cap == CAP)]
            g = g.sort_values('pair_id')
            for sc in ('log_EBGM', 'log_EB05'):
                scores['%s %s' % (m, sc.replace('log_', 'log_'))] = g[sc].to_numpy(float)[edges5M].mean(1)
        scores['BL_PaperCosine'] = cos[edges5M].mean(1)
        scores['BL_Popularity'] = pop[edges5M].mean(1)

        pred_valid = long[(long.method_id == RUNS[0][0]) & (long.shape_cap == CAP)].sort_values('pair_id')['eligible'].to_numpy()[edges5M].all(1)
        both = pred_valid & valid_t
        for label, fam_mask in (('5M', is5M), ('4N1P', is4N1P), ('4N+Pt', is4NPt)):
            sel = fam_mask & both
            for meth, sv in scores.items():
                sub = np.where(sel)[0]
                order = sub[np.argsort(-sv[sub], kind='stable')]
                tv = tval[sel]
                torder = sub[np.argsort(-tv, kind='stable')]
                rho = spearmanr(sv[sub], tv)[0]
                for k in KS:
                    if len(order) < k:
                        continue
                    hit = len(set(order[:k]) & set(torder[:k])) / k
                    rows.append({'fold': f, 'family': label, 'method': meth, 'k': k,
                                 'topk': hit, 'spearman': rho, 'n_eval': int(sel.sum())})
        print('fold %d done: train %d test %d eval %d' % (f, len(tr), len(te), both.sum()))

    df = pd.DataFrame(rows)
    df.to_csv(out / 'topk_cv10_raw.csv', index=False, encoding='utf-8-sig', float_format='%.6f')
    agg = df.groupby(['family', 'method', 'k']).agg(topk_mean=('topk', 'mean'), topk_std=('topk', 'std'),
                                                   topk_min=('topk', 'min'), topk_max=('topk', 'max'),
                                                   spearman_mean=('spearman', 'mean')).reset_index()
    agg.to_csv(out / 'topk_cv10_summary.csv', index=False, encoding='utf-8-sig', float_format='%.6f')
    pd.set_option('display.width', 240)
    for fam in ('5M', '4N1P', '4N+Pt'):
        a = agg[agg.family == fam]
        piv = a.pivot(index='method', columns='k', values='topk_mean')[KS]
        print('\n=== %s: top-k hit rate, mean over 10 folds (std in brackets) ===' % fam)
        piv2 = a.pivot(index='method', columns='k', values='topk_mean')[KS]
        stds = a.pivot(index='method', columns='k', values='topk_std')[KS]
        disp = piv2.round(3).astype(str) + ' (' + stds.round(3).astype(str) + ')'
        print(disp.to_string())
        print('spearman mean:', a.groupby('method')['spearman_mean'].first().round(3).to_dict())
    print('\nsaved:', out / 'topk_cv10_summary.csv')


if __name__ == '__main__':
    main()
