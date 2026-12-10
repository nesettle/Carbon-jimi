# -*- coding: utf-8 -*-
'''Supplementary validation, 5M only: DOI-grouped 10-fold cross-validation.

Records sharing a DOI (null DOI = own group) always fall in the same fold. Each fold in turn is the validation part and
the other nine folds are the training part; every fold reruns the full pipeline through evaluate() of split_experiments.py
(training backgrounds, four methods at shape cap 150, three baselines, four T2 targets rebuilt on the validation fold,
T2 Spearman over scoreable 5M candidates). Writes only to results/supplementary_splits/cv10/.
Run from the project root:  python scripts/cv10.py
'''
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src import candidates as K
from src import data_io
from split_experiments import doi_clusters, evaluate

K_FOLDS = 10
OUT = ROOT / 'results' / 'supplementary_splits' / 'cv10'


def group_folds(clusters, k, rng):
    '''Shuffle groups, then give each group to the fold with the fewest records so far (balanced, group-pure).'''
    uniq, inv, cnt = np.unique(clusters, return_inverse=True, return_counts=True)
    fold_of_group = np.empty(len(uniq), dtype=int)
    size = np.zeros(k, dtype=int)
    for g in rng.permutation(len(uniq)):
        f = int(np.argmin(size))
        fold_of_group[g] = f
        size[f] += cnt[g]
    return fold_of_group[inv]


def main():
    t0 = time.time()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    rec = data_io.load_records(cfg)
    X, year, nm, names = rec['X'], rec['year'], rec['n_metal'], rec['names']
    edges = K.build_5m(nm, len(names))[1]
    clusters = doi_clusters(rec['meta'])
    fold = group_folds(clusters, K_FOLDS, np.random.default_rng(cfg['prediction']['optimizer']['base_seed'] + 9000))
    for f in range(K_FOLDS):
        if set(clusters[fold == f]) & set(clusters[fold != f]):
            raise RuntimeError('a DOI group is split across folds')
    OUT.mkdir(parents=True, exist_ok=True)
    enc = {'index': False, 'encoding': 'utf-8-sig'}
    rows, info = [], []
    for f in range(K_FOLDS):
        ev = fold == f
        r, i = evaluate(X[~ev], X[ev], nm, cfg, edges)
        for x in r:
            x['fold'] = f
        rows += r
        i.update(fold=f, eval_year_min=int(year[ev].min()), eval_year_max=int(year[ev].max()),
                 eval_share_2025plus=float((year[ev] >= 2025).mean()))
        info.append(i)
        print('fold', f, i, '(%.0fs)' % (time.time() - t0), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / 'cv10_5M_t2.csv', float_format='%.12g', **enc)
    pd.DataFrame(info).to_csv(OUT / 'cv10_folds_info.csv', **enc)
    g = res.groupby(['method_id', 'score_type', 'target_id'])['rho']
    summ = pd.DataFrame({'mean': g.mean(), 'sd': g.std(), 'min': g.min(), 'max': g.max(), 'n_folds': g.count()}).reset_index()
    summ.to_csv(OUT / 'cv10_5M_summary.csv', float_format='%.6g', **enc)
    with open(OUT / 'README.json', 'w', encoding='utf-8') as fh:
        json.dump({'scope': '5M only; four methods at shape cap 150 (log_EBGM, log_EB05) and three baselines; four T2 targets rebuilt on each validation fold',
                   'folds': 'DOI-grouped 10-fold CV over all 7,890 records (all years pooled); groups assigned greedily to the smallest fold after a seeded shuffle',
                   'seed': cfg['prediction']['optimizer']['base_seed'] + 9000, 'main_results_modified': False}, fh, indent=1, ensure_ascii=False)
    print('done in %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
