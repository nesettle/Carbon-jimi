# -*- coding: utf-8 -*-
import numpy as np
from scipy.stats import spearmanr

from src import affinity as AF
from src import candidates as K
from src import evaluation as EV


def test_spearman_ties_match_scipy_and_na_cases():
    a = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 7.0])
    b = np.array([2.0, 1.0, 3.0, 3.0, 4.0, 9.0, 8.0])
    r, n, why = EV.spearman(a, b)
    assert n == 7 and why == ''
    assert abs(r - spearmanr(a, b)[0]) < 1e-12
    r2, _, why2 = EV.spearman(np.ones(5), np.arange(5.0))
    assert np.isnan(r2) and why2 == 'constant prediction'
    r3, _, why3 = EV.spearman(np.arange(5.0), np.ones(5))
    assert np.isnan(r3) and why3 == 'constant target'
    r4, n4, _ = EV.spearman(np.array([1.0, np.nan, 2.0]), np.array([1.0, 2.0, 3.0]))
    assert np.isnan(r4) and n4 == 2


def test_partner_lists_use_global_pair_ids():
    nm, ne = 6, 11
    pid = K.pair_id_matrix(ne)
    partners, ids = AF.partner_ids(nm, ne, 'MM')[2]
    assert list(partners) == [0, 1, 3, 4, 5] and (ids == pid[2, partners]).all()
    partners, ids = AF.partner_ids(nm, ne, 'MN')[2]
    assert list(partners) == list(range(6, 11)) and (ids == pid[2, partners]).all()


def test_common_pair_mask_requires_all_targets_finite():
    te = np.array([True, True, True, False])
    T = {'a': np.array([1.0, np.nan, 2.0, 3.0]), 'b': np.array([1.0, 2.0, 3.0, 4.0])}
    assert list(EV.common_pair_mask(te, T)) == [True, False, True, False]


def test_affinity_min_partners_common_list_and_macro_average():
    nm, ne = 6, 11
    npair = ne * (ne - 1) // 2
    rng = np.random.default_rng(0)
    s1, s2, t = rng.random(npair), rng.random(npair), rng.random(npair)
    S = {sc: {('M1', 150): s1, ('M2', 150): s2} for sc in EV.SCORES}
    pm = np.ones(npair, dtype=bool)
    pid = K.pair_id_matrix(ne)
    pm[pid[0, [6, 7]]] = False
    names = ['m%d' % i for i in range(nm)] + ['x%d' % i for i in range(ne - nm)]
    df = AF.per_seed(S, {'t': t}, pm, names, nm, ne, 4)
    bad = df[(df['category'] == 'MN') & (df['seed_metal'] == 'm0')]
    assert (~bad['valid']).all() and (~bad['in_common_list']).all()
    assert bad['reason'].str.contains('fewer than 4').all()
    mm = df[df['category'] == 'MM']
    assert mm['valid'].all() and mm['in_common_list'].all()
    summ = AF.summarize(df, nm)
    mn = summ[summ['category'] == 'MN']
    assert (mn['n_common_lists'] == nm - 1).all() and (mn['n_excluded_lists'] == 1).all()
    row = summ[(summ['method_id'] == 'M1') & (summ['category'] == 'MM') & (summ['score_type'] == 'log_EBGM')].iloc[0]
    part = AF.partner_ids(nm, ne, 'MM')
    manual = np.mean([EV.spearman(s1[part[m][1]], t[part[m][1]])[0] for m in range(nm)])
    assert abs(row['affinity_macro'] - manual) < 1e-12
