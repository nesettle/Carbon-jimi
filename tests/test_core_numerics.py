# -*- coding: utf-8 -*-
import numpy as np
from scipy.special import digamma
from scipy.stats import gamma as gd

from src import backgrounds as B
from src import candidates as K
from src import gamma_models as G
from src import posterior_scores as PS


def toy_matrix(seed=3, n=400, nm=6, nx=3):
    rng = np.random.default_rng(seed)
    p = np.arange(1, nm + 1) / np.arange(1, nm + 1).sum()
    X = np.zeros((n, nm + nx), dtype=np.int64)
    for r in range(n):
        km = rng.choice([0, 1, 1, 2, 2, 3, 4])
        kx = rng.choice([0, 1, 1, 2])
        X[r, rng.choice(nm, km, replace=False, p=p)] = 1
        X[r, nm + rng.choice(nx, kx, replace=False)] = 1
    return X


C_TEST = np.array([0, 0, 1, 5, 40, 756.0])
E_TEST = np.array([0.1, 3.0, 0.7, 2.0, 30.0, 499.0])


def test_simple_background_formula():
    X = toy_matrix()
    n = X.sum(0)
    assert np.allclose(B.simple_background(X), np.outer(n, n) / len(X))


def test_bicm_degree_constraints_and_pair_totals():
    X = toy_matrix()
    E, P, fits = B.bicm_background(X, 6, 1e-13, 20000)
    d = B.bicm_diagnostics(X, 6, E, P, fits)
    assert d['converged_M'] and d['converged_X']
    assert d['row_resid_max'] < 1e-9 and d['col_resid_max_std'] < 1e-9
    for t in ('MM', 'MN', 'NN'):
        assert d['pair_total_%s_rel_resid' % t] < 1e-9


def test_bicm_expectation_matches_per_record_loop():
    X = toy_matrix(seed=5, n=120)
    nm, ne = 6, X.shape[1]
    E, P, _ = B.bicm_background(X, nm, 1e-13, 20000)
    E2 = np.zeros((ne, ne))
    for r in range(len(X)):
        for idx in (np.arange(nm), np.arange(nm, ne)):
            k = X[r, idx].sum()
            if k >= 2:
                u = k * (k - 1) / (k ** 2 - (P[r, idx] ** 2).sum())
                for a in idx:
                    for b in idx:
                        if a != b:
                            E2[a, b] += u * P[r, a] * P[r, b]
        for a in range(nm):
            for b in range(nm, ne):
                E2[a, b] += P[r, a] * P[r, b]
                E2[b, a] += P[r, a] * P[r, b]
    assert np.allclose(E, E2, rtol=1e-10, atol=1e-12)


def test_eb05_single_gamma_matches_scipy():
    prior = {'kind': 'single', 'a': 4.27, 'b': 4.53}
    s = PS.score_pairs(C_TEST, E_TEST, prior)
    ref = np.log(gd.ppf(0.05, prior['a'] + C_TEST, scale=1 / (prior['b'] + E_TEST)))
    assert np.abs(s['log_eb05'] - ref).max() < 1e-9
    assert s['cdf_resid'].max() < 1e-8 and s['converged'].all()
    assert np.allclose(s['log_ebgm'], digamma(prior['a'] + C_TEST) - np.log(prior['b'] + E_TEST))


def test_double_gamma_component_swap_invariant():
    p1 = {'kind': 'double', 'a1': 5.2, 'b1': 5.8, 'a2': 50.0, 'b2': 12.8, 'w': 0.97}
    p2 = {'kind': 'double', 'a1': 50.0, 'b1': 12.8, 'a2': 5.2, 'b2': 5.8, 'w': 0.03}
    s1, s2 = PS.score_pairs(C_TEST, E_TEST, p1), PS.score_pairs(C_TEST, E_TEST, p2)
    assert np.allclose(s1['log_ebgm'], s2['log_ebgm'], atol=1e-9)
    assert np.allclose(s1['log_eb05'], s2['log_eb05'], atol=1e-8)
    assert s1['cdf_resid'].max() < 1e-8


def test_identical_components_reduce_to_single_gamma():
    pd_ = {'kind': 'double', 'a1': 4.0, 'b1': 4.5, 'a2': 4.0, 'b2': 4.5, 'w': 0.4}
    ps = {'kind': 'single', 'a': 4.0, 'b': 4.5}
    sd, ss = PS.score_pairs(C_TEST, E_TEST, pd_), PS.score_pairs(C_TEST, E_TEST, ps)
    assert np.allclose(sd['log_ebgm'], ss['log_ebgm'], atol=1e-9)
    assert np.allclose(sd['log_eb05'], ss['log_eb05'], atol=1e-8)


def test_fit_respects_bounds():
    X = toy_matrix(n=600)
    pi, pj = np.triu_indices(X.shape[1], 1)
    c = (X.T @ X)[pi, pj].astype(float)
    e = B.simple_background(X)[pi, pj]
    pc = {'shape_min': 0.05, 'rate_min': 0.001, 'rate_max': 1000, 'mixture_weight_min': 0.01,
          'mixture_weight_max': 0.99, 'optimizer': {'maxiter': 3000}}
    res, recs = G.fit_double(c, e, 50, pc, 1)
    for k in ('a1', 'a2'):
        assert 0.05 - 1e-9 <= res[k] <= 50 + 1e-9
    for k in ('b1', 'b2'):
        assert 0.001 - 1e-9 <= res[k] <= 1000 + 1e-9
    assert 0.01 - 1e-9 <= res['w'] <= 0.99 + 1e-9
    assert res['mean1'] <= res['mean2']
    assert len(recs) >= 4


def test_ten_edge_equal_weights():
    pi, pj, kind = B.pair_arrays(27, 20)
    _, edges = K.build_4m1x(20, 27)
    m = K.edge_mean(np.where(kind == 'MM', 1.0, 0.0), edges)
    assert np.allclose(m, 0.6)


def test_candidate_universes_and_global_indices():
    pi, pj, kind = B.pair_arrays(27, 20)
    e5, g5 = K.build_5m(20, 27)
    e4, g4 = K.build_4m1x(20, 27)
    K.validate('5M', e5, g5, pi, pj, kind, 15504)
    K.validate('4M1X', e4, g4, pi, pj, kind, 33915)
    assert (e4[:, :4] < 20).all() and (e4[:, 4] >= 20).all()
    want = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (0, 20), (1, 20), (2, 20), (3, 20)]
    assert [(int(pi[t]), int(pj[t])) for t in g4[0]] == want
    s = np.arange(len(pi), dtype=float)
    ids, vals = K.weakest_edge(s, g5)
    assert np.allclose(vals, s[g5].min(1)) and (s[ids] == vals).all()
