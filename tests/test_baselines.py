# -*- coding: utf-8 -*-
import numpy as np

from src import baselines as BL
from test_core_numerics import toy_matrix


def test_paper_cosine_equals_mean_pairwise_record_cosine():
    X = toy_matrix(seed=11, n=150)
    nm, ne = 6, X.shape[1]
    S = BL.paper_cosine(X, nm)

    def unit(block):
        Bk = X[:, block].astype(float)
        nr = np.linalg.norm(Bk, axis=1, keepdims=True)
        return np.divide(Bk, nr, out=np.zeros_like(Bk), where=nr > 0)

    UM, UX = unit(np.arange(nm)), unit(np.arange(nm, ne))
    for i, j in [(0, 1), (2, 5), (1, 7), (6, 8), (3, 3)]:
        Pi, Pj = X[:, i] == 1, X[:, j] == 1
        ref = 0.5 * ((UM[Pi] @ UM[Pj].T).mean() + (UX[Pi] @ UX[Pj].T).mean())
        assert abs(S[i, j] - ref) < 1e-12


def test_binary_cosine_and_popularity():
    X = toy_matrix(seed=4, n=200)
    C = X.T @ X
    n = X.sum(0)
    S = BL.binary_cosine(X)
    assert np.allclose(S, C / np.sqrt(np.outer(n, n)))
    assert np.allclose(np.diag(S), 1.0)
    assert np.allclose(BL.popularity(X), np.log(n)[:, None] + np.log(n)[None, :])


def test_baseline_pair_scores_ignore_rows_outside_the_given_matrix():
    X = toy_matrix(seed=9, n=300)
    a = BL.pair_scores(X[:200], 6)
    junk = X.copy()
    junk[200:] = 1 - junk[200:]
    b = BL.pair_scores(junk[:200], 6)
    for k in a:
        assert np.array_equal(a[k], b[k])
