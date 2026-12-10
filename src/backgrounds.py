# -*- coding: utf-8 -*-
'''Stage 2: background models.

E_simple = n_i * n_j / N, and block-wise BiCM with the within-block pair-count correction (MN is never corrected).
Source mapping: C1 _bicm_fit / null_bicm / null_simple, C4 bicm_probs / pair_stats.
Changes: stop on degree-constraint residuals (not on parameter change); records are expanded to per-record
probabilities so grouped fitting and per-record expectation agree by construction; no top-level side effects.
'''
import numpy as np


def pair_arrays(n_elem, n_metal):
    pi, pj = np.triu_indices(n_elem, 1)
    kind = np.where(pj < n_metal, 'MM', np.where(pi < n_metal, 'MN', 'NN'))
    return pi, pj, kind


def cooccurrence(X):
    X = np.asarray(X, dtype=np.int64)
    return X.T @ X


def simple_background(X):
    X = np.asarray(X, dtype=np.int64)
    n = X.sum(0).astype(float)
    return np.outer(n, n) / len(X)


def fit_block(B, tol=1e-13, max_iter=20000):
    '''p_{k,i} = x_k y_i / (1 + x_k y_i) for one block (B: N x m, 0/1). Stops on degree-constraint residuals.'''
    B = np.asarray(B, dtype=np.int64)
    k, n, m = B.sum(1), B.sum(0).astype(float), B.shape[1]
    ks = np.unique(k[k > 0])
    info = {'degrees': [int(v) for v in ks], 'converged': True, 'iterations': 0, 'row_resid': 0.0, 'col_resid': 0.0}
    if len(ks) == 0:
        return {}, info
    act = n > 0
    if ks.max() >= act.sum():
        raise ValueError('full-degree record in block: p=1 boundary case is not supported')
    cnt = np.array([(k == v).sum() for v in ks], dtype=float)
    x = ks / m + 1e-3
    y = np.where(act, n / len(B) + 1e-3, 0.0)
    info['converged'] = False
    for it in range(1, max_iter + 1):
        x = ks / (y[None, :] / (1 + np.outer(x, y))).sum(1)
        y = np.where(act, n / ((cnt * x)[:, None] / (1 + np.outer(x, y))).sum(0), 0.0)
        p = np.outer(x, y)
        p = p / (1 + p)
        rr = float(np.abs(p.sum(1) - ks).max())
        cr = float((np.abs((cnt[:, None] * p).sum(0) - n) / np.maximum(1.0, n)).max())
        if rr <= tol and cr <= tol:
            info['converged'] = True
            break
    info.update(iterations=it, row_resid=rr, col_resid=cr)
    return {int(v): p[t] for t, v in enumerate(ks)}, info


def record_probs(B, lut):
    B = np.asarray(B, dtype=np.int64)
    k = B.sum(1)
    P = np.zeros(B.shape)
    for v, p in lut.items():
        P[k == v] = p
    return P


def bicm_background(X, n_metal, tol=1e-13, max_iter=20000):
    '''Returns (E, P, fits). Within a block: E_ij = sum_r u_r p_ri p_rj; across blocks: sum_r pM_ri pX_rj.'''
    X = np.asarray(X, dtype=np.int64)
    ne = X.shape[1]
    blocks = {'M': np.arange(n_metal), 'X': np.arange(n_metal, ne)}
    P, fits, E = np.zeros(X.shape), {}, np.zeros((ne, ne))
    for name, idx in blocks.items():
        lut, fits[name] = fit_block(X[:, idx], tol, max_iter)
        P[:, idx] = record_probs(X[:, idx], lut)
        Pb, kk = P[:, idx], X[:, idx].sum(1).astype(float)
        den = np.where(kk >= 2, kk ** 2 - (Pb ** 2).sum(1), 1.0)
        u = np.where(kk >= 2, kk * (kk - 1) / den, 0.0)
        E[np.ix_(idx, idx)] = (Pb * u[:, None]).T @ Pb
    mn = P[:, blocks['M']].T @ P[:, blocks['X']]
    E[np.ix_(blocks['M'], blocks['X'])] = mn
    E[np.ix_(blocks['X'], blocks['M'])] = mn.T
    np.fill_diagonal(E, 0.0)
    return E, P, fits


def _rel(expected, observed):
    return float(abs(expected - observed) / max(1.0, observed))


def bicm_diagnostics(X, n_metal, E, P, fits):
    X = np.asarray(X, dtype=np.int64)
    M, Xn = np.arange(n_metal), np.arange(n_metal, X.shape[1])
    kM, kX, n = X[:, M].sum(1), X[:, Xn].sum(1), X.sum(0)
    tri = lambda a: float(a[np.triu_indices(a.shape[0], 1)].sum())
    obs = {'MM': float((kM * (kM - 1) // 2).sum()), 'NN': float((kX * (kX - 1) // 2).sum()), 'MN': float((kM * kX).sum())}
    exp = {'MM': tri(E[np.ix_(M, M)]), 'NN': tri(E[np.ix_(Xn, Xn)]), 'MN': float(E[np.ix_(M, Xn)].sum())}
    d = {'row_resid_max': float(max(np.abs(P[:, M].sum(1) - kM).max(), np.abs(P[:, Xn].sum(1) - kX).max())),
         'col_resid_max_std': float((np.abs(P.sum(0) - n) / np.maximum(1, n)).max()),
         'converged_M': bool(fits['M']['converged']), 'converged_X': bool(fits['X']['converged']),
         'iterations_M': int(fits['M']['iterations']), 'iterations_X': int(fits['X']['iterations']),
         'all_finite': bool(np.isfinite(E).all()), 'symmetric': bool(np.allclose(E, E.T, rtol=1e-12, atol=1e-12))}
    for t in ('MM', 'NN', 'MN'):
        d['pair_total_%s_expected' % t], d['pair_total_%s_observed' % t] = exp[t], obs[t]
        d['pair_total_%s_rel_resid' % t] = _rel(exp[t], obs[t])
    return d


def eligibility(c, e_by_name):
    '''Section 5.5 rules. C=0 is kept; E=0 with C>0 is a bug (raise); E=0 with C=0 is flagged and excluded.'''
    reason = np.full(len(c), '', dtype=object)
    for name, e in e_by_name.items():
        if not np.isfinite(e).all() or (e < 0).any():
            raise ValueError('non-finite or negative E in ' + name)
        if ((e == 0) & (c > 0)).any():
            raise ValueError('E=0 with C>0 in ' + name + ': background or index error')
        z = (e == 0) & (c == 0) & (reason == '')
        reason[z] = name + ': E=0 and C=0'
    return reason == '', reason
