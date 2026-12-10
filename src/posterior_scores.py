# -*- coding: utf-8 -*-
'''Stage 3b: posterior log-EBGM and EB05 (5% posterior quantile by numerical CDF root finding).

Source mapping: C2 mgps_post (gammainc + brentq idea, mixture posterior weights Q).
Changes: the root is found in t = log(q) with adaptive bracketing (no fixed [1e-12, 1e4] interval, no Monte Carlo);
single and double Gamma use the same root finder; bracket, iterations and CDF residual are stored.
No EB05 <= EBGM assertion is made: it does not hold for general mixture posteriors.
'''
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma, gammainc

from src.gamma_models import nb_logpmf

T_LIMIT = 700.0


def components(c, e, prior):
    '''Posterior as [(weight, shape, rate), ...] with arrays over pairs, plus Q (None for a single Gamma).'''
    c, e = np.asarray(c, float), np.asarray(e, float)
    if prior['kind'] == 'single':
        return [(np.ones_like(c), prior['a'] + c, prior['b'] + e)], None
    l1 = np.log(prior['w']) + nb_logpmf(c, e, prior['a1'], prior['b1'])
    l2 = np.log1p(-prior['w']) + nb_logpmf(c, e, prior['a2'], prior['b2'])
    z = np.logaddexp(l1, l2)
    q1, q2 = np.exp(l1 - z), np.exp(l2 - z)
    return [(q1, prior['a1'] + c, prior['b1'] + e), (q2, prior['a2'] + c, prior['b2'] + e)], q1


def log_ebgm(comps):
    return sum(w * (digamma(s) - np.log(r)) for w, s, r in comps)


def _cdf_minus(t, comps, i, p):
    x = np.exp(t)
    return sum(w[i] * gammainc(s[i], r[i] * x) for w, s, r in comps if w[i] > 0.0) - p


def eb05_one(comps, i, p=0.05):
    '''Root of F(exp(t)) = p. Returns (t, bracket_lo, bracket_hi, iterations, abs residual, converged).'''
    f = lambda t: _cdf_minus(t, comps, i, p)
    t0 = float(np.log(sum(w[i] * s[i] / r[i] for w, s, r in comps)))
    t0 = min(max(t0, -T_LIMIT + 1.0), T_LIMIT - 1.0)
    f0 = f(t0)
    if f0 == 0.0:
        return t0, t0, t0, 0, 0.0, True
    lo = hi = t0
    step = 1.0
    if f0 < 0:
        while True:
            hi = t0 + step
            if hi > T_LIMIT:
                raise RuntimeError('EB05 bracket exceeds the log-scale limit at pair index %d' % i)
            if f(hi) >= 0:
                break
            lo = hi
            step *= 2.0
    else:
        while True:
            lo = t0 - step
            if lo < -T_LIMIT:
                raise RuntimeError('EB05 bracket exceeds the log-scale limit at pair index %d' % i)
            if f(lo) <= 0:
                break
            hi = lo
            step *= 2.0
    t, r = brentq(f, lo, hi, xtol=1e-14, rtol=4 * np.finfo(float).eps, maxiter=500, full_output=True)
    return float(t), lo, hi, int(r.iterations), abs(f(t)), bool(r.converged)


def eb05_table(comps, p=0.05):
    rows = np.array([eb05_one(comps, i, p) for i in range(len(comps[0][1]))], dtype=float)
    return {'log_eb05': rows[:, 0], 'bracket_lo': rows[:, 1], 'bracket_hi': rows[:, 2], 'iterations': rows[:, 3].astype(int), 'cdf_resid': rows[:, 4], 'converged': rows[:, 5].astype(bool)}


def score_pairs(c, e, prior, p=0.05):
    comps, q = components(c, e, prior)
    out = {'log_ebgm': log_ebgm(comps), 'Q': q}
    out.update(eb05_table(comps, p))
    return out
