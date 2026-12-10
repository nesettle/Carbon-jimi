# -*- coding: utf-8 -*-
'''Stage 3a: bounded single-Gamma / two-Gamma prior fitting (shape-rate, mean = a/b).

Source mapping: marginal likelihood from C1 (_ll) and C2 (nb_logpmf, negll); multi-start idea from C2 / C4 / C6.
Changes: true box bounds in log(shape), log(rate), logit(w) via L-BFGS-B (no clipping inside the objective and no
post-hoc clipping); reproducible fixed starts, seeded random starts and optional warm starts; every start is logged;
components are ordered by ascending prior mean (weights swap with them).
'''
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

TOL_BOUND = 1e-6


def nb_logpmf(c, e, a, b):
    return gammaln(a + c) - gammaln(a) - gammaln(c + 1) + a * np.log(b / (b + e)) + c * np.log(e / (b + e))


def logit(p):
    return float(np.log(p / (1.0 - p)))


def expit(z):
    return 1.0 / (1.0 + np.exp(-z))


def nll_single(t, c, e):
    return -float(nb_logpmf(c, e, np.exp(t[0]), np.exp(t[1])).sum())


def nll_double(t, c, e):
    a1, b1, a2, b2, w = np.exp(t[0]), np.exp(t[1]), np.exp(t[2]), np.exp(t[3]), expit(t[4])
    l1 = np.log(w) + nb_logpmf(c, e, a1, b1)
    l2 = np.log1p(-w) + nb_logpmf(c, e, a2, b2)
    return -float(np.logaddexp(l1, l2).sum())


def limits(pc, amax, kind):
    la = (float(np.log(pc['shape_min'])), float(np.log(float(amax))))
    lb = (float(np.log(pc['rate_min'])), float(np.log(pc['rate_max'])))
    if kind == 'single':
        return [la, lb]
    return [la, lb, la, lb, (logit(pc['mixture_weight_min']), logit(pc['mixture_weight_max']))]


def make_starts(kind, lim, seed, extra=(), n_random=2):
    if kind == 'single':
        fixed = [np.log([0.5, 0.5]), np.log([1.0, 1.0]), np.log([4.0, 4.5]), np.log([2.0, 3.0]), np.log([10.0, 10.0])]
    else:
        base = [([0.2, 0.1, 2, 4], 0.0), ([1, 1, 5, 5], -1.0), ([3, 1, 8, 10], 1.0), ([0.5, 0.5, 20, 20], -2.0), ([4, 1, 5, 6], -3.0)]
        fixed = [np.r_[np.log(v), w] for v, w in base]
    rng = np.random.default_rng(seed)
    rand = [np.array([lo + rng.random() * (hi - lo) for lo, hi in lim]) for _ in range(n_random)]
    out = []
    for x in fixed + [np.asarray(v, float) for v in extra] + rand:
        out.append(np.array([min(max(xi, lo), hi) for xi, (lo, hi) in zip(x, lim)]))
    return out


def run_starts(fun, starts, lim, c, e, maxiter):
    recs = []
    for i, x0 in enumerate(starts):
        r = minimize(fun, x0, args=(c, e), method='L-BFGS-B', bounds=lim, options={'maxiter': maxiter, 'ftol': 1e-15, 'gtol': 1e-10})
        recs.append({'start_id': i, 'x0': [float(v) for v in x0], 'x': [float(v) for v in r.x], 'nll': float(r.fun), 'success': bool(r.success), 'nit': int(r.nit), 'message': str(r.message)})
    return recs


def select(recs, lim):
    ok = [r for r in recs if r['success'] and np.isfinite(r['nll']) and all(lo - 1e-12 <= v <= hi + 1e-12 for v, (lo, hi) in zip(r['x'], lim))]
    if not ok:
        raise RuntimeError('no converged legal start: fix the optimiser instead of relaxing the model')
    best = min(ok, key=lambda r: r['nll'])
    others = sorted(r['nll'] for r in ok if r is not best and abs(r['nll'] - best['nll']) > 1e-9)
    return best, (others[0] - best['nll'] if others else float('nan'))


def bound_flags(x, lim, names):
    fl = {}
    for v, (lo, hi), nm in zip(x, lim, names):
        fl[nm + '_at_lo'] = bool(v - lo < TOL_BOUND)
        fl[nm + '_at_hi'] = bool(hi - v < TOL_BOUND)
    return fl


def fit_single(c, e, amax, pc, seed, extra=()):
    lim = limits(pc, amax, 'single')
    recs = run_starts(nll_single, make_starts('single', lim, seed, extra), lim, c, e, pc['optimizer']['maxiter'])
    best, gap = select(recs, lim)
    x = np.array(best['x'])
    a, b = float(np.exp(x[0])), float(np.exp(x[1]))
    res = {'kind': 'single', 'amax': float(amax), 'a': a, 'b': b, 'mean': a / b, 'cv': a ** -0.5, 'nll': best['nll'], 'n_pairs': int(len(c)), 'x_log': x.tolist(), 'best_start': best['start_id'], 'second_best_gap': gap, 'n_starts': len(recs), 'n_success': int(sum(r['success'] for r in recs))}
    res.update(bound_flags(x, lim, ['a', 'b']))
    return res, recs


def fit_double(c, e, amax, pc, seed, extra=()):
    lim = limits(pc, amax, 'double')
    recs = run_starts(nll_double, make_starts('double', lim, seed, extra), lim, c, e, pc['optimizer']['maxiter'])
    best, gap = select(recs, lim)
    x = np.array(best['x'])
    a1, b1, a2, b2 = np.exp(x[:4])
    w = float(expit(x[4]))
    if a1 / b1 > a2 / b2:
        a1, b1, a2, b2, w = a2, b2, a1, b1, 1.0 - w
        x = np.r_[np.log([a1, b1, a2, b2]), logit(w)]
    m1, m2, cv1, cv2 = a1 / b1, a2 / b2, a1 ** -0.5, a2 ** -0.5
    gap_rel = abs(m1 - m2) / max(m1, m2)
    res = {'kind': 'double', 'amax': float(amax), 'a1': float(a1), 'b1': float(b1), 'a2': float(a2), 'b2': float(b2), 'w': w, 'mean1': float(m1), 'mean2': float(m2), 'cv1': float(cv1), 'cv2': float(cv2), 'mean_gap_rel': float(gap_rel), 'components_nearly_identical': bool(gap_rel < 0.05 and abs(cv1 - cv2) / max(cv1, cv2) < 0.05), 'nll': best['nll'], 'n_pairs': int(len(c)), 'x_log': x.tolist(), 'best_start': best['start_id'], 'second_best_gap': gap, 'n_starts': len(recs), 'n_success': int(sum(r['success'] for r in recs))}
    res.update(bound_flags(x, lim, ['a1', 'b1', 'a2', 'b2', 'w']))
    return res, recs


def as_prior(res):
    if res['kind'] == 'single':
        return {'kind': 'single', 'a': res['a'], 'b': res['b']}
    return {'kind': 'double', 'a1': res['a1'], 'b1': res['b1'], 'a2': res['a2'], 'b2': res['b2'], 'w': res['w']}
