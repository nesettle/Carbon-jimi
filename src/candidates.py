# -*- coding: utf-8 -*-
'''Stage 4a: candidate catalogues and the single ten-edge index.

Source mapping: C3 CB5 / CB4X enumeration and C5 five-metal pair averaging. The C3 4M1X evaluation weighting bug
(six MM edges averaged into one term, then averaged with four MN terms) is replaced by ten equal-weight edges
(6 MM + 4 MN). The same edge index serves training scores, future T2 and weakest-edge lookup.
Global indices: metals 0..n_metal-1, nonmetals n_metal..n_elem-1 (never the local 0..6 offsets).
'''
import itertools

import numpy as np


def pair_id_matrix(n_elem):
    pi, pj = np.triu_indices(n_elem, 1)
    m = np.full((n_elem, n_elem), -1, dtype=np.int64)
    m[pi, pj] = np.arange(len(pi))
    m[pj, pi] = np.arange(len(pi))
    return m


def build_5m(n_metal, n_elem):
    m = pair_id_matrix(n_elem)
    elems = np.array(list(itertools.combinations(range(n_metal), 5)), dtype=np.int64)
    edges = np.array([[m[a, b] for a, b in itertools.combinations(cb, 2)] for cb in elems], dtype=np.int64)
    return elems, edges


def build_4m1x(n_metal, n_elem):
    m = pair_id_matrix(n_elem)
    elems, edges = [], []
    for cb in itertools.combinations(range(n_metal), 4):
        mm = [m[a, b] for a, b in itertools.combinations(cb, 2)]
        for x in range(n_metal, n_elem):
            elems.append(list(cb) + [x])
            edges.append(mm + [m[a, x] for a in cb])
    return np.array(elems, dtype=np.int64), np.array(edges, dtype=np.int64)


def candidate_ids(task, n):
    return np.array(['%s_%05d' % (task, i) for i in range(n)])


def validate(task, elems, edges, pi, pj, kind, expect_n):
    '''Raises on any structural problem; returns a dict of check results.'''
    n = len(elems)
    chk = {'count': n == expect_n, 'width': elems.shape[1] == 5 and edges.shape[1] == 10}
    srt = np.sort(elems, axis=1)
    chk['five_distinct'] = bool((np.diff(srt, axis=1) != 0).all())
    chk['no_duplicate_candidates'] = len(np.unique(srt, axis=0)) == n
    se = np.sort(edges, axis=1)
    chk['ten_distinct_edges'] = bool((np.diff(se, axis=1) != 0).all())
    a, b = pi[edges], pj[edges]
    chk['edges_inside_candidate'] = bool((a[:, :, None] == elems[:, None, :]).any(2).all() and (b[:, :, None] == elems[:, None, :]).any(2).all())
    k = kind[edges]
    n_mm, n_mn = (k == 'MM').sum(1), (k == 'MN').sum(1)
    want_mm, want_mn = (10, 0) if task == '5M' else (6, 4)
    chk['edge_kinds'] = bool((n_mm == want_mm).all() and (n_mn == want_mn).all())
    if not all(chk.values()):
        raise ValueError('candidate validation failed for %s: %s' % (task, chk))
    return chk


def edge_mean(score, edges):
    return np.asarray(score, dtype=float)[edges].mean(1)


def weakest_edge(score, edges):
    s = np.asarray(score, dtype=float)[edges]
    j = s.argmin(1)
    r = np.arange(len(edges))
    return edges[r, j], s[r, j]
