# -*- coding: utf-8 -*-
'''Top-10 lists from ONE randomly chosen fold of the DOI-grouped 5-fold CV (same folds as summary_tables.py, seed base+9005).
Tasks: 5M (15,504), 4M1X (33,915), 4 non-noble + 1 noble five-metal subset of 5M (5,005).
Lists: BiCM + single Gamma log_EBGM / log_EB05 (cap 150), reduced paper cosine, popularity (all from the 4 training folds),
and the T2_BiCM_EB target top 10 (rebuilt on the held-out fold). Each predicted candidate also gets its target rank.
The fold is drawn with numpy default_rng(base_seed + 9100); the chosen fold is printed and saved.
Writes only to results/supplementary_splits/summary_tables/ and a workbook on the Desktop.
Run from the project root:  python scripts/cv5_top10_one_fold.py
'''
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import posterior_scores as PS
from src.future_targets import build_targets
from src.train_fit import check_background, fit_configs, window_backgrounds
from split_experiments import baseline_matrices, doi_clusters
from cv10 import group_folds

CAP = 150
TOPN = 10
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
CONFIGS = [('主线（BiCM+单Gamma）+EBGM', 'log_ebgm'), ('主线（BiCM+单Gamma）+EB05', 'log_eb05'),
           ('原论文余弦（简化）', 'BL_PaperCosine'), ('热度排序', 'BL_Popularity')]
OUT = ROOT / 'results' / 'supplementary_splits' / 'summary_tables'


def main_hashes():
    r = ROOT / 'results'
    skip = {'cap_sweep', 'supplementary_splits', 'acid_subset'}
    return {str(p.relative_to(r)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(r.rglob('*')) if p.is_file() and not (skip & set(p.parts))}


def label(elems, idx, names, nm, task):
    row = [int(v) for v in elems[idx]]
    if task == '4金属+1非金属':
        return '-'.join(names[i] for i in row[:4]) + ' + ' + names[row[4]]
    return '-'.join(names[i] for i in row)


def main():
    pre = main_hashes()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    pc, bc, fc = cfg['prediction'], cfg['background'], cfg['future_targets']
    rec = data_io.load_records(cfg)
    X, nm, names = rec['X'], rec['n_metal'], rec['names']
    e5, g5 = K.build_5m(nm, len(names))
    e4, g4 = K.build_4m1x(nm, len(names))
    nidx = {names.index(e) for e in NOBLE}
    pt = names.index('Pt')
    tasks = {'5M': (e5, g5, np.ones(len(e5), bool)),
             '4金属+1非金属': (e4, g4, np.ones(len(e4), bool)),
             '4非贵金属+1贵金属': (e5, g5, np.array([sum(int(i) in nidx for i in r) == 1 for r in e5])),
             'Pt基五元金属': (e5, g5, np.array([pt in set(int(i) for i in r) for r in e5]))}
    clusters = doi_clusters(rec['meta'])
    fold = group_folds(clusters, 5, np.random.default_rng(pc['optimizer']['base_seed'] + 9005))
    f = int(np.random.default_rng(pc['optimizer']['base_seed'] + 9100).integers(5))
    ev = fold == f
    if set(clusters[ev]) & set(clusters[~ev]):
        raise RuntimeError('a DOI group is split across folds')
    Xtr, Xev = X[~ev], X[ev]
    print('chosen fold', f, 'train', len(Xtr), 'eval', len(Xev), flush=True)

    tr = window_backgrounds(Xtr, nm, bc)
    check_background(tr['diag'], bc)
    ok, _ = B.eligibility(tr['c'], tr['E'])
    pcx = dict(pc)
    pcx['shape_caps'] = [50, CAP]
    _, _, priors = fit_configs(tr, ok, pcx)
    s = PS.score_pairs(tr['c'][ok], tr['E']['bicm'][ok], priors[('bicm', 'single', CAP)], pc['eb05_quantile'])
    if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
        raise RuntimeError('EB05 root finding failed')
    bl = baseline_matrices(Xtr, nm)
    scores = {}
    for lab, key in CONFIGS:
        if key.startswith('BL_'):
            v = bl[key][tr['pi'], tr['pj']].astype(float)
            v[~np.isfinite(v)] = np.nan
        else:
            v = np.full(len(ok), np.nan)
            v[ok] = s[key]
        scores[lab] = v
    evw = window_backgrounds(Xev, nm, bc)
    check_background(evw['diag'], bc)
    okev, _ = B.eligibility(evw['c'], evw['E'])
    pcf = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'], 'optimizer': pc['optimizer']}
    T, _, _ = build_targets(evw, okev, fc, pcf)
    t2 = T['T2_BiCM_EB']

    rows = []
    for tname, (elems, edges, sub) in tasks.items():
        cm = (ok & np.isfinite(t2))[edges].all(1) & sub
        idc = np.flatnonzero(cm)
        t2c = K.edge_mean(t2, edges)
        tgt = idc[np.argsort(-t2c[idc], kind='stable')]
        trank = {int(c): r + 1 for r, c in enumerate(tgt)}
        top_t = set(int(c) for c in tgt[:TOPN])
        for lab, _ in CONFIGS:
            cs = K.edge_mean(scores[lab], edges)
            pred = idc[np.argsort(-cs[idc], kind='stable')]
            for r, c in enumerate(pred[:TOPN], 1):
                rows.append({'任务': tname, '榜单': lab, '排名': r, '候选': label(elems, c, names, nm, tname),
                             '分数': round(float(cs[c]), 4), '在T2目标中的名次': trank[int(c)],
                             '是否在T2目标前10': '是' if int(c) in top_t else ''})
        for r, c in enumerate(tgt[:TOPN], 1):
            rows.append({'任务': tname, '榜单': 'T2-BiCM-EB（评价折目标）', '排名': r, '候选': label(elems, c, names, nm, tname),
                         '分数': round(float(t2c[c]), 4), '在T2目标中的名次': r, '是否在T2目标前10': '是'})
        print(tname, 'candidates', len(idc), flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / ('cv5_top10_fold%d.csv' % f), index=False, encoding='utf-8-sig')
    desk = Path.home() / 'Desktop' / ('三个任务_Top10_第%d折.xlsx' % f)
    with pd.ExcelWriter(desk, engine='openpyxl') as w:
        df.to_excel(w, index=False, sheet_name='Top10汇总')
        for tname in tasks:
            df[df['任务'] == tname].to_excel(w, index=False, sheet_name=tname[:31])
        pd.DataFrame({'项目': ['选中的折', '训练/评价记录数', '分数', 'T2目标', '随机方式'],
                      '说明': ['第 %d 折（0–4 编号）' % f, '%d / %d' % (len(Xtr), len(Xev)),
                             '四种分数都只用另外 4 折（训练部分）计算，形状参数上限 150；候选分数为十边均值',
                             'T2_BiCM_EB 在被选中的评价折上重建；"在T2目标中的名次"为该候选在任务内的目标名次',
                             'numpy default_rng(base_seed+9100).integers(5)，分折与之前五折汇总表相同']}).to_excel(w, index=False, sheet_name='说明')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 300)
    print(df.to_string(index=False))
    post = main_hashes()
    print('main files changed:', [k for k in pre if post.get(k) != pre[k]])
    print('wrote', desk)


if __name__ == '__main__':
    main()
