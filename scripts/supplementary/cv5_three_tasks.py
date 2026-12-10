# -*- coding: utf-8 -*-
'''DOI-grouped 5-fold CV (same folds as summary_tables.py, seed base+9005), full 7,890 records, shape cap 150.
Tasks: 4M1X (33,915), 4 non-noble + 1 noble five-metal subset of 5M (5,005), Pt-based five-metal subset of 5M (3,876).
Scores: BiCM + single Gamma log_EBGM / log_EB05, reduced paper cosine, popularity.
Metrics inside each task: T2 Spearman vs T2_BiCM_EB (rebuilt on each validation fold), Spearman with training popularity,
top-k overlap with the T2_BiCM_EB top-k (k = 50/100/150/200).
Writes only to results/supplementary_splits/summary_tables/ and a workbook on the Desktop.
Run from the project root:  python scripts/cv5_three_tasks.py
'''
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from src import backgrounds as B
from src import candidates as K
from src import data_io
from src import evaluation as EV
from src import posterior_scores as PS
from src.future_targets import build_targets
from src.train_fit import check_background, fit_configs, window_backgrounds
from split_experiments import baseline_matrices, doi_clusters
from cv10 import group_folds

CAP = 150
KS = (50, 100, 150, 200)
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
CONFIGS = [('主线（BiCM+单Gamma）+EBGM', 'log_ebgm'), ('主线（BiCM+单Gamma）+EB05', 'log_eb05'),
           ('原论文余弦（简化）', 'BL_PaperCosine'), ('热度排序', 'BL_Popularity')]
OUT = ROOT / 'results' / 'supplementary_splits' / 'summary_tables'


def evaluate(Xtr, Xev, nm, cfg, tasks):
    pc, bc, fc = cfg['prediction'], cfg['background'], cfg['future_targets']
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
    for label, key in CONFIGS:
        if key.startswith('BL_'):
            v = bl[key][tr['pi'], tr['pj']].astype(float)
            v[~np.isfinite(v)] = np.nan
        else:
            v = np.full(len(ok), np.nan)
            v[ok] = s[key]
        scores[label] = v
    n = Xtr.sum(0).astype(float)
    with np.errstate(divide='ignore'):
        H = np.log(n[tr['pi']]) + np.log(n[tr['pj']])
    ev = window_backgrounds(Xev, nm, bc)
    check_background(ev['diag'], bc)
    okev, _ = B.eligibility(ev['c'], ev['E'])
    pcf = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'], 'optimizer': pc['optimizer']}
    T, _, _ = build_targets(ev, okev, fc, pcf)
    t2 = T['T2_BiCM_EB']
    rows, info = [], {}
    for tname, (edges, sub) in tasks.items():
        cm = (ok & np.isfinite(t2))[edges].all(1) & sub
        ctr = ok[edges].all(1) & sub
        t2c, hc = K.edge_mean(t2, edges), K.edge_mean(H, edges)
        idc = np.flatnonzero(cm)
        tgt = idc[np.argsort(-t2c[idc], kind='stable')]
        for label, _ in CONFIGS:
            cs = K.edge_mean(scores[label], edges)
            rt, _, _ = EV.spearman(cs[cm], t2c[cm])
            rp, _, _ = EV.spearman(cs[ctr], hc[ctr])
            pred = idc[np.argsort(-cs[idc], kind='stable')]
            r = {'任务': tname, '方法': label, 'T2-BiCM-EB': rt, '热度相关': rp}
            for k in KS:
                r['top%d' % k] = len(set(pred[:k]) & set(tgt[:k])) / k
            rows.append(r)
        info['候选数_' + tname] = int(cm.sum())
    info.update(n_train=int(len(Xtr)), n_eval=int(len(Xev)))
    return rows, info


def main_hashes():
    r = ROOT / 'results'
    skip = {'cap_sweep', 'supplementary_splits', 'acid_subset'}
    return {str(p.relative_to(r)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(r.rglob('*')) if p.is_file() and not (skip & set(p.parts))}


def main():
    t0 = time.time()
    pre = main_hashes()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    rec = data_io.load_records(cfg)
    X, nm, names = rec['X'], rec['n_metal'], rec['names']
    e5, g5 = K.build_5m(nm, len(names))
    e4, g4 = K.build_4m1x(nm, len(names))
    nidx = {names.index(e) for e in NOBLE}
    pt = names.index('Pt')
    tasks = {'4金属+1非金属': (g4, np.ones(len(e4), bool)),
             '4非贵金属+1贵金属': (g5, np.array([sum(int(i) in nidx for i in r) == 1 for r in e5])),
             'Pt基五元金属': (g5, np.array([pt in set(int(i) for i in r) for r in e5]))}
    expect = {'4金属+1非金属': 33915, '4非贵金属+1贵金属': 5005, 'Pt基五元金属': 3876}
    for k, (_, sub) in tasks.items():
        if int(sub.sum()) != expect[k]:
            raise ValueError('%s: %d candidates, expected %d' % (k, sub.sum(), expect[k]))
    clusters = doi_clusters(rec['meta'])
    fold = group_folds(clusters, 5, np.random.default_rng(cfg['prediction']['optimizer']['base_seed'] + 9005))
    rows, info = [], []
    for f in range(5):
        ev = fold == f
        if set(clusters[ev]) & set(clusters[~ev]):
            raise RuntimeError('a DOI group is split across folds')
        r, i = evaluate(X[~ev], X[ev], nm, cfg, tasks)
        for x in r:
            x['fold'] = f
        rows += r
        i['fold'] = f
        info.append(i)
        print('fold', f, i, '(%.0fs)' % (time.time() - t0), flush=True)
    cv = pd.DataFrame(rows)
    cols = ['T2-BiCM-EB', '热度相关'] + ['top%d' % k for k in KS]
    g = cv.groupby(['任务', '方法'], sort=False)[cols]
    mean, sd = g.mean(), g.std()
    tab = pd.DataFrame({c: ['%.3f ± %.3f' % (m, s_) for m, s_ in zip(mean[c], sd[c])] for c in cols}, index=mean.index).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUT / 'cv5_three_tasks_per_fold.csv', index=False, encoding='utf-8-sig', float_format='%.6g')
    mean.add_suffix('_均值').join(sd.add_suffix('_标准差')).to_csv(OUT / 'cv5_three_tasks_summary.csv', encoding='utf-8-sig', float_format='%.6g')
    defs = pd.DataFrame({'项目': ['4金属+1非金属', '4非贵金属+1贵金属', 'Pt基五元金属', 'T2-BiCM-EB', '热度相关', 'topk', '五折交叉验证', '随机期望'],
                         '说明': ['4M1X 全部 33,915 个候选（20 选 4 金属 × 7 种非金属）',
                                '5M 中恰含 1 种贵金属（Ru、Rh、Pd、Ag、Ir、Pt、Au）的 5,005 个候选',
                                '5M 中含 Pt 的 3,876 个候选',
                                '任务内候选十边预测均值与十边 T2_BiCM_EB 均值的 Spearman；T2 在每折评价部分上重建',
                                '任务内候选十边预测均值与十边训练热度 H=log n_i+log n_j 均值的 Spearman，只作诊断',
                                '任务内预测前 k 名与 T2_BiCM_EB 前 k 名的重合比例 |交集|/k',
                                '全部 7,890 条，按 DOI 整簇分 5 折（与之前 5M 汇总表同一分折），轮流 1 折评价、4 折训练；均值 ± 标准差',
                                'topk 随机期望约 k/候选数（k=200 时：4M1X 约 0.006，4非贵1贵 约 0.040，Pt基 约 0.052）']})
    desk = Path.home() / 'Desktop' / '三个任务_五折汇总表.xlsx'
    with pd.ExcelWriter(desk, engine='openpyxl') as w:
        tab.to_excel(w, index=False, sheet_name='五折交叉验证')
        cv.round(4).to_excel(w, index=False, sheet_name='五折逐折结果')
        pd.DataFrame(info).to_excel(w, index=False, sheet_name='切分信息')
        defs.to_excel(w, index=False, sheet_name='指标说明')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 20)
    print(mean.round(3).to_string())
    print(sd.round(3).to_string())
    post = main_hashes()
    print('main files changed:', [k for k in pre if post.get(k) != pre[k]])
    print('wrote', desk, '(%.0fs)' % (time.time() - t0))


if __name__ == '__main__':
    main()
