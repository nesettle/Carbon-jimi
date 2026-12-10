# -*- coding: utf-8 -*-
'''5-fold DOI-grouped CV on the 4-non-noble + 1-noble five-metal subset of 5M (5,005 candidates), full 7,890 records.
Eight scores (same CONFIGS as summary_tables.py), metrics: T2 Spearman vs T2_BiCM_EB and top-k overlap (k=50/100/150/200),
both computed inside the subset. Same fold seed as summary_tables.py (base_seed + 9005). Writes only to
results/supplementary_splits/summary_tables/ and a workbook on the Desktop.'''
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
from src import backgrounds as B, candidates as K, data_io, evaluation as EV, posterior_scores as PS
from src.future_targets import build_targets
from src.train_fit import check_background, fit_configs, window_backgrounds
from split_experiments import baseline_matrices, doi_clusters
from cv10 import group_folds
from summary_tables import CONFIGS, CAP, KS

NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
OUT = ROOT / 'results' / 'supplementary_splits' / 'summary_tables'


def evaluate(Xtr, Xev, nm, cfg, edges, sub):
    pc, bc, fc = cfg['prediction'], cfg['background'], cfg['future_targets']
    tr = window_backgrounds(Xtr, nm, bc); check_background(tr['diag'], bc)
    ok, _ = B.eligibility(tr['c'], tr['E'])
    pcx = dict(pc); pcx['shape_caps'] = [50, CAP]
    _, _, priors = fit_configs(tr, ok, pcx)
    bl = baseline_matrices(Xtr, nm)
    post, scores = {}, {}
    for label, bg, pk, sc in CONFIGS:
        if pk is None:
            v = bl[bg][tr['pi'], tr['pj']].astype(float); v[~np.isfinite(v)] = np.nan
        else:
            if (bg, pk) not in post:
                s = PS.score_pairs(tr['c'][ok], tr['E'][bg][ok], priors[(bg, pk, CAP)], pc['eb05_quantile'])
                if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
                    raise RuntimeError('EB05 root finding failed')
                post[(bg, pk)] = s
            v = np.full(len(ok), np.nan); v[ok] = post[(bg, pk)]['log_ebgm' if sc == 'log_EBGM' else 'log_eb05']
        scores[label] = v
    ev = window_backgrounds(Xev, nm, bc); check_background(ev['diag'], bc)
    okev, _ = B.eligibility(ev['c'], ev['E'])
    pcf = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'], 'optimizer': pc['optimizer']}
    T, _, _ = build_targets(ev, okev, fc, pcf)
    t2 = T['T2_BiCM_EB']
    cm = (ok & np.isfinite(t2))[edges].all(1) & sub
    t2c = K.edge_mean(t2, edges)
    idc = np.flatnonzero(cm)
    tgt = idc[np.argsort(-t2c[idc], kind='stable')]
    rows = []
    for label, *_ in CONFIGS:
        cs = K.edge_mean(scores[label], edges)
        rt, nt, _ = EV.spearman(cs[cm], t2c[cm])
        pred = idc[np.argsort(-cs[idc], kind='stable')]
        r = {'方法': label, 'T2-BiCM-EB': rt, 'n_candidates': nt}
        for k in KS:
            r['top%d' % k] = len(set(pred[:k]) & set(tgt[:k])) / k
        rows.append(r)
    return rows, {'n_train': int(len(Xtr)), 'n_eval': int(len(Xev)), 'n_candidates': int(cm.sum())}


def main():
    t0 = time.time()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    rec = data_io.load_records(cfg)
    X, nm, names = rec['X'], rec['n_metal'], rec['names']
    elems, edges = K.build_5m(nm, len(names))
    nidx = {names.index(e) for e in NOBLE}
    sub = np.array([sum(int(i) in nidx for i in row) == 1 for row in elems])
    if int(sub.sum()) != 5005:
        raise ValueError('expected 5,005 candidates, got %d' % sub.sum())
    clusters = doi_clusters(rec['meta'])
    fold = group_folds(clusters, 5, np.random.default_rng(cfg['prediction']['optimizer']['base_seed'] + 9005))
    rows, info = [], []
    for f in range(5):
        ev = fold == f
        if set(clusters[ev]) & set(clusters[~ev]):
            raise RuntimeError('a DOI group is split across folds')
        r, i = evaluate(X[~ev], X[ev], nm, cfg, edges, sub)
        for x in r: x['fold'] = f
        rows += r; i['fold'] = f; info.append(i)
        print('fold', f, i, '(%.0fs)' % (time.time() - t0), flush=True)
    cv = pd.DataFrame(rows)
    cols = ['T2-BiCM-EB'] + ['top%d' % k for k in KS]
    order = [c[0] for c in CONFIGS]
    mean = cv.groupby('方法')[cols].mean().reindex(order)
    sd = cv.groupby('方法')[cols].std().reindex(order)
    OUT.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUT / 'cv5_4nonnoble_1noble_per_fold.csv', index=False, encoding='utf-8-sig', float_format='%.6g')
    mean.add_suffix('_均值').join(sd.add_suffix('_标准差')).to_csv(OUT / 'cv5_4nonnoble_1noble_summary.csv', encoding='utf-8-sig', float_format='%.6g')
    tab = pd.DataFrame({c: ['%.3f ± %.3f' % (mean.loc[o, c], sd.loc[o, c]) for o in order] for c in cols}, index=order)
    defs = pd.DataFrame({'项目': ['任务', 'T2-BiCM-EB', 'topk', '五折交叉验证', '随机期望'],
                         '说明': ['4 种非贵金属 + 1 种贵金属的五元金属组合（5,005 个，5M 子集），全部 7,890 条记录，形状参数上限 150',
                                '子集内候选十边预测均值与十边 T2_BiCM_EB 均值的 Spearman；T2 在每折评价部分上重建',
                                '子集内预测前 k 名与 T2_BiCM_EB 前 k 名的重合比例 |交集|/k',
                                '按 DOI 整簇分 5 折（与全部 5M 汇总表同一分折），轮流 1 折评价、4 折训练；均值 ± 标准差',
                                'topk 重合比例的随机期望约为 k/5,005（k=200 时约 0.040）']})
    desk = Path.home() / 'Desktop' / '4非贵金属+1贵金属_五折汇总表.xlsx'
    with pd.ExcelWriter(desk, engine='openpyxl') as w:
        tab.reset_index().rename(columns={'index': '方法'}).to_excel(w, index=False, sheet_name='五折交叉验证')
        cv.round(4).to_excel(w, index=False, sheet_name='五折逐折结果')
        pd.DataFrame(info).to_excel(w, index=False, sheet_name='切分信息')
        defs.to_excel(w, index=False, sheet_name='指标说明')
    pd.set_option('display.width', 250)
    print(mean.round(3).to_string()); print(sd.round(3).to_string())
    print('wrote', desk, '(%.0fs)' % (time.time() - t0))


if __name__ == '__main__':
    main()
