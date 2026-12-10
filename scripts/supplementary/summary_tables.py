# -*- coding: utf-8 -*-
'''Summary tables, 5M only, full 7,890-record table: eight scores x (T2 Spearman vs T2_BiCM_EB, popularity correlation,
top-k overlap with the T2_BiCM_EB top-k for k = 50/100/150/200, and top-k hit counts).
Validations: time split (train <= 2024, evaluate >= 2025) and DOI-grouped 5-fold cross-validation.
Top-k overlap = |predicted top k  intersect  target top k| / k over the candidates scored in both.
Top-k hits = number of the predicted top k whose five metals all occur together in at least one evaluation record.
Writes only to results/supplementary_splits/summary_tables/ and a workbook on the Desktop.
Run from the project root:  python scripts/summary_tables.py
'''
import sys
import time
from itertools import combinations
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
CONFIGS = [('主线（BiCM+单Gamma）+EBGM', 'bicm', 'single', 'log_EBGM'),
           ('主线（BiCM+单Gamma）+EB05', 'bicm', 'single', 'log_EB05'),
           ('原论文余弦（简化）', 'BL_PaperCosine', None, 'raw'),
           ('热度排序', 'BL_Popularity', None, 'raw'),
           ('Simple+单Gamma+EBGM', 'simple', 'single', 'log_EBGM'),
           ('Simple+单Gamma+EB05', 'simple', 'single', 'log_EB05'),
           ('BiCM+双Gamma+EBGM', 'bicm', 'double', 'log_EBGM'),
           ('BiCM+双Gamma+EB05', 'bicm', 'double', 'log_EB05')]
OUT = ROOT / 'results' / 'supplementary_splits' / 'summary_tables'


def evaluate(Xtr, Xev, nm, cfg, elems, edges, combo_id):
    pc, bc, fc = cfg['prediction'], cfg['background'], cfg['future_targets']
    tr = window_backgrounds(Xtr, nm, bc)
    check_background(tr['diag'], bc)
    ok, _ = B.eligibility(tr['c'], tr['E'])
    pcx = dict(pc)
    pcx['shape_caps'] = [50, CAP]
    _, _, priors = fit_configs(tr, ok, pcx)
    bl = baseline_matrices(Xtr, nm)
    post = {}
    scores = {}
    for label, bg, pk, sc in CONFIGS:
        if pk is None:
            v = bl[bg][tr['pi'], tr['pj']].astype(float)
            v[~np.isfinite(v)] = np.nan
        else:
            if (bg, pk) not in post:
                s = PS.score_pairs(tr['c'][ok], tr['E'][bg][ok], priors[(bg, pk, CAP)], pc['eb05_quantile'])
                if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
                    raise RuntimeError('EB05 root finding failed: %s %s' % (bg, pk))
                post[(bg, pk)] = s
            v = np.full(len(ok), np.nan)
            v[ok] = post[(bg, pk)]['log_ebgm' if sc == 'log_EBGM' else 'log_eb05']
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
    pm = ok & np.isfinite(t2)
    cm = pm[edges].all(1)
    ctrain = ok[edges].all(1)
    t2c, hc = K.edge_mean(t2, edges), K.edge_mean(H, edges)
    hits = set()
    for row in Xev[:, :nm]:
        idx = np.flatnonzero(row)
        if len(idx) >= 5:
            for c in combinations(idx, 5):
                hits.add(combo_id[c])
    idc = np.flatnonzero(cm)
    tgt_rank = idc[np.argsort(-t2c[idc], kind='stable')]
    rows = []
    for label, *_ in CONFIGS:
        cs = K.edge_mean(scores[label], edges)
        rt, nt, _ = EV.spearman(cs[cm], t2c[cm])
        rp, _, _ = EV.spearman(cs[ctrain], hc[ctrain])
        pred_rank = idc[np.argsort(-cs[idc], kind='stable')]
        r = {'方法': label, 'T2-BiCM-EB': rt, '热度相关': rp, 'n_candidates': nt}
        for k in KS:
            r['top%d' % k] = len(set(pred_rank[:k]) & set(tgt_rank[:k])) / k
            r['top%d命中数' % k] = len(set(pred_rank[:k]) & hits)
        rows.append(r)
    info = {'n_train': int(len(Xtr)), 'n_eval': int(len(Xev)), 'n_candidates': int(cm.sum()),
            'n_hit_candidates_in_eval': len(hits), 'n_eval_records_with_5plus_metals': int((Xev[:, :nm].sum(1) >= 5).sum())}
    return rows, info


def main():
    t0 = time.time()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    rec = data_io.load_records(cfg)
    X, year, nm, names = rec['X'], rec['year'], rec['n_metal'], rec['names']
    elems, edges = K.build_5m(nm, len(names))
    combo_id = {tuple(sorted(int(v) for v in row)): i for i, row in enumerate(elems)}
    OUT.mkdir(parents=True, exist_ok=True)
    tr = year <= 2024
    ts_rows, ts_info = evaluate(X[tr], X[~tr], nm, cfg, elems, edges, combo_id)
    ts = pd.DataFrame(ts_rows)
    print('time split', ts_info, '(%.0fs)' % (time.time() - t0), flush=True)
    clusters = doi_clusters(rec['meta'])
    fold = group_folds(clusters, 5, np.random.default_rng(cfg['prediction']['optimizer']['base_seed'] + 9005))
    cv_rows, cv_info = [], []
    for f in range(5):
        ev = fold == f
        if set(clusters[ev]) & set(clusters[~ev]):
            raise RuntimeError('a DOI group is split across folds')
        r, i = evaluate(X[~ev], X[ev], nm, cfg, elems, edges, combo_id)
        for x in r:
            x['fold'] = f
        cv_rows += r
        i['fold'] = f
        cv_info.append(i)
        print('fold', f, i, '(%.0fs)' % (time.time() - t0), flush=True)
    cv = pd.DataFrame(cv_rows)
    cols = ['T2-BiCM-EB', '热度相关'] + ['top%d' % k for k in KS] + ['top%d命中数' % k for k in KS]
    order = [c[0] for c in CONFIGS]
    mean = cv.groupby('方法')[cols].mean().reindex(order)
    sd = cv.groupby('方法')[cols].std().reindex(order)
    ts.to_csv(OUT / 'time_split_5M.csv', index=False, encoding='utf-8-sig', float_format='%.6g')
    cv.to_csv(OUT / 'cv5_per_fold_5M.csv', index=False, encoding='utf-8-sig', float_format='%.6g')
    mean.add_suffix('_均值').join(sd.add_suffix('_标准差')).to_csv(OUT / 'cv5_summary_5M.csv', encoding='utf-8-sig', float_format='%.6g')
    pd.DataFrame([dict(ts_info, split='time')] + [dict(i, split='cv5') for i in cv_info]).to_csv(OUT / 'splits_info.csv', index=False, encoding='utf-8-sig')
    fmt = lambda m, s: '%.3f ± %.3f' % (m, s)
    cv_tab = pd.DataFrame({c: [fmt(mean.loc[o, c], sd.loc[o, c]) for o in order] for c in cols}, index=order)
    defs = pd.DataFrame({'项目': ['任务', 'T2-BiCM-EB', '热度相关', 'topk', 'topk命中数', '时间切分', '五折交叉验证', '随机期望'],
                         '说明': ['5M（15,504 个候选），全部 7,890 条记录，形状参数上限 150',
                                '候选十边预测均值与十边 T2_BiCM_EB 均值的 Spearman；T2 在评价部分上重建',
                                '候选十边预测均值与十边训练热度 H=log n_i+log n_j 均值的 Spearman，只作诊断',
                                '预测前 k 名与 T2_BiCM_EB 前 k 名的重合比例 |交集|/k',
                                '预测前 k 名中，五种金属在评价集的同一条记录里全部出现的候选个数（描述性，不是实验验证）',
                                '训练 ≤2024（6,235 条），评价 ≥2025（1,655 条）',
                                '按 DOI 整簇分 5 折，轮流以 1 折评价、4 折训练；表中为 5 折均值 ± 标准差',
                                'topk 重合比例的随机期望约为 k/15,504（k=200 时约 0.013）']})
    desk = Path.home() / 'Desktop' / '主方法与对照_5M汇总表.xlsx'
    with pd.ExcelWriter(desk, engine='openpyxl') as w:
        ts.drop(columns=['n_candidates']).round(4).to_excel(w, index=False, sheet_name='时间切分')
        cv_tab.reset_index().rename(columns={'index': '方法'}).to_excel(w, index=False, sheet_name='五折交叉验证')
        cv.drop(columns=['n_candidates']).round(4).to_excel(w, index=False, sheet_name='五折逐折结果')
        pd.DataFrame([dict(ts_info, split='时间切分')] + [dict(i, split='五折') for i in cv_info]).to_excel(w, index=False, sheet_name='切分信息')
        defs.to_excel(w, index=False, sheet_name='指标说明')
    print('wrote', desk, '(%.0fs)' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
