# -*- coding: utf-8 -*-
'''(1) Main method vs paper cosine on the T2_Simple_EB target (T2_BiCM_EB alongside for reference).
Tasks: 5M (15,504), 4M1X (33,915), 4 non-noble + 1 noble five-metal subset of 5M (5,005); full 7,890 records, cap 150.
Scores: BiCM + single Gamma log_EBGM / log_EB05, reduced paper cosine, popularity (training part only).
Metrics: Spearman with the target, Spearman with training popularity, top-k overlap with the target top-k.
Validations: time split (<=2024 / >=2025) and DOI-grouped 5-fold CV (same folds as before, seed base+9005).
(2) Diagnostics (time split): pair-level train vs eval evidence and shrinkage, candidate ranks under all four targets,
and the popularity correlation of each target itself.
Writes only to results/supplementary_splits/summary_tables/ and a workbook on the Desktop.
Run from the project root:  python scripts/simple_target_compare.py
'''
import hashlib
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
KS = (10, 50, 100, 150, 200)
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']
CONFIGS = [('主线+EBGM', 'log_ebgm'), ('主线+EB05', 'log_eb05'),
           ('原论文余弦（简化）', 'BL_PaperCosine'), ('热度排序', 'BL_Popularity')]
TARGETS = ['T2_Simple_EB', 'T2_BiCM_EB']
ALL_T = ['T2_BiCM_EB', 'T2_Simple_EB', 'T2_BiCM_c05', 'T2_Simple_c05']
PAIRS = [('Pd', 'Au'), ('Pt', 'Au'), ('Pd', 'Ag'), ('Au', 'Ag'), ('Pt', 'Pd'), ('Rh', 'Ag'), ('Fe', 'Cr'), ('Ni', 'Cr'),
         ('Mn', 'Cr'), ('Ni', 'Co'), ('Ni', 'Fe'), ('Co', 'Fe'), ('Ni', 'Mn'), ('Co', 'Mn'), ('Fe', 'Mn'), ('Ni', 'Mo')]
OUT = ROOT / 'results' / 'supplementary_splits' / 'summary_tables'


def main_hashes():
    r = ROOT / 'results'
    skip = {'cap_sweep', 'supplementary_splits', 'acid_subset'}
    return {str(p.relative_to(r)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(r.rglob('*')) if p.is_file() and not (skip & set(p.parts))}


def train_side(Xtr, nm, cfg):
    pc, bc = cfg['prediction'], cfg['background']
    tr = window_backgrounds(Xtr, nm, bc)
    check_background(tr['diag'], bc)
    ok, _ = B.eligibility(tr['c'], tr['E'])
    pcx = dict(pc)
    pcx['shape_caps'] = [50, CAP]
    _, _, priors = fit_configs(tr, ok, pcx)
    pr = priors[('bicm', 'single', CAP)]
    s = PS.score_pairs(tr['c'][ok], tr['E']['bicm'][ok], pr, pc['eb05_quantile'])
    if not s['converged'].all() or s['cdf_resid'].max() > pc['eb05_cdf_residual_max']:
        raise RuntimeError('EB05 root finding failed')
    bl = baseline_matrices(Xtr, nm)
    sc = {}
    for lab, key in CONFIGS:
        if key.startswith('BL_'):
            v = bl[key][tr['pi'], tr['pj']].astype(float)
            v[~np.isfinite(v)] = np.nan
        else:
            v = np.full(len(ok), np.nan)
            v[ok] = s[key]
        sc[lab] = v
    n = Xtr.sum(0).astype(float)
    with np.errstate(divide='ignore'):
        H = np.log(n[tr['pi']]) + np.log(n[tr['pj']])
    return tr, ok, sc, H, pr


def eval_side(Xev, nm, cfg):
    pc, bc, fc = cfg['prediction'], cfg['background'], cfg['future_targets']
    evw = window_backgrounds(Xev, nm, bc)
    check_background(evw['diag'], bc)
    okev, _ = B.eligibility(evw['c'], evw['E'])
    pcf = {'shape_min': fc['shape_min'], 'rate_min': fc['rate_min'], 'rate_max': fc['rate_max'], 'optimizer': pc['optimizer']}
    T, fsum, _ = build_targets(evw, okev, fc, pcf)
    fut = {r['background']: (float(r['a']), float(r['b'])) for r in fsum}
    return evw, T, fut


def evaluate(Xtr, Xev, nm, cfg, tasks):
    tr, ok, sc, H, pr = train_side(Xtr, nm, cfg)
    evw, T, fut = eval_side(Xev, nm, cfg)
    rows = []
    for tname, (elems, edges, sub) in tasks.items():
        hc = K.edge_mean(H, edges)
        ctr = ok[edges].all(1) & sub
        for tid in TARGETS:
            t2 = T[tid]
            cm = (ok & np.isfinite(t2))[edges].all(1) & sub
            idc = np.flatnonzero(cm)
            t2c = K.edge_mean(t2, edges)
            tgt = idc[np.argsort(-t2c[idc], kind='stable')]
            for lab, _ in CONFIGS:
                cs = K.edge_mean(sc[lab], edges)
                rt, _, _ = EV.spearman(cs[cm], t2c[cm])
                rp, _, _ = EV.spearman(cs[ctr], hc[ctr])
                pred = idc[np.argsort(-cs[idc], kind='stable')]
                r = {'任务': tname, '目标': tid, '方法': lab, 'T2': rt, '热度相关': rp}
                for k in KS:
                    r['top%d' % k] = len(set(pred[:k]) & set(tgt[:k])) / k
                rows.append(r)
            rself, _, _ = EV.spearman(t2c[cm], hc[cm])
            r = {'任务': tname, '目标': tid, '方法': '（目标自身）', 'T2': 1.0, '热度相关': rself}
            for k in KS:
                r['top%d' % k] = 1.0
            rows.append(r)
    return rows, (tr, ok, sc, H, pr, evw, T, fut)


def label(elems, idx, names, tname):
    row = [int(v) for v in elems[idx]]
    if tname == '4金属+1非金属':
        return '-'.join(names[i] for i in row[:4]) + ' + ' + names[row[4]]
    return '-'.join(names[i] for i in row)


def fmt(m, s):
    return '' if not np.isfinite(m) else ('%.3f ± %.3f' % (m, s))


def main():
    t0 = time.time()
    pre = main_hashes()
    cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
    rec = data_io.load_records(cfg)
    X, year, nm, names = rec['X'], rec['year'], rec['n_metal'], rec['names']
    e5, g5 = K.build_5m(nm, len(names))
    e4, g4 = K.build_4m1x(nm, len(names))
    nidx = {names.index(e) for e in NOBLE}
    tasks = {'5M': (e5, g5, np.ones(len(e5), bool)),
             '4金属+1非金属': (e4, g4, np.ones(len(e4), bool)),
             '4非贵金属+1贵金属': (e5, g5, np.array([sum(int(i) in nidx for i in r) == 1 for r in e5]))}

    tr_mask = year <= 2024
    ts_rows, ctx = evaluate(X[tr_mask], X[~tr_mask], nm, cfg, tasks)
    ts = pd.DataFrame(ts_rows)
    print('time split done (%.0fs)' % (time.time() - t0), flush=True)

    # ---------- diagnostics on the time split ----------
    tr, ok, sc, H, pr, evw, T, fut = ctx
    a, b = float(pr['a']), float(pr['b'])
    af, bf = fut['bicm']
    pid = {}
    for k, (i, j) in enumerate(zip(tr['pi'], tr['pj'])):
        pid[(names[i], names[j])] = k
        pid[(names[j], names[i])] = k
    Etr, Eev = tr['E']['bicm'], evw['E']['bicm']
    wtr, wev = Etr / (b + Etr), Eev / (bf + Eev)
    prow = []
    for x, y in PAIRS:
        p = pid[(x, y)]
        c, e, c2, e2 = float(tr['c'][p]), float(Etr[p]), float(evw['c'][p]), float(Eev[p])
        prow.append({'元素对': x + '-' + y, '训练C': int(c), '训练E': round(e, 3), '训练原始log(C/E)': round(np.log(c / e), 3) if c > 0 else np.nan,
                     '训练数据权重E/(b+E)': round(wtr[p], 3), '主线log EBGM': round(float(sc['主线+EBGM'][p]), 3),
                     '主线log EB05': round(float(sc['主线+EB05'][p]), 3), '训练热度H': round(float(H[p]), 2),
                     '评价C\'': int(c2), '评价E\'': round(e2, 3), '评价原始log(C\'/E\')': round(np.log(c2 / e2), 3) if c2 > 0 else np.nan,
                     '评价数据权重E\'/(b\'+E\')': round(wev[p], 3),
                     'T2_BiCM_EB': round(float(T['T2_BiCM_EB'][p]), 3), 'T2_BiCM_c05': round(float(T['T2_BiCM_c05'][p]), 3),
                     'T2_Simple_EB': round(float(T['T2_Simple_EB'][p]), 3)})
    pdiag = pd.DataFrame(prow)
    pall = pd.DataFrame({'窗口': ['训练(≤2024)', '评价(≥2025)'], '记录数': [int(tr_mask.sum()), int((~tr_mask).sum())],
                         '先验a': [a, af], '先验b': [b, bf], '先验均值a/b': [a / b, af / bf],
                         '351对数据权重中位数': [float(np.median(wtr[ok])), float(np.median(wev))],
                         '数据权重>0.5的元素对数': [int((wtr[ok] > 0.5).sum()), int((wev > 0.5).sum())],
                         'E<2的元素对数': [int((Etr[ok] < 2).sum()), int((Eev < 2).sum())]})

    elems, edges, sub = tasks['5M']
    allfin = ok.copy()
    for t in ALL_T:
        allfin &= np.isfinite(T[t])
    cm = allfin[edges].all(1) & sub
    idc = np.flatnonzero(cm)

    def ranks(vals):
        order = idc[np.argsort(-vals[idc], kind='stable')]
        return order, {int(c): r + 1 for r, c in enumerate(order)}

    rk = {}
    orders = {}
    for lab in ('主线+EBGM', '主线+EB05'):
        orders[lab], rk[lab] = ranks(K.edge_mean(sc[lab], edges))
    for t in ALL_T:
        orders[t], rk[t] = ranks(K.edge_mean(T[t], edges))
    wtr_c, wev_c = K.edge_mean(wtr, edges), K.edge_mean(wev, edges)
    ctr_c, cev_c = K.edge_mean(tr['c'].astype(float), edges), K.edge_mean(evw['c'].astype(float), edges)
    hc = K.edge_mean(H, edges)
    crow = []
    for src in ('主线+EBGM', 'T2_BiCM_EB'):
        for r, c in enumerate(orders[src][:10], 1):
            c = int(c)
            d = {'来源榜单': src + ' 前10', '名次': r, '候选': label(elems, c, names, '5M'),
                 '主线EBGM名次': rk['主线+EBGM'][c], '主线EB05名次': rk['主线+EB05'][c]}
            for t in ALL_T:
                d[t + '名次'] = rk[t][c]
            d.update({'训练十边平均C': round(float(ctr_c[c]), 1), '评价十边平均C\'': round(float(cev_c[c]), 1),
                      '训练十边平均数据权重': round(float(wtr_c[c]), 3), '评价十边平均数据权重': round(float(wev_c[c]), 3),
                      '训练热度H十边均值': round(float(hc[c]), 2)})
            crow.append(d)
    cdiag = pd.DataFrame(crow)
    print('diagnostics done (%.0fs)' % (time.time() - t0), flush=True)

    # ---------- 5-fold CV ----------
    clusters = doi_clusters(rec['meta'])
    fold = group_folds(clusters, 5, np.random.default_rng(cfg['prediction']['optimizer']['base_seed'] + 9005))
    cv_rows = []
    for f in range(5):
        ev = fold == f
        if set(clusters[ev]) & set(clusters[~ev]):
            raise RuntimeError('a DOI group is split across folds')
        r, _ = evaluate(X[~ev], X[ev], nm, cfg, tasks)
        for x in r:
            x['fold'] = f
        cv_rows += r
        print('fold', f, '(%.0fs)' % (time.time() - t0), flush=True)
    cv = pd.DataFrame(cv_rows)
    cols = ['T2', '热度相关'] + ['top%d' % k for k in KS]
    g = cv.groupby(['任务', '目标', '方法'], sort=False)[cols]
    mean, sd = g.mean(), g.std()
    cvtab = pd.DataFrame({c: [fmt(m, s_) for m, s_ in zip(mean[c], sd[c])] for c in cols}, index=mean.index).reset_index()

    OUT.mkdir(parents=True, exist_ok=True)
    enc = {'index': False, 'encoding': 'utf-8-sig'}
    ts.to_csv(OUT / 'simple_target_time_split.csv', float_format='%.6g', **enc)
    cv.to_csv(OUT / 'simple_target_cv5_per_fold.csv', float_format='%.6g', **enc)
    mean.add_suffix('_均值').join(sd.add_suffix('_标准差')).to_csv(OUT / 'simple_target_cv5_summary.csv', encoding='utf-8-sig', float_format='%.6g')
    pdiag.to_csv(OUT / 'diag_pairs_time_split.csv', **enc)
    pall.to_csv(OUT / 'diag_windows_time_split.csv', **enc)
    cdiag.to_csv(OUT / 'diag_candidates_5M_time_split.csv', **enc)
    defs = pd.DataFrame({'项目': ['T2', '热度相关', 'topk', '（目标自身）', '数据权重', '时间切分', '五折交叉验证'],
                         '说明': ['候选十边预测均值与十边目标均值的 Spearman（目标列注明 T2_Simple_EB 或 T2_BiCM_EB）',
                                '候选十边预测均值与训练热度 H 十边均值的 Spearman，只作诊断',
                                '预测前 k 名与目标前 k 名的重合比例 |交集|/k',
                                '该行“热度相关”是目标本身与训练热度的 Spearman，用来看答案是否偏向热门组合',
                                'E/(b+E)：后验均值里数据所占的权重，越小表示越被拉向先验均值',
                                '训练 ≤2024（6,235 条），评价 ≥2025（1,655 条）',
                                '全部 7,890 条，按 DOI 整簇分 5 折（与之前的五折表同一分折），均值 ± 标准差']})
    desk = Path.home() / 'Desktop' / 'T2_Simple_EB对比与T2榜单诊断.xlsx'
    with pd.ExcelWriter(desk, engine='openpyxl') as w:
        ts.round(4).to_excel(w, index=False, sheet_name='时间切分')
        cvtab.to_excel(w, index=False, sheet_name='五折交叉验证')
        cv.round(4).to_excel(w, index=False, sheet_name='五折逐折结果')
        pdiag.to_excel(w, index=False, sheet_name='元素对诊断')
        pall.round(4).to_excel(w, index=False, sheet_name='窗口与先验')
        cdiag.to_excel(w, index=False, sheet_name='5M候选诊断')
        defs.to_excel(w, index=False, sheet_name='说明')

    pd.set_option('display.width', 300)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 300)
    print('=== TIME SPLIT ===')
    print(ts.round(3).to_string(index=False))
    print('=== CV5 MEAN ===')
    print(mean.round(3).to_string())
    print('=== CV5 SD ===')
    print(sd.round(3).to_string())
    print('=== WINDOWS ===')
    print(pall.round(4).to_string(index=False))
    print('=== PAIRS ===')
    print(pdiag.to_string(index=False))
    print('=== CANDIDATES 5M ===')
    print(cdiag.to_string(index=False))
    post = main_hashes()
    print('main files changed:', [k for k in pre if post.get(k) != pre[k]])
    print('wrote', desk, '(%.0fs)' % (time.time() - t0))


if __name__ == '__main__':
    main()
