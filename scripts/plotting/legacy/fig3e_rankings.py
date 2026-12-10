# -*- coding: utf-8 -*-
'''Fig 3e-style top-10 lists (method A: BiCM + single Gamma, shape cap 150): 5M, 4M1X and non-noble 5M.
Usage: python scripts/fig3e_rankings.py [log_EBGM|log_EB05]. Rankings come from results/rankings; record counts come from the record table.'''
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import fig_common as F

score = sys.argv[1] if len(sys.argv) > 1 else 'log_EBGM'
tag = score.replace('log_', 'log')
F.style()
plt.rcParams['font.sans-serif'] = plt.rcParams['font.sans-serif'] + ['DejaVu Sans']
d, X, yr = F.load_records()
col = {e: i for i, e in enumerate(F.ELEMS)}
train, future = yr <= 2024, yr >= 2025


def counts(elems):
    m = X[:, [col[e] for e in elems]].all(axis=1)
    return int((m & train).sum()), int((m & future).sum())


def load(task, non_noble=False):
    r = pd.read_csv(F.RES / 'rankings' / task / ('A_BiCM_SG_cap150_%s.csv' % tag))
    r = r[r['valid']].sort_values('rank_average', kind='stable').reset_index(drop=True)
    r['overall'] = np.arange(1, len(r) + 1)
    if non_noble:
        r = r[[not (set(m.split(';')) & set(F.NOBLE)) for m in r['metal_elements']]].reset_index(drop=True)
    return r


def label(row):
    metals = row['metal_elements'].split(';')
    nm = row['nonmetal_element']
    has = isinstance(nm, str)
    return '-'.join(metals) + (' + ' + nm if has else ''), metals + ([nm] if has else [])


LISTS = [('五元合金（5M）', load('5M'), 15504, False), ('四金属 + 一非金属（4M1X）', load('4M1X'), 33915, False),
         ('非贵金属五元合金（5M）', load('5M', True), 1287, True)]
for title, r, total, _ in LISTS:
    if len(r) != total:
        raise ValueError('%s: expected %d candidates, got %d' % (title, total, len(r)))

fig, axes = plt.subplots(1, 3, figsize=(12.8, 6.4))
fig.subplots_adjust(left=0.01, right=0.99, wspace=0.06, top=0.9, bottom=0.12)
out = []
for ax, (title, r, total, nn) in zip(axes, LISTS):
    ax.set_xlim(0, 1)
    ax.set_ylim(11.0, -1.5)
    ax.axis('off')
    ax.text(0, -1.15, title, fontsize=9.5, fontweight='bold', va='center')
    ax.text(0, -0.6, '按 %s 的十边均值排序，训练窗口 ≤2024' % score, fontsize=6.5, color='#666666', va='center')
    for k in range(10):
        row = r.iloc[k]
        name, elems = label(row)
        n_tr, n_fu = counts(elems)
        extra = '｜5M 全榜第 %d' % row['overall'] if nn else ''
        ax.add_patch(Rectangle((0, k + 0.05), 1, 0.9, fc='#c8e6c9' if n_fu else '#f2f2f2', ec='none'))
        ax.text(0.015, k + 0.35, '%d.' % (k + 1), fontsize=8.5, fontweight='bold', va='center')
        ax.text(0.09, k + 0.35, name, fontsize=8.5, fontweight='bold', va='center')
        ax.text(0.985, k + 0.35, '%.3f' % row['score_log_mean'], fontsize=8, ha='right', va='center')
        if n_fu:
            # DejaVu Sans carries U+2713 CHECK MARK; draw it in a separate text call with that font
            ax.text(0.9, k + 0.35, '✓', fontsize=9, color='#2e7d32', ha='right', va='center',
                    fontfamily='DejaVu Sans')
        ax.text(0.09, k + 0.74, '最弱边 %s（%.3f）｜训练 %d 条｜未来 %d 条%s' % (row['weakest_pair'], row['weakest_pair_log_score'], n_tr, n_fu, extra), fontsize=6, color='#555555', va='center')
        out.append({'list': title, 'rank': k + 1, 'candidate': name, 'score_log_mean': float(row['score_log_mean']), 'weakest_pair': row['weakest_pair'], 'weakest_pair_log_score': float(row['weakest_pair_log_score']), 'records_train': n_tr, 'records_future': n_fu, 'rank_in_full_task': int(row['overall'])})
    ax.text(0.09, 10.4, '… 共 %s 个候选' % format(total, ','), fontsize=7, color='#666666', va='center')

fig.text(0.5, 0.065, '绿色底纹与 ✓：2025 年及以后至少有一条记录同时含该组合的全部元素。这只是对元素集合共现的描述，不是实验验证，也没有做检验。', ha='center', va='center', fontsize=6.5, color='#444444')
fig.text(0.5, 0.035, '训练、未来：对应窗口内同时含全部元素的记录数；分数为十条边 %s 的均值；最弱边为十条边中分数最低者；非贵金属为 20 种金属去掉 Ru、Rh、Pd、Ag、Ir、Pt、Au 后的 13 种。' % score, ha='center', va='center', fontsize=6.5, color='#444444')
F.FIG.mkdir(parents=True, exist_ok=True)
pd.DataFrame(out).to_csv(F.FIG / ('fig3e_top10_%s.csv' % tag), index=False, encoding='utf-8-sig')
F.save(fig, 'fig3e_rankings_' + tag)
print(pd.DataFrame(out)[['list', 'rank', 'candidate', 'score_log_mean', 'weakest_pair', 'records_train', 'records_future', 'rank_in_full_task']].to_string())
