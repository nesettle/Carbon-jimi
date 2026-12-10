# -*- coding: utf-8 -*-
'''Fig 3c-style heatmap of pair scores (method A: BiCM + single Gamma, shape cap 150, training window) with partner bars.
Seeds are chosen to highlight underexplored pairs: low C_train but high EBGM.
Usage: python scripts/fig3c_heatmap.py [log_EBGM|log_EB05]. Pair scores come from results/pair_scores_train_long.csv only.'''
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.lines import Line2D

import fig_common as F

score = sys.argv[1] if len(sys.argv) > 1 else 'log_EBGM'
# Seeds: chosen for having low-C_train but high EBGM partners (underexplored but compatible)
SEEDS = ['Pd', 'Ti', 'Sn']
LOW_C_THRESH = 25   # pairs with C_train <= this are highlighted as "underexplored"
N_TOP = 6           # top-N partners to show per seed
ORDER = ['B', 'N', 'F', 'P', 'S', 'Se', 'Te',
         'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
         'Mo', 'Ru', 'Rh', 'Pd', 'Ag', 'Sn', 'Ce',
         'W', 'Ir', 'Pt', 'Au']
if sorted(ORDER) != sorted(F.ELEMS):
    raise ValueError('element order must cover the 27 elements')

F.style()
q = pd.read_csv(F.RES / 'pair_scores_train_long.csv')
q = q[(q['method_id'] == 'A_BiCM_SG') & (q['shape_cap'] == 150) & (q['eligible'])]
if len(q) != 351:
    raise ValueError('expected 351 eligible pairs, got %d' % len(q))

ix = {e: i for i, e in enumerate(ORDER)}
n = len(ORDER)
M, C = np.full((n, n), np.nan), np.zeros((n, n), dtype=int)
for a, b, s, c in zip(q['element_i'], q['element_j'], q[score], q['C_train']):
    M[ix[a], ix[b]] = M[ix[b], ix[a]] = s
    C[ix[a], ix[b]] = C[ix[b], ix[a]] = c
if not np.isfinite(M[~np.eye(n, dtype=bool)]).all():
    raise ValueError('missing off-diagonal pair score')

# --- colormap: amber/sand (negative/below background) → white (0) → dark navy (positive)
# mirrors the paper's blue for "high compatibility" without using red
cmap = LinearSegmentedColormap.from_list(
    'amber_white_navy',
    ['#8b5e0a', '#c8961e', '#e8cc80', '#f7f0d8',   # negative end: amber/sand
     '#ffffff',                                       # zero = background level
     '#c6dbef', '#4292c6', '#1f5fa6', '#08306b'])    # positive end: light→dark navy
cmap.set_bad('#e0e0e0')

lo5  = float(np.nanpercentile(M[np.triu_indices(n, 1)], 5))
hi95 = float(np.nanpercentile(M[np.triu_indices(n, 1)], 95))
norm = TwoSlopeNorm(0, min(lo5, -1e-3), max(hi95, 1e-3))

fig = plt.figure(figsize=(13.5, 7.8))
gs = GridSpec(3, 3, width_ratios=[2.8, 1, 1], wspace=0.58, hspace=0.78)
ax = fig.add_subplot(gs[:, 0])
im = ax.imshow(M, cmap=cmap, norm=norm, interpolation='nearest')

# x-axis: vertical text (rotation=90, ha='center')
ax.set_xticks(range(n))
ax.set_xticklabels(ORDER, rotation=90, ha='center', va='top', fontsize=6.5)
ax.tick_params(axis='x', pad=4)
ax.set_yticks(range(n))
ax.set_yticklabels(ORDER, fontsize=6.5)

# dividing line between non-metals (0–6) and metals (7–26)
ax.axhline(6.5, color='k', lw=1.0)
ax.axvline(6.5, color='k', lw=1.0)
ax.text(3,  -1.6, '非金属', ha='center', fontsize=7.5, fontweight='bold')
ax.text(16.5, -1.6, '金属',  ha='center', fontsize=7.5, fontweight='bold')
ax.set_title('元素对 %s（方法 A，上限 150，训练窗口 ≤2024）' % score,
             fontsize=9, pad=22)

cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.034, pad=0.11)
cb.set_label('%s（白色 = 背景水平；颜色截断至 5%%/95%% 分位数；灰色格为对角线，无定义）' % score,
             fontsize=6.5)
cb.ax.tick_params(labelsize=6)

# --- right panels: for each seed, top-N partners by EBGM, green = low C (underexplored)
rows = []
for k, s in enumerate(SEEDS):
    i = ix[s]
    # get all valid partners sorted by EBGM descending
    partners_idx = sorted((j for j in range(n) if j != i and np.isfinite(M[i, j])),
                          key=lambda j: -M[i, j])[:N_TOP]
    names = [ORDER[j] for j in partners_idx]
    cnt   = [int(C[i, j]) for j in partners_idx]
    val   = [float(M[i, j]) for j in partners_idx]
    is_low = [c <= LOW_C_THRESH for c in cnt]

    # draw dotted row highlight on heatmap
    ax.add_patch(Rectangle((-0.5, i - 0.5), n, 1, fill=False, ec='k', ls=':', lw=1.0))

    for c_, (v, title, fmt) in enumerate(
            ((cnt, '共现记录数（训练 ≤2024）', '%d'),
             (val, score, '%.3f'))):
        b = fig.add_subplot(gs[k, 1 + c_])
        # 共现数那列按共现数降序重排；分数列保持 EBGM 降序
        if c_ == 0:
            order2 = sorted(range(N_TOP), key=lambda r: -cnt[r])
        else:
            order2 = list(range(N_TOP))
        v2     = [v[r] for r in order2]
        names2 = [names[r] for r in order2]
        low2   = [is_low[r] for r in order2]
        colors = ['#2a7d2e' if lo else '#7a9ec4' for lo in low2]
        b.barh(range(N_TOP), v2, color=colors, height=0.65)
        b.set_yticks(range(N_TOP))
        b.set_yticklabels(names2, fontsize=7)
        b.invert_yaxis()
        b.set_xlim(min(0, min(v2) * 1.3) if c_ == 1 else 0, max(v2) * 1.32)
        b.tick_params(axis='x', labelsize=6)
        b.set_title('%s：%s' % (s, title), fontsize=7, pad=3)
        for r, x in enumerate(v2):
            b.text(x, r, ' ' + fmt % x, va='center', fontsize=6,
                   color='#2a7d2e' if low2[r] else '#333333',
                   fontweight='bold' if low2[r] else 'normal')
        if c_ == 0:
            fig.add_artist(ConnectionPatch(
                xyA=(n - 0.5, i), coordsA=ax.transData,
                xyB=(-0.3, 0.5),  coordsB=b.transAxes,
                ls=':', color='k', lw=0.7))

    for r, j in enumerate(partners_idx):
        rows.append({'seed': s, 'rank': r + 1, 'partner': ORDER[j],
                     'C_train': int(C[i, j]), score: float(M[i, j]),
                     'low_cooccurrence': is_low[r]})

# legend for the bar colours
legend_els = [Line2D([0], [0], color='#2a7d2e', lw=6, label='C_train ≤ %d（低共现，高 %s）' % (LOW_C_THRESH, score)),
              Line2D([0], [0], color='#7a9ec4', lw=6, label='C_train > %d' % LOW_C_THRESH)]
fig.legend(handles=legend_els, loc='lower right', fontsize=6.5, frameon=False,
           bbox_to_anchor=(0.99, 0.01))

F.FIG.mkdir(parents=True, exist_ok=True)
pd.DataFrame(M, index=ORDER, columns=ORDER).to_csv(
    F.FIG / ('fig3c_matrix_%s.csv' % score), encoding='utf-8-sig')
pd.DataFrame(rows).to_csv(
    F.FIG / ('fig3c_partners_%s.csv' % score), index=False, encoding='utf-8-sig')
F.save(fig, 'fig3c_heatmap_' + score)

lo_hi = M[np.triu_indices(n, 1)]
print('score range %.3f to %.3f | 5%%=%.3f 95%%=%.3f | pairs >0: %d of 351' % (
    float(np.nanmin(lo_hi)), float(np.nanmax(lo_hi)), lo5, hi95,
    int((lo_hi > 0).sum())))
print(pd.DataFrame(rows).to_string())

