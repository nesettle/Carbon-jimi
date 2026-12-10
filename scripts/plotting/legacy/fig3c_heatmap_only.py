# -*- coding: utf-8 -*-
'''Fig 3c-style heatmap only (no partner bars): pair scores of method A (BiCM + single Gamma, shape cap 150, training window).
Axis labels are upright (no rotation). Usage: python scripts/fig3c_heatmap_only.py [log_EBGM|log_EB05]'''
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import fig_common as F

score = sys.argv[1] if len(sys.argv) > 1 else 'log_EBGM'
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
M = np.full((n, n), np.nan)
for a, b, s in zip(q['element_i'], q['element_j'], q[score]):
    M[ix[a], ix[b]] = M[ix[b], ix[a]] = s

cmap = LinearSegmentedColormap.from_list(
    'amber_white_navy',
    ['#8b5e0a', '#c8961e', '#e8cc80', '#f7f0d8', '#ffffff', '#c6dbef', '#4292c6', '#1f5fa6', '#08306b'])
cmap.set_bad('#e0e0e0')
up = M[np.triu_indices(n, 1)]
lo5, hi95 = float(np.nanpercentile(up, 5)), float(np.nanpercentile(up, 95))
norm = TwoSlopeNorm(0, min(lo5, -1e-3), max(hi95, 1e-3))

fig, ax = plt.subplots(figsize=(7.6, 7.8))
im = ax.imshow(M, cmap=cmap, norm=norm, interpolation='nearest')
ax.set_xticks(range(n))
ax.set_xticklabels(ORDER, rotation=0, ha='center', va='top', fontsize=6.5)
ax.set_yticks(range(n))
ax.set_yticklabels(ORDER, fontsize=6.5)
ax.tick_params(axis='x', pad=3)
ax.axhline(6.5, color='k', lw=1.0)
ax.axvline(6.5, color='k', lw=1.0)
ax.text(3, -1.4, '非金属', ha='center', fontsize=7.5, fontweight='bold')
ax.text(16.5, -1.4, '金属', ha='center', fontsize=7.5, fontweight='bold')
ax.set_title('元素对 %s（方法 A，上限 150，训练窗口 ≤2024）' % score, fontsize=9, pad=30)
cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.04, pad=0.07)
cb.set_label('%s（白色 = 背景水平；颜色截断至 5%%/95%% 分位数；灰色格为对角线，无定义）' % score, fontsize=6.5)
cb.ax.tick_params(labelsize=6)
F.save(fig, 'fig3c_heatmap_only_' + score)
print('saved', 'fig3c_heatmap_only_' + score, '| 5%%=%.3f 95%%=%.3f' % (lo5, hi95))
