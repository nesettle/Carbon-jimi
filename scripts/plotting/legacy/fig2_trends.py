# -*- coding: utf-8 -*-
'''Fig 2-style trend statistics. Counts come from the 7,890-record table only; no model output is used.'''
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle

import fig_common as F

F.style()
d, X, yr = F.load_records()
years = np.arange(2010, 2028)
tr = yr <= 2024
by_year = pd.DataFrame(X, columns=F.ELEMS).groupby(yr).sum().reindex(years, fill_value=0)
n_rec = pd.Series(yr).value_counts().reindex(years, fill_value=0)
five = pd.Series(X.sum(axis=1) >= 5).groupby(yr).sum().reindex(years, fill_value=0)
tot_tr = pd.Series(X[tr].sum(axis=0), index=F.ELEMS)

POS = {'B': (2, 13), 'N': (2, 15), 'F': (2, 17), 'P': (3, 15), 'S': (3, 16),
       'Ti': (4, 4), 'V': (4, 5), 'Cr': (4, 6), 'Mn': (4, 7), 'Fe': (4, 8), 'Co': (4, 9), 'Ni': (4, 10), 'Cu': (4, 11),
       'Zn': (4, 12), 'Se': (4, 16), 'Mo': (5, 6), 'Ru': (5, 8), 'Rh': (5, 9), 'Pd': (5, 10), 'Ag': (5, 11),
       'Sn': (5, 14), 'Te': (5, 16), 'W': (6, 6), 'Ir': (6, 9), 'Pt': (6, 10), 'Au': (6, 11), 'Ce': (7.4, 5)}
TIER = {'metal': ['#1b5e20', '#66bb6a', '#c8e6c9'], 'nonmetal': ['#0d47a1', '#64b5f6', '#bbdefb']}


def tier(n):
    return 0 if n >= 1000 else 1 if n >= 300 else 2


def exists(p, g):
    if p == 1:
        return g in (1, 18)
    if p in (2, 3):
        return g in (1, 2) or g >= 13
    return True


def letter(ax, s):
    ax.text(-0.1, 1.06, s, transform=ax.transAxes, fontweight='bold', fontsize=12)


def grouped(ax, names, ys, colors):
    w = 0.8 / len(names)
    for k, e in enumerate(names):
        ax.bar(np.arange(len(ys)) + (k - (len(names) - 1) / 2) * w, by_year.loc[ys, e], w, label=e, color=colors[k])
    ax.set_xticks(np.arange(len(ys)))
    ax.set_xticklabels(ys, rotation=45)
    ax.set_xlabel('年份')
    ax.set_ylabel('记录数')
    cut = list(ys).index(2025) - 0.5
    ax.axvline(cut, color='#888888', ls='--', lw=0.6)
    ax.text(cut + 0.1, ax.get_ylim()[1] * 0.97, '未来窗口', fontsize=6, color='#666666', va='top')
    ax.legend(frameon=False, fontsize=6, loc='upper left')


fig = plt.figure(figsize=(11, 8.8))
gs = GridSpec(3, 2, width_ratios=[1, 1.25], hspace=0.6, wspace=0.18)
gr = gs[:, 1].subgridspec(2, 1, height_ratios=[1.3, 1.0], hspace=0.08)

ax = fig.add_subplot(gs[0, 0])
ax.bar(years, n_rec, color=[F.BLUE if y <= 2024 else F.LIGHT_BLUE for y in years])
ax.set_xticks(years[::2])
ax.set_xticklabels(years[::2], rotation=45)
ax.set_xlabel('年份')
ax.set_ylabel('记录数')
ax.legend(handles=[Patch(color=F.BLUE, label='训练窗口（≤2024）'), Patch(color=F.LIGHT_BLUE, label='未来窗口（≥2025）')], frameon=False, fontsize=6, loc='upper left')
letter(ax, 'a')

ys = np.arange(2014, 2027)
top_m = tot_tr[F.METALS].nlargest(7).index.tolist()
top_x = tot_tr[F.NONMETALS].nlargest(6).index.tolist()
ax = fig.add_subplot(gs[1, 0])
grouped(ax, top_m, ys, plt.cm.Greens(np.linspace(0.95, 0.4, len(top_m))))
letter(ax, 'b')
ax = fig.add_subplot(gs[2, 0])
grouped(ax, top_x, ys, plt.cm.YlOrBr(np.linspace(0.9, 0.3, len(top_x))))
letter(ax, 'c')

ax = fig.add_subplot(gr[0])
ax.set_aspect('equal')
ax.set_anchor('N')
ax.axis('off')
ax.set_xlim(-0.2, 18.2)
ax.set_ylim(-10.6, 0.3)
for p in range(1, 7):
    for g in range(1, 19):
        if exists(p, g):
            ax.add_patch(Rectangle((g - 1, -p), 1, 1, fc='white', ec='#cccccc', lw=0.5))
for e, (p, g) in POS.items():
    kind = 'metal' if e in F.METALS else 'nonmetal'
    t = tier(tot_tr[e])
    ax.add_patch(Rectangle((g - 1, -p), 1, 1, fc=TIER[kind][t], ec='white', lw=0.8))
    ax.text(g - 0.5, -p + 0.6, e, ha='center', va='center', fontsize=8, fontweight='bold', color='white' if t == 0 else 'black')
    ax.text(g - 0.5, -p + 0.2, str(int(tot_tr[e])), ha='center', va='center', fontsize=5, color='white' if t == 0 else 'black')
ax.text(3.8, -6.9, '镧系', ha='right', va='center', fontsize=6, color='#777777')
ax.text(12, -7.0, '空白格：不在 27 个元素词表内', ha='center', va='center', fontsize=6, color='#777777')
lab = ['≥1000 条', '300–999 条', '<300 条']
handles = [Patch(fc=TIER[k][i], label='%s：%s' % ('金属' if k == 'metal' else '非金属', lab[i])) for i in range(3) for k in ('metal', 'nonmetal')]
ax.legend(handles=handles, ncol=2, loc='lower center', frameon=False, fontsize=6, title='元素在训练窗口（≤2024）中出现的记录数', title_fontsize=6)
letter(ax, 'd')

ax = fig.add_subplot(gr[1])
ys5 = [int(y) for y in years if five[y] > 0]
wedges, _ = ax.pie(five[ys5], colors=plt.cm.YlGnBu(np.linspace(0.2, 0.95, len(ys5))), startangle=90, counterclock=False, wedgeprops=dict(edgecolor='white', linewidth=0.5))
ax.legend(wedges, ['%d（%d 条，%.0f%%）' % (y, five[y], 100 * five[y] / five.sum()) for y in ys5], title='年份（含≥5个元素的记录数，占比）', loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=6, title_fontsize=6, frameon=False)
letter(ax, 'e')

out = by_year.copy()
out.insert(0, '含5个及以上元素的记录数', five)
out.insert(0, '记录数', n_rec)
out.index.name = '年份'
F.FIG.mkdir(parents=True, exist_ok=True)
out.to_csv(F.FIG / 'fig2_trend_data.csv', encoding='utf-8-sig')
F.save(fig, 'fig2_trends')
print('records per year', n_rec.to_dict())
print('records with >=5 elements', int(five.sum()), five[five > 0].to_dict())
print('top metals (train)', top_m, 'top non-metals (train)', top_x)
