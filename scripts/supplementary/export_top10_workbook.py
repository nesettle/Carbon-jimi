import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / 'results' / 'supplementary_splits' / 'summary_tables' / 'cv5_top10_fold0.csv'
d = pd.read_csv(src)
d['是否在T2目标前10'] = d['是否在T2目标前10'].fillna('')
tasks = ['5M', '4金属+1非金属', '4非贵金属+1贵金属', 'Pt基五元金属']
if sorted(d['任务'].unique()) != sorted(tasks) or len(d) != 200:
    raise ValueError('unexpected content: %s rows %d' % (d['任务'].unique(), len(d)))

hits = (d[d['榜单'] != 'T2-BiCM-EB（评价折目标）']
        .assign(命中=lambda x: x['是否在T2目标前10'] == '是')
        .groupby(['任务', '榜单'], sort=False)['命中'].sum().unstack().reindex(tasks))

wide = []
for t in tasks:
    s = d[d['任务'] == t]
    w = s.pivot(index='排名', columns='榜单', values='候选')
    rk = s.pivot(index='排名', columns='榜单', values='在T2目标中的名次')
    out = pd.DataFrame({'任务': t, '排名': w.index})
    for col in ['主线（BiCM+单Gamma）+EBGM', '主线（BiCM+单Gamma）+EB05', '原论文余弦（简化）', '热度排序']:
        out[col] = [f'{c}（{int(r)}）' + ('✓' if int(r) <= 10 else '') for c, r in zip(w[col], rk[col])]
    out['T2-BiCM-EB 目标'] = w['T2-BiCM-EB（评价折目标）'].values
    wide.append(out)
wide = pd.concat(wide, ignore_index=True)

desk = Path.home() / 'Desktop' / '四个任务_Top10_第0折.xlsx'
with pd.ExcelWriter(desk, engine='openpyxl') as w:
    wide.to_excel(w, index=False, sheet_name='并排对照')
    hits.reset_index().to_excel(w, index=False, sheet_name='命中目标前10个数')
    d.to_excel(w, index=False, sheet_name='Top10汇总（长表）')
    for t in tasks:
        d[d['任务'] == t].to_excel(w, index=False, sheet_name=t[:31])
    pd.DataFrame({'项目': ['选中的折', '训练/评价记录数', '分数', 'T2目标', '括号与✓', '随机方式'],
                  '说明': ['第 0 折（0–4 编号）', '6312 / 1578',
                         '四种分数都只用另外 4 折（训练部分）计算，形状参数上限 150；候选分数为十边均值',
                         'T2_BiCM_EB 在第 0 折上重建；候选数：5M 15,504，4金属+1非金属 33,915，4非贵金属+1贵金属 5,005，Pt基五元金属 3,876',
                         '括号内是该候选在任务内 T2 目标中的名次；✓ 表示进入目标前 10',
                         'numpy default_rng(base_seed+9100).integers(5)，分折与之前五折汇总表相同']}).to_excel(w, index=False, sheet_name='说明')
print('wrote', desk)
print(hits.to_string())
