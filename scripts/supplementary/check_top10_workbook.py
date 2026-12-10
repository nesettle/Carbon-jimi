import pandas as pd
from pathlib import Path

p = Path.home() / 'Desktop' / '三个任务_Top10_第0折.xlsx'
print('exists:', p.exists(), p)
x = pd.ExcelFile(p)
print('sheets:', x.sheet_names)
d = pd.read_excel(x, 'Top10汇总')
print(d['任务'].value_counts().to_string())
