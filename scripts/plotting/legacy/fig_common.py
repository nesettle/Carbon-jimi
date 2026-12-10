# -*- coding: utf-8 -*-
'''Shared helpers for the paper figures: paths, element order, record loading, plotting style.'''
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data_io

RES, FIG = ROOT / 'results', ROOT / 'paper' / 'figures'
METALS = ['Ni', 'Mo', 'Co', 'Fe', 'Ru', 'Pt', 'Cu', 'W', 'Ti', 'Pd', 'Mn', 'V', 'Zn', 'Rh', 'Au', 'Ce', 'Ag', 'Cr', 'Ir', 'Sn']
NONMETALS = ['S', 'N', 'P', 'Se', 'B', 'Te', 'F']
ELEMS = METALS + NONMETALS
NOBLE = ['Ru', 'Rh', 'Pd', 'Ag', 'Ir', 'Pt', 'Au']  # non-noble = the other 13 metals (our working definition)
BLUE, LIGHT_BLUE = '#1f6fb2', '#9ecae1'


def style():
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'Noto Sans SC', 'Arial'], 'font.family': 'sans-serif',
                         'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 300, 'figure.dpi': 120, 'font.size': 8, 'axes.titlesize': 9})


def load_records():
    '''Returns (table, X, year). Checks the input hash and row count against config/experiment.yaml.'''
    cfg = yaml.safe_load(open(ROOT / 'config' / 'experiment.yaml', encoding='utf-8'))
    path = Path(cfg['input']['path'])
    if data_io.sha256_file(path)[:16] != cfg['input']['expected_sha256_prefix']:
        raise ValueError('input table hash differs from the configuration')
    d = pd.read_excel(path, sheet_name=cfg['input']['sheet'])
    if len(d) != cfg['input']['expected_rows']:
        raise ValueError('unexpected row count')
    X = d[['元素_' + e for e in ELEMS]].to_numpy(dtype=int)
    return d, X, d['年份'].to_numpy(int)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / ('%s.%s' % (name, ext)), bbox_inches='tight')
    plt.close(fig)
