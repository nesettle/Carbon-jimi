# -*- coding: utf-8 -*-
'''Stage 0-1: read the 7,890-record table, audit it and build the train/future split.

Source mapping: column-name based reading and the element-order layout follow C4
(rolling_validation.py, data block) and C1 (run_robustness.py, ELS layout). This version
reads only the Excel file named in the config, has no top-level side effects, and refuses
legacy 8,815-record inputs.
'''
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

META_COLS = ['row_index', '筛后记录ID', '文献编号', 'DOI', '年份']


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_records(cfg):
    inp, el = cfg['input'], cfg['elements']
    p = Path(inp['path'])
    for bad in inp['forbidden_path_substrings']:
        if bad.lower() in str(p).lower():
            raise ValueError('forbidden legacy input: ' + str(p))
    if not p.is_file():
        raise FileNotFoundError(str(p))
    digest = sha256_file(p)
    if not digest.startswith(inp['expected_sha256_prefix']):
        raise ValueError('input hash mismatch: ' + digest)
    df = pd.read_excel(p, sheet_name=inp['sheet'])
    if len(df) != inp['expected_rows']:
        raise ValueError('row count %d, expected %d' % (len(df), inp['expected_rows']))
    if df.columns.duplicated().any():
        raise ValueError('duplicate column names')
    names = list(el['metals']) + list(el['nonmetals'])
    cols = [el['column_prefix'] + e for e in names]
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError('missing element columns: %s' % miss)
    A = df[cols]
    if A.isna().any().any():
        raise ValueError('missing values in element columns')
    vals = A.to_numpy()
    if not np.isin(vals, [0, 1]).all():
        raise ValueError('element columns are not 0/1')
    ycol = pd.to_numeric(df[cfg['split']['year_column']], errors='raise')
    if ycol.isna().any():
        raise ValueError('unparsable year')
    yf = ycol.to_numpy(dtype=float)
    if (yf != np.round(yf)).any():
        raise ValueError('non-integer year')
    meta = df[[c for c in cfg['metadata_columns'] if c in df.columns]].copy()
    meta.insert(0, 'row_index', np.arange(len(df)))
    return {'X': vals.astype(np.int64), 'year': yf.astype(np.int64), 'meta': meta, 'names': names,
            'n_metal': len(el['metals']), 'sha256': digest, 'path': str(p),
            'columns': [str(c) for c in df.columns]}


def split_masks(cfg, year):
    s = cfg['split']
    if not s['include_year_2027'] or s['excluded_future_years']:
        raise ValueError('2027 records must stay in the future window')
    train, future = year <= s['train_year_max'], year >= s['future_year_min']
    if (train & future).any() or not (train | future).all():
        raise ValueError('train/future masks must partition all records')
    if (int(train.sum()), int(future.sum())) != (s['expected_train_rows'], s['expected_future_rows']):
        raise ValueError('split sizes %d/%d differ from the expected ones' % (train.sum(), future.sum()))
    for y, n in s['expected_future_year_counts'].items():
        if int((year == int(y)).sum()) != n:
            raise ValueError('record count of year %s differs from %d' % (y, n))
    return train, future


def build_audit(cfg, rec):
    X, year, meta, names = rec['X'], rec['year'], rec['meta'], rec['names']
    train, future = split_masks(cfg, year)
    n_all, n_tr, n_fu = X.sum(0), X[train].sum(0), X[future].sum(0)
    doi = meta['DOI'].dropna().astype(str)
    vc = doi.value_counts()
    yrs, cnt = np.unique(year, return_counts=True)
    n27 = int((year[future] == 2027).sum())
    elements = [{'element': e, 'kind': 'metal' if i < rec['n_metal'] else 'nonmetal', 'n_all': int(n_all[i]),
                 'n_train': int(n_tr[i]), 'n_future': int(n_fu[i])} for i, e in enumerate(names)]
    sp = cfg['split']
    checks = {'rows': len(X) == cfg['input']['expected_rows'],
              'matrix_shape': X.shape == (len(X), len(names)),
              'train_rows': int(train.sum()) == sp['expected_train_rows'],
              'future_rows': int(future.sum()) == sp['expected_future_rows'],
              'year_2027_all_in_future': n27 == sp['expected_future_year_counts'][2027],
              'train_all_elements_present': bool((n_tr > 0).all()),
              'future_all_elements_present': bool((n_fu > 0).all()),
              'binary_no_missing': True, 'legacy_8815_npz_not_used': True}
    audit = {'experiment_id': cfg['experiment_id'], 'input_path': rec['path'], 'input_sha256': rec['sha256'],
             'sheet': cfg['input']['sheet'], 'rows': int(len(X)), 'n_columns': len(rec['columns']),
             'columns': rec['columns'], 'row_unit': cfg['input']['row_unit'], 'element_order': names,
             'matrix_shape': list(X.shape), 'matrix_dtype': str(X.dtype),
             'year_min': int(year.min()), 'year_max': int(year.max()),
             'year_counts': {str(int(y)): int(c) for y, c in zip(yrs, cnt)},
             'train_rows': int(train.sum()), 'future_rows': int(future.sum()), 'future_rows_year_2027': n27,
             'doi_unique_nonnull': int(vc.size), 'doi_null_rows': int(meta['DOI'].isna().sum()),
             'doi_with_multiple_records': int((vc > 1).sum()),
             'records_in_multi_record_dois': int(vc[vc > 1].sum()),
             'doi_handling': 'null DOIs are not grouped; no DOI union, no extra deduplication, no row deletion',
             'elements': elements, 'checks': checks, 'all_checks_pass': all(checks.values())}
    return audit, train, future


def write_audit(cfg, rec, outdir):
    audit, train, future = build_audit(cfg, rec)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    meta = rec['meta']
    sp = meta[META_COLS].copy()
    sp['split'] = np.where(train, 'train', 'future')
    sp['is_2027'] = rec['year'] == 2027
    sp.to_csv(out / 'split_records.csv', index=False, encoding='utf-8-sig')
    y27 = meta.loc[rec['year'] == 2027, META_COLS + ['文献标题']].copy()
    y27['included_in_evaluation'] = True
    y27.to_csv(out / 'year_2027_records.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(audit['elements']).to_csv(out / 'element_frequency.csv', index=False, encoding='utf-8-sig')
    with open(out / 'data_audit.json', 'w', encoding='utf-8') as f:
        json.dump(audit, f, ensure_ascii=False, indent=1)
    return audit


if __name__ == '__main__':
    cfg = load_config(sys.argv[1])
    rec = load_records(cfg)
    a = write_audit(cfg, rec, Path(cfg['project_root']) / 'results')
    keys = ('rows', 'train_rows', 'future_rows', 'future_rows_year_2027', 'doi_unique_nonnull', 'doi_null_rows', 'checks')
    print(json.dumps({k: a[k] for k in keys}, ensure_ascii=False))
