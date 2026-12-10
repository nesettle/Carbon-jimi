# -*- coding: utf-8 -*-
'''Stage 6: evaluation runner (T2 Spearman, MM/MN partner affinity, training popularity correlation, shape-cap sensitivity).

Run from the project root:  python -m src.run_evaluation config/experiment.yaml
Needs the persisted prediction files (stage predict) and the persisted future targets (stage future).
All 24 method x cap x score configurations are reported; 150 is only the pre-fixed reference cap and nothing is
selected on 2025+ metrics. No bootstrap, no rolling windows, no extra baselines, no support strata.
'''
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import affinity as AF
from src import candidates as K
from src import data_io
from src import evaluation as EV
from src.rankings import edge_hash

METHOD_OF = {('bicm', 'single'): 'A_BiCM_SG', ('bicm', 'double'): 'B_BiCM_MGPS',
             ('simple', 'single'): 'C_Simple_SG', ('simple', 'double'): 'D_Simple_MGPS'}
ENC = {'index': False, 'encoding': 'utf-8-sig'}


def verify_prediction_files(out):
    '''Training outputs, the 48 ranking files and the future targets must be byte-identical to what their stages wrote.'''
    bad = []
    th = json.load(open(out / 'train_output_hashes.json', encoding='utf-8'))
    for name, h in th.items():
        if data_io.sha256_file(out / name) != h:
            bad.append(name)
    man = pd.read_csv(out / 'rankings' / 'ranking_manifest.csv')
    for _, r in man.iterrows():
        if data_io.sha256_file(out / r['file']) != r['sha256']:
            bad.append(r['file'])
    fh = json.load(open(out / 'future_output_hashes.json', encoding='utf-8'))
    for name, h in fh.items():
        if data_io.sha256_file(out / name) != h:
            bad.append(name)
    if bad:
        raise RuntimeError('persisted files changed before evaluation: %s' % bad[:5])
    return {'train_files': len(th), 'ranking_files': int(len(man)), 'future_files': len(fh)}


def load_inputs(cfg, out):
    el = cfg['elements']
    names = list(el['metals']) + list(el['nonmetals'])
    nm, ne = len(el['metals']), len(names)
    long = pd.read_csv(out / 'pair_scores_train_long.csv')
    S = {sc: EV.by_pair(long, sc) for sc in EV.SCORES}
    base = long[(long['method_id'] == 'A_BiCM_SG') & (long['shape_cap'] == cfg['prediction']['reference_shape_cap'])].sort_values('pair_id')
    kind = base['pair_kind'].to_numpy()
    te = base['eligible'].to_numpy(bool)
    ni, nj = base['n_i_train'].to_numpy(float), base['n_j_train'].to_numpy(float)
    if (ni <= 0).any() or (nj <= 0).any():
        raise ValueError('training frequency of zero: popularity is undefined')
    H = np.log(ni) + np.log(nj)
    for sc in EV.SCORES:
        for key, v in S[sc].items():
            if not np.isfinite(v[te]).all():
                raise ValueError('non-finite score on an eligible pair: %s %s' % (sc, key))
    T = EV.target_arrays(pd.read_csv(out / 'pair_targets_future_long.csv'))
    if sorted(T) != sorted(EV.TARGET_IDS):
        raise ValueError('future targets differ from the four fixed ids')
    cand = {'5M': K.build_5m(nm, ne), '4M1X': K.build_4m1x(nm, ne)}
    saved = json.load(open(out / 'candidate_index_hash.json', encoding='utf-8'))
    for task, (elems, edges) in cand.items():
        if edge_hash(elems, edges) != saved[task]['index_sha256']:
            raise RuntimeError('ten-edge index differs from the ranking index: ' + task)
    return {'names': names, 'nm': nm, 'ne': ne, 'S': S, 'kind': kind, 'te': te, 'H': H, 'T': T, 'cand': cand}


def write_masks(out, I, pm, cmask, ctrain, min_partners):
    mdir = out / 'evaluation_masks'
    mdir.mkdir(parents=True, exist_ok=True)
    kind = I['kind']
    reason = np.where(~I['te'], 'not eligible in training', np.where(~pm, 'future target undefined', ''))
    pd.DataFrame({'pair_id': np.arange(len(pm)), 'pair_kind': kind, 'in_common_pairs': pm, 'reason': reason}).to_csv(mdir / 'common_pairs.csv', **ENC)
    rows = []
    for cat in ('MM', 'MN'):
        part = AF.partner_ids(I['nm'], I['ne'], cat)
        for m in range(I['nm']):
            partners, pids = part[m]
            for a, p in zip(partners, pids):
                rows.append({'category': cat, 'seed_metal': I['names'][m], 'partner': I['names'][a], 'pair_id': int(p), 'in_common_pairs': bool(pm[p])})
    sp = pd.DataFrame(rows)
    sp.to_csv(mdir / 'seed_partner_lists.csv', **ENC)
    cnt = sp.groupby(['category', 'seed_metal'])['in_common_pairs'].sum()
    info = {'common_pairs': {'n': int(pm.sum()), 'sha256': EV.id_hash(np.where(pm)[0]), 'MM': int((pm & (kind == 'MM')).sum()),
                             'MN': int((pm & (kind == 'MN')).sum()), 'NN': int((pm & (kind == 'NN')).sum())},
            'candidates': {t: {'n_total': int(len(cmask[t])), 'n_common': int(cmask[t].sum()), 'sha256': EV.id_hash(np.where(cmask[t])[0]),
                               'n_train_scoreable': int(ctrain[t].sum())} for t in cmask},
            'affinity_min_partners': int(min_partners),
            'seed_lists_below_min_partners': {'%s/%s' % k: int(v) for k, v in cnt.items() if v < min_partners}}
    with open(mdir / 'evaluation_masks.json', 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=1)
    return info


def top20(cs, idx, k=20):
    order = idx[np.lexsort((idx, -np.round(cs[idx], 12)))]
    return set(order[:k].tolist())


def cap_change(df, keys, val, section, metric, cap_pairs):
    out = []
    for ca, cb in cap_pairs:
        a = df[df['shape_cap'] == ca][keys + [val]].rename(columns={val: 'value_a'})
        b = df[df['shape_cap'] == cb][keys + [val]].rename(columns={val: 'value_b'})
        m = a.merge(b, on=keys)
        m['section'], m['metric'], m['cap_a'], m['cap_b'] = section, metric, ca, cb
        m['change'] = m['value_b'] - m['value_a']
        out.append(m)
    return pd.concat(out, ignore_index=True)


def sensitivity(out, I, cmask, t2, pop, aff, caps):
    cap_pairs = [(caps[0], caps[1]), (caps[1], caps[2]), (caps[0], caps[2])]
    rows = []
    fit = pd.read_csv(out / 'fit_summary_train.csv')
    fit['method_id'] = [METHOD_OF[(b, k)] for b, k in zip(fit['background'], fit['prior_kind'])]
    flag_cols = [c for c in fit.columns if c.endswith('_at_lo') or c.endswith('_at_hi')]
    param_cols = ['nll', 'a', 'b', 'a1', 'b1', 'a2', 'b2', 'w', 'mean1', 'mean2', 'cv1', 'cv2']
    for mid, g in fit.groupby('method_id'):
        g = g.set_index('shape_cap')
        for ca, cb in cap_pairs:
            for col in [c for c in param_cols + flag_cols if c in g.columns]:
                va, vb = g.loc[ca, col], g.loc[cb, col]
                if pd.isna(va) or pd.isna(vb):
                    continue
                rows.append({'section': 'fit', 'method_id': mid, 'cap_a': ca, 'cap_b': cb, 'metric': col,
                             'value_a': float(va), 'value_b': float(vb), 'change': float(vb) - float(va)})
    for task, (elems, edges) in I['cand'].items():
        idx = np.where(cmask[task])[0]
        for score in EV.SCORES:
            for mid in EV.METHODS:
                cs = {cap: K.edge_mean(I['S'][score][(mid, cap)], edges) for cap in caps}
                for ca, cb in cap_pairs:
                    r, n, why = EV.spearman(cs[ca][idx], cs[cb][idx])
                    ov = len(top20(cs[ca], idx) & top20(cs[cb], idx)) / 20.0
                    base = {'section': 'ranking', 'category': task, 'method_id': mid, 'score_type': score, 'cap_a': ca, 'cap_b': cb, 'n': n}
                    rows.append(dict(base, metric='candidate_rank_spearman', value=r, note=why))
                    rows.append(dict(base, metric='top20_overlap_fraction', value=ov, note=''))
    frames = [pd.DataFrame(rows)]
    k4 = ['target_id', 'method_id', 'score_type', 'category']
    frames.append(cap_change(t2, k4, 'rho', 't2_spearman', 'rho', cap_pairs))
    frames.append(cap_change(aff, k4, 'affinity_macro', 'affinity', 'affinity_macro', cap_pairs))
    frames.append(cap_change(pop, ['method_id', 'score_type', 'category'], 'rho', 'popularity', 'rho', cap_pairs))
    res = pd.concat(frames, ignore_index=True)
    cols = ['section', 'category', 'target_id', 'method_id', 'score_type', 'cap_a', 'cap_b', 'metric', 'value', 'value_a', 'value_b', 'change', 'n', 'note']
    return res.reindex(columns=cols)


def print_reference(cfg, t2, aff, pop):
    cap = cfg['prediction']['reference_shape_cap']
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    two = ['T2_BiCM_EB', 'T2_Simple_EB']
    print('--- T2 Spearman, cap %d, the two EB targets' % cap)
    r = t2[(t2['shape_cap'] == cap) & t2['target_id'].isin(two)]
    print(r.pivot_table(index=['target_id', 'method_id'], columns=['score_type', 'category'], values='rho').round(3).to_string())
    print('--- partner affinity (macro average), cap %d' % cap)
    a = aff[(aff['shape_cap'] == cap) & aff['target_id'].isin(two)]
    print(a.pivot_table(index=['target_id', 'method_id'], columns=['score_type', 'category'], values='affinity_macro').round(3).to_string())
    print('common seed lists', a.groupby(['target_id', 'category'])['n_common_lists'].first().to_dict())
    print('--- correlation with training popularity, cap %d' % cap)
    p = pop[pop['shape_cap'] == cap]
    print(p.pivot_table(index='method_id', columns=['score_type', 'category'], values='rho').round(3).to_string())


def run_evaluate(cfg_path):
    cfg = data_io.load_config(cfg_path)
    out = Path(cfg['project_root']) / 'results'
    chk = verify_prediction_files(out)
    I = load_inputs(cfg, out)
    ev = cfg['evaluation']
    pm = EV.common_pair_mask(I['te'], I['T'])
    cmask = {t: pm[e[1]].all(1) for t, e in I['cand'].items()}
    ctrain = {t: I['te'][e[1]].all(1) for t, e in I['cand'].items()}
    masks = write_masks(out, I, pm, cmask, ctrain, ev['affinity_min_partners'])
    t2, pop = EV.t2_and_popularity(I['S'], I['T'], pm, I['te'], I['H'], I['kind'], I['cand'], cmask, ctrain)
    seed = AF.per_seed(I['S'], I['T'], pm, I['names'], I['nm'], I['ne'], ev['affinity_min_partners'])
    aff = AF.summarize(seed, I['nm'])
    t2.to_csv(out / 'metrics_t2_spearman.csv', float_format='%.12g', **ENC)
    pop.to_csv(out / 'popularity_correlation.csv', float_format='%.12g', **ENC)
    seed.to_csv(out / 'affinity_per_seed.csv', float_format='%.12g', **ENC)
    aff.to_csv(out / 'affinity_summary.csv', float_format='%.12g', **ENC)
    res = sensitivity(out, I, cmask, t2, pop, aff, sorted(cfg['prediction']['shape_caps']))
    res.to_csv(out / 'shape_cap_sensitivity.csv', float_format='%.12g', **ENC)
    summary = {'window': EV.WINDOW, 'prediction_files_verified': chk, 'masks': masks,
               't2_rows': int(len(t2)), 't2_rows_not_ok': int((t2['status'] != 'ok').sum()),
               'popularity_rows': int(len(pop)), 'popularity_rows_not_ok': int((pop['status'] != 'ok').sum()),
               'affinity_seed_rows': int(len(seed)), 'affinity_seed_rows_invalid': int((~seed['valid']).sum()),
               'affinity_summary_rows': int(len(aff)), 'sensitivity_rows': int(len(res))}
    with open(out / 'evaluation_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'masks'}))
    print('common pairs', masks['common_pairs'], 'candidates', masks['candidates'], 'short seed lists', masks['seed_lists_below_min_partners'])
    print_reference(cfg, t2, aff, pop)


if __name__ == '__main__':
    run_evaluate(sys.argv[1])
