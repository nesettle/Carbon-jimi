from pathlib import Path
import hashlib
import itertools
import json
import sys

sys.dont_write_bytecode = True
ROOT = Path(r'C:\Users\lbwnb\Documents\Codex\2026-11-10\zhe\outputs\her_integration_7890_20261112')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import digamma, gammaln, logsumexp
from scipy.stats import gamma, rankdata
from src import backgrounds as B, gamma_models as G, posterior_scores as PS
from src import candidates as K, baselines as BL, data_io


def snapshot():
    return {p.relative_to(ROOT / 'results').as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / 'results').rglob('*') if p.is_file()}


def rho(a, b):
    return float(np.corrcoef(rankdata(np.round(a, 12)), rankdata(np.round(b, 12)))[0, 1])


before = snapshot()
cfg = data_io.load_config(ROOT / 'config' / 'experiment.yaml')
names = cfg['elements']['metals'] + cfg['elements']['nonmetals']
X = np.load(ROOT / 'supplementary' / 'cache' / 'X_all.npy').astype(np.int64)
split = pd.read_csv(ROOT / 'results' / 'split_records.csv')
assert np.array_equal(split.row_index, np.arange(len(X)))
Xtr, Xte = X[split['split'] == 'train'], X[split['split'] == 'future']
pi, pj, kinds = B.pair_arrays(27, 20)
train_scores = pd.read_csv(ROOT / 'results' / 'pair_scores_train_long.csv')
saved = train_scores[(train_scores.method_id == 'A_BiCM_SG') & (train_scores.shape_cap == 150)].sort_values('pair_id')
assert np.array_equal((Xtr.T @ Xtr)[pi, pj], saved.C_train)
assert np.array_equal(Xtr.sum(0)[pi], saved.n_i_train)
report = {'shape': list(X.shape), 'train_rows': len(Xtr), 'test_rows': len(Xte)}

bg = {}
for tag, Y in [('train', Xtr), ('future', Xte)]:
    C = Y.T @ Y
    E, P, fits = B.bicm_background(Y, 20)
    Es = np.outer(Y.sum(0), Y.sum(0)) / len(Y)
    manual = np.zeros((27, 27))
    blocks = {}
    for label, ids in [('M', np.arange(20)), ('X', np.arange(20, 27))]:
        Pr = P[:, ids]
        k = Y[:, ids].sum(1).astype(float)
        w = np.zeros(len(Y))
        valid = k >= 2
        w[valid] = k[valid] * (k[valid] - 1) / (k[valid] ** 2 - (Pr[valid] ** 2).sum(1))
        for a, b in itertools.combinations(ids, 2):
            manual[a, b] = manual[b, a] = np.sum(w * P[:, a] * P[:, b])
        blocks[label] = [{'k': int(z), 'n_records': int((k == z).sum()),
                          'w': float(w[k == z][0])} for z in np.unique(k)]
    for a in range(20):
        for b in range(20, 27):
            manual[a, b] = manual[b, a] = np.sum(P[:, a] * P[:, b])
    report[tag + '_background'] = {
        'fits': fits, 'max_manual_E_error': float(np.max(np.abs(manual - E))),
        'degree_correction': blocks,
        'totals': {t: {'C': float(C[pi, pj][kinds == t].sum()),
                       'E_bicm': float(E[pi, pj][kinds == t].sum()),
                       'E_simple': float(Es[pi, pj][kinds == t].sum())} for t in ['MM', 'MN', 'NN']}}
    bg[tag] = {'C': C[pi, pj].astype(float), 'bicm': E[pi, pj], 'simple': Es[pi, pj], 'P': P}
assert np.max(np.abs(bg['train']['bicm'] - saved.E_train.to_numpy())) < 1e-9
print('Background recomputation verified.', flush=True)

fit_summary = pd.read_csv(ROOT / 'results' / 'fit_summary_train.csv')
priors = {}
fit_checks = []
for bi, background in enumerate(['bicm', 'simple']):
    for ki, kind in enumerate(['single', 'double']):
        sr = fit_summary[(fit_summary.background == background) & (fit_summary.prior_kind == kind)
                         & (fit_summary.shape_cap == 150)].iloc[0]
        prior = G.as_prior(sr)
        priors[(background, kind)] = prior
        f = G.fit_single if kind == 'single' else G.fit_double
        refit, _ = f(bg['train']['C'], bg['train'][background], 150, cfg['prediction'],
                     cfg['prediction']['optimizer']['base_seed'] + 1000 * bi + 100 * ki + 1)
        fit_checks.append({'background': background, 'kind': kind, 'stored_prior': prior,
                           'refitted_prior': G.as_prior(refit), 'stored_nll': float(sr.nll),
                           'refitted_nll': refit['nll'], 'nll_difference': float(refit['nll'] - sr.nll)})
report['fit_checks'] = fit_checks
print('Single and mixture priors refitted at cap 150.', flush=True)

all_scores = {}
score_checks = []
for (background, kind), prior in priors.items():
    C, E = bg['train']['C'], bg['train'][background]
    components, Q = PS.components(C, E, prior)
    if kind == 'single':
        manual_log = digamma(prior['a'] + C) - np.log(prior['b'] + E)
        quantile = gamma.ppf(.05, prior['a'] + C, scale=1 / (prior['b'] + E))
    else:
        logpost = []
        for a, b, w in [(prior['a1'], prior['b1'], prior['w']),
                        (prior['a2'], prior['b2'], 1 - prior['w'])]:
            logpost.append(np.log(w) + gammaln(a+C)-gammaln(a)-gammaln(C+1)
                           + a*np.log(b/(b+E)) + C*np.log(E/(b+E)))
        post = np.exp(np.asarray(logpost) - logsumexp(logpost, axis=0))
        manual_log = (post[0] * (digamma(prior['a1']+C)-np.log(prior['b1']+E))
                      + post[1] * (digamma(prior['a2']+C)-np.log(prior['b2']+E)))
        assert np.max(np.abs(post[0] - Q)) < 1e-13
        quantile = None
    computed = PS.score_pairs(C, E, prior)
    method = {('bicm','single'):'A_BiCM_SG', ('bicm','double'):'B_BiCM_MGPS',
              ('simple','single'):'C_Simple_SG', ('simple','double'):'D_Simple_MGPS'}[(background,kind)]
    rows = train_scores[(train_scores.method_id == method) & (train_scores.shape_cap == 150)].sort_values('pair_id')
    checks = {'method': method, 'manual_log_EBGM_error': float(np.max(np.abs(manual_log-computed['log_ebgm']))),
              'stored_log_EBGM_error': float(np.max(np.abs(rows.log_EBGM-manual_log))),
              'stored_log_EB05_error': float(np.max(np.abs(rows.log_EB05-computed['log_eb05']))),
              'max_quantile_CDF_residual': float(computed['cdf_resid'].max())}
    if quantile is not None:
        checks['single_quantile_independent_ppf_error'] = float(np.max(np.abs(np.log(quantile)-computed['log_eb05'])))
    score_checks.append(checks)
    all_scores[method + ' EBGM'] = manual_log
    all_scores[method + ' EB05'] = computed['log_eb05']
report['score_checks'] = score_checks

future_fit = pd.read_csv(ROOT / 'results' / 'fit_summary_future.csv')
frow = future_fit[future_fit.background == 'bicm'].iloc[0]
fprior = G.as_prior(frow)
fc = cfg['future_targets']
fpc = {k: fc[k] for k in ['shape_min', 'rate_min', 'rate_max']}
fpc['optimizer'] = cfg['prediction']['optimizer']
frefit, _ = G.fit_single(bg['future']['C'], bg['future']['bicm'], 150, fpc,
                         cfg['prediction']['optimizer']['base_seed'] + 5000)
target = digamma(fprior['a'] + bg['future']['C']) - np.log(fprior['b'] + bg['future']['bicm'])
saved_targets = pd.read_csv(ROOT / 'results' / 'pair_targets_future_long.csv')
saved_target = saved_targets[saved_targets.target_id == 'T2_BiCM_EB'].sort_values('pair_id')
report['future_target'] = {'prior': fprior, 'refit_prior': G.as_prior(frefit),
                           'stored_max_error': float(np.max(np.abs(target-saved_target.T2.to_numpy())))}

S = BL.paper_cosine(Xtr, 20)[pi,pj]
saved_bl = pd.read_csv(ROOT / 'results' / 'baselines' / 'pair_scores_baselines.csv').sort_values('pair_id')
i, j = names.index('Pd'), names.index('Au')
manual_channel = []
context = []
for ids in [np.arange(20), np.arange(20,27)]:
    rows = Xtr[:,ids].astype(float)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    U = np.divide(rows, norms, out=np.zeros_like(rows), where=norms>0)
    left, right = U[Xtr[:,i]>0], U[Xtr[:,j]>0]
    explicit = float((left @ right.T).mean())
    centroid_dot = float(left.mean(0) @ right.mean(0))
    manual_channel.append(explicit)
    context.append({'all_record_pairs_mean': explicit, 'mean_unit_vector_dot': centroid_dot,
                    'centroid_renormalized_cosine': float(centroid_dot / np.linalg.norm(left.mean(0)) / np.linalg.norm(right.mean(0)))})
report['cosine'] = {'stored_max_error': float(np.max(np.abs(S-saved_bl.BL_PaperCosine.to_numpy()))),
                     'Pd_Au_channels': context, 'Pd_Au_channel_average': float(np.mean(manual_channel))}
all_scores['PaperCosine'] = S
H = np.log(Xtr.sum(0)[pi]) + np.log(Xtr.sum(0)[pj])
all_scores['Popularity'] = H

e5,d5=K.build_5m(20,27)
e4,d4=K.build_4m1x(20,27)
noble={names.index(s) for s in ['Ru','Rh','Pd','Ag','Ir','Pt','Au']}
non=[i for i in range(20) if i not in noble]
restricted=np.array([len(set(row)&noble)==1 for row in e5])
pt=restricted & np.array([names.index('Pt') in row for row in e5])
tasks={'5M':(e5,d5), '4M1X':(e4,d4), '4N1P':(e5[restricted],d5[restricted]), '4NPt':(e5[pt],d5[pt])}
pid=K.pair_id_matrix(27)
metrics=[]
for task,(els,edges) in tasks.items():
    tc=target[edges].mean(1)
    hc=H[edges].mean(1)
    for method,s in all_scores.items():
        cs=s[edges].mean(1)
        if task in ['5M','4M1X']:
            partners=range(20) if task=='5M' else range(20,27)
            aff=np.mean([rho(s[pid[seed,[p for p in partners if p!=seed]]],
                             target[pid[seed,[p for p in partners if p!=seed]]]) for seed in range(20)])
        else:
            aff=np.mean([rho(cs[np.any(els==seed,axis=1)],tc[np.any(els==seed,axis=1)]) for seed in non])
        metrics.append({'task':task,'method':method,'n_candidates':len(els),
                        'T2_spearman':rho(cs,tc),'popularity_rho':rho(cs,hc),'affinity':float(aff)})
report['metrics']=metrics

examples=[]
for a,b in [('Ni','Co'),('Pd','Au'),('Pd','Mo'),('Co','Te'),('Au','Ag'),('Ir','Ru')]:
    i,j=names.index(a),names.index(b)
    k=int(pid[i,j])
    row={'pair':a+'-'+b,'C_train':float(bg['train']['C'][k]),
         'E_bicm':float(bg['train']['bicm'][k]),'E_simple':float(bg['train']['simple'][k]),
         'raw_ratio':float(bg['train']['C'][k]/bg['train']['bicm'][k]),
         'A_EBGM':float(np.exp(all_scores['A_BiCM_SG EBGM'][k])),
         'A_EB05':float(np.exp(all_scores['A_BiCM_SG EB05'][k])),
         'B_EBGM':float(np.exp(all_scores['B_BiCM_MGPS EBGM'][k])),
         'B_EB05':float(np.exp(all_scores['B_BiCM_MGPS EB05'][k])),
         'B_Q_low':float(PS.components(bg['train']['C'],bg['train']['bicm'],priors[('bicm','double')])[1][k]),
         'PaperCosine':float(S[k]), 'C_future':float(bg['future']['C'][k]),
         'E_future':float(bg['future']['bicm'][k]),'T2_pair':float(target[k])}
    row['B_Q_high']=1-row['B_Q_low']
    examples.append(row)
report['examples']=examples
sg=priors[('bicm','single')]
report['illustrations']=[{'C':c,'E':e,'raw_ratio':c/e,
                          'EBGM':float(np.exp(digamma(sg['a']+c)-np.log(sg['b']+e))),
                          'posterior_mean':float((sg['a']+c)/(sg['b']+e))}
                         for c,e in [(250,200),(5,4),(1,.02)]]
after=snapshot()
report['results_unchanged']=before==after
report['results_file_count']=len(after)
assert before==after
(OUT/'audit_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'fit_checks':fit_checks, 'score_checks':score_checks,'future_target':report['future_target'],
                  'cosine':report['cosine'],'examples':examples,'illustrations':report['illustrations'],
                  'results_unchanged':before==after,'results_file_count':len(after)},ensure_ascii=False,indent=2))
print(pd.DataFrame(metrics).round(6).to_string(index=False))
