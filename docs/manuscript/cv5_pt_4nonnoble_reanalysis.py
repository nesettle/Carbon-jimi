import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(r'C:\Users\lbwnb\Documents\Codex\2026-11-10\zhe\outputs\her_integration_7890_20261112')
sys.path[:0]=[str(ROOT), str(ROOT/'scripts')]
from src import backgrounds as B, candidates as K, data_io, evaluation as EV, posterior_scores as PS
from src.future_targets import build_targets
from src.train_fit import check_background, fit_configs, window_backgrounds
from split_experiments import baseline_matrices, doi_clusters
from cv10 import group_folds
cfg=data_io.load_config(ROOT/'config'/'experiment.yaml'); rec=data_io.load_records(cfg)
X,nm,names=rec['X'],rec['n_metal'],rec['names']; e5,edges=K.build_5m(nm,len(names))
noble=['Ru','Rh','Pd','Ag','Ir','Pt','Au']; ni={names.index(x) for x in noble}; pt=names.index('Pt')
sub=np.array([pt in row and sum(int(i) in ni for i in row)==1 for row in e5])
assert sub.sum()==715
clusters=doi_clusters(rec['meta']); folds=group_folds(clusters,5,np.random.default_rng(cfg['prediction']['optimizer']['base_seed']+9005))
rows=[]
for f in range(5):
 evmask=folds==f; Xtr,Xev=X[~evmask],X[evmask]
 tr=window_backgrounds(Xtr,nm,cfg['background']); check_background(tr['diag'],cfg['background'])
 ok,_=B.eligibility(tr['c'],tr['E']); pc=dict(cfg['prediction']); pc['shape_caps']=[50,150]
 _,_,priors=fit_configs(tr,ok,pc)
 ss=PS.score_pairs(tr['c'][ok],tr['E']['bicm'][ok],priors[('bicm','single',150)],cfg['prediction']['eb05_quantile'])
 base=baseline_matrices(Xtr,nm)
 scores={}
 for name,key in [('A_EBGM','log_ebgm'),('A_EB05','log_eb05'),('Cosine','BL_PaperCosine'),('Popularity','BL_Popularity')]:
  v=np.full(len(ok),np.nan); v[ok]=ss[key] if key in ss else base[key][tr['pi'],tr['pj']]
  scores[name]=v
 H=np.log(Xtr.sum(0)[tr['pi']])+np.log(Xtr.sum(0)[tr['pj']])
 fut=window_backgrounds(Xev,nm,cfg['background']); check_background(fut['diag'],cfg['background'])
 of,_=B.eligibility(fut['c'],fut['E']); fc=cfg['future_targets']; pcf={'shape_min':fc['shape_min'],'rate_min':fc['rate_min'],'rate_max':fc['rate_max'],'optimizer':cfg['prediction']['optimizer']}
 targets,_,_=build_targets(fut,of,fc,pcf); t=targets['T2_BiCM_EB']; mask=(ok & np.isfinite(t))[edges].all(1)&sub
 te=K.edge_mean(t,edges); he=K.edge_mean(H,edges); idx=np.flatnonzero(mask); ti=idx[np.argsort(-te[idx],kind='stable')]
 for name,pscore in scores.items():
  cs=K.edge_mean(pscore,edges); rho=EV.spearman(cs[mask],te[mask])[0]; h=EV.spearman(cs[ok[edges].all(1)&sub],he[ok[edges].all(1)&sub])[0]
  pi=idx[np.argsort(-cs[idx],kind='stable')]; r={'fold':f,'method':name,'T2':rho,'popularity':h,'n_candidates':int(mask.sum())}
  for k in [50,100,150,200]: r[f'top{k}']=len(set(pi[:k])&set(ti[:k]))/k
  rows.append(r)
df=pd.DataFrame(rows); out=Path(r'C:\Users\lbwnb\Documents\Codex\2026-12-01\zi\outputs\manuscript\cv5_pt_4nonnoble_per_fold.csv'); df.to_csv(out,index=False,encoding='utf-8-sig')
summary=df.groupby('method').agg(['mean','std']); summary.to_csv(out.with_name('cv5_pt_4nonnoble_summary.csv'),encoding='utf-8-sig')
print(df.to_string(index=False)); print(summary.round(4).to_string())
