"""Curva de aprendizaje clásica con pocos datos (MIMII-DUE y MIMII-DG, válvula, un modelo por sección).
Uso: python scripts/curva_pocos_datos.py  (desde la carpeta del repositorio, entorno ayesa)."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
META=['dataset','machine_type','group','domain','split','label','snr_db','y','sample_rate_hz','duracion_s','archivo']
rows=[]
for ds in ['due','dg']:
    D=pd.read_csv(f'data/audio_features_mimii_{ds}.csv'); D=D[D.machine_type=='valve']
    F=[c for c in D.columns if c not in META]
    for sec in sorted(D.group.unique()):
        d=D[D.group==sec]; tr_all=d[(d.split=='train')&(d.domain=='source')]
        for n in [10,30,100,300,len(tr_all)]:
          for nv in [58,8]:
            for seed in range(5):
                tr=tr_all.sample(n=min(n,len(tr_all)),random_state=seed)
                sc=StandardScaler().fit(tr[F].fillna(0)); Xtr=sc.transform(tr[F].fillna(0))
                if nv<58: p=PCA(nv,random_state=0).fit(Xtr); Xtr=p.transform(Xtr)
                for name,mk in [('LOF',lambda: LocalOutlierFactor(min(20,len(tr)-1),novelty=True)),('OCSVM',lambda: OneClassSVM(gamma='scale',nu=0.1)),('IF',lambda: IsolationForest(n_estimators=200,random_state=seed))]:
                    m=mk().fit(Xtr)
                    for dom in ['source','target']:
                        te=d[(d.split=='test')&(d.domain==dom)]; Xte=sc.transform(te[F].fillna(0))
                        if nv<58: Xte=p.transform(Xte)
                        rows.append((ds.upper(),sec,'all' if n>=len(tr_all) else n,nv,name,dom,seed,A(te.y,-m.score_samples(Xte))))
r=pd.DataFrame(rows,columns=['ds','sec','n','nv','modelo','dominio','seed','auc'])
r['n']=r.n.astype(str)
s=r.groupby(['ds','nv','modelo','dominio','n']).auc.agg(['mean','std']).round(3).reset_index()
s.to_csv('data/curva_pocos_datos.csv',index=False)
print(s.pivot_table(index=['ds','nv','modelo','dominio'],columns='n',values='mean').to_string())
print(r.groupby(['ds','sec','nv','modelo','dominio']).auc.mean().unstack().round(2).query('nv==58').to_string())
