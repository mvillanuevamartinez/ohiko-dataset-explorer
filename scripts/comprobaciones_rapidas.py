"""Comprobaciones rápidas OHIKO (válvula).

Uso (Anaconda Prompt, entorno ayesa, desde la carpeta del repositorio):
    python scripts/comprobaciones_rapidas.py

Lee data/audio_features_mimii*.csv y muestra:
  1. AUC univariante (las 5 mejores variables) en MIMII, MIMII-DUE y MIMII-DG.
  2. Comprobaciones de MIMII por ID: mejor variable, supervisado, una clase,
     si el ID se reconoce, una clase dejando un ID fuera y deriva con el
     número de fichero.
Solo usa pandas, numpy y scikit-learn.
"""
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold

META = ["dataset", "machine_type", "group", "domain", "split", "label", "snr_db",
        "y", "sample_rate_hz", "duracion_s", "archivo"]


def variables(d):
    return [c for c in d.columns if c not in META]


def auc_simetrico(y, x):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def mejores(d, n=5):
    F = variables(d)
    s = pd.Series({c: auc_simetrico(d.y, d[c].fillna(0)) for c in F})
    return s.sort_values(ascending=False).head(n).round(3)


def bloque(titulo):
    print("\n" + "=" * 70 + "\n" + titulo + "\n" + "=" * 70)


# 1. AUC univariante en los tres datasets ---------------------------------
mimii = pd.read_csv("data/audio_features_mimii.csv")
bloque("1a. MIMII valve 0 dB: AUC univariante (todas las ID juntas)")
print(mimii.y.value_counts().to_dict())
print(mimii.pipe(mejores).to_string())

for nombre, fichero in [("MIMII-DUE", "data/audio_features_mimii_due.csv"),
                        ("MIMII-DG", "data/audio_features_mimii_dg.csv")]:
    d = pd.read_csv(fichero)
    d = d[d.machine_type == "valve"]
    test = d[d.split == "test"]
    bloque(f"1b. {nombre} valve: AUC univariante solo en test oficial (A1)")
    for dom in ["source", "target"]:
        t = test[test.domain == dom]
        print(f"-- dominio {dom} ({len(t)} filas)")
        print(mejores(t).to_string())
    print("-- control A2: AUC usando solo el dominio como puntuación (train+test)")
    print(round(auc_simetrico(d.y, (d.domain == "target").astype(int)), 3))

# 2. Comprobaciones de MIMII -----------------------------------------------
F = variables(mimii)
X = mimii[F].fillna(0).to_numpy()
y = mimii.y.to_numpy()
g = mimii.group.to_numpy(dtype=object)
ids = sorted(set(g))
rf = lambda: RandomForestClassifier(300, random_state=0, n_jobs=-1)

bloque("2a. Mejor variable por ID (AUC univariante dentro de cada máquina)")
for i in ids:
    s = mejores(mimii[g == i], 2)
    print(i, " | ".join(f"{k} {v}" for k, v in s.items()))

bloque("2b. Supervisado (Random Forest, validación cruzada 5) por ID")
for i in ids:
    m = g == i
    p = cross_val_predict(rf(), X[m], y[m], method="predict_proba",
                          cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]
    print(i, round(roc_auc_score(y[m], p), 3))

bloque("2c. Una clase (LOF) por ID: entrena con el 70 % de normales")
rng = np.random.default_rng(0)
for i in ids:
    m = np.where(g == i)[0]
    nrm = m[y[m] == 0].copy(); rng.shuffle(nrm)
    tr = nrm[: int(0.7 * len(nrm))]; te = np.setdiff1d(m, tr)
    sc = StandardScaler().fit(X[tr])
    lof = LocalOutlierFactor(20, novelty=True).fit(sc.transform(X[tr]))
    print(i, round(roc_auc_score(y[te], -lof.score_samples(sc.transform(X[te]))), 3))

bloque("2d. ¿Se reconoce de qué máquina (ID) es cada grabación normal?")
mn = y == 0
p = cross_val_predict(rf(), X[mn], g[mn].astype(str), cv=5)
print("acierto:", round((p == g[mn].astype(str)).mean(), 3), "(azar = 0,25)")

bloque("2e. Una clase entrenada con las otras 3 ID, evaluada en la ID que queda fuera")
for i in ids:
    tr = (g != i) & (y == 0); te = g == i
    sc = StandardScaler().fit(X[tr])
    lof = LocalOutlierFactor(20, novelty=True).fit(sc.transform(X[tr]))
    print(i, round(roc_auc_score(y[te], -lof.score_samples(sc.transform(X[te]))), 3))

bloque("2f. Deriva: correlación (Spearman) de cada variable con el número de fichero, solo normales")
idx = mimii.archivo.str.extract(r"(\d+)\.wav$")[0].astype(int)
for i in ids:
    s = mimii[(g == i) & (y == 0)]
    c = pd.Series({f: abs(idx[s.index].corr(s[f], method="spearman")) for f in F})
    print(i, c.idxmax(), round(c.max(), 2))

bloque("2g. Intensidad (rms_db) por ID y etiqueta")
print(mimii.groupby(["group", "label"]).rms_db.agg(["mean", "std"]).round(2).to_string())
