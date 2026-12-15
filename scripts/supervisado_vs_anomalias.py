"""
supervisado_vs_anomalias.py

Compara, con las mismas 58 variables de audio, dos formas de abordar los datos MIMII:

  - Clasificación supervisada: el modelo aprende con normales y anómalas.
  - Detección de anomalías de una clase: el modelo aprende solo con normales
    y puntúa lo "raro" que es cada grabación.

Hace dos experimentos por dataset y máquina:

  E1 "anomalias_conocidas": reparto aleatorio estratificado (70 % entrenamiento,
     30 % evaluación) por etiqueta, grupo (ID o sección) y dominio. Las anomalías
     de evaluación son del mismo tipo que las de entrenamiento.

  E2 "anomalias_no_vistas": para cada grupo (ID en MIMII, sección en MIMII-DUE/DG)
     se retiran del entrenamiento TODAS sus anomalías y el 30 % de sus normales.
     Se evalúa en esas normales retiradas más esas anomalías. Simula que aparece
     una avería en un contexto que el modelo supervisado no ha visto.

Las dos familias de modelos ven exactamente las mismas grabaciones normales; la
única diferencia es que los supervisados ven además las anomalías de entrenamiento.

Uso (Anaconda Prompt, entorno ayesa, desde la carpeta del repo):
    python scripts/supervisado_vs_anomalias.py
    python scripts/supervisado_vs_anomalias.py --machines valve slider --seeds 5

Lee:   data/audio_features_mimii.csv, data/audio_features_mimii_due.csv,
       data/audio_features_mimii_dg.csv (los que existan)
Crea:  data/supervisado_vs_anomalias.csv          (una fila por ejecución)
       data/supervisado_vs_anomalias_resumen.csv  (medias por modelo y experimento)
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parent.parent / "data"
FICHEROS = {
    "MIMII": "audio_features_mimii.csv",
    "MIMII-DUE": "audio_features_mimii_due.csv",
    "MIMII-DG": "audio_features_mimii_dg.csv",
}
METADATOS = {"dataset", "machine_type", "group", "domain", "split", "label",
              "snr_db", "y", "sample_rate_hz", "duracion_s", "archivo"}
FRACCION_EVAL = 0.30


# ---------------------------------------------------------------- modelos
def modelos_supervisados(seed):
    return {
        "Regresión logística": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=5000)),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   n_jobs=-1, random_state=seed)),
        "HistGradientBoosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(class_weight="balanced",
                                           random_state=seed)),
    }


def modelos_una_clase(seed):
    return {
        "Isolation Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1)),
        "One-Class SVM": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            OneClassSVM(kernel="rbf", nu=0.1, gamma="scale")),
        "LOF": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LocalOutlierFactor(n_neighbors=20, novelty=True)),
    }


def puntuar(modelo, tipo, X):
    """Puntuación de anomalía: cuanto más alta, más anómala."""
    if tipo == "supervisado":
        return modelo.predict_proba(X)[:, 1]
    return -modelo.score_samples(X)


# ---------------------------------------------------------------- métricas
def auroc_seguro(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def metricas(y, s, dominio):
    fila = {
        "auroc": auroc_seguro(y, s),
        "auprc": average_precision_score(y, s) if y.sum() > 0 else np.nan,
        "prevalencia": y.mean(),
        "n_eval": len(y),
        "n_anomalas_eval": int(y.sum()),
        "auroc_source": np.nan,
        "auroc_target": np.nan,
    }
    for dom in ("source", "target"):
        m = dominio == dom
        if m.any():
            fila[f"auroc_{dom}"] = auroc_seguro(y[m], s[m])
    return fila


# ---------------------------------------------------------------- repartos
def estrato(df):
    return (df["y"].astype(str) + "|" + df["group"].astype(str) + "|"
            + df["domain"].astype(str))


def muestra_estratificada(df, frac, rng):
    """Índices de una muestra del frac por estrato (al menos 1 por estrato si cabe)."""
    elegidos = []
    for _, sub in df.groupby(estrato(df)):
        n = int(round(len(sub) * frac))
        if n == 0 and len(sub) > 1:
            n = 1
        if n > 0:
            elegidos.extend(rng.choice(sub.index.to_numpy(), size=n, replace=False))
    return pd.Index(elegidos)


def repartos(df, seed):
    """Genera (experimento, grupo_retenido, idx_entrenamiento, idx_evaluacion)."""
    rng = np.random.default_rng(seed)

    # E1: anomalías conocidas
    ev = muestra_estratificada(df, FRACCION_EVAL, rng)
    yield "anomalias_conocidas", "todos", df.index.difference(ev), ev

    # E2: anomalías no vistas, retirando las de un grupo cada vez
    for g in sorted(df["group"].astype(str).unique()):
        del_grupo = df["group"].astype(str) == g
        anom_g = df.index[del_grupo & (df["y"] == 1)]
        norm_g = df[del_grupo & (df["y"] == 0)]
        if len(anom_g) == 0 or len(norm_g) < 5:
            continue
        norm_ev = muestra_estratificada(norm_g, FRACCION_EVAL, rng)
        ev = anom_g.union(norm_ev)
        yield "anomalias_no_vistas", g, df.index.difference(ev), ev


# ---------------------------------------------------------------- principal
def cargar(nombre, fichero, maquinas):
    ruta = DATA / fichero
    if not ruta.exists():
        print(f"  {nombre}: no existe {ruta.name}, se omite.")
        return None
    df = pd.read_csv(ruta)
    if maquinas:
        df = df[df["machine_type"].isin(maquinas)]
    if df.empty:
        print(f"  {nombre}: no hay filas de {maquinas}, se omite.")
        return None
    if "domain" not in df.columns:
        df["domain"] = "sin_dominio"
    df["domain"] = df["domain"].fillna("sin_dominio")
    if "group" not in df.columns:
        df["group"] = "todo"
    df["y"] = df["y"].astype(int)
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machines", nargs="*", default=["valve"],
                    help="Máquinas a analizar (por defecto: valve)")
    ap.add_argument("--seeds", type=int, default=5,
                    help="Número de repeticiones con semillas distintas (por defecto 5)")
    args = ap.parse_args()

    filas = []
    for nombre, fichero in FICHEROS.items():
        df_todo = cargar(nombre, fichero, args.machines)
        if df_todo is None:
            continue
        for maquina, df in df_todo.groupby("machine_type"):
            df = df.reset_index(drop=True)
            variables = [c for c in df.columns if c not in METADATOS
                         and pd.api.types.is_numeric_dtype(df[c])]
            X = df[variables].to_numpy(dtype=float)
            y = df["y"].to_numpy()
            dom = df["domain"].astype(str).to_numpy()
            print(f"\n{nombre} · {maquina}: {len(df)} filas, {y.sum()} anómalas, "
                  f"{len(variables)} variables")

            for seed in range(args.seeds):
                for exp, grupo, i_tr, i_ev in repartos(df, seed):
                    i_tr, i_ev = i_tr.to_numpy(), i_ev.to_numpy()
                    normales_tr = i_tr[y[i_tr] == 0]
                    familias = [("supervisado", modelos_supervisados(seed), i_tr),
                                ("una_clase", modelos_una_clase(seed), normales_tr)]
                    for tipo, modelos, idx_fit in familias:
                        for nombre_modelo, modelo in modelos.items():
                            if tipo == "supervisado":
                                modelo.fit(X[idx_fit], y[idx_fit])
                            else:
                                modelo.fit(X[idx_fit])
                            s = puntuar(modelo, tipo, X[i_ev])
                            fila = {
                                "dataset": nombre, "maquina": maquina,
                                "experimento": exp, "grupo_retenido": grupo,
                                "tipo": tipo, "modelo": nombre_modelo, "semilla": seed,
                                "n_entrenamiento": len(idx_fit),
                                "n_anomalas_entrenamiento": int(y[idx_fit].sum()),
                            }
                            fila.update(metricas(y[i_ev], s, dom[i_ev]))
                            filas.append(fila)
                print(f"  semilla {seed + 1}/{args.seeds} terminada")

    if not filas:
        sys.exit("No se ha encontrado ningún CSV de características en data/.")

    res = pd.DataFrame(filas)
    res.to_csv(DATA / "supervisado_vs_anomalias.csv", index=False, float_format="%.4f")

    cols = ["auroc", "auprc", "prevalencia", "auroc_source", "auroc_target"]
    resumen = (res.groupby(["dataset", "maquina", "experimento", "tipo", "modelo"])[cols]
                  .mean().reset_index())
    resumen["auroc_std"] = (res.groupby(["dataset", "maquina", "experimento", "tipo",
                                         "modelo"])["auroc"].std().to_numpy())
    resumen.to_csv(DATA / "supervisado_vs_anomalias_resumen.csv", index=False,
                   float_format="%.4f")

    pd.set_option("display.width", 160)
    print("\nResumen (AUROC medio en evaluación):")
    print(resumen.pivot_table(index=["dataset", "maquina", "tipo", "modelo"],
                              columns="experimento", values="auroc").round(3))
    print(f"\nGuardado en {DATA / 'supervisado_vs_anomalias.csv'} y _resumen.csv")


if __name__ == "__main__":
    main()
