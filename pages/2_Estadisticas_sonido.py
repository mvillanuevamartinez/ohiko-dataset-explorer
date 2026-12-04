"""
Estadísticas del sonido por máquina (fase 2).

Lee data/audio_features_*.csv, generados con scripts/extract_audio_features.py
(una fila por grabación y unas 60 variables del sonido), y muestra:
  - qué máquinas serían triviales: AUC máxima de una sola variable por máquina y dataset;
  - qué variables separan mejor normales y anómalas en una máquina;
  - cómo se reparte cada variable por clase y por ID o sección.
Es un análisis descriptivo sobre todos los datos, sin partición: no es el rendimiento de un modelo.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="OHIKO | Estadísticas del sonido", page_icon="🧪", layout="wide")
DATA = Path(__file__).resolve().parent.parent / "data"

META = ["dataset", "machine_type", "group", "domain", "split", "label", "snr_db", "y",
        "sample_rate_hz", "duracion_s", "archivo"]
NOMBRES = {"fan": "Ventilador (fan)", "pump": "Bomba (pump)", "slider": "Raíl (slider)",
           "valve": "Válvula (valve)", "gearbox": "Engranajes (gearbox)", "bearing": "Rodamiento (bearing)"}
ORDEN_DS = ["MIMII", "MIMII-DUE", "MIMII-DG"]


def familia(v):
    if v.startswith("mfcc"):
        return "MFCC"
    if v.startswith("banda"):
        return "Energía por bandas"
    if v in {"centroide_hz", "ancho_banda_hz", "rolloff85_hz", "planitud", "entropia_espectral",
             "frecuencia_dominante_hz", "flujo_espectral"}:
        return "Espectro"
    return "Forma de onda"


def ficheros():
    """Lista (ruta, fecha de modificación) de los CSV: si cambian, la caché se renueva sola."""
    return tuple((str(f), f.stat().st_mtime) for f in sorted(DATA.glob("audio_features_*.csv"))
                 if "warnings" not in f.name)


@st.cache_data
def cargar(firma):
    tablas = [pd.read_csv(ruta) for ruta, _ in firma]
    return pd.concat(tablas, ignore_index=True) if tablas else None


def auc_orientada(x, y):
    """AUC de una variable sola (por rangos, sin sklearn), orientada: max(AUC, 1 - AUC)."""
    ok = x.notna()
    x, y = x[ok], y[ok]
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = x.rank(method="average")
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return max(auc, 1 - auc)


@st.cache_data
def tabla_auc(df, variables):
    return pd.Series({v: auc_orientada(df[v], df["y"]) for v in variables}).sort_values(ascending=False)


st.title("Estadísticas del sonido por máquina")
st.caption("Fase 2: variables calculadas de cada grabación con scripts/extract_audio_features.py.")
with st.expander("¿Cómo se lee esta página?"):
    st.markdown(
        "- La **AUC de una variable** mide lo bien que esa variable, ella sola, separa normales de anómalas: "
        "0,5 = nada, 1 = perfectamente.\n"
        "- Si en una máquina **alguna variable sola llega cerca de 1**, el problema es trivial para los modelos clásicos y "
        "no deja margen para QML (como pasó con 5 de las 7 ventanas del CSE-CIC-IDS2018).\n"
        "- Si **todas quedan cerca de 0,5**, la máquina es difícil con una variable, pero varias juntas pueden separarla: "
        "eso lo dirá el test diagnóstico.\n"
        "- Se calcula con todos los datos, sin partición train/test. Es descriptivo, no el resultado de un modelo.")

df = cargar(ficheros())
if df is None:
    st.info("Todavía no hay resultados. Ejecuta scripts/extract_audio_features.py en tu equipo y sube los "
            "data/audio_features_*.csv generados.")
    st.stop()

variables = [c for c in df.columns if c not in META]
df["snr_db"] = df["snr_db"].astype("Int64")

# ----------------------------------------------------------------- resumen de todas las máquinas
st.subheader("¿Qué máquinas serían triviales?")
umbral = st.slider("AUC a partir de la cual consideramos que una variable sola resuelve el problema", 0.80, 1.00, 0.95, 0.01)
claves = ["dataset", "machine_type", "snr_db"]
res = []
for clave, g in df.groupby(claves, dropna=False):
    a = tabla_auc(g, variables)
    res.append(dict(zip(claves, clave), filas=len(g), pct_anomalas=round(100 * g["y"].mean(), 1),
                    auc_max=round(a.iloc[0], 3), mejor_variable=a.index[0],
                    variables_sobre_umbral=int((a >= umbral).sum())))
res = pd.DataFrame(res)
res["etiqueta"] = res["dataset"] + np.where(res["snr_db"].notna(), " · " + res["snr_db"].astype(str) + " dB", "")
res["maquina"] = res["machine_type"].map(NOMBRES).fillna(res["machine_type"])
res["trivial"] = res["auc_max"] >= umbral

mapa = alt.Chart(res).mark_rect().encode(
    x=alt.X("etiqueta:N", title="Dataset"), y=alt.Y("maquina:N", title="Máquina"),
    color=alt.Color("auc_max:Q", title="AUC máxima", scale=alt.Scale(domain=[0.5, 1], scheme="orangered")),
    tooltip=["dataset", "maquina", "snr_db", "filas", "pct_anomalas", "auc_max", "mejor_variable", "variables_sobre_umbral"])
texto = alt.Chart(res).mark_text(fontSize=13).encode(
    x="etiqueta:N", y="maquina:N", text=alt.Text("auc_max:Q", format=".2f"),
    color=alt.condition(alt.datum.auc_max > 0.85, alt.value("white"), alt.value("black")))
st.altair_chart(mapa + texto, use_container_width=True)
st.caption("Cada celda es la AUC de la mejor variable sola en esa máquina y dataset. Cuanto más oscura, más fácil.")
st.dataframe(res[["maquina", "dataset", "snr_db", "filas", "pct_anomalas", "auc_max", "mejor_variable",
                  "variables_sobre_umbral", "trivial"]],
             hide_index=True, use_container_width=True,
             column_config={"maquina": "Máquina", "dataset": "Dataset", "snr_db": "Ruido (dB)", "filas": "Filas",
                            "pct_anomalas": "% anómalas", "auc_max": "AUC máxima", "mejor_variable": "Mejor variable",
                            "variables_sobre_umbral": "Variables ≥ umbral", "trivial": "Trivial"})

# ----------------------------------------------------------------- detalle de una máquina
st.subheader("Detalle de una máquina")
c1, c2, c3, c4 = st.columns(4)
ds_opts = [d for d in ORDEN_DS if d in set(df["dataset"])] + sorted(set(df["dataset"]) - set(ORDEN_DS))
ds = c1.selectbox("Dataset", ds_opts)
sub = df[df["dataset"] == ds]
maqs = sorted(sub["machine_type"].unique())
maq = c2.selectbox("Máquina", maqs, format_func=lambda m: NOMBRES.get(m, m),
                   index=maqs.index("valve") if "valve" in maqs else 0)
sub = sub[sub["machine_type"] == maq]
if sub["snr_db"].notna().any():
    snrs = sorted(sub["snr_db"].dropna().unique().tolist())
    snr = c3.selectbox("Ruido (dB)", snrs)
    sub = sub[sub["snr_db"] == snr]
if sub["domain"].isin(["source", "target"]).any():
    dom = c4.selectbox("Dominio", ["todos", "source", "target"])
    if dom != "todos":
        sub = sub[sub["domain"] == dom]

k1, k2, k3 = st.columns(3)
k1.metric("Grabaciones", f"{len(sub):,}")
k2.metric("Anómalas", f"{int(sub['y'].sum()):,}")
k3.metric("% anómalas", f"{100 * sub['y'].mean():.1f} %")

aucs = tabla_auc(sub, variables).rename("auc").reset_index().rename(columns={"index": "variable"})
aucs["familia"] = aucs["variable"].map(familia)
top = aucs.head(20)
barras = alt.Chart(top).mark_bar().encode(
    x=alt.X("auc:Q", title="AUC de la variable sola", scale=alt.Scale(domain=[0.5, 1])),
    y=alt.Y("variable:N", sort="-x", title=None), color=alt.Color("familia:N", title="Tipo de variable"),
    tooltip=["variable", "familia", alt.Tooltip("auc:Q", format=".3f")])
regla = alt.Chart(pd.DataFrame({"x": [umbral]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
st.altair_chart(barras + regla, use_container_width=True)
st.caption("Las 20 variables que mejor separan normales y anómalas en esta selección. La línea discontinua es el umbral.")

variable = st.selectbox("Ver cómo se reparte una variable", aucs["variable"].tolist())
d1, d2 = st.columns(2)
plot = sub.assign(clase=sub["label"].map({"normal": "Normal", "anomaly": "Anómala"}))
with d1:
    st.markdown("**Por clase**")
    st.altair_chart(alt.Chart(plot).mark_boxplot(extent="min-max").encode(
        x=alt.X("clase:N", title=None), y=alt.Y(f"{variable}:Q", title=variable),
        color=alt.Color("clase:N", legend=None)), use_container_width=True)
with d2:
    st.markdown("**Por ID o sección**")
    st.altair_chart(alt.Chart(plot).mark_boxplot(extent="min-max").encode(
        x=alt.X("group:N", title=None), xOffset="clase:N", y=alt.Y(f"{variable}:Q", title=variable),
        color=alt.Color("clase:N", title="Clase")), use_container_width=True)
st.caption("Si la separación cambia mucho entre IDs o secciones, la máquina mezcla subproblemas distintos.")

with st.expander("AUC de todas las variables"):
    st.dataframe(aucs, hide_index=True, use_container_width=True)
st.download_button("Descargar variables de esta selección", sub.to_csv(index=False).encode("utf-8-sig"),
                   file_name=f"audio_features_{ds}_{maq}.csv", mime="text/csv")
