"""
Comparar máquinas (MIMII, MIMII-DUE, MIMII-DG) · Fase 1

Página para elegir con qué máquina trabajar. Solo usa los CSV que ya existen en data/:
    mimii_by_group.csv   (inventario de MIMII)
    dcase_by_group.csv   (inventario de MIMII-DUE y MIMII-DG, generado con scripts/analyze_dcase.py)
No lee audio. Las estadísticas del sonido (fase 2) se añadirán cuando exista su CSV.
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="OHIKO | Comparar máquinas", page_icon="🧪", layout="wide")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

NOMBRES = {"fan": "Ventilador (fan)", "pump": "Bomba (pump)", "slider": "Raíl (slider)",
           "valve": "Válvula (valve)", "gearbox": "Engranajes (gearbox)", "bearing": "Rodamiento (bearing)"}
ORDEN_DS = ["MIMII", "MIMII-DUE", "MIMII-DG"]

# Reparto esperado por sección según la documentación de los retos DCASE
ESPERADO = {
    "MIMII-DUE": {("source", "train", "normal"): 1000, ("target", "train", "normal"): 3,
                  ("source", "test", "normal"): 100, ("source", "test", "anomaly"): 100,
                  ("target", "test", "normal"): 100, ("target", "test", "anomaly"): 100},
    "MIMII-DG": {("source", "train", "normal"): 990, ("target", "train", "normal"): 10,
                 ("source", "test", "normal"): 50, ("source", "test", "anomaly"): 50,
                 ("target", "test", "normal"): 50, ("target", "test", "anomaly"): 50},
}


def firma():
    """Fechas de modificación de los CSV: si cambian, la caché se renueva sola."""
    return tuple((n, (DATA / n).stat().st_mtime if (DATA / n).exists() else None)
                 for n in ("mimii_by_group.csv", "dcase_by_group.csv"))


@st.cache_data
def cargar(firma_csv):
    mimii = pd.read_csv(DATA / "mimii_by_group.csv") if (DATA / "mimii_by_group.csv").exists() else None
    dcase = (pd.read_csv(DATA / "dcase_by_group.csv", dtype={"section": str})
             if (DATA / "dcase_by_group.csv").exists() else None)
    return mimii, dcase


def desviaciones(dcase):
    """Secciones cuyo recuento no coincide con la documentación."""
    filas = []
    for ds, esperado in ESPERADO.items():
        sub = dcase[dcase["dataset"] == ds]
        for (maq, sec), g in sub.groupby(["machine_type", "section"]):
            real = g.groupby(["domain", "split", "label"])["n_files"].sum().to_dict()
            for clave, n_esp in esperado.items():
                n_real = int(real.get(clave, 0))
                if n_real != n_esp:
                    filas.append({"dataset": ds, "machine_type": maq, "section": sec,
                                  "dominio": clave[0], "partición": clave[1], "etiqueta": clave[2],
                                  "esperado": n_esp, "real": n_real, "diferencia": n_real - n_esp})
    return pd.DataFrame(filas, columns=["dataset", "machine_type", "section", "dominio", "partición",
                                        "etiqueta", "esperado", "real", "diferencia"])


st.title("Comparar máquinas · MIMII, MIMII-DUE y MIMII-DG")
st.caption("Fase 1: recuentos a partir de los inventarios ya generados. No se lee audio. "
           "La fase 2 añadirá estadísticas del sonido para ver qué máquinas serían triviales.")

with st.expander("¿Por qué comparar por máquina?"):
    st.markdown(
        "- Cada tipo de máquina es un problema distinto (una válvula sucia no suena como un ventilador desequilibrado).\n"
        "- Tomando **una máquina de un dataset**, el tamaño cae de forma natural en el rango que necesita QML, sin submuestrear.\n"
        "- **MIMII:** se cuenta un único nivel de ruido, porque los tres niveles son las mismas grabaciones con distinta mezcla, "
        "y un único micrófono. Dentro de cada máquina hay 4 IDs (modelos distintos).\n"
        "- **MIMII-DUE y MIMII-DG:** se cuentan train y test oficiales juntos. Dentro de cada máquina hay 3 secciones y "
        "dos dominios (source y target). El train oficial solo tiene normales, así que para el test habrá que rehacer la partición.")

mimii, dcase = cargar(firma())
if mimii is None and dcase is None:
    st.info("Faltan data/mimii_by_group.csv y data/dcase_by_group.csv.")
    st.stop()

# ----------------------------------------------------------------- controles
c1, c2, c3 = st.columns(3)
snrs = sorted(mimii["snr_db"].unique().tolist()) if mimii is not None else [0]
snr = c1.selectbox("Nivel de ruido de MIMII (dB)", snrs, index=snrs.index(0) if 0 in snrs else 0,
                   help="6 dB: la máquina se oye claramente; -6 dB: el ruido es más fuerte que la máquina.")
rango = c2.slider("Rango de filas para QML", 1000, 10000, (3000, 7000), step=500)
min_anom = c3.number_input("Mínimo de anómalas por dataset", min_value=0, value=300, step=50,
                           help="Con el reparto 70/15/15, validación y test reciben un 15 % cada uno.")

# ----------------------------------------------------------------- tabla por máquina y dataset
partes = []
if mimii is not None:
    m = mimii[mimii["snr_db"] == snr]
    g = m.groupby("machine_type").agg(normales=("normal", "sum"), anomalas=("abnormal", "sum"),
                                      subgrupos=("machine_id", "nunique")).reset_index()
    g["dataset"] = "MIMII"
    g["tipo_subgrupo"] = "IDs"
    partes.append(g)
if dcase is not None:
    lab = dcase[dcase["label"].isin(["normal", "anomaly"])]
    g = lab.pivot_table(index=["dataset", "machine_type"], columns="label", values="n_files",
                        aggfunc="sum", fill_value=0).reset_index()
    g = g.rename(columns={"normal": "normales", "anomaly": "anomalas"})
    g["subgrupos"] = lab.groupby(["dataset", "machine_type"])["section"].nunique().values
    g["tipo_subgrupo"] = "secciones"
    partes.append(g[["dataset", "machine_type", "normales", "anomalas", "subgrupos", "tipo_subgrupo"]])

comp = pd.concat(partes, ignore_index=True)
comp["filas"] = comp["normales"] + comp["anomalas"]
comp["pct_anomalas"] = (100 * comp["anomalas"] / comp["filas"]).round(1)
comp["en_rango"] = comp["filas"].between(*rango)
comp["anom_suficientes"] = comp["anomalas"] >= min_anom
comp["anom_por_val_test"] = (0.15 * comp["anomalas"]).round().astype(int)
comp["dataset"] = pd.Categorical(comp["dataset"], ORDEN_DS, ordered=True)
comp = comp.sort_values(["machine_type", "dataset"])

desv = desviaciones(dcase) if dcase is not None else pd.DataFrame()
con_incidencia = set(zip(desv["dataset"], desv["machine_type"])) if len(desv) else set()
comp["incidencias"] = [((d, mq) in con_incidencia) for d, mq in zip(comp["dataset"].astype(str), comp["machine_type"])]

presencia = comp.groupby("machine_type")["dataset"].nunique()
en_los_tres = presencia[presencia == len(ORDEN_DS)].index.tolist()

k1, k2, k3 = st.columns(3)
k1.metric("Máquinas distintas", comp["machine_type"].nunique())
k2.metric("Combinaciones máquina × dataset en rango", f"{int(comp['en_rango'].sum())} / {len(comp)}")
k3.metric("Máquinas presentes en los tres datasets", len(en_los_tres))
if en_los_tres:
    st.info("Presentes en los tres datasets (permiten comparar MIMII → DUE → DG con la misma máquina): "
            + ", ".join(NOMBRES.get(x, x) for x in en_los_tres))

st.subheader("Tamaño por máquina y dataset")
base = alt.Chart(comp.assign(maquina=comp["machine_type"].map(NOMBRES), dataset=comp["dataset"].astype(str)))
barras = base.mark_bar().encode(
    x=alt.X("maquina:N", title="Máquina"),
    xOffset=alt.XOffset("dataset:N", sort=ORDEN_DS),
    y=alt.Y("filas:Q", title="Grabaciones (filas)"),
    color=alt.Color("dataset:N", sort=ORDEN_DS, title="Dataset"),
    tooltip=["dataset", "maquina", "filas", "normales", "anomalas", "pct_anomalas"])
banda = alt.Chart(pd.DataFrame({"y": [rango[0]], "y2": [rango[1]]})).mark_rect(opacity=0.12).encode(y="y:Q", y2="y2:Q")
st.altair_chart(banda + barras, use_container_width=True)
st.caption("La banda sombreada es el rango de filas elegido para QML.")

st.subheader("Anómalas en números absolutos")
anom = base.mark_bar().encode(
    x=alt.X("maquina:N", title="Máquina"),
    xOffset=alt.XOffset("dataset:N", sort=ORDEN_DS),
    y=alt.Y("anomalas:Q", title="Grabaciones anómalas"),
    color=alt.Color("dataset:N", sort=ORDEN_DS, title="Dataset"),
    tooltip=["dataset", "maquina", "anomalas", "anom_por_val_test"])
umbral = alt.Chart(pd.DataFrame({"y": [min_anom]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
st.altair_chart(anom + umbral, use_container_width=True)
st.caption("La línea discontinua es el mínimo de anómalas elegido. Lo que limita la estabilidad de las métricas "
           "son las anómalas que caen en validación y en test (columna «Anómalas en val/test»).")

st.subheader("Tabla comparativa")
tabla = comp.assign(maquina=comp["machine_type"].map(NOMBRES), en_los_tres=comp["machine_type"].isin(en_los_tres))
st.dataframe(
    tabla[["maquina", "dataset", "filas", "normales", "anomalas", "pct_anomalas", "anom_por_val_test",
           "subgrupos", "tipo_subgrupo", "en_rango", "anom_suficientes", "en_los_tres", "incidencias"]],
    hide_index=True, use_container_width=True,
    column_config={
        "maquina": "Máquina", "dataset": "Dataset", "filas": "Filas", "normales": "Normales",
        "anomalas": "Anómalas", "pct_anomalas": st.column_config.NumberColumn("% anómalas", format="%.1f %%"),
        "anom_por_val_test": "Anómalas en val/test (≈15 %)", "subgrupos": "Subgrupos",
        "tipo_subgrupo": "Tipo de subgrupo", "en_rango": "En rango", "anom_suficientes": "Anómalas suficientes",
        "en_los_tres": "En los tres datasets", "incidencias": "Recuentos distintos a la documentación"})

# ----------------------------------------------------------------- criterios
st.subheader("Criterios de selección")
st.caption("Fijar el criterio antes de pasar el test evita elegir la máquina según sus resultados.")
crit = comp.groupby("machine_type").agg(
    en_los_tres=("dataset", lambda s: s.nunique() == len(ORDEN_DS)),
    siempre_en_rango=("en_rango", "all"),
    anomalas_minimas=("anomalas", "min"),
    anom_suficientes=("anom_suficientes", "all"),
    sin_incidencias=("incidencias", lambda s: not s.any())).reset_index()
crit["no_trivial"] = "Pendiente (fase 2)"
crit["cumple_todo"] = crit[["en_los_tres", "siempre_en_rango", "anom_suficientes", "sin_incidencias"]].all(axis=1)
crit = crit.sort_values(["cumple_todo", "anomalas_minimas"], ascending=False)
st.dataframe(crit.assign(machine_type=crit["machine_type"].map(NOMBRES)), hide_index=True, use_container_width=True,
             column_config={"machine_type": "Máquina", "en_los_tres": "En los tres datasets",
                            "siempre_en_rango": "En rango en todos", "anomalas_minimas": "Mínimo de anómalas",
                            "anom_suficientes": "Anómalas suficientes en todos", "sin_incidencias": "Sin incidencias",
                            "no_trivial": "No trivial", "cumple_todo": "Cumple los criterios de la fase 1"})

# ----------------------------------------------------------------- detalle de una máquina
st.subheader("Detalle de una máquina")
maquinas = sorted(comp["machine_type"].unique().tolist())
elegida = st.selectbox("Máquina", maquinas, format_func=lambda x: NOMBRES.get(x, x),
                       index=maquinas.index("valve") if "valve" in maquinas else 0)
d1, d2 = st.columns(2)
with d1:
    st.markdown(f"**MIMII · {snr} dB · por ID**")
    if mimii is not None and elegida in set(mimii["machine_type"]):
        sub = mimii[(mimii["snr_db"] == snr) & (mimii["machine_type"] == elegida)]
        st.dataframe(sub[["machine_id", "wav_total", "normal", "abnormal", "pct_abnormal"]],
                     hide_index=True, use_container_width=True,
                     column_config={"machine_id": "ID", "wav_total": "Total", "normal": "Normales",
                                    "abnormal": "Anómalas", "pct_abnormal": "% anómalas"})
    else:
        st.caption("Esta máquina no está en MIMII.")
with d2:
    if dcase is not None:
        for ds in ["MIMII-DUE", "MIMII-DG"]:
            sub = dcase[(dcase["dataset"] == ds) & (dcase["machine_type"] == elegida)]
            st.markdown(f"**{ds} · por sección, dominio y partición**")
            if sub.empty:
                st.caption(f"Esta máquina no está en {ds}.")
                continue
            piv = sub.pivot_table(index=["section", "domain"], columns=["split", "label"], values="n_files",
                                  aggfunc="sum", fill_value=0)
            piv.columns = [f"{a} · {b}" for a, b in piv.columns]
            st.dataframe(piv.reset_index(), hide_index=True, use_container_width=True)

inc = desv[desv["machine_type"] == elegida] if len(desv) else desv
if len(inc):
    st.warning("Secciones con recuentos distintos a los de la documentación:")
    st.dataframe(inc, hide_index=True, use_container_width=True)
elif dcase is not None:
    st.success("Los recuentos de esta máquina en MIMII-DUE y MIMII-DG coinciden con la documentación.")

st.divider()
st.caption("Fase 2 (pendiente): estadísticas del sonido por grabación (energía, centroide espectral, energía por bandas...) "
           "y su separabilidad entre normales y anómalas, para descartar máquinas triviales.")
