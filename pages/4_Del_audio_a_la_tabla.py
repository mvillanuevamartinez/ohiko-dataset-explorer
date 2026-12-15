"""Página 4 · Del audio a la tabla: cómo se convierte cada grabación en una fila."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Del audio a la tabla", layout="wide")

DATA = Path(__file__).resolve().parent.parent / "data"
FICHEROS = {
    "MIMII": "audio_features_mimii.csv",
    "MIMII-DUE": "audio_features_mimii_due.csv",
    "MIMII-DG": "audio_features_mimii_dg.csv",
}
METADATOS = ["dataset", "machine_type", "group", "domain", "split", "label", "snr_db", "y",
             "sample_rate_hz", "duracion_s", "archivo"]
COLOR_CLASE = alt.Scale(domain=["Normal", "Anómala"], range=["#4C78A8", "#E45756"])

FAMILIAS = {
    "Tiempo": ["rms", "rms_db", "pico", "factor_cresta", "asimetria", "curtosis",
               "cruces_por_cero", "rms_tramas_cv", "rms_tramas_max_media"],
    "Frecuencia": ["centroide_hz", "ancho_banda_hz", "rolloff85_hz", "planitud",
                   "entropia_espectral", "frecuencia_dominante_hz", "flujo_espectral"],
    "Bandas": [f"banda_{i:02d}_db" for i in range(16)],
    "MFCC": [f"mfcc_{i:02d}_{s}" for i in range(13) for s in ("media", "std")],
}


def familia(col):
    for fam, cols in FAMILIAS.items():
        if col in cols:
            return fam
    return "Otra"


# --------------------------------------------------------------------------- carga
def firma():
    return tuple((n, (DATA / n).stat().st_mtime if (DATA / n).exists() else None)
                 for n in FICHEROS.values())


@st.cache_data
def cargar(firma_csv):
    datos = {}
    for ds, nombre in FICHEROS.items():
        ruta = DATA / nombre
        if ruta.exists():
            datos[ds] = pd.read_csv(ruta)
    return datos


def columnas_caracteristicas(df):
    return [c for c in df.columns
            if c not in METADATOS and pd.api.types.is_numeric_dtype(df[c])]


def auc_univariante(x, y):
    """AUC de una sola variable, orientada para que sea >= 0,5 (0,5 = no separa)."""
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(x).rank().to_numpy()  # rangos medios en empates, sin scipy
    auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return max(auc, 1 - auc)


@st.cache_data
def tabla_auc(firma_csv, ds, maquina, snr, alcance):
    df = cargar(firma_csv)[ds]
    df = df[df["machine_type"] == maquina]
    if snr is not None:
        df = df[df["snr_db"] == snr]
    if alcance == "test" and "split" in df.columns:
        df = df[df["split"].astype(str).str.lower() == "test"]
    y = df["y"].to_numpy()
    filas = [(c, auc_univariante(df[c].to_numpy(dtype=float), y))
             for c in columnas_caracteristicas(df)]
    t = pd.DataFrame(filas, columns=["Característica", "AUC"]).dropna()
    t["Familia"] = t["Característica"].map(familia)
    return t.sort_values("AUC", ascending=False), len(df), int(y.sum())


datos = cargar(firma())

# --------------------------------------------------------------------------- cabecera
st.title("Del audio a la tabla")
st.caption("Cómo se convierte cada grabación en una fila de variables numéricas, qué "
           "características se calculan y por qué.")

st.header("Resumen")
st.markdown("""
- Los conjuntos MIMII contienen grabaciones de sonido, no tablas. Tanto el test diagnóstico como
  los modelos posteriores, clásicos y cuánticos, necesitan una tabla: una fila por ejemplo,
  variables numéricas y una etiqueta.
- Cada grabación de 10 s se convierte en **una fila con 58 características** calculadas por
  `scripts/extract_audio_features.py`. Son medidas clásicas del análisis de sonido y de
  vibraciones, cada una con un significado físico.
- Esta tabla es la representación de los datos para todo el proyecto: para el test diagnóstico y
  para el modelado posterior.
""")

# --------------------------------------------------------------------------- fila
st.header("Qué es una fila")
st.markdown("""
Cada fila corresponde a una grabación completa de 10 s. Las grabaciones no se dividen en
fragmentos: si se hiciera, dos fragmentos de una misma grabación podrían quedar uno en
entrenamiento y otro en evaluación, y el modelo se evaluaría con un sonido que ya conoce.

Cada fila contiene tres tipos de columnas:
""")
st.dataframe(pd.DataFrame({
    "Tipo": ["Características", "Etiqueta", "Metadatos"],
    "Columnas": ["Las 58 que calcula extract_audio_features.py",
                 "y: 0 = normal, 1 = anómala",
                 "Fichero, máquina, ID o sección, dominio, partición oficial, nivel de ruido"],
    "¿Entra en el modelo?": [
        "Sí",
        "Es lo que se predice",
        "No. Se conservan para repartir y analizar los datos. Si se incluyeran como variables, "
        "el modelo podría usarlas para deducir la etiqueta (página «Preparar los datos para el "
        "test»)."],
}), hide_index=True)

if datos:
    ds_ej = st.selectbox("Conjunto de ejemplo", list(datos.keys()), key="ds_ejemplo")
    df_ej = datos[ds_ej]
    caract = columnas_caracteristicas(df_ej)
    muestra = pd.concat([df_ej[df_ej["y"] == 0].head(3), df_ej[df_ej["y"] == 1].head(2)])
    visibles = [c for c in ["archivo", "group", "domain", "split", "label", "y"]
                if c in muestra.columns] + caract[:6]
    st.dataframe(muestra[visibles], hide_index=True)
    st.caption(f"Cinco filas reales de {FICHEROS[ds_ej]} (se muestran 6 de sus "
               f"{len(caract)} características). El fichero completo tiene {len(df_ej):,} filas."
               .replace(",", "."))
else:
    st.info("Todavía no hay ficheros de características en la carpeta data.")

# --------------------------------------------------------------------------- cálculo
st.header("Cómo se calcula")
st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EEF3FA", color="#4C78A8",
  fontname="sans-serif", fontsize=11];
  a [label="Fichero WAV\\n(160.000 valores\\npor canal)"];
  b [label="Elegir\\nun canal"];
  c [label="Cortar en tramas\\nde 64 ms"];
  d [label="Pasar cada trama\\na frecuencias (FFT)"];
  e [label="Calcular las\\ncaracterísticas"];
  f [label="Resumir en\\nmedia y desviación"];
  g [label="Una fila\\n(58 números)", fillcolor="#FBE3E3", color="#E45756"];
  a -> b -> c -> d -> e -> f -> g;
}
""")
st.markdown("""
1. **Lectura y elección del canal.** MIMII graba con 8 micrófonos (8 canales); MIMII-DUE y
   MIMII-DG publican solo el primero. Para que los tres conjuntos sean comparables, en MIMII se
   usa también el primer canal (`--channel 0`, ya que Python numera desde 0). El script lee los
   WAV directamente desde los zip, sin descomprimirlos.
2. **Características de la señal completa.** Algunas medidas se calculan sobre los 160.000
   valores de la grabación: intensidad media, valor máximo, presencia de golpes, etc.
3. **División en tramas.** El sonido cambia a lo largo de los 10 s, por lo que la señal se divide
   en fragmentos cortos, llamados tramas, de 1.024 valores (64 ms). Cada trama empieza 512 valores
   (32 ms) después de la anterior, de modo que se solapan a la mitad. Resultan unas 300 tramas por
   grabación.
4. **Paso a frecuencias.** Cualquier sonido puede describirse como una suma de tonos de distintas
   frecuencias, de los graves a los agudos. La transformada rápida de Fourier (FFT) calcula, para
   cada trama, cuánta energía hay en cada frecuencia. Ese resultado es el **espectro**, y la
   sucesión de espectros a lo largo del tiempo es el **espectrograma**.
5. **Resumen por grabación.** Lo calculado en cada trama se reduce a unos pocos números por
   grabación, de forma distinta según la familia:
   - **Tiempo** (`rms`, `pico`, `curtosis`…): se calculan directamente sobre la señal completa.
   - **Intensidad por trama:** se resume en cuánto varía de una trama a otra (`rms_tramas_cv`) y
     en la trama más fuerte respecto a la media (`rms_tramas_max_media`).
   - **Frecuencia y bandas:** un valor por grabación, obtenido a partir de todas sus tramas.
   - **MFCC:** se guardan dos números por coeficiente: la media, que describe el sonido en
     conjunto, y la desviación típica, que indica cuánto varía a lo largo de los 10 s.

La página «Estadísticas del sonido» muestra ejemplos de ondas y espectros de grabaciones normales
y anómalas.
""")

# --------------------------------------------------------------------------- familias
st.header("Qué características se calculan y por qué")
st.markdown("""
Las 58 características se agrupan en cuatro familias. Cada familia describe un aspecto distinto
del sonido, de modo que una avería que no se refleje en una puede hacerlo en otra.
""")
t1, t2, t3, t4 = st.tabs(["Tiempo (9)", "Frecuencia (7)", "Bandas de energía (16)",
                          "Timbre: MFCC (26)"])
with t1:
    st.markdown("Describen la forma de la onda: cuánto suena y cómo son los golpes.")
    st.dataframe(pd.DataFrame({
        "Columna": ["rms, rms_db", "pico", "factor_cresta", "curtosis", "asimetria",
                    "cruces_por_cero", "rms_tramas_cv", "rms_tramas_max_media"],
        "Qué mide": [
            "Intensidad media del sonido (raíz del valor cuadrático medio); rms_db es la misma "
            "medida en decibelios",
            "Valor máximo de la onda",
            "Pico dividido por RMS: cuánto sobresalen los golpes del sonido de fondo",
            "Peso de los valores extremos. Una señal sin golpes da aproximadamente 3; una con "
            "impactos, valores mucho mayores",
            "Si la onda se desplaza más hacia valores positivos o negativos",
            "Número de veces que la onda cruza el cero; aproximación sencilla de lo agudo que es "
            "el sonido",
            "Variación de la intensidad entre tramas (desviación dividida por la media)",
            "Intensidad de la trama más fuerte respecto a la media",
        ],
        "Por qué puede reflejar una avería": [
            "Una válvula con suciedad puede sonar más fuerte o más apagada",
            "Golpes secos",
            "La válvula produce golpes al abrir y cerrar; una avería modifica su forma",
            "Aparición de impactos nuevos",
            "Cambios en la forma de los golpes",
            "Los roces y silbidos añaden componentes agudas",
            "Un sonido regular que se vuelve irregular",
            "Un golpe aislado más fuerte de lo habitual",
        ],
    }), hide_index=True)
with t2:
    st.markdown("Describen de qué frecuencias está compuesto el sonido.")
    st.dataframe(pd.DataFrame({
        "Columna": ["centroide_hz", "ancho_banda_hz", "rolloff85_hz", "planitud",
                    "entropia_espectral", "frecuencia_dominante_hz", "flujo_espectral"],
        "Qué mide": [
            "Centro de gravedad de la energía, entre graves y agudos",
            "Dispersión de la energía alrededor de ese centro",
            "Frecuencia por debajo de la cual se concentra el 85 % de la energía",
            "Si el sonido se parece a un ruido (próximo a 1) o a un tono con picos (próximo a 0)",
            "Grado de desorden del espectro; similar a la planitud",
            "Frecuencia con mayor energía",
            "Cuánto cambia el espectro de una trama a la siguiente",
        ],
        "Por qué puede reflejar una avería": [
            "El sonido se vuelve más agudo o más grave",
            "El rozamiento ensancha el espectro",
            "Aparición de energía aguda nueva",
            "Aparición de un tono nuevo, como una pieza que vibra",
            "Más ruido, o un sonido más limpio de lo habitual",
            "Cambio del tono principal de la máquina",
            "Cambios bruscos, como golpes o atascos",
        ],
    }), hide_index=True)
with t3:
    st.markdown("""
`banda_00_db` a `banda_15_db`. El espectro se divide en 16 tramos de frecuencia, de los graves a
los agudos, y se mide la energía de cada tramo en decibelios. Funciona como un ecualizador: indica
cuánto suena cada zona del espectro. Una avería suele alterar una zona concreta, y estas columnas
permiten localizarla.
""")
with t4:
    st.markdown("""
`mfcc_00` a `mfcc_12`, cada uno con su media (`_media`) y su desviación típica (`_std`).

Los MFCC (coeficientes cepstrales en escala Mel) son 13 números por trama que resumen la forma del
espectro tal como la percibe el oído humano, que distingue mejor las diferencias entre graves que
entre agudos. Para ello, el espectro se agrupa primero en 40 bandas en escala Mel (más estrechas
en los graves y más anchas en los agudos) y después se comprime en 13 coeficientes.

Describen el **timbre**: lo que permite distinguir un violín de una flauta que tocan la misma
nota. Son las características de referencia en reconocimiento de voz y de sonidos, y las que
mejores resultados suelen dar con modelos clásicos. La media describe el timbre general de la
grabación; la desviación típica, cuánto cambia a lo largo de los 10 s.
""")
st.markdown("""
**Metadatos que acompañan a cada fila:** `dataset`, `machine_type`, `group` (ID en MIMII,
sección en MIMII-DUE y MIMII-DG), `domain`, `split`, `label`, `snr_db`, `y`, `sample_rate_hz`,
`duracion_s` y `archivo`. No entran en el modelo.
""")

st.subheader("Por qué características y no la señal completa")
st.markdown("""
- **Tamaño.** Una grabación son 160.000 valores, que no pueden codificarse en unos pocos qubits.
  Las características reducen cada grabación a unas decenas de números.
- **Interpretación.** Cada característica tiene un significado físico, lo que permite explicar
  por qué un modelo separa normales de anómalas.
- **Comparación justa.** Los modelos clásicos y los cuánticos utilizan exactamente las mismas
  columnas.
- **Riesgo.** Si las características no recogen lo que cambia con la avería, el problema
  parecerá más difícil de lo que es (riesgo R1 de la memoria del proyecto). Por eso se combinan
  cuatro familias en lugar de una sola.
""")

# --------------------------------------------------------------------------- trivialidad
st.header("Primera comprobación: ¿separa alguna característica por sí sola?")
st.markdown("""
Si una sola característica separa casi perfectamente las grabaciones normales de las anómalas, el
problema es demasiado sencillo para buscar una ventaja cuántica. Para comprobarlo se calcula el
AUC de cada característica por separado: mide la probabilidad de que una grabación anómala
elegida al azar tenga un valor más extremo que una normal elegida al azar. Un AUC de 0,5 indica
que la característica no separa nada, y un AUC de 1, que separa perfectamente.
""")
if datos:
    c1, c2, c3, c4 = st.columns(4)
    ds = c1.selectbox("Conjunto", list(datos.keys()), key="ds_auc")
    df = datos[ds]
    maquina = c2.selectbox("Máquina", sorted(df["machine_type"].unique()),
                           index=(sorted(df["machine_type"].unique()).index("valve")
                                  if "valve" in set(df["machine_type"]) else 0))
    snr = None
    if ds == "MIMII" and "snr_db" in df.columns:
        niveles = sorted(df.loc[df["machine_type"] == maquina, "snr_db"].dropna().unique())
        if len(niveles) > 1:
            snr = c3.selectbox("Nivel de ruido (dB)", niveles)
        elif niveles:
            snr = niveles[0]
    alcance = "todo"
    if ds != "MIMII":
        alcance = c4.radio("Grabaciones", ["test", "todo"], horizontal=True,
                           format_func={"test": "Solo prueba oficial",
                                        "todo": "Entrenamiento y prueba"}.get)
    t, n, n_anom = tabla_auc(firma(), ds, maquina, snr, alcance)
    if not t.empty:
        k1, k2, k3 = st.columns(3)
        k1.metric("Grabaciones", f"{n:,}".replace(",", "."))
        k2.metric("Anómalas", f"{n_anom:,}".replace(",", "."))
        k3.metric("AUC máximo", f"{t['AUC'].iloc[0]:.2f}".replace(".", ","),
                  help=f"Obtenido con {t['Característica'].iloc[0]}")
        top = t.head(15)
        st.altair_chart(alt.Chart(top).mark_bar().encode(
            x=alt.X("AUC:Q", scale=alt.Scale(domain=[0.5, 1]), title="AUC (0,5 = no separa)"),
            y=alt.Y("Característica:N", sort="-x", title=None),
            color=alt.Color("Familia:N"),
            tooltip=["Característica", "Familia", alt.Tooltip("AUC:Q", format=".3f")],
        ).properties(height=380, title="Las 15 características que más separan"))
        st.caption("Por convención, AUC por debajo de 0,7 indica una separación débil; entre 0,7 "
                   "y 0,8, aceptable; entre 0,8 y 0,9, buena; por encima de 0,9, muy fuerte.")
    if ds != "MIMII":
        st.markdown("""
En MIMII-DUE y MIMII-DG conviene mirar primero la **prueba oficial**, donde source y target
tienen la misma proporción de anómalas. Al incluir también el entrenamiento, el dominio target
queda con muchas más anómalas que el source, y una característica que solo distinga el dominio
puede aparentar que detecta la avería. Un AUC que sube al incluir el entrenamiento es una señal de
ese efecto (página «Preparar los datos para el test»).
""")
st.markdown("""
**Resultado en la válvula** (prueba oficial): el AUC máximo es 0,74 en MIMII-DG y 0,67 en
MIMII-DUE. Ninguna característica resuelve el problema por sí sola, por lo que la válvula no es un
caso trivial.
""")

st.divider()
st.caption("Fuente: data/audio_features_*.csv, generados con scripts/extract_audio_features.py "
           "(tramas de 1.024 muestras con salto de 512, 40 bandas Mel, 13 MFCC).")
