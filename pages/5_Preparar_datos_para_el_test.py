"""Página 5 · Preparar los datos para el test: problemas de cada conjunto y opciones."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Preparar los datos para el test", layout="wide")

DATA = Path(__file__).resolve().parent.parent / "data"
COLOR_CLASE = alt.Scale(domain=["Normal", "Anómala"], range=["#4C78A8", "#E45756"])
MAX_FILAS = 7000


# --------------------------------------------------------------------------- carga
def firma():
    nombres = ("mimii_by_group.csv", "dcase_by_group.csv",
               "audio_features_mimii_due.csv", "audio_features_mimii_dg.csv")
    return tuple((n, (DATA / n).stat().st_mtime if (DATA / n).exists() else None)
                 for n in nombres)


def _col(df, candidatos):
    for c in candidatos:
        if c in df.columns:
            return c
    return None


def _norm_dataset(v):
    v = str(v).upper().replace("_", "-")
    if "DUE" in v:
        return "MIMII-DUE"
    if "DG" in v:
        return "MIMII-DG"
    return v


def _norm_seccion(v):
    s = "".join(ch for ch in str(v) if ch.isdigit())
    return s.zfill(2) if s else str(v)


def _dcase_desde_recuento(raw):
    c = {
        "dataset": _col(raw, ["dataset"]),
        "machine_type": _col(raw, ["machine_type", "machine", "maquina"]),
        "section": _col(raw, ["section", "seccion", "group"]),
        "domain": _col(raw, ["domain", "dominio"]),
        "split": _col(raw, ["split", "particion", "partition"]),
    }
    if None in c.values():
        return None
    etiqueta = _col(raw, ["label", "etiqueta", "clase"])
    if etiqueta:
        n = _col(raw, ["n", "count", "n_wav", "wav_total", "n_files", "files", "total"])
        if n is None:
            return None
        df = raw.rename(columns={**{v: k for k, v in c.items()}, etiqueta: "label", n: "n"})
    else:
        normal = _col(raw, ["normal", "n_normal"])
        anom = _col(raw, ["anomaly", "abnormal", "anomalous", "n_anomaly"])
        if normal is None or anom is None:
            return None
        base = raw.rename(columns={v: k for k, v in c.items()})
        df = base.melt(id_vars=list(c.keys()), value_vars=[normal, anom],
                       var_name="label", value_name="n")
        df["label"] = df["label"].map({normal: "normal", anom: "anomaly"})
    df = df[["dataset", "machine_type", "section", "domain", "split", "label", "n"]].copy()
    df["label"] = df["label"].astype(str).str.lower().replace({"abnormal": "anomaly"})
    return df


def _dcase_desde_caracteristicas():
    trozos = []
    for nombre in ("audio_features_mimii_due.csv", "audio_features_mimii_dg.csv"):
        ruta = DATA / nombre
        if ruta.exists():
            f = pd.read_csv(ruta, usecols=["dataset", "machine_type", "group", "domain",
                                           "split", "label"])
            trozos.append(f.rename(columns={"group": "section"}))
    if not trozos:
        return None
    f = pd.concat(trozos)
    f["label"] = f["label"].astype(str).str.lower().replace({"abnormal": "anomaly"})
    return (f.groupby(["dataset", "machine_type", "section", "domain", "split", "label"])
             .size().rename("n").reset_index())


@st.cache_data
def cargar(firma_csv):
    mimii = None
    if (DATA / "mimii_by_group.csv").exists():
        mimii = pd.read_csv(DATA / "mimii_by_group.csv")
    dcase, origen = None, None
    if (DATA / "dcase_by_group.csv").exists():
        dcase = _dcase_desde_recuento(pd.read_csv(DATA / "dcase_by_group.csv"))
        origen = "dcase_by_group.csv"
    if dcase is None:
        dcase = _dcase_desde_caracteristicas()
        origen = "audio_features_mimii_due/dg.csv"
    if dcase is not None:
        dcase["dataset"] = dcase["dataset"].map(_norm_dataset)
        dcase["section"] = dcase["section"].map(_norm_seccion)
        dcase["domain"] = dcase["domain"].astype(str).str.lower()
        dcase["split"] = dcase["split"].astype(str).str.lower()
        dcase["n"] = pd.to_numeric(dcase["n"], errors="coerce").fillna(0).astype(int)
    return mimii, dcase, origen


mimii, dcase, origen_dcase = cargar(firma())


def fmt(n):
    return f"{int(round(n)):,}".replace(",", ".")


def pct(x):
    return f"{x:.1f} %".replace(".", ",")


def auc_solo_dominio(d):
    """AUC de una regla que solo mira el dominio (target = anómala). 0,5 = el dominio no da pistas."""
    an = d[d["label"] == "anomaly"]
    no = d[d["label"] == "normal"]
    if an["n"].sum() == 0 or no["n"].sum() == 0:
        return float("nan")
    pa = an.loc[an["domain"] == "target", "n"].sum() / an["n"].sum()
    pn = no.loc[no["domain"] == "target", "n"].sum() / no["n"].sum()
    auc = pa * (1 - pn) + 0.5 * (pa * pn + (1 - pa) * (1 - pn))
    return max(auc, 1 - auc)


OPCIONES = {
    "A1": ("Solo la prueba oficial", lambda d: d[d["split"] == "test"]),
    "A2": ("Todo junto", lambda d: d),
    "A3": ("Todo junto, solo source", lambda d: d[d["domain"] == "source"]),
    "A4": ("Todo junto, solo target", lambda d: d[d["domain"] == "target"]),
}

# --------------------------------------------------------------------------- cabecera
st.title("Preparar los datos para el test")
st.caption("Qué necesita el test diagnóstico, qué datos dan problemas, por qué, y qué opciones "
           "hay para resolverlos.")

st.header("Resumen")
st.markdown(f"""
- **MIMII** puede pasarse al test casi tal cual: una máquina, un nivel de ruido y un canal dan
  unas 4.000 filas.
- **MIMII-DUE y MIMII-DG** vienen preparados para otro tipo de modelo: su entrenamiento oficial
  no contiene anomalías, y los dominios source y target tienen proporciones muy distintas.
- Para usarlos en el test hay que rehacer la partición. Si se juntan entrenamiento y prueba, el
  dominio target queda con casi la mitad de grabaciones anómalas y el source con menos del 10 %,
  de modo que un modelo podría acertar reconociendo la condición de grabación en lugar de la
  avería.
- Hay varias formas de construir el conjunto, y ninguna es perfecta. Esta página las compara con
  las cifras reales y propone una.
- No existe un número mínimo de filas obligatorio. El único límite es un máximo aproximado de
  {fmt(MAX_FILAS)} filas, porque los modelos cuánticos no pueden procesar conjuntos mayores. El
  número óptimo se decidirá más adelante.
""")

# --------------------------------------------------------------------------- requisitos
st.header("Qué necesita el test diagnóstico")
st.markdown("""
- **Una tabla:** una fila por grabación, características numéricas y una etiqueta 0/1 (página
  «Del audio a la tabla»).
- **Ejemplos de las dos clases para entrenar:** los ocho modelos del test son de clasificación
  supervisada.
- **Reparto:** el test divide los datos al azar en entrenamiento (70 %), validación (15 %) y
  prueba final (15 %), manteniendo el porcentaje de anómalas en cada parte. También admite un
  reparto hecho de antemano (opción `DATASET_PRESPLIT`).
- **Métricas:** AUROC (0,5 equivale al azar), AUPRC (su valor al azar es el porcentaje de
  anómalas) y tasa de detección con un 1, 5 o 10 % de falsas alarmas. Esos umbrales se calibran
  con las anómalas de validación, por lo que conviene que haya un número suficiente.
- **Lo que el test no conoce:** el dominio, la sección o el ID. Para el test, todas las filas son
  equivalentes.
""")

# --------------------------------------------------------------------------- problemas
st.header("Qué datos dan problemas")
st.dataframe(pd.DataFrame({
    "Conjunto": ["MIMII", "MIMII-DUE", "MIMII-DG"],
    "¿Problemas?": ["Pocos y controlables", "Sí", "Sí"],
    "Cuáles": [
        "Niveles de ruido que repiten las mismas grabaciones; 8 canales; grabaciones "
        "consecutivas posiblemente parecidas",
        "Sin anomalías en el entrenamiento oficial; source y target separados y con proporciones "
        "muy distintas; ruido distinto por sección; secciones 03 a 05 sin etiquetas",
        "Los mismos que MIMII-DUE, con una prueba oficial más pequeña (menos anómalas)",
    ],
}), hide_index=True)

st.header("Qué problemas y por qué")
tab_m, tab_d = st.tabs(["MIMII", "MIMII-DUE y MIMII-DG"])
with tab_m:
    st.markdown("""
**1. Los tres niveles de ruido son las mismas grabaciones.** Si se juntan, la versión a +6 dB de
una grabación podría quedar en entrenamiento y la versión a −6 dB en prueba: el modelo
reconocería una grabación que ya ha visto. Por ello se crea un conjunto por nivel de ruido.

**2. Ocho canales.** Son ocho micrófonos grabando el mismo sonido. Incluirlos todos multiplica las
columnas sin aportar mucha información nueva. Se utiliza un solo canal, el primero.

**3. Grabaciones consecutivas.** El artículo de MIMII indica que se grabaron segmentos de 10 s y
que cada máquina se grabó en una sesión separada, pero no aclara si los segmentos son tramos
seguidos de una misma grabación. Si los números de fichero siguen el orden de grabación, dos
grabaciones consecutivas podrían parecerse mucho, y un reparto al azar las colocaría a ambos lados
de la división. Por precaución, conviene comprobarlo antes de repartir.
""")
with tab_d:
    st.markdown("""
**1. El entrenamiento oficial no contiene anómalas.** Los retos DCASE plantean una detección no
supervisada: aprender solo de grabaciones normales y señalar lo que se aparta de ellas. El test
diagnóstico es supervisado y necesita anómalas para entrenar, por lo que la partición oficial no
sirve tal cual.

**2. Source y target vienen separados y con proporciones muy distintas.** Es la consecuencia
directa de lo anterior y el problema principal. En la prueba oficial, source y target tienen la
misma proporción de anómalas (50 %). Pero todas las grabaciones de entrenamiento son normales, y
casi todas son source. Al juntar entrenamiento y prueba, el dominio source queda con muy pocas
anómalas y el target con casi la mitad (gráfico inferior).

Source y target suenan distinto: precisamente para eso se crearon estos conjuntos. Si en target
casi la mitad de las grabaciones son anómalas y en source muy pocas, un modelo puede aprender una
regla engañosa: «si suena a la condición target, probablemente es anómala». Obtendría un buen
resultado sin haber aprendido a detectar ninguna avería, y el test no lo advertiría porque
desconoce el dominio.

Este efecto ya se ha observado en los datos del proyecto: en el rodamiento de MIMII-DG, la
característica que más separa obtiene un AUC de 0,63 con la prueba oficial y de 0,83 al juntar
entrenamiento y prueba. La avería no se ha vuelto más fácil de detectar; es el dominio el que
aporta la información.

Con el ejemplo del mecánico: si casi todos los coches que llegan acelerando están averiados y casi
todos los que llegan al ralentí están sanos, puede aprender a diagnosticar «avería» cada vez que
oye acelerar, sin saber nada de motores.

**3. Pocas anómalas para validar y evaluar.** MIMII-DG tiene 300 anómalas de válvula en total.
Con el reparto 70/15/15 quedan unas 45 en validación y otras 45 en la prueba final. Con tan
pocas, los umbrales y las tasas de detección varían mucho de una ejecución a otra.

**4. Las secciones son distintas entre sí y tienen ruido distinto.** Cada sección tiene su propio
cambio de condición y, en MIMII-DUE, su propio nivel de ruido de fábrica, fijado por los autores.
En la válvula: sección 00, −9 dB en source y −12 dB en target; sección 01, −12 dB; sección 02,
−9 dB (−12 dB es más ruidoso: el ruido tapa más la máquina).

Al juntar las tres secciones, unas filas son más ruidosas que otras, y el ruido modifica las
características (intensidad, bandas, etc.). Si una sección quedara casi entera en entrenamiento y
otra en prueba, el modelo se evaluaría con un nivel de ruido que apenas ha visto. Juntarlas es
razonable porque todas tienen la misma proporción de anómalas, pero deben repartirse por igual
entre entrenamiento, validación y prueba. En la sección 00, además, source y target tienen ruido
distinto: el dominio también se refleja en el ruido, lo que refuerza la necesidad de impedir que
el modelo se apoye en el dominio.

**5. Las secciones 03 a 05 de MIMII-DUE no tienen etiquetas.** MIMII-DUE tiene seis secciones por
máquina repartidas en dos zip: `dev_data_<máquina>.zip` (secciones 00 a 02, con entrenamiento y
prueba etiquetados, el que se utiliza) y `eval_data_<máquina>_train.zip` (secciones 03 a 05, solo
entrenamiento y solo normales). La prueba de las secciones 03 a 05 se empleó para puntuar a los
participantes del reto y no se publicó con etiquetas en esta ficha. Sin anómalas etiquetadas no
sirven para el test supervisado; solo podrían usarse para entrenar un modelo de una clase.

**6. Los metadatos pueden filtrar la etiqueta.** Si el dominio, la sección o los atributos se
incluyen como columnas, el modelo los usará directamente para deducir la etiqueta. Deben quedar
fuera: describen cómo y dónde se grabó cada fichero, no el estado de la máquina.
""")

# --------------------------------------------------------------------------- gráfico antes/después
st.subheader("Proporción de anómalas por dominio: partición oficial frente a todo junto")
if dcase is not None:
    c1, c2 = st.columns(2)
    ds_g = c1.selectbox("Conjunto", sorted(dcase["dataset"].unique()), key="ds_graf")
    maqs = sorted(dcase.loc[dcase["dataset"] == ds_g, "machine_type"].unique())
    maq_g = c2.selectbox("Máquina", maqs, key="maq_graf",
                         index=maqs.index("valve") if "valve" in maqs else 0)
    d = dcase[(dcase["dataset"] == ds_g) & (dcase["machine_type"] == maq_g)]
    partes = []
    for vista, sub in (("Solo prueba oficial (A1)", d[d["split"] == "test"]),
                       ("Entrenamiento + prueba juntos (A2)", d)):
        g = sub.groupby(["domain", "label"])["n"].sum().reset_index()
        g["Vista"] = vista
        partes.append(g)
    g = pd.concat(partes)
    g["Clase"] = g["label"].map({"normal": "Normal", "anomaly": "Anómala"})
    g["Dominio"] = g["domain"].str.capitalize()
    g["pct"] = g["n"] / g.groupby(["Vista", "domain"])["n"].transform("sum")
    st.altair_chart(alt.Chart(g).mark_bar().encode(
        x=alt.X("pct:Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
        y=alt.Y("Dominio:N", title=None),
        row=alt.Row("Vista:N", title=None, sort=["Solo prueba oficial (A1)",
                                                 "Entrenamiento + prueba juntos (A2)"]),
        color=alt.Color("Clase:N", scale=COLOR_CLASE),
        order=alt.Order("Clase:N", sort="descending"),
        tooltip=["Vista", "Dominio", "Clase", alt.Tooltip("n:Q", title="Grabaciones"),
                 alt.Tooltip("pct:Q", format=".1%", title="Proporción")],
    ).properties(height=90, width=600))
    st.markdown("""
**Cómo leer el gráfico.** La fila superior usa solo la prueba oficial (opción A1): source y target
tienen la misma proporción de anómalas, por lo que el dominio no aporta ninguna pista. La fila
inferior junta entrenamiento y prueba (opción A2): como el entrenamiento son casi todo grabaciones
normales de source, el dominio source queda con muy pocas anómalas y el target con casi la mitad.
""")
    st.caption(f"Fuente: {origen_dcase}.")
else:
    st.info("No hay recuentos de MIMII-DUE ni de MIMII-DG en la carpeta data.")

# --------------------------------------------------------------------------- soluciones
st.header("Cómo resolverlos")
st.subheader("MIMII")
st.markdown("""
- Un conjunto por nivel de ruido. Decidido: empezar por 0 dB y continuar con −6 dB, el más
  difícil.
- Usar el primer canal.
- Comprobar si las grabaciones consecutivas se parecen. Si es así, repartir por bloques de
  números consecutivos en lugar de al azar.
""")
if mimii is not None and "valve" in set(mimii["machine_type"]):
    m = mimii[(mimii["machine_type"] == "valve") & (mimii["snr_db"] == mimii["snr_db"].iloc[0])]
    tot, an = m["wav_total"].sum(), m["abnormal"].sum()
    st.markdown(f"Con ello, la válvula da **{fmt(tot)} filas** ({fmt(tot - an)} normales y "
                f"{fmt(an)} anómalas, {pct(100 * an / tot)}), con unas {fmt(0.15 * an)} anómalas "
                "en validación y otras tantas en la prueba final.")

st.subheader("MIMII-DUE y MIMII-DG: opciones para combinar source y target")
st.markdown("""
La tabla se calcula con los recuentos reales. La columna **AUC usando solo el dominio** indica
cuánto acertaría un modelo que únicamente distinguiera source de target: 0,5 significa que el
dominio no da ninguna pista sobre la etiqueta; cuanto más se aleje de 0,5, mayor es el riesgo de
que el modelo aprenda la condición en lugar de la avería.
""")
if dcase is not None:
    c1, c2 = st.columns(2)
    ds_o = c1.selectbox("Conjunto", sorted(dcase["dataset"].unique()), key="ds_op")
    maqs = sorted(dcase.loc[dcase["dataset"] == ds_o, "machine_type"].unique())
    maq_o = c2.selectbox("Máquina", maqs, key="maq_op",
                         index=maqs.index("valve") if "valve" in maqs else 0)
    d = dcase[(dcase["dataset"] == ds_o) & (dcase["machine_type"] == maq_o)]
    filas = []
    for clave, (nombre, filtro) in OPCIONES.items():
        sub = filtro(d)
        tot = sub["n"].sum()
        an = sub.loc[sub["label"] == "anomaly", "n"].sum()
        filas.append({
            "Opción": f"{clave}. {nombre}",
            "Filas": fmt(tot),
            "% anómalas": pct(100 * an / tot) if tot else "",
            "Anómalas en validación y en prueba (≈15 % cada una)": fmt(0.15 * an),
            "AUC usando solo el dominio": (f"{auc_solo_dominio(sub):.2f}".replace(".", ",")
                                           if sub["domain"].nunique() > 1 else "No aplica"),
            "Por debajo del máximo": "Sí" if tot <= MAX_FILAS else "No",
        })
    st.dataframe(pd.DataFrame(filas), hide_index=True)
    st.caption(f"Fuente: {origen_dcase}. Máximo orientativo: {fmt(MAX_FILAS)} filas.")

st.dataframe(pd.DataFrame({
    "Opción": ["A1. Solo la prueba oficial", "A2. Todo junto", "A3. Todo junto, solo source",
               "A4. Todo junto, solo target", "C. No supervisado"],
    "Qué se usa": ["Prueba source + prueba target", "Entrenamiento + prueba, source + target",
                   "Entrenamiento source + prueba source", "Entrenamiento target + prueba target",
                   "La partición oficial tal cual"],
    "A favor": [
        "Source y target tienen la misma proporción de anómalas, por lo que el dominio no da "
        "pistas. Conjunto pequeño, coherente con el régimen de pocos datos de OHIKO.",
        "Más datos y una proporción de anómalas más realista.",
        "Sin mezcla de dominios.",
        "Sin mezcla de dominios.",
        "Es el planteamiento para el que se publicaron los datos y el del objetivo OE2. Permite "
        "comparar con los resultados publicados.",
    ],
    "En contra": [
        "Un 50 % de anómalas es poco realista. Menos anómalas para validar que A2 en MIMII-DG.",
        "El dominio da pistas sobre la etiqueta; requiere los controles descritos abajo.",
        "Muy pocas anómalas en validación y prueba. No dice nada sobre el cambio de dominio.",
        "Conjunto muy pequeño.",
        "El test diagnóstico actual no lo contempla: habría que crear una versión no supervisada.",
    ],
}), hide_index=True)

st.subheader("Si se elige A2: cómo controlar el efecto del dominio")
st.markdown("""
1. **Repartir de antemano** para que entrenamiento, validación y prueba tengan la misma
   combinación de etiqueta, dominio y sección (el test lo admite con `DATASET_PRESPLIT`).
2. **Excluir del modelo** el dominio, la sección y los atributos.
3. **Medir el AUROC dentro de cada dominio**, por separado en las filas source y en las target de
   la prueba. Si dentro de cada dominio cae mucho respecto al global, el modelo estaba
   reconociendo la condición y no la avería.
4. **Comparar con A1:** si A1 y A2 dan resultados parecidos, el dominio no está influyendo.
""")

st.subheader("Propuesta")
st.markdown("""
- **MIMII**, válvula, primer canal, 0 dB y después −6 dB. Es el caso más limpio para empezar.
- **MIMII-DUE y MIMII-DG**, válvula, con A2 y los cuatro controles anteriores, y A1 como
  referencia.
- **Más adelante**, una versión no supervisada del test (C) y una prueba de entrenamiento en
  source y evaluación en target, que es lo que mide realmente el cambio de dominio que plantean
  estos conjuntos y el objetivo OE3 del proyecto. La página «Clasificación o detección de
  anomalías» analiza esta cuestión.
""")

st.subheader("Pendiente")
st.markdown("""
- Calcular las características de MIMII válvula a 0 dB (`audio_features_mimii.csv`).
- Revisar las columnas de los CSV de atributos de MIMII-DG y si incluyen la prueba.
- Comprobar si las grabaciones consecutivas de MIMII se parecen.
- Decidir si el modelo cuántico final será de una clase (entrenado solo con normales) y, por
  tanto, si se crea la versión no supervisada del test.
""")

st.divider()
st.caption("Fuentes: fichas de Zenodo de MIMII-DUE (4740355) y MIMII-DG (6529888); DCASE 2021 y "
           "2022 Task 2; guía del test diagnóstico del equipo; recuentos propios del Dataset "
           "Explorer.")
