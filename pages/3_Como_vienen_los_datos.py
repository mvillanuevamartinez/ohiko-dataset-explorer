"""Página 3 · Cómo vienen los datos (MIMII, MIMII-DUE y MIMII-DG)."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cómo vienen los datos", layout="wide")

DATA = Path(__file__).resolve().parent.parent / "data"
COLOR_CLASE = alt.Scale(domain=["Normal", "Anómala"], range=["#4C78A8", "#E45756"])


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
    """Normaliza dcase_by_group.csv a: dataset, machine_type, section, domain, split, label, n."""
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
    return f"{int(n):,}".replace(",", ".")


def pct(x):
    return f"{x:.1f} %".replace(".", ",")


# --------------------------------------------------------------------------- cabecera
st.title("Cómo vienen los datos")
st.caption("MIMII, MIMII-DUE y MIMII-DG: origen, descarga, organización de los ficheros "
           "y reparto de las grabaciones.")

maquinas_mimii = set(mimii["machine_type"]) if mimii is not None else set()
maquinas_dcase = set(dcase["machine_type"]) if dcase is not None else set()
maquinas = sorted(maquinas_mimii | maquinas_dcase)
maquina = st.selectbox("Máquina", maquinas or ["valve"],
                       index=(maquinas.index("valve") if "valve" in maquinas else 0))

st.header("Resumen")
st.markdown("""
- MIMII, MIMII-DUE y MIMII-DG son grabaciones de 10 segundos del sonido de máquinas
  industriales reales: válvulas, bombas, ventiladores, raíles, cajas de engranajes y rodamientos.
- Los tres conjuntos proceden de Hitachi. Las máquinas se grabaron en laboratorio, algunas con
  averías provocadas a propósito, y al sonido se le añadió por ordenador ruido grabado en
  fábricas reales.
- MIMII solo distingue entre grabaciones normales y anómalas. MIMII-DUE y MIMII-DG indican
  además la condición de grabación de cada fichero (dominio *source* o *target*) y llegan ya
  divididos en entrenamiento y prueba.
- Esa división está pensada para modelos que aprenden únicamente de grabaciones normales, lo que
  obliga a decidir cómo construir el conjunto de datos para el test diagnóstico
  (página «Preparar los datos para el test»).
""")

# --------------------------------------------------------------------------- contexto
st.header("Origen de los datos")
st.markdown("""
Los tres conjuntos están publicados en Zenodo, el repositorio abierto de datos científicos del
CERN. MIMII-DUE y MIMII-DG son, además, los datos de desarrollo de los retos DCASE 2021 y 2022
(Task 2). DCASE es una competición académica anual de análisis de sonido, y su Task 2 consiste
en detectar sonidos anómalos de máquinas.

**¿Datos reales o sintéticos?** Ninguna de las dos cosas por completo. El sonido de las máquinas
es real: se trata de máquinas industriales grabadas por Hitachi en laboratorio. El ruido de fondo
también es real, porque se grabó en varias fábricas. La mezcla de ambos, en cambio, se hizo por
ordenador para controlar el nivel de ruido. Las averías se provocaron deliberadamente; en la
válvula consisten en suciedad en su interior y, en los montajes con dos válvulas, en un objeto
atrapado. No son, por tanto, máquinas funcionando en una línea de producción.
""")
st.dataframe(pd.DataFrame({
    "": ["Publicación", "Origen", "Lugar de grabación", "Micrófono", "Averías",
         "Ruido de fondo", "Licencia"],
    "MIMII": ["2019", "Datos propios de Hitachi", "Entorno con reverberación",
              "Matriz circular de 8 micrófonos (TAMAGO-03)",
              "Provocadas (válvula: varios tipos de contaminación)",
              "Ruido de fábrica real, mezclado a 3 niveles",
              "CC BY-SA 4.0 (permite uso comercial)"],
    "MIMII-DUE": ["2021", "Reto DCASE 2021, Task 2",
                  "Laboratorio (válvulas y bombas en salas convencionales)",
                  "El mismo; solo se publica el primer canal",
                  "Provocadas (válvula: contaminación; objeto metálico atrapado con dos válvulas)",
                  "Ruido de fábrica real, un nivel fijo por sección",
                  "CC BY-NC-SA 4.0 (no comercial)"],
    "MIMII-DG": ["2022", "Reto DCASE 2022, Task 2",
                 "Laboratorio (válvulas en sala insonorizada)",
                 "El mismo; solo se publica el primer canal",
                 "Provocadas (válvula: contaminación)",
                 "Ruido de fábrica real, un nivel fijo por sección",
                 "Contradictoria en Zenodo: CC BY 4.0 en la ficha, CC BY-NC-SA 4.0 en la descripción"],
}), hide_index=True)
st.info("Las licencias NC (no comercial) no afectan al trabajo de investigación, pero deben "
        "tenerse en cuenta antes de presentar resultados a empresas.")

# --------------------------------------------------------------------------- conceptos
st.header("Conceptos básicos")
st.markdown("""
**Grabación.** Un micrófono mide la presión del aire muchas veces por segundo. Cada medida es un
número, y una grabación es la secuencia ordenada de esas medidas. En los tres conjuntos se toman
16.000 medidas por segundo (frecuencia de muestreo de 16 kHz), de modo que una grabación de 10 s
contiene 160.000 valores.

**Canal.** Cuando se graba con varios micrófonos a la vez, cada uno produce su propia secuencia,
llamada canal.

**Fichero WAV.** Formato de audio sin compresión: guarda los valores tal cual, junto con una
cabecera que indica el número de canales y la frecuencia de muestreo.

**Relación señal/ruido (SNR).** Indica cuánto más intenso es el sonido de la máquina que el ruido
de fondo, en decibelios (dB). Con 0 dB ambos tienen la misma potencia; con +6 dB la máquina tiene
unas cuatro veces más potencia que el ruido, y con −6 dB ocurre lo contrario. Cada 10 dB equivalen
a multiplicar la potencia por diez.
""")

st.subheader("Los tres conjuntos de un vistazo")
st.dataframe(pd.DataFrame({
    "": ["Pregunta", "Dificultad que añade", "Máquinas", "Canales", "Duración y muestreo",
         "Partición oficial"],
    "MIMII": ["¿Suena la máquina sana o averiada?", "Ruido de fábrica a tres niveles",
              "Válvula, bomba, ventilador, raíl", "8", "10 s, 16 kHz", "No tiene"],
    "MIMII-DUE": ["¿Y si cambian las condiciones y apenas hay ejemplos de la condición nueva?",
                  "Cambio de dominio (source y target)",
                  "Las mismas y caja de engranajes", "1", "10 s, 16 kHz",
                  "Entrenamiento (solo normales) y prueba"],
    "MIMII-DG": ["¿Y en cualquier condición, incluso una no vista?",
                 "Generalización entre dominios",
                 "Válvula, ventilador, raíl, engranajes, rodamiento (sin bomba)", "1",
                 "10 s, 16 kHz", "Entrenamiento (solo normales) y prueba"],
}), hide_index=True)


# --------------------------------------------------------------------------- utilidades DCASE
def tabla_partes(ds):
    """Recuento por parte (split × dominio) y etiqueta para la máquina elegida."""
    if dcase is None:
        return None
    d = dcase[(dcase["dataset"] == ds) & (dcase["machine_type"] == maquina)]
    if d.empty:
        return None
    t = (d.pivot_table(index=["split", "domain"], columns="label", values="n",
                       aggfunc="sum", fill_value=0)
          .reindex(columns=["normal", "anomaly"], fill_value=0).reset_index())
    t["Parte"] = t["split"].str.capitalize() + " " + t["domain"]
    t["Total"] = t["normal"] + t["anomaly"]
    t["% anómalas"] = (100 * t["anomaly"] / t["Total"]).map(pct)
    t = t.rename(columns={"normal": "Normales", "anomaly": "Anómalas"})
    orden = {"train source": 0, "train target": 1, "test source": 2, "test target": 3}
    t["_o"] = (t["split"] + " " + t["domain"]).map(orden).fillna(9)
    t = t.sort_values("_o")
    return t[["Parte", "Total", "Normales", "Anómalas", "% anómalas"]]


def cuadricula(ds):
    """Tabla sección × dominio con entrenamiento y prueba por etiqueta."""
    if dcase is None:
        return
    d = dcase[(dcase["dataset"] == ds) & (dcase["machine_type"] == maquina)]
    if d.empty:
        return
    st.markdown("""
**Tres clasificaciones que se cruzan.** Sección, dominio y partición son independientes: cada
grabación tiene un valor de cada una. Cada sección tiene parte source y parte target, y cada una
de ellas tiene grabaciones de entrenamiento y de prueba:
""")
    d = d.assign(col=d["split"].map({"train": "Entrenamiento", "test": "Prueba"}) + " "
                 + d["label"].map({"normal": "normales", "anomaly": "anómalas"}))
    t = (d.pivot_table(index=["section", "domain"], columns="col", values="n",
                       aggfunc="sum", fill_value=0).reset_index())
    for c in ["Entrenamiento normales", "Entrenamiento anómalas", "Prueba normales",
              "Prueba anómalas"]:
        if c not in t.columns:
            t[c] = 0
    t = t.rename(columns={"section": "Sección", "domain": "Dominio"})
    cols = ["Sección", "Dominio", "Entrenamiento normales", "Entrenamiento anómalas",
            "Prueba normales", "Prueba anómalas"]
    t = t[cols]
    total = {c: (t[c].sum() if c not in ("Sección", "Dominio") else "") for c in cols}
    total["Sección"] = "Total"
    t = pd.concat([t, pd.DataFrame([total])], ignore_index=True)
    st.dataframe(t, hide_index=True)
    carpetas = ("`train/` reúne todo el entrenamiento (las tres secciones y los dos dominios); "
                "`source_test/` y `target_test/`, la prueba de cada dominio."
                if ds == "MIMII-DUE" else
                "`train/` reúne todo el entrenamiento y `test/` toda la prueba, de las tres "
                "secciones y los dos dominios.")
    st.markdown(f"""
{carpetas} Dentro de cada carpeta, la sección y el dominio de cada grabación se distinguen por el
nombre del fichero. Por ejemplo, en la sección 01 (bomba al lado en MIMII-DUE), source son
grabaciones sin bomba y target con bomba, y de cada una hay grabaciones de entrenamiento (todas
normales) y de prueba (normales y anómalas). El entrenamiento está muy desequilibrado entre
dominios; la prueba, en cambio, está equilibrada en todo.
""")


def grafico_partes(ds):
    d = dcase[(dcase["dataset"] == ds) & (dcase["machine_type"] == maquina)].copy()
    secciones = ["Todas"] + sorted(d["section"].unique())
    sec = st.radio("Sección", secciones, horizontal=True, key=f"sec_{ds}")
    if sec != "Todas":
        d = d[d["section"] == sec]
    g = d.groupby(["split", "domain", "label"])["n"].sum().reset_index()
    g["Parte"] = g["split"].str.capitalize() + " " + g["domain"]
    g["Clase"] = g["label"].map({"normal": "Normal", "anomaly": "Anómala"})
    base = alt.Chart(g).encode(
        x=alt.X("Parte:N", sort=["Train source", "Train target", "Test source", "Test target"],
                title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Clase:N",
        y=alt.Y("n:Q", title="Grabaciones"),
        tooltip=["Parte", "Clase", alt.Tooltip("n:Q", title="Grabaciones")],
    )
    barras = base.mark_bar().encode(color=alt.Color("Clase:N", scale=COLOR_CLASE))
    etiquetas = base.mark_text(dy=-6, fontSize=12).encode(text=alt.Text("n:Q", format=",d"))
    st.altair_chart((barras + etiquetas).properties(height=320))
    st.caption("El número sobre cada barra indica las grabaciones de esa parte. Algunas barras "
               "son tan pequeñas que solo se aprecia su número.")


# --------------------------------------------------------------------------- detalle
st.header("Cada conjunto en detalle")
tab_mimii, tab_due, tab_dg, tab_cmp = st.tabs(["MIMII", "MIMII-DUE", "MIMII-DG", "Comparación"])

with tab_mimii:
    st.subheader("Descarga")
    st.markdown("""
Ficha de Zenodo [3384388](https://zenodo.org/records/3384388). Contiene 12 ficheros zip, uno por
cada combinación de nivel de ruido y tipo de máquina, con un total de 100 GB. Para trabajar con
una máquina a un nivel de ruido basta con un único zip.

**Contenido de cada zip.** Cada zip reúne todas las grabaciones de una máquina a un nivel de
ruido: las de sus cuatro máquinas individuales (ID) y, para cada una, las normales y las anómalas. Por ejemplo,
`0_dB_valve.zip` contiene las 4.170 grabaciones de válvula a 0 dB.

Cada fichero de Zenodo incluye un código MD5, que actúa como huella del fichero y permite
comprobar que la descarga se ha completado sin errores.
""")
    st.dataframe(pd.DataFrame({
        "Máquina": ["fan", "pump", "slider", "valve"],
        "−6 dB": ["10,9 GB", "8,2 GB", "8,0 GB", "8,0 GB"],
        "0 dB": ["10,4 GB", "7,9 GB", "7,5 GB", "7,5 GB"],
        "+6 dB": ["10,2 GB", "7,7 GB", "7,1 GB", "6,9 GB"],
    }), hide_index=True)

    st.subheader("Organización de los ficheros")
    st.markdown("""
Los datos se organizan en tres niveles: **tipo de máquina → ID → etiqueta**. Cada tipo (válvula,
bomba, ventilador y raíl) es una máquina completa que se grabó por separado; no son piezas de una
máquina mayor. Dentro de cada tipo, cada ID es una máquina física concreta.
""")
    st.code(f"""0_dB_{maquina}.zip
└── {maquina}/
    ├── id_00/
    │   ├── normal/     00000000.wav, 00000001.wav, …
    │   └── abnormal/   00000000.wav, …
    ├── id_02/ …
    ├── id_04/ …
    └── id_06/ …""", language=None)
    st.markdown("""
- **ID:** cada ID corresponde a una máquina individual distinta del mismo tipo (por ejemplo,
  cuatro válvulas físicas diferentes), que puede ser además de un modelo de producto distinto.
  Todas cumplen la misma función, pero suenan de forma algo diferente. Hitachi grabó siete por
  tipo, pero en Zenodo solo se publican cuatro (00, 02, 04 y 06).
- **Etiqueta:** la indica la carpeta (`normal` o `abnormal`). El nombre del fichero es solo un
  número correlativo.
- **Nivel de ruido:** figura en el nombre del zip, no dentro de él.
- **Formato:** cada WAV es una grabación de 10 s con 8 canales de 160.000 valores.
""")
    st.markdown("""
**Los ocho micrófonos.** Los micrófonos no se guardan en carpetas ni en ficheros separados: van
dentro de cada WAV, como ocho canales grabados a la vez. Al leer el fichero con Python se obtiene
una matriz de 160.000 filas (instantes de tiempo) por 8 columnas (una por micrófono):
""")
    st.code("""instante   mic 0    mic 1    mic 2   …   mic 7
0          0,012    0,010    0,015   …   0,011
1          0,018    0,017    0,020   …   0,016
…
159.999    …""", language=None)
    st.markdown("""
Elegir un canal consiste simplemente en quedarse con una columna. El script lo hace con
`senal[:, 0]` («todas las filas, columna 0»; Python numera desde 0, por lo que la columna 0 es el
primer micrófono). El orden de los canales es siempre el mismo y la cabecera del WAV indica
cuántos hay. El proyecto utiliza el primer canal (`--channel 0`), de modo que cada grabación da
una sola fila y MIMII es comparable con MIMII-DUE y MIMII-DG, que solo publican ese canal.
""")

    st.subheader("Niveles de ruido")
    st.markdown("""
A cada grabación se le añadió ruido de fábrica a tres intensidades: +6 dB (la máquina se distingue
con claridad), 0 dB (máquina y ruido con la misma potencia) y −6 dB (el ruido domina). Los tres
niveles corresponden a **las mismas grabaciones** con distinta cantidad de ruido; por eso hay
54.057 ficheros, pero solo 18.019 grabaciones distintas.
""")

    st.subheader(f"Reparto de las grabaciones ({maquina})")
    if mimii is not None and maquina in set(mimii["machine_type"]):
        m = mimii[(mimii["machine_type"] == maquina)
                  & (mimii["snr_db"] == mimii["snr_db"].iloc[0])]
        larga = m.melt(id_vars=["machine_id"], value_vars=["normal", "abnormal"],
                       var_name="label", value_name="n")
        larga["Clase"] = larga["label"].map({"normal": "Normal", "abnormal": "Anómala"})
        st.altair_chart(alt.Chart(larga).mark_bar().encode(
            x=alt.X("machine_id:N", title="ID", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("n:Q", title="Grabaciones"),
            color=alt.Color("Clase:N", scale=COLOR_CLASE),
            tooltip=[alt.Tooltip("machine_id:N", title="ID"), "Clase",
                     alt.Tooltip("n:Q", title="Grabaciones")],
        ).properties(height=300))
        tabla = m[["machine_id", "wav_total", "normal", "abnormal"]].copy()
        tabla.loc[len(tabla)] = ["Total", tabla["wav_total"].sum(), tabla["normal"].sum(),
                                 tabla["abnormal"].sum()]
        tabla["% anómalas"] = (100 * tabla["abnormal"] / tabla["wav_total"]).map(pct)
        st.dataframe(tabla.rename(columns={"machine_id": "ID", "wav_total": "Grabaciones",
                                           "normal": "Normales", "abnormal": "Anómalas"}),
                     hide_index=True)
        st.caption("Las cifras son idénticas en los tres niveles de ruido. "
                   "Fuente: mimii_by_group.csv.")
    else:
        st.warning(f"No hay datos de {maquina} en MIMII (mimii_by_group.csv).")
    st.markdown("MIMII no distingue dominios ni trae partición en entrenamiento y prueba: "
                "solo grabaciones normales y anómalas.")

with tab_due:
    st.subheader("Source, target y sección")
    st.markdown("""
Este es el concepto central de MIMII-DUE y MIMII-DG, y el que condiciona la preparación de los
datos.

**Dominio.** Una misma válvula sin avería no suena siempre igual: su sonido varía si se abre y se
cierra con otro ritmo, si funciona una bomba a su lado, si hay paneles alrededor que reflejan el
sonido o si suena otra válvula a la vez. Ninguno de esos cambios es una avería. Al conjunto de
condiciones de grabación se le denomina dominio.

- **Source (origen):** la condición habitual, de la que se dispone de muchas grabaciones.
- **Target (destino):** una condición distinta, de la que apenas hay grabaciones normales para
  aprender.
- **Cambio de dominio:** que las condiciones cambien entre el momento en que el modelo aprende y
  el momento en que se utiliza.

Un ejemplo: un mecánico que ha escuchado mil motores sanos al ralentí y solo tres acelerando
puede confundir el sonido de un motor sano que acelera con el de uno averiado. Estos conjuntos
miden si un modelo sigue distinguiendo lo sano de lo averiado cuando cambia la condición y apenas
dispone de ejemplos de la nueva. En una fábrica con mucha variedad de productos y series cortas
(HMLV) las condiciones cambian constantemente, por lo que esta capacidad corresponde al objetivo
OE3 del proyecto.

**Sección.** Cada tipo de máquina se divide en secciones. Una sección es un experimento con la
misma máquina en el que se modifica una sola condición; cada sección tiene su parte source
(condición de partida) y su parte target (condición modificada). Las secciones son, por tanto,
varios experimentos independientes con la misma máquina, cada uno con su propio cambio de
condición, reunidos en un mismo conjunto de datos.

**Para qué sirve el entrenamiento target.** El entrenamiento oficial incluye unas pocas
grabaciones normales de la condición target (3 por sección en MIMII-DUE). No bastan para aprender
la condición nueva desde cero, pero sí para adaptar un modelo entrenado con source: recalibrar su
umbral de alarma o ajustarlo ligeramente para que no confunda «condición distinta» con «avería».
Por eso a esta tarea se la denomina adaptación de dominio con pocos ejemplos (*few-shot*).

Las secciones suenan distinto entre sí, incluso en su parte source. Por ello, cualquier reparto
posterior de los datos (entrenamiento, validación y prueba) debe incluir las tres secciones en la
misma proporción; de lo contrario, el modelo se evaluaría con condiciones que no ha visto.
""")
    if maquina == "valve":
        st.dataframe(pd.DataFrame({
            "Sección": ["00", "01", "02"],
            "Condición que cambia": ["Ritmo de apertura y cierre", "Bomba en funcionamiento al lado",
                                     "Número de válvulas"],
            "Source": ["Ritmo habitual", "Sin bomba", "Una válvula"],
            "Target": ["Otro ritmo", "Con bomba", "Dos válvulas a la vez"],
            "Ruido (SNR)": ["−9 dB en source, −12 dB en target", "−12 dB", "−9 dB"],
        }), hide_index=True)
    st.markdown("""
**Ruido.** MIMII-DUE también incluye ruido de fábrica real, pero de forma distinta a MIMII: cada
grabación se publica una sola vez, ya mezclada con un nivel de ruido fijado por los autores para
cada sección. No es posible elegir otro nivel ni obtener la grabación sin ruido. En la válvula, el
ruido es entre 8 y 16 veces más potente que la máquina (−9 a −12 dB), y varía de una sección a
otra.
""")

    st.subheader("Descarga")
    st.markdown("""
Ficha de Zenodo [4740355](https://zenodo.org/records/4740355), 9,4 GB, con dos zips por máquina:

- `dev_data_<máquina>.zip`: secciones 00, 01 y 02, con entrenamiento y prueba etiquetados. Es el
  que utiliza el proyecto (1,1 GB en la válvula).
- `eval_data_<máquina>_train.zip`: secciones 03, 04 y 05, solo entrenamiento y solo grabaciones
  normales. La prueba de esas secciones se empleó para puntuar el reto y no está etiquetada en
  esta ficha, por lo que no sirve para un análisis supervisado.

La distinción procede del funcionamiento del reto DCASE, y es comparable a la de un examen: `dev`
equivale a los ejercicios de práctica con sus soluciones, y `eval` al examen final, cuyos datos se
entregaban para preparar el modelo mientras los organizadores conservaban las respuestas (si cada
grabación de prueba era normal o anómala) para puntuar. `dev` y `eval` no guardan relación con
source/target ni con entrenamiento/prueba: solo indican qué grupo de secciones contiene el zip.
""")
    st.subheader("Organización de los ficheros")
    st.markdown("""
La información se reparte en cuatro niveles, y cada uno indica algo distinto:

1. **Nombre del zip** (`dev_data_valve.zip`): el conjunto del reto (`dev` o `eval`) y la máquina.
   `dev` y `eval` no equivalen a source/target ni a entrenamiento/prueba; solo indican qué
   secciones contiene el zip.
2. **Carpeta de la máquina** (`valve/`): repite la máquina. Es la forma en que los autores
   empaquetaron los datos, para que al descomprimir varios zips cada máquina quede en su carpeta.
3. **Carpeta de la parte** (`train`, `source_test`, `target_test`): aquí aparece por primera vez
   la división en entrenamiento y prueba y en source y target.
4. **Nombre del fichero**: repite y completa toda la información de la grabación.
""")
    st.code(f"""dev_data_{maquina}.zip
└── {maquina}/
    ├── train/         solo normales, source y target
    ├── source_test/   normales y anómalas del dominio source
    └── target_test/   normales y anómalas del dominio target""", language=None)
    st.markdown("Toda la información de cada grabación figura en el nombre del fichero:")
    st.code("section_00 _ source _ train _ normal _ 0000 _ <atributos> .wav", language=None)
    st.dataframe(pd.DataFrame({
        "Fragmento": ["section_00", "source", "train", "normal", "0000", "<atributos>"],
        "Significado": ["Sección", "Dominio", "Partición oficial", "Etiqueta",
                        "Número de la grabación",
                        "Valor concreto de la condición (por ejemplo, el patrón de apertura)"],
        "Valores": ["00, 01, 02 (03 a 05 en eval)", "source o target", "train o test",
                    "normal o anomaly", "0000, 0001…", "Solo en los ficheros de entrenamiento"],
    }), hide_index=True)
    st.markdown("MIMII-DUE no incluye ficheros CSV de atributos: los atributos solo aparecen en "
                "el nombre de los ficheros de entrenamiento.")

    st.subheader(f"Reparto de las grabaciones ({maquina})")
    cuadricula("MIMII-DUE")
    t = tabla_partes("MIMII-DUE")
    if t is not None:
        grafico_partes("MIMII-DUE")
        st.dataframe(t, hide_index=True)
        st.caption(f"Fuente: {origen_dcase}.")
        st.markdown("""
- **El entrenamiento oficial no contiene ninguna grabación anómala.** El reto plantea aprender
  únicamente cómo suena la máquina sana y señalar lo que se aparta de ello.
- **El dominio target apenas tiene entrenamiento:** unas pocas grabaciones normales por sección,
  frente a cerca de mil en source.
- **La prueba está equilibrada:** mitad normales y mitad anómalas, en la misma cantidad en source
  y en target.
""")
    else:
        st.warning(f"No hay recuentos de {maquina} en MIMII-DUE.")

with tab_dg:
    st.markdown("""
Los conceptos de source, target y sección son los mismos que en MIMII-DUE (ver la pestaña
anterior). Las diferencias son las siguientes:
""")
    st.dataframe(pd.DataFrame({
        "": ["Objetivo", "Entrenamiento target por sección", "Organización de la prueba",
             "Atributos", "Ruido en la válvula", "Prueba por dominio y sección"],
        "MIMII-DUE": ["Adaptarse a la condición nueva con pocos ejemplos", "3 grabaciones",
                      "Carpetas source_test y target_test separadas",
                      "Solo en el nombre de los ficheros de entrenamiento", "−9 a −12 dB",
                      "100 normales + 100 anómalas"],
        "MIMII-DG": ["Generalizar: funcionar en ambas condiciones sin adaptar el modelo",
                     "10 grabaciones", "Una sola carpeta test; el dominio solo figura en el nombre",
                     "Además, un CSV de atributos por sección", "0 dB",
                     "50 normales + 50 anómalas"],
    }), hide_index=True)
    if maquina == "valve":
        st.dataframe(pd.DataFrame({
            "Sección": ["00", "01", "02"],
            "Condición que cambia": ["Patrón de apertura y cierre",
                                     "Paneles alrededor de la válvula", "Número de válvulas"],
            "Source": ["Patrones 00 y 01", "Sin paneles o solo panel trasero", "Una válvula"],
            "Target": ["Patrones 02 y 03", "Paneles trasero y lateral", "Dos válvulas a la vez"],
            "Ruido (SNR)": ["0 dB", "0 dB", "0 dB"],
        }), hide_index=True)
    st.markdown("""
**Ruido.** Como en MIMII-DUE, cada grabación se publica una sola vez con un nivel de ruido fijo
por sección. En la válvula es de 0 dB en las tres secciones.
""")
    st.subheader("Descarga")
    st.markdown("""
Ficha de Zenodo [6529888](https://zenodo.org/records/6529888), 4,4 GB, con un zip por máquina
(`valve.zip`, 825 MB) que contiene las secciones 00, 01 y 02. Corresponde al conjunto de
desarrollo del reto DCASE 2022. MIMII-DG no incluye bomba; en su lugar incorpora un rodamiento.
""")
    st.subheader("Organización de los ficheros")
    st.code(f"""{maquina}.zip
└── {maquina}/
    ├── train/            solo normales, source y target
    ├── test/             normales y anómalas, source y target juntos
    ├── attributes_00.csv
    ├── attributes_01.csv
    └── attributes_02.csv""", language=None)
    st.markdown("""
El nombre de los ficheros sigue el mismo formato que en MIMII-DUE. Las diferencias son dos: la
prueba se encuentra en una sola carpeta (el dominio solo figura en el nombre) y cada sección
dispone de un CSV de atributos.

**CSV de atributos.** Indican, para cada grabación, el valor exacto de la condición que cambia.
Cada fila contiene el nombre del fichero seguido de pares de columnas `d1p`, `d1v`, `d2p`,
`d2v`…: la columna `p` es el nombre del parámetro y la columna `v`, su valor. Por ejemplo,
`d1p = pat` y `d1v = 1` indican que la grabación usa el patrón de apertura 01. Permiten analizar
los datos por condición exacta y comprobar si un modelo se apoya en la condición en lugar de en
la avería. No deben utilizarse como variables del modelo: en la sección 00, por ejemplo, el
patrón indica directamente si la grabación es source (patrones 0 y 1) o target (2 y 3).

Los CSV cubren tanto el entrenamiento como la prueba: `attributes_00.csv` de la válvula tiene
1.200 filas (1.000 de entrenamiento y 200 de prueba). A diferencia de MIMII-DUE, en MIMII-DG el
nombre de los ficheros de prueba también incluye el atributo (por ejemplo, `…_pat_01.wav`).
Primeras filas reales de `attributes_00.csv`:
""")
    st.dataframe(pd.DataFrame({
        "file_name": ["valve/test/section_00_source_test_anomaly_0000_pat_00.wav",
                      "valve/test/section_00_source_test_anomaly_0001_pat_00.wav",
                      "valve/test/section_00_source_test_anomaly_0002_pat_01.wav"],
        "d1p": ["pat", "pat", "pat"],
        "d1v": [0, 0, 1],
    }), hide_index=True)

    st.subheader(f"Reparto de las grabaciones ({maquina})")
    cuadricula("MIMII-DG")
    t = tabla_partes("MIMII-DG")
    if t is not None:
        grafico_partes("MIMII-DG")
        st.dataframe(t, hide_index=True)
        st.caption(f"Fuente: {origen_dcase}.")
        st.markdown("La estructura es la misma que en MIMII-DUE, con dos diferencias: el dominio "
                    "target dispone de 10 grabaciones de entrenamiento por sección en lugar de 3, "
                    "y la prueba es la mitad de grande (50 normales y 50 anómalas por dominio y "
                    "sección).")
    else:
        st.warning(f"No hay recuentos de {maquina} en MIMII-DG.")

with tab_cmp:
    st.subheader(f"Comparación de los tres conjuntos ({maquina})")
    filas = {}
    if mimii is not None and maquina in set(mimii["machine_type"]):
        m = mimii[(mimii["machine_type"] == maquina)
                  & (mimii["snr_db"] == mimii["snr_db"].iloc[0])]
        filas["MIMII (un nivel de ruido)"] = (m["wav_total"].sum(), m["abnormal"].sum())
    for ds in ("MIMII-DUE", "MIMII-DG"):
        if dcase is not None:
            d = dcase[(dcase["dataset"] == ds) & (dcase["machine_type"] == maquina)]
            if not d.empty:
                filas[ds] = (d["n"].sum(), d.loc[d["label"] == "anomaly", "n"].sum())
    comp = pd.DataFrame({
        "": ["Dónde está la etiqueta", "Source y target", "Partición oficial",
             "Anómalas en entrenamiento", "Ruido", "Grabaciones", "% anómalas"],
        "MIMII": ["Carpeta", "No", "No", "No aplica", "−6, 0 o +6 dB (a elegir)", "", ""],
        "MIMII-DUE": ["Nombre del fichero", "Sí, en carpetas de prueba separadas y en el nombre",
                      "Sí", "Ninguna", "Fijo por sección (−9 a −12 dB en válvula)", "", ""],
        "MIMII-DG": ["Nombre del fichero", "Sí, solo en el nombre", "Sí", "Ninguna",
                     "Fijo por sección (0 dB en válvula)", "", ""],
    })
    for col, clave in (("MIMII", "MIMII (un nivel de ruido)"), ("MIMII-DUE", "MIMII-DUE"),
                       ("MIMII-DG", "MIMII-DG")):
        if clave in filas:
            tot, an = filas[clave]
            comp.loc[5, col] = fmt(tot)
            comp.loc[6, col] = pct(100 * an / tot) if tot else ""
    st.dataframe(comp, hide_index=True)

    st.subheader("Qué indica cada nivel de los ficheros")
    st.dataframe(pd.DataFrame({
        "Conjunto": ["MIMII", "MIMII-DUE", "MIMII-DG"],
        "Nombre del zip": ["Nivel de ruido y máquina (0_dB_valve.zip)",
                           "Conjunto del reto y máquina (dev_data_valve.zip)",
                           "Máquina (valve.zip)"],
        "Carpetas dentro del zip": ["Máquina › ID › normal / abnormal",
                                    "Máquina › train / source_test / target_test",
                                    "Máquina › train / test, y CSV de atributos"],
        "Nombre del fichero": ["Solo un número correlativo",
                               "Sección, dominio, partición, etiqueta y número",
                               "Sección, dominio, partición, etiqueta y número"],
    }), hide_index=True)

st.divider()
st.caption("Fuentes: fichas de Zenodo de MIMII (3384388), MIMII-DUE (4740355) y MIMII-DG "
           "(6529888); artículos de Purohit et al. (2019), Tanabe et al. (2021) y Dohi et al. "
           "(2022); páginas de DCASE 2021 y 2022 Task 2; inventario propio del proyecto.")
