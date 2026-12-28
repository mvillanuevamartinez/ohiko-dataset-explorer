"""OHIKO · Dónde buscar ventaja cuántica y cómo modificar los datasets.

Los resultados clásicos de referencia están precalculados con scripts/curva_pocos_datos.py
(MIMII-DUE y MIMII-DG, válvula, un modelo por sección, 5 semillas). Solo usa pandas, streamlit y
altair (compatible con Streamlit Cloud).
"""
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="OHIKO | Ventaja cuántica", page_icon="🔊", layout="wide")

# (dataset, nº variables, modelo, dominio de test, nº normales de entrenamiento por sección,
#  AUROC media sobre secciones y semillas, desviación típica)
CURVA = [
    ("DG", 8, "IF", "source", "10", 0.673, 0.196),
    ("DG", 8, "IF", "source", "100", 0.691, 0.174),
    ("DG", 8, "IF", "source", "30", 0.685, 0.177),
    ("DG", 8, "IF", "source", "300", 0.702, 0.175),
    ("DG", 8, "IF", "source", "todas", 0.709, 0.18),
    ("DG", 8, "IF", "target", "10", 0.587, 0.13),
    ("DG", 8, "IF", "target", "100", 0.586, 0.121),
    ("DG", 8, "IF", "target", "30", 0.562, 0.138),
    ("DG", 8, "IF", "target", "300", 0.586, 0.127),
    ("DG", 8, "IF", "target", "todas", 0.605, 0.128),
    ("DG", 8, "LOF", "source", "10", 0.669, 0.153),
    ("DG", 8, "LOF", "source", "100", 0.708, 0.198),
    ("DG", 8, "LOF", "source", "30", 0.722, 0.179),
    ("DG", 8, "LOF", "source", "300", 0.705, 0.213),
    ("DG", 8, "LOF", "source", "todas", 0.683, 0.223),
    ("DG", 8, "LOF", "target", "10", 0.624, 0.11),
    ("DG", 8, "LOF", "target", "100", 0.577, 0.085),
    ("DG", 8, "LOF", "target", "30", 0.629, 0.119),
    ("DG", 8, "LOF", "target", "300", 0.635, 0.126),
    ("DG", 8, "LOF", "target", "todas", 0.669, 0.145),
    ("DG", 8, "OCSVM", "source", "10", 0.699, 0.189),
    ("DG", 8, "OCSVM", "source", "100", 0.739, 0.191),
    ("DG", 8, "OCSVM", "source", "30", 0.72, 0.199),
    ("DG", 8, "OCSVM", "source", "300", 0.736, 0.197),
    ("DG", 8, "OCSVM", "source", "todas", 0.741, 0.192),
    ("DG", 8, "OCSVM", "target", "10", 0.654, 0.101),
    ("DG", 8, "OCSVM", "target", "100", 0.685, 0.144),
    ("DG", 8, "OCSVM", "target", "30", 0.666, 0.128),
    ("DG", 8, "OCSVM", "target", "300", 0.702, 0.131),
    ("DG", 8, "OCSVM", "target", "todas", 0.711, 0.128),
    ("DG", 58, "IF", "source", "10", 0.658, 0.108),
    ("DG", 58, "IF", "source", "100", 0.714, 0.126),
    ("DG", 58, "IF", "source", "30", 0.689, 0.117),
    ("DG", 58, "IF", "source", "300", 0.728, 0.139),
    ("DG", 58, "IF", "source", "todas", 0.726, 0.134),
    ("DG", 58, "IF", "target", "10", 0.554, 0.091),
    ("DG", 58, "IF", "target", "100", 0.573, 0.086),
    ("DG", 58, "IF", "target", "30", 0.556, 0.115),
    ("DG", 58, "IF", "target", "300", 0.581, 0.107),
    ("DG", 58, "IF", "target", "todas", 0.576, 0.096),
    ("DG", 58, "LOF", "source", "10", 0.717, 0.202),
    ("DG", 58, "LOF", "source", "100", 0.739, 0.19),
    ("DG", 58, "LOF", "source", "30", 0.747, 0.19),
    ("DG", 58, "LOF", "source", "300", 0.747, 0.193),
    ("DG", 58, "LOF", "source", "todas", 0.771, 0.184),
    ("DG", 58, "LOF", "target", "10", 0.612, 0.098),
    ("DG", 58, "LOF", "target", "100", 0.591, 0.079),
    ("DG", 58, "LOF", "target", "30", 0.627, 0.122),
    ("DG", 58, "LOF", "target", "300", 0.637, 0.092),
    ("DG", 58, "LOF", "target", "todas", 0.665, 0.122),
    ("DG", 58, "OCSVM", "source", "10", 0.742, 0.182),
    ("DG", 58, "OCSVM", "source", "100", 0.788, 0.17),
    ("DG", 58, "OCSVM", "source", "30", 0.769, 0.178),
    ("DG", 58, "OCSVM", "source", "300", 0.792, 0.168),
    ("DG", 58, "OCSVM", "source", "todas", 0.792, 0.173),
    ("DG", 58, "OCSVM", "target", "10", 0.61, 0.097),
    ("DG", 58, "OCSVM", "target", "100", 0.66, 0.129),
    ("DG", 58, "OCSVM", "target", "30", 0.642, 0.119),
    ("DG", 58, "OCSVM", "target", "300", 0.681, 0.134),
    ("DG", 58, "OCSVM", "target", "todas", 0.692, 0.14),
    ("DUE", 8, "IF", "source", "10", 0.582, 0.12),
    ("DUE", 8, "IF", "source", "100", 0.589, 0.14),
    ("DUE", 8, "IF", "source", "30", 0.588, 0.13),
    ("DUE", 8, "IF", "source", "300", 0.591, 0.142),
    ("DUE", 8, "IF", "source", "todas", 0.593, 0.138),
    ("DUE", 8, "IF", "target", "10", 0.485, 0.068),
    ("DUE", 8, "IF", "target", "100", 0.467, 0.119),
    ("DUE", 8, "IF", "target", "30", 0.472, 0.098),
    ("DUE", 8, "IF", "target", "300", 0.468, 0.124),
    ("DUE", 8, "IF", "target", "todas", 0.47, 0.109),
    ("DUE", 8, "LOF", "source", "10", 0.581, 0.083),
    ("DUE", 8, "LOF", "source", "100", 0.6, 0.117),
    ("DUE", 8, "LOF", "source", "30", 0.598, 0.11),
    ("DUE", 8, "LOF", "source", "300", 0.617, 0.111),
    ("DUE", 8, "LOF", "source", "todas", 0.645, 0.109),
    ("DUE", 8, "LOF", "target", "10", 0.582, 0.176),
    ("DUE", 8, "LOF", "target", "100", 0.548, 0.214),
    ("DUE", 8, "LOF", "target", "30", 0.562, 0.186),
    ("DUE", 8, "LOF", "target", "300", 0.527, 0.232),
    ("DUE", 8, "LOF", "target", "todas", 0.486, 0.206),
    ("DUE", 8, "OCSVM", "source", "10", 0.593, 0.116),
    ("DUE", 8, "OCSVM", "source", "100", 0.602, 0.126),
    ("DUE", 8, "OCSVM", "source", "30", 0.608, 0.117),
    ("DUE", 8, "OCSVM", "source", "300", 0.593, 0.124),
    ("DUE", 8, "OCSVM", "source", "todas", 0.594, 0.12),
    ("DUE", 8, "OCSVM", "target", "10", 0.559, 0.195),
    ("DUE", 8, "OCSVM", "target", "100", 0.511, 0.18),
    ("DUE", 8, "OCSVM", "target", "30", 0.552, 0.196),
    ("DUE", 8, "OCSVM", "target", "300", 0.515, 0.181),
    ("DUE", 8, "OCSVM", "target", "todas", 0.606, 0.273),
    ("DUE", 58, "IF", "source", "10", 0.556, 0.087),
    ("DUE", 58, "IF", "source", "100", 0.602, 0.111),
    ("DUE", 58, "IF", "source", "30", 0.586, 0.104),
    ("DUE", 58, "IF", "source", "300", 0.61, 0.113),
    ("DUE", 58, "IF", "source", "todas", 0.611, 0.115),
    ("DUE", 58, "IF", "target", "10", 0.49, 0.032),
    ("DUE", 58, "IF", "target", "100", 0.48, 0.038),
    ("DUE", 58, "IF", "target", "30", 0.486, 0.024),
    ("DUE", 58, "IF", "target", "300", 0.483, 0.046),
    ("DUE", 58, "IF", "target", "todas", 0.477, 0.045),
    ("DUE", 58, "LOF", "source", "10", 0.582, 0.1),
    ("DUE", 58, "LOF", "source", "100", 0.617, 0.117),
    ("DUE", 58, "LOF", "source", "30", 0.61, 0.122),
    ("DUE", 58, "LOF", "source", "300", 0.635, 0.113),
    ("DUE", 58, "LOF", "source", "todas", 0.688, 0.107),
    ("DUE", 58, "LOF", "target", "10", 0.566, 0.183),
    ("DUE", 58, "LOF", "target", "100", 0.541, 0.224),
    ("DUE", 58, "LOF", "target", "30", 0.559, 0.201),
    ("DUE", 58, "LOF", "target", "300", 0.525, 0.239),
    ("DUE", 58, "LOF", "target", "todas", 0.537, 0.239),
    ("DUE", 58, "OCSVM", "source", "10", 0.601, 0.117),
    ("DUE", 58, "OCSVM", "source", "100", 0.636, 0.143),
    ("DUE", 58, "OCSVM", "source", "30", 0.631, 0.132),
    ("DUE", 58, "OCSVM", "source", "300", 0.64, 0.151),
    ("DUE", 58, "OCSVM", "source", "todas", 0.641, 0.149),
    ("DUE", 58, "OCSVM", "target", "10", 0.497, 0.126),
    ("DUE", 58, "OCSVM", "target", "100", 0.493, 0.166),
    ("DUE", 58, "OCSVM", "target", "30", 0.478, 0.13),
    ("DUE", 58, "OCSVM", "target", "300", 0.516, 0.189),
    ("DUE", 58, "OCSVM", "target", "todas", 0.59, 0.263),
]
ORDEN_N = ["10", "30", "100", "300", "todas"]
df_curva = pd.DataFrame(CURVA, columns=["Dataset", "Variables", "Modelo", "Dominio", "Normales",
                                        "AUROC", "Desviación"])

st.title("Dónde buscar ventaja cuántica y cómo modificar los datasets")
st.caption(
    "Propuesta de trabajo para la fase de modelos de OHIKO. Parte de lo aprendido con los datos MIMII "
    "y de una línea base clásica calculada con los datos del proyecto. Documento de discusión: las "
    "decisiones finales corresponden al equipo."
)

tabs = st.tabs(["1. Planteamiento", "2. Dónde buscarla", "3. Línea base clásica",
                "4. Cómo modificar los datasets", "5. Comparación justa y plan"])

# ======================================================================================
with tabs[0]:
    st.header("Qué significa «ventaja cuántica» en OHIKO")
    st.markdown("""
Un modelo cuántico tiene **ventaja** sobre uno clásico cuando, en las mismas condiciones (mismos datos,
mismas variables, misma partición y misma métrica), consigue al menos una de estas cosas:

| Tipo de ventaja | Qué se compara | Ejemplo en OHIKO |
|---|---|---|
| **Mejor rendimiento** | AUROC con los mismos datos | Detectar mejor anomalías en una condición nueva (target) |
| **Igual rendimiento con menos datos** | Cuántos ejemplos normales hacen falta para llegar a un AUROC dado | Llegar al AUROC del clásico con 10 grabaciones en lugar de 1.000 |
| **Igual rendimiento con un modelo más pequeño** | Número de parámetros o de variables | Mismo AUROC con 8 variables que el clásico con 58 |
| **Mejor generalización** | Rendimiento en máquinas, variantes o condiciones no vistas | Mantener el AUROC al pasar de source a target o a una máquina nueva |
""")
    st.header("Punto de partida realista")
    st.markdown("""
- **No existe hoy una ventaja cuántica demostrada en problemas prácticos con datos clásicos.** El
  estudio de referencia sobre comparativas (Bowles, Ahmed y Schuld, 2024) evaluó muchos modelos
  cuánticos frente a clásicos bien ajustados y encontró que, en la mayoría de los casos, los clásicos
  igualan o superan a los cuánticos.
- Las ventajas demostradas en teoría se dan con datos construidos a propósito (por ejemplo, etiquetas
  generadas por un circuito cuántico), que no se parecen a los datos industriales.
- Por eso el objetivo de OHIKO (OE5) se plantea como **encontrar y medir en qué condiciones hay o no
  ventaja**, no como demostrar que la hay. Un resultado negativo bien medido también es un resultado.
""")
    st.header("Tipos de modelo cuántico que se podrían comparar")
    st.markdown("""
| Modelo | Idea desde cero | Equivalente clásico con el que se compara | Variables que admite hoy |
|---|---|---|---|
| **Kernel cuántico + One-Class SVM** | Cada grabación (sus variables) se codifica en el estado de unos qubits. La «similitud» entre dos grabaciones se mide comparando sus estados cuánticos. Esa similitud sustituye a la del kernel RBF en un One-Class SVM | One-Class SVM con kernel RBF | Una por qubit, aproximadamente (4–16) |
| **Autoencoder cuántico / circuito variacional** | Un circuito con parámetros ajustables aprende a comprimir y reconstruir las grabaciones normales; si una grabación se reconstruye mal, es anómala | Autoencoder clásico | 4–16 |
| **Tensor networks (inspirado en cuántica, OE4)** | Técnicas matemáticas de la física cuántica que se ejecutan en ordenadores normales; representan relaciones entre muchas variables de forma compacta | Modelos clásicos de una clase | Más que los anteriores |

**Consecuencia común:** hoy un modelo cuántico (simulado o en hardware real) trabaja con **pocas
variables** (del orden de una por qubit) y con un número limitado de ejemplos (en torno a 7.000 filas
como máximo en OHIKO). Por eso, antes de cualquier comparación, las 58 características deben
reducirse a 4–16 variables, y **el modelo clásico debe usar exactamente las mismas**.
""")

# ======================================================================================
with tabs[1]:
    st.header("Dónde tiene sentido buscarla")
    st.markdown("""
La ventaja solo puede aparecer **donde el modelo clásico no ha llegado ya a su techo**. Si un clásico
consigue un AUROC de 1,0, no hay margen. Los resultados obtenidos hasta ahora indican dónde hay
margen y dónde no:

| Situación | AUROC clásico actual | ¿Hay margen? |
|---|---|---|
| MIMII valve 0 dB, misma máquina (ID) en entrenamiento y test | 0,87–1,00 (una clase); 0,996–1,00 (supervisado) | **No.** Además, una sola variable ya separa (posible efecto de grabación) |
| MIMII, máquina (ID) no vista | 0,51–0,84 | **Sí** |
| MIMII-DUE / DG, condición conocida (source), un modelo por sección | 0,61–0,79 | **Sí** |
| MIMII-DUE / DG, condición nueva (target) | 0,48–0,69 | **Sí, el mayor** |
| MIMII-DUE / DG, anomalías no vistas (supervisado) | 0,69 (DUE); 0,84 (DG) | **Sí** |
""")
    st.header("Escenarios candidatos")
    st.markdown("""
| Escenario | Por qué podría ayudar un modelo cuántico | Objetivo de la memoria | Cómo se mide |
|---|---|---|---|
| **Pocos datos normales para entrenar** | Es la hipótesis más citada para kernels cuánticos: generalizar con pocas muestras | OE2 | Curva AUROC frente a nº de normales de entrenamiento |
| **Cambio de condición (source → target) con pocos ejemplos target** | Una representación que transfiera lo aprendido entre configuraciones | OE3 (riesgo R3) | AUROC en target con 0, 3 o 10 ejemplos target |
| **Máquina no vista** | Igual que el anterior, entre máquinas del mismo tipo | OE3 | AUROC dejando una ID fuera |
| **Anomalías sutiles o enmascaradas por ruido** | Un kernel con otra geometría puede separar patrones que el RBF no separa | OE5 | Curva AUROC frente a intensidad del defecto o frente a SNR |
| **Pocas variables** | Comparación en igualdad de condiciones con el tamaño que admite el hardware | OE1, OE4 | AUROC con 4, 8 y 16 variables |
| **Representación común de varias máquinas** | Un espacio latente compartido | OE1 | AUROC de un único modelo para varias máquinas |
""")
    st.info(
        "MIMII tal como está no sirve para buscar ventaja: el clásico ya está en su techo. Sí sirve "
        "MIMII en versiones más difíciles (máquina no vista, −6 dB, sin el efecto de grabación) y, sobre "
        "todo, MIMII-DUE y MIMII-DG."
    )

# ======================================================================================
with tabs[2]:
    st.header("Línea base clásica: ¿cuánto pierde el clásico con pocos datos?")
    st.markdown("""
Antes de probar un modelo cuántico hay que saber **qué tiene que mejorar**. Se ha calculado la curva
de aprendizaje de tres modelos clásicos de una clase con los datos de válvula de MIMII-DUE y
MIMII-DG:

- **Entrenamiento:** solo normales de la condición source, **un modelo por sección**, usando 10, 30,
  100, 300 o todas las grabaciones disponibles (unas 1.000 por sección en DUE y 990 en DG).
- **Test:** el test oficial (opción A1), evaluando por separado source y target.
- **Variables:** las 58 características estandarizadas, o reducidas a **8 con PCA** ajustada solo con
  el entrenamiento (el tamaño típico de un modelo cuántico).
- **Repeticiones:** 5 semillas; se muestra la media sobre secciones y semillas.
""")
    c1, c2, c3 = st.columns(3)
    ds_sel = c1.radio("Dataset", ["DG", "DUE"], horizontal=True, key="vc_ds")
    mod_sel = c2.radio("Modelo", ["OCSVM", "LOF", "IF"], horizontal=True, key="vc_mod",
                       help="OCSVM: One-Class SVM con kernel RBF. LOF: Local Outlier Factor. IF: Isolation Forest.")
    nv_sel = c3.radio("Variables", [58, 8], horizontal=True, key="vc_nv",
                      format_func=lambda v: "58 (todas)" if v == 58 else "8 (PCA)")
    sel = df_curva[(df_curva.Dataset == ds_sel) & (df_curva.Modelo == mod_sel) & (df_curva.Variables == nv_sel)]
    linea = alt.Chart(sel).mark_line(point=True).encode(
        x=alt.X("Normales:N", sort=ORDEN_N, title="Normales de entrenamiento por sección"),
        y=alt.Y("AUROC:Q", scale=alt.Scale(domain=[0.4, 0.9])),
        color=alt.Color("Dominio:N", scale=alt.Scale(domain=["source", "target"], range=["#4C78A8", "#E45756"])),
        tooltip=["Dominio", "Normales", "AUROC", "Desviación"],
    )
    azar = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[4, 4], color="#888").encode(y="y:Q")
    st.altair_chart((linea + azar).properties(
        height=320, title=f"{ds_sel} valve · {mod_sel} · {nv_sel} variables (línea discontinua: azar)"))

    st.subheader("Comparación de todas las configuraciones (todas las normales)")
    tabla = (df_curva[df_curva.Normales.isin(["10", "todas"])]
             .pivot_table(index=["Dataset", "Modelo", "Variables"], columns=["Dominio", "Normales"], values="AUROC")
             .round(3))
    tabla.columns = [f"{d} · {n} normales" for d, n in tabla.columns]
    st.dataframe(tabla.reset_index(), hide_index=True)

    st.subheader("Lectura de los resultados")
    st.markdown("""
1. **Hay que entrenar un modelo por sección.** Con las tres secciones mezcladas, los mismos modelos
   quedan entre 0,44 y 0,64: cada sección suena distinto y el modelo no sabe qué es normal en
   cada una. Separando por sección, el One-Class SVM llega a 0,79 en DG source.
2. **La curva es bastante plana.** Con solo 10 normales por sección, el One-Class SVM en DG source ya
   obtiene 0,74, frente a 0,79 con todas. El clásico pierde poco con pocos datos en source: el margen
   en el escenario «pocos datos» es pequeño.
3. **Target es donde el clásico falla.** En DG target se queda en 0,55–0,69 y en DUE target en
   0,48–0,59, aunque se entrene con todas las normales source: **más datos de source no resuelven el
   cambio de condición**. Es el escenario con más margen y conecta con OE3.
4. **Reducir a 8 variables cuesta poco.** En DG, el One-Class SVM pasa de 0,79 a 0,74 en source y de
   0,69 a 0,71 en target. Trabajar con el tamaño de un modelo cuántico es viable.
5. **La variación entre secciones es grande** (desviación típica de 0,1–0,2). En DUE, sección 02,
   target da valores por debajo de 0,5: las anomalías target parecen *más* normales que las normales
   target para un modelo entrenado en source. Hay que reportar siempre por sección y no solo la media.
""")
    st.caption("Script: scripts/curva_pocos_datos.py. Datos: data/audio_features_mimii_due.csv y "
               "data/audio_features_mimii_dg.csv (válvula).")

# ======================================================================================
with tabs[3]:
    st.header("Cómo modificar los datasets")
    st.markdown("""
La idea de Iker es construir **versiones semisintéticas**: partir de datos reales y cambiar de forma
controlada un factor (cantidad de datos, ruido, intensidad del defecto…). Así se puede trazar una
**curva** del rendimiento clásico y cuántico a lo largo de ese factor y ver si en alguna zona hay
diferencia. Hay dos niveles de modificación:

| Nivel | Qué se modifica | Ventaja | Inconveniente |
|---|---|---|---|
| **Tabla** | La tabla de 58 características (filas, columnas, particiones) | Rápido; no requiere los audios | Solo permite cambiar qué datos se usan, no el sonido |
| **Audio** | El .wav, antes de extraer las características | Realista y permite controlar el sonido (ruido, defectos) | Requiere los audios en local y volver a extraer las características; los audios nunca se suben al repositorio |
""")

    with st.expander("A. Menos datos de entrenamiento (tabla)", expanded=True):
        st.markdown("""
- **Qué se hace:** submuestrear las normales de entrenamiento (10, 30, 100, 300, todas), con varias
  semillas, manteniendo fijo el test.
- **Resultado:** curva AUROC frente a número de normales (como la de la pestaña 3).
- **Qué buscar:** que el modelo cuántico se mantenga con pocos datos mientras el clásico cae.
- **Situación:** ya existe la línea base clásica; el clásico cae poco en source, así que el margen
  está sobre todo en target.
""")
    with st.expander("B. Cambio de condición con pocos ejemplos target (tabla)", expanded=True):
        st.markdown("""
- **Qué se hace:** entrenar con source y evaluar en target, añadiendo 0, 3 o todos los ejemplos target
  disponibles por sección (3 en DUE, 10 en DG) para adaptar el modelo (umbral, desplazamiento o ajuste).
- **Importante:** evaluar source y target por separado (opción A1), para no introducir el atajo
  dominio-etiqueta de la opción A2.
- **Qué buscar:** mejor AUROC en target con los mismos pocos ejemplos.
""")
    with st.expander("C. Máquina no vista (tabla)", expanded=True):
        st.markdown("""
- **Qué se hace:** en MIMII, entrenar con las normales de 3 ID y evaluar en la cuarta.
- **Línea base clásica:** 0,51–0,84 según la ID (LOF).
- **Qué buscar:** una representación que generalice entre máquinas del mismo tipo.
""")
    with st.expander("D. Hacer MIMII más difícil (tabla y audio)", expanded=True):
        st.markdown("""
- **Quitar el posible efecto de grabación:** normalizar la intensidad de cada grabación antes de
  extraer las características, o eliminar `rms`, `rms_db` y `pico`, y medir cuánto cae el clásico.
  Si cae mucho, el problema que queda es más honesto.
- **Usar −6 dB** en lugar de 0 dB (ya previsto).
""")
    with st.expander("E. Anomalías semisintéticas con intensidad controlada (audio)", expanded=True):
        st.markdown("""
- **Qué se hace:** tomar grabaciones **normales** y añadirles un defecto artificial de intensidad
  graduable, como los de la guía de la página «Del audio a la tabla»: un tono nuevo (pieza que
  vibra), golpes extra, roce (energía en agudos) o modulación de amplitud (aspereza).
- **Parámetro:** intensidad del defecto, desde imperceptible hasta evidente (por ejemplo, de −30 a
  0 dB respecto a la señal).
- **Resultado:** curva AUROC frente a intensidad. La zona interesante es la intermedia, donde el
  clásico empieza a fallar.
- **Ventaja:** se conoce la verdad y se controla la dificultad.
- **Limitación:** son defectos artificiales; deben presentarse como análisis de sensibilidad, no como
  averías reales.
""")
    with st.expander("F. Más ruido de fondo (audio)", expanded=True):
        st.markdown("""
- **Qué se hace:** mezclar ruido de fábrica con una relación señal/ruido (SNR) controlada: +6, 0, −6,
  −10 y −15 dB. MIMII ya ofrece +6, 0 y −6 dB; los niveles más bajos se crearían.
- **Resultado:** curva AUROC frente a SNR.
""")
    with st.expander("G. Desequilibrio de clases (tabla)", expanded=True):
        st.markdown("""
- **Qué se hace:** variar la proporción de anomalías en el entrenamiento (1 %, 5 %, 10 %).
- **Solo afecta a los modelos supervisados**; los de una clase no usan anomalías al entrenar.
""")
    with st.expander("H. Menos variables (tabla)", expanded=True):
        st.markdown("""
- **Qué se hace:** reducir a 4, 8 y 16 variables mediante PCA o selección por importancia, **ajustadas
  solo con el entrenamiento**.
- **Paso obligatorio** antes de cualquier modelo cuántico; el clásico debe usar las mismas variables.
- **Situación:** con 8 variables (PCA), el clásico pierde poco en DG (pestaña 3).
""")
    with st.expander("I. Datos totalmente sintéticos (solo como control)", expanded=False):
        st.markdown("""
- Datos construidos para que un kernel cuántico gane (por ejemplo, etiquetas generadas con un circuito
  cuántico). Sirven para comprobar que la implementación cuántica funciona, pero **no dicen nada del
  caso industrial**.
""")

# ======================================================================================
with tabs[4]:
    st.header("Reglas para una comparación justa")
    st.markdown("""
| Regla | Por qué |
|---|---|
| Mismas variables, mismas particiones y misma métrica para clásico y cuántico | Si cambia algo más que el modelo, la diferencia no se puede atribuir al modelo |
| Clásicos fuertes y bien ajustados (One-Class SVM RBF, Isolation Forest, LOF, autoencoder; en supervisado, Random Forest o gradient boosting) | Comparar con un clásico débil produce ventajas aparentes |
| Mismo presupuesto de ajuste de hiperparámetros, sin mirar el test | Ajustar más uno que otro sesga el resultado |
| Varias semillas; media y dispersión | Con pocos datos, el resultado de una sola ejecución varía mucho |
| Resultados por sección y dominio, no solo la media | La variación entre secciones es grande |
| Curvas a lo largo del factor modificado | Una ventaja en un único punto no es concluyente |
| Anotar coste: qubits, profundidad del circuito, tiempo de simulación, tamaño de datos | La ventaja debe compensar el coste |
| Métricas: AUROC y, además, pAUC o recall con una tasa fija de falsas alarmas | En la industria importa detectar sin disparar falsas alarmas |
""")
    st.header("Orden de trabajo propuesto")
    st.markdown("""
1. **Reducción de variables (H)** a 4, 8 y 16, como paso previo común.
2. **Cambio de condición con pocos ejemplos target (B)** en DUE y DG: es donde el clásico falla más
   (pestaña 3) y conecta con OE3.
3. **Máquina no vista (C)** en MIMII.
4. **Pocos datos (A)** en source, aprovechando la línea base ya calculada.
5. **Anomalías semisintéticas con intensidad controlada (E)**, que requiere un script nuevo sobre los
   audios en local.
""")
    st.header("Preguntas abiertas para el equipo")
    st.markdown("""
- ¿Qué modelos cuánticos se probarán primero (kernel cuántico con One-Class SVM, autoencoder
  variacional, tensor networks)? De ello depende el número de variables.
- ¿Se aceptan anomalías semisintéticas como resultado o solo como análisis de sensibilidad?
- ¿Han encontrado Martín y Ander en la bibliografía escenarios concretos con ventaja reportada en
  detección de anomalías? Conviene alinear esta lista con su revisión.
- ¿Se incorpora Lenze-QI como dataset (caso HMLV real, ver página «Comparación con otros trabajos»)?
""")
    st.header("Referencias")
    st.markdown("""
- Bowles, J., Ahmed, S. y Schuld, M. (2024). *Better than classical? The subtle art of benchmarking
  quantum machine learning models.* [arXiv:2403.07059](https://arxiv.org/abs/2403.07059).
- Kölle, M. et al. (2023). *Towards efficient quantum anomaly detection: one-class SVMs using variable
  subsampling and randomized measurements.* [arXiv:2312.09174](https://arxiv.org/abs/2312.09174).
- Resultados propios: scripts `comprobaciones_rapidas.py`, `supervisado_vs_anomalias.py` y
  `curva_pocos_datos.py`.
""")
