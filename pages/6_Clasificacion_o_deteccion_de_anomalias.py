"""Página 6 · ¿Clasificación supervisada o detección de anomalías?"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Clasificación o detección de anomalías", layout="wide")

DATA = Path(__file__).resolve().parent.parent / "data"
RESUMEN = DATA / "supervisado_vs_anomalias_resumen.csv"
COLOR_TIPO = alt.Scale(domain=["Supervisado", "Una clase"], range=["#4C78A8", "#F58518"])
NOMBRE_EXP = {"anomalias_conocidas": "Anomalías conocidas",
              "anomalias_no_vistas": "Anomalías no vistas"}
NOMBRE_TIPO = {"supervisado": "Supervisado", "una_clase": "Una clase"}


def coma(x, d=2):
    return "" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")


@st.cache_data
def cargar(mtime):
    r = pd.read_csv(RESUMEN)
    r["Experimento"] = r["experimento"].map(NOMBRE_EXP).fillna(r["experimento"])
    r["Tipo"] = r["tipo"].map(NOMBRE_TIPO).fillna(r["tipo"])
    return r


st.title("¿Clasificación supervisada o detección de anomalías?")
st.caption("Si es adecuado tratar como clasificación unos datos publicados para detección de "
           "anomalías, qué limitaciones tiene y qué indican la literatura y los datos del "
           "proyecto.")

st.header("La pregunta")
st.markdown("""
MIMII-DUE y MIMII-DG se publicaron para detección de anomalías no supervisada: su entrenamiento
oficial solo contiene grabaciones normales. El test diagnóstico del equipo, en cambio, es de
clasificación supervisada y necesita ejemplos normales y anómalos para entrenar. Esta página
analiza si es adecuado tratar estos datos como un problema de clasificación y qué implica
hacerlo.
""")

st.header("Resumen")
st.markdown("""
- Tratar los datos como clasificación supervisada es un punto de partida legítimo y habitual.
  Además, sirve como diagnóstico: indica cuánta información separa normales y anómalas cuando se
  dispone de ejemplos de ambas.
- El desbalanceo de clases no impide la clasificación. Se compensa con pesos por clase y con
  métricas adecuadas, como ya hace el test diagnóstico.
- La limitación real es otra: un clasificador supervisado aprende las anomalías que ha visto. Si
  en uso aparecen averías distintas, su rendimiento puede caer, mientras que un detector entrenado
  solo con normales no depende de haberlas visto.
- Por tanto, el resultado supervisado debe interpretarse como una cota optimista, no como el
  rendimiento esperado en una planta. Para el objetivo OE2 del proyecto (aprender patrones de
  normalidad), el planteamiento natural es la detección de anomalías.
- Propuesta: mantener la clasificación como primer paso y compararla, con las mismas variables,
  con detectores de una clase.
""")

st.header("Los enfoques")
st.dataframe(pd.DataFrame({
    "": ["Con qué aprende", "Qué aprende", "Qué devuelve", "Ejemplos clásicos",
         "Equivalente cuántico", "Supuesto clave"],
    "Clasificación supervisada": [
        "Ejemplos normales y anómalos, etiquetados",
        "La frontera entre las dos clases que ha visto",
        "Probabilidad de ser anómala",
        "Regresión logística, SVM, Random Forest, XGBoost",
        "QSVM, clasificador variacional (VQC)",
        "Las anomalías futuras se parecen a las de entrenamiento"],
    "Detección de anomalías (una clase)": [
        "Solo ejemplos normales",
        "Cómo es lo normal; lo que se aleja se considera anómalo",
        "Puntuación de rareza",
        "One-Class SVM, Isolation Forest, LOF, autoencoder",
        "One-class QSVM, autoencoder cuántico",
        "Lo normal está bien representado en el entrenamiento"],
    "Semisupervisada": [
        "Muchos normales y unas pocas anomalías etiquetadas",
        "Lo normal, ajustado con las anomalías conocidas",
        "Puntuación de rareza",
        "Deep SAD, SSAD",
        "Variantes híbridas",
        "Ambos, en menor grado"],
}), hide_index=True)

st.header("Condiciones que necesita la clasificación")
st.markdown("""
**Clases desbalanceadas: no son un impedimento.** Un 8 % o un 14 % de anómalas es un desbalanceo
moderado. Se trata con pesos por clase (`class_weight="balanced"`), que dan más importancia a
cada anómala durante el entrenamiento, y con métricas que no se dejan engañar por la clase
mayoritaria: la AUPRC, cuyo valor al azar es la prevalencia, y la tasa de detección a un nivel
fijo de falsas alarmas. El test diagnóstico ya aplica ambas medidas, y en el CSE-CIC-IDS2018 se
trabajó con proporciones similares.

**Ejemplos etiquetados de las dos clases: se cumple.** MIMII incluye las anómalas etiquetadas, y
en MIMII-DUE y MIMII-DG se encuentran en la prueba oficial. Basta con rehacer la partición
(página «Preparar los datos para el test»).

**Que las anomalías de entrenamiento representen a las futuras: es la condición determinante.**
En MIMII las averías se provocaron deliberadamente y son de pocos tipos (en la válvula,
contaminación). Un clasificador entrenado con ellas aprende a reconocer esos tipos concretos. En
una planta real las averías son escasas, variadas y a menudo nuevas. Por esta razón los retos
DCASE plantean la tarea como no supervisada: reunir anomalías reales es costoso y, en
mantenimiento de máquinas, puede requerir dañarlas.
""")

st.header("Qué dice la literatura")
st.markdown("""
- **Görnitz et al. (2013), «Toward Supervised Anomaly Detection», JAIR.** Cuando las anomalías
  de prueba proceden de la misma distribución que las de entrenamiento, los métodos supervisados
  superan claramente al no supervisado. Cuando aparecen tipos de anomalía no vistos, los métodos
  basados en un clasificador supervisado no son capaces de detectar los grupos de anomalías
  nuevos, y el detector no supervisado los supera.
- **Han et al. (2022), ADBench, NeurIPS.** Es la mayor comparativa pública (57 conjuntos de
  datos, 30 algoritmos). Con muy pocas anomalías etiquetadas (1 %), los métodos semisupervisados
  ya superan al mejor no supervisado; los totalmente supervisados necesitan alrededor de un 10 %.
  Entre los que usan etiquetas, los conjuntos de árboles (XGBoost, CatBoost) obtienen buenos
  resultados. Los autores advierten de que los métodos supervisados quedan limitados ante tipos
  de anomalía desconocidos.
- **Primus et al. (2020), DCASE 2020.** Plantean la detección de sonidos anómalos como
  clasificación binaria, pero en lugar de anomalías reales usan como clase negativa sonidos de
  otras máquinas («proxy outliers»). Obtuvieron el tercer puesto del reto. Muestra que el enfoque
  de clasificación se utiliza en este campo, aunque evitando depender de anomalías reales.
""")

st.header("Valoración")
st.markdown("""
Las dos posiciones son compatibles y cada una tiene parte de razón.

- **Empezar por la clasificación es razonable.** Es el planteamiento más sencillo y el que cubre
  el test diagnóstico. Además, proporciona una cota superior útil: si un clasificador que conoce
  ejemplos de las averías no logra separarlas de lo normal, es poco probable que lo consiga un
  detector que no las ha visto. Para descartar conjuntos sin señal, la clasificación es suficiente.
- **El resultado supervisado es optimista.** Mide lo bien que se reconocen averías conocidas, no
  lo bien que se detectarían averías nuevas en una planta.
- **El objetivo del proyecto apunta a la detección de anomalías.** El objetivo OE2 de la memoria
  es aprender patrones de normalidad en escenarios de datos limitados, y el OE3 es generalizar
  entre configuraciones. Ambos encajan con modelos de una clase.
- **El desbalanceo no es el argumento.** La objeción a la clasificación no debe basarse en el
  desbalanceo, que tiene solución conocida, sino en la representatividad de las anomalías.
""")

# --------------------------------------------------------------------------- experimento
st.header("Comprobación con los datos del proyecto")
st.markdown("""
El script `scripts/supervisado_vs_anomalias.py` compara los dos enfoques con las mismas 58
variables, las mismas grabaciones normales y la misma evaluación.

- **Supervisados:** regresión logística, Random Forest y HistGradientBoosting, con pesos por
  clase.
- **De una clase:** Isolation Forest, One-Class SVM y LOF, entrenados solo con normales.
""")
st.dataframe(pd.DataFrame({
    "Experimento": ["Anomalías conocidas", "Anomalías no vistas"],
    "Cómo se reparte": [
        "70 % entrenamiento y 30 % evaluación, estratificado por etiqueta, grupo (ID o sección) "
        "y dominio. Cinco repeticiones.",
        "Para cada grupo (cada ID de válvula en MIMII, cada sección en MIMII-DUE y MIMII-DG) se "
        "retiran del entrenamiento todas sus anomalías. Se evalúa con ellas y con el 30 % de las "
        "normales de ese grupo."],
    "Qué mide": [
        "El rendimiento cuando las averías de evaluación son del mismo tipo y contexto que las "
        "de entrenamiento: el escenario del test diagnóstico.",
        "El rendimiento cuando la avería aparece en un contexto que el clasificador no ha visto. "
        "Aproxima el escenario de una planta."],
}), hide_index=True)
st.caption("Limitación: los conjuntos no indican el tipo de avería de cada grabación, así que "
           "«no vista» significa «de otra válvula o de otra sección», no «de otro tipo de "
           "avería». La prueba es, por tanto, menos exigente que un caso real.")

st.subheader("Cómo interpretar los resultados")
st.markdown("""
- Si los supervisados superan con claridad a los de una clase en los dos experimentos, la
  clasificación aprovecha información útil incluso fuera de su contexto y es un buen punto de
  partida también para el modelado.
- Si los supervisados caen mucho al pasar a anomalías no vistas y se acercan a los de una clase o
  quedan por debajo, su ventaja depende de conocer las averías, y conviene trabajar en paralelo
  con detección de anomalías.
- En MIMII-DUE y MIMII-DG se muestra además el AUROC dentro de source y dentro de target, para
  comprobar que la ventaja supervisada no procede del dominio.
""")

st.subheader("Resultados")
if not RESUMEN.exists():
    st.info("Los resultados aparecerán aquí cuando se ejecute "
            "`python scripts/supervisado_vs_anomalias.py` y se suba "
            "`data/supervisado_vs_anomalias_resumen.csv`.")
else:
    r = cargar(RESUMEN.stat().st_mtime)
    c1, c2 = st.columns(2)
    ds = c1.selectbox("Conjunto", sorted(r["dataset"].unique()))
    maqs = sorted(r.loc[r["dataset"] == ds, "maquina"].unique())
    maq = c2.selectbox("Máquina", maqs, index=maqs.index("valve") if "valve" in maqs else 0)
    d = r[(r["dataset"] == ds) & (r["maquina"] == maq)].copy()

    barras = alt.Chart(d).mark_bar().encode(
        x=alt.X("modelo:N", title=None, sort=alt.EncodingSortField("tipo")),
        y=alt.Y("auroc:Q", title="AUROC medio", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Tipo:N", scale=COLOR_TIPO),
        tooltip=["Experimento", "Tipo", "modelo", alt.Tooltip("auroc:Q", format=".3f"),
                 alt.Tooltip("auroc_std:Q", format=".3f", title="Desviación"),
                 alt.Tooltip("auprc:Q", format=".3f"),
                 alt.Tooltip("prevalencia:Q", format=".3f")],
    )
    azar = alt.Chart(d).mark_rule(strokeDash=[4, 4], color="gray").encode(y=alt.datum(0.5))
    st.altair_chart((barras + azar).properties(width=320, height=300).facet(
        column=alt.Column("Experimento:N", title=None,
                          sort=["Anomalías conocidas", "Anomalías no vistas"])))
    st.caption("La línea discontinua marca 0,5, el valor de un modelo que acierta al azar.")

    # Resumen numérico generado a partir de los resultados
    med = d.groupby(["Experimento", "Tipo"])["auroc"].mean().unstack()
    if {"Supervisado", "Una clase"} <= set(med.columns):
        frases = []
        for exp in ["Anomalías conocidas", "Anomalías no vistas"]:
            if exp in med.index:
                s, u = med.loc[exp, "Supervisado"], med.loc[exp, "Una clase"]
                frases.append(f"- **{exp}:** AUROC medio de {coma(s)} en los supervisados y de "
                              f"{coma(u)} en los de una clase (diferencia de {coma(s - u)}).")
        if len(frases) == 2:
            caida = (med.loc["Anomalías conocidas", "Supervisado"]
                     - med.loc["Anomalías no vistas", "Supervisado"])
            frases.append(f"- Los supervisados pierden {coma(caida)} de AUROC al pasar de "
                          "anomalías conocidas a no vistas.")
        st.markdown("\n".join(frases))

    tabla = d[["Experimento", "Tipo", "modelo", "auroc", "auroc_std", "auprc", "prevalencia",
               "auroc_source", "auroc_target"]].sort_values(["Experimento", "Tipo", "modelo"])
    if tabla[["auroc_source", "auroc_target"]].isna().all().all():
        tabla = tabla.drop(columns=["auroc_source", "auroc_target"])
    st.dataframe(tabla.rename(columns={
        "modelo": "Modelo", "auroc": "AUROC", "auroc_std": "Desviación", "auprc": "AUPRC",
        "prevalencia": "AUPRC al azar (prevalencia)", "auroc_source": "AUROC en source",
        "auroc_target": "AUROC en target"}).round(3), hide_index=True)
    st.caption("Fuente: data/supervisado_vs_anomalias_resumen.csv (media de las repeticiones).")

st.subheader("Conclusión (válvula, ejecución del 15/12/2026)")
st.markdown("""
- **Con anomalías conocidas, la clasificación supervisada supera claramente a la detección de una
  clase.** El mejor supervisado (HistGradientBoosting) obtiene un AUROC de 0,96 en MIMII-DG y de
  0,94 en MIMII-DUE, frente a un máximo de 0,63 y 0,65 de los modelos de una clase (LOF).
- **La ventaja supervisada no procede del dominio.** Medido por separado dentro de cada dominio,
  el mejor supervisado mantiene AUROC de 0,94 (source) y 0,98 (target) en MIMII-DG, y de 0,91 y
  0,92 en MIMII-DUE. El modelo detecta la avería, no la condición de grabación.
- **Con anomalías no vistas, los supervisados pierden una parte importante de su ventaja.** En
  MIMII-DG el mejor baja de 0,96 a 0,84; en MIMII-DUE, de 0,94 a 0,70, muy cerca del mejor modelo
  de una clase (0,65). Su rendimiento depende, por tanto, de haber visto averías del mismo
  contexto, tal como describe la literatura.
- **Los modelos de una clase rinden poco con estas variables** (AUROC entre 0,50 y 0,65, sin
  apenas diferencia entre anomalías conocidas y no vistas, como corresponde a modelos que no
  usan anomalías). Es un rango similar al del modelo de referencia publicado para la válvula
  (0,53 a 0,67), lo que indica que la detección de una clase necesitará mejores variables o
  modelos más elaborados.

En conjunto, los datos respaldan las dos posiciones: la clasificación supervisada es un
diagnóstico válido y muestra que las variables contienen información sobre la avería, pero sus
resultados son una cota optimista que no se mantiene ante anomalías de un contexto no visto. Por
ello se recomienda conservar el test supervisado como filtro y desarrollar en paralelo la línea
de detección de anomalías.
""")
st.caption("Pendiente: repetir con MIMII válvula a 0 dB cuando exista audio_features_mimii.csv.")

st.header("Propuesta de trabajo")
st.markdown("""
1. Mantener el test diagnóstico supervisado como filtro: descarta conjuntos sin señal o
   triviales.
2. Presentar sus resultados como cota superior, junto con los de los modelos de una clase.
3. Para la fase de modelado, plantear las dos líneas en paralelo: QSVM frente a SVM
   (clasificación), y one-class QSVM o autoencoder cuántico frente a One-Class SVM, Isolation
   Forest o autoencoder (detección de anomalías).
4. Decidir con el equipo cuál es el objetivo principal del modelo final, a la vista de los
   resultados de esta página.
""")

st.divider()
st.caption(
    "Fuentes: Görnitz, Kloft, Rieck y Brefeld (2013), Toward Supervised Anomaly Detection, JAIR · "
    "Han et al. (2022), ADBench: Anomaly Detection Benchmark, NeurIPS Datasets and Benchmarks · "
    "Primus et al. (2020), Anomalous Sound Detection as a Simple Binary Classification Problem "
    "with Careful Selection of Proxy Outlier Examples, DCASE 2020 · DCASE 2022 Task 2 · "
    "Memoria del proyecto OHIKO (OE2 y OE3).")
