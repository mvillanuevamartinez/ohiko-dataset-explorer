"""OHIKO · Comparación de nuestro planteamiento con otros trabajos.

Una pestaña por trabajo y una pestaña final de comparación. Para añadir un trabajo nuevo:
crear su pestaña siguiendo la misma estructura (datos, procesado, características, modelos,
resultados, lecciones) y añadir su columna en TABLA_COMPARATIVA.
Solo usa pandas, streamlit y altair (compatible con Streamlit Cloud).
"""
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="OHIKO | Comparación con otros trabajos", page_icon="🔊", layout="wide")

st.title("Comparación con otros trabajos")
st.caption(
    "Cómo obtienen y procesan los datos, qué características calculan, qué modelos utilizan y qué "
    "resultados obtienen otros trabajos, frente al planteamiento de OHIKO. Fuentes: página «Revisión "
    "bibliográfica» (fichas E01, E05, E17 y B01–B03), artículos originales y resultados propios "
    "(scripts extract_audio_features.py, supervisado_vs_anomalias.py y comprobaciones_rapidas.py)."
)

# --------------------------------------------------------------------------------------
# Tabla comparativa (una columna por trabajo; añadir columnas para trabajos nuevos)
# --------------------------------------------------------------------------------------
TABLA_COMPARATIVA = pd.DataFrame(
    {
        "Aspecto": [
            "Máquina", "Tipo de anomalía", "Origen de las etiquetas", "Sensor y canales",
            "Frecuencia de muestreo", "Rango de frecuencias usado", "Duración por registro",
            "Nº de registros", "Entrenamiento", "Características ya calculadas en el dataset",
            "Representación", "Variables por registro", "Tramas", "Metadatos de la máquina",
            "Tipo de modelo", "Modelos", "Métrica", "Mejor resultado publicado",
            "Encaje con QML (pocas variables)",
        ],
        "OHIKO (MIMII, MIMII-DUE, MIMII-DG)": [
            "Válvula (también ventilador, bomba, guía, engranajes, rodamiento)",
            "Averías provocadas a propósito (contaminación, fugas…)",
            "Conocidas por diseño del experimento",
            "Micrófono circular de 8 canales; se usa el canal 0",
            "16 kHz", "0–8.000 Hz (límite de Nyquist)", "10 s",
            "4.170 (MIMII valve 0 dB); valve: ≈ 4.200 (DUE) y ≈ 3.600 (DG)",
            "MIMII: normales y anómalas mezcladas; DUE/DG: solo normales",
            "No: se calculan con extract_audio_features.py",
            "58 medidas diseñadas a mano", "58", "1.024 / 512 muestras (64 / 32 ms)",
            "Sección y dominio (DUE/DG); atributos en DG", "Supervisado y de una clase",
            "Random Forest, gradient boosting, Isolation Forest, LOF, One-Class SVM", "AUROC",
            "Ver pestaña «OHIKO»", "Sí, con reducción a 4–16 variables",
        ],
        "Lenze-QI (E17)": [
            "Motorreductor (motor + caja de engranajes), 700 variantes",
            "Defectos reales de producción",
            "Escucha experta, 4 niveles de calidad (subjetivas)",
            "Cámara acústica de 64 micrófonos combinados en 1 canal",
            "50 kHz (remuestreo a 16 kHz para el AE-GAN)",
            "Sobre todo 800–5.100 Hz", "5,24 s",
            "5.771 públicos (6.176 en el artículo)", "Solo normales (4.195)",
            "Sí: Original_Features.csv (22 variables)",
            "Medidas dirigidas (envolvente, psicoacústica) + aprendidas (AE-GAN)", "22",
            "Variables: 16 ms en el AE-GAN; 200 / 100 ms en la rugosidad",
            "Sí: velocidades de ejes, engrane y configuración", "Una clase",
            "GMM, IF, One-Class SVM, LOF, BRM, KNN y Conditional Isolation Forest", "AUROC",
            "90,4 % (ensemble + CIF)", "Sí: ya son 22 variables",
        ],
        "DCASE / MIMII-DUE (B01–B03, E05)": [
            "Las de MIMII-DUE / DG y ToyADMOS", "Averías provocadas", "Por diseño",
            "1 canal", "16 kHz", "0–8.000 Hz", "10 s", "Los del reto",
            "Solo normales", "No", "Espectrograma log-Mel (128 bandas) + red neuronal",
            "Cientos a miles", "1.024 / 512 muestras", "Sección y dominio",
            "Una clase", "Autoencoder; ResNet/MobileNet con AdaCos + GMM u OCSVM",
            "AUROC y pAUC", "Variable según máquina", "No sin comprimir",
        ],
        "Inverse-Mel (E01)": [
            "MIMII (valve, pump, fan, slider)", "Averías provocadas", "Por diseño",
            "1 canal", "16 kHz", "0–8.000 Hz, con más resolución en agudos", "10 s",
            "Los de MIMII", "Solo normales", "No", "Espectrograma inverse-Mel + autoencoder",
            "Miles", "Similar a DCASE", "No", "Una clase", "Autoencoder",
            "AUROC", "≈ 10 % relativo mejor que Mel en válvulas", "No sin comprimir",
        ],
    }
)

tabs = st.tabs(["Comparación", "OHIKO (nuestro enfoque)", "Lenze-QI (paper)",
                "DCASE e inverse-Mel"])

# ======================================================================================
# Pestaña 1 · Comparación
# ======================================================================================
with tabs[0]:
    st.header("Conclusiones principales")
    st.markdown("""
1. **El procesado de OHIKO es estándar.** Usa las mismas tramas (1.024 muestras con salto de 512 a
   16 kHz) que los sistemas de referencia de DCASE y los trabajos sobre MIMII-DUE. La diferencia está
   en el paso siguiente: OHIKO resume cada grabación en 58 medidas; DCASE conserva el espectrograma
   completo y deja que una red decida qué es relevante.
2. **Dos familias de representación.** (a) Medidas diseñadas a mano y resumidas en pocos números
   (OHIKO, 16 de las 22 de Lenze-QI). (b) Espectrograma + red neuronal (DCASE, E01, 6 de las 22 de
   Lenze-QI). Para QML solo la familia (a), o una red que comprima mucho, produce un número de
   variables manejable.
3. **Lenze-QI usa menos variables pero más dirigidas al mecanismo.** Aprovecha que conoce las
   velocidades de los ejes y las frecuencias de engrane, y mide energía exactamente en esas
   frecuencias. MIMII no ofrece esa información. Tres ideas suyas no están en OHIKO: **rugosidad**,
   **espectro de la envolvente** (ritmo de los golpes) y **prominencia de tonos**.
4. **Frecuencias altas.** Lenze-QI graba a 50 kHz porque es la frecuencia de su cámara acústica,
   pero sus características se calculan sobre todo entre 800 y 5.100 Hz y su red trabaja a 16 kHz:
   **no aprovecha lo que hay por encima de 8 kHz**. En válvulas, en cambio, E01 encuentra la
   información útil en los agudos del rango 0–8 kHz, y en MIMII la banda 7,5–8 kHz es de las que más
   separan. No hay evidencia de que haga falta más de 8 kHz, pero tampoco puede descartarse:
   la información por encima de 8 kHz no existe en MIMII.
5. **Los resultados no son comparables entre trabajos** (máquinas, etiquetas y particiones
   distintas). Sí lo son las lecciones de método: entrenar solo con normales, evaluar con AUROC,
   separar por máquina o variante, y tener en cuenta la configuración del producto.
""")

    st.header("Tabla comparativa")
    st.dataframe(TABLA_COMPARATIVA, hide_index=True, height=720)

    st.header("Qué aspectos son comunes y cuáles cambian")
    st.markdown("""
| Paso | Común a todos | Cambia entre trabajos |
|---|---|---|
| Adquisición | Micrófono, un canal final, registros de pocos segundos | Frecuencia de muestreo (16 frente a 50 kHz), entorno (laboratorio con ruido añadido frente a fábrica real) |
| Etiquetas | Normal frente a anómalo | Averías provocadas (MIMII) frente a calidad juzgada por expertos (Lenze-QI) |
| Partición | Entrenamiento solo con normales (salvo el uso supervisado de MIMII) | Cómo se separan máquinas, variantes y condiciones |
| Procesado | Tramas cortas + FFT | Escala de frecuencias (lineal, Mel, inverse-Mel, bandas críticas del oído), filtros por banda |
| Características | Resumen por grabación | Cuántas (22, 58, miles) y si se diseñan o se aprenden |
| Modelo | Detección de anomalías de una clase | Modelos clásicos sobre variables frente a redes sobre espectrogramas |
| Evaluación | AUROC | pAUC (DCASE), varias semillas (Lenze-QI) |
""")

    st.header("Lecciones para OHIKO")
    st.markdown("""
| Lección | De dónde | Acción propuesta | Prioridad |
|---|---|---|---|
| Mantener las 58 características como base | Coinciden con la práctica de DCASE y son interpretables | Ninguna antes de la reunión | Alta |
| Añadir 4–5 variables dirigidas: espectro de la envolvente, rugosidad aproximada, prominencia del tono principal | Lenze-QI | Probar si mejoran los modelos de una clase en DUE y DG | Media |
| Reducir a 4–16 variables antes de QML (selección o PCA, solo con entrenamiento) | Requisito de QML; Lenze-QI funciona con 22 | Comparar rendimiento con 58 frente a reducido | Alta |
| Separar por máquina o variante al evaluar | Lenze-QI (dos sentidos de giro del mismo motor); en OHIKO, ID en MIMII | Ya se hace en «anomalías y máquinas no vistas» | Alta |
| Usar la configuración del producto sin confundir «variante rara» con «anomalía» | Conditional Isolation Forest (Lenze-QI) | Equivale a usar sección y dominio en DUE/DG; conecta con OE3 | Media |
| Tener en cuenta la frecuencia de muestreo al elegir datasets | Lenze-QI (50 kHz), E01 (agudos en válvulas) | Criterio de selección de datasets | Media |
| Complementar el AUROC con una métrica cercana a la decisión industrial (pAUC o recall con una tasa fija de falsas alarmas) | DCASE (pAUC); práctica industrial | Añadir a la evaluación de los experimentos | Media |
| Considerar Lenze-QI como dataset candidato | Caso HMLV real, 5.771 registros (cabe en el límite de ≈ 7.000), 22 variables ya calculadas | Valorar con el equipo; la licencia y el uso deben revisarse | Media |
""")

# ======================================================================================
# Pestaña 2 · OHIKO
# ======================================================================================
with tabs[1]:
    st.header("OHIKO: planteamiento actual")
    st.subheader("Datos")
    st.markdown("""
- **Datasets:** MIMII (válvula, 0 dB), MIMII-DUE y MIMII-DG (válvula). Grabaciones en laboratorio de
  Hitachi con ruido de fábrica añadido a distintos niveles (+6, 0 y −6 dB en MIMII).
- **Sensor:** micrófono circular de 8 canales; se usa el canal 0. Frecuencia de muestreo de 16 kHz,
  registros de 10 s (160.000 muestras).
- **Etiquetas:** averías provocadas a propósito; se conoce qué grabación es anómala por diseño.
- **Particiones:** MIMII no trae partición oficial; DUE y DG traen entrenamiento solo con normales
  (source y unas pocas target) y test 50/50 por dominio y sección.
- **No se dispone de grabaciones propias:** OHIKO trabaja únicamente con datasets públicos.
""")
    st.subheader("Procesado y características")
    st.markdown("""
Tramas de 1.024 muestras con salto de 512, ventana de Hann, FFT, espectro medio (Welch) y cálculo
por trama. Resultado: **58 características por grabación** (detalle en la página «Del audio a la
tabla»):

| Familia | Nº | Qué describe |
|---|---|---|
| Forma de onda | 9 | Intensidad, picos, golpes, regularidad |
| Forma del espectro | 7 | Grave o agudo, dispersión, tonos frente a ruido, cambios entre tramas |
| Bandas lineales de 500 Hz | 16 | Reparto de la energía de 0 a 8.000 Hz |
| MFCC | 26 | Timbre: forma general del espectro y su variación |
""")
    st.subheader("Modelos y resultados propios")
    res = pd.DataFrame([
        ["MIMII valve 0 dB", "Mejor variable sola, todas las ID juntas", "0,785 (mfcc_09_std)"],
        ["MIMII valve 0 dB", "Mejor variable sola, dentro de cada ID", "0,91–1,00"],
        ["MIMII valve 0 dB", "Supervisado (Random Forest) por ID", "0,996–1,00"],
        ["MIMII valve 0 dB", "Una clase (LOF) por ID", "0,87–1,00"],
        ["MIMII valve 0 dB", "Una clase, máquina (ID) no vista", "0,51–0,84"],
        ["MIMII-DUE valve (A1)", "Mejor variable sola, por dominio", "0,70–0,72"],
        ["MIMII-DG valve (A1)", "Mejor variable sola, por dominio", "0,73–0,76"],
        ["MIMII-DUE / DG", "Supervisado, anomalías conocidas / no vistas", "0,94 / 0,69 (DUE); 0,96 / 0,84 (DG)"],
        ["MIMII-DUE / DG", "Una clase", "0,50–0,65"],
    ], columns=["Dataset", "Prueba", "AUROC"])
    st.dataframe(res, hide_index=True)
    st.markdown("""
**Lectura.** En MIMII, dentro de cada máquina, una sola variable (por ejemplo `rms` en id_00 o
`pico` en id_02) ya separa normal de anómalo. Las variables cambian de forma ordenada con el número
de fichero y los anómalos de id_00 son más débiles y muy homogéneos, lo que apunta a diferencias en
las condiciones de grabación de las anomalías y no solo a la avería. La hipótesis está pendiente de
confirmar. DUE y DG son claramente más difíciles y no presentan un atajo de una sola variable en la
opción A1.
""")

# ======================================================================================
# Pestaña 3 · Lenze-QI
# ======================================================================================
with tabs[2]:
    st.header("Lenze-QI: inspección acústica de motorreductores (E17)")
    st.caption("Wißbrock et al., 2025, Applied Acoustics. Detalle completo en la página «Revisión bibliográfica».")

    st.subheader("1. Cómo obtienen los datos")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Frecuencia de muestreo", "50 kHz")
    c2.metric("Duración", "5,24 s")
    c3.metric("Canales finales", "1")
    c4.metric("Variantes de producto", "700")
    st.markdown("""
- **Dónde:** línea de producción real de Lenze (caso HMLV: muchas variantes, pocas unidades de cada
  una), con ruido de fábrica real (herramientas, ventilación, conversaciones).
- **Cómo:** cámara acústica SoundCam de 64 micrófonos que combina todo en **un solo canal
  focalizado** sobre el motorreductor. Cada motor se graba a velocidad nominal en los dos sentidos de
  giro.
- **Etiquetas:** juicio auditivo de expertos en 4 niveles (0 claramente normal, 1 leve duda normal,
  2 leve duda anómalo, 3 claramente anómalo). Son **subjetivas**, con ambigüedad entre 1 y 2.
- **Versión pública:** 5.771 registros (4.195 normales de entrenamiento; test con 1.256 normales y 320
  anómalos), `Meta_Data.csv` con velocidades de ejes, frecuencias de engrane y configuración
  anonimizada, y `Original_Features.csv` con las 22 variables ya calculadas. Audios aparte (≈ 11,5 GB).
""")

    st.subheader("2. Qué miden y cómo lo procesan")
    st.markdown("""
| Familia | Nº | Procesado | Qué capta | Equivalente en OHIKO |
|---|---|---|---|---|
| Envolvente logarítmica | 8 | Filtro 1.600–5.100 Hz → envolvente → log → FFT de la envolvente → amplitud en 6 frecuencias mecánicas (armónicos de ejes, engrane); form factor y varianza tras filtrar 800–5.100 Hz | Golpes periódicos de dientes de engranaje | Parcial: `curtosis`, `factor_cresta`, `rms_tramas_cv` detectan golpes, pero no su periodicidad |
| Psicoacústica | 8 | Loudness, roughness (ventanas 200 / 100 ms), sharpness y tonality como series temporales, resumidas con estadísticos de su FFT | Cómo percibe el sonido el oído humano | Loudness ≈ `rms_db` sin ponderar; sharpness ≈ `centroide_hz`; tonality ≈ `planitud`; **roughness: ninguno** |
| AE-GAN optimizado | 6 | Remuestreo a 16 kHz → log-Mel 32 bandas (16 ms, salto 8 ms) → autoencoder + discriminador → errores de reconstrucción y distancias en embeddings | Cómo de «raro» le parece el sonido a una red entrenada con normales | Ninguno (son ya puntuaciones de anomalía) |
""")
    st.markdown("""
**Sobre la frecuencia de muestreo.** Los 50 kHz son una característica del equipo de grabación. Las
variables de envolvente y psicoacústica se calculan sobre bandas de 800 a 5.100 Hz y el AE-GAN
trabaja a 16 kHz (máximo 8 kHz). Por tanto, en este trabajo **la información útil para motorreductores
está por debajo de unos 5 kHz** y no se explota lo que hay por encima de 8 kHz. No es un argumento
a favor de muestrear más alto, sino de **filtrar la banda donde actúa el mecanismo**.
""")

    st.subheader("3. Modelos")
    st.markdown("""
- **Tarea:** detección de anomalías de una clase (entrenamiento solo con normales), con el objetivo
  de generalizar a variantes poco vistas o nunca vistas.
- **Detectores comparados:** GMM, Isolation Forest, One-Class SVM, LOF, Bagging Random Miner y KNN,
  con normalización min-max.
- **Aportación:** **Conditional Isolation Forest (CIF)**. Antes de construir cada árbol, divide los
  datos por la configuración del producto (velocidades de ejes, tipo de engranaje, posición de
  montaje, caja de conexiones), para que una variante poco frecuente no se confunda con una anomalía.
  1.000 árboles, submuestra de 768, 4 capas condicionales, 10 semillas.
- **Ensemble:** promedio de las puntuaciones de anomalía de las tres familias.
""")

    st.subheader("4. Resultados (conjunto del artículo, 6.176 registros)")
    lenze = pd.DataFrame([
        ["Referencia de la literatura", "OE-SSC", 58.52],
        ["Referencia de la literatura", "AE-GAN (original)", 76.27],
        ["Referencia de la literatura", "TWFR + GMM", 77.48],
        ["Propuesta (IF)", "Envolvente logarítmica", 84.06],
        ["Propuesta (IF)", "AE-GAN optimizado", 86.25],
        ["Propuesta (IF)", "Psicoacústica", 88.52],
        ["Propuesta (CIF + ensemble)", "Ensemble de las tres", 90.37],
    ], columns=["Grupo", "Método", "AUROC (%)"])
    st.altair_chart(
        alt.Chart(lenze).mark_bar().encode(
            x=alt.X("AUROC (%):Q", scale=alt.Scale(domain=[50, 95])),
            y=alt.Y("Método:N", sort=None),
            color=alt.Color("Grupo:N", scale=alt.Scale(
                domain=["Referencia de la literatura", "Propuesta (IF)", "Propuesta (CIF + ensemble)"],
                range=["#9DA5B4", "#4C78A8", "#E45756"])),
            tooltip=["Método", "AUROC (%)"],
        ).properties(height=260)
    )
    st.caption("Tablas 5, 8 y 9 del artículo. No son resultados obtenidos con la versión pública de 5.771 registros.")

    st.subheader("5. Qué aporta a OHIKO")
    st.markdown("""
- **Caso HMLV real**, el escenario que motiva OHIKO, con etiquetas de calidad reales y metadatos de
  configuración: encaja con OE3 (generalizar entre configuraciones).
- **Tamaño compatible con QML:** 5.771 registros y 22 variables ya calculadas; podría probarse un
  modelo sin extraer características.
- **Ideas de características** dirigidas al mecanismo (envolvente, rugosidad, prominencia).
- **Precauciones:** etiquetas subjetivas, grabaciones del mismo motor en dos sentidos de giro (no deben
  separarse entre entrenamiento y test) y uso de la configuración sin que se convierta en un atajo.
""")

# ======================================================================================
# Pestaña 4 · DCASE e inverse-Mel
# ======================================================================================
with tabs[3]:
    st.header("Sistemas de referencia de DCASE y trabajos sobre MIMII")
    st.subheader("DCASE (B01–B03) y MIMII-DUE (E05)")
    st.markdown("""
- **Datos:** los mismos MIMII-DUE / MIMII-DG y ToyADMOS, a 16 kHz, un canal, 10 s.
- **Representación:** espectrograma log-Mel: tramas de 1.024 muestras con salto de 512 (igual que en
  OHIKO), 128 bandas Mel, en decibelios. Se encadenan varias tramas consecutivas en un vector de
  cientos de valores.
- **Modelos:** autoencoder que reconstruye el log-Mel (puntuación = error de reconstrucción) o redes
  que aprenden *embeddings* (ResNet/MobileNet con AdaCos) seguidas de GMM o One-Class SVM.
- **Evaluación:** AUROC y pAUC (AUROC restringida a pocas falsas alarmas), por sección y dominio.
- **Diferencia con OHIKO:** conservan la información trama a trama (miles de valores por grabación).
  Rinden bien, pero no son aplicables directamente a QML por tamaño.
""")
    st.subheader("Inverse-Mel en MIMII (E01)")
    st.markdown("""
- **Idea:** la escala Mel da mucha resolución a los graves y poca a los agudos (imita al oído). E01
  la invierte para dar más resolución a los **agudos**.
- **Resultado:** en **válvulas**, mejora el AUROC en torno a un 10 % relativo frente a Mel (6–15 %
  según ID). En otras máquinas la mejora es menor o nula.
- **Relación con OHIKO:** los MFCC de OHIKO usan Mel (comprimen agudos), pero las 16 bandas son
  **lineales** (igual resolución en todo el rango). En MIMII, `banda_15_db` (7,5–8 kHz) es la segunda
  variable que más separa por sí sola (AUROC 0,766). Ambos resultados indican que, en válvulas, los
  agudos del rango disponible contienen información útil.
""")
