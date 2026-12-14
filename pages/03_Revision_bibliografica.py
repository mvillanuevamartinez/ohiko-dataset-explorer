"""Página independiente de OHIKO. Colocar junto a las otras páginas en pages/."""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Revisión bibliográfica · OHIKO", layout="wide")

# Cada fila: ID, año, título, datasets (separados por |), ámbito de válvulas,
# enfoque, tipo, método, resultado/alcance, utilidad OHIKO, enlace.
ROWS = [
("E01",2025,"Audio anomaly detection in industrial machines using inverse-Mel scale spectrograms","MIMII","Resultado específico","ML clásico","Revista","Inverse-Mel, Mel y autoencoder profundo","En válvulas, mejora relativa media de AUC ~10% frente a Mel (6–15% según ID). No equivale a 10 puntos porcentuales.","Prioridad alta: estudiar frecuencias altas y replicar por ID.","https://doi.org/10.1016/j.sasc.2025.200398"),
("E02",2020,"Anomalous Sound Detection as a Simple Binary Classification Problem with Careful Selection of Proxy Outlier Examples","MIMII|ToyADMOS","Incluida en benchmark","ML clásico","Preprint","Clasificador binario con ejemplos proxy de otras grabaciones","Los autores reportan tercer puesto en DCASE 2020 Task 2; no son necesariamente anomalías sintéticas.","Comparar supervisión proxy y clasificación binaria.","https://arxiv.org/abs/2011.02949"),
("E03",2020,"DCASE Challenge 2020: Unsupervised Anomalous Sound Detection of Machinery with Deep Autoencoders","MIMII|ToyADMOS","Incluida en benchmark","ML clásico","Informe técnico","Autoencoder LSTM y log-Mel","AUC medio MIMII 73,51%; pAUC 57,90%. Medias, no valores exclusivos de válvulas.","Baseline no supervisado.","https://dcase.community/documents/challenge2020/technical_reports/DCASE2020_Jalali_35_t2.pdf"),
("E04",2021,"Combining Multiple Distributions Based on Sub-Cluster AdaCos for Anomalous Sound Detection under Domain Shifted Conditions","MIMII-DUE|ToyADMOS2","Incluida en benchmark","ML clásico","Congreso/workshop","Embeddings sub-cluster AdaCos; distribuciones y log-verosimilitud","Supera los dos baselines en desarrollo; tercer puesto por equipos en evaluación.","Robustez ante dominio y representación latente.","https://dcase.community/documents/workshop2021/proceedings/DCASE2021Workshop_Wilkinghoff_23.pdf"),
("E05",2021,"Sub-Cluster AdaCos Based Unsupervised Anomalous Sound Detection for Machine Condition Monitoring under Domain Shift Conditions","MIMII-DUE|ToyADMOS2","Incluida en benchmark","ML clásico","Informe técnico","ResNet, log-Mel, GMM y One-Class SVM","AUC medio 66,12%; pAUC 58,18% en desarrollo.","Baseline directamente relevante para comparar kernels clásicos y cuánticos.","https://dcase.community/documents/challenge2021/technical_reports/DCASE2021_Asai_118_t2.pdf"),
("E06",2022,"DCASE Challenge 2022: Self-Supervised Learning Pre-Training, Training for Unsupervised Anomalous Sound Detection","MIMII-DG|ToyADMOS2","Incluida en benchmark","ML clásico","Informe técnico","Preentrenamiento autosupervisado","Ensayos DCASE 2022 con siete tipos de máquina; cifra por válvula pendiente de extracción.","Generalización y aprendizaje de representaciones.","https://dcase.community/documents/challenge2022/technical_reports/DCASE2022_Nejjar_66_t2.pdf"),
("E07",2023,"Outlier-aware Inlier Modeling and Multi-scale Scoring for Anomalous Sound Detection via Multitask Learning","MIMII|ToyADMOS","Incluida en benchmark","ML clásico","Preprint","Conformer, multitarea, modelado de normales y outliers","Los autores reportan resultados superiores a modelos individuales de referencia en MIMII y DCASE 2020.","Contrastar con modelos de mayor complejidad.","https://arxiv.org/abs/2309.07500"),
("E08",2025,"A multi-scale dual-decoder autoencoder model for domain-shift machine sound anomaly detection","MIMII-DG|ToyADMOS2","Incluida en benchmark","ML clásico","Revista","Autoencoder multiescala de doble decodificador y mezcla de dominios","Validación DCASE 2022 y 2023; resultados por válvula pendientes de extracción.","Generalización ante cambios de dominio.","https://doi.org/10.1016/j.dsp.2024.104813"),
("E09",2015,"Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study","CWRU Bearing","No","Procesamiento clásico","Revista","Tres técnicas diagnósticas basadas en envolvente","Documenta señales fáciles y difíciles, problemas y recomendaciones de uso.","Control de trivialidad y benchmark de vibración.","https://doi.org/10.1016/j.ymssp.2015.04.021"),
("E10",2024,"Benchmarking deep learning models for bearing fault diagnosis using the CWRU dataset: A multi-label approach","CWRU Bearing","No","ML clásico","Preprint","Deep Learning 1D/2D, clasificación multietiqueta y partición por origen","Propone evaluar evitando fuga de datos y con fallos simultáneos.","Diseño experimental y prevención de data leakage.","https://arxiv.org/abs/2407.14625"),
("E11",2025,"A Spectral Interpretable Bearing Fault Diagnosis Framework Powered by Large Language Models","CWRU Bearing|Paderborn Bearing","No","ML clásico","Revista","Clasificación espectral y LLM Qwen3-4B","Evaluación de fallos de rodamientos; Paderborn usa daños artificiales seleccionados.","Interpretabilidad; no es detección acústica.","https://pmc.ncbi.nlm.nih.gov/articles/PMC12197280/"),
("E12",2026,"Predictive Maintenance at the Edge: An Embedded Anomaly Detection Pipeline Trained with Quantum Optimization","Paderborn Bearing","No","Cuántica / híbrida","Preprint","mRMR con VQE y One-Class SVM con Pauli-correlation encoding","VQE encontró el óptimo en 36% de ejecuciones con Adam; baseline clásico igualó los resultados. Simulador, no ventaja cuántica demostrada.","Referencia cuántica directa; replicar comparaciones justas.","https://arxiv.org/abs/2610.40848"),
("E13",2026,"Anomalous Sound Detection by Fusing Spectral Enhancement and Frequency-Gated Attention","MIMII|ToyADMOS","Incluida en benchmark","ML clásico","Revista","Mejora espectral y mecanismo de atención","DCASE 2020, entrenamiento con 36.283 audios normales; resultados por válvula pendientes.","Referencia reciente de extracción de características.","https://www.mdpi.com/2227-7390/14/3/530"),
("E14",2026,"Structured Spectral Fusion with Verifiable Decision Analysis for Anomalous Sound Detection","MIMII-DG","Incluida en benchmark","ML clásico","Revista","Fusión espectral; partición disjunta de validación","Cinco máquinas industriales de DCASE 2022, sin juguetes; test separado por dominio.","Comparación rigurosa de válvulas y generalización.","https://www.mdpi.com/2076-3417/16/24/12334"),
("E15",2026,"An End-to-End Fault Diagnosis Model for Rolling Bearings Based on Multi-Scale Convolution and the Kolmogorov–Arnold Network","CWRU Bearing|Paderborn Bearing","No","ML clásico","Revista","Convolución multiescala y KAN","Reporta 100% en CWRU bajo su protocolo; no extrapolar a prueba por máquina/dominio.","Benchmark de vibración; comprobar particiones.","https://www.mdpi.com/1424-8220/26/13/4005"),
("E16",2026,"PGDA-Net: Physics-Guided Domain Adaptation for Cross-Condition Bearing Fault Diagnosis via Order-Domain Envelope Descriptors","CWRU Bearing|Paderborn Bearing","No","ML clásico","Revista","Adaptación de dominio guiada por física","Evalúa cambios de condición; declara posible solapamiento de ventanas en particiones CWRU.","Lección metodológica sobre fuga de datos.","https://www.mdpi.com/2076-3417/16/21/10802"),
("D01",2019,"MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection","MIMII","Incluida en benchmark","Dataset / baseline","Paper de dataset","Grabaciones normales y anómalas, referencia acústica","Presenta válvulas, bombas, ventiladores y raíles.","Citar procedencia, ruido y condiciones de grabación.","https://arxiv.org/abs/1909.09347"),
("D02",2021,"MIMII DUE: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection with Domain Shifts due to Changes in Operational and Environmental Conditions","MIMII-DUE","Incluida en benchmark","Dataset / baseline","Paper de dataset","Baseline y dominios source/target","Muestra diferencias de rendimiento entre dominios.","Diseñar separación por dominio.","https://doi.org/10.1109/WASPAA52581.2021.9632802"),
("D03",2022,"MIMII DG: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection for Domain Generalization Task","MIMII-DG","Incluida en benchmark","Dataset / baseline","Paper de dataset","Dos baselines; tres escenarios de cambio por tipo de máquina","Benchmark de generalización con cambios de dominio difíciles de detectar.","Referencia fundamental para DG.","https://arxiv.org/abs/2205.13879"),
("D04",2019,"ToyADMOS: A Dataset of Miniature-Machine Operating Sounds for Anomalous Sound Detection","ToyADMOS","No","Dataset / baseline","Paper de dataset","Grabaciones de máquinas en miniatura con daños inducidos","Tres subconjuntos y audio a 48 kHz.","Comparación acústica alternativa.","https://arxiv.org/abs/1908.03299"),
("D05",2021,"ToyADMOS2: Another Dataset of Miniature-Machine Operating Sounds for Anomalous Sound Detection under Domain Shift Conditions","ToyADMOS2","No","Dataset / baseline","Paper de dataset","Modelos, velocidades y micrófonos variables","Diseñado para robustez bajo cambios de dominio.","Comparación de generalización.","https://arxiv.org/abs/2106.02369"),
("D06",2016,"Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification","Paderborn Bearing","No","Dataset / baseline","Paper de dataset","Corriente y vibración; clasificación basada en datos","Describe banco, daños y experimentos.","Citar procedencia y condiciones de ensayo.","https://doi.org/10.36001/phme.2016.v3i1.1577"),
("B01",2020,"DCASE 2020 Task 2: Unsupervised Detection of Anomalous Sounds for Machine Condition Monitoring","MIMII|ToyADMOS","Incluida en benchmark","Dataset / baseline","Benchmark / índice","Autoencoder y sistemas de participantes","Resultados AUC/pAUC por máquina e informes técnicos.","Localizar todos los trabajos de la edición.","https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds-results"),
("B02",2021,"DCASE 2021 Task 2: Unsupervised Anomalous Sound Detection under Domain Shifted Conditions","MIMII-DUE|ToyADMOS2","Incluida en benchmark","Dataset / baseline","Benchmark / índice","Autoencoder, MobileNetV2 y sistemas de participantes","Resultados por máquina y dominio; informes técnicos.","Localizar comparativas de válvulas bajo domain shift.","https://dcase.community/challenge2021/task-unsupervised-detection-of-anomalous-sounds-results"),
("B03",2022,"DCASE 2022 Task 2: Unsupervised Anomalous Sound Detection Applying Domain Generalization Techniques","MIMII-DG|ToyADMOS2","Incluida en benchmark","Dataset / baseline","Benchmark / índice","Autoencoder, MobileNetV2 y sistemas de participantes","AUC/pAUC, F1, precisión y recall; informes por máquina.","Localizar comparativas de generalización.","https://dcase.community/challenge2022/task-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results"),
]
COLS=["ID","Año","Título","Datasets","Válvulas","Enfoque","Tipo","Método","Resultado / alcance","Utilidad OHIKO","Enlace"]
DATASETS=["MIMII","MIMII-DUE","MIMII-DG","ToyADMOS","ToyADMOS2","CWRU Bearing","Paderborn Bearing"]
df=pd.DataFrame(ROWS,columns=COLS)

st.title("OHIKO · Revisión bibliográfica")
st.caption("Inventario inicial de publicaciones, preprints, informes técnicos y benchmarks · 14/12/2026")
st.info("Prioridad científica: familia MIMII (especialmente válvulas) y antecedentes cuánticos. La búsqueda no es sistemática ni exhaustiva; incluir un benchmark con válvulas no implica que se haya verificado una métrica específica para ellas.")
c1,c2,c3,c4=st.columns(4)
c1.metric("Referencias",len(df))
c2.metric("Datasets cubiertos",len(DATASETS))
c3.metric("Referencias con válvulas",int(df["Válvulas"].ne("No").sum()))
c4.metric("Cuántica / híbrida",int(df["Enfoque"].eq("Cuántica / híbrida").sum()))

st.sidebar.header("Filtros bibliográficos")
chosen=st.sidebar.multiselect("Datasets",DATASETS)
focus=st.sidebar.radio("Prioridad",["Todas","Familia MIMII + válvulas","Cuántica / híbrida","MIMII + válvulas o cuántica"])
types=st.sidebar.multiselect("Tipo de publicación",sorted(df["Tipo"].unique()))
lo,hi=st.sidebar.slider("Año",int(df["Año"].min()),int(df["Año"].max()),(int(df["Año"].min()),int(df["Año"].max())))
query=st.sidebar.text_input("Buscar título, método o término",placeholder="Ej. SVM, inverse-Mel o VQE")
view=df[df["Año"].between(lo,hi)].copy()
if chosen:
    view=view[view["Datasets"].map(lambda x: bool(set(x.split("|")) & set(chosen)))]
if types:
    view=view[view["Tipo"].isin(types)]
valve=view["Válvulas"].ne("No") & view["Datasets"].map(lambda x:any(d.startswith("MIMII") for d in x.split("|")))
quantum=view["Enfoque"].eq("Cuántica / híbrida")
if focus=="Familia MIMII + válvulas":
    view=view[valve]
elif focus=="Cuántica / híbrida":
    view=view[quantum]
elif focus=="MIMII + válvulas o cuántica":
    view=view[valve|quantum]
if query.strip():
    view=view[view.astype(str).apply(lambda row: query.strip().casefold() in " ".join(row).casefold(),axis=1)]
view=view.copy()
view["_prioridad"]=view.apply(lambda r:0 if r["Válvulas"]=="Resultado específico" else 1 if r["Enfoque"]=="Cuántica / híbrida" else 2 if r["Válvulas"]!="No" else 3,axis=1)
view=view.sort_values(["_prioridad","Año","ID"],ascending=[True,False,True]).drop(columns="_prioridad")
view["Datasets"]=view["Datasets"].str.replace("|",", ",regex=False)

catalog,notes=st.tabs(["📚 Catálogo completo","🔬 Lectura y diseño experimental"])
with catalog:
    st.subheader(f"Referencias visibles: {len(view)}")
    st.dataframe(view,hide_index=True,use_container_width=True,height=550,column_config={
        "Enlace":st.column_config.LinkColumn("Fuente",display_text="Abrir publicación"),
        "Título":st.column_config.TextColumn("Título",width="large"),
        "Resultado / alcance":st.column_config.TextColumn("Resultado / alcance",width="large"),
        "Utilidad OHIKO":st.column_config.TextColumn("Utilidad OHIKO",width="large")})
    st.download_button("Descargar selección como CSV",view.to_csv(index=False).encode("utf-8-sig"),file_name="ohiko_bibliografia.csv",mime="text/csv")
    if view.empty:
        st.warning("No hay resultados con estos filtros.")
    else:
        st.subheader("Ficha detallada")
        sel=st.selectbox("Seleccionar publicación",view["ID"].tolist(),format_func=lambda x:f"{x} · {view.loc[view['ID']==x,'Título'].iloc[0]}")
        r=view.loc[view["ID"]==sel].iloc[0]
        st.markdown(f"**{r['Título']}** ({r['Año']})")
        st.caption(f"{r['Tipo']} · {r['Enfoque']} · {r['Datasets']}")
        st.write("Válvulas:",r["Válvulas"])
        st.write("Método:",r["Método"])
        st.write("Resultado / alcance:",r["Resultado / alcance"])
        st.write("Utilidad OHIKO:",r["Utilidad OHIKO"])
        st.markdown(f"[Abrir fuente original]({r['Enlace']})")
with notes:
    st.subheader("Prioridades de lectura")
    for ref in ["E01","E05","E08","E12","E10"]:
        r=df.loc[df["ID"]==ref].iloc[0]
        with st.expander(f"{ref} · {r['Título']}",expanded=ref in ["E01","E12"]):
            st.write(r["Resultado / alcance"])
            st.write(r["Utilidad OHIKO"])
            st.markdown(f"[Abrir publicación]({r['Enlace']})")
    st.subheader("Propuesta para OHIKO (no resultados publicados)")
    st.markdown("""
- Replicar primero en válvulas MIMII, DUE y DG con split por grabación, máquina/sección y dominio según el objetivo.
- Contrastar MFCC, bandas espectrales, RMS, factor de cresta y características inverse-Mel; ajustar transformaciones solo sobre entrenamiento.
- Comparar One-Class SVM clásico con un método one-class de kernel cuántico bajo idéntico protocolo; si se emplea QSVM supervisado, separar esa tarea.
- Medir ROC-AUC, pAUC (FPR límite documentado), PR-AUC y coste computacional; registrar semillas, qubits, shots y tiempos.
- Evitar comparar directamente métricas de protocolos supervisados, no supervisados o dominios diferentes.
- La ausencia de referencias QML acústicas confirmadas en este inventario no demuestra novedad ni ventaja cuántica.
""")
    st.caption("Las cifras pendientes se mantienen sin imputar. Los resultados citados corresponden al protocolo de cada fuente.")
