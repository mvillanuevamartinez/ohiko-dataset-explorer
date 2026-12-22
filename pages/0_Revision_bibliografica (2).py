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
("E17",2025,"Enhancing Quality Inspection of Highly Variant Geared Motors","Lenze-QI","No","ML clásico","Revista / preprint","Psicoacústica, envolvente logarítmica, AE-GAN, Isolation Forest y Conditional Isolation Forest","Mejor baseline: 77,48 % AUROC; ensemble + CIF: 90,37 % AUROC (datos originales, no copia pública).","Caso HMLV real prioritario: 700 variantes, anomalías acústicas, generalización y datos descargables.","https://doi.org/10.1016/j.apacoust.2025.110687"),
("B03",2022,"DCASE 2022 Task 2: Unsupervised Anomalous Sound Detection Applying Domain Generalization Techniques","MIMII-DG|ToyADMOS2","Incluida en benchmark","Dataset / baseline","Benchmark / índice","Autoencoder, MobileNetV2 y sistemas de participantes","AUC/pAUC, F1, precisión y recall; informes por máquina.","Localizar comparativas de generalización.","https://dcase.community/challenge2022/task-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results"),
]
DETAILS = {
    "E01": [
        "Estudia si las características acústicas convencionales pierden información útil para identificar averías, especialmente los sonidos agudos de la maquinaria. Utiliza grabaciones MIMII de varios tipos de máquina, incluida la válvula, y un conjunto de compresores.",
        "Construye espectrogramas inverse-Mel, que dan mayor resolución a las frecuencias altas, y los compara con Mel y combinaciones de ambos. Mantiene un autoencoder profundo como detector para analizar el efecto de cambiar la representación del sonido."
    ],
    "E02": [
        "Parte de un problema industrial habitual: hay muchos ejemplos de funcionamiento normal y pocos fallos representativos. Trabaja con las máquinas del reto DCASE 2020.",
        "Entrena un clasificador con sonidos normales y ejemplos negativos sustitutos (proxy outliers). Analiza qué negativos conviene elegir según su similitud acústica y las condiciones de grabación."
    ],
    "E03": [
        "Estudia la detección de fallos desconocidos a partir de sonidos normales en las seis categorías de DCASE 2020, que incluyen Valve y ToyCar.",
        "Transforma el audio en espectrogramas Mel y entrena autoencoders con unidades LSTM, capaces de captar la evolución temporal del sonido. La anomalía se estima a partir de la dificultad para reconstruir el sonido."
    ],
    "E04": [
        "Investiga el cambio de dominio en DCASE 2021: existen aproximadamente 1.000 ejemplos normales del dominio de origen y solo tres del destino por sección de máquina.",
        "Aprende vectores de características con sub-cluster AdaCos y ajusta distribuciones distintas para cada dominio. La falta de probabilidad de un nuevo sonido bajo esas distribuciones actúa como puntuación de anomalía."
    ],
    "E05": [
        "Estudia cómo reconocer sonidos anómalos cuando cambian las condiciones acústicas. Usa las siete categorías de DCASE 2021, incluida Valve, con secciones divididas en origen y destino.",
        "Calcula STFT con ventanas Hann de 1024 puntos y salto de 512; convierte a 128 bandas Mel en dB y estandariza. Una ResNet extrae características; el modelo se ajusta primero en origen y después con ambos dominios. Compara GMM y One-Class SVM como detectores."
    ],
    "E06": [
        "Investiga si el preentrenamiento autosupervisado permite aprender representaciones útiles de los sonidos normales para detectar fallos en condiciones de dominio desconocidas.",
        "Evalúa estrategias de preentrenamiento y entrenamiento en los audios de DCASE 2022, procedentes de MIMII-DG y ToyADMOS2. La tarea requiere estimar anomalías sin etiquetas de dominio disponibles durante la evaluación."
    ],
    "E07": [
        "Investiga cómo aprovechar ejemplos externos y aprender la distribución de sonidos normales dentro del mismo entrenamiento. Evalúa MIMII y el reto DCASE 2020.",
        "Entrena un codificador Conformer mediante aprendizaje multitarea y obtiene puntuaciones de anomalía a diferentes escalas. Integra la exposición a sonidos externos (outliers) y el modelado de las muestras normales."
    ],
    "E08": [
        "Aborda la escasez de grabaciones de fallos y los cambios de distribución causados por el ruido o las condiciones de funcionamiento. Evalúa conjuntos de retos DCASE con cambios de dominio.",
        "Propone MS-D2AE, un autoencoder no supervisado que combina información a varias escalas y dos decodificadores. El enfoque busca aprender mejor las características de sonidos normales aun cuando el entorno acústico varía."
    ],
    "E09": [
        "Examina en profundidad los archivos de vibración de rodamientos de CWRU, con defectos y condiciones de funcionamiento diferentes.",
        "Aplica tres técnicas diagnósticas consolidadas a los registros y analiza qué señales permiten identificar el fallo con facilidad y cuáles presentan problemas. Ofrece una referencia para interpretar el rendimiento de nuevos algoritmos."
    ],
    "E10": [
        "Revisa los problemas de las particiones habituales de CWRU: segmentos correlacionados pueden llegar a entrenamiento y prueba, y la clasificación de una sola etiqueta dificulta representar varios fallos simultáneos.",
        "Propone una formulación multietiqueta en la que se detecta la presencia de cada defecto según su localización. Compara modelos profundos y diseña particiones para mitigar la fuga de información entre registros."
    ],
    "E11": [
        "Busca que el diagnóstico de rodamientos pueda explicarse utilizando propiedades físicas de las señales, además de obtener una categoría de fallo. Estudia señales de vibración de CWRU y Paderborn.",
        "Convierte la vibración a representaciones espectrales con Hilbert y Fourier. Una CNN con atención de canales propone el diagnóstico y un LLM ajustado combina condiciones operativas, características espectrales y predicción para generar una explicación."
    ],
    "E12": [
        "Explora el mantenimiento predictivo en dispositivos de bajo coste mediante señales de vibración de Paderborn. La inferencia se diseña para microcontroladores y la parte cuántica se utiliza durante el entrenamiento.",
        "Extrae características, selecciona variables mediante mRMR formulado para VQE y entrena una One-Class SVM mediante un algoritmo variacional con Pauli-correlation encoding. Compara las soluciones con optimización clásica; los experimentos son de pequeña escala en simulador."
    ],
    "E13": [
        "Investiga cómo recuperar detalles de alta frecuencia que el espectrograma log-Mel puede atenuar y cómo reducir falsas alarmas cuando máquinas distintas suenan de forma muy parecida.",
        "FGASpecNet añade una rama de mejora espectral y atención que pondera intervalos temporales y bandas de frecuencia. Combina pérdidas de clasificación y aprendizaje métrico con prototipos múltiples; evalúa DCASE 2020."
    ],
    "E14": [
        "Estudia la combinación de distintas representaciones espectrales en las cinco máquinas industriales de DCASE 2022, incluida la válvula.",
        "Genera dos versiones aumentadas de cada audio normal y aprende representaciones compartidas y específicas de cada espectro. Puntúa la distancia al vecino normal más cercano de la sección; selecciona checkpoints con validación normal separada."
    ],
    "E15": [
        "Propone diagnosticar defectos de rodamientos a partir de vibraciones originales, con el objetivo de reducir la selección manual de características. Evalúa CWRU, PU (Paderborn) y SDUST.",
        "KanMSConv combina convoluciones de distintas escalas con una red Kolmogorov–Arnold (KAN). Aprende características directamente de señales unidimensionales y evalúa la clasificación en diferentes cargas y conjuntos de datos."
    ],
    "E16": [
        "Explora el diagnóstico de rodamientos cuando cambia la condición de operación, un problema análogo al cambio de dominio acústico, aunque usa vibración.",
        "Combina descriptores de envolvente en el dominio de órdenes con adaptación de dominio guiada por conocimiento físico. Busca que las características del fallo sean comparables bajo diferentes condiciones de rotación."
    ],
    "D01": [
        "Publicación original de Hitachi. Describe cómo se grabaron válvulas, bombas, ventiladores y guías lineales reales en funcionamiento normal y con fallos reproducidos de forma controlada.",
        "Combina grabaciones de maquinaria con ruido registrado en fábricas, a distintos niveles SNR. Presenta un detector de referencia basado en autoencoder; la evaluación distingue tipos de máquina y unidades."
    ],
    "D02": [
        "Amplía MIMII para simular diferencias entre las condiciones en que se entrena un detector y aquellas en que posteriormente opera. Incluye válvulas, ventiladores, bombas, guías y engranajes.",
        "Registra sonidos normales y anómalos bajo configuraciones operativas y ambientales diferentes, organizadas en dominios de origen y destino. Evalúa métodos de detección de anomalías ante esos cambios."
    ],
    "D03": [
        "Crea un benchmark en el que el cambio de dominio puede ser difícil de reconocer. Incluye cinco categorías industriales y tres escenarios de cambio por categoría, entre ellas Valve.",
        "Introduce varias configuraciones de los parámetros de dominio y cambios ambientales. Evalúa dos detectores de referencia para estudiar la generalización sin depender de que se conozca el dominio de la grabación."
    ],
    "D04": [
        "Describe la construcción de un conjunto acústico a partir de máquinas en miniatura. Incluye tareas fijas y móviles y sonidos de equipos normales y dañados experimentalmente.",
        "Registra con cuatro micrófonos a 48 kHz. Los tres subconjuntos representan diferentes tareas de inspección y diagnóstico; permite estudiar detección acústica con fallos controlados."
    ],
    "D05": [
        "Amplía ToyADMOS para incluir cambios de dominio en máquinas de juguete, controlando también la intensidad del daño. Contiene tareas de geometría fija y tareas móviles.",
        "Varía modelos, piezas, velocidad y disposición de micrófonos. Cada subconjunto ofrece más de 27.000 muestras normales y 8.000 anómalas, registradas mediante cinco a ocho micrófonos."
    ],
    "D06": [
        "Presenta el banco de ensayos de Paderborn para diagnosticar daños en rodamientos, con señales eléctricas y de vibración de sistemas electromecánicos.",
        "Describe la generación de datos y sus daños, y evalúa clasificadores usando la corriente del motor para detectar incluso rodamientos externos. Compara su capacidad diagnóstica con señales de vibración."
    ],
    "B01": [
        "Índice oficial de resultados de DCASE 2020, que reúne sistemas entrenados con sonidos normales para detectar anomalías desconocidas. Combina categorías de MIMII y ToyADMOS.",
        "Publica informes y resultados de cada participante. Se pueden consultar AUC y pAUC por máquina, incluida Valve, separando desarrollo y evaluación."
    ],
    "B02": [
        "Índice oficial del reto DCASE 2021, centrado en identificar anomalías cuando las condiciones acústicas de entrenamiento y prueba son distintas.",
        "Reúne sistemas participantes y baselines evaluados bajo el protocolo común del reto. Las tablas permiten localizar las puntuaciones de Valve y otras máquinas en desarrollo y evaluación."
    ],
    "B03": [
        "Índice oficial de DCASE 2022, dedicado a la generalización cuando no se conoce el dominio de las grabaciones de evaluación.",
        "Compara diferentes técnicas de detección a partir de sonidos normales bajo cambios de dominio. Incluye informes técnicos y tablas AUC/pAUC por máquina; permite localizar los experimentos específicos de Valve."
    ],
    "E17": [
        "Estudia la inspección de calidad de motorreductores personalizados fabricados en series pequeñas con un gran número de variantes. Utiliza grabaciones acústicas reales de pruebas de final de línea y atributos anonimizados de configuración.",
        "Compara tres métodos de referencia (OE-SSC, TWFR y AE-GAN), características psicoacústicas, envolvente logarítmica y AE-GAN optimizado, seis detectores One-Class y propone Conditional Isolation Forest (CIF)."
    ]
}

FEATURED_REASONS = {
    "E01": "Es la lectura más directamente relacionada con el caso de válvulas: estudia el efecto de cambiar la representación de frecuencias antes de entrenar el detector. Ayuda a entender qué información acústica puede perderse al usar Mel.",
    "E05": "Conecta MIMII-DUE y válvulas con un método de detección One-Class SVM. Es una referencia clásica relevante para estudiar métodos basados en kernels y el efecto del cambio de dominio.",
    "E08": "Complementa MIMII-DG al estudiar cómo reconstruir sonidos normales cuando cambian las condiciones. Permite entender el papel de la arquitectura multiescala en la generalización.",
    "E12": "Es un antecedente explícito de optimización cuántica aplicada al mantenimiento predictivo en uno de los siete datasets. Usa vibración de rodamientos, y sus experimentos permiten conocer qué aportan VQE y el entrenamiento variacional frente a referencias clásicas.",
    "E10": "Es importante para interpretar cualquier resultado experimental: muestra por qué una partición con segmentos correlacionados puede dar métricas demasiado optimistas. La lección es transferible a grabaciones acústicas."
}

COLS=["ID","Año","Título","Datasets","Válvulas","Enfoque","Tipo","Método","Resultado / alcance","Utilidad OHIKO","Enlace"]
DATASETS=["MIMII","MIMII-DUE","MIMII-DG","ToyADMOS","ToyADMOS2","CWRU Bearing","Paderborn Bearing","Lenze-QI"]
df=pd.DataFrame(ROWS,columns=COLS)

st.title("OHIKO · Revisión bibliográfica")
st.caption("Inventario de publicaciones, preprints, informes técnicos y benchmarks · actualizado 22/12/2026")
st.info("Prioridad científica: familia MIMII (especialmente válvulas), antecedentes cuánticos y casos industriales HMLV con datos públicos (Lenze-QI). La búsqueda no es sistemática ni exhaustiva.")
c1,c2,c3,c4=st.columns(4)
c1.metric("Referencias",len(df))
c2.metric("Datasets cubiertos",len(DATASETS))
c3.metric("Referencias con válvulas",int(df["Válvulas"].ne("No").sum()))
c4.metric("Cuántica / híbrida",int(df["Enfoque"].eq("Cuántica / híbrida").sum()))

st.sidebar.header("Filtros bibliográficos")
chosen=st.sidebar.multiselect("Datasets",DATASETS)
lo,hi=st.sidebar.slider("Año",int(df["Año"].min()),int(df["Año"].max()),(int(df["Año"].min()),int(df["Año"].max())))
query=st.sidebar.text_input("Buscar título, método o término",placeholder="Ej. SVM, inverse-Mel o VQE")
view=df[df["Año"].between(lo,hi)].copy()
if chosen:
    view=view[view["Datasets"].map(lambda x: bool(set(x.split("|")) & set(chosen)))]
if query.strip():
    view=view[view.astype(str).apply(lambda row: query.strip().casefold() in " ".join(row).casefold(),axis=1)]
view=view.copy()
view["_prioridad"]=view.apply(lambda r:0 if r["Válvulas"]=="Resultado específico" else 1 if r["Enfoque"]=="Cuántica / híbrida" else 2 if r["Válvulas"]!="No" else 3,axis=1)
view=view.sort_values(["_prioridad","Año","ID"],ascending=[True,False,True]).drop(columns="_prioridad")
view["Datasets"]=view["Datasets"].str.replace("|",", ",regex=False)

catalog,notes,hmlv=st.tabs(["📚 Catálogo completo","🔬 Lecturas destacadas","🏭 Caso HMLV · Lenze-QI"])
with catalog:
    st.subheader(f"Referencias visibles: {len(view)}")
    catalog_view = view.drop(columns="Válvulas")
    st.dataframe(catalog_view,hide_index=True,use_container_width=True,height=550,column_config={
        "Enlace":st.column_config.LinkColumn("Fuente",display_text="Abrir publicación"),
        "Título":st.column_config.TextColumn("Título",width="large"),
        "Resultado / alcance":st.column_config.TextColumn("Resultado / alcance",width="large"),
        "Utilidad OHIKO":st.column_config.TextColumn("Utilidad OHIKO",width="large")})
    st.download_button("Descargar selección como CSV",catalog_view.to_csv(index=False).encode("utf-8-sig"),file_name="ohiko_bibliografia.csv",mime="text/csv")
    if view.empty:
        st.warning("No hay resultados con estos filtros.")
    else:
        st.subheader("Ficha detallada")
        sel=st.selectbox("Seleccionar publicación",view["ID"].tolist(),format_func=lambda x:f"{x} · {view.loc[view['ID']==x,'Título'].iloc[0]}")
        r=view.loc[view["ID"]==sel].iloc[0]
        st.markdown(f"**{r['Título']}** ({r['Año']})")
        st.caption(f"{r['Tipo']} · {r['Enfoque']} · {r['Datasets']}")
        context, procedure = DETAILS[sel]
        st.markdown("#### ¿Qué estudia?")
        st.write(context)
        st.markdown("#### ¿Cómo lo hace?")
        st.write(procedure)
        st.markdown("#### Datos y metodología")
        st.write(f"**Datasets:** {r['Datasets']}")
        st.write(f"**Alcance en válvulas:** {r['Válvulas']}")
        st.write(f"**Método:** {r['Método']}")
        st.markdown("#### Resultados y alcance")
        st.write(r["Resultado / alcance"])
        st.markdown("#### Relación con OHIKO")
        st.write(r["Utilidad OHIKO"])
        st.markdown(f"[Abrir fuente original]({r['Enlace']})")
with notes:
    st.subheader("Lecturas destacadas")
    st.write("Esta selección conecta los objetivos de OHIKO con cinco temas: señales de válvulas, detección con cambios de dominio, métodos clásicos comparables con QML, optimización cuántica y evaluación rigurosa. El interés se basa en el contenido y la metodología de los trabajos.")
    for ref in ["E01","E05","E08","E12","E10"]:
        r=df.loc[df["ID"]==ref].iloc[0]
        with st.expander(f"{ref} · {r['Título']}",expanded=ref in ["E01","E12"]):
            st.markdown("**Por qué está destacada**")
            st.write(FEATURED_REASONS[ref])
            st.markdown("**Qué investiga y cómo**")
            st.write(DETAILS[ref][0])
            st.write(DETAILS[ref][1])
            st.markdown("**Resultado / alcance**")
            st.write(r["Resultado / alcance"])
            st.markdown(f"[Abrir publicación]({r['Enlace']})")
    st.caption("Las cifras pendientes se mantienen sin imputar. Los resultados citados corresponden al protocolo de cada fuente.")


# Ficha monográfica de Lenze-QI. Las cifras de los CSV fueron verificadas sobre
# Meta_Data.csv y Original_Features.csv (Zenodo v1.0); no es necesario cargarlos
# en Streamlit: la pestaña es autocontenida.
with hmlv:
    st.header("Lenze-QI · Inspección acústica en producción HMLV")
    st.caption("Wißbrock, Koschek, Ren y Nejdl · Applied Acoustics (2025) · Datos industriales reales · ML clásico")
    st.success("Caso verificado: experimento ML con datos de fabricación HMLV y dataset público descargable. No incluye un experimento QML.")
    st.write("**Objetivo:** detectar sonidos anómalos en motorreductores de muchas variantes, fabricados en lotes pequeños, sin confundir los cambios normales de configuración con defectos de calidad.")
    a,b,c,d=st.columns(4)
    a.metric("Registros públicos", "5.771")
    b.metric("Variantes públicas", "700")
    c.metric("Mediana por variante", "3")
    d.metric("Anómalos", "320 (5,54 %)")
    st.caption("Las cifras de esta fila corresponden a los CSV públicos; el artículo original informa de 6.176 observaciones, antes de retirar una parte de los audios por motivos éticos.")

    datos,experimentos,resultados,ohiko=st.tabs([
        "📦 Datos y adquisición", "🧪 Modelos y metodología",
        "📊 Resultados", "🎯 Encaje en OHIKO y fuentes"
    ])

    with datos:
        st.subheader("Qué se graba y dónde")
        st.write("Grabaciones acústicas de **motorreductores fabricados en la línea industrial de Lenze** durante la prueba de calidad de final de línea (*end-of-line test*). Cada producto reúne motor eléctrico y caja de engranajes; hay múltiples combinaciones de relación de transmisión, velocidad, montaje y componentes.")
        st.write("El motor se coloca sobre una **base amortiguada**, bajo un array **SoundCam 2.0 de 64 micrófonos**. Las señales se combinan en **un canal de audio focalizado**. Se registra con el equipo funcionando a velocidad nominal, en **sentido horario y antihorario**: cada dirección constituye una observación distinta.")

        st.markdown("#### ¿De dónde sale el sonido?")
        st.write("El sonido **no se extrae de un sensor interno del motor**, sino del **ruido acústico externo** que emite el motorreductor mientras gira durante la prueba final. La parte más importante para entender el origen del sonido es el propio **conjunto motor + caja de engranajes + eje de salida**.")
        st.write("Para que se entienda mejor, aquí no se está midiendo una pieza aislada. Se pone a funcionar el **motorreductor completo**, ese conjunto genera vibraciones y sonido, y una **SoundCam 2.0** situada encima capta ese sonido y lo resume en un canal de audio que luego entra al dataset.")

        st.markdown("#### Representación simple del proceso")
        flow_cols = st.columns(4)
        flow_steps = [
            ("1. Motorreductor en prueba", "Motor eléctrico + caja de engranajes + eje de salida. Se hace funcionar en la prueba final."),
            ("2. Se genera el sonido", "El giro produce zumbido, vibraciones, impactos y componentes tonales."),
            ("3. La SoundCam lo capta", "Un array de 64 micrófonos registra el sonido acústico externo desde arriba."),
            ("4. Audio final del dataset", "Las señales se combinan en un canal de audio focalizado: esa es la observación que se analiza."),
        ]
        for col, (title, desc) in zip(flow_cols, flow_steps):
            with col:
                st.markdown(
                    f"""
                    <div style="border:1px solid #D9D9D9; border-radius:12px; padding:14px; min-height:165px; background:#FAFAFA;">
                        <div style="font-weight:700; margin-bottom:8px;">{title}</div>
                        <div style="font-size:0.95rem; line-height:1.45;">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.markdown("<div style='text-align:center; font-size:1.6rem; margin:0.3rem 0 0.8rem 0;'>⬇️ &nbsp;&nbsp; ⬇️ &nbsp;&nbsp; ⬇️ &nbsp;&nbsp; ⬇️</div>", unsafe_allow_html=True)
        st.info("Idea clave: **el dataset guarda el sonido global del motorreductor funcionando**, no una señal separada para cada componente. Luego, a partir de ese audio global, los autores extraen características relacionadas con ejes, engranajes y propiedades psicoacústicas.")

        st.markdown("#### Qué parte del motorreductor aporta información")
        st.dataframe(pd.DataFrame([
            ["Motor eléctrico", "Zumbido de funcionamiento y vibraciones ligadas al giro"],
            ["Caja de engranajes", "Contacto entre dientes, frecuencia de engrane y posibles impactos o irregularidades"],
            ["Ejes", "Armónicos asociados a la velocidad de rotación"],
            ["Entorno de fábrica", "Ruido de fondo real: herramientas, ventilación, conversaciones y actividad industrial"],
        ], columns=["Elemento", "Por qué puede influir en el sonido"]), hide_index=True, use_container_width=True)

        c1,c2,c3=st.columns(3)
        c1.metric("Frecuencia original", "50 kHz")
        c2.metric("Duración por audio", "5,24 s")
        c3.metric("Canales finales", "1")
        st.caption("Paper, sección 3.1, pp. 6–8. Las mediciones se realizan en un entorno real con ruido de herramientas, ventilación, conversaciones y actividad de fábrica; no son defectos inducidos en un laboratorio.")
        st.markdown("#### Qué contiene la versión pública")
        st.dataframe(pd.DataFrame([
            ["Audiofiles.zip", "Grabaciones acústicas", "≈11,5 GB", "Descarga independiente; no necesaria para analizar los CSV"],
            ["Meta_Data.csv", "Identificadores, clases, calidad y configuraciones", "5.771 × 73", "Disponible y verificado"],
            ["Original_Features.csv", "Características acústicas ya calculadas", "5.771 × 23", "ID + 22 variables numéricas"],
            ["Quick_Start_Script.ipynb", "Ejemplo de carga, extracción de características e Isolation Forest", "Notebook", "Incluye baseline para la edición pública"],
        ],columns=["Archivo", "Contenido", "Tamaño / estructura", "Observación"]),hide_index=True,use_container_width=True)
        st.markdown("#### Distribución de las etiquetas y partición")
        left,right=st.columns(2)
        with left:
            st.dataframe(pd.DataFrame([
                ["train",4195,0,4195], ["test",1256,320,1576], ["Total",5451,320,5771]
            ],columns=["Partición","Normales","Anómalos","Total"]),hide_index=True,use_container_width=True)
            st.caption("El entrenamiento solo contiene observaciones normales; test mezcla ambas clases.")
        with right:
            st.dataframe(pd.DataFrame([
                [0,"Claramente normal",4480],[1,"Leve duda, se considera normal",971],
                [2,"Leve duda, se considera anómalo",229],[3,"Claramente anómalo",91]
            ],columns=["quality_label","Interpretación","Registros"]),hide_index=True,use_container_width=True)
            st.caption("class_label = normal para 0–1 y anomalous para 2–3; etiquetas humanas subjetivas.")
        st.markdown("#### Variabilidad HMLV")
        st.write("Hay **700 identificadores de variante** (`A_Variant_ID`). El mínimo es **1 registro**, la mediana **3**, el percentil 75 **8** y el máximo **236** por variante. **179 variantes** aparecen tanto en train como en test; el resto no aparece en ambos. Es fundamental distinguir *registro de audio*, *motor físico* y *variante*: las grabaciones en dos sentidos no son necesariamente máquinas diferentes.")
        st.markdown("#### Variables de los CSV")
        st.write("`Meta_Data.csv` contiene `number` (identificador para unir tablas), `dataset`, `class_label`, `quality_label`, `perceived_category`, `A_Variant_ID`, velocidades de tres ejes (`A_Speed_Shaft_1/2/3`), frecuencias de engrane (`A_Gear_Mesh_Stage_1/2`) y atributos categóricos y numéricos **anonimizados** de motor, engranajes, ejes, freno, conexión, etc.")
        st.write("`Original_Features.csv` aporta **22 características por registro**, no 22 sensores. Se pueden agrupar en **6 variables AE-GAN optimizado**, **8 de envolvente logarítmica** y **8 psicoacústicas**, además del identificador `number`.")
        st.dataframe(pd.DataFrame([
            ["AE-GAN optimizado (6)","G_x_2_sum_opt, G_x_2_min_opt, G_x_2_max_opt, D_maha_opt, D_cos_opt, D_knn_opt"],
            ["Envolvente y espectro (8)","shaft_*_harmonic_*, gearmesh_stage_*, spectrum_BP_FOF, spectrum_BP_Var"],
            ["Psicoacústica (8)","loudness_*, roughness_*, sharpness_*, tonality_*"],
        ],columns=["Grupo", "Columnas / prefijos representativos"]),hide_index=True,use_container_width=True)
        st.info("El dataset público **no incluye todos los audios del paper**. La clasificación de calidad procede de evaluación auditiva experta, con especial ambigüedad entre etiquetas 1 y 2. Las categorías perceptivas son `clean`, `separated`, `connected` y `stationary`; no son etiquetas de tipos de avería verificadas físicamente.")

    with experimentos:
        st.subheader("Qué intentan aprender")
        st.write("La tarea es **detección de anomalías One-Class**: entrenar con sonidos normales de múltiples variantes y asignar una puntuación de anomalía a registros nuevos. El objetivo es **generalizar a configuraciones nunca vistas** o vistas muy pocas veces. La métrica principal es **AUROC**; el paper no fija el umbral final de aceptación/rechazo.")
        st.markdown("#### 1. Tres métodos publicados usados como referencia")
        st.dataframe(pd.DataFrame([
            ["OE-SSC (Kuroyanagi)","Log-Mel → CNN EfficientNet-B0 autosupervisada → LOF; otros sonidos DCASE como outliers proxy"],
            ["TWFR (Guan)","Espectrograma log-Mel reordenado y ponderado en tiempo → Gaussian Mixture Model"],
            ["AE-GAN (Jiang)","Autoencoder generativo + discriminador → puntuaciones de reconstrucción o distancia KNN"],
        ],columns=["Baseline", "Cómo funciona / para qué sirve"]),hide_index=True,use_container_width=True)
        st.markdown("#### 2. Tres representaciones mejoradas")
        st.dataframe(pd.DataFrame([
            ["Envolvente logarítmica",8,"Bandas filtradas, armónicos de ejes, engrane y descriptores espectrales; destaca impulsos mecánicos y atenúa ruido"],
            ["Psicoacústica",8,"Sonoridad (loudness), rugosidad (roughness), agudeza (sharpness) y tonalidad; aproxima percepción humana"],
            ["AE-GAN optimizado",6,"Log-Mel de 16 ms, 32 filtros y 16 kHz; errores de reconstrucción y distancias en embeddings"],
        ],columns=["Representación", "N.º variables", "Qué aporta"]),hide_index=True,use_container_width=True)
        st.write("Sobre cada vector comparan **GMM, Isolation Forest (IF), One-Class SVM, LOF, Bagging Random Miner (BRM) y KNN**. Las variables pasan por una normalización min-max para ese benchmark (sección 5.4 del paper).")
        st.markdown("#### 3. Aportación del artículo: Conditional Isolation Forest (CIF)")
        st.write("En IF tradicional, mezclar variables de configuración con características acústicas puede penalizar injustamente a productos poco frecuentes. **CIF utiliza nodos condicionales al inicio de cada árbol** para dividir los ejemplos por configuración; pondera los subárboles para que la rareza de la variante no sea directamente una anomalía.")
        st.write("Las **cinco condiciones** seleccionadas son: velocidad del eje del motor; velocidad del eje de salida; tipo de engranaje (cónico/helicoidal); posiciones de montaje admitidas (relacionadas con el aceite); y presencia de caja de conexiones.")
        st.write("Configuración experimental de CIF: **1.000 árboles**, tamaño de submuestra **768**, aproximadamente **10 niveles**, con **4 capas condicionales** como mejor valor medio. Evaluación en diez semillas aleatorias. Para el ensemble final se **promedian las puntuaciones de anomalía de los tres detectores**, no los audios ni sus vectores concatenados.")
        st.caption("Paper: secciones 4–6, especialmente tablas 5, 8 y 9. El código completo de CIF no figura en el notebook de inicio público.")

    with resultados:
        st.subheader("Resultados experimentales del artículo")
        st.warning("**Los resultados de esta sección son del conjunto original del paper (6.176 observaciones), no de una ejecución con los 5.771 registros públicos.**")
        st.markdown("#### Baselines de literatura · Tabla 5 (p. 18)")
        st.dataframe(pd.DataFrame([
            ["OE-SSC",58.52],["TWFR + GMM",77.48],["AE-GAN",76.27]
        ],columns=["Modelo", "AUROC (%)"]),hide_index=True,use_container_width=True)
        st.markdown("#### Vectores propuestos + mejor detector IF · Tabla 8 (p. 26)")
        st.dataframe(pd.DataFrame([
            ["AE-GAN optimizado",86.25],["Envolvente logarítmica",84.06],["Psicoacústica",88.52]
        ],columns=["Características", "AUROC IF (%)"]),hide_index=True,use_container_width=True)
        st.markdown("#### Incorporando configuración con CIF · Tabla 9 (p. 32)")
        results=pd.DataFrame([
            ["AE-GAN optimizado",85.70,86.64],
            ["Envolvente logarítmica",84.37,86.57],
            ["Psicoacústica",88.39,89.80],
        ],columns=["Representación","IF del experimento CIF (%)","CIF 4 capas (%)"])
        st.dataframe(results,hide_index=True,use_container_width=True)
        st.caption("La tabla 9 usa otra implementación de IF, por lo que su columna de 0 capas no coincide exactamente con los números de la tabla 8.")
        st.bar_chart(results.set_index("Representación")[["IF del experimento CIF (%)","CIF 4 capas (%)"]],horizontal=True,x_label="AUROC (%)")
        r1,r2,r3=st.columns(3)
        r1.metric("Mejor baseline", "77,48 %")
        r2.metric("Mejor ensemble + CIF", "90,37 %", "+12,89 p. p.")
        r3.metric("Desviación (10 semillas)", "0,05 p. p.")
        st.write("El **ensemble final**, media de tres puntuaciones de anomalía con CIF de 4 capas, obtiene **90,37 % AUROC**. Concatenar los tres vectores en uno da **90,31 %**; es ligeramente peor. La ganancia del ensemble frente al mejor baseline es de **12,89 puntos porcentuales**, no un incremento relativo del 12,89 %.")
        st.markdown("#### Resultados que necesitan interpretación")
        st.write("Con tasa de falsos positivos (FPR) restringida a **≤ 10 %**, la tasa de detección de anomalías (TPR/recall) es **66,7 %**. El AUROC no debe confundirse con accuracy ni con porcentaje de anomalías detectadas.")
        st.write("Si se excluyen del **test** las etiquetas subjetivamente ambiguas **1 y 2**, dejando solo las clases claramente normal (0) y claramente anómala (3), el ensemble alcanza **98,13 % AUROC**, con TPR **95,8 %** para FPR ≤ 10 %. Es un **subconjunto más fácil**, no el resultado general.")
        st.write("La **envolvente logarítmica** es la más resistente al ruido industrial de fondo. La **psicoacústica** es el método individual más sólido ante el desbalance y los distintos sonidos de anomalía. El artículo comunica buenos resultados también para variantes sin ejemplos previos en entrenamiento.")
        st.caption("Paper: secciones 6.3 y 7, pp. 32–35; Figuras 17–20.")

    with ohiko:
        st.subheader("Por qué interesa para OHIKO")
        st.dataframe(pd.DataFrame([
            ["OE1", "Representaciones acústicas tabulares (22 características), comparación de extracción física y aprendizaje profundo."],
            ["OE2", "Entrenamiento con solo normales; detección de anomalías en grupos con pocas observaciones."],
            ["OE3", "Generalización entre 700 variantes; uso explícito de metadatos de configuración."],
            ["OE4", "No investiga Tensor Networks; una futura línea de OHIKO sería propia."],
            ["OE5", "Baselines clásicos, protocolo de evaluación y comparación de rendimiento para explorar QML sin asumir ventaja cuántica."],
        ],columns=["Objetivo", "Aplicación concreta"]),hide_index=True,use_container_width=True)
        st.markdown("#### Qué puede hacerse con los archivos que ya tenemos")
        st.write("**Sin descargar los audios:** unir `Meta_Data.csv` y `Original_Features.csv` mediante `number`, conservar el split oficial, reproducir Isolation Forest sobre los 22 descriptores, explorar variantes poco vistas/no vistas y probar enfoques clásicos o QML sobre representaciones reducidas. Las 22 variables se agrupan originalmente en 6 + 8 + 8; hay que evitar usar como *features* las etiquetas de calidad y no ajustar la reducción de dimensionalidad sobre test.")
        st.write("**Con los audios:** reproducir las distintas extracciones acústicas desde señal cruda, estudiar ruido de fábrica y evaluar representaciones alternativas. Antes debe comprobarse la correspondencia exacta entre WAV, CSV, partición y sentido de giro.")
        st.markdown("#### Precauciones de reproducibilidad")
        st.markdown("""
- El conjunto público omite audios del conjunto original por razones éticas: **los AUROC publicados no son resultados garantizados en Zenodo**.
- Hay audios de dos sentidos por motor; **no separar observaciones correlacionadas entre entrenamiento y prueba** si se diseña un split nuevo.
- Las etiquetas 1 y 2 son discutibles; reportar métricas en todo el test y, opcionalmente, en casos claramente etiquetados.
- Los resultados originales usan una selección de hiperparámetros y representaciones; para nuevas comparaciones ML/QML fijar protocolo y no elegir parámetros usando el test.
- El notebook de inicio ilustra Isolation Forest convencional, pero **no reproduce toda la arquitectura CIF/ensemble**.
""")
        st.markdown("#### Enlaces a las fuentes")
        st.markdown("- [Artículo publicado en Applied Acoustics (DOI)](https://doi.org/10.1016/j.apacoust.2025.110687)")
        st.markdown("- [Preprint completo gratuito (SSRN, 41 páginas)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5077169)")
        st.markdown("- [Dataset público Lenze-QI (Zenodo)](https://zenodo.org/records/13854459)")
        st.caption("Fuentes verificadas: artículo, tabla 5 (p. 18), tabla 8 (p. 26), tabla 9 (p. 32); Meta_Data.csv, Original_Features.csv y Quick_Start_Script.ipynb publicados con el dataset.")
