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


# =========================================================================== guía desde cero
SR_EJ = 16000
N_FFT_EJ, HOP_EJ, N_MELS_EJ, N_MFCC_EJ, N_BANDAS_EJ = 1024, 512, 40, 13, 16


def senal_ejemplo(tipo, segundos=2.0, semilla=0):
    """Señal sintética con aspecto de válvula: golpes periódicos sobre ruido de fondo."""
    rng = np.random.default_rng(semilla)
    n = int(SR_EJ * segundos)
    t = np.arange(n) / SR_EJ
    ruido = 0.15 if tipo == "Más ruido de fondo" else 0.04
    x = ruido * rng.standard_normal(n)

    def golpe(t0, amp, f0=1800):
        m = t >= t0
        tt = t[m] - t0
        x[m] += amp * np.exp(-tt / 0.012) * np.sin(2 * np.pi * f0 * tt)

    for t0 in np.arange(0.1, segundos, 0.5):
        golpe(t0, 0.6)
    if tipo == "Golpe extra":
        golpe(1.3, 0.9, 1200)
    if tipo == "Tono nuevo (pieza que vibra)":
        x += 0.06 * np.sin(2 * np.pi * 3500 * t)
    if tipo == "Roce (más agudos)":
        x += 0.25 * np.diff(rng.standard_normal(n + 1))
    x = x / np.max(np.abs(x))
    return x - x.mean()


def _mel(sr):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    puntos = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), N_MELS_EJ + 2))
    bins = np.floor((N_FFT_EJ + 1) * puntos / sr).astype(int)
    fb = np.zeros((N_MELS_EJ, N_FFT_EJ // 2 + 1))
    for i in range(1, N_MELS_EJ + 1):
        a, b, c = bins[i - 1], bins[i], bins[i + 1]
        if b > a:
            fb[i - 1, a:b] = (np.arange(a, b) - a) / (b - a)
        if c > b:
            fb[i - 1, b:c] = (c - np.arange(b, c)) / (c - b)
    return fb


def _dct2(m, k):
    n = m.shape[1]
    j = np.arange(n)
    base = np.cos(np.pi * np.outer(np.arange(k), 2 * j + 1) / (2 * n))
    esc = np.full(k, np.sqrt(2 / n))
    esc[0] = np.sqrt(1 / n)
    return (m @ base.T) * esc


def espectro_medio(x):
    tramas = np.lib.stride_tricks.sliding_window_view(x, N_FFT_EJ)[::HOP_EJ]
    espec = np.abs(np.fft.rfft(tramas * np.hanning(N_FFT_EJ), axis=1)) ** 2
    fr = np.fft.rfftfreq(N_FFT_EJ, 1 / SR_EJ)
    return fr, espec.mean(axis=0), tramas, espec


def calcular(x):
    """Réplica simplificada (sin scipy) de variables() en extract_audio_features.py."""
    eps = 1e-12
    f = {}
    rms = np.sqrt(np.mean(x ** 2))
    pico = np.max(np.abs(x))
    d = x - x.mean()
    sd = d.std() + eps
    f["rms"] = rms
    f["rms_db"] = 20 * np.log10(rms + eps)
    f["pico"] = pico
    f["factor_cresta"] = pico / (rms + eps)
    f["asimetria"] = np.mean(d ** 3) / sd ** 3
    f["curtosis"] = np.mean(d ** 4) / sd ** 4 - 3
    f["cruces_por_cero"] = np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8))))
    fr, psd, tramas, espec = espectro_medio(x)
    rms_t = np.sqrt(np.mean(tramas ** 2, axis=1))
    f["rms_tramas_cv"] = rms_t.std() / (rms_t.mean() + eps)
    f["rms_tramas_max_media"] = rms_t.max() / (rms_t.mean() + eps)
    p = psd / (psd.sum() + eps)
    c = np.sum(fr * p)
    f["centroide_hz"] = c
    f["ancho_banda_hz"] = np.sqrt(np.sum(((fr - c) ** 2) * p))
    f["rolloff85_hz"] = fr[np.searchsorted(np.cumsum(p), 0.85)]
    f["planitud"] = np.exp(np.mean(np.log(psd + eps))) / (np.mean(psd) + eps)
    f["entropia_espectral"] = -np.sum(p * np.log2(p + eps)) / np.log2(len(p))
    f["frecuencia_dominante_hz"] = fr[np.argmax(psd)]
    bordes = np.linspace(0, SR_EJ / 2, N_BANDAS_EJ + 1)
    for i in range(N_BANDAS_EJ):
        sel = (fr >= bordes[i]) & (fr < bordes[i + 1] if i < N_BANDAS_EJ - 1 else fr <= bordes[i + 1])
        f[f"banda_{i:02d}_db"] = 10 * np.log10(p[sel].sum() + eps)
    norm = espec / (espec.sum(axis=1, keepdims=True) + eps)
    f["flujo_espectral"] = np.mean(np.sqrt(np.sum(np.diff(norm, axis=0) ** 2, axis=1)))
    mfcc = _dct2(np.log(espec @ _mel(SR_EJ).T + eps), N_MFCC_EJ)
    for i in range(N_MFCC_EJ):
        f[f"mfcc_{i:02d}_media"] = mfcc[:, i].mean()
        f[f"mfcc_{i:02d}_std"] = mfcc[:, i].std()
    return f, fr, psd, rms_t


@st.cache_data
def ejemplo(tipo):
    x = senal_ejemplo(tipo)
    f, fr, psd, rms_t = calcular(x)
    return x, f, fr, psd, rms_t


def grafico_onda(x, titulo, ms=None, color="#4C78A8"):
    if ms:
        x = x[: int(SR_EJ * ms / 1000)]
    paso = max(1, len(x) // 4000)
    df = pd.DataFrame({"t": np.arange(0, len(x), paso) / SR_EJ, "v": x[::paso]})
    return alt.Chart(df).mark_line(strokeWidth=1, color=color).encode(
        x=alt.X("t:Q", title="Tiempo (s)"), y=alt.Y("v:Q", title="Amplitud")
    ).properties(height=180, title=titulo)


def grafico_espectro(series, titulo):
    filas = []
    for nombre, (fr, psd) in series.items():
        filas.append(pd.DataFrame({"Frecuencia (Hz)": fr,
                                   "Energía (dB)": 10 * np.log10(psd / psd.max() + 1e-12),
                                   "Señal": nombre}))
    df = pd.concat(filas)
    return alt.Chart(df).mark_line(strokeWidth=1.2).encode(
        x="Frecuencia (Hz):Q", y=alt.Y("Energía (dB):Q", scale=alt.Scale(domain=[-80, 0])),
        color=alt.Color("Señal:N", scale=alt.Scale(range=["#4C78A8", "#E45756"])),
    ).properties(height=240, title=titulo)


FICHAS = {
    "Tiempo": [
        ("rms / rms_db", "Intensidad media del sonido.",
         r"\mathrm{RMS}=\sqrt{\tfrac{1}{N}\sum_{n} x_n^2}\qquad \mathrm{rms\_db}=20\log_{10}(\mathrm{RMS})",
         "Es la «potencia» del sonido: se elevan los valores al cuadrado para que los positivos y "
         "los negativos no se anulen, se promedian y se deshace el cuadrado.",
         "Una válvula con suciedad puede sonar más fuerte o más apagada."),
        ("pico", "Valor absoluto máximo de la onda.", r"\max_n |x_n|",
         "El instante más intenso de toda la grabación.", "Golpes secos más fuertes de lo habitual."),
        ("factor_cresta", "Cuánto sobresale el pico respecto a la intensidad media.",
         r"\mathrm{pico}/\mathrm{RMS}",
         "Un sonido continuo y uniforme da valores bajos (en torno a 1,4 para un tono puro); un "
         "sonido de golpes aislados, valores altos.",
         "La válvula golpea al abrir y cerrar: si la avería cambia el golpe, cambia este valor."),
        ("asimetria", "Si la onda se reparte por igual hacia arriba y hacia abajo.",
         r"\tfrac{1}{N}\sum_n\left(\tfrac{x_n-\bar{x}}{\sigma}\right)^3",
         "0 indica simetría; valores positivos o negativos, que los extremos van más hacia un lado.",
         "Cambios en la forma de los golpes."),
        ("curtosis", "Peso de los valores extremos (exceso de curtosis).",
         r"\tfrac{1}{N}\sum_n\left(\tfrac{x_n-\bar{x}}{\sigma}\right)^4-3",
         "Un ruido uniforme da aproximadamente 0; una señal con impactos aislados, valores muy "
         "superiores. Es una medida clásica en el diagnóstico de rodamientos.",
         "Aparición de impactos nuevos."),
        ("cruces_por_cero", "Proporción de muestras en las que la onda cambia de signo.",
         r"\tfrac{1}{N-1}\sum_n \mathbb{1}[\mathrm{signo}(x_n)\neq \mathrm{signo}(x_{n+1})]",
         "Un sonido agudo oscila deprisa y cruza el cero muchas veces; uno grave, pocas.",
         "Roces y silbidos añaden componentes agudas."),
        ("rms_tramas_cv", "Cuánto varía la intensidad de una trama a otra.",
         r"\sigma(\mathrm{RMS}_{\text{trama}})/\overline{\mathrm{RMS}_{\text{trama}}}",
         "Se calcula el RMS de cada trama de 64 ms y se divide su desviación típica entre su media. "
         "Un sonido constante da valores bajos; uno intermitente, altos.",
         "Un funcionamiento regular que se vuelve irregular."),
        ("rms_tramas_max_media", "La trama más fuerte respecto a la media.",
         r"\max(\mathrm{RMS}_{\text{trama}})/\overline{\mathrm{RMS}_{\text{trama}}}",
         "Detecta si hay un momento puntual mucho más intenso que el resto.",
         "Un golpe aislado anómalo."),
    ],
    "Frecuencia": [
        ("centroide_hz", "Centro de gravedad del espectro medio.", r"\sum_k f_k\,p_k",
         "Con el espectro normalizado como una distribución (p_k = proporción de energía en la "
         "frecuencia f_k), es su media. Indica si el sonido es globalmente grave o agudo.",
         "El sonido se vuelve más agudo o más grave."),
        ("ancho_banda_hz", "Dispersión del espectro alrededor del centroide.",
         r"\sqrt{\sum_k (f_k-\mathrm{centroide})^2\,p_k}",
         "Es la desviación típica de esa distribución: un tono puro da un ancho pequeño; un ruido, "
         "grande.", "El rozamiento ensancha el espectro."),
        ("rolloff85_hz", "Frecuencia por debajo de la cual está el 85 % de la energía.",
         r"\min\{f_K : \textstyle\sum_{k\le K} p_k \ge 0{,}85\}",
         "Indica hasta dónde llega el grueso del sonido.", "Aparición de energía aguda nueva."),
        ("planitud", "Si el espectro es plano (ruido) o tiene picos (tonos).",
         r"\dfrac{\exp\left(\tfrac{1}{K}\sum_k \ln P_k\right)}{\tfrac{1}{K}\sum_k P_k}",
         "Cociente entre la media geométrica y la aritmética del espectro. Próximo a 1 en un ruido; "
         "próximo a 0 si la energía se concentra en unas pocas frecuencias.",
         "Aparición de un tono nuevo, como una pieza que vibra."),
        ("entropia_espectral", "Grado de desorden del espectro, entre 0 y 1.",
         r"-\sum_k p_k\log_2 p_k \,/\, \log_2 K",
         "Máxima cuando la energía se reparte por igual en todas las frecuencias; mínima cuando "
         "está en una sola.", "Más ruido, o un sonido más limpio de lo habitual."),
        ("frecuencia_dominante_hz", "Frecuencia con más energía.", r"\arg\max_k P_k",
         "El «tono principal» de la grabación.", "Cambio del tono característico de la máquina."),
        ("flujo_espectral", "Cuánto cambia el espectro de una trama a la siguiente.",
         r"\overline{\left\lVert \hat{S}_{t+1}-\hat{S}_t \right\rVert_2}",
         "Se normaliza el espectro de cada trama, se mide la distancia con el de la trama "
         "siguiente y se promedia. Un sonido estable da valores bajos.",
         "Cambios bruscos, como golpes o atascos."),
    ],
}


def ficha(nombre, que, formula, como, valvula, valores=None):
    with st.expander(f"`{nombre}` · {que}"):
        st.latex(formula)
        st.markdown(f"**Cómo interpretarla.** {como}\n\n**Por qué puede reflejar una avería.** "
                    f"{valvula}")
        if valores is not None:
            st.caption(valores)


def pestaña_guia():
    st.markdown("""
Esta guía explica desde cero cómo se transforma una grabación en las 58 características de la
tabla. Los ejemplos utilizan una **señal sintética de 2 s** que imita a una válvula (golpes
periódicos sobre ruido de fondo), generada en la propia página; los audios reales no se publican
en el repositorio. Los cálculos replican los de `extract_audio_features.py`.
""")

    # 1 ------------------------------------------------------------------------
    st.header("1. Qué es un sonido")
    st.markdown("""
**El sonido es una onda.** Cuando una máquina funciona, hace vibrar el aire: la presión sube y baja
muy deprisa alrededor de su valor normal. Esa subida y bajada que se repite es una **onda**, y cada
ciclo completo (sube, baja y vuelve al punto de partida) es una **oscilación**.

Una onda se describe con dos magnitudes:

- **Amplitud:** cuánto sube y baja la presión. Indica si el sonido es **fuerte o flojo**.
- **Frecuencia:** cuántas oscilaciones completa la onda en un segundo. Se mide en **hercios (Hz)** e
  indica si el sonido es **grave o agudo**. Una onda de 500 Hz oscila 500 veces por segundo (grave);
  una de 5.000 Hz, 5.000 veces (agudo). Equivalentemente, cada oscilación de una onda de 500 Hz dura
  1/500 s.
""")
    tc = np.linspace(0, 0.004, 800)
    ondas = pd.concat([
        pd.DataFrame({"Tiempo (ms)": tc * 1000, "Presión": a * np.sin(2 * np.pi * f * tc), "Onda": n})
        for f, a, n in [(500, 1.0, "500 Hz, fuerte"), (500, 0.4, "500 Hz, flojo"),
                        (2000, 1.0, "2.000 Hz, fuerte")]])
    st.altair_chart(alt.Chart(ondas).mark_line().encode(
        x="Tiempo (ms):Q", y="Presión:Q", color="Onda:N"
    ).properties(height=200, title="La amplitud (altura) indica la intensidad; la frecuencia "
                                   "(oscilaciones por segundo), el tono"))

    st.subheader("Los sonidos reales son muchas ondas sumadas")
    st.markdown("""
Una onda de una única frecuencia, llamada **tono puro**, es el sonido más simple que existe (un
diapasón o un pitido) y casi nunca se da en la realidad. Cuando una válvula funciona, a la vez:

- el motor produce un zumbido grave (por ejemplo, a 100 Hz),
- la pieza metálica vibra con un tono más agudo (por ejemplo, a 2.000 Hz),
- el paso del aire genera un siseo formado por muchas frecuencias agudas,
- y cada golpe de cierre añade otras frecuencias.

Todas esas ondas llegan al aire al mismo tiempo y se **suman**: en cada instante, la presión es la
suma de todas ellas. El micrófono no las recibe por separado, sino ya sumadas en **una sola onda
compleja**, que es la que contiene el fichero WAV. Ocurre lo mismo con un acorde de piano: se oye un
único sonido, pero está formado por varias notas que el oído es capaz de distinguir.

Por eso, cuando se habla de «las frecuencias» de un sonido, se hace referencia a cada una de las
ondas que lo forman, nombradas por su frecuencia; también se denominan **componentes de
frecuencia**. Una avería suele modificar algunas de ellas: aparece una nueva, una se intensifica o
crece el siseo.
""")
    tm = np.linspace(0, 0.01, 1000)
    comps = {"100 Hz (motor)": 0.8 * np.sin(2 * np.pi * 100 * tm),
             "2.000 Hz (pieza)": 0.4 * np.sin(2 * np.pi * 2000 * tm),
             "3.100 Hz (siseo)": 0.25 * np.sin(2 * np.pi * 3100 * tm)}
    comps["Suma (lo que graba el micrófono)"] = sum(comps.values())
    df_s = pd.concat([pd.DataFrame({"Tiempo (ms)": tm * 1000, "Presión": v, "Onda": k})
                      for k, v in comps.items()])
    st.altair_chart(alt.Chart(df_s).mark_line(strokeWidth=1.2).encode(
        x="Tiempo (ms):Q", y="Presión:Q",
        row=alt.Row("Onda:N", title=None, sort=list(comps), header=alt.Header(labelAngle=0, labelAlign="left")),
    ).properties(height=70, width=600, title="Tres componentes y su suma"))

    st.subheader("Cómo se digitaliza: muestras y frecuencia de muestreo")
    st.markdown("""
Un ordenador no puede guardar una onda continua. El micrófono mide la presión a intervalos
regulares, y cada medida es una **muestra**: un número que indica la presión (la amplitud) en ese
instante. La **frecuencia de muestreo** es el número de muestras por segundo. En los tres conjuntos
MIMII es de **16.000 muestras por segundo (16 kHz)**, de modo que una grabación de 10 s son
160.000 números. Cada muestra se guarda con 16 bits de resolución; el script la convierte a un valor
entre −1 y 1 y resta la media, para que la señal quede centrada en cero.
""")
    t = np.arange(0, 0.004, 1 / SR_EJ)
    df_c = pd.DataFrame({"Tiempo (ms)": tc * 1000, "Amplitud": np.sin(2 * np.pi * 1000 * tc)})
    df_m = pd.DataFrame({"Tiempo (ms)": t * 1000, "Amplitud": np.sin(2 * np.pi * 1000 * t)})
    st.altair_chart(
        (alt.Chart(df_c).mark_line(color="#9AA6B2").encode(x="Tiempo (ms):Q", y="Amplitud:Q")
         + alt.Chart(df_m).mark_point(filled=True, color="#E45756", size=40)
         .encode(x="Tiempo (ms):Q", y="Amplitud:Q"))
        .properties(height=200, title="Un tono de 1.000 Hz durante 4 ms: la línea es el sonido "
                    "continuo y los puntos, las muestras que se guardan (16 por milisegundo)"))

    st.info("**Dos frecuencias distintas.** La **frecuencia** (a secas) es una propiedad del "
            "sonido: cuántas oscilaciones por segundo hace cada onda que lo forma; en MIMII, entre 0 "
            "y 8.000 Hz. La **frecuencia de muestreo** es una propiedad de la grabación: cuántas "
            "medidas por segundo toma el micrófono; en MIMII, 16.000, fija. Ambas se expresan en Hz, "
            "pero la segunda siempre lleva el complemento «de muestreo».")

    st.subheader("Por qué el límite es 8.000 Hz: el teorema de muestreo")
    st.markdown("""
El **teorema de muestreo de Nyquist-Shannon** establece que, para poder reconstruir una onda a
partir de sus muestras, hacen falta **al menos dos muestras por oscilación** (en la práctica, una en
la parte alta y otra en la baja). Con 16.000 muestras por segundo, solo pueden representarse ondas
de hasta **16.000 / 2 = 8.000 oscilaciones por segundo**, es decir, 8.000 Hz. Esta mitad se
denomina **frecuencia de Nyquist**.

Conviene precisar tres aspectos:

- **No se descartan muestras:** se utilizan las 16.000. Lo limitado es la frecuencia máxima del
  sonido que puede captarse.
- **El límite no lo impone el procesado:** es una consecuencia inevitable de medir 16.000 veces por
  segundo. El script no recorta nada; recibe los datos tal como vienen.
- **La amplitud no se ve afectada:** la frecuencia de muestreo solo limita lo rápido que puede
  oscilar una onda, no su intensidad. La precisión de cada medida depende de la resolución (16 bits).

**Qué ocurre por encima de 8.000 Hz: el *aliasing*.** Una onda más rápida que la frecuencia de
Nyquist no se pierde sin más: sus muestras coinciden con las de una onda más lenta y aparece como
una frecuencia falsa. Una onda de 10.000 Hz se confundiría con una de 6.000 Hz (16.000 − 10.000). Es
el mismo efecto que hace que, en un vídeo, las ruedas de un coche parezcan girar despacio o hacia
atrás: la cámara toma pocas imágenes por segundo para la velocidad de la rueda. Para evitarlo, los
equipos de grabación aplican un **filtro antialiasing** antes de muestrear, que elimina todo lo que
supera la frecuencia de Nyquist. Es la práctica estándar, por lo que se asume que los audios de MIMII
solo contienen frecuencias de 0 a 8.000 Hz.

**Orden real del proceso:**

1. La máquina emite una mezcla de ondas, algunas por encima de 8.000 Hz.
2. El equipo de grabación filtra lo que supera 8.000 Hz.
3. Mide 16.000 veces por segundo y guarda el fichero WAV.
4. El script lee el WAV, que ya solo contiene frecuencias de 0 a 8.000 Hz.

En consecuencia, todas las características de frecuencia toman valores entre 0 y 8.000 Hz, y las 16
bandas de energía tienen 500 Hz de ancho (16 × 500 = 8.000).
""")
    tal = np.linspace(0, 0.002, 2000)
    ts = np.arange(0, 0.002, 1 / SR_EJ)
    df_al = pd.concat([
        pd.DataFrame({"Tiempo (ms)": tal * 1000, "Amplitud": np.sin(2 * np.pi * 10000 * tal),
                      "Onda": "Real: 10.000 Hz"}),
        pd.DataFrame({"Tiempo (ms)": tal * 1000, "Amplitud": -np.sin(2 * np.pi * 6000 * tal),
                      "Onda": "Aparente: 6.000 Hz"})])
    df_pt = pd.DataFrame({"Tiempo (ms)": ts * 1000, "Amplitud": np.sin(2 * np.pi * 10000 * ts)})
    st.altair_chart(
        (alt.Chart(df_al).mark_line(strokeWidth=1.2).encode(
            x="Tiempo (ms):Q", y="Amplitud:Q",
            color=alt.Color("Onda:N", scale=alt.Scale(range=["#E45756", "#9AA6B2"])))
         + alt.Chart(df_pt).mark_point(filled=True, color="black", size=45)
         .encode(x="Tiempo (ms):Q", y="Amplitud:Q"))
        .properties(height=220, title="Aliasing: las muestras (puntos) de una onda de 10.000 Hz "
                    "coinciden con las de una de 6.000 Hz"))

    # 2 ------------------------------------------------------------------------
    st.header("2. Tiempo y frecuencia: el espectro")
    st.markdown("""
Una señal puede describirse de dos formas equivalentes:

- **En el tiempo:** cómo varía la amplitud instante a instante (la onda sumada que graba el
  micrófono).
- **En la frecuencia:** qué componentes de frecuencia la forman y cuánta energía tiene cada una. Esta
  descripción es el **espectro**.

Observando solo la onda sumada es prácticamente imposible saber qué frecuencias contiene. La
**transformada de Fourier** realiza la separación, igual que el oído distingue las notas de un
acorde; la **FFT** es el algoritmo rápido para calcularla. En el ejemplo se suman dos tonos (500 Hz
y 2.500 Hz): en el tiempo la onda resulta difícil de interpretar, mientras que en el espectro
aparecen dos picos claros, uno por tono.

Como las averías suelen alterar componentes concretos (una frecuencia nueva, una más intensa o más
siseo), y esos cambios apenas se aprecian en la onda pero sí en el espectro, la mayoría de las 58
características se calculan sobre el espectro.
""")
    tt = np.arange(0, 0.02, 1 / SR_EJ)
    suma = np.sin(2 * np.pi * 500 * tt) + 0.5 * np.sin(2 * np.pi * 2500 * tt)
    larga = np.sin(2 * np.pi * 500 * np.arange(SR_EJ) / SR_EJ) + \
        0.5 * np.sin(2 * np.pi * 2500 * np.arange(SR_EJ) / SR_EJ)
    fr2, psd2, _, _ = espectro_medio(larga)
    c1, c2 = st.columns(2)
    c1.altair_chart(alt.Chart(pd.DataFrame({"Tiempo (ms)": tt * 1000, "Amplitud": suma}))
                    .mark_line().encode(x="Tiempo (ms):Q", y="Amplitud:Q")
                    .properties(height=220, title="En el tiempo: 20 ms de la suma"))
    c2.altair_chart(alt.Chart(pd.DataFrame({"Frecuencia (Hz)": fr2,
                                            "Energía": psd2 / psd2.max()}))
                    .mark_line(color="#E45756").encode(x="Frecuencia (Hz):Q", y="Energía:Q")
                    .properties(height=220, title="En la frecuencia: dos picos"))

    # 3 ------------------------------------------------------------------------
    st.header("3. Tramas: analizar el sonido por trozos")
    st.markdown("""
El sonido de una máquina no es igual durante los 10 s: la válvula, por ejemplo, alterna golpes y
silencios. Si se calculara un único espectro de toda la grabación, se mezclaría todo. Por eso la
señal se divide en **tramas** de 1.024 muestras (64 ms) que avanzan de 512 en 512 (se solapan a la
mitad), unas 300 por grabación. Antes de calcular el espectro de cada trama se aplica una
**ventana de Hann**, que suaviza sus bordes para evitar distorsiones artificiales.

Después hay que **resumir** cada grabación en una sola fila. El script lo hace de tres maneras:

- Algunas medidas se calculan sobre la **señal completa** (RMS, pico, curtosis…).
- Otras se calculan **por trama** y se resumen con la media, la desviación típica o el máximo
  (intensidad por trama, flujo espectral, MFCC).
- Las medidas de frecuencia y las bandas se calculan sobre el **espectro medio**: el promedio de
  los espectros de todas las tramas (método de Welch).

El gráfico muestra la intensidad (RMS) de cada trama de la señal de ejemplo: cada pico es un golpe
de la válvula.
""")
    x0, f0, fr0, psd0, rms_t0 = ejemplo("Normal")
    st.altair_chart(alt.Chart(pd.DataFrame({"Trama": np.arange(len(rms_t0)), "RMS": rms_t0}))
                    .mark_bar(color="#4C78A8").encode(x="Trama:Q", y="RMS:Q")
                    .properties(height=180, title="RMS por trama (señal de ejemplo normal)"))

    # 4 ------------------------------------------------------------------------
    st.header("4. Las características, una a una")
    st.markdown("""
El selector permite comparar la señal de ejemplo normal con una versión modificada que imita un
tipo de cambio. Las gráficas y la tabla muestran cómo responde cada característica. Los cambios
son exagerados para que se aprecien; en los datos reales las diferencias son mucho más sutiles.
""")
    tipo = st.selectbox("Modificación", ["Golpe extra", "Tono nuevo (pieza que vibra)",
                                         "Roce (más agudos)", "Más ruido de fondo"])
    x1, f1, fr1, psd1, _ = ejemplo(tipo)
    c1, c2 = st.columns(2)
    c1.altair_chart(grafico_onda(x0, "Onda: normal"))
    c2.altair_chart(grafico_onda(x1, f"Onda: {tipo.lower()}", color="#E45756"))
    st.altair_chart(grafico_espectro({"Normal": (fr0, psd0), tipo: (fr1, psd1)},
                                     "Espectro medio (0 dB = frecuencia con más energía)"))
    claves = [k for k in f0 if not k.startswith(("banda_", "mfcc_"))]
    comp = pd.DataFrame({"Característica": claves,
                         "Normal": [f0[k] for k in claves],
                         tipo: [f1[k] for k in claves]})
    comp["Cambio (%)"] = 100 * (comp[tipo] - comp["Normal"]) / comp["Normal"].abs().replace(0, np.nan)
    st.dataframe(comp.round(3), hide_index=True)

    st.subheader("Familia 1 · Forma de onda (tiempo)")
    st.markdown("Se calculan sobre la onda, sin pasar a frecuencias. Describen cuánto suena y cómo "
                "son los golpes.")
    for fila in FICHAS["Tiempo"]:
        ficha(*fila)

    st.subheader("Familia 2 · Espectro (frecuencia)")
    st.markdown("Se calculan sobre el espectro medio, salvo el flujo espectral, que compara tramas "
                "consecutivas. Describen de qué frecuencias está hecho el sonido.")
    for fila in FICHAS["Frecuencia"]:
        ficha(*fila)

    st.subheader("Familia 3 · Energía por bandas (16 columnas)")
    st.markdown("""
`banda_00_db` a `banda_15_db`. El espectro medio se divide en 16 tramos iguales de 500 Hz
(banda_00 = 0–500 Hz, banda_01 = 500–1.000 Hz… banda_15 = 7.500–8.000 Hz) y se calcula qué
proporción de la energía total cae en cada uno, expresada en decibelios:
""")
    st.latex(r"\mathrm{banda}_i = 10\log_{10}\Big(\textstyle\sum_{k \in i} p_k\Big)")
    st.markdown("""
Los valores son negativos: −3 dB equivale a la mitad de la energía, −10 dB a la décima parte y
−20 dB a la centésima. Funciona como un ecualizador: indica qué zonas del espectro concentran el
sonido. Una avería suele alterar una zona concreta; por ejemplo, un tono nuevo de 3.500 Hz eleva
`banda_07_db`.
""")
    bandas = pd.DataFrame({
        "Banda": [f"{i:02d}" for i in range(16)] * 2,
        "dB": [f0[f"banda_{i:02d}_db"] for i in range(16)] + [f1[f"banda_{i:02d}_db"] for i in range(16)],
        "Señal": ["Normal"] * 16 + [tipo] * 16})
    st.altair_chart(alt.Chart(bandas).mark_bar().encode(
        x=alt.X("Banda:N", title="Banda (500 Hz cada una)", axis=alt.Axis(labelAngle=0)),
        xOffset="Señal:N", y=alt.Y("dB:Q", title="Proporción de energía (dB)"),
        color=alt.Color("Señal:N", scale=alt.Scale(range=["#4C78A8", "#E45756"])),
    ).properties(height=260))

    st.subheader("Familia 4 · Timbre: MFCC (26 columnas)")
    st.markdown("""
Los **MFCC** (coeficientes cepstrales en frecuencia Mel) son la representación de referencia en
reconocimiento de voz y de sonidos. Describen la **forma general del espectro**, que es lo que el
oído percibe como timbre: lo que distingue un violín de una flauta que tocan la misma nota. Se
calculan en cuatro pasos para cada trama:

1. **Espectro de la trama** (FFT con ventana de Hann).
2. **Filtros Mel:** se agrupa el espectro en 40 bandas triangulares en **escala Mel**, una escala
   que imita al oído humano: bandas estrechas en los graves, donde se distinguen pequeñas
   diferencias, y anchas en los agudos.
3. **Logaritmo** de la energía de cada banda, porque el oído percibe la intensidad de forma
   logarítmica.
4. **Transformada del coseno (DCT):** comprime las 40 bandas en unos pocos coeficientes que
   resumen la forma del espectro, del más general al más detallado. Se conservan los 13 primeros.

`mfcc_00` refleja sobre todo la energía global; `mfcc_01` indica, de forma aproximada, si
predominan graves o agudos; los siguientes describen detalles cada vez más finos de la forma del
espectro. De cada coeficiente se guarda la **media** a lo largo de las tramas (cómo es el timbre
en conjunto) y la **desviación típica** (cuánto cambia durante la grabación): 13 × 2 = 26
columnas.
""")
    fb = _mel(SR_EJ)
    fr_fb = np.fft.rfftfreq(N_FFT_EJ, 1 / SR_EJ)
    filtros = pd.concat([pd.DataFrame({"Frecuencia (Hz)": fr_fb, "Peso": fb[i], "Filtro": i})
                         for i in range(0, N_MELS_EJ, 3)])
    st.altair_chart(alt.Chart(filtros).mark_line(strokeWidth=1).encode(
        x="Frecuencia (Hz):Q", y="Peso:Q", color=alt.Color("Filtro:N", legend=None)
    ).properties(height=200, title="Algunos de los 40 filtros Mel: estrechos en los graves y "
                                   "anchos en los agudos"))
    mf = pd.DataFrame({
        "Coeficiente": [f"{i:02d}" for i in range(13)] * 2,
        "Media": [f0[f"mfcc_{i:02d}_media"] for i in range(13)] + [f1[f"mfcc_{i:02d}_media"] for i in range(13)],
        "Señal": ["Normal"] * 13 + [tipo] * 13})
    st.altair_chart(alt.Chart(mf).mark_bar().encode(
        x=alt.X("Coeficiente:N", axis=alt.Axis(labelAngle=0)), xOffset="Señal:N",
        y=alt.Y("Media:Q", title="Valor medio del MFCC"),
        color=alt.Color("Señal:N", scale=alt.Scale(range=["#4C78A8", "#E45756"])),
    ).properties(height=240, title="Media de los 13 MFCC"))

    # 5 ------------------------------------------------------------------------
    st.header("5. Cómo se eligieron y qué alternativas hay")
    st.markdown("""
**Criterios.** El conjunto de 58 características se diseñó con cuatro criterios:

- **Cubrir aspectos distintos del sonido:** intensidad y golpes (tiempo), contenido en frecuencia
  (espectro), reparto por zonas (bandas) y timbre (MFCC). Si una avería no se refleja en una
  familia, puede hacerlo en otra.
- **Usar medidas estándar y explicables:** proceden del análisis de audio (centroide, planitud,
  MFCC), del reconocimiento de voz (MFCC) y del diagnóstico de máquinas por vibraciones (factor de
  cresta y curtosis). Cada una tiene un significado físico.
- **Tamaño compatible con QML:** unas decenas de números por grabación, frente a 160.000.
- **Misma representación para todos:** los modelos clásicos y los cuánticos usan las mismas
  columnas, lo que permite una comparación justa.

**Qué se pierde.** Resumir 160.000 valores en 58 implica perder información, de forma deliberada.
La cuestión es si se conserva lo que distingue una avería. Los resultados obtenidos indican que
contienen información útil (los clasificadores supervisados superan 0,9 de AUROC), pero los
modelos de una clase rinden poco en MIMII-DUE y MIMII-DG, lo que sugiere que podrían no capturar
todo lo relevante (riesgo R1 de la memoria).

**Alternativas.**

| Representación | Descripción | Ventajas | Inconvenientes |
|---|---|---|---|
| Características resumidas (actual) | 58 medidas por grabación | Compactas, explicables, aptas para QML | Pierden la evolución temporal detallada |
| Espectrograma log-Mel | Energía en bandas Mel para cada trama (por ejemplo, 40 × 300 valores) | Es la entrada de los modelos de referencia y de los mejores resultados en DCASE | Demasiado grande para codificar directamente en qubits |
| Representaciones aprendidas (*embeddings*) | Vectores producidos por redes neuronales preentrenadas en audio | Suelen captar mejor el contenido | Poco interpretables; dependen de modelos externos |
| Selección o reducción de variables | Quedarse con las más informativas, o PCA | Menos variables, menos qubits | Hay que validar que no se pierde la señal útil |

La reducción del número de variables será necesaria en cualquier caso antes de pasar a modelos
cuánticos, que solo admiten unas pocas variables por qubit.
""")


# =========================================================================== el código
def pestaña_codigo():
    st.markdown("""
Esta pestaña recorre `scripts/extract_audio_features.py` en el orden en que se ejecuta. El
fichero tiene unas 250 líneas y se organiza en tres bloques: **lectura y etiquetas**,
**variables** y **programa principal**.
""")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#EEF3FA", color="#4C78A8",
  fontname="sans-serif", fontsize=11];
  m [label="main()\\nlee las opciones"]; i [label="iterar_wavs()\\nrecorre los zip"];
  e [label="etiquetar()\\nmáquina, ID/sección,\\ndominio, etiqueta"];
  l [label="leer_wav()\\ncanal y normalización"]; v [label="variables()\\n58 números"];
  g [label="CSV\\ndata/audio_features_*.csv", fillcolor="#FBE3E3", color="#E45756"];
  m -> i -> e -> l -> v -> g;
}
""")

    st.subheader("1. Cabecera y constantes")
    st.code('''N_FFT, HOP, N_MELS, N_MFCC, N_BANDAS = 1024, 512, 40, 13, 16''', language="python")
    st.markdown("""
Fija los parámetros comunes: tramas de 1.024 muestras que avanzan de 512 en 512, 40 filtros Mel,
13 MFCC y 16 bandas. También define dos expresiones regulares: `PATRON_DCASE`, que extrae del
nombre de los ficheros de MIMII-DUE y MIMII-DG la sección, el dominio, la partición y la etiqueta,
y `PATRON_SNR`, que extrae el nivel de ruido del nombre del zip de MIMII (`0_dB_valve.zip` → 0).
""")

    st.subheader("2. `iterar_wavs()`: recorrer los ficheros")
    st.code('''with zipfile.ZipFile(z) as zf:
    for n in zf.namelist():
        if n.lower().endswith(".wav") and "__MACOSX" not in n:
            yield PurePosixPath(n), z.name, (lambda zf=zf, n=n: zf.read(n))''', language="python")
    st.markdown("""
Abre cada zip y recorre los WAV que contiene **sin descomprimirlo**. Ignora los ficheros ocultos
que añade macOS al comprimir (`__MACOSX`). Para cada WAV devuelve su ruta, el nombre del zip y una
función que lee sus bytes solo cuando hace falta, lo que ahorra memoria. También admite carpetas ya
descomprimidas.
""")

    st.subheader("3. `maquina_de()` y `etiquetar()`: identificar cada grabación")
    st.code('''# MIMII: la etiqueta y el ID salen de las carpetas
clase = "anomaly" if "abnormal" in partes else ("normal" if "normal" in partes else None)
grupo = next((p for p in partes if p.startswith("id_")), None)
# MIMII-DUE y MIMII-DG: todo sale del nombre del fichero
m = PATRON_DCASE.search(ruta.name)   # section_00_source_train_normal_0003...''', language="python")
    st.markdown("""
`maquina_de()` deduce el tipo de máquina de la ruta (la carpeta anterior a `train`/`test`, o un
nombre conocido como `valve`). `etiquetar()` construye la identificación de cada grabación:

- **MIMII:** etiqueta por la carpeta (`normal` o `abnormal`), ID por la carpeta `id_XX` y nivel de
  ruido por el nombre del zip. No hay dominio ni partición.
- **MIMII-DUE y MIMII-DG:** sección, dominio, partición y etiqueta, extraídos del nombre del
  fichero con `PATRON_DCASE`.

Si un nombre no encaja con el patrón esperado, la grabación no se procesa y se anota en el fichero
de avisos.
""")

    st.subheader("4. `leer_wav()`: leer el audio")
    st.code('''sr, x = wavfile.read(io.BytesIO(datos))
if x.ndim == 2:                       # varios canales (MIMII)
    x = x[:, min(canal, x.shape[1] - 1)]
x = x.astype(np.float64) / np.iinfo(x.dtype).max   # enteros → entre −1 y 1
return sr, x - x.mean()               # centrar en cero''', language="python")
    st.markdown("""
Lee la frecuencia de muestreo (`sr`) y las muestras. Si el WAV tiene varios canales, se queda con
la columna indicada en `--channel`. Las muestras vienen como enteros de 16 bits; se dividen por el
máximo posible para que queden entre −1 y 1, y se les resta su media para eliminar cualquier
desplazamiento constante.
""")

    st.subheader("5. `banco_mel()`: los filtros Mel")
    st.markdown("""
Construye la matriz de 40 filtros triangulares en escala Mel usada en los MFCC (ver la pestaña
«Guía desde cero»). Convierte los hercios a Mel con `2595 · log10(1 + f/700)`, reparte 42 puntos
equidistantes en esa escala y coloca un triángulo entre cada tres puntos consecutivos. El
resultado se guarda en memoria para no recalcularlo en cada grabación.
""")

    st.subheader("6. `variables()`: las 58 características")
    st.code('''rms = np.sqrt(np.mean(x ** 2))                          # forma de onda
tramas = sliding_window_view(x, N_FFT)[::HOP]           # tramas de 1.024, salto 512
fr, psd = signal.welch(x, fs=sr, nperseg=N_FFT)         # espectro medio
p = psd / psd.sum()                                     # espectro como proporciones
espec = np.abs(np.fft.rfft(tramas * np.hanning(N_FFT), axis=1)) ** 2   # espectrograma
log_mel = np.log(espec @ banco_mel(sr).T)               # 40 bandas Mel por trama
mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :13]''', language="python")
    st.markdown("""
Calcula todas las características de una grabación en cinco bloques:

1. **Forma de onda:** `rms`, `rms_db`, `pico`, `factor_cresta`, `asimetria`, `curtosis` (con
   `scipy.stats`, como exceso de curtosis) y `cruces_por_cero`, sobre la señal completa.
2. **Intensidad por trama:** divide la señal en tramas y calcula el RMS de cada una para obtener
   `rms_tramas_cv` y `rms_tramas_max_media`.
3. **Espectro medio:** con `scipy.signal.welch`, que promedia los espectros de tramas de 1.024
   muestras. Sobre él se calculan el centroide, el ancho de banda, el rolloff, la planitud, la
   entropía y la frecuencia dominante.
4. **Bandas:** suma la proporción de energía en 16 tramos de 500 Hz y la pasa a decibelios.
5. **Espectrograma, flujo y MFCC:** calcula el espectro de cada trama con ventana de Hann. Con él
   obtiene el flujo espectral y, aplicando los filtros Mel, el logaritmo y la DCT, los 13 MFCC, de
   los que guarda media y desviación típica.

Se suma un valor diminuto (`eps = 1e-12`) en divisiones y logaritmos para evitar errores con
valores nulos.
""")

    st.subheader("7. `main()`: el programa principal")
    st.code('''python scripts/extract_audio_features.py --dataset MIMII --input datos/MIMII \\
       --machines valve --channel 0 [--limit 50]''', language="bash")
    st.markdown("""
1. **Lee las opciones:** conjunto (`--dataset`), carpeta o zip de entrada (`--input`), máquinas
   (`--machines`), canal (`--channel`) y, para pruebas rápidas, un máximo de grabaciones por
   máquina y clase (`--limit`).
2. **Recorre los WAV**, los identifica, filtra las máquinas pedidas, lee el audio y calcula las
   variables. Cada fila incluye los metadatos (`dataset`, `machine_type`, `group`, `domain`,
   `split`, `label`, `snr_db`, `y`, `sample_rate_hz`, `duracion_s`, `archivo`) y las 58
   características. Cada 500 grabaciones informa del progreso.
3. **Redondea** las características a 6 cifras significativas para reducir el tamaño del CSV.
4. **Guarda** `data/audio_features_<dataset>.csv`. Si el fichero ya existía, sustituye solo las
   filas de las máquinas procesadas y conserva el resto, de modo que pueden añadirse máquinas
   poco a poco.
5. **Registra los avisos** (nombres no reconocidos o errores de lectura) en
   `data/audio_features_warnings.csv` e imprime un resumen con el número de grabaciones normales y
   anómalas por máquina.
""")
    st.info("La ejecución con la válvula de MIMII a 0 dB procesó 4.170 grabaciones en unos 280 s "
            "(unos 70 ms por grabación), sin avisos.")


# --------------------------------------------------------------------------- cabecera
st.title("Del audio a la tabla")
st.caption("Cómo se convierte cada grabación en una fila de variables numéricas, qué "
           "características se calculan y por qué.")

tab_vis, tab_guia, tab_cod = st.tabs(["Visión general", "Guía desde cero", "El código paso a paso"])

with tab_vis:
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
      f [label="Resumir por\\ngrabación"];
      g [label="Una fila\\n(58 números)", fillcolor="#FBE3E3", color="#E45756"];
      a -> b -> c -> d -> e -> f -> g;
    }
    """)
    st.markdown("""
    1. **Lectura y elección del canal.** MIMII graba con 8 micrófonos (8 canales); MIMII-DUE y
       MIMII-DG publican solo el primero. Para que los tres conjuntos sean comparables, en MIMII se
       usa también el primer canal (`--channel 0`, ya que Python numera desde 0). El script lee los
       WAV directamente desde los zip, sin descomprimirlos.
    2. **Normalización y características de la señal completa.** Los valores se escalan entre −1 y
       1 y se les resta su media. Algunas medidas se calculan directamente sobre los 160.000 valores:
       intensidad media, valor máximo, presencia de golpes, etc.
    3. **División en tramas.** El sonido cambia a lo largo de los 10 s, por lo que la señal se divide
       en fragmentos cortos, llamados tramas, de 1.024 valores (64 ms). Cada trama empieza 512 valores
       (32 ms) después de la anterior, de modo que se solapan a la mitad. Resultan unas 300 tramas por
       grabación.
    4. **Paso a frecuencias.** Cualquier sonido puede describirse como una suma de tonos de distintas
       frecuencias, de los graves a los agudos. La transformada rápida de Fourier (FFT) calcula, para
       cada trama, cuánta energía hay en cada frecuencia. Ese resultado es el **espectro**, y la
       sucesión de espectros a lo largo del tiempo es el **espectrograma**. Promediando los espectros
       de todas las tramas se obtiene el **espectro medio** de la grabación (método de Welch).
    5. **Resumen por grabación.** Lo calculado en cada trama se reduce a unos pocos números por
       grabación, de forma distinta según la familia:
       - **Tiempo** (`rms`, `pico`, `curtosis`…): se calculan directamente sobre la señal completa.
       - **Intensidad por trama:** se resume en cuánto varía de una trama a otra (`rms_tramas_cv`) y
         en la trama más fuerte respecto a la media (`rms_tramas_max_media`).
       - **Frecuencia y bandas:** se calculan sobre el espectro medio de la grabación.
       - **Flujo espectral:** media, a lo largo de las tramas, de cuánto cambia el espectro entre una
         trama y la siguiente.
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
                "Peso de los valores extremos. Se calcula como exceso de curtosis: una señal sin "
                "golpes da aproximadamente 0; una con impactos, valores mucho mayores",
                "Si la onda se desplaza más hacia valores positivos o negativos",
                "Proporción de muestras en las que la onda cruza el cero; aproximación sencilla de lo "
                "agudo que es el sonido",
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
    `banda_00_db` a `banda_15_db`. El espectro medio se divide en 16 tramos iguales de 500 Hz, de 0 a
    8.000 Hz, y se mide qué proporción de la energía total cae en cada tramo, en decibelios (por eso
    los valores son negativos: 0 dB equivaldría a toda la energía en una sola banda). Funciona como un
    ecualizador: indica cuánto suena cada zona del espectro en relación con el resto. Una avería suele alterar una zona concreta, y estas columnas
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


with tab_guia:
    pestaña_guia()

with tab_cod:
    pestaña_codigo()

st.divider()
st.caption("Fuente: data/audio_features_*.csv, generados con scripts/extract_audio_features.py "
           "(tramas de 1.024 muestras con salto de 512, 40 bandas Mel, 13 MFCC).")
