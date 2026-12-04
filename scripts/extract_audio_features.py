"""
Fase 2 · Variables del sonido por grabación (MIMII, MIMII-DUE, MIMII-DG).

Lee cada WAV directamente de los .zip oficiales (o de carpetas descomprimidas),
calcula unas 60 variables y guarda una fila por grabación. El CSV resultante
sirve a la vez para la página "Estadísticas del sonido" de la app y como
entrada del test diagnóstico.

Uso (desde la raíz del repo, con el entorno de conda activado):
    python scripts/extract_audio_features.py --dataset MIMII-DG  --input datos/MIMII-DG
    python scripts/extract_audio_features.py --dataset MIMII-DUE --input datos/MIMII-DUE
    python scripts/extract_audio_features.py --dataset MIMII     --input datos/MIMII

Opciones útiles:
    --machines fan valve   procesa solo esas máquinas (por defecto, todas las que encuentre)
    --channel 0            micrófono que se usa en MIMII, que tiene 8 (por defecto, el 0)
    --limit 50             procesa solo 50 grabaciones por máquina y clase (para probar rápido)

Salida: data/audio_features_<dataset>.csv (una fila por grabación) y
data/audio_features_warnings.csv. Si se vuelve a ejecutar con otras máquinas
del mismo dataset, se sustituyen solo las filas de esas máquinas.

Dependencias: numpy, scipy y pandas (no hace falta librosa).
"""
import argparse
import io
import re
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import dct
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

PATRON_DCASE = re.compile(
    r"section_(?P<section>\d+)_(?P<domain>source|target)_(?P<split>train|test)_(?P<label>normal|anomaly)_\d+")
PATRON_SNR = re.compile(r"(-?\d+)_?dB", re.IGNORECASE)
CARPETAS_PARTICION = {"train", "test", "source_test", "target_test"}
MAQUINAS = {"fan", "gearbox", "pump", "slider", "valve", "bearing"}

N_FFT, HOP, N_MELS, N_MFCC, N_BANDAS = 1024, 512, 40, 13, 16


# ------------------------------------------------------------------ lectura y etiquetas
def iterar_wavs(entradas):
    """Devuelve (ruta_interna, nombre_contenedor, función_que_lee_bytes) por cada WAV."""
    for entrada in map(Path, entradas):
        zips = [entrada] if entrada.suffix.lower() == ".zip" else sorted(entrada.rglob("*.zip"))
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for n in zf.namelist():
                    if n.lower().endswith(".wav") and "__MACOSX" not in n and "/._" not in n:
                        yield PurePosixPath(n), z.name, (lambda zf=zf, n=n: zf.read(n))
        if entrada.is_dir():
            for f in sorted(entrada.rglob("*.wav")):
                yield PurePosixPath(f.relative_to(entrada).as_posix()), entrada.name, (lambda f=f: f.read_bytes())


def maquina_de(ruta):
    partes = [p.lower() for p in ruta.parts]
    for i, p in enumerate(partes):
        if p in CARPETAS_PARTICION and i > 0:
            return partes[i - 1]
    for p in partes:
        if p in MAQUINAS:
            return p
        for m in MAQUINAS:  # p. ej. "-6_dB_fan"
            if p.endswith("_" + m):
                return m
    return "desconocida"


def etiquetar(dataset, ruta, contenedor):
    """Devuelve el diccionario de identificación o None si el nombre no se reconoce."""
    maq = maquina_de(ruta)
    if dataset == "MIMII":
        partes = [p.lower() for p in ruta.parts]
        clase = "anomaly" if "abnormal" in partes else ("normal" if "normal" in partes else None)
        grupo = next((p for p in partes if p.startswith("id_")), None)
        snr = PATRON_SNR.search(contenedor) or PATRON_SNR.search(str(ruta))
        if clase is None or grupo is None:
            return None
        return dict(machine_type=maq, group=grupo, domain="", split="", label=clase,
                    snr_db=int(snr.group(1)) if snr else np.nan)
    m = PATRON_DCASE.search(ruta.name)
    if not m:
        return None
    return dict(machine_type=maq, group="section_" + m["section"], domain=m["domain"], split=m["split"],
                label=m["label"], snr_db=np.nan)


def leer_wav(datos, canal):
    sr, x = wavfile.read(io.BytesIO(datos))
    if x.ndim == 2:
        x = x[:, min(canal, x.shape[1] - 1)]
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float64)
    return sr, x - x.mean()


# ------------------------------------------------------------------ variables
_MEL_CACHE = {}


def banco_mel(sr):
    if sr in _MEL_CACHE:
        return _MEL_CACHE[sr]
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    puntos = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), N_MELS + 2))
    bins = np.floor((N_FFT + 1) * puntos / sr).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1))
    for i in range(1, N_MELS + 1):
        a, b, c = bins[i - 1], bins[i], bins[i + 1]
        if b > a:
            fb[i - 1, a:b] = (np.arange(a, b) - a) / (b - a)
        if c > b:
            fb[i - 1, b:c] = (c - np.arange(b, c)) / (c - b)
    _MEL_CACHE[sr] = fb
    return fb


def variables(x, sr):
    eps = 1e-12
    f = {}
    # Forma de onda
    rms = np.sqrt(np.mean(x ** 2))
    pico = np.max(np.abs(x))
    f["rms"] = rms
    f["rms_db"] = 20 * np.log10(rms + eps)
    f["pico"] = pico
    f["factor_cresta"] = pico / (rms + eps)
    f["asimetria"] = stats.skew(x)
    f["curtosis"] = stats.kurtosis(x)
    f["cruces_por_cero"] = np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8))))
    # Variación en el tiempo (sonidos intermitentes, golpes)
    tramas = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP]
    rms_t = np.sqrt(np.mean(tramas ** 2, axis=1))
    f["rms_tramas_cv"] = rms_t.std() / (rms_t.mean() + eps)
    f["rms_tramas_max_media"] = rms_t.max() / (rms_t.mean() + eps)
    # Espectro medio
    fr, psd = signal.welch(x, fs=sr, nperseg=N_FFT)
    p = psd / (psd.sum() + eps)
    centroide = np.sum(fr * p)
    f["centroide_hz"] = centroide
    f["ancho_banda_hz"] = np.sqrt(np.sum(((fr - centroide) ** 2) * p))
    f["rolloff85_hz"] = fr[np.searchsorted(np.cumsum(p), 0.85)]
    f["planitud"] = np.exp(np.mean(np.log(psd + eps))) / (np.mean(psd) + eps)
    f["entropia_espectral"] = -np.sum(p * np.log2(p + eps)) / np.log2(len(p))
    f["frecuencia_dominante_hz"] = fr[np.argmax(psd)]
    # Energía relativa por bandas (16 bandas iguales hasta sr/2)
    bordes = np.linspace(0, sr / 2, N_BANDAS + 1)
    for i in range(N_BANDAS):
        sel = (fr >= bordes[i]) & (fr < bordes[i + 1] if i < N_BANDAS - 1 else fr <= bordes[i + 1])
        f[f"banda_{i:02d}_db"] = 10 * np.log10(p[sel].sum() + eps)
    # Espectrograma, flujo espectral y MFCC
    ventana = np.hanning(N_FFT)
    espec = np.abs(np.fft.rfft(tramas * ventana, axis=1)) ** 2
    norm = espec / (espec.sum(axis=1, keepdims=True) + eps)
    f["flujo_espectral"] = np.mean(np.sqrt(np.sum(np.diff(norm, axis=0) ** 2, axis=1)))
    log_mel = np.log(espec @ banco_mel(sr).T + eps)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    for i in range(N_MFCC):
        f[f"mfcc_{i:02d}_media"] = mfcc[:, i].mean()
        f[f"mfcc_{i:02d}_std"] = mfcc[:, i].std()
    return f


# ------------------------------------------------------------------ programa
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["MIMII", "MIMII-DUE", "MIMII-DG"])
    ap.add_argument("--input", required=True, nargs="+", help="Carpeta(s) o .zip del dataset")
    ap.add_argument("--machines", nargs="*", help="Máquinas a procesar (por defecto, todas)")
    ap.add_argument("--channel", type=int, default=0, help="Micrófono en MIMII (0 a 7)")
    ap.add_argument("--limit", type=int, default=0, help="Máximo de grabaciones por máquina y clase (0 = todas)")
    args = ap.parse_args()
    filtro = {m.lower() for m in args.machines} if args.machines else None

    filas, avisos, por_maquina = [], [], {}
    t0 = time.time()
    for ruta, cont, leer in iterar_wavs(args.input):
        info = etiquetar(args.dataset, ruta, cont)
        if info is None:
            avisos.append({"dataset": args.dataset, "archivo": f"{cont}/{ruta}", "motivo": "nombre no reconocido"})
            continue
        maq = info["machine_type"]
        if filtro and maq not in filtro:
            continue
        clave = (maq, info["label"])
        if args.limit and por_maquina.get(clave, 0) >= args.limit:
            continue
        try:
            sr, x = leer_wav(leer(), args.channel)
            fila = {"dataset": args.dataset, **info, "y": int(info["label"] == "anomaly"),
                    "sample_rate_hz": sr, "duracion_s": round(len(x) / sr, 3), "archivo": f"{cont}/{ruta}"}
            fila.update(variables(x, sr))
            filas.append(fila)
            por_maquina[clave] = por_maquina.get(clave, 0) + 1
        except Exception as e:
            avisos.append({"dataset": args.dataset, "archivo": f"{cont}/{ruta}", "motivo": f"lectura: {e}"})
        if len(filas) and len(filas) % 500 == 0:
            print(f"  {len(filas):,} grabaciones procesadas ({time.time() - t0:.0f} s)", flush=True)

    if not filas:
        sys.exit("No se ha procesado ninguna grabación. Revisa --input y --machines.")
    nuevo = pd.DataFrame(filas)
    num = nuevo.select_dtypes("float").columns.difference(["snr_db", "duracion_s"])
    nuevo[num] = nuevo[num].apply(lambda c: c.map(lambda v: float(f"{v:.6g}")))

    DATA.mkdir(exist_ok=True)
    salida = DATA / f"audio_features_{args.dataset.lower().replace('-', '_')}.csv"
    if salida.exists():  # conservar las máquinas que no se han vuelto a procesar
        viejo = pd.read_csv(salida)
        viejo = viejo[~viejo["machine_type"].isin(nuevo["machine_type"].unique())]
        nuevo = pd.concat([viejo, nuevo], ignore_index=True)
    nuevo.to_csv(salida, index=False, encoding="utf-8-sig")

    ruta_av = DATA / "audio_features_warnings.csv"
    av = pd.DataFrame(avisos, columns=["dataset", "archivo", "motivo"])
    if ruta_av.exists():
        previo = pd.read_csv(ruta_av)
        av = pd.concat([previo[previo["dataset"] != args.dataset], av], ignore_index=True)
    av.to_csv(ruta_av, index=False, encoding="utf-8-sig")

    print(f"\nGuardado: {salida}")
    print(f"{args.dataset}: {len(filas):,} grabaciones en {time.time() - t0:.0f} s, {len(avisos)} avisos")
    print(pd.DataFrame(filas).pivot_table(index="machine_type", columns="label", values="y",
                                          aggfunc="size", fill_value=0).to_string())


if __name__ == "__main__":
    main()
