"""
Inventario de MIMII-DUE y MIMII-DG a partir de los nombres de los ficheros.

En estos datasets la sección, el dominio (source/target), la partición
(train/test) y la etiqueta (normal/anomaly) van en el nombre del WAV, p. ej.:
    fan/train/section_00_source_train_normal_0000_strength_1_ambient.wav
así que se pueden contar sin abrir los audios. Solo se lee la cabecera de un
WAV por máquina para sacar el formato (frecuencia, canales, duración).

Funciona con las carpetas descomprimidas o directamente con los .zip oficiales
(no hace falta descomprimir).

Uso (desde la raíz del repo):
    python scripts/analyze_dcase.py --dataset MIMII-DUE --input "D:/datasets/MIMII-DUE"
    python scripts/analyze_dcase.py --dataset MIMII-DG  --input "D:/datasets/MIMII-DG"

--input puede ser una carpeta (se buscan WAV y ZIP dentro, también en
subcarpetas) o uno o varios .zip. Cada ejecución reescribe solo las filas del
dataset indicado en los CSV de data/, así que se pueden ejecutar los dos
datasets por separado.

Salidas en data/:
    dcase_by_group.csv      recuento por dataset, máquina, sección, dominio, partición y etiqueta
    dcase_audio_format.csv  formato del audio (un WAV de muestra por máquina)
    dcase_warnings.csv      ficheros cuyo nombre no sigue el patrón esperado
"""
import argparse
import io
import re
import wave
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

PATRON = re.compile(
    r"section_(?P<section>\d+)_(?P<domain>source|target)_(?P<split>train|test)_(?P<label>normal|anomaly)_\d+"
)
# Ficheros de evaluación sin etiqueta: section_03_0000.wav
PATRON_SIN_ETIQUETA = re.compile(r"section_(?P<section>\d+)_\d+\.wav$")
CARPETAS_PARTICION = {"train", "test", "source_test", "target_test"}
MAQUINAS = {"fan", "gearbox", "pump", "slider", "valve", "bearing", "toycar", "toytrain"}


def maquina_desde_ruta(ruta: PurePosixPath) -> str:
    partes = [p.lower() for p in ruta.parts]
    for i, p in enumerate(partes):
        if p in CARPETAS_PARTICION and i > 0:
            return partes[i - 1]
    for p in partes:
        if p in MAQUINAS:
            return p
    return "desconocida"


def iterar_wavs(entradas):
    """Devuelve (ruta_relativa, abrir) para cada WAV, en carpetas o dentro de ZIP."""
    for entrada in entradas:
        entrada = Path(entrada)
        zips = [entrada] if entrada.suffix.lower() == ".zip" else sorted(entrada.rglob("*.zip"))
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                for nombre in zf.namelist():
                    if nombre.lower().endswith(".wav"):
                        yield PurePosixPath(nombre), (lambda zf=zf, n=nombre: io.BytesIO(zf.read(n)))
        if entrada.is_dir():
            for f in sorted(entrada.rglob("*.wav")):
                rel = PurePosixPath(f.relative_to(entrada).as_posix())
                yield rel, (lambda f=f: open(f, "rb"))


def formato_wav(abrir):
    with abrir() as fh, wave.open(fh) as w:
        return {
            "sample_rate_hz": w.getframerate(),
            "channels": w.getnchannels(),
            "bits_per_sample": 8 * w.getsampwidth(),
            "duration_seconds": round(w.getnframes() / w.getframerate(), 3),
        }


def analizar(dataset, entradas):
    cuenta = Counter()
    avisos = []
    formatos = {}
    for ruta, abrir in iterar_wavs(entradas):
        maquina = maquina_desde_ruta(ruta)
        m = PATRON.search(ruta.name)
        if m:
            clave = (maquina, m["section"], m["domain"], m["split"], m["label"])
        elif PATRON_SIN_ETIQUETA.search(ruta.name):
            s = PATRON_SIN_ETIQUETA.search(ruta.name)["section"]
            clave = (maquina, s, "sin_dominio", "test", "sin_etiqueta")
        else:
            avisos.append({"dataset": dataset, "archivo": str(ruta), "motivo": "nombre no reconocido"})
            continue
        cuenta[clave] += 1
        if maquina not in formatos:
            try:
                formatos[maquina] = formato_wav(abrir)
            except Exception as e:  # cabecera ilegible
                avisos.append({"dataset": dataset, "archivo": str(ruta), "motivo": f"cabecera WAV: {e}"})

    filas = [
        {"dataset": dataset, "machine_type": k[0], "section": k[1], "domain": k[2],
         "split": k[3], "label": k[4], "n_files": n}
        for k, n in sorted(cuenta.items())
    ]
    grupos = pd.DataFrame(filas, columns=["dataset", "machine_type", "section", "domain", "split", "label", "n_files"])
    fmt = pd.DataFrame([{"dataset": dataset, "machine_type": k, **v} for k, v in sorted(formatos.items())])
    return grupos, fmt, pd.DataFrame(avisos, columns=["dataset", "archivo", "motivo"])


def guardar(nuevo, nombre, dataset):
    """Sustituye las filas de este dataset en el CSV y conserva las del otro."""
    ruta = DATA / nombre
    if ruta.exists():
        viejo = pd.read_csv(ruta, dtype={"section": str})
        viejo = viejo[viejo["dataset"] != dataset]
        nuevo = pd.concat([viejo, nuevo], ignore_index=True)
    nuevo.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["MIMII-DUE", "MIMII-DG"])
    ap.add_argument("--input", required=True, nargs="+", help="Carpeta(s) o .zip del dataset")
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    grupos, fmt, avisos = analizar(args.dataset, args.input)
    if grupos.empty:
        raise SystemExit("No se ha encontrado ningún WAV con el patrón esperado. Revisa la ruta de --input.")
    for df, nombre in ((grupos, "dcase_by_group.csv"), (fmt, "dcase_audio_format.csv"), (avisos, "dcase_warnings.csv")):
        print("Guardado:", guardar(df, nombre, args.dataset))

    resumen = grupos.pivot_table(index=["machine_type", "split"], columns="label", values="n_files",
                                 aggfunc="sum", fill_value=0)
    print(f"\n{args.dataset}: {int(grupos['n_files'].sum()):,} WAV reconocidos, {len(avisos)} avisos")
    print(resumen.to_string())


if __name__ == "__main__":
    main()
