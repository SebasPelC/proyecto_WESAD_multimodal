"""Fragmentos "señal original" y "señal procesada" para Metodología.

Uso (desde la carpeta aplicativo; tarda unos minutos porque recorre
los 15 .pkl para elegir el fragmento):
    .venv\\Scripts\\python.exe scripts\\preparar_fragmentos.py

Para cada señal se guarda UN fragmento de UN participante:
    ECG  10 s   ·   EDA  120 s   ·   RESP  120 s
El fragmento se elige de forma automática: dentro de reposo o estrés, el tramo
donde más se nota la diferencia entre la señal cruda y la filtrada, medida
como la energía de la diferencia (cruda − filtrada, sin su media) relativa a
la de la señal filtrada. Para no elegir un artefacto extremo (por ejemplo, un
electrodo suelto), se descartan los tramos cuya señal filtrada tiene una
dispersión mayor que 3 veces la mediana de ese participante.

No se agrega ruido artificial: es la señal tal como está en el .pkl. El filtrado
es el mismo de scripts/preparar_senales.py (mismas funciones).

Salida en data/:
    fragmentos.parquet  senal, tipo (original | procesada), t (s desde el inicio
                        del fragmento), valor (float32). Original a 700 Hz;
                        procesada a 100 Hz (ECG) o 10 Hz (EDA y RESP).
    fragmentos.json     por señal: sujeto, inicio_s, fin_s (tiempo del registro),
                        condición, medida de la diferencia y criterio.
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preparar_senales import (  # noqa: E402
    FS_ECG, FS_LENTA, FS_ORIGEN, filtrar_ecg, filtrar_eda, filtrar_resp, tramos_de,
)
from rutas import DATA, SUJETOS, WESAD  # noqa: E402

DURACION = {"ECG": 10.0, "EDA": 120.0, "RESP": 120.0}      # segundos del fragmento
PASO = {"ECG": 5.0, "EDA": 30.0, "RESP": 30.0}            # avance entre candidatos
CLAVE_PKL = {"ECG": "ECG", "EDA": "EDA", "RESP": "Resp"}
FILTRO = {"ECG": (filtrar_ecg, FS_ECG), "EDA": (filtrar_eda, FS_LENTA), "RESP": (filtrar_resp, FS_LENTA)}
CONDICIONES = {1: "Reposo", 2: "Estrés"}  # solo reposo o estrés
LIMITE_ARTEFACTO = 3.0


def candidatos(crudo: np.ndarray, filtrado: np.ndarray, fs: int, tramos, senal: str):
    """(diferencia relativa, inicio_s, etiqueta) de cada fragmento candidato."""
    dur, paso = DURACION[senal], PASO[senal]
    salida = []
    for a, b, etiqueta in tramos:
        if etiqueta not in CONDICIONES:
            continue
        t = a
        while t + dur <= b:
            i0, i1 = int(round(t * FS_ORIGEN)), int(round((t + dur) * FS_ORIGEN))
            j0, j1 = int(round(t * fs)), int(round((t + dur) * fs))
            x = crudo[i0:i1]
            y = filtrado[j0:j1]
            # La filtrada se lleva a 700 Hz para restarla de la cruda
            y700 = np.interp(np.arange(i0, i1) / FS_ORIGEN, np.arange(j0, j1) / fs, y)
            dif = (x - y700) - np.mean(x - y700)
            ref = y - np.mean(y)
            if np.std(ref) > 0:
                salida.append((float(np.std(dif) / np.std(ref)), float(np.std(ref)), float(t), int(etiqueta)))
            t += paso
    return salida


def main() -> None:
    t0 = time.perf_counter()
    mejor: dict[str, dict] = {}
    for s in SUJETOS:
        with open(WESAD / s / f"{s}.pkl", "rb") as f:
            d = pickle.load(f, encoding="latin1")
        tramos = tramos_de(np.asarray(d["label"]).astype(np.int8))
        for senal in ("ECG", "EDA", "RESP"):
            crudo = np.asarray(d["signal"]["chest"][CLAVE_PKL[senal]], dtype=np.float64)[:, 0]
            funcion, fs = FILTRO[senal]
            filtrado = funcion(crudo)
            cand = candidatos(crudo, filtrado, fs, tramos, senal)
            if not cand:
                continue
            mediana = np.median([c[1] for c in cand])
            validos = [c for c in cand if c[1] <= LIMITE_ARTEFACTO * mediana]
            dif, _, inicio, etiqueta = max(validos)
            if senal not in mejor or dif > mejor[senal]["diferencia_relativa"]:
                dur = DURACION[senal]
                i0, i1 = int(round(inicio * FS_ORIGEN)), int(round((inicio + dur) * FS_ORIGEN))
                j0, j1 = int(round(inicio * fs)), int(round((inicio + dur) * fs))
                mejor[senal] = {
                    "sujeto": s, "inicio_s": inicio, "fin_s": inicio + dur, "etiqueta": etiqueta,
                    "condicion": CONDICIONES[etiqueta], "diferencia_relativa": round(dif, 4),
                    "original": crudo[i0:i1].astype(np.float32),
                    "procesada": filtrado[j0:j1].astype(np.float32), "fs_procesada": fs,
                }
        print(f"{s} listo ({time.perf_counter() - t0:.0f} s)")

    filas = []
    info = {}
    for senal, m in mejor.items():
        filas.append(pd.DataFrame({"senal": senal, "tipo": "original",
                                   "t": np.arange(len(m["original"])) / FS_ORIGEN, "valor": m["original"]}))
        filas.append(pd.DataFrame({"senal": senal, "tipo": "procesada",
                                   "t": np.arange(len(m["procesada"])) / m["fs_procesada"],
                                   "valor": m["procesada"]}))
        info[senal] = {k: m[k] for k in ("sujeto", "inicio_s", "fin_s", "etiqueta", "condicion",
                                         "diferencia_relativa", "fs_procesada")}
        info[senal]["fs_original"] = FS_ORIGEN
    info["criterio"] = ("Máxima energía de (cruda − filtrada) relativa a la filtrada, en reposo o estrés, "
                        f"descartando tramos con dispersión > {LIMITE_ARTEFACTO} × la mediana del participante; "
                        f"duraciones {DURACION}")
    df = pd.concat(filas, ignore_index=True)
    df["valor"] = df["valor"].astype(np.float32)
    df.to_parquet(DATA / "fragmentos.parquet", compression="zstd", index=False)
    (DATA / "fragmentos.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    for senal in ("ECG", "EDA", "RESP"):
        m = info[senal]
        print(f"{senal}: {m['sujeto']} · {m['condicion']} · {m['inicio_s']:.1f}–{m['fin_s']:.1f} s · "
              f"diferencia relativa {m['diferencia_relativa']}")
    print(f"Listo en {(time.perf_counter() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
