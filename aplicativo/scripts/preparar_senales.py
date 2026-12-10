"""Extrae de los .pkl de WESAD las señales de pecho, livianas y filtradas para graficar.

Uso (desde la carpeta aplicativo; tarda unos minutos):
    .venv\\Scripts\\python.exe scripts\\preparar_senales.py

Se ejecuta una sola vez. La app nunca lee los .pkl.

Filtrado SOLO para visualización (no es el pipeline del proyecto y no se
muestra en la app). Todo con fase cero (sosfiltfilt) y remuestreo con
antialiasing (resample_poly, filtro FIR incorporado):
    ECG  : pasa banda Butterworth 0.5–40 Hz a 700 Hz  -> 100 Hz
    EDA  : 700 Hz -> 10 Hz, luego pasa bajo 1.5 Hz
    RESP : 700 Hz -> 10 Hz, luego pasa banda 0.05–1 Hz
EDA y RESP se filtran después de bajar a 10 Hz porque cortes tan bajos a
700 Hz son numéricamente frágiles; el resultado es equivalente.

Tiempo: segundos desde la primera muestra del .pkl (mismo origen que
`t_inicio` de las predicciones). La muestra k está en t = k / fs.

Salida en data/senales/:
    S{n}.parquet   columnas ecg (100 Hz), eda y resp (10 Hz; con valor solo
                   en las filas múltiplo de 10, el resto nulo). float32.
                   Tiempo de la fila k = k / 100 s.
    tramos.parquet sujeto, inicio_s, fin_s, etiqueta (1 reposo, 2 estrés, 3 diversión)
    info.json      frecuencias, filtros, unidades, duración y comprobación por sujeto
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rutas import DATA, SENALES, SUJETOS, WESAD  # noqa: E402

FS_ORIGEN = 700
FS_ECG = 100
FS_LENTA = 10
FACTOR_LENTA = FS_ECG // FS_LENTA  # 10 filas de ECG por cada muestra de EDA/RESP
ETIQUETAS_CONDICION = (1, 2, 3)
DURACION_VENTANA = 60.0


def filtrar_ecg(x: np.ndarray) -> np.ndarray:
    sos = signal.butter(4, [0.5, 40], btype="bandpass", fs=FS_ORIGEN, output="sos")
    y = signal.sosfiltfilt(sos, x)
    return signal.resample_poly(y, 1, FS_ORIGEN // FS_ECG, padtype="line")


def filtrar_eda(x: np.ndarray) -> np.ndarray:
    y = signal.resample_poly(x, 1, FS_ORIGEN // FS_LENTA, padtype="line")
    sos = signal.butter(4, 1.5, btype="lowpass", fs=FS_LENTA, output="sos")
    return signal.sosfiltfilt(sos, y)


def filtrar_resp(x: np.ndarray) -> np.ndarray:
    y = signal.resample_poly(x, 1, FS_ORIGEN // FS_LENTA, padtype="line")
    sos = signal.butter(2, [0.05, 1.0], btype="bandpass", fs=FS_LENTA, output="sos")
    return signal.sosfiltfilt(sos, y)


def tramos_de(label: np.ndarray) -> list[tuple[float, float, int]]:
    """Convierte la etiqueta a 700 Hz en tramos contiguos (inicio_s, fin_s, etiqueta)."""
    cambios = np.flatnonzero(np.diff(label)) + 1
    inicios = np.concatenate(([0], cambios))
    fines = np.concatenate((cambios, [len(label)]))
    return [
        (i / FS_ORIGEN, f / FS_ORIGEN, int(label[i]))
        for i, f in zip(inicios, fines)
        if int(label[i]) in ETIQUETAS_CONDICION
    ]


def coincidencia(pred_s: pd.DataFrame, tramos_s: pd.DataFrame, etiqueta: int) -> tuple[int, int]:
    """Ventanas con esa etiqueta cuyo centro (t_inicio + 30 s) cae en un tramo de la misma etiqueta."""
    centros = pred_s.loc[pred_s["etiqueta"] == etiqueta, "t_inicio"].to_numpy() + DURACION_VENTANA / 2
    t = tramos_s[tramos_s["etiqueta"] == etiqueta]
    dentro = np.zeros(len(centros), dtype=bool)
    for a, b in zip(t["inicio_s"], t["fin_s"]):
        dentro |= (centros >= a) & (centros < b)
    return int(dentro.sum()), int(len(centros))


def main() -> None:
    t_total = time.perf_counter()
    ruta_pred = DATA / "predicciones.parquet"
    if not ruta_pred.exists():
        print("ERROR: falta data/predicciones.parquet. Ejecute primero scripts/preparar_datos.py",
              file=sys.stderr)
        sys.exit(1)
    pred = pd.read_parquet(ruta_pred, columns=["sujeto", "t_inicio", "etiqueta"])
    SENALES.mkdir(parents=True, exist_ok=True)

    todos_tramos = []
    info_sujetos = {}
    print(f"{'Sujeto':<7}{'Duración':>10}{'Tamaño':>10}{'Tiempo':>8}"
          f"{'Estrés':>16}{'Reposo':>16}{'Diversión':>16}")
    for s in SUJETOS:
        t0 = time.perf_counter()
        ruta = WESAD / s / f"{s}.pkl"
        with open(ruta, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        pecho = d["signal"]["chest"]
        faltan = {"ECG", "EDA", "Resp"} - set(pecho)
        if faltan or "label" not in d:
            raise KeyError(f"{s}: faltan claves en el .pkl: {faltan or {'label'}}")
        ecg_crudo = np.asarray(pecho["ECG"], dtype=np.float64)[:, 0]   # mV
        eda_crudo = np.asarray(pecho["EDA"], dtype=np.float64)[:, 0]   # µS
        resp_crudo = np.asarray(pecho["Resp"], dtype=np.float64)[:, 0]  # %
        label = np.asarray(d["label"]).astype(np.int8)
        n = len(label)
        if not (len(ecg_crudo) == len(eda_crudo) == len(resp_crudo) == n):
            raise ValueError(f"{s}: las señales y la etiqueta tienen longitudes distintas")
        del d, pecho

        ecg = filtrar_ecg(ecg_crudo).astype(np.float32)
        eda = filtrar_eda(eda_crudo).astype(np.float32)
        resp = filtrar_resp(resp_crudo).astype(np.float32)
        del ecg_crudo, eda_crudo, resp_crudo

        # Una fila por muestra de ECG (100 Hz); EDA y RESP en las filas múltiplo de 10
        n_ecg = len(ecg)
        eda_col = np.full(n_ecg, np.nan, dtype=np.float32)
        resp_col = np.full(n_ecg, np.nan, dtype=np.float32)
        k = min(len(eda), (n_ecg + FACTOR_LENTA - 1) // FACTOR_LENTA)
        eda_col[: k * FACTOR_LENTA : FACTOR_LENTA] = eda[:k]
        resp_col[: k * FACTOR_LENTA : FACTOR_LENTA] = resp[:k]
        tabla = pa.table({
            "ecg": pa.array(ecg),
            "eda": pa.array(eda_col, from_pandas=True),
            "resp": pa.array(resp_col, from_pandas=True),
        })
        destino = SENALES / f"{s}.parquet"
        pq.write_table(tabla, destino, compression="zstd")

        tr = pd.DataFrame(tramos_de(label), columns=["inicio_s", "fin_s", "etiqueta"])
        tr.insert(0, "sujeto", s)
        todos_tramos.append(tr)

        p_s = pred[pred["sujeto"] == s]
        comp = {e: coincidencia(p_s, tr, e) for e in ETIQUETAS_CONDICION}
        seg = time.perf_counter() - t0
        mb = destino.stat().st_size / 1e6
        info_sujetos[s] = {
            "duracion_s": n / FS_ORIGEN,
            "muestras_ecg": int(n_ecg),
            "muestras_lenta": int(k),
            "tamano_mb": round(mb, 2),
            "segundos_proceso": round(seg, 1),
            "coincidencia": {str(e): {"dentro": a, "total": b} for e, (a, b) in comp.items()},
        }

        def pct(e):
            a, b = comp[e]
            return f"{100 * a / b:6.2f}% ({b})" if b else "   — (0)"

        print(f"{s:<7}{n / FS_ORIGEN / 60:>8.1f} m{mb:>8.2f} MB{seg:>6.1f} s"
              f"{pct(2):>16}{pct(1):>16}{pct(3):>16}", flush=True)

    tramos = pd.concat(todos_tramos, ignore_index=True)
    tramos["etiqueta"] = tramos["etiqueta"].astype("int8")
    tramos.to_parquet(SENALES / "tramos.parquet", index=False)

    info = {
        "fs_ecg_hz": FS_ECG,
        "fs_eda_resp_hz": FS_LENTA,
        "fila_a_segundos": f"t = fila / {FS_ECG}",
        "unidades": {"ecg": "mV", "eda": "µS", "resp": "% (deformación del sensor torácico)"},
        "filtros": {
            "ecg": "Butterworth orden 4, pasa banda 0.5–40 Hz, sosfiltfilt a 700 Hz; resample_poly a 100 Hz",
            "eda": "resample_poly a 10 Hz; Butterworth orden 4, pasa bajo 1.5 Hz, sosfiltfilt",
            "resp": "resample_poly a 10 Hz; Butterworth orden 2, pasa banda 0.05–1 Hz, sosfiltfilt",
        },
        "nota": "Filtrado solo para visualización; no es el pipeline del proyecto.",
        "sujetos": info_sujetos,
    }
    (SENALES / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    tot = {e: [sum(v["coincidencia"][str(e)][c] for v in info_sujetos.values()) for c in ("dentro", "total")]
           for e in ETIQUETAS_CONDICION}
    total_mb = sum(p.stat().st_size for p in SENALES.glob("*.parquet")) / 1e6
    print("\nCoincidencia global (centro de la ventana dentro de un tramo de la misma etiqueta):")
    for e, nombre in zip(ETIQUETAS_CONDICION, ("reposo", "estrés", "diversión")):
        a, b = tot[e]
        print(f"  {nombre:<10} {a}/{b} = {100 * a / b:.3f} %")
    print(f"Tramos: {len(tramos)} · Tamaño total data/senales: {total_mb:.1f} MB")
    print(f"Listo en {(time.perf_counter() - t_total) / 60:.1f} min.")


if __name__ == "__main__":
    main()
