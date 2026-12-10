"""Copia y convierte los resultados oficiales a archivos livianos en `data/`.

Uso (desde la carpeta aplicativo):
    .venv\\Scripts\\python.exe scripts\\preparar_datos.py

Lee solo las fuentes de docs/FUENTES_DE_CIFRAS.md §1 (sin modificarlas) y escribe Parquet:
    data/predicciones.parquet          sujeto, t_inicio, etiqueta, y_estres y p_<modelo>_oficial_s0..s4
    data/resumen_metricas.parquet      config == "oficial"
    data/matrices_confusion.parquet    config == "oficial"
    data/metricas_por_sujeto.parquet   config == "oficial"
    data/comparaciones_pareadas.parquet familia == "principal" y metrica == "f1_macro"
    data/shap_importancia.parquet      los tres modelos (columna `modelo`)
    data/shap_grupos.parquet           los tres modelos (columna `modelo`)
    data/comparacion_wesad.parquet     config == "oficial"
    data/control_datos.json            MD5 verificado, filas y fecha de preparación
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rutas import (  # noqa: E402
    CARACTERISTICAS_31, DATA, MD5_TABLA_31, MODELOS, N_REPETICIONES,
    RAIZ, RESULTADOS, SUJETOS, TABLA_31, decide_estres,
)

COLS_PROB = [f"p_{m}_oficial_s{i}" for m in MODELOS for i in range(N_REPETICIONES)]


def md5_de(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def detener(mensaje: str) -> None:
    print(f"\nERROR: {mensaje}", file=sys.stderr)
    sys.exit(1)


def leer_oficial(nombre: str) -> pd.DataFrame:
    df = pd.read_csv(RESULTADOS / nombre)
    df = df[df["config"] == "oficial"].reset_index(drop=True)
    if df.empty:
        detener(f"{nombre} no tiene filas con config == 'oficial'.")
    return df


def guardar(df: pd.DataFrame, nombre: str) -> None:
    ruta = DATA / nombre
    df.to_parquet(ruta, index=False, compression="zstd")
    print(f"  {nombre:<34} {len(df):>8} filas  {ruta.stat().st_size / 1024:>8.1f} KB")


def main() -> None:
    t0 = time.perf_counter()
    DATA.mkdir(parents=True, exist_ok=True)

    # 1. Tabla de 31 características: verificación MD5 y de columnas
    print("Verificando la tabla de 31 características...")
    if not TABLA_31.exists():
        detener(f"No se encontró la tabla: {TABLA_31}")
    md5 = md5_de(TABLA_31)
    if md5 != MD5_TABLA_31:
        detener(
            f"El MD5 de la tabla no coincide.\n  esperado: {MD5_TABLA_31}\n  obtenido: {md5}\n"
            "Revise que sea la tabla oficial de 31 columnas."
        )
    print(f"  MD5 correcto: {md5}")
    tabla = pd.read_csv(TABLA_31)
    esperadas = [c for grupo in CARACTERISTICAS_31.values() for c in grupo]
    caract = [c for c in tabla.columns if c not in ("sujeto", "t_inicio", "etiqueta", "pureza")]
    if sorted(caract) != sorted(esperadas) or len(caract) != 31:
        detener(f"Las características de la tabla no son las 31 oficiales: {caract}")
    if "chest_scl_mean" in tabla.columns:
        detener("La tabla contiene chest_scl_mean, que no es una de las 31 oficiales.")
    print(f"  {len(tabla)} filas, 31 características (ECG 10, EDA 6, RESP 15)")

    # 2. Predicciones: solo columnas oficiales
    print("Leyendo predicciones...")
    pred = pd.read_csv(
        RESULTADOS / "predicciones_modelos.csv.gz",
        usecols=["sujeto", "t_inicio", "etiqueta", "y_estres", *COLS_PROB],
    )
    pred = pred[["sujeto", "t_inicio", "etiqueta", "y_estres", *COLS_PROB]]
    pred["etiqueta"] = pred["etiqueta"].astype("int8")
    pred["y_estres"] = pred["y_estres"].astype("int8")
    # Las probabilidades se guardan en float64 para no alterar ninguna decisión >= 0.5
    pred = pred.sort_values(["sujeto", "t_inicio"], key=lambda s: (
        s.str[1:].astype(int) if s.name == "sujeto" else s
    )).reset_index(drop=True)

    if set(pred["sujeto"].unique()) != set(SUJETOS):
        detener(f"Sujetos inesperados en las predicciones: {sorted(pred['sujeto'].unique())}")
    if not ((pred["y_estres"] == (pred["etiqueta"] == 2)).all()):
        detener("y_estres no coincide con etiqueta == 2.")

    # Las predicciones corresponden ventana a ventana con la tabla de 31 características
    clave = ["sujeto", "t_inicio", "etiqueta"]
    union = pred[clave].merge(tabla[clave], on=clave, how="inner")
    if len(union) != len(pred) or len(tabla) != len(pred):
        detener(
            f"Predicciones ({len(pred)}) y tabla ({len(tabla)}) no coinciden ventana a ventana "
            f"({len(union)} en común)."
        )
    print("  Predicciones y tabla coinciden ventana a ventana.")

    # 3. Escritura
    print("Escribiendo data/ ...")
    guardar(pred, "predicciones.parquet")
    guardar(leer_oficial("resumen_metricas.csv"), "resumen_metricas.parquet")
    guardar(leer_oficial("matrices_confusion.csv"), "matrices_confusion.parquet")
    guardar(leer_oficial("metricas_por_sujeto.csv"), "metricas_por_sujeto.parquet")

    comp = pd.read_csv(RESULTADOS / "comparaciones_pareadas.csv")
    comp = comp[(comp["familia"] == "principal") & (comp["metrica"] == "f1_macro")].reset_index(drop=True)
    guardar(comp, "comparaciones_pareadas.parquet")

    imp = pd.concat(
        [pd.read_csv(RESULTADOS / f"shap_importancia_{m}.csv").assign(modelo=m) for m in MODELOS],
        ignore_index=True,
    )
    guardar(imp, "shap_importancia.parquet")
    grp = pd.concat(
        [pd.read_csv(RESULTADOS / f"shap_grupos_{m}.csv").assign(modelo=m) for m in MODELOS],
        ignore_index=True,
    )
    guardar(grp, "shap_grupos.parquet")
    guardar(leer_oficial("comparacion_wesad.csv"), "comparacion_wesad.parquet")

    control = {
        "preparado": datetime.now().isoformat(timespec="seconds"),
        "tabla_31": {"ruta": TABLA_31.relative_to(RAIZ).as_posix(), "md5": md5, "filas": int(len(tabla))},
        "predicciones": {"filas": int(len(pred)), "sujetos": int(pred["sujeto"].nunique())},
    }
    (DATA / "control_datos.json").write_text(json.dumps(control, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Resumen de control (cifras de docs/FUENTES_DE_CIFRAS.md §4)
    print("\nResumen de control")
    print(f"  Ventanas: {len(pred)} · Sujetos: {pred['sujeto'].nunique()}")
    print(f"  No estrés: {(pred['y_estres'] == 0).sum()} · Estrés: {(pred['y_estres'] == 1).sum()}")
    res = leer_oficial("resumen_metricas.csv").set_index(["modelo", "metrica"])["media_agrupada"]
    y = pred["y_estres"].to_numpy()
    print(f"  {'Modelo':<9} {'F1':>7} {'Sens.':>7} {'Espec.':>7} {'VPP':>7} {'AUC':>7} | "
          f"{'VN':>9} {'FP':>8} {'FN':>8} {'VP':>9}  (media de los conteos por repetición)")
    for m in MODELOS:
        conteos = []
        for i in range(N_REPETICIONES):
            d = decide_estres(pred[f"p_{m}_oficial_s{i}"].to_numpy())
            conteos.append([np.sum(~d & (y == 0)), np.sum(d & (y == 0)),
                            np.sum(~d & (y == 1)), np.sum(d & (y == 1))])
        vn, fp, fn, vp = np.mean(conteos, axis=0)
        print(f"  {m:<9} {res[(m, 'f1_macro')]:>7.4f} {res[(m, 'recall_estres')]:>7.4f} "
              f"{res[(m, 'especificidad')]:>7.4f} {res[(m, 'precision_estres')]:>7.4f} "
              f"{res[(m, 'auc_roc')]:>7.4f} | {vn:>9.1f} {fp:>8.1f} {fn:>8.1f} {vp:>9.1f}")
    print(f"\nListo en {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
