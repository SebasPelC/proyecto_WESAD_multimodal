"""
fusionar_senales_pecho.py  -  variante SOLO PECHO de fusionar_senales.py (el original no se modifica).

Une EDA de pecho (EDA_v3_pecho_todos.csv), ECG y RESP en un solo CSV. Las tres señales vienen del
RespiBAN (pecho). Une por (sujeto, índice de rejilla de 0.25 s); RESP se asigna al punto de rejilla más
cercano (desfase máx. 0.125 s). Solo se conservan ventanas presentes en LAS TRES señales y con la MISMA
etiqueta en las tres.

Columnas de salida: sujeto, t_inicio, etiqueta, pureza (metadatos) + chest_* (7) + ecg_* (10) + resp_* (15).

Opcional: --previa <fusion con muñeca> imprime cuántas ventanas por sujeto y clase se recuperan frente
a la fusión anterior (EDA_ECG_RESP_fusion.csv).

Uso:
    python fusionar_senales_pecho.py --eda EDA_v3_pecho_todos.csv --ecg "caracteristicas_ecg_wesad 11.csv" \
        --resp WESAD_RESP_FINAL_PARA_MODELOS.csv --salida EDA_ECG_RESP_pecho_fusion.csv \
        --previa EDA_ECG_RESP_fusion.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

PASO = 0.25
FEATS_ECG = ["mean_rr_ms", "sdnn_ms", "mean_hr_bpm", "std_hr_bpm", "rmssd_ms", "nn50", "pnn50",
             "LF", "HF", "LF_HF"]


def a_rejilla(df, col_t, nombre):
    t = df[col_t].to_numpy(float)
    k = np.round(t / PASO).astype(np.int64)
    print(f"[{nombre}] {len(df)} filas | desviación máx. respecto a la rejilla: "
          f"{np.abs(t - k * PASO).max():.4f} s")
    out = df.copy()
    out["idx"] = k
    dup = int(out.duplicated(["sujeto", "idx"]).sum())
    if dup:
        raise SystemExit(f"[{nombre}] {dup} ventanas comparten (sujeto, idx): revisar la tabla")
    return out


def cargar_eda(ruta):
    d = pd.read_csv(ruta)
    d["sujeto"] = d["sujeto"].astype(str).str.strip()
    feats = [c for c in d.columns if c.startswith("chest_")]
    if any(c.startswith("wrist_") for c in d.columns):
        raise SystemExit("La tabla de EDA trae columnas wrist_: usa la salida de EDA_v3_pecho.py")
    return a_rejilla(d, "t_inicio", "EDA pecho"), feats


def cargar_ecg(ruta):
    d = pd.read_csv(ruta)
    dur = (d["end_time_sec"] - d["start_time_sec"]).round(3)
    if not (dur == 60).all():
        print("[AVISO ECG] hay ventanas que no duran 60 s")
    d = d.rename(columns={"subject": "sujeto", "label": "etiqueta_ecg", "start_time_sec": "t_ecg"})
    d["sujeto"] = d["sujeto"].astype(str).str.strip()
    d = d.rename(columns={c: f"ecg_{c}" for c in FEATS_ECG})
    feats = [f"ecg_{c}" for c in FEATS_ECG]
    return a_rejilla(d[["sujeto", "t_ecg", "etiqueta_ecg"] + feats], "t_ecg", "ECG"), feats


def cargar_resp(ruta):
    d = pd.read_csv(ruta)
    if not ((d["Duracion_ventana_s"] == 60).all() and (d["Paso_s"] == PASO).all()):
        print("[AVISO RESP] ventana o paso distintos de 60 s / 0.25 s")
    d = d.rename(columns={"Sujeto": "sujeto", "Label": "etiqueta_resp", "Inicio_s_abs": "t_resp"})
    d["sujeto"] = d["sujeto"].astype(str).str.strip()
    feats_orig = [c for c in d.columns if c.startswith("RESP_")]
    d = d.rename(columns={c: "resp_" + c[len("RESP_"):] for c in feats_orig})
    feats = ["resp_" + c[len("RESP_"):] for c in feats_orig]
    return a_rejilla(d[["sujeto", "t_resp", "etiqueta_resp"] + feats], "t_resp", "RESP"), feats


def claves(d):
    return set(zip(d["sujeto"], d["idx"]))


def main():
    ap = argparse.ArgumentParser(description="Fusiona EDA de pecho, ECG y RESP (solo ventanas comunes)")
    ap.add_argument("--eda", required=True, help="EDA_v3_pecho_todos.csv")
    ap.add_argument("--ecg", required=True)
    ap.add_argument("--resp", required=True)
    ap.add_argument("--salida", default="EDA_ECG_RESP_pecho_fusion.csv")
    ap.add_argument("--previa", default=None, help="fusión anterior (con muñeca) para comparar")
    args = ap.parse_args()

    eda, f_eda = cargar_eda(args.eda)
    ecg, f_ecg = cargar_ecg(args.ecg)
    resp, f_resp = cargar_resp(args.resp)
    print(f"\nCaracterísticas: EDA pecho {len(f_eda)} | ECG {len(f_ecg)} | RESP {len(f_resp)}")

    ke, kc, kr = claves(eda), claves(ecg), claves(resp)
    print("\nIntersecciones (ventanas):")
    print(f"  EDA ∩ ECG   : {len(ke & kc)}")
    print(f"  EDA ∩ RESP  : {len(ke & kr)}")
    print(f"  ECG ∩ RESP  : {len(kc & kr)}")
    print(f"  las tres    : {len(ke & kc & kr)}")

    tri = (eda.merge(ecg[["sujeto", "idx", "etiqueta_ecg"] + f_ecg], on=["sujeto", "idx"], how="inner")
              .merge(resp[["sujeto", "idx", "etiqueta_resp"] + f_resp], on=["sujeto", "idx"], how="inner"))

    ok = (tri["etiqueta"] == tri["etiqueta_ecg"]) & (tri["etiqueta"] == tri["etiqueta_resp"])
    n_mal = int((~ok).sum())
    print(f"\nEtiquetas discrepantes en la intersección: {n_mal} de {len(tri)} "
          f"({100 * n_mal / max(len(tri), 1):.2f} %)")
    if n_mal:
        print(tri.loc[~ok].groupby("sujeto").size().to_string())
        if n_mal / len(tri) > 0.01:
            print("[ALERTA] más de 1 % de discrepancia: revisar origen del tiempo o criterio de etiqueta.")
    tri = tri[ok].copy()

    cols = f_eda + f_ecg + f_resp
    valores = tri[cols].to_numpy(dtype=float)
    malas = ~np.isfinite(valores).all(axis=1)
    if malas.any():
        print(f"\nFilas con NaN/inf en alguna característica: {int(malas.sum())} (se descartan).")
        tri = tri[~malas]

    tri = tri.sort_values(["sujeto", "t_inicio"]).reset_index(drop=True)
    out = tri[["sujeto", "t_inicio", "etiqueta", "pureza"] + cols]

    por_clase = out.groupby("etiqueta").size()
    print(f"\nFILAS FINALES: {len(out)} | baseline {por_clase.get(1, 0)} | estrés {por_clase.get(2, 0)} "
          f"| diversión {por_clase.get(3, 0)}")
    qc = out.groupby(["sujeto", "etiqueta"]).size().unstack(fill_value=0)
    qc.columns = [f"clase_{c}" for c in qc.columns]
    qc["total"] = qc.sum(axis=1)
    print("\nVentanas por sujeto y clase (intersección de las tres señales, solo pecho):")
    print(qc.to_string())
    print(f"\nMínimo de ventanas de estrés por sujeto: {qc['clase_2'].min()} ({qc['clase_2'].idxmin()})")

    if args.previa:
        prev = pd.read_csv(args.previa, usecols=["sujeto", "etiqueta"])
        pq = prev.groupby(["sujeto", "etiqueta"]).size().unstack(fill_value=0)
        pq.columns = [f"previa_{c}" for c in pq.columns]
        comp = qc[["clase_1", "clase_2", "clase_3"]].join(pq, how="left")
        for c in (1, 2, 3):
            comp[f"ganancia_{c}"] = comp[f"clase_{c}"] - comp[f"previa_{c}"]
        print("\nComparación con la fusión anterior (con muñeca):")
        print(comp[["previa_2", "clase_2", "ganancia_2", "ganancia_1", "ganancia_3"]].to_string())
        print(f"Estrés: {int(comp['previa_2'].sum())} -> {int(comp['clase_2'].sum())} "
              f"({int(comp['ganancia_2'].sum()):+d})")

    carpeta = os.path.dirname(os.path.abspath(args.salida))
    os.makedirs(carpeta, exist_ok=True)
    out.to_csv(args.salida, index=False)
    qc.to_csv(os.path.join(carpeta, "fusion_pecho_qc.csv"))
    print(f"\n{args.salida}: {out.shape[0]} filas x {out.shape[1]} columnas")


if __name__ == "__main__":
    main()
