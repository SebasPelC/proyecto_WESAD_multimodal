#!/usr/bin/env python3
"""
comparacion_definitiva_loso.py
==============================
Protocolo común y riguroso para comparar AdaBoost, Random Forest y LDA sobre WESAD (LOSO).

Proyecto: "Sistema Analítico para la Detección Temprana de Estrés Laboral en Personal de Salud".
Semillero en Procesamiento de Bioseñales · Grupo de Investigación en Automática · UTP.
Responsables: Sebastián (EDA, AdaBoost), Hamilton (RESP, LDA), Santiago (ECG, Random Forest).

Reutiliza la lógica de loso_adaboost.py, metricas_loso.py, ajuste_adaboost.py, shap_loso_2.py,
shap_analisis_2.py y control_tiempo.py. Las funciones se copian aquí (mismo código) para que el
archivo sea autocontenido: carga y orden de la tabla, poda voraz |r| > 0.98, escalado, desfases del
submuestreo 1/80, pesos de clase, candidatos del ajuste, LOSO interno, SHAP por permutación.

------------------------------------------------------------------------------------------------
PROTOCOLO (idéntico para los tres algoritmos)
------------------------------------------------------------------------------------------------
  Tabla      EDA_ECG_RESP_pecho_fusion_sin_scl.csv (MD5 b1c67baa45c6100e64c536f697ae42cc; aborta si no
             coincide). 121 852 ventanas, 15 sujetos, 31 predictoras en el orden de la tabla.
  Problema   binario: estrés (etiqueta 2) = 1; baseline (1) + diversión (3) = 0.
  Validación LOSO de 15 pliegues (orden alfabético de sujetos, como LeaveOneGroupOut).
  Pliegue    escalado (StandardScaler) y poda |r| > 0.98 ajustados SOLO con el entrenamiento.
  Submuestreo  entrenamiento 1 de cada 80 ventanas: orden_t % 80 == desfase, desfases 0/16/32/48/64
             (uno por semilla) y random_state = 42 + k. La tabla se ordena por sujeto y t_inicio.
             Prueba: TODAS las ventanas del sujeto apartado. Las "5 semillas" son 5 desfases fijos.
  Corte      estrés si P(estrés) > 0.5 (argmax de predict_proba; empate -> no estrés). No se ajusta.

MANEJO DEL DESBALANCE (≈ 70 % no estrés / 30 % estrés)
  No se descartan ni se duplican ventanas: el submuestreo 1/80 es uniforme en el tiempo y conserva la
  proporción real de clases. El desbalance se trata por COSTO (cada error de la clase minoritaria pesa
  más), con el esquema equivalente en cada algoritmo:
    AdaBoost  pesos de muestra w_c = (n / (2 n_c))^α    (α = 1 en la configuración fija)
    RF        class_weight = "balanced"                 (mismo n / (2 n_c) que AdaBoost con α = 1)
    LDA       priors = [0.5, 0.5]                       (en la regla de Bayes del LDA es exactamente
              darle el mismo costo a las dos clases; no cambia las medias ni la covarianza estimadas)
  En el ajuste anidado la INTENSIDAD de esa compensación también se elige con los 14 sujetos de
  entrenamiento (α ∈ {0, 0.5, 1, 1.5}; class_weight ∈ {None, balanced, balanced_subsample};
  priors ∈ {empíricas, iguales}). Las métricas principales son insensibles al desbalance (F1 macro,
  balanced accuracy, MCC, AUC-PR) y se reportan las líneas base de azar y clase mayoritaria.

RESULTADOS (pre-registrados en config_usada.json ANTES de entrenar)
  oficial     ajuste ANIDADO dentro de cada pliegue (LOSO interno sobre los 14 de entrenamiento),
              20 candidatos (candidato 0 = configuración fija + 19 sorteados con default_rng(42));
              si el espacio tiene <= 20 combinaciones, búsqueda exhaustiva (LDA: 14).
  fija        configuración fija de cada algoritmo (candidato 0), 5 semillas. Referencia/continuidad.
  fija_paso8  configuración fija con submuestreo 1/8 (desfases 0-4). SECUNDARIO y descriptivo:
              mide cuánto depende la comparación de la cantidad de datos de entrenamiento.
  Comparación principal: F1 macro por sujeto, oficial contra oficial, en los tres pares; prueba exacta
  de aleatorización por signos (2^15 permutaciones) con corrección de Holm, e IC 95 % bootstrap.

FASES
  0  verificación de la tabla, pre-registro, huellas de los pliegues y CONTROL (AdaBoost fijo debe
     reproducir el doc 21, sin_scl_31: accuracy 0.9283, F1 0.9153, recall 0.9011, AUC 0.9755, ±0.003).
     Si falla, el script se detiene antes de las fases pesadas.
  1  líneas base: azar, clase mayoritaria y solo tiempo (control_tiempo.py; debe dar F1 0.957 y 0.835).
  2  configuraciones fijas (RF, LDA; AdaBoost ya se corrió en la fase 0) y sensibilidad paso 8.
  3  ajuste anidado de los tres algoritmos.
  4  SHAP de los modelos oficiales (mismo método que shap_loso_2.py).
  5  agregación, comparaciones, controles finales, REPORTE.md y zip.

USO
  python comparacion_definitiva_loso.py --tabla EDA_ECG_RESP_pecho_fusion_sin_scl.csv \
         --salida /kaggle/working/resultados_definitivos --procesos 4
  Prueba de tiempos (1 sujeto y 1 semilla por fase; NO es resultado; escribe en <salida>_PRUEBA):
         ... --prueba [--sujeto-prueba S2]
  Continuar en otra sesión (la salida anterior se agregó como entrada de Kaggle):
         ... --reanudar-desde /kaggle/input/<entrada>/resultados_definitivos
  Otras opciones: --fases 0 1 2 3 4 5 | --limite-horas 11 | --aceptar-cambio-script

REANUDACIÓN
  Cada tarea (fase, algoritmo, variante, pliegue, semilla) se guarda al terminar con escritura atómica
  (archivo temporal + os.replace). Al repetir el comando, las tareas guardadas y válidas se saltan.
  Si se acerca --limite-horas, no se lanzan tareas nuevas, se terminan las que están corriendo, se
  comprime la salida y el script termina con el aviso "INCOMPLETO". Se continúa en otra sesión con
  --reanudar-desde. Si cambian la configuración científica o las versiones de las librerías, el script
  se niega a mezclar resultados.
"""
import os

# Un hilo por proceso: evita la sobresuscripción (4 procesos x N hilos de BLAS) y ayuda al determinismo.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score,  # noqa: E402
                             balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =================================================================================================
# 1. CONSTANTES DEL PROTOCOLO (forman parte del pre-registro; no son argumentos a propósito)
# =================================================================================================
NOMBRE_TABLA = "EDA_ECG_RESP_pecho_fusion_sin_scl.csv"
MD5_TABLA = "b1c67baa45c6100e64c536f697ae42cc"
N_VENTANAS = 121852
CONTEO_ETIQUETAS = {1: 66859, 2: 36279, 3: 18714}
SUJETOS = ["S10", "S11", "S13", "S14", "S15", "S16", "S17", "S2", "S3", "S4", "S5", "S6", "S7",
           "S8", "S9"]                                    # orden de LeaveOneGroupOut (alfabético)
NO_PREDICTORAS = ["sujeto", "t_inicio", "etiqueta", "pureza"]
COLUMNAS = [                                               # 31 predictoras, en el orden de la tabla
    "chest_scr_mean", "chest_scr_std", "chest_scr_min", "chest_scr_peak_count",
    "chest_scr_peak_mean_amp", "chest_eda_spectral_power_low",
    "ecg_mean_rr_ms", "ecg_sdnn_ms", "ecg_mean_hr_bpm", "ecg_std_hr_bpm", "ecg_rmssd_ms",
    "ecg_nn50", "ecg_pnn50", "ecg_LF", "ecg_HF", "ecg_LF_HF",
    "resp_n_ciclos", "resp_inhalacion_media", "resp_inhalacion_std", "resp_exhalacion_media",
    "resp_exhalacion_std", "resp_IE_media", "resp_IE_std", "resp_duracion_ciclo_media",
    "resp_duracion_ciclo_std", "resp_stretch_media", "resp_stretch_std", "resp_tasa_media",
    "resp_tasa_std", "resp_volumen_rel_media", "resp_volumen_rel_std"]
GRUPOS = {"chest": "EDA_pecho", "ecg": "ECG", "resp": "RESP"}

SEMILLA = 42                 # random_state = 42 + k
N_SEM = 5                    # semillas / desfases
PASO_TRAIN = 80              # submuestreo del entrenamiento (oficial y fija)
PASO_SENS = 8                # sensibilidad (secundario)
PASO_VAL = 8                 # validación interna del ajuste: 1 de cada 8 ventanas del sujeto interno
UMBRAL_CORR = 0.98
N_CANDIDATOS = 20
MARGEN = 0.0                 # un candidato debe superar a la base en F1 interno por este margen
B_BOOT = 2000                # remuestreos bootstrap sobre sujetos
SEMILLA_BOOT = 0             # default_rng(0); la MISMA matriz de remuestreo para todo (pareado)
UMBRAL_DIF = 0.005           # sujetos mejor / peor
PASO_SHAP = 10               # 1 de cada 10 ventanas de prueba explicadas (las mismas en todas las semillas)
N_FONDO = 300                # filas de fondo del entrenamiento del pliegue
RF_N_ARBOLES = 300
CONTROL_ESPERADO = {"accuracy": 0.9283, "f1_macro": 0.9153, "recall_estres": 0.9011,
                    "auc_roc": 0.9755}                     # doc 21, sin_scl_31
CONTROL_TIEMPO_ESPERADO = {"t_segundos": 0.9571, "t_fraccion_sesion": 0.8354}  # F1, profundidad 3
TOL_CONTROL = 0.003
VERSIONES_REFERENCIA = {"python": "3.13", "numpy": "2.1.3", "pandas": "2.3.3",
                        "scikit-learn": "1.6.1", "joblib": "1.6.0", "shap": "0.52.0"}

ALGORITMOS = ("adaboost", "rf", "lda")
NOMBRE_ALG = {"adaboost": "AdaBoost", "rf": "Random Forest", "lda": "LDA"}
CONFIGS = ("oficial", "fija", "fija_paso8")
ROL_CONFIG = {"oficial": "OFICIAL (anidado)", "fija": "REFERENCIA (fija)",
              "fija_paso8": "SECUNDARIO (fija, paso 8)"}
METRICAS = ["accuracy", "balanced_accuracy", "f1_macro", "f1_estres", "mcc", "auc_roc", "auc_pr",
            "recall_estres", "precision_estres", "especificidad"]
METRICA_PRINCIPAL = "f1_macro"
PARES = [("adaboost", "rf"), ("adaboost", "lda"), ("rf", "lda")]

# --- AdaBoost: igual que ajuste_adaboost.py (480 combinaciones) ---
ADA_BASE = dict(n_estimators=100, learning_rate=1.0, max_depth=None, min_samples_split=20, alfa=1.0)
ADA_ESPACIO = dict(n_estimators=[50, 100, 200, 400], learning_rate=[0.1, 0.5, 1.0],
                   max_depth=[1, 2, 3, 5, None], min_samples_split=[20, 50],
                   alfa=[0.0, 0.5, 1.0, 1.5])
# --- Random Forest: espacio de Santiago con min_samples_leaf reescalado al submuestreo 1/80 ---
# Santiago diseñó {1, 5, 20, 50, 100} para ~113 000 filas de entrenamiento; con 1/80 hay ~1 400.
# Con hojas de 100 filas y max_samples 0.5 cada árbol tendría ~7 hojas: medio espacio inservible.
# Se usa {1, 2, 5, 10, 20, 50}: conserva PARAMS_A (hoja 50) y cubre árboles más finos (864 comb.).
RF_BASE = dict(max_depth=20, min_samples_leaf=50, max_features="log2", class_weight="balanced",
               max_samples=0.5)                         # PARAMS_A de Santiago, literal
RF_ESPACIO = dict(max_depth=[None, 8, 12, 20], min_samples_leaf=[1, 2, 5, 10, 20, 50],
                  max_features=["sqrt", "log2", 0.3, 0.5],
                  class_weight=[None, "balanced", "balanced_subsample"], max_samples=[None, 0.3, 0.5])
# --- LDA: espacio pequeño, búsqueda exhaustiva (14 combinaciones) ---
LDA_BASE = dict(solver="svd", shrinkage=None, priors="iguales")   # lo de Hamilton
LDA_SOLVERS = [("svd", None), ("lsqr", "auto"), ("lsqr", 0.1), ("lsqr", 0.3), ("lsqr", 0.5),
               ("lsqr", 0.7), ("lsqr", 0.9)]
LDA_PRIORS = ["empiricas", "iguales"]

BASES = {"adaboost": ADA_BASE, "rf": RF_BASE, "lda": LDA_BASE}

# Referencia de WESAD (Schmidt et al., 2018, Tabla 4, binario, LOSO, "chest physio"; F1 macro y
# accuracy en %). Orientativa: el paper usa ECG+EDA+EMG+RESP+TEMP y otras ventanas.
REFERENCIA_WESAD = {"adaboost": (87.11, 89.76), "rf": (90.44, 92.01), "lda": (91.47, 93.12)}
MEJOR_WESAD = ("LDA, chest physio", 91.47, 93.12)

# Duración estimada inicial de una tarea (s) antes de haber medido ninguna (para el límite de tiempo).
ESTIMACION_INICIAL = {"0": 900, "1": 900, "2": 900, "3": 3600, "4": 3600}


# =================================================================================================
# 2. CANDIDATOS DEL AJUSTE (misma regla que ajuste_adaboost.generar_candidatos)
# =================================================================================================
def espacio_completo(alg):
    if alg == "adaboost":
        return [dict(zip(ADA_ESPACIO, v)) for v in itertools.product(*ADA_ESPACIO.values())]
    if alg == "rf":
        return [dict(zip(RF_ESPACIO, v)) for v in itertools.product(*RF_ESPACIO.values())]
    return [dict(solver=s, shrinkage=sh, priors=p) for (s, sh) in LDA_SOLVERS for p in LDA_PRIORS]


def generar_candidatos(alg):
    """El candidato 0 es SIEMPRE la configuración fija. El resto: 19 sorteados sin reemplazo con
    default_rng(42) o, si el espacio tiene <= 20 combinaciones, todas (búsqueda exhaustiva)."""
    base = BASES[alg]
    rng = np.random.default_rng(SEMILLA)
    otras = [c for c in espacio_completo(alg) if c != base]
    if N_CANDIDATOS - 1 >= len(otras):
        elegidas = otras
    else:
        idx = rng.choice(len(otras), size=N_CANDIDATOS - 1, replace=False)
        elegidas = [otras[i] for i in sorted(idx)]
    return [dict(base)] + elegidas


CANDIDATOS = {alg: generar_candidatos(alg) for alg in ALGORITMOS}


# =================================================================================================
# 3. DATOS (igual que loso_adaboost.cargar_tabla / columnas_predictoras)
# =================================================================================================
def md5_archivo(ruta):
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def cargar_datos(ruta):
    df = pd.read_csv(ruta)
    df = df[df["etiqueta"].isin([1, 2, 3])].copy()
    df["sujeto"] = df["sujeto"].astype(str)
    # el submuestreo 1/paso cuenta filas dentro de cada sujeto: el orden temporal debe ser fijo
    df = df.sort_values(["sujeto", "t_inicio"]).reset_index(drop=True)
    cols = [c for c in df.columns if c.startswith(("ecg_", "resp_", "chest_"))]
    X = df[cols].to_numpy(dtype=float)
    y = (df["etiqueta"].to_numpy() == 2).astype(int)
    grupos = df["sujeto"].to_numpy()
    pliegues = list(LeaveOneGroupOut().split(X, y, grupos))
    return {"df": df, "cols": cols, "X": X, "y": y, "grupos": grupos,
            "orden_t": df.groupby("sujeto").cumcount().to_numpy(),
            "t": df["t_inicio"].to_numpy(dtype=np.float64),
            "etiqueta": df["etiqueta"].to_numpy(), "pliegues": pliegues,
            "sujeto_pliegue": [str(grupos[te][0]) for _, te in pliegues]}


def verificar_datos(D):
    """Devuelve una lista de (nombre, valor, esperado, ok)."""
    df = D["df"]
    filas = [
        ("forma", str(df.shape), f"({N_VENTANAS}, 35)", df.shape == (N_VENTANAS, 35)),
        ("conteo_etiquetas", str(df["etiqueta"].value_counts().sort_index().to_dict()),
         str(CONTEO_ETIQUETAS), df["etiqueta"].value_counts().sort_index().to_dict() == CONTEO_ETIQUETAS),
        ("sujetos_en_orden_loso", ",".join(D["sujeto_pliegue"]), ",".join(SUJETOS),
         D["sujeto_pliegue"] == SUJETOS),
        ("columnas_predictoras", f"{len(D['cols'])} en orden de tabla", "31 esperadas",
         D["cols"] == COLUMNAS),
        ("columnas_no_predictoras", ",".join(c for c in df.columns if c not in D["cols"]),
         ",".join(NO_PREDICTORAS), [c for c in df.columns if c not in D["cols"]] == NO_PREDICTORAS),
        ("nan_en_predictoras", int(np.isnan(D["X"]).sum()), 0, int(np.isnan(D["X"]).sum()) == 0),
        ("duplicados_sujeto_t_inicio", int(df.duplicated(["sujeto", "t_inicio"]).sum()), 0,
         int(df.duplicated(["sujeto", "t_inicio"]).sum()) == 0),
    ]
    for _, te in D["pliegues"]:
        tr = np.setdiff1d(np.arange(len(df)), te)
        if set(D["grupos"][tr]) & {D["grupos"][te][0]}:
            filas.append(("loso_estricto", "sujeto de prueba en entrenamiento", "nunca", False))
            break
    else:
        filas.append(("loso_estricto", "ningún sujeto de prueba en su entrenamiento", "nunca", True))
    return filas


def grupo_de(nombre):
    for p in ("chest_", "ecg_", "resp_"):
        if nombre.startswith(p):
            return GRUPOS[p.rstrip("_")]
    return "otro"


# =================================================================================================
# 4. PREPARACIÓN Y MODELOS (código de loso_adaboost.py / ajuste_adaboost.py)
# =================================================================================================
def quitar_correlacionadas(X_train, umbral=UMBRAL_CORR):
    """Poda voraz por orden de columnas: se conserva la primera de cada par con |r| > umbral."""
    corr = np.nan_to_num(np.abs(np.corrcoef(X_train, rowvar=False)))
    conservar = np.ones(corr.shape[0], dtype=bool)
    for i in range(corr.shape[0]):
        if not conservar[i]:
            continue
        for j in range(i + 1, corr.shape[0]):
            if conservar[j] and corr[i, j] > umbral:
                conservar[j] = False
    return conservar


def preparar(X_tr, X_te):
    """Poda por correlación y escalado, ajustados SOLO con X_tr."""
    conservar = quitar_correlacionadas(X_tr)
    esc = StandardScaler().fit(X_tr[:, conservar])
    return esc.transform(X_tr[:, conservar]), esc.transform(X_te[:, conservar]), conservar


def desfase(s, paso):
    return (s * max(paso // N_SEM, 1)) % paso


def indices_train(D, k, s, paso):
    tr = D["pliegues"][k][0]
    return tr[D["orden_t"][tr] % paso == desfase(s, paso)]       # submuestreo SOLO del entrenamiento


def huella(idx):
    return hashlib.sha1(np.ascontiguousarray(idx, dtype=np.int64).tobytes()).hexdigest()[:16]


def entrenar(alg, p, A, y_tr, semilla):
    if alg == "adaboost":
        n = len(y_tr)
        cuentas = np.array([(y_tr == 0).sum(), (y_tr == 1).sum()], dtype=float)
        w = (n / (2 * cuentas)) ** p["alfa"]                        # (n / (k n_c))^α
        modelo = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(min_samples_split=p["min_samples_split"],
                                             criterion="entropy", max_depth=p["max_depth"]),
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=semilla)
        return modelo.fit(A, y_tr, sample_weight=w[y_tr])
    if alg == "rf":
        modelo = RandomForestClassifier(
            n_estimators=RF_N_ARBOLES, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], class_weight=p["class_weight"],
            max_samples=p["max_samples"], bootstrap=True, n_jobs=1, random_state=semilla)
        return modelo.fit(A, y_tr)
    priors = None if p["priors"] == "empiricas" else np.array([0.5, 0.5])
    if p["solver"] == "svd":
        modelo = LinearDiscriminantAnalysis(solver="svd", priors=priors)
    else:
        modelo = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=p["shrinkage"], priors=priors)
    return modelo.fit(A, y_tr)


def predecir(modelo, B):
    """Probabilidad de estrés (float32, como en los scripts previos) y predicción por argmax."""
    P = modelo.predict_proba(B).astype(np.float32)
    return P[:, 1].copy(), P.argmax(axis=1).astype(np.int8)


def funcion_explicada(alg, modelo):
    """Salida que explica SHAP: log-odds de la probabilidad de estrés en los tres modelos.
    AdaBoost (SAMME binario) y LDA: decision_function, que ya es el log-odds de su predict_proba.
    RF: log-odds de predict_proba suavizado p' = (p·T + 0.5)/(T + 1), T = 300 árboles, que evita los
    infinitos de p = 0 o 1 sin crear zonas planas (un recorte duro las crearía)."""
    if alg in ("adaboost", "lda"):
        return modelo.decision_function

    def f(Z):
        p = modelo.predict_proba(Z)[:, 1]
        p = (p * RF_N_ARBOLES + 0.5) / (RF_N_ARBOLES + 1)
        return np.log(p) - np.log1p(-p)
    return f


# =================================================================================================
# 5. TAREAS (se ejecutan en los procesos trabajadores; cada una se guarda en su propio archivo)
# =================================================================================================
DATOS = None


def _iniciar_trabajador(ruta_tabla):
    global DATOS
    warnings.filterwarnings("ignore")
    DATOS = cargar_datos(ruta_tabla)


def t_fija(alg, config, k, s):
    """Configuración fija (candidato 0) en un pliegue y una semilla."""
    D = DATOS
    paso = PASO_TRAIN if config == "fija" else PASO_SENS
    tr_s = indices_train(D, k, s, paso)
    te = D["pliegues"][k][1]
    A, B, cons = preparar(D["X"][tr_s], D["X"][te])
    p1, pred = predecir(entrenar(alg, BASES[alg], A, D["y"][tr_s], SEMILLA + s), B)
    return {"te": te.astype(np.int32), "p1": p1, "pred": pred, "conservar": cons,
            "huella_tr": huella(tr_s), "huella_te": huella(te), "n_train": len(tr_s)}


def preparar_interno(D, k):
    """Pliegues internos POR PERSONA con las 14 de entrenamiento (igual que ajuste_adaboost.py):
    entrenamiento interno con desfase 0 del submuestreo 1/80; validación con 1 de cada 8 ventanas."""
    tr = D["pliegues"][k][0]
    interno = []
    for a, b in LeaveOneGroupOut().split(tr, groups=D["grupos"][tr]):
        ia, ib = tr[a], tr[b]
        ia = ia[D["orden_t"][ia] % PASO_TRAIN == 0]
        ib = ib[D["orden_t"][ib] % PASO_VAL == 0]
        A, B, _ = preparar(D["X"][ia], D["X"][ib])
        interno.append((A, D["y"][ia], B, D["y"][ib]))
    return interno


def puntaje_interno(alg, p, interno):
    """F1 macro sobre todas las ventanas de validación interna juntas (como ajuste_adaboost.py)."""
    reales, preds = [], []
    for A, ya, B, yb in interno:
        preds.append(entrenar(alg, p, A, ya, SEMILLA).predict(B))
        reales.append(yb)
    return float(f1_score(np.concatenate(reales), np.concatenate(preds), average="macro",
                          labels=[0, 1], zero_division=0))


def t_anidada(alg, k, semillas):
    """Ajuste anidado en un pliegue externo: elección con los 14 de entrenamiento y evaluación del
    elegido (y del candidato 0, para el control de determinismo) con las semillas pedidas."""
    D = DATOS
    cands = CANDIDATOS[alg]
    t0 = time.time()
    interno = preparar_interno(D, k)
    puntajes, seg_cand = [], []
    for p in cands:
        ti = time.time()
        puntajes.append(puntaje_interno(alg, p, interno))
        seg_cand.append(time.time() - ti)
    mejor = int(np.argmax(puntajes))                    # empate -> gana el índice menor (la base)
    if mejor != 0 and puntajes[mejor] < puntajes[0] + MARGEN:
        mejor = 0
    t_sel = time.time() - t0
    te = D["pliegues"][k][1]
    out = {"te": te.astype(np.int32), "mejor": mejor, "params": cands[mejor],
           "puntajes": puntajes, "segundos_candidato": seg_cand, "segundos_seleccion": t_sel,
           "semillas": list(semillas), "p1": [], "pred": [], "p1_c0": [], "conservar": [],
           "huella_tr": [], "huella_te": huella(te)}
    for s in semillas:
        tr_s = indices_train(D, k, s, PASO_TRAIN)
        A, B, cons = preparar(D["X"][tr_s], D["X"][te])
        p0, pr0 = predecir(entrenar(alg, cands[0], A, D["y"][tr_s], SEMILLA + s), B)
        if mejor == 0:
            p1, pr = p0, pr0
        else:
            p1, pr = predecir(entrenar(alg, cands[mejor], A, D["y"][tr_s], SEMILLA + s), B)
        out["p1"].append(p1)
        out["pred"].append(pr)
        out["p1_c0"].append(p0)
        out["conservar"].append(cons)
        out["huella_tr"].append(huella(tr_s))
    return out


def t_shap(alg, k, s, params, p1_esperado):
    """SHAP por permutación del modelo OFICIAL (pliegue k, semilla s), igual que shap_loso_2.py:
    Permutation, max_evals = 2p + 1, masker Independent explícito con fondo de 300 filas del
    entrenamiento del pliegue (default_rng(semilla)), 1 de cada 10 ventanas de prueba.
    Añadido por rigor: seed = semilla en el explicador (shap_loso_2.py lo dejaba sin fijar)."""
    import shap
    D = DATOS
    tr_s = indices_train(D, k, s, PASO_TRAIN)
    te = D["pliegues"][k][1]
    te_sub = te[::PASO_SHAP]
    conservar = quitar_correlacionadas(D["X"][tr_s])
    esc = StandardScaler().fit(D["X"][tr_s][:, conservar])
    A = esc.transform(D["X"][tr_s][:, conservar])
    B = esc.transform(D["X"][te_sub][:, conservar])
    modelo = entrenar(alg, params, A, D["y"][tr_s], SEMILLA + s)
    proba, _ = predecir(modelo, B)
    dif_det = float(np.max(np.abs(proba.astype(np.float64) - np.asarray(p1_esperado, dtype=np.float64))))
    rng = np.random.default_rng(SEMILLA + s)
    fondo = A[rng.choice(len(A), size=min(N_FONDO, len(A)), replace=False)]
    f = funcion_explicada(alg, modelo)
    masker = shap.maskers.Independent(fondo, max_samples=len(fondo))
    expl = shap.explainers.Permutation(f, masker, max_evals=2 * A.shape[1] + 1, seed=SEMILLA + s)
    sv = expl(B, silent=True)
    salida = np.asarray(f(B), dtype=np.float64)
    base = np.asarray(sv.base_values, dtype=np.float64).reshape(-1)
    err = float(np.max(np.abs(base + sv.values.sum(axis=1) - salida)))
    shap_31 = np.full((len(te_sub), len(COLUMNAS)), np.nan, dtype=np.float32)
    shap_31[:, conservar] = sv.values.astype(np.float32)
    frac_sat = np.nan
    if alg == "rf":
        p_cruda = modelo.predict_proba(B)[:, 1]
        frac_sat = float(np.mean((p_cruda == 0) | (p_cruda == 1)))
    return {"te_sub": te_sub.astype(np.int32), "shap": shap_31, "base": base.astype(np.float32),
            "salida": salida.astype(np.float32), "proba": proba,
            "X_crudo": D["X"][te_sub].astype(np.float32), "y": D["y"][te_sub].astype(np.int8),
            "conservar": conservar, "err_aditividad": err, "dif_determinismo": dif_det,
            "frac_p_saturada": frac_sat, "n_fondo": len(fondo), "huella_tr": huella(tr_s)}


def t_lineas_base():
    """Azar uniforme, clase mayoritaria y solo tiempo (control_tiempo.py). Ninguno usa señales."""
    D = DATOS
    y, grupos, t, N = D["y"], D["grupos"], D["t"], len(D["y"])
    frac = np.zeros_like(t)
    for s in SUJETOS:
        m = grupos == s
        frac[m] = (t[m] - t[m].min()) / max(t[m].max() - t[m].min(), 1e-9)
    out = {}
    # azar uniforme: puntaje U(0, 1) por ventana; estrés si > 0.5. Es la definición del paper (F1 ~0.48).
    p1 = np.zeros((N_SEM, N), dtype=np.float32)
    for r in range(N_SEM):
        p1[r] = np.random.default_rng(r).random(N).astype(np.float32)
    out["azar_uniforme"] = {"p1": p1, "pred": (p1 > 0.5).astype(np.int8)}
    # clase mayoritaria del entrenamiento de cada pliegue (siempre "no estrés"); puntaje constante
    pred = np.zeros(N, dtype=np.int8)
    for tr, te in D["pliegues"]:
        pred[te] = int(np.bincount(y[tr]).argmax())
    out["clase_mayoritaria"] = {"p1": np.zeros((1, N), dtype=np.float32), "pred": pred[None, :]}
    # solo tiempo, esquema original (todas las ventanas de entrenamiento, una corrida, random_state 0)
    for nombre, x in (("t_segundos", t), ("t_fraccion_sesion", frac)):
        for prof in (3, 6):
            p1 = np.zeros((1, N), dtype=np.float32)
            pr = np.zeros((1, N), dtype=np.int8)
            for tr, te in D["pliegues"]:
                arbol = DecisionTreeClassifier(max_depth=prof, class_weight="balanced", random_state=0)
                arbol.fit(x[tr].reshape(-1, 1), y[tr])
                p1[0, te] = arbol.predict_proba(x[te].reshape(-1, 1))[:, 1]
                pr[0, te] = arbol.predict(x[te].reshape(-1, 1))
            out[f"tiempo_{nombre}_prof{prof}"] = {"p1": p1, "pred": pr}
            # misma línea base con el submuestreo 1/80 y los 5 desfases del protocolo
            p1 = np.zeros((N_SEM, N), dtype=np.float32)
            pr = np.zeros((N_SEM, N), dtype=np.int8)
            for s in range(N_SEM):
                for k, (tr, te) in enumerate(D["pliegues"]):
                    tr_s = indices_train(D, k, s, PASO_TRAIN)
                    arbol = DecisionTreeClassifier(max_depth=prof, class_weight="balanced",
                                                   random_state=0)
                    arbol.fit(x[tr_s].reshape(-1, 1), y[tr_s])
                    p1[s, te] = arbol.predict_proba(x[te].reshape(-1, 1))[:, 1]
                    pr[s, te] = arbol.predict(x[te].reshape(-1, 1))
            out[f"tiempo_{nombre}_prof{prof}_paso80"] = {"p1": p1, "pred": pr}
    return {"variantes": out}


FUNCIONES = {"fija": t_fija, "anidada": t_anidada, "shap": t_shap, "lineas_base": t_lineas_base}


def cpu_modelo():
    """Modelo de CPU. Con las mismas librerías, máquinas distintas pueden dar diferencias de redondeo
    que cambian algún árbol (medido: ~0.001 de F1 entre el Kaggle del doc 21 y otra máquina)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for linea in f:
                if linea.lower().startswith("model name"):
                    return linea.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def ejecutar_tarea(nombre_fn, kwargs, ruta, firma):
    """Corre una tarea en un trabajador y la guarda de forma atómica. Devuelve solo un resumen."""
    t0 = time.time()
    res = FUNCIONES[nombre_fn](**kwargs)
    res.update({"ok": True, "firma": firma, "segundos": time.time() - t0, "kwargs_resumen":
                {k: v for k, v in kwargs.items() if k not in ("p1_esperado",)},
                "pid": os.getpid(), "cpu": cpu_modelo(), "maquina": platform.node()})
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = f"{ruta}.tmp-{os.getpid()}"
    joblib.dump(res, tmp, compress=3)
    os.replace(tmp, ruta)                                   # escritura atómica
    return {"segundos": res["segundos"]}


# =================================================================================================
# 6. INFRAESTRUCTURA: registro, reloj, checkpoints, planificador
# =================================================================================================
class Registro:
    def __init__(self, ruta):
        self.ruta = ruta

    def __call__(self, *partes):
        texto = " ".join(str(p) for p in partes)
        sello = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        linea = f"[{sello}] {texto}"
        print(linea, flush=True)
        with open(self.ruta, "a", encoding="utf-8") as f:
            f.write(linea + "\n")


class Reloj:
    def __init__(self, limite_horas):
        self.inicio = time.time()
        self.limite = limite_horas * 3600
        self.duraciones = {}

    def transcurrido(self):
        return time.time() - self.inicio

    def estimacion(self, clave):
        d = self.duraciones.get(clave)
        return 1.2 * max(d) if d else ESTIMACION_INICIAL[clave.split("|")[0]]

    def registrar(self, clave, seg):
        self.duraciones.setdefault(clave, []).append(seg)


def checkpoint_valido(ruta, firma):
    if not os.path.exists(ruta):
        return False
    try:
        d = joblib.load(ruta)
        return bool(d.get("ok")) and d.get("firma") == firma
    except Exception:
        return False


def cargar_checkpoint(ruta, firma):
    d = joblib.load(ruta)
    if not d.get("ok") or d.get("firma") != firma:
        raise SystemExit(f"Checkpoint inválido o de otra configuración: {ruta}")
    return d


def ruta_tarea(salida, fase, alg, variante, k=None, s=None):
    nombre = "tarea"
    if k is not None:
        nombre = f"k{k:02d}_{SUJETOS[k]}"
    if s is not None:
        nombre += f"_s{s}"
    return os.path.join(salida, "tareas", f"fase{fase}", alg, variante, nombre + ".joblib")


def ejecutar_tareas(pool, tareas, procesos, reloj, log, firma, titulo):
    """tareas: dicts con id, fn, kwargs, ruta, clave. Salta las ya guardadas. Respeta el límite de tiempo.
    Devuelve True si todas quedaron hechas."""
    pendientes = [t for t in tareas if not checkpoint_valido(t["ruta"], firma)]
    hechas_antes = len(tareas) - len(pendientes)
    log(f"{titulo}: {len(tareas)} tareas | ya guardadas {hechas_antes} | pendientes {len(pendientes)}")
    if not pendientes:
        return True
    en_vuelo, terminadas, sin_tiempo = {}, 0, False
    t0 = time.time()
    while pendientes or en_vuelo:
        while pendientes and len(en_vuelo) < procesos and not sin_tiempo:
            t = pendientes[0]
            if reloj.transcurrido() + reloj.estimacion(t["clave"]) > reloj.limite:
                sin_tiempo = True
                log(f"[LÍMITE] no se lanzan más tareas: {reloj.transcurrido() / 3600:.2f} h usadas, "
                    f"siguiente tarea estimada en {reloj.estimacion(t['clave']) / 60:.0f} min")
                break
            fut = pool.submit(ejecutar_tarea, t["fn"], t["kwargs"], t["ruta"], firma)
            en_vuelo[fut] = t
            pendientes.pop(0)
        if not en_vuelo:
            break
        listos, _ = wait(list(en_vuelo), return_when=FIRST_COMPLETED)
        for fut in listos:
            t = en_vuelo.pop(fut)
            try:
                r = fut.result()
            except Exception:
                log(f"[ERROR] la tarea {t['id']} falló:\n{traceback.format_exc()}")
                for f2 in en_vuelo:
                    f2.cancel()
                raise
            reloj.registrar(t["clave"], r["segundos"])
            terminadas += 1
            ritmo = (time.time() - t0) / terminadas
            falta = ritmo * (len(pendientes) + len(en_vuelo))
            log(f"  [{titulo}] {t['id']} listo en {r['segundos']:.0f} s | {terminadas}/"
                f"{terminadas + len(pendientes) + len(en_vuelo)} de esta sesión | faltan ~{falta / 60:.0f} min")
    if pendientes:
        log(f"[INCOMPLETO] {titulo}: quedan {len(pendientes)} tareas para la siguiente sesión")
        return False
    return True


def obtener_versiones():
    v = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "scikit-learn": sklearn.__version__, "joblib": joblib.__version__, "scipy": scipy.__version__}
    try:
        import shap
        v["shap"] = shap.__version__
    except Exception:
        v["shap"] = "NO INSTALADO"
    return v


def copiar_previo(origen, destino, log):
    """Copia a la salida actual los archivos de una sesión anterior que todavía no estén."""
    n = 0
    for raiz, _, archivos in os.walk(origen):
        for a in archivos:
            if ".tmp" in a:
                continue
            src = os.path.join(raiz, a)
            dst = os.path.join(destino, os.path.relpath(src, origen))
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                n += 1
    log(f"Reanudación: {n} archivos copiados desde {origen}")


def comprimir(salida, log):
    ruta_zip = salida.rstrip("/\\") + ".zip"
    tmp = ruta_zip + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for raiz, _, archivos in os.walk(salida):
            for a in sorted(archivos):
                if ".tmp" in a:
                    continue
                ruta = os.path.join(raiz, a)
                z.write(ruta, os.path.relpath(ruta, os.path.dirname(salida.rstrip("/\\"))))
    os.replace(tmp, ruta_zip)
    log(f"Salida comprimida en {ruta_zip} ({os.path.getsize(ruta_zip) / 1e6:.1f} MB)")


# =================================================================================================
# 7. MÉTRICAS Y ESTADÍSTICA
# =================================================================================================
def metr(y, p1, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"accuracy": accuracy_score(y, pred),
           "balanced_accuracy": balanced_accuracy_score(y, pred),
           "f1_macro": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
           "f1_estres": f1_score(y, pred, pos_label=1, zero_division=0),
           "mcc": matthews_corrcoef(y, pred),
           "auc_roc": np.nan, "auc_pr": np.nan,
           "recall_estres": recall_score(y, pred, pos_label=1, zero_division=0),
           "precision_estres": precision_score(y, pred, pos_label=1, zero_division=0),
           "especificidad": recall_score(y, pred, pos_label=0, zero_division=0),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
           "pred_constante": bool(len(np.unique(pred)) == 1)}
    if len(np.unique(y)) == 2:
        p = np.asarray(p1, dtype=np.float64)
        out["auc_roc"] = roc_auc_score(y, p)
        out["auc_pr"] = average_precision_score(y, p)
    return out


class Bootstrap:
    """Una sola matriz de remuestreo de sujetos (default_rng(0)) para TODAS las cantidades: los IC son
    pareados entre algoritmos y no dependen del orden en que se calculan."""
    def __init__(self, n):
        self.idx = np.random.default_rng(SEMILLA_BOOT).integers(0, n, (B_BOOT, n))

    def ic(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) < 2 or np.isnan(x).all():
            return np.nan, np.nan
        medias = np.nanmean(x[self.idx], axis=1)
        lo, hi = np.percentile(medias, [2.5, 97.5])
        return float(lo), float(hi)


def p_signos_exacta(d):
    """Prueba exacta de aleatorización por signos (bilateral) sobre la media de diferencias pareadas."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2 or n > 20:
        return np.nan
    signos = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    nula = np.abs(signos @ d) / n
    return float(np.mean(nula >= abs(d.mean()) - 1e-12))


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    orden = np.argsort(p)
    m = len(p)
    aj = np.empty(m)
    acum = 0.0
    for i, j in enumerate(orden):
        acum = max(acum, min(1.0, (m - i) * p[j]))
        aj[j] = acum
    return aj


# =================================================================================================
# 8. PRE-REGISTRO Y CONFIGURACIÓN
# =================================================================================================
def construir_config(versiones, prueba, sujetos_idx, semillas):
    return {
        "tabla": NOMBRE_TABLA, "md5_tabla": MD5_TABLA, "n_ventanas": N_VENTANAS,
        "conteo_etiquetas": {str(k): v for k, v in CONTEO_ETIQUETAS.items()},
        "sujetos_orden_loso": SUJETOS, "columnas_predictoras": COLUMNAS, "no_predictoras": NO_PREDICTORAS,
        "problema": "binario: estres (etiqueta 2) = 1; baseline (1) + diversion (3) = 0",
        "validacion": "LOSO de 15 pliegues (LeaveOneGroupOut, orden alfabetico de sujetos)",
        "preprocesado": {"normalizacion": "global (StandardScaler) ajustada solo con entrenamiento",
                         "poda_correlacion": f"|r| > {UMBRAL_CORR}, voraz por orden de columnas, "
                                             "ajustada solo con entrenamiento"},
        "submuestreo": {"paso_train": PASO_TRAIN, "desfases": [desfase(s, PASO_TRAIN) for s in range(N_SEM)],
                        "random_state": [SEMILLA + s for s in range(N_SEM)],
                        "paso_sensibilidad": PASO_SENS,
                        "desfases_sensibilidad": [desfase(s, PASO_SENS) for s in range(N_SEM)],
                        "prueba": "todas las ventanas del sujeto apartado",
                        "nota": "las 5 semillas son 5 desfases fijos con random_state 42-46, "
                                "no semillas aleatorias independientes"},
        "corte": "estres si P(estres) > 0.5 (argmax de predict_proba, empate -> no estres); no se ajusta",
        "desbalance": {"adaboost": "pesos de muestra (n/(2 n_c))^alfa; alfa=1 en la fija",
                       "rf": "class_weight='balanced' en la fija", "lda": "priors [0.5, 0.5] en la fija",
                       "anidado": "la intensidad (alfa / class_weight / priors) se elige con los 14 de "
                                  "entrenamiento", "remuestreo": "ninguno (no se descartan ni duplican "
                                                                "ventanas por clase)"},
        "configuraciones_fijas": BASES, "rf_n_arboles": RF_N_ARBOLES,
        "espacios": {"adaboost": ADA_ESPACIO, "rf": RF_ESPACIO,
                     "lda": {"solver_shrinkage": LDA_SOLVERS, "priors": LDA_PRIORS}},
        "tamano_espacio": {a: len(espacio_completo(a)) for a in ALGORITMOS},
        "candidatos": CANDIDATOS,
        "anidado": {"interno": "LOSO interno con los 14 sujetos de entrenamiento",
                    "entrenamiento_interno": f"1/{PASO_TRAIN}, desfase 0, random_state {SEMILLA}",
                    "validacion_interna": f"1 de cada {PASO_VAL} ventanas del sujeto interno",
                    "criterio": "mayor F1 macro sobre las ventanas de validacion interna agrupadas",
                    "margen": MARGEN, "empate": "gana el candidato 0", "n_candidatos": N_CANDIDATOS,
                    "sorteo": "default_rng(42) sin reemplazo; exhaustivo si el espacio <= 20",
                    "evaluacion_final": "5 semillas y todas las ventanas de prueba"},
        "lineas_base": {"azar_uniforme": "puntaje U(0,1) por ventana (default_rng(0..4)); estres si > 0.5",
                        "clase_mayoritaria": "clase mas frecuente del entrenamiento de cada pliegue",
                        "solo_tiempo": "arbol de decision (prof. 3 y 6, class_weight balanced, "
                                       "random_state 0) con solo t_inicio o la fraccion de sesion; "
                                       "esquema original (todas las ventanas) y con paso 80",
                        "solo_tiempo_principal": "t_segundos, profundidad 3, esquema original"},
        "shap": {"explicador": "shap.explainers.Permutation", "max_evals": "2p+1 (p = columnas tras la poda)",
                 "masker": "Independent(fondo, max_samples=len(fondo))",
                 "fondo": f"{N_FONDO} filas del entrenamiento submuestreado del pliegue, default_rng(42+k)",
                 "ventanas": f"1 de cada {PASO_SHAP} ventanas de prueba (las mismas en todas las semillas)",
                 "seed_explicador": "42+k", "modelos": "oficiales (anidados)",
                 "salida": {"adaboost": "decision_function (log-odds)", "lda": "decision_function (log-odds)",
                            "rf": "log-odds de predict_proba suavizado (p*300+0.5)/301"},
                 "comparacion_entre_algoritmos": "solo rankings y porcentajes por grupo, no magnitudes"},
        "estadistica": {"bootstrap": f"{B_BOOT} remuestreos de sujetos, default_rng({SEMILLA_BOOT}), "
                                     "una sola matriz para todo (pareado)",
                        "umbral_mejor_peor": UMBRAL_DIF,
                        "prueba_pareada": "aleatorizacion exacta por signos (2^15), bilateral",
                        "multiplicidad": "Holm sobre las 3 comparaciones principales"},
        "preregistro": {
            "resultado_oficial": {a: "anidado" for a in ALGORITMOS},
            "referencia": {a: "fija" for a in ALGORITMOS},
            "secundario": "fija_paso8 (sensibilidad al submuestreo; descriptivo)",
            "metrica_principal": METRICA_PRINCIPAL,
            "comparacion_principal": "F1 macro por sujeto, oficial contra oficial: AdaBoost-RF, "
                                     "AdaBoost-LDA, RF-LDA. Diferencia detectable si p de Holm < 0.05",
            "varianza_oficial": "entre sujetos (la de semillas es secundaria)",
            "regla": "se reportan todos los resultados, incluidos los malos; nada se cambia despues "
                     "de verlos; no se quitan sujetos",
            "prohibido": ["normalizacion por sujeto", "seleccion de columnas con los 15 sujetos",
                          "quitar sujetos despues de ver resultados", "ajustes que vean al sujeto de prueba",
                          "ajuste del umbral"]},
        "control": {"esperado_adaboost_fija": CONTROL_ESPERADO,
                    "esperado_solo_tiempo_f1": CONTROL_TIEMPO_ESPERADO, "tolerancia": TOL_CONTROL},
        "versiones": versiones,
        "prueba": prueba, "sujetos_evaluados": [SUJETOS[k] for k in sujetos_idx],
        "semillas_evaluadas": list(semillas),
    }


def firma_de(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def preregistrar(salida, config, firma, md5_script, args, log):
    ruta = os.path.join(salida, "config_usada.json")
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            previa = json.load(f)
        if previa["firma"] != firma:
            difs = [k for k in config if previa["configuracion"].get(k) != config[k]]
            raise SystemExit(f"[ABORTO] {salida} tiene un pre-registro con OTRA configuración "
                             f"(distinto: {difs}). Si cambiaron las versiones de Kaggle, fija el entorno "
                             "original del notebook. No se mezclan resultados.")
        if previa["md5_script"] != md5_script:
            if not args.aceptar_cambio_script:
                raise SystemExit("[ABORTO] el script cambió después del pre-registro "
                                 f"({previa['md5_script']} -> {md5_script}). Usa el script original, "
                                 "o --aceptar-cambio-script (queda registrado en el REPORTE).")
            log(f"[AVISO] script cambiado tras el pre-registro: {previa['md5_script']} -> {md5_script}")
        log(f"Pre-registro existente verificado (firma {firma[:12]}, fecha {previa['fecha_preregistro']})")
        return previa
    reg = {"fecha_preregistro": datetime.datetime.now().isoformat(timespec="seconds"),
           "firma": firma, "md5_script": md5_script, "nombre_script": os.path.basename(__file__),
           "configuracion": config}
    with open(ruta + ".tmp", "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2, ensure_ascii=False, default=str)
    os.replace(ruta + ".tmp", ruta)
    log(f"PRE-REGISTRO escrito en {ruta} (firma {firma[:12]}) ANTES de entrenar cualquier modelo")
    return reg


def registrar_sesion(salida, md5_script, args, versiones):
    ruta = os.path.join(salida, "sesiones.json")
    ses = json.load(open(ruta, encoding="utf-8")) if os.path.exists(ruta) else []
    ses.append({"inicio": datetime.datetime.now().isoformat(timespec="seconds"),
                "md5_script": md5_script, "argumentos": vars(args), "versiones": versiones,
                "maquina": platform.node(), "cpu": os.cpu_count()})
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(ses, f, indent=2, ensure_ascii=False, default=str)
    return ses


# =================================================================================================
# 9. FASES
# =================================================================================================
def tareas_fija(salida, alg, config, folds, semillas):
    return [{"id": f"{alg}/{config}/{SUJETOS[k]}/s{s}", "fn": "fija",
             "kwargs": {"alg": alg, "config": config, "k": k, "s": s},
             "ruta": ruta_tarea(salida, 2 if not (alg == "adaboost" and config == "fija") else 0,
                                alg, config, k, s),
             "clave": f"{'0' if (alg == 'adaboost' and config == 'fija') else '2'}|{alg}|{config}"}
            for s in semillas for k in folds]


def ensamblar_fija(salida, alg, config, folds, semillas, firma, N):
    P1 = np.full((len(semillas), N), np.nan, dtype=np.float32)
    PRED = np.full((len(semillas), N), -1, dtype=np.int8)
    info = []
    for i, s in enumerate(semillas):
        for k in folds:
            d = cargar_checkpoint(ruta_tarea(salida, 0 if (alg == "adaboost" and config == "fija") else 2,
                                             alg, config, k, s), firma)
            P1[i, d["te"]] = d["p1"]
            PRED[i, d["te"]] = d["pred"]
            info.append({"alg": alg, "config": config, "k": k, "sujeto": SUJETOS[k], "semilla": s,
                         "huella_tr": d["huella_tr"], "huella_te": d["huella_te"],
                         "n_columnas_tras_poda": int(d["conservar"].sum()),
                         "segundos": d["segundos"], "cpu": d.get("cpu", "?")})
    return P1, PRED, info


def ensamblar_anidada(salida, alg, folds, semillas, firma, N):
    P1 = np.full((len(semillas), N), np.nan, dtype=np.float32)
    PRED = np.full((len(semillas), N), -1, dtype=np.int8)
    P1_C0 = np.full((len(semillas), N), np.nan, dtype=np.float32)
    info, hp, pt = [], [], []
    for k in folds:
        d = cargar_checkpoint(ruta_tarea(salida, 3, alg, "oficial", k), firma)
        for i, s in enumerate(semillas):
            j = d["semillas"].index(s)
            P1[i, d["te"]] = d["p1"][j]
            PRED[i, d["te"]] = d["pred"][j]
            P1_C0[i, d["te"]] = d["p1_c0"][j]
            info.append({"alg": alg, "config": "oficial", "k": k, "sujeto": SUJETOS[k], "semilla": s,
                         "huella_tr": d["huella_tr"][j], "huella_te": d["huella_te"],
                         "n_columnas_tras_poda": int(d["conservar"][j].sum()), "segundos": np.nan,
                         "cpu": d.get("cpu", "?")})
        p = d["params"]
        hp.append({"algoritmo": alg, "pliegue": k, "sujeto_externo": SUJETOS[k], "id_candidato": d["mejor"],
                   "eligio_fija": d["mejor"] == 0, "hiperparametros": json.dumps(p, default=str),
                   **{f"p_{a}": v for a, v in p.items()},
                   "f1_interno_elegido": d["puntajes"][d["mejor"]], "f1_interno_fija": d["puntajes"][0],
                   "segundos_seleccion": round(d["segundos_seleccion"], 1),
                   "segundos_tarea": round(d["segundos"], 1)})
        for c, (pc, sc) in enumerate(zip(CANDIDATOS[alg], d["puntajes"])):
            pt.append({"algoritmo": alg, "sujeto_externo": SUJETOS[k], "id_candidato": c,
                       "f1_interno": sc, "segundos": round(d["segundos_candidato"][c], 2),
                       "hiperparametros": json.dumps(pc, default=str)})
    return P1, PRED, P1_C0, info, pd.DataFrame(hp), pd.DataFrame(pt)


# =================================================================================================
# 10. AGREGACIÓN (fase 5)
# =================================================================================================
def evaluar_config(nombre_modelo, config, y, P1, PRED, grupos, sujetos):
    filas_sem, filas_suj = [], []
    for i in range(P1.shape[0]):
        filas_sem.append({"modelo": nombre_modelo, "config": config, "semilla": i,
                          **metr(y, P1[i], PRED[i])})
        for suj in sujetos:
            m = grupos == suj
            filas_suj.append({"modelo": nombre_modelo, "config": config, "sujeto": suj, "semilla": i,
                              **metr(y[m], P1[i, m], PRED[i, m])})
    return pd.DataFrame(filas_sem), pd.DataFrame(filas_suj)


def resumir(sem, suj, boot, rol):
    filas = []
    for (mod, cfg), gs in sem.groupby(["modelo", "config"], sort=False):
        gj = suj[(suj.modelo == mod) & (suj.config == cfg)]
        ps = gj.groupby("sujeto")[METRICAS].mean()
        intra = gj.groupby("sujeto")[METRICAS].std(ddof=1).mean()
        for m in METRICAS:
            x = ps[m].to_numpy(dtype=float)
            lo, hi = boot.ic(x)
            ss = gs[m].std(ddof=1) if len(gs) > 1 else np.nan
            sj = np.nanstd(x, ddof=1) if len(x) > 1 else np.nan
            filas.append({"modelo": mod, "config": cfg, "rol": rol(mod, cfg), "metrica": m,
                          "media_agrupada": gs[m].mean(), "std_entre_semillas": ss,
                          "var_entre_semillas": ss ** 2,
                          "media_sujetos": np.nanmean(x), "std_entre_sujetos": sj, "var_entre_sujetos": sj ** 2,
                          "min_sujetos": np.nanmin(x), "mediana_sujetos": np.nanmedian(x),
                          "max_sujetos": np.nanmax(x), "ic95_sujetos_inf": lo, "ic95_sujetos_sup": hi,
                          "std_intra_sujeto_entre_semillas_media": intra[m],
                          "n_semillas": len(gs), "n_sujetos": int(np.sum(~np.isnan(x)))})
    return pd.DataFrame(filas)


def comparar(suj, sem, a, b, cfg_a, cfg_b, boot, familia):
    """Diferencia pareada por sujeto (a - b) para cada métrica."""
    pa = suj[(suj.modelo == a) & (suj.config == cfg_a)].groupby("sujeto")[METRICAS].mean()
    pb = suj[(suj.modelo == b) & (suj.config == cfg_b)].groupby("sujeto")[METRICAS].mean()
    sa = sem[(sem.modelo == a) & (sem.config == cfg_a)].set_index("semilla")
    sb = sem[(sem.modelo == b) & (sem.config == cfg_b)].set_index("semilla")
    filas = []
    for m in METRICAS:
        d = (pa[m] - pb[m]).reindex(SUJETOS).dropna()
        lo, hi = boot.ic(d.to_numpy()) if len(d) == len(SUJETOS) else (np.nan, np.nan)
        comunes = sa.index.intersection(sb.index)
        ds = (sa.loc[comunes, m] - sb.loc[comunes, m]) if len(comunes) else pd.Series(dtype=float)
        filas.append({"familia": familia, "a": a, "config_a": cfg_a, "b": b, "config_b": cfg_b,
                      "metrica": m, "principal": familia == "principal" and m == METRICA_PRINCIPAL,
                      "dif_media_sujetos": d.mean(), "dif_mediana_sujetos": d.median(),
                      "ic95_inf": lo, "ic95_sup": hi, "p_signos_exacta": p_signos_exacta(d.to_numpy()),
                      "sujetos_mejor_a": int((d > UMBRAL_DIF).sum()),
                      "sujetos_peor_a": int((d < -UMBRAL_DIF).sum()),
                      "sujetos_empate": int((d.abs() <= UMBRAL_DIF).sum()),
                      "dif_agrupada_media": ds.mean() if len(ds) else np.nan,
                      "dif_agrupada_std_semillas": ds.std(ddof=1) if len(ds) > 1 else np.nan})
    return filas


def analizar_shap(alg, registros, boot):
    """Análisis SHAP de un algoritmo (equivale a shap_loso_2.agregar + shap_analisis_2)."""
    suj_lista = sorted({r["sujeto"] for r in registros}, key=SUJETOS.index)
    sem_lista = sorted({r["semilla"] for r in registros})
    p = len(COLUMNAS)
    IMP = np.full((len(suj_lista), len(sem_lista), p), np.nan)      # mean|SHAP| por sujeto y semilla
    for r in registros:
        IMP[suj_lista.index(r["sujeto"]), sem_lista.index(r["semilla"])] = np.abs(r["shap"]).mean(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = np.nanmean(IMP, axis=1)                                  # sujeto x columna
        STD_SEM = np.nanstd(IMP, axis=1, ddof=1) if len(sem_lista) > 1 else np.full_like(M, np.nan)
    grupos = np.array([grupo_de(c) for c in COLUMNAS])
    gl = list(GRUPOS.values())

    # ranking
    media = np.nanmean(M, axis=0)
    orden = (-media).argsort().argsort() + 1
    if len(suj_lista) > 1:
        medias_b = np.array([np.nanmean(M[i], axis=0) for i in boot.idx])
        rangos_b = (-medias_b).argsort(axis=1).argsort(axis=1) + 1
        ic_inf, ic_sup = np.nanpercentile(medias_b, 2.5, axis=0), np.nanpercentile(medias_b, 97.5, axis=0)
        rango_medio, prob_top5 = rangos_b.mean(axis=0), (rangos_b <= 5).mean(axis=0)
    else:
        ic_inf = ic_sup = rango_medio = prob_top5 = np.full(p, np.nan)
    imp = pd.DataFrame({"algoritmo": alg, "caracteristica": COLUMNAS, "grupo": grupos,
                        "mean_abs_shap": media, "rango": orden, "ic95_inf": ic_inf, "ic95_sup": ic_sup,
                        "rango_medio_bootstrap": rango_medio, "prob_top5": prob_top5,
                        "std_entre_sujetos": np.nanstd(M, axis=0, ddof=1) if len(suj_lista) > 1 else np.nan,
                        "std_entre_semillas": np.nanmean(STD_SEM, axis=0),
                        "pct_total": 100 * media / np.nansum(media),
                        "pliegues_semillas_conservada": (~np.isnan(IMP)).sum(axis=(0, 1))})
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # grupos
    def pct_grupos(Mx):
        g = np.array([np.nansum(Mx[:, grupos == gg], axis=1).mean() for gg in gl])
        return 100 * g / g.sum()
    pg = pct_grupos(M)
    if len(suj_lista) > 1:
        pgb = np.array([pct_grupos(M[i]) for i in boot.idx])
        gi, gs_ = np.percentile(pgb, 2.5, axis=0), np.percentile(pgb, 97.5, axis=0)
    else:
        pgb, gi, gs_ = None, np.full(3, np.nan), np.full(3, np.nan)
    gr = pd.DataFrame({"algoritmo": alg, "grupo": gl, "pct": pg, "ic95_inf": gi, "ic95_sup": gs_,
                       "n_columnas": [int((grupos == g).sum()) for g in gl]})

    # estabilidad entre semillas: ranking de cada semilla (media entre sujetos)
    est = {"algoritmo": alg, "n_sujetos": len(suj_lista), "n_semillas": len(sem_lista)}
    if len(sem_lista) > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            R = np.nanmean(IMP, axis=0)                              # semilla x columna
        rhos = [spearmanr(R[i], R[j], nan_policy="omit")[0]
                for i in range(len(sem_lista)) for j in range(i + 1, len(sem_lista))]
        top5 = [set(np.array(COLUMNAS)[np.argsort(-np.nan_to_num(R[i], nan=-1))[:5]])
                for i in range(len(sem_lista))]
        est.update({"spearman_medio_entre_semillas": float(np.mean(rhos)),
                    "spearman_min_entre_semillas": float(np.min(rhos)),
                    "top5_comun_a_todas_las_semillas": ";".join(sorted(set.intersection(*top5)))})
    est.update({"err_aditividad_max": max(r["err_aditividad"] for r in registros),
                "dif_determinismo_max": max(r["dif_determinismo"] for r in registros),
                "frac_p_saturada_media": float(np.nanmean([r["frac_p_saturada"] for r in registros]))
                if alg == "rf" else np.nan,
                "ventanas_explicadas_por_sujeto_semilla": float(np.mean([len(r["y"]) for r in registros]))})

    # dirección: Spearman valor crudo - SHAP dentro de cada sujeto (SHAP promediado entre semillas)
    filas_dir = []
    for su in suj_lista:
        rs = [r for r in registros if r["sujeto"] == su]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            V = np.nanmean(np.stack([r["shap"] for r in rs]), axis=0)
        Xc = rs[0]["X_crudo"]
        for j, c in enumerate(COLUMNAS):
            x, v = Xc[:, j].astype(float), V[:, j].astype(float)
            ok = ~np.isnan(v)
            rho = (np.nan if ok.sum() < 3 or np.std(x[ok]) < 1e-12 or np.std(v[ok]) < 1e-12
                   else spearmanr(x[ok], v[ok])[0])
            filas_dir.append({"sujeto": su, "caracteristica": c, "rho": rho})
    td = pd.DataFrame(filas_dir)
    dr = td.groupby("caracteristica")["rho"].agg(
        rho_mediana="median", n_sujetos=lambda a: int(a.notna().sum()),
        frac_sujetos_rho_positivo=lambda a: float((a.dropna() > 0).mean()) if a.notna().any() else np.nan
    ).reset_index()
    dr.insert(0, "algoritmo", alg)
    dr["grupo"] = dr.caracteristica.map(grupo_de)
    dr["lectura"] = np.where(dr.rho_mediana > 0.2, "valor alto -> mas estres",
                             np.where(dr.rho_mediana < -0.2, "valor alto -> menos estres",
                                      "sin direccion clara"))
    dr = dr.set_index("caracteristica").loc[imp.caracteristica].reset_index()

    # por sujeto y consistencia del perfil
    filas_ps = []
    for i, su in enumerate(suj_lista):
        for j, c in enumerate(COLUMNAS):
            filas_ps.append({"algoritmo": alg, "sujeto": su, "caracteristica": c, "grupo": grupo_de(c),
                             "mean_abs_shap": M[i, j], "std_entre_semillas": STD_SEM[i, j]})
    ps = pd.DataFrame(filas_ps)
    cons = pd.DataFrame()
    if len(suj_lista) > 2:
        ok = ~np.isnan(M).any(axis=0)
        C = pd.DataFrame(M[:, ok].T).corr(method="spearman").to_numpy()
        cons = pd.DataFrame([{"algoritmo": alg, "sujeto": su,
                              "spearman_medio_con_los_demas": (C[i].sum() - 1) / (len(suj_lista) - 1),
                              "n_columnas_comparadas": int(ok.sum())} for i, su in enumerate(suj_lista)]
                            ).sort_values("spearman_medio_con_los_demas")
    return {"imp": imp, "grupos": gr, "estabilidad": est, "direccion": dr, "por_sujeto": ps,
            "consistencia": cons, "M": M, "pgb": pgb, "suj": suj_lista}


# =================================================================================================
# 11. REPORTE
# =================================================================================================
def tabla_md(df, columnas=None, fmt=None):
    df = df if columnas is None else df[columnas]
    fmt = fmt or {}
    lineas = ["| " + " | ".join(str(c) for c in df.columns) + " |",
              "|" + "|".join("---" for _ in df.columns) + "|"]
    for _, r in df.iterrows():
        celdas = []
        for c in df.columns:
            v = r[c]
            if c in fmt and isinstance(v, (int, float, np.floating, np.integer)) and not pd.isna(v):
                celdas.append(fmt[c].format(v))
            elif isinstance(v, (float, np.floating)):
                celdas.append("" if pd.isna(v) else f"{v:.4f}")
            else:
                celdas.append(str(v))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas)


def escribir_figuras(dir_fig, suj, resumen, analisis_shap, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(dir_fig, exist_ok=True)
        # F1 por sujeto, modelos oficiales
        ps = (suj[(suj.config == "oficial") & suj.modelo.isin(ALGORITMOS)]
              .groupby(["modelo", "sujeto"])["f1_macro"].mean().unstack(0).reindex(SUJETOS))
        fig, ax = plt.subplots(figsize=(11, 4.2))
        x = np.arange(len(ps))
        for i, a in enumerate(ALGORITMOS):
            if a in ps:
                ax.bar(x + (i - 1) * 0.27, ps[a], 0.27, label=NOMBRE_ALG[a])
        ax.set_xticks(x)
        ax.set_xticklabels(ps.index, rotation=45)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("F1 macro (media de 5 semillas)")
        ax.set_title("F1 macro por sujeto, modelos oficiales (ajuste anidado), LOSO")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(dir_fig, "f1_por_sujeto_oficial.png"), dpi=150)
        plt.close(fig)
        # grupos SHAP
        if analisis_shap:
            fig, ax = plt.subplots(figsize=(7, 4))
            gl = list(GRUPOS.values())
            for i, a in enumerate([a for a in ALGORITMOS if a in analisis_shap]):
                g = analisis_shap[a]["grupos"].set_index("grupo").loc[gl]
                err = [g.pct - g.ic95_inf, g.ic95_sup - g.pct]
                ax.bar(np.arange(3) + (i - 1) * 0.27, g.pct, 0.27, yerr=err, capsize=3,
                       label=NOMBRE_ALG[a])
            ax.set_xticks(range(3))
            ax.set_xticklabels(gl)
            ax.set_ylabel("% de la importancia SHAP (IC 95 %)")
            ax.set_title("Aporte por grupo de señales (modelos oficiales)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(dir_fig, "shap_grupos_algoritmos.png"), dpi=150)
            plt.close(fig)
            for a, an in analisis_shap.items():
                top = an["imp"].head(15).iloc[::-1]
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.barh(top.caracteristica, top.mean_abs_shap,
                        xerr=[top.mean_abs_shap - top.ic95_inf, top.ic95_sup - top.mean_abs_shap])
                ax.set_xlabel("media de |SHAP| (log-odds; IC 95 % bootstrap de sujetos)")
                ax.set_title(f"{NOMBRE_ALG[a]} oficial: top 15")
                fig.tight_layout()
                fig.savefig(os.path.join(dir_fig, f"shap_top15_{a}.png"), dpi=150)
                plt.close(fig)
    except Exception:
        log(f"[AVISO] no se pudieron generar figuras:\n{traceback.format_exc()}")


def escribir_reporte(ruta, ctx):
    r = ctx["resumen"]
    L = []
    L.append("# REPORTE autogenerado — comparación definitiva AdaBoost / Random Forest / LDA (LOSO)\n")
    L.append(f"Generado: {datetime.datetime.now().isoformat(timespec='seconds')} · "
             f"Script: `{os.path.basename(__file__)}` (MD5 `{ctx['md5_script']}`) · "
             f"Tabla: `{NOMBRE_TABLA}` (MD5 `{MD5_TABLA}`)\n")
    L.append("Etiquetas: [RESULTADO] medido por este script; [DECISIÓN] fijado en el pre-registro; "
             "[LIMITACIÓN]; [PAPER] cifra de Schmidt et al. (2018).\n")
    if ctx["prueba"]:
        L.append("> **MODO PRUEBA: estas cifras NO son resultados.** Solo sirven para medir tiempos.\n")
    L.append("## 1. Pre-registro [DECISIÓN]\n")
    L.append(f"- Fecha del pre-registro: {ctx['preregistro']['fecha_preregistro']} · firma "
             f"`{ctx['preregistro']['firma'][:16]}`.")
    L.append("- Resultado **oficial** de cada algoritmo: ajuste anidado dentro de cada pliegue. "
             "**Referencia**: configuración fija. **Secundario**: fija con submuestreo 1/8.")
    L.append("- Comparación principal: **F1 macro por sujeto**, oficial contra oficial, en AdaBoost–RF, "
             "AdaBoost–LDA y RF–LDA; prueba exacta de signos con Holm; IC 95 % bootstrap de sujetos.")
    L.append("- Varianza oficial para comparar: **entre sujetos**. Se reportan todos los resultados.\n")
    if ctx.get("cambio_script"):
        L.append(f"> [AVISO] El script cambió después del pre-registro: {ctx['cambio_script']}\n")
    L.append("## 2. Controles\n")
    L.append(tabla_md(ctx["control"], ["control", "valor", "esperado", "estado", "detalle"]))
    L.append("")
    L.append("## 3. Resultados principales [RESULTADO]\n")
    L.append("Agrupada = métrica sobre todas las ventanas de prueba de una semilla, media de las semillas "
             "(± std entre semillas). Por sujeto = media de las 15 métricas por sujeto [IC 95 % bootstrap] "
             "y su std entre sujetos (varianza oficial).\n")
    for m in ["f1_macro", "balanced_accuracy", "mcc", "auc_roc", "auc_pr", "recall_estres",
              "precision_estres", "especificidad", "f1_estres", "accuracy"]:
        sub = r[(r.metrica == m)].copy()
        sub["agrupada"] = sub.apply(lambda x: f"{x.media_agrupada:.4f} ± {x.std_entre_semillas:.4f}"
                                    if not pd.isna(x.std_entre_semillas) else f"{x.media_agrupada:.4f}", axis=1)
        sub["por_sujeto"] = sub.apply(lambda x: f"{x.media_sujetos:.4f} [{x.ic95_sujetos_inf:.4f}, "
                                      f"{x.ic95_sujetos_sup:.4f}]", axis=1)
        sub["std_sujetos"] = sub.std_entre_sujetos.map(lambda v: f"{v:.4f}")
        sub["min–max"] = sub.apply(lambda x: f"{x.min_sujetos:.3f}–{x.max_sujetos:.3f}", axis=1)
        L.append(f"### {m}{' (MÉTRICA PRINCIPAL)' if m == METRICA_PRINCIPAL else ''}\n")
        L.append(tabla_md(sub, ["modelo", "config", "rol", "agrupada", "por_sujeto", "std_sujetos",
                                "min–max"]))
        L.append("")
    c = ctx["comparaciones"]
    if len(c):
        L.append("## 4. Comparación principal pre-registrada (F1 macro por sujeto, oficial) [RESULTADO]\n")
        pc = c[c.principal].copy()
        pc["dif [IC 95 %]"] = pc.apply(lambda x: f"{x.dif_media_sujetos:+.4f} [{x.ic95_inf:+.4f}, "
                                       f"{x.ic95_sup:+.4f}]", axis=1)
        pc["mejor/peor/empate (a)"] = pc.apply(lambda x: f"{x.sujetos_mejor_a}/{x.sujetos_peor_a}/"
                                               f"{x.sujetos_empate}", axis=1)
        L.append(tabla_md(pc, ["a", "b", "dif [IC 95 %]", "p_signos_exacta", "p_holm",
                               "detectable_holm_0.05", "mejor/peor/empate (a)"]))
        L.append(f"\nUmbral mejor/peor: |dif| > {UMBRAL_DIF}. Las demás métricas y familias "
                 "(fija, fija_paso8, efecto del ajuste, frente a solo tiempo) están en "
                 "`comparaciones_pareadas.csv` y son descriptivas.\n")
        L.append("## 5. Efecto del ajuste anidado (oficial − fija, F1 macro por sujeto) [RESULTADO]\n")
        ea = c[(c.familia == "efecto_ajuste") & (c.metrica == METRICA_PRINCIPAL)].copy()
        ea["dif [IC 95 %]"] = ea.apply(lambda x: f"{x.dif_media_sujetos:+.4f} [{x.ic95_inf:+.4f}, "
                                       f"{x.ic95_sup:+.4f}]", axis=1)
        L.append(tabla_md(ea, ["a", "dif [IC 95 %]", "p_signos_exacta", "sujetos_mejor_a",
                               "sujetos_peor_a"]))
        L.append("")
        L.append("## 6. Comparación con la configuración fija y con paso 8 (descriptivo)\n")
        for fam in ("fija", "fija_paso8"):
            sub = c[(c.familia == fam) & (c.metrica == METRICA_PRINCIPAL)].copy()
            if len(sub):
                sub["dif [IC 95 %]"] = sub.apply(lambda x: f"{x.dif_media_sujetos:+.4f} [{x.ic95_inf:+.4f}, "
                                                 f"{x.ic95_sup:+.4f}]", axis=1)
                L.append(f"**{fam}**\n")
                L.append(tabla_md(sub, ["a", "b", "dif [IC 95 %]", "p_signos_exacta", "sujetos_mejor_a",
                                        "sujetos_peor_a"]))
                L.append("")
    L.append("## 7. Líneas base [RESULTADO]\n")
    lb = r[(r.rol == "LINEA_BASE") & r.metrica.isin(["f1_macro", "accuracy", "auc_roc"])].pivot_table(
        index="modelo", columns="metrica", values="media_agrupada").reset_index()
    L.append(tabla_md(lb))
    L.append("\nNinguno de los modelos recibe el tiempo. El control de solo tiempo mide cuánto se puede "
             "acertar por el calendario del protocolo; se presenta junto a los modelos.\n")
    hp = ctx["hiperparametros"]
    if len(hp):
        L.append("## 8. Hiperparámetros elegidos por el ajuste anidado [RESULTADO]\n")
        for a in ALGORITMOS:
            sub = hp[hp.algoritmo == a]
            if not len(sub):
                continue
            vc = sub.hiperparametros.value_counts().reset_index()
            vc.columns = ["hiperparametros", "pliegues"]
            L.append(f"**{NOMBRE_ALG[a]}** — eligió la fija en {int(sub.eligio_fija.sum())}/{len(sub)} "
                     f"pliegues; F1 interno medio elegido {sub.f1_interno_elegido.mean():.4f} frente a "
                     f"{sub.f1_interno_fija.mean():.4f} de la fija.\n")
            L.append(tabla_md(vc))
            L.append("")
    if ctx["f1_sujeto"] is not None:
        L.append("## 9. F1 macro por sujeto (media de las semillas) [RESULTADO]\n")
        L.append(tabla_md(ctx["f1_sujeto"].reset_index()))
        L.append("")
    if ctx["shap"]:
        L.append("## 10. SHAP de los modelos oficiales [RESULTADO]\n")
        L.append("Salida explicada: log-odds de P(estrés) en los tres. Las escalas difieren entre modelos: "
                 "entre algoritmos solo se comparan rankings y porcentajes por grupo.\n")
        g = pd.concat([an["grupos"] for an in ctx["shap"].values()])
        g["pct [IC 95 %]"] = g.apply(lambda x: f"{x.pct:.2f} [{x.ic95_inf:.2f}, {x.ic95_sup:.2f}]", axis=1)
        L.append(tabla_md(g, ["algoritmo", "grupo", "n_columnas", "pct [IC 95 %]"]))
        L.append("")
        L.append(tabla_md(pd.DataFrame([an["estabilidad"] for an in ctx["shap"].values()])))
        L.append("")
        if len(ctx["shap_comp"]):
            L.append(tabla_md(ctx["shap_comp"]))
            L.append("")
        for a, an in ctx["shap"].items():
            L.append(f"**{NOMBRE_ALG[a]}: top 10**\n")
            L.append(tabla_md(an["imp"].head(10), ["rango", "caracteristica", "grupo", "mean_abs_shap",
                                                   "ic95_inf", "ic95_sup", "prob_top5", "pct_total"]))
            L.append("")
    if len(ctx["wesad"]):
        L.append("## 11. Referencia de WESAD (orientativa) [PAPER]\n")
        L.append(tabla_md(ctx["wesad"]))
        L.append("\nEl paper usa ECG+EDA+EMG+RESP+TEMP ('chest physio'), otras ventanas y otro "
                 "preprocesado. Una diferencia del tamaño de la variación entre semillas no permite "
                 "afirmar que se supera al paper.\n")
    L.append("## 12. Limitaciones declaradas [LIMITACIÓN]\n")
    for t in [
        "15 sujetos: los IC son amplios y pocos sujetos (S2, S15, S10, S13) dominan la variación.",
        "Las 5 semillas son 5 desfases fijos del submuestreo con random_state 42–46, no semillas "
        "aleatorias independientes.",
        "Ventanas solapadas al 99.6 %: el tamaño efectivo de muestra es mucho menor que 121 852.",
        "El bootstrap percentil con 15 sujetos tiende a quedarse corto en cobertura; por eso la decisión "
        "principal usa la prueba exacta de signos con Holm.",
        "Ajuste anidado: 20 candidatos por algoritmo (AdaBoost 4.2 % de 480, RF 2.3 % de 864; LDA "
        "exhaustivo); validación interna con 1 desfase y 1/8 de las ventanas (ruidosa).",
        "Espacio de RF: min_samples_leaf reescalado a {1, 2, 5, 10, 20, 50} por el submuestreo 1/80 "
        "(el de Santiago era para todas las ventanas).",
        "SHAP con masker independiente: con columnas correlacionadas cada modelo reparte la importancia "
        "de forma distinta; los porcentajes por grupo son más robustos que el ranking fino.",
        "SHAP del RF: muchas ventanas tienen P(estrés) cruda de 0 o 1 (ver control.csv); su log-odds "
        "suavizado queda acotado, lo que puede comprimir las magnitudes del RF (no afecta la comparación "
        "de rankings y porcentajes).",
        "Con las mismas librerías, máquinas distintas dan diferencias de redondeo que cambian algún árbol "
        "(medido al preparar este script: F1 0.9166 frente a 0.9153 del doc 21 con el mismo código); "
        "por eso el control usa tolerancia 0.003 y se registra la CPU de cada tarea.",
        "Las 7 columnas de pecho se eligieron en etapas previas con los 15 sujetos (sesgo optimista leve).",
        "Normalización global solamente (la normalización por sujeto offline está prohibida).",
    ]:
        L.append(f"- {t}")
    L.append("")
    L.append("## 13. Tiempos y entorno\n")
    L.append(tabla_md(ctx["tiempos"]))
    L.append("")
    L.append("```\n" + json.dumps(ctx["versiones"], indent=2) + "\n```\n")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# =================================================================================================
# 12. PROGRAMA PRINCIPAL
# =================================================================================================
def main():
    ap = argparse.ArgumentParser(description="Protocolo común AdaBoost / RF / LDA (LOSO, WESAD)")
    ap.add_argument("--tabla", required=True)
    ap.add_argument("--salida", default="resultados_definitivos")
    ap.add_argument("--procesos", type=int, default=4)
    ap.add_argument("--fases", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5], choices=range(6))
    ap.add_argument("--prueba", action="store_true", help="1 sujeto y 1 semilla por fase; NO es resultado")
    ap.add_argument("--sujeto-prueba", default="S2", choices=SUJETOS)
    ap.add_argument("--limite-horas", type=float, default=11.0,
                    help="no se lanzan tareas nuevas pasado este tiempo (Kaggle corta a las 12 h)")
    ap.add_argument("--reanudar-desde", default=None,
                    help="carpeta de salida de una sesión anterior (p. ej. en /kaggle/input/...)")
    ap.add_argument("--aceptar-cambio-script", action="store_true")
    args = ap.parse_args()
    if args.procesos < 1:
        ap.error("--procesos debe ser >= 1")

    reloj = Reloj(args.limite_horas)
    salida = os.path.abspath(args.salida.rstrip("/\\") + ("_PRUEBA" if args.prueba else ""))
    os.makedirs(salida, exist_ok=True)
    log = Registro(os.path.join(salida, "log.txt"))
    if args.reanudar_desde:                      # primero, para conservar el log de la sesión anterior
        copiar_previo(os.path.abspath(args.reanudar_desde), salida, lambda *a: print(*a, flush=True))
    log("=" * 96)
    log(f"Inicio de sesión | salida {salida} | procesos {args.procesos} | fases {args.fases} | "
        f"prueba {args.prueba} | límite {args.limite_horas} h"
        + (f" | reanudada desde {args.reanudar_desde}" if args.reanudar_desde else ""))

    # ---------------- Fase 0a: verificación de la tabla ----------------
    t_fase = {}
    t0 = time.time()
    md5 = md5_archivo(args.tabla)
    if md5 != MD5_TABLA:
        log(f"[ABORTO] MD5 de la tabla {md5} != {MD5_TABLA}")
        sys.exit(1)
    log(f"MD5 de la tabla OK ({md5})")
    D = cargar_datos(args.tabla)
    verif = verificar_datos(D)
    for nombre, valor, esperado, ok in verif:
        log(f"  verificación {nombre}: {'OK' if ok else 'FALLA'} ({valor})")
    if not all(v[3] for v in verif):
        log("[ABORTO] la tabla no supera la verificación")
        sys.exit(1)
    N, y = len(D["y"]), D["y"]
    log(f"CPU de esta sesión: {cpu_modelo()}")

    versiones = obtener_versiones()
    difs_v = {k: (versiones.get(k), v) for k, v in VERSIONES_REFERENCIA.items()
              if not str(versiones.get(k, "")).startswith(v)}
    if difs_v:
        log(f"[AVISO] versiones distintas al entorno de referencia (actual, referencia): {difs_v}. "
            "El control de la fase 0 dirá si cambian los resultados.")
    if versiones["shap"] == "NO INSTALADO" and 4 in args.fases:
        log("[ABORTO] shap no está instalado y la fase 4 lo necesita (pip install shap==0.52.0)")
        sys.exit(1)

    folds = [SUJETOS.index(args.sujeto_prueba)] if args.prueba else list(range(len(SUJETOS)))
    semillas = [0] if args.prueba else list(range(N_SEM))
    config = construir_config(versiones, args.prueba, folds, semillas)
    firma = firma_de(config)
    md5_script = md5_archivo(os.path.abspath(__file__))
    prereg = preregistrar(salida, config, firma, md5_script, args, log)
    cambio_script = (f"{prereg['md5_script']} -> {md5_script}" if prereg["md5_script"] != md5_script
                     else None)
    registrar_sesion(salida, md5_script, args, versiones)
    pd.DataFrame([{"algoritmo": a, "id_candidato": i, "es_fija": i == 0,
                   "hiperparametros": json.dumps(c, default=str), **{f"p_{k}": v for k, v in c.items()}}
                  for a in ALGORITMOS for i, c in enumerate(CANDIDATOS[a])]).to_csv(
        os.path.join(salida, "candidatos.csv"), index=False)

    # huellas esperadas de los índices (todas las ramas deben usar exactamente estas filas)
    manifiesto = []
    for paso, nombre in ((PASO_TRAIN, "paso80"), (PASO_SENS, "paso8")):
        for s in range(N_SEM):
            for k in range(len(SUJETOS)):
                tr_s = indices_train(D, k, s, paso)
                manifiesto.append({"submuestreo": nombre, "k": k, "sujeto": SUJETOS[k], "semilla": s,
                                   "desfase": desfase(s, paso), "n_train": len(tr_s),
                                   "n_prueba": len(D["pliegues"][k][1]), "huella_tr": huella(tr_s),
                                   "huella_te": huella(D["pliegues"][k][1])})
    manifiesto = pd.DataFrame(manifiesto)
    manifiesto.to_csv(os.path.join(salida, "huellas_pliegues.csv"), index=False)
    t_fase["0a_verificacion"] = time.time() - t0

    ctx_mp = mp.get_context("spawn")
    pool = ProcessPoolExecutor(max_workers=args.procesos, mp_context=ctx_mp,
                               initializer=_iniciar_trabajador, initargs=(os.path.abspath(args.tabla),))
    completo = True
    ruta_control = os.path.join(salida, "fase0_control.json")
    try:
        # ---------------- Fase 0b: control de reproducibilidad (AdaBoost fijo) ----------------
        if 0 in args.fases:
            t0 = time.time()
            completo = ejecutar_tareas(pool, tareas_fija(salida, "adaboost", "fija", folds, semillas),
                                       args.procesos, reloj, log, firma, "fase 0 · control AdaBoost fijo")
            if completo:
                P1, PRED, _ = ensamblar_fija(salida, "adaboost", "fija", folds, semillas, firma, N)
                if args.prueba:
                    log("[PRUEBA] el control no es evaluable con 1 sujeto y 1 semilla")
                    estado = {"ok": None, "prueba": True}
                else:
                    sem = pd.DataFrame([metr(y, P1[i], PRED[i]) for i in range(len(semillas))])
                    obtenido = {m: float(sem[m].mean()) for m in CONTROL_ESPERADO}
                    difs = {m: obtenido[m] - CONTROL_ESPERADO[m] for m in CONTROL_ESPERADO}
                    ok = all(abs(v) <= TOL_CONTROL for v in difs.values())
                    estado = {"ok": ok, "obtenido": obtenido, "esperado": CONTROL_ESPERADO,
                              "diferencias": difs, "versiones": versiones}
                    for m in CONTROL_ESPERADO:
                        log(f"  [CONTROL] {m:<14} obtenido {obtenido[m]:.4f} | esperado "
                            f"{CONTROL_ESPERADO[m]:.4f} | dif {difs[m]:+.4f}")
                    if not ok:
                        with open(ruta_control, "w") as f:
                            json.dump(estado, f, indent=2)
                        log("[ABORTO] [CONTROL] NO reproduce el doc 21. No se corren las fases pesadas. "
                            f"Versiones: {versiones}. Revisar entorno y tabla.")
                        pool.shutdown(cancel_futures=True)
                        comprimir(salida, log)
                        sys.exit(2)
                    log("  [CONTROL] OK: AdaBoost fijo reproduce el doc 21 (tolerancia 0.003)")
                with open(ruta_control, "w") as f:
                    json.dump(estado, f, indent=2)
            t_fase["0b_control"] = time.time() - t0

        def control_superado():
            if not os.path.exists(ruta_control):
                return False
            e = json.load(open(ruta_control))
            return bool(e.get("ok")) or (args.prueba and e.get("prueba"))

        pesadas = [f for f in args.fases if f in (1, 2, 3, 4)]
        if completo and pesadas and not control_superado():
            log("[ABORTO] el control de la fase 0 no está superado: corre primero la fase 0")
            completo = False
            pesadas = []

        # ---------------- Fase 1: líneas base ----------------
        if completo and 1 in pesadas:
            t0 = time.time()
            completo = ejecutar_tareas(pool, [{"id": "lineas_base", "fn": "lineas_base", "kwargs": {},
                                               "ruta": ruta_tarea(salida, 1, "lineas_base", "todas"),
                                               "clave": "1|base|base"}],
                                       args.procesos, reloj, log, firma, "fase 1 · líneas base")
            t_fase["1_lineas_base"] = time.time() - t0

        # ---------------- Fase 2: configuraciones fijas y sensibilidad ----------------
        if completo and 2 in pesadas:
            t0 = time.time()
            tareas = (tareas_fija(salida, "rf", "fija", folds, semillas)
                      + tareas_fija(salida, "lda", "fija", folds, semillas)
                      + tareas_fija(salida, "adaboost", "fija_paso8", folds, semillas)
                      + tareas_fija(salida, "rf", "fija_paso8", folds, semillas)
                      + tareas_fija(salida, "lda", "fija_paso8", folds, semillas))
            completo = ejecutar_tareas(pool, tareas, args.procesos, reloj, log, firma,
                                       "fase 2 · configuraciones fijas")
            t_fase["2_fijas"] = time.time() - t0

        # ---------------- Fase 3: ajuste anidado ----------------
        if completo and 3 in pesadas:
            t0 = time.time()
            tareas = [{"id": f"{alg}/anidado/{SUJETOS[k]}", "fn": "anidada",
                       "kwargs": {"alg": alg, "k": k, "semillas": semillas},
                       "ruta": ruta_tarea(salida, 3, alg, "oficial", k), "clave": f"3|{alg}|oficial"}
                      for alg in ALGORITMOS for k in folds]
            completo = ejecutar_tareas(pool, tareas, args.procesos, reloj, log, firma,
                                       "fase 3 · ajuste anidado")
            t_fase["3_anidado"] = time.time() - t0

        # ---------------- Fase 4: SHAP de los modelos oficiales ----------------
        if completo and 4 in pesadas:
            t0 = time.time()
            tareas = []
            for alg in ALGORITMOS:
                for k in folds:
                    d3 = cargar_checkpoint(ruta_tarea(salida, 3, alg, "oficial", k), firma)
                    for s in semillas:
                        j = d3["semillas"].index(s)
                        tareas.append({"id": f"{alg}/shap/{SUJETOS[k]}/s{s}", "fn": "shap",
                                       "kwargs": {"alg": alg, "k": k, "s": s, "params": d3["params"],
                                                  "p1_esperado": d3["p1"][j][::PASO_SHAP]},
                                       "ruta": ruta_tarea(salida, 4, alg, "oficial", k, s),
                                       "clave": f"4|{alg}|shap"})
            completo = ejecutar_tareas(pool, tareas, args.procesos, reloj, log, firma,
                                       "fase 4 · SHAP")
            t_fase["4_shap"] = time.time() - t0
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    # ---------------- Fase 5: agregación y reporte ----------------
    if completo and 5 in args.fases:
        t0 = time.time()
        agregar_todo(salida, D, folds, semillas, firma, manifiesto, prereg, md5_script, cambio_script,
                     versiones, args, t_fase, log)
        t_fase["5_agregacion"] = time.time() - t0

    pd.DataFrame([{"sesion_inicio": datetime.datetime.fromtimestamp(reloj.inicio).isoformat(timespec="seconds"),
                   "fase": f, "segundos": round(s, 1)} for f, s in t_fase.items()]).to_csv(
        os.path.join(salida, "tiempos_fases.csv"), mode="a", index=False,
        header=not os.path.exists(os.path.join(salida, "tiempos_fases.csv")))
    for f, s in t_fase.items():
        log(f"Tiempo {f}: {s / 60:.1f} min")
    comprimir(salida, log)
    if not completo:
        log("[INCOMPLETO] Faltan tareas. En la siguiente sesión repite el MISMO comando agregando "
            "--reanudar-desde <carpeta de esta salida dentro de /kaggle/input>.")
        sys.exit(3)
    log("Sesión terminada.")


def estimar_tiempos(salida, firma, procesos, limite_horas, log):
    """Con las tareas del modo prueba, estima la duración de la corrida completa."""
    n_completo = {"0|adaboost|fija": 75, "2|rf|fija": 75, "2|lda|fija": 75, "2|adaboost|fija_paso8": 75,
                  "2|rf|fija_paso8": 75, "2|lda|fija_paso8": 75, "1|base|base": 1,
                  "3|adaboost|oficial": 15, "3|rf|oficial": 15, "3|lda|oficial": 15,
                  "4|adaboost|shap": 75, "4|rf|shap": 75, "4|lda|shap": 75}
    filas = []
    for raiz, _, archivos in os.walk(os.path.join(salida, "tareas")):
        for a in archivos:
            if not a.endswith(".joblib"):
                continue
            d = joblib.load(os.path.join(raiz, a))
            partes = os.path.relpath(raiz, os.path.join(salida, "tareas")).split(os.sep)
            fase, alg, var = partes[0].replace("fase", ""), partes[1], partes[2]
            clave = (f"{fase}|{alg}|{'shap' if fase == '4' else var}" if alg != "lineas_base"
                     else "1|base|base")
            seg = d["segundos"]
            if fase == "3":
                # en prueba se evalúa 1 semilla; en la corrida completa, 5 (la selección no cambia)
                sel = d["segundos_seleccion"]
                seg = sel + (seg - sel) * N_SEM / len(d["semillas"])
            filas.append({"clave": clave, "segundos": seg})
    t = pd.DataFrame(filas).groupby("clave")["segundos"].mean().reset_index()
    t["tareas_corrida_completa"] = t.clave.map(n_completo)
    t["cpu_horas_estimadas"] = t.segundos * t.tareas_corrida_completa / 3600
    t["fase"] = t.clave.str.split("|").str[0]
    total = t.cpu_horas_estimadas.sum()
    por_fase = t.groupby("fase").cpu_horas_estimadas.sum() / procesos * 1.15
    reloj_h = float(por_fase.sum())
    sesiones = math.ceil(reloj_h / limite_horas)
    t.to_csv(os.path.join(salida, "estimacion_tiempo.csv"), index=False)
    log(f"ESTIMACIÓN: {total:.1f} h de CPU -> ~{reloj_h:.1f} h de reloj con {procesos} procesos "
        f"(+15 % de margen) -> ~{sesiones} sesión(es) de {limite_horas} h")
    for f, h in por_fase.items():
        log(f"   fase {f}: ~{h:.2f} h de reloj")
    return t, reloj_h, sesiones


def agregar_todo(salida, D, folds, semillas, firma, manifiesto, prereg, md5_script, cambio_script,
                 versiones, args, t_fase, log):
    warnings.filterwarnings("ignore", category=RuntimeWarning)      # medias de cortes vacíos (NaN)
    y, grupos, N = D["y"], D["grupos"], len(D["y"])
    sujetos = [SUJETOS[k] for k in folds]
    mask = np.isin(grupos, sujetos)
    boot = Bootstrap(len(sujetos))
    controles = []

    def ctrl(nombre, valor, esperado, ok, detalle=""):
        controles.append({"control": nombre, "valor": valor, "esperado": esperado,
                          "estado": "OK" if ok is True else ("FALLA" if ok is False else "NO EVALUABLE"),
                          "detalle": detalle})

    ctrl("md5_tabla", MD5_TABLA, MD5_TABLA, True)
    for nombre, valor, esperado, ok in verificar_datos(D):
        ctrl(f"tabla_{nombre}", valor, esperado, ok)
    e0 = json.load(open(os.path.join(salida, "fase0_control.json")))
    if e0.get("prueba"):
        ctrl("reproduccion_doc21_adaboost_fija", "-", str(CONTROL_ESPERADO), None, "modo prueba")
    else:
        ctrl("reproduccion_doc21_adaboost_fija",
             json.dumps({k: round(v, 4) for k, v in e0["obtenido"].items()}),
             json.dumps(CONTROL_ESPERADO), e0["ok"], f"tolerancia {TOL_CONTROL}")

    # ---------- ensamblar todos los resultados ----------
    res, info = {}, []
    for alg in ALGORITMOS:
        for cfg in ("fija", "fija_paso8"):
            P1, PRED, inf = ensamblar_fija(salida, alg, cfg, folds, semillas, firma, N)
            res[(alg, cfg)] = (P1, PRED)
            info += inf
        P1, PRED, P1_C0, inf, hp_a, pt_a = ensamblar_anidada(salida, alg, folds, semillas, firma, N)
        res[(alg, "oficial")] = (P1, PRED)
        info += inf
        dif_c0 = float(np.nanmax(np.abs(P1_C0[:, mask].astype(np.float64) -
                                        res[(alg, "fija")][0][:, mask].astype(np.float64))))
        ctrl(f"determinismo_{alg}_candidato0_anidado_vs_fija", f"{dif_c0:.2e}", "0", dif_c0 == 0.0,
             "el candidato 0 reentrenado en la fase 3 debe dar exactamente las mismas probabilidades")
        if alg == "adaboost":
            hp, pt = hp_a, pt_a
        else:
            hp, pt = pd.concat([hp, hp_a]), pd.concat([pt, pt_a])
    hp.to_csv(os.path.join(salida, "hiperparametros_elegidos.csv"), index=False)
    pt.to_csv(os.path.join(salida, "puntajes_internos.csv"), index=False)

    lb = cargar_checkpoint(ruta_tarea(salida, 1, "lineas_base", "todas"), firma)["variantes"]
    for nombre, v in lb.items():
        res[(nombre, "linea_base")] = (v["p1"], v["pred"])

    # cobertura y coherencia (detalle por configuración en el log)
    falt_tot, incoh_tot = 0, 0
    for (mod, cfg), (P1, PRED) in res.items():
        falt = int(np.isnan(P1[:, mask]).sum()) + int((PRED[:, mask] < 0).sum())
        falt_tot += falt
        if falt:
            log(f"[CONTROL FALLA] {mod}/{cfg}: {falt} ventanas de prueba sin predicción")
        if mod in ALGORITMOS:
            incoh = int(np.sum((P1[:, mask] > 0.5).astype(np.int8) != PRED[:, mask]))
            incoh_tot += incoh
            if incoh:
                log(f"[AVISO] {mod}/{cfg}: {incoh} ventanas con predicción distinta de (p > 0.5)")
    ctrl("cobertura_ventanas_prueba", falt_tot, 0, falt_tot == 0,
         f"ventanas sin predicción, sumadas en {len(res)} configuraciones (cada ventana se predice "
         "exactamente una vez por semilla)")
    ctrl("coherencia_prediccion_vs_p", incoh_tot, 0, incoh_tot == 0,
         "predicción = (p > 0.5) en los 9 modelos: las probabilidades guardadas bastan para reanalizar")

    # huellas: mismas filas en todas las ramas
    inf = pd.DataFrame(info)
    inf.to_csv(os.path.join(salida, "huellas_por_tarea.csv"), index=False)
    man = manifiesto.set_index(["submuestreo", "k", "semilla"])
    malas = 0
    for _, r in inf.iterrows():
        sub = "paso8" if r.config == "fija_paso8" else "paso80"
        esp = man.loc[(sub, r.k, r.semilla)]
        malas += int(esp.huella_tr != r.huella_tr or esp.huella_te != r.huella_te)
    cpus = sorted(inf["cpu"].astype(str).unique())
    ctrl("cpu_unica_en_todas_las_tareas", " | ".join(cpus), "un solo modelo de CPU", len(cpus) == 1,
         "si hubo sesiones en CPU distintas, la igualdad exacta entre ramas puede romperse por redondeo "
         "(efecto medido ~0.001 de F1); los resultados siguen siendo válidos, pero se declara")
    ctrl("huellas_iguales_en_todas_las_ramas", f"{len(inf) - malas}/{len(inf)}", f"{len(inf)}/{len(inf)}",
         malas == 0, "mismas filas de entrenamiento y prueba por pliegue y semilla en los 3 algoritmos")

    # ---------- métricas ----------
    def rol(mod, cfg):
        return ROL_CONFIG.get(cfg, "LINEA_BASE") if mod in ALGORITMOS else "LINEA_BASE"
    sems, sujs = [], []
    for (mod, cfg), (P1, PRED) in res.items():
        a, b = evaluar_config(mod, cfg, y[mask], P1[:, mask], PRED[:, mask], grupos[mask], sujetos)
        sems.append(a)
        sujs.append(b)
    sem, suj = pd.concat(sems, ignore_index=True), pd.concat(sujs, ignore_index=True)
    resumen = resumir(sem, suj, boot, rol)
    resumen.to_csv(os.path.join(salida, "resumen_metricas.csv"), index=False)
    sem.to_csv(os.path.join(salida, "metricas_por_semilla.csv"), index=False)
    suj.to_csv(os.path.join(salida, "metricas_por_sujeto_semilla.csv"), index=False)
    ps = suj.groupby(["modelo", "config", "sujeto"])[METRICAS].agg(["mean", "std"])
    ps.columns = [f"{m}_{e if e == 'mean' else 'std_semillas'}".replace("_mean", "") for m, e in ps.columns]
    ps.reset_index().to_csv(os.path.join(salida, "metricas_por_sujeto.csv"), index=False)
    resumen[["modelo", "config", "rol", "metrica", "var_entre_sujetos", "std_entre_sujetos",
             "var_entre_semillas", "std_entre_semillas", "std_intra_sujeto_entre_semillas_media"]].assign(
        varianza_oficial="entre_sujetos").to_csv(os.path.join(salida, "varianzas.csv"), index=False)
    resumen[resumen.rol == "LINEA_BASE"].to_csv(os.path.join(salida, "lineas_base.csv"), index=False)
    n_const = int(suj[suj.modelo.isin(ALGORITMOS)].pred_constante.sum())
    ctrl("sujeto_semilla_con_prediccion_constante", n_const, "informativo", None,
         "en esos casos MCC = 0 por definición de scikit-learn")

    for nombre, esperado in CONTROL_TIEMPO_ESPERADO.items():
        v = float(sem[(sem.modelo == f"tiempo_{nombre}_prof3")].f1_macro.mean())
        ok = None if args.prueba else abs(v - esperado) <= TOL_CONTROL
        ctrl(f"reproduccion_solo_tiempo_{nombre}_prof3_f1", f"{v:.4f}", f"{esperado:.4f}", ok,
             "control_tiempo.py (doc 19); es una línea base, no un modelo")

    # matrices de confusión
    filas_cm = []
    for (mod, cfg), g in sem.groupby(["modelo", "config"], sort=False):
        cm = g[["tn", "fp", "fn", "tp"]].mean()
        for real, pred_, v in (("No_estres", "No_estres", cm.tn), ("No_estres", "Estres", cm.fp),
                               ("Estres", "No_estres", cm.fn), ("Estres", "Estres", cm.tp)):
            tot = cm.tn + cm.fp if real == "No_estres" else cm.fn + cm.tp
            filas_cm.append({"modelo": mod, "config": cfg, "real": real, "predicho": pred_,
                             "conteo_medio": v, "pct_fila": 100 * v / tot})
    pd.DataFrame(filas_cm).to_csv(os.path.join(salida, "matrices_confusion.csv"), index=False)

    # ---------- comparaciones pareadas ----------
    comp = []
    for fam, cfg in (("principal", "oficial"), ("fija", "fija"), ("fija_paso8", "fija_paso8")):
        for a, b in PARES:
            comp += comparar(suj, sem, a, b, cfg, cfg, boot, fam)
    for a in ALGORITMOS:
        comp += comparar(suj, sem, a, a, "oficial", "fija", boot, "efecto_ajuste")
        comp += comparar(suj, sem, a, a, "fija_paso8", "fija", boot, "efecto_paso8")
        comp += comparar(suj, sem, a, "tiempo_t_segundos_prof3", "oficial", "linea_base", boot,
                         "frente_solo_tiempo")
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    pri = comp.principal
    if pri.any() and comp.loc[pri, "p_signos_exacta"].notna().all():
        comp.loc[pri, "p_holm"] = holm(comp.loc[pri, "p_signos_exacta"].to_numpy())
    comp["detectable_holm_0.05"] = np.where(pri & comp.p_holm.notna(), comp.p_holm < 0.05, None)
    comp.to_csv(os.path.join(salida, "comparaciones_pareadas.csv"), index=False)

    # ---------- predicciones por ventana (para reanalizar sin volver a correr) ----------
    base_df = D["df"].loc[mask, ["sujeto", "t_inicio", "etiqueta"]].reset_index(drop=True)
    base_df["y_estres"] = y[mask]
    pm = {f"p_{a}_{c}_s{s}": res[(a, c)][0][i, mask] for a in ALGORITMOS for c in CONFIGS
          for i, s in enumerate(semillas)}
    pd.concat([base_df, pd.DataFrame(pm)], axis=1).to_csv(
        os.path.join(salida, "predicciones_modelos.csv.gz"), index=False, compression="gzip",
        float_format="%.7g")
    pb = {}
    for (mod, cfg), (P1, PRED) in res.items():
        if cfg == "linea_base":
            for i in range(P1.shape[0]):
                pb[f"p_{mod}_r{i}"] = P1[i, mask]
                pb[f"pred_{mod}_r{i}"] = PRED[i, mask]
    pd.concat([base_df, pd.DataFrame(pb)], axis=1).to_csv(
        os.path.join(salida, "predicciones_lineas_base.csv.gz"), index=False, compression="gzip",
        float_format="%.7g")

    # ---------- SHAP ----------
    analisis = {}
    for alg in ALGORITMOS:
        regs = []
        for k in folds:
            for s in semillas:
                ruta = ruta_tarea(salida, 4, alg, "oficial", k, s)
                if os.path.exists(ruta):
                    d = cargar_checkpoint(ruta, firma)
                    d.update({"sujeto": SUJETOS[k], "semilla": s})
                    regs.append(d)
        if len(regs) != len(folds) * len(semillas):
            log(f"[AVISO] SHAP {alg}: {len(regs)} de {len(folds) * len(semillas)} tareas; se omite")
            continue
        an = analizar_shap(alg, regs, boot)
        analisis[alg] = an
        an["imp"].to_csv(os.path.join(salida, f"shap_importancia_{alg}.csv"), index=False)
        an["grupos"].to_csv(os.path.join(salida, f"shap_grupos_{alg}.csv"), index=False)
        an["direccion"].to_csv(os.path.join(salida, f"shap_direccion_{alg}.csv"), index=False)
        an["por_sujeto"].to_csv(os.path.join(salida, f"shap_por_sujeto_{alg}.csv"), index=False)
        if len(an["consistencia"]):
            an["consistencia"].to_csv(os.path.join(salida, f"shap_consistencia_{alg}.csv"), index=False)
        e = an["estabilidad"]
        ctrl(f"shap_aditividad_{alg}", f"{e['err_aditividad_max']:.2e}", "~0 (< 1e-2)",
             e["err_aditividad_max"] < 1e-2, "base + suma(SHAP) = salida explicada")
        ctrl(f"shap_determinismo_{alg}", f"{e['dif_determinismo_max']:.2e}", "0",
             e["dif_determinismo_max"] == 0.0, "el modelo reentrenado para SHAP = el de la fase 3")
        if alg == "rf":
            ctrl("shap_rf_fraccion_p_0_o_1", f"{e['frac_p_saturada_media']:.3f}", "informativo", None,
                 "ventanas explicadas con P(estrés) cruda exactamente 0 o 1; el suavizado "
                 "(p·300+0.5)/301 acota su log-odds en ±6.4 sin crear zonas planas")
    shap_comp = []
    if len(analisis) > 1 and len(sujetos) > 1:
        for a, b in PARES:
            if a in analisis and b in analisis:
                Ma, Mb = analisis[a]["M"], analisis[b]["M"]
                rho = spearmanr(np.nanmean(Ma, 0), np.nanmean(Mb, 0), nan_policy="omit")[0]
                rb = [spearmanr(np.nanmean(Ma[i], 0), np.nanmean(Mb[i], 0), nan_policy="omit")[0]
                      for i in boot.idx]
                fila = {"a": a, "b": b, "spearman_rankings": rho,
                        "ic95_inf": np.nanpercentile(rb, 2.5), "ic95_sup": np.nanpercentile(rb, 97.5)}
                dif = analisis[a]["pgb"] - analisis[b]["pgb"]
                ga, gb = analisis[a]["grupos"].pct.to_numpy(), analisis[b]["grupos"].pct.to_numpy()
                for i, g in enumerate(GRUPOS.values()):
                    fila[f"dif_pct_{g}"] = ga[i] - gb[i]
                    fila[f"dif_pct_{g}_ic95"] = (f"[{np.percentile(dif[:, i], 2.5):+.2f}, "
                                                 f"{np.percentile(dif[:, i], 97.5):+.2f}]")
                shap_comp.append(fila)
    shap_comp = pd.DataFrame(shap_comp)
    est = pd.DataFrame([an["estabilidad"] for an in analisis.values()])
    if len(analisis):
        est.to_csv(os.path.join(salida, "shap_estabilidad.csv"), index=False)
        shap_comp.to_csv(os.path.join(salida, "shap_comparacion_algoritmos.csv"), index=False)

    # ---------- control final y versión ----------
    ctrl("script_igual_al_preregistro", md5_script, prereg["md5_script"], cambio_script is None,
         cambio_script or "")
    difs_v = {k: versiones.get(k) for k, v in VERSIONES_REFERENCIA.items()
              if not str(versiones.get(k, "")).startswith(v)}
    ctrl("versiones_vs_referencia", json.dumps(difs_v) if difs_v else "iguales", "iguales",
         True if not difs_v else None, "solo advertencia; el control de reproducción es el que decide")
    control = pd.DataFrame(controles)
    control.to_csv(os.path.join(salida, "control.csv"), index=False)
    for _, c in control.iterrows():
        if c.estado == "FALLA":
            log(f"[CONTROL FALLA] {c.control}: {c.valor} (esperado {c.esperado}) {c.detalle}")

    # ---------- WESAD ----------
    wes = []
    for a in ALGORITMOS:
        for cfg in ("oficial", "fija"):
            f1 = float(sem[(sem.modelo == a) & (sem.config == cfg)].f1_macro.mean()) * 100
            acc = float(sem[(sem.modelo == a) & (sem.config == cfg)].accuracy.mean()) * 100
            pf, pa = REFERENCIA_WESAD[a]
            wes.append({"algoritmo": a, "config": cfg, "f1_nuestro": round(f1, 2), "acc_nuestra": round(acc, 2),
                        "f1_paper_mismo_alg": pf, "acc_paper_mismo_alg": pa,
                        "dif_f1_mismo_alg_pts": round(f1 - pf, 2), "dif_acc_mismo_alg_pts": round(acc - pa, 2),
                        "dif_f1_mejor_paper_pts": round(f1 - MEJOR_WESAD[1], 2),
                        "dif_acc_mejor_paper_pts": round(acc - MEJOR_WESAD[2], 2)})
    wes = pd.DataFrame(wes)
    wes.to_csv(os.path.join(salida, "comparacion_wesad.csv"), index=False)

    # ---------- figuras, estimación (prueba) y reporte ----------
    escribir_figuras(os.path.join(salida, "figuras"), suj, resumen, analisis, log)
    tiempos = pd.DataFrame([{"fase": f, "minutos_esta_sesion": round(s / 60, 1)} for f, s in t_fase.items()])
    if args.prueba:
        est_t, reloj_h, ses = estimar_tiempos(salida, firma, args.procesos, args.limite_horas, log)
        tiempos = est_t
    f1s = (suj[suj.modelo.isin(ALGORITMOS)].groupby(["sujeto", "modelo", "config"]).f1_macro.mean()
           .unstack([1, 2]).reindex(sujetos))
    f1s.columns = [f"{a}_{c}" for a, c in f1s.columns]
    escribir_reporte(os.path.join(salida, "REPORTE.md"), {
        "resumen": resumen[resumen.metrica.isin(METRICAS)], "control": control, "comparaciones": comp,
        "hiperparametros": hp, "f1_sujeto": f1s, "shap": analisis, "shap_comp": shap_comp, "wesad": wes,
        "tiempos": tiempos, "versiones": versiones, "preregistro": prereg, "md5_script": md5_script,
        "prueba": args.prueba, "cambio_script": cambio_script})
    log("Fase 5 lista: REPORTE.md, CSV y figuras escritos")
    pri = comp[comp.principal]
    for _, r in pri.iterrows():
        log(f"  [PRINCIPAL] F1 {r.a} − {r.b}: {r.dif_media_sujetos:+.4f} [{r.ic95_inf:+.4f}, "
            f"{r.ic95_sup:+.4f}] p_exacta {r.p_signos_exacta:.4f} p_Holm {r.p_holm:.4f}")


if __name__ == "__main__":
    main()
