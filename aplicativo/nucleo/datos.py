"""Carga de datos del aplicativo (solo lee data/) y cálculos del simulador.

Las funciones de cálculo (`contadores_acumulados`, `eje_comprimido`, `simulacion`) no
dependen de Streamlit: las usa también tests/verificar_cifras.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parents[1]
DATA = APP / "data"
SENALES = DATA / "senales"

MD5_TABLA_31 = "b1c67baa45c6100e64c536f697ae42cc"
MODELOS = ["adaboost", "rf", "lda"]  # orden de los archivos oficiales; la app muestra estilo.ORDEN_MODELOS
N_REPETICIONES = 5
UMBRAL = 0.5
DURACION_VENTANA = 60.0
FS_ECG = 100
FS_LENTA = 10
SUJETOS = [f"S{n}" for n in range(2, 18) if n != 12]

SCRIPT_DATOS = r".venv\Scripts\python.exe scripts\preparar_datos.py"
SCRIPT_SENALES = r".venv\Scripts\python.exe scripts\preparar_senales.py"
SCRIPT_FRAGMENTOS = r".venv\Scripts\python.exe scripts\preparar_fragmentos.py"

ARCHIVOS = {
    "predicciones.parquet": SCRIPT_DATOS,
    "resumen_metricas.parquet": SCRIPT_DATOS,
    "matrices_confusion.parquet": SCRIPT_DATOS,
    "metricas_por_sujeto.parquet": SCRIPT_DATOS,
    "comparaciones_pareadas.parquet": SCRIPT_DATOS,
    "shap_importancia.parquet": SCRIPT_DATOS,
    "shap_grupos.parquet": SCRIPT_DATOS,
    "comparacion_wesad.parquet": SCRIPT_DATOS,
    "control_datos.json": SCRIPT_DATOS,
    "senales/tramos.parquet": SCRIPT_SENALES,
    "fragmentos.parquet": SCRIPT_FRAGMENTOS,
    "fragmentos.json": SCRIPT_FRAGMENTOS,
}


# ---------------------------------------------------------------------------
# Verificación
# ---------------------------------------------------------------------------
def problemas_de_datos() -> list[str]:
    """Lista de problemas (archivo faltante y script que lo genera)."""
    problemas = []
    for nombre, script in ARCHIVOS.items():
        if not (DATA / nombre).exists():
            problemas.append(f"Falta `data/{nombre}`. Ejecute: `{script}`")
    for s in SUJETOS:
        if not (SENALES / f"{s}.parquet").exists():
            problemas.append(f"Falta `data/senales/{s}.parquet`. Ejecute: `{SCRIPT_SENALES}`")
            break
    control = DATA / "control_datos.json"
    if control.exists():
        md5 = json.loads(control.read_text(encoding="utf-8")).get("tabla_31", {}).get("md5")
        if md5 != MD5_TABLA_31:
            problemas.append("Los datos no provienen de la tabla oficial de 31 características "
                             f"(MD5 distinto). Ejecute: `{SCRIPT_DATOS}`")
    return problemas


@st.cache_data(show_spinner=False)
def _problemas_cacheados() -> list[str]:
    return problemas_de_datos()


def verificar_o_detener() -> None:
    """Si falta algún archivo, lo dice en la app y detiene la página."""
    problemas = _problemas_cacheados()
    if problemas:
        st.error("Faltan datos para mostrar esta página.\n\n" + "\n\n".join(f"- {p}" for p in problemas),
                 icon=":material/database:")
        st.stop()


# ---------------------------------------------------------------------------
# Carga cacheada
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def tabla(nombre: str) -> pd.DataFrame:
    """Lee un Parquet de data/ (resultados oficiales ya filtrados)."""
    return pd.read_parquet(DATA / nombre)


@st.cache_data(show_spinner=False)
def predicciones() -> pd.DataFrame:
    return pd.read_parquet(DATA / "predicciones.parquet")


@st.cache_data(show_spinner=False, max_entries=20)
def predicciones_sujeto(sujeto: str) -> pd.DataFrame:
    p = predicciones()
    return p[p["sujeto"] == sujeto].sort_values("t_inicio").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def tramos() -> pd.DataFrame:
    return pd.read_parquet(SENALES / "tramos.parquet")


@st.cache_data(show_spinner=False, max_entries=6)
def senal(sujeto: str) -> dict[str, np.ndarray]:
    """Señales filtradas para visualización: ECG a 100 Hz; EDA y RESP a 10 Hz.

    Devuelve tiempos en segundos desde el inicio del registro.
    """
    df = pd.read_parquet(SENALES / f"{sujeto}.parquet")
    ecg = df["ecg"].to_numpy(np.float32)
    lentas = df.iloc[:: FS_ECG // FS_LENTA]
    return {
        "t_ecg": np.arange(len(ecg), dtype=np.float64) / FS_ECG,
        "ecg": ecg,
        "t_lenta": np.arange(len(lentas), dtype=np.float64) / FS_LENTA,
        "eda": lentas["eda"].to_numpy(np.float32),
        "resp": lentas["resp"].to_numpy(np.float32),
        "duracion": len(ecg) / FS_ECG,
    }


@st.cache_data(show_spinner=False)
def fragmentos() -> tuple[pd.DataFrame, dict]:
    """Fragmento original (700 Hz) y procesado de cada señal, con su origen
    (participante, tramo y condición). Ver scripts/preparar_fragmentos.py."""
    return (pd.read_parquet(DATA / "fragmentos.parquet"),
            json.loads((DATA / "fragmentos.json").read_text(encoding="utf-8")))


def variables_resp_principales(importancia: pd.DataFrame, n: int = 8) -> list[str]:
    """Las n variables de RESP con mayor contribución: media, entre los tres
    modelos, del porcentaje de la importancia total (valores de Shapley)."""
    resp = importancia[importancia["grupo"] == "RESP"]
    media = resp.groupby("caracteristica")["pct_total"].mean().sort_values(ascending=False)
    return media.head(n).index.tolist()


@st.cache_data(show_spinner=False)
def info_senales() -> dict:
    return json.loads((SENALES / "info.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Cálculos del simulador (sin Streamlit)
# ---------------------------------------------------------------------------
def decide_estres(p: np.ndarray) -> np.ndarray:
    """Decisión de una repetición. Corte oficial: estrés si P > 0.5; el empate
    en 0.5 cuenta como no estrés (resultados_definitivos/config_usada.json)."""
    return p > UMBRAL


def _probabilidades(pred: pd.DataFrame, modelo: str) -> np.ndarray:
    return pred[[f"p_{modelo}_oficial_s{i}" for i in range(N_REPETICIONES)]].to_numpy(np.float64)


def contadores_acumulados(pred: pd.DataFrame, modelo: str) -> pd.DataFrame:
    """Contadores en vivo del simulador, acumulados ventana a ventana.

    Regla obligatoria: cada contador es la media, entre las 5 repeticiones, del
    conteo de decisiones de cada repetición (no se umbraliza la probabilidad
    media). Como la media de sumas acumuladas es la suma acumulada de las
    medias, basta con acumular la fracción de repeticiones que decide estrés.

    Devuelve, por ventana (ordenadas por su centro t_inicio + 30 s):
    centro, vp (estrés detectado), fp (falsas alarmas), fn (estrés no detectado),
    n_estres y n_no_estres (ventanas transcurridas de cada clase).
    """
    pred = pred.sort_values(["sujeto", "t_inicio"]) if pred["sujeto"].nunique() > 1 \
        else pred.sort_values("t_inicio")
    y = pred["y_estres"].to_numpy() == 1
    frac_estres = decide_estres(_probabilidades(pred, modelo)).mean(axis=1)
    return pd.DataFrame({
        "centro": pred["t_inicio"].to_numpy() + DURACION_VENTANA / 2,
        "vp": np.cumsum(np.where(y, frac_estres, 0.0)),
        "fp": np.cumsum(np.where(~y, frac_estres, 0.0)),
        "fn": np.cumsum(np.where(y, 1.0 - frac_estres, 0.0)),
        "n_estres": np.cumsum(y),
        "n_no_estres": np.cumsum(~y),
    })


def contadores_hasta(acum: pd.DataFrame, t: float) -> dict[str, float]:
    """Contadores acumulados hasta el instante t (segundos)."""
    k = int(np.searchsorted(acum["centro"].to_numpy(), t, side="right")) - 1
    if k < 0:
        return {"vp": 0.0, "fp": 0.0, "fn": 0.0, "n_estres": 0, "n_no_estres": 0}
    fila = acum.iloc[k]
    return {c: float(fila[c]) for c in ("vp", "fp", "fn", "n_estres", "n_no_estres")}


def eje_comprimido(pred: pd.DataFrame, tramos_sujeto: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
    """Eje de "minutos analizados" de un participante.

    Solo se recorren las tres condiciones con predicciones (reposo, estrés y
    diversión), pegadas una tras otra en el orden en que ocurrieron. Cada
    segmento se ubica por su centro dentro de su condición.

    Devuelve x en segundos analizados (uno por fila de `pred`, en su mismo
    orden) y los tramos en ese eje: etiqueta, x0 y x1 (segundos).
    """
    tr = tramos_sujeto.sort_values("inicio_s")
    centro = pred["t_inicio"].to_numpy() + DURACION_VENTANA / 2
    x = np.full(len(centro), np.nan)
    bloques, desplazamiento = [], 0.0
    for _, f in tr.iterrows():
        dentro = (centro >= f["inicio_s"]) & (centro < f["fin_s"])
        x[dentro] = desplazamiento + centro[dentro] - f["inicio_s"]
        duracion = float(f["fin_s"] - f["inicio_s"])
        bloques.append({"etiqueta": int(f["etiqueta"]), "x0": desplazamiento, "x1": desplazamiento + duracion})
        desplazamiento += duracion
    if np.isnan(x).any():
        raise ValueError("Hay segmentos cuyo centro no cae en ninguna condición del protocolo")
    return x, bloques


def simulacion(pred: pd.DataFrame, tramos_sujeto: pd.DataFrame, modelos: list[str],
               cada: int = 4) -> dict:
    """Datos que recibe el componente del simulador (una sola vez por participante).

    - Curva: media, mínima y máxima de las 5 repeticiones, una de cada `cada`
      segmentos (1 s) y siempre el último.
    - Contadores acumulados en esos mismos puntos, con la regla oficial
      (`contadores_acumulados`: media de los conteos de las 5 repeticiones),
      recorridos en el orden del eje comprimido.
    - `final`: contadores exactos al terminar la sesión.
    """
    x, bloques = eje_comprimido(pred, tramos_sujeto)
    orden = np.argsort(x, kind="stable")
    pred, x = pred.iloc[orden].reset_index(drop=True), x[orden]
    n = len(x)
    puntos = np.unique(np.r_[np.arange(0, n, cada), n - 1])
    y = pred["y_estres"].to_numpy() == 1
    salida = {
        "x": np.round(x[puntos] / 60, 4).tolist(),
        "bloques": [{**b, "x0": round(b["x0"] / 60, 4), "x1": round(b["x1"] / 60, 4)} for b in bloques],
        "total": round(bloques[-1]["x1"] / 60, 4),
        "n_estres": np.cumsum(y)[puntos].tolist(),
        "n_no_estres": np.cumsum(~y)[puntos].tolist(),
        "modelos": {},
    }
    for m in modelos:
        p = _probabilidades(pred, m)
        acum = contadores_acumulados(pred.assign(t_inicio=x), m)  # orden del eje comprimido
        salida["modelos"][m] = {
            "media": np.round(p.mean(axis=1)[puntos], 4).tolist(),
            "minima": np.round(p.min(axis=1)[puntos], 4).tolist(),
            "maxima": np.round(p.max(axis=1)[puntos], 4).tolist(),
            **{c: np.round(acum[c].to_numpy()[puntos], 2).tolist() for c in ("vp", "fp", "fn")},
            "final": contadores_hasta(acum, float("inf")),
        }
    return salida


@st.cache_data(show_spinner=False, max_entries=40)
def simulacion_sujeto(sujeto: str, modelos: tuple[str, ...]) -> dict:
    tr = tramos()
    return simulacion(predicciones_sujeto(sujeto), tr[tr["sujeto"] == sujeto], list(modelos))


# ---------------------------------------------------------------------------
# Señales: diezmado mín/máx para la vista general
# ---------------------------------------------------------------------------
def min_max(t: np.ndarray, x: np.ndarray, puntos: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    """Reduce una señal a unos `puntos` conservando picos (mínimo y máximo por bloque)."""
    n = len(x)
    bloques = max(1, puntos // 2)
    if n <= puntos:
        return t, x
    tam = int(np.ceil(n / bloques))
    m = (n // tam) * tam
    xb = x[:m].reshape(-1, tam)
    tb = t[:m].reshape(-1, tam)
    i_min, i_max = xb.argmin(axis=1), xb.argmax(axis=1)
    filas = np.arange(xb.shape[0])
    primero = np.minimum(i_min, i_max)
    segundo = np.maximum(i_min, i_max)
    tt = np.column_stack([tb[filas, primero], tb[filas, segundo]]).ravel()
    xx = np.column_stack([xb[filas, primero], xb[filas, segundo]]).ravel()
    return tt, xx
