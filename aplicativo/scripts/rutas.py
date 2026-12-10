"""Rutas de las fuentes oficiales (solo lectura) y de los datos generados.

Las fuentes viven fuera de esta carpeta y nunca se modifican. Todo lo que
generan los scripts se escribe dentro de `aplicativo/data`.
"""
from pathlib import Path

# Carpeta del aplicativo y raíz del repositorio
APP = Path(__file__).resolve().parents[1]
RAIZ = APP.parent

# --- Fuentes oficiales (docs/FUENTES_DE_CIFRAS.md §1) ---
RESULTADOS = RAIZ / "pipeline" / "evaluacion" / "resultados_definitivos"
TABLA_31 = RAIZ / "pipeline" / "tabla_comun" / "EDA_ECG_RESP_pecho_fusion_sin_scl.csv"
MD5_TABLA_31 = "b1c67baa45c6100e64c536f697ae42cc"
WESAD = RAIZ / "datos" / "WESAD"

# --- Datos generados para la app ---
DATA = APP / "data"
SENALES = DATA / "senales"

MODELOS = ["adaboost", "rf", "lda"]

# Corte de decisión oficial (resultados_definitivos/config_usada.json):
# "estres si P(estres) > 0.5 (argmax de predict_proba, empate -> no estres)".
# Es estrictamente mayor: Random Forest tiene 487 probabilidades exactamente
# iguales a 0.5 (votos empatados) que la corrida oficial cuenta como no estrés.
UMBRAL = 0.5


def decide_estres(p):
    """Decisión de una repetición: estrés si la probabilidad supera 0.5."""
    return p > UMBRAL
N_REPETICIONES = 5
SUJETOS = [f"S{n}" for n in range(2, 18) if n != 12]  # 15 participantes

# Las 31 características oficiales por señal (docs/FUENTES_DE_CIFRAS.md §2)
CARACTERISTICAS_31 = {
    "ECG": [
        "ecg_mean_hr_bpm", "ecg_std_hr_bpm", "ecg_mean_rr_ms", "ecg_sdnn_ms",
        "ecg_rmssd_ms", "ecg_nn50", "ecg_pnn50", "ecg_LF", "ecg_HF", "ecg_LF_HF",
    ],
    "EDA": [
        "chest_scr_mean", "chest_scr_std", "chest_scr_min", "chest_scr_peak_count",
        "chest_scr_peak_mean_amp", "chest_eda_spectral_power_low",
    ],
    "RESP": [
        "resp_tasa_media", "resp_tasa_std", "resp_n_ciclos",
        "resp_inhalacion_media", "resp_inhalacion_std",
        "resp_exhalacion_media", "resp_exhalacion_std",
        "resp_IE_media", "resp_IE_std",
        "resp_duracion_ciclo_media", "resp_duracion_ciclo_std",
        "resp_stretch_media", "resp_stretch_std",
        "resp_volumen_rel_media", "resp_volumen_rel_std",
    ],
}
