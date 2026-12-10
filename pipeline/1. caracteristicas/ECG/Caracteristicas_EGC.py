import glob
import pickle
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, freqz, resample_poly

path_s2 = glob.glob("/kaggle/input/**/S2/S2.pkl", recursive=True)

if not path_s2:
    print(
        "❌ No se encontró S2.pkl. Asegúrate de haber agregado el dataset de WESAD a tu Notebook."
    )
else:
    file_path = path_s2[0]
    print(f"Cargando datos desde: {file_path}")

    with open(file_path, "rb") as f:
        wesad_s2 = pickle.load(f, encoding="latin1")

    ecg_700hz = wesad_s2["signal"]["chest"]["ECG"].flatten()
    labels_700hz = wesad_s2["label"]
    fs_orig = 700

    print(f"✓ Sujeto cargado: {wesad_s2['subject']}")
    print(
        f"✓ Total muestras ECG a 700 Hz: {len(ecg_700hz)} (~{len(ecg_700hz)/fs_orig/60:.2f} minutos)"
    )

    # Ubicar en qué segundo empieza cada fase (baseline, estrés, amusement, etc.)
cambios = np.where(np.diff(labels_700hz) != 0)[0]
for idx in cambios:
    t_seg = idx / fs_orig
    print(f"Segundo {t_seg:.1f}s -> cambia a label {labels_700hz[idx+1]}")

def pan_tompkins_ecg(ecg_signal, fs_in=700, fs_out=200):
    
    if np.abs(np.min(ecg_signal)) > np.abs(np.max(ecg_signal)):
        ecg_signal = -ecg_signal

    from fractions import Fraction
    
    # a. Re-muestreo a 200 Hz
    frac = Fraction(fs_out, fs_in).limit_denominator()
    ecg_200hz = resample_poly(ecg_signal, up=frac.numerator, down=frac.denominator)
    N = len(ecg_200hz)

    # b. Filtro Paso-Bajo (~11 Hz)
    low_pass = np.zeros(N)
    for i in range(12, N):
        low_pass[i] = (
            2 * low_pass[i - 1]
            - low_pass[i - 2]
            + ecg_200hz[i]
            - 2 * ecg_200hz[i - 6]
            + ecg_200hz[i - 12]
        )
        low_pass[i] /= 36.0
    low_pass = np.roll(low_pass, -12)

    # c. Filtro Paso-Alto (~5 Hz)
    moving_avg = np.zeros(N)
    high_pass = np.zeros(N)
    for i in range(32, N):
        moving_avg[i] = moving_avg[i - 1] + low_pass[i] - low_pass[i - 32]
        high_pass[i] = low_pass[i - 16] - moving_avg[i] / 32.0
    high_pass = np.roll(high_pass, -32)

    # d. Derivador
    deriv = np.zeros(N)
    for i in range(4, N):
        deriv[i] = (
            1.0
            / 8.0
            * (
                2 * high_pass[i]
                + high_pass[i - 1]
                - high_pass[i - 3]
                - 2 * high_pass[i - 4]
            )
        )
    deriv = np.roll(deriv, -4)

    # e. Elevación al cuadrado
    squared = deriv**2

    # f. Integración (30 muestras = 150 ms)
    window_len = 30
    integrated = np.zeros(N)
    for i in range(window_len, N):
        integrated[i] = np.sum(squared[i - window_len : i + 1]) / window_len
    integrated = np.roll(integrated, -window_len)

    # g. Compensación de retardo (39 muestras)
    adjusted_integrated = np.roll(integrated, 39)

    # h. Umbralización Adaptativa (Pan-Tompkins) + Período Refractario (300 ms)
    init_samples = int(2.0 * fs_out)
    init_peaks, _ = find_peaks(
        adjusted_integrated[:init_samples], distance=int(0.2 * fs_out)
    )

    if len(init_peaks) > 0:
        SPKI = np.max(adjusted_integrated[init_peaks])
        NPKI = np.mean(adjusted_integrated[init_peaks]) * 0.3
    else:
        SPKI = np.max(adjusted_integrated[:init_samples])
        NPKI = np.median(adjusted_integrated[:init_samples])

    TH1 = NPKI + 0.25 * (SPKI - NPKI)
    refractory_samples = int(0.30 * fs_out)

    # Umbral adaptativo: recorremos cada máximo local y actualizamos SPKI/NPKI/TH1
    all_local_peaks, _ = find_peaks(adjusted_integrated, distance=refractory_samples)

    candidate_indices = []
    last_peak_idx = -refractory_samples

    for p in all_local_peaks:
        if p < init_samples:
            continue

        amp = adjusted_integrated[p]

        if (p - last_peak_idx) < refractory_samples:
            continue

        if amp >= TH1:
            SPKI = 0.125 * amp + 0.875 * SPKI
            candidate_indices.append(p)
            last_peak_idx = p
        else:
            NPKI = 0.125 * amp + 0.875 * NPKI

        TH1 = NPKI + 0.25 * (SPKI - NPKI)

    candidate_indices = np.array(candidate_indices)

    # i. Refinamiento exacto de la onda R en la señal ECG filtrada (magnitud, no solo positivo)
    refined_r_peaks = []
    win_ref = 30
    for p in candidate_indices:
        if p > win_ref and (p + win_ref) < len(high_pass):
            segment = high_pass[p - win_ref : p + win_ref + 1]
            real_p = p - win_ref + np.argmax(np.abs(segment))
            refined_r_peaks.append(real_p)

    # Depuración de picos duplicados cercanos
    refined_r_peaks = np.array(sorted(list(set(refined_r_peaks))))
    if len(refined_r_peaks) > 1:
        clean_peaks = [refined_r_peaks[0]]
        for p in refined_r_peaks[1:]:
            if (p - clean_peaks[-1]) >= refractory_samples:
                clean_peaks.append(p)
        refined_r_peaks = np.array(clean_peaks)

    return ecg_200hz, high_pass, adjusted_integrated, refined_r_peaks

# ==============================================================================
# FASE 1: FUNCIÓN MODULAR INTEGRADORA DE PREPROCESAMIENTO ECG
# ==============================================================================
import pickle
import numpy as np

def procesar_sujeto_ecg(
    file_path, fs_in=700, fs_out=200, min_bpm=30, max_bpm=220
):
    """Carga un sujeto de WESAD, corrige la polaridad de la señal ECG, aplica Pan-Tompkins,

    compensa el retardo de filtros y filtra intervalos R-R fuera de rangos fisiológicos.

    Parámetros:
    -----------
    file_path : str -> Ruta absoluta al archivo .pkl del sujeto (ej. '/kaggle/input/.../S2/S2.pkl')
    fs_in     : int -> Frecuencia de muestreo original del RespiBAN (700 Hz)
    fs_out    : int -> Frecuencia de re-muestreo para Pan-Tompkins (200 Hz)
    min_bpm   : int -> Límite inferior fisiológico (30 BPM)
    max_bpm   : int -> Límite superior fisiológico (220 BPM)

    Retorna:
    --------
    dict con las señales procesadas, picos R filtrados e intervalos R-R válidos.
    """
    # 1. Carga del archivo .pkl
    with open(file_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    subject_id = data["subject"]
    ecg_raw = data["signal"]["chest"]["ECG"].flatten()
    labels_700hz = data["label"]

    # 2. Corrección Automática de Polaridad
    # Si la amplitud negativa es más pronunciada que la positiva, la onda R está invertida.
    is_inverted = np.abs(np.min(ecg_raw)) > np.abs(np.max(ecg_raw))
    if is_inverted:
        ecg_corrected = -ecg_raw
    else:
        ecg_corrected = ecg_raw

    # 3. Aplicación del Algoritmo Pan-Tompkins
    ecg_200hz, high_pass, integrated, r_peaks_raw = pan_tompkins_ecg(
        ecg_corrected, fs_in=fs_in, fs_out=fs_out
    )

    # 4. Re-muestreo del Vector de Etiquetas a 200 Hz para sincronización
    # Se toma 1 muestra de etiquetas cada 3.5 muestras (700/200 = 3.5)
    factor_submuestreo = fs_in / fs_out
    indices_200hz = (
        np.arange(len(ecg_200hz)) * factor_submuestreo
    ).astype(int)
    # Limitar para evitar desbordamiento de índice
    indices_200hz = np.clip(indices_200hz, 0, len(labels_700hz) - 1)
    labels_200hz = labels_700hz[indices_200hz]

    # 5. Filtrado Fisiológico de Intervalos R-R y Picos R
    # Convertir diferencias de muestras a milisegundos a 200 Hz (1 muestra = 5 ms)
    rr_ms = np.diff(r_peaks_raw) * (1000.0 / fs_out)

    # Definir límites en milisegundos según BPM fisiológicos
    min_rr_ms = 60000.0 / max_bpm  # ~272.7 ms (220 BPM)
    max_rr_ms = 60000.0 / min_bpm  # 2000.0 ms (30 BPM)

    # Máscara de validez para los intervalos RR
    valid_rr_mask = (rr_ms >= min_rr_ms) & (rr_ms <= max_rr_ms)

    # Mantener picos R correspondientes a intervalos válidos
    valid_r_peaks = [r_peaks_raw[0]]
    valid_rr_intervals = []

    for i, is_valid in enumerate(valid_rr_mask):
        if is_valid:
            valid_r_peaks.append(r_peaks_raw[i + 1])
            valid_rr_intervals.append(rr_ms[i])

    valid_r_peaks = np.array(valid_r_peaks)
    valid_rr_intervals = np.array(valid_rr_intervals)

    # 6. Salida estructurada
    return {
        "subject": subject_id,
        "ecg_200hz": ecg_200hz,
        "high_pass": high_pass,
        "integrated": integrated,
        "labels_200hz": labels_200hz,
        "r_peaks": valid_r_peaks,
        "rr_intervals_ms": valid_rr_intervals,
        "is_inverted": is_inverted,
    }

# PRUEBA DE LA FASE 1 SOBRE S2
res_s2 = procesar_sujeto_ecg(file_path)

print(f"✓ Sujeto procesado: {res_s2['subject']}")
print(f"✓ ¿Señal invertida originalmente?: {res_s2['is_inverted']}")
print(
    f"✓ Total muestras a 200 Hz: {len(res_s2['ecg_200hz'])} (~{len(res_s2['ecg_200hz'])/200/60:.2f} min)"
)
print(f"✓ Total picos R válidos: {len(res_s2['r_peaks'])}")
print(
    f"✓ Frecuencia Cardíaca promedio: {60000.0 / np.mean(res_s2['rr_intervals_ms']):.1f} BPM"
)

# FASE 2: VENTANADO DESLIZANTE DE LA SEÑAL ECG Y ETIQUETADO

from scipy.stats import mode

def ventanar_sujeto_ecg(res_sujeto, win_len_sec=60, shift_sec=0.25, fs=200):
    """Segmenta la señal procesada y los picos R en ventanas de 60 segundos

    desplazadas cada 0.25 segundos, asignando la etiqueta dominante.

    Parámetros:
    -----------
    res_sujeto  : dict  -> Salida de la función procesar_sujeto_ecg (Fase 1)
    win_len_sec : float -> Tamaño de la ventana en segundos (60s)
    shift_sec   : float -> Desplazamiento/paso en segundos (0.25s)
    fs          : int   -> Frecuencia de muestreo procesada (200 Hz)

    Retorna:
    --------
    Lista de diccionarios, donde cada elemento representa una ventana válida.
    """
    win_len_samples = int(win_len_sec * fs)  # 60s * 200 Hz = 12,000 muestras
    shift_samples = int(shift_sec * fs)  # 0.25s * 200 Hz = 50 muestras

    total_samples = len(res_sujeto["ecg_200hz"])
    r_peaks = res_sujeto["r_peaks"]
    labels_200hz = res_sujeto["labels_200hz"]

    # Etiquetas oficiales de interés en WESAD (1: Baseline, 2: Stress, 3: Amusement)
    valid_labels = {1, 2, 3}

    ventanas = []

    # Iterar desplazando la ventana
    for start in range(0, total_samples - win_len_samples + 1, shift_samples):
        end = start + win_len_samples

        # 1. Determinar la etiqueta dominante (moda) en el segmento
        window_labels = labels_200hz[start:end]
        modo_res = mode(window_labels, keepdims=False)
        label_dominante = int(modo_res.mode)

        # 2. Filtrar ventanas fuera de las 3 condiciones de estudio
        if label_dominante not in valid_labels:
            continue

        # 3. Encontrar los picos R contenidos en el rango [start, end)
        peaks_in_win = r_peaks[(r_peaks >= start) & (r_peaks < end)]

        # 4. Se requieren al menos 2 picos R para calcular al menos 1 intervalo RR
        if len(peaks_in_win) < 2:
            continue

        # 5. Calcular los intervalos RR dentro de la ventana en milisegundos
        rr_win_ms = np.diff(peaks_in_win) * (1000.0 / fs)

        ventanas.append(
            {
                "subject": res_sujeto["subject"],
                "start_sample": start,
                "end_sample": end,
                "start_time_sec": start / fs,
                "end_time_sec": end / fs,
                "label": label_dominante,
                "r_peaks": peaks_in_win,
                "rr_intervals_ms": rr_win_ms,
            }
        )

    return ventanas

# PRUEBA DE LA FASE 2 SOBRE S2
ventanas_s2 = ventanar_sujeto_ecg(res_s2)

# Conteo de ventanas generadas por cada etiqueta
conteo_labels = {1: 0, 2: 0, 3: 0}
for v in ventanas_s2:
    conteo_labels[v["label"]] += 1

print(f"✓ Total ventanas válidas de 60s generadas: {len(ventanas_s2)}")
print(f"  - Ventanas en Baseline (Etiqueta 1): {conteo_labels}")
print(f"  - Ventanas en Estrés (Etiqueta 2):   {conteo_labels}")
print(f"  - Ventanas en Amusement (Etiqueta 3): {conteo_labels}")


# FASE 3: EXTRACCIÓN DE CARACTERÍSTICAS DE HRV (TIEMPO Y FRECUENCIA)

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import welch

def calcular_hrv_frecuencia(rr_ms, fs_interp=4.0):
    """Calcula las métricas de HRV en el dominio de la frecuencia (PSD con Welch)

    interpolando la serie RR no uniforme a una frecuencia constante de 4 Hz.
    """
    if len(rr_ms) < 4:
        return {"LF": np.nan, "HF": np.nan, "LF_HF": np.nan}

    # Tiempo acumulado de los latidos en segundos
    rr_sec = rr_ms / 1000.0
    time_points = np.cumsum(rr_sec) - rr_sec

    if time_points[-1] <= 0:
        return {"LF": np.nan, "HF": np.nan, "LF_HF": np.nan}

    # Interpolación cúbica a 4 Hz (estándar para análisis espectral de HRV)
    f_interp = interp1d(
        time_points,
        rr_ms,
        kind="cubic",
        bounds_error=False,
        fill_value="extrapolate",
    )
    time_uniform = np.arange(0, time_points[-1], 1.0 / fs_interp)

    if len(time_uniform) < 16:
        return {"LF": np.nan, "HF": np.nan, "LF_HF": np.nan}

    rr_uniform = f_interp(time_uniform)

    # Densidad Espectral de Potencia (PSD) mediante el método de Welch
    nperseg = min(len(rr_uniform), 256)
    freqs, psd = welch(rr_uniform, fs=fs_interp, nperseg=nperseg)

    # Integración de potencia en bandas estándar
    lf_mask = (freqs >= 0.04) & (freqs <= 0.15)  # Banda LF (0.04 - 0.15 Hz)
    hf_mask = (freqs >= 0.15) & (freqs <= 0.40)  # Banda HF (0.15 - 0.40 Hz)

    lf_power = (
    np.trapezoid(psd[lf_mask], freqs[lf_mask]) if np.any(lf_mask) else 0.0
    )
    hf_power = (
    np.trapezoid(psd[hf_mask], freqs[hf_mask]) if np.any(hf_mask) else 0.0
    )

    lf_hf_ratio = (lf_power / hf_power) if hf_power > 0 else np.nan

    return {"LF": lf_power, "HF": hf_power, "LF_HF": lf_hf_ratio}

def extraer_caracteristicas_hrv_sujeto(ventanas):
    """Extrae las métricas de HRV en tiempo y frecuencia para todas las ventanas

    y retorna un DataFrame estructurado de Pandas.
    """
    filas = []

    for v in ventanas:
        rr = v["rr_intervals_ms"]

        if len(rr) < 3:
            continue

        # 1. Métricas en el Dominio del Tiempo
        mean_rr = np.mean(rr)
        std_rr = np.std(rr, ddof=1) if len(rr) > 1 else 0.0
        mean_hr = 60000.0 / mean_rr
        std_hr = np.std(60000.0 / rr, ddof=1) if len(rr) > 1 else 0.0

        rmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else 0.0

        diff_rr = np.abs(np.diff(rr))
        nn50 = np.sum(diff_rr > 50.0)
        pnn50 = (nn50 / len(diff_rr) * 100.0) if len(diff_rr) > 0 else 0.0

        # 2. Métricas en el Dominio de la Frecuencia
        hrv_freq = calcular_hrv_frecuencia(rr)

        filas.append(
            {
                "subject": v["subject"],
                "start_time_sec": v["start_time_sec"],
                "end_time_sec": v["end_time_sec"],
                "label": v["label"],
                "mean_rr_ms": mean_rr,
                "sdnn_ms": std_rr,
                "mean_hr_bpm": mean_hr,
                "std_hr_bpm": std_hr,
                "rmssd_ms": rmssd,
                "nn50": nn50,
                "pnn50": pnn50,
                "LF": hrv_freq["LF"],
                "HF": hrv_freq["HF"],
                "LF_HF": hrv_freq["LF_HF"],
            }
        )

    return pd.DataFrame(filas)

# PRUEBA DE LA FASE 3 SOBRE S2
df_hrv_s2 = extraer_caracteristicas_hrv_sujeto(ventanas_s2)

print(
    f"✓ Tabla de características generada con éxito. Dimensiones: {df_hrv_s2.shape}"
)
print("\nPrimeras 5 filas del DataFrame:")
display(df_hrv_s2.head())

print("\nPromedio de métricas clave por condición (1: Baseline, 2: Stress, 3: Amusement):")
display(
    df_hrv_s2.groupby("label")[
        ["mean_hr_bpm", "sdnn_ms", "rmssd_ms", "LF_HF"]
    ].mean()
)

if path_s2:
    ecg_200hz, high_pass, integrated, r_peaks = pan_tompkins_ecg(
        ecg_700hz, fs_in=700, fs_out=200
    )

    print(
        f"✓ Total picos R detectados en toda la señal de S2: {len(r_peaks)} latidos"
    )
    print(
        f"✓ Frecuencia Cardíaca promedio estimada: {len(r_peaks) / (len(ecg_200hz)/200) * 60:.1f} BPM"
    )


t_start, t_end = 1100, 1110  # mismo tramo usado antes, para comparar directamente
idx_start, idx_end = int(t_start * 200), int(t_end * 200)
time_vec = np.arange(len(ecg_200hz)) / 200.0

fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# --- Panel superior: señal cruda (solo remuestreada a 200 Hz, sin filtrar) ---
axes[0].plot(
    time_vec[idx_start:idx_end],
    ecg_200hz[idx_start:idx_end],
    color="#888888",
    label="ECG crudo (remuestreado, sin filtrar)",
)
axes[0].set_title(f"ECG ANTES del filtro Pan-Tompkins — Sujeto S2 (Tramo {t_start}s - {t_end}s)")
axes[0].set_ylabel("Amplitud [mV]")
axes[0].grid(True, linestyle="--", alpha=0.6)
axes[0].legend(loc="upper right")

# --- Panel inferior: señal filtrada (paso-banda 5-12 Hz), con picos R detectados ---
r_in_segment = r_peaks[(r_peaks >= idx_start) & (r_peaks < idx_end)]

axes[1].plot(
    time_vec[idx_start:idx_end],
    high_pass[idx_start:idx_end],
    color="#1f77b4",
    label="ECG Filtrado (5-12 Hz)",
)
axes[1].plot(
    time_vec[r_in_segment],
    high_pass[r_in_segment],
    "ro",
    markersize=8,
    label="Picos R Detectados",
)
axes[1].set_title(f"ECG DESPUÉS del filtro Pan-Tompkins — Sujeto S2 (Tramo {t_start}s - {t_end}s)")
axes[1].set_xlabel("Tiempo [segundos]")
axes[1].set_ylabel("Amplitud [mV]")
axes[1].grid(True, linestyle="--", alpha=0.6)
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.show()

# ==========================================
# 4. INTERVALOS RR Y FEATURES DE HRV (Task Force ESC)
# ==========================================

# 1. Calcular intervalos RR en milisegundos (r_peaks está en muestras a 200 Hz)
rr_intervals_ms = np.diff(r_peaks) / 200.0 * 1000
print(f"Total intervalos RR (crudos): {len(rr_intervals_ms)}")
print(f"RR promedio (crudo): {rr_intervals_ms.mean():.1f} ms")

# 2. Filtrar artefactos: rango fisiológico válido (30-220 BPM aprox.)
rr_valid_mask = (rr_intervals_ms > 273) & (rr_intervals_ms < 2000)
rr_clean = rr_intervals_ms[rr_valid_mask]
print(f"Intervalos descartados como artefacto: {(~rr_valid_mask).sum()} de {len(rr_intervals_ms)}")
print(f"RR promedio (limpio): {rr_clean.mean():.1f} ms\n")

# 3. Features de HRV — dominio del tiempo
sdnn = np.std(rr_clean)
rmssd = np.sqrt(np.mean(np.diff(rr_clean) ** 2))
nn50 = np.sum(np.abs(np.diff(rr_clean)) > 50)
pnn50 = (nn50 / len(rr_clean)) * 100
bpm_promedio = 60000 / rr_clean.mean()  # 60000 ms en un minuto

print("=== Features de HRV — dominio del tiempo ===")
print(f"BPM promedio: {bpm_promedio:.1f}")
print(f"SDNN: {sdnn:.1f} ms")
print(f"RMSSD: {rmssd:.1f} ms")
print(f"pNN50: {pnn50:.1f}%  ({nn50} de {len(rr_clean)} diferencias > 50ms)")

t_start, t_end = 1100, 1102  # cambia el intervalo aquí para inspeccionar otros tramos
idx_start, idx_end = int(t_start * 200), int(t_end * 200)

time_vec = np.arange(len(ecg_200hz)) / 200.0
r_in_segment = r_peaks[(r_peaks >= idx_start) & (r_peaks < idx_end)]

plt.figure(figsize=(12, 6))
plt.plot(
    time_vec[idx_start:idx_end],
    high_pass[idx_start:idx_end],
    label="ECG Filtrado (5-12 Hz)",
    color="#1f77b4",
)
plt.plot(
    time_vec[r_in_segment],
    high_pass[r_in_segment],
    "ro",
    markersize=8,
    label="Picos R Detectados",
)
plt.title(
    f"Detección de Picos R con Pan-Tompkins — Sujeto S2 (Tramo {t_start}s - {t_end}s)"
)
plt.xlabel("Tiempo [segundos]")
plt.ylabel("Amplitud [mV]")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(loc="upper right")
plt.show()

mask = (labels_700hz == 1)  # cambia el número según la fase (1: baseline, 2: estrés, 3: amusement)
inicio_700 = np.argmax(mask)
fin_700 = len(mask) - np.argmax(mask[::-1])

inicio_seg = inicio_700 / fs_orig
fin_seg = fin_700 / fs_orig
idx_ini_200 = int(inicio_seg * 200)
idx_fin_200 = int(fin_seg * 200)

picos_en_fase = r_peaks[(r_peaks >= idx_ini_200) & (r_peaks < idx_fin_200)]
duracion_min = (fin_seg - inicio_seg) / 60
bpm_fase = len(picos_en_fase) / duracion_min

print(f"Fase: segundo {inicio_seg:.1f}s a {fin_seg:.1f}s ({duracion_min:.2f} min)")
print(f"Picos detectados en esta fase: {len(picos_en_fase)}")
print(f"BPM promedio en esta fase: {bpm_fase:.1f}")

# 1. Ubicar el rango de la fase de baseline usando las labels a 700 Hz
mask = (labels_700hz == 1)
inicio_700 = np.argmax(mask)
fin_700 = len(mask) - np.argmax(mask[::-1])

inicio_seg = inicio_700 / fs_orig
fin_seg = fin_700 / fs_orig
print(f"Fase baseline: segundo {inicio_seg:.1f}s a {fin_seg:.1f}s ({(fin_seg-inicio_seg)/60:.2f} min)\n")

# 2. Convertir el rango a índices de 200 Hz (la escala de r_peaks)
idx_ini_200 = int(inicio_seg * 200)
idx_fin_200 = int(fin_seg * 200)

# 3. Filtrar los picos R que caen dentro de baseline
r_peaks_baseline = r_peaks[(r_peaks >= idx_ini_200) & (r_peaks < idx_fin_200)]
print(f"Picos R en baseline: {len(r_peaks_baseline)}")

# 4. Repetir el cálculo de RR + HRV, pero solo con estos picos
rr_base_ms = np.diff(r_peaks_baseline) / 200.0 * 1000
rr_base_valid_mask = (rr_base_ms > 273) & (rr_base_ms < 2000)
rr_base_clean = rr_base_ms[rr_base_valid_mask]
print(f"Intervalos descartados como artefacto: {(~rr_base_valid_mask).sum()} de {len(rr_base_ms)}\n")

sdnn_base = np.std(rr_base_clean)
rmssd_base = np.sqrt(np.mean(np.diff(rr_base_clean) ** 2))
nn50_base = np.sum(np.abs(np.diff(rr_base_clean)) > 50)
pnn50_base = (nn50_base / len(rr_base_clean)) * 100
bpm_base = 60000 / rr_base_clean.mean()

print("=== HRV — solo fase de Baseline ===")
print(f"BPM promedio: {bpm_base:.1f}")
print(f"SDNN: {sdnn_base:.1f} ms")
print(f"RMSSD: {rmssd_base:.1f} ms")
print(f"pNN50: {pnn50_base:.1f}%  ({nn50_base} de {len(rr_base_clean)} diferencias > 50ms)")

# ==============================================================================
# FASE 4 Y 5: BUCLE MASIVO SOBRE LOS 15 SUJETOS Y EXPORTACIÓN A .CSV
# ==============================================================================
import os
import pandas as pd

# Lista oficial de los 15 sujetos válidos en WESAD (excluyendo S1 y S12)
sujetos_validos = [
    "S2",
    "S3",
    "S4",
    "S5",
    "S6",
    "S7",
    "S8",
    "S9",
    "S10",
    "S11",
    "S13",
    "S14",
    "S15",
    "S16",
    "S17",
]

# Ruta base de búsqueda en el entorno de Kaggle
base_dir = "/kaggle/input/"

def encontrar_ruta_pkl(subject_id, search_dir):
    """Busca dinámicamente la ubicación del archivo .pkl de un sujeto."""
    for root, dirs, files in os.walk(search_dir):
        for file in files:
            if file == f"{subject_id}.pkl":
                return os.path.join(root, file)
    return None

dataframes_sujetos = []

print(
    "🚀 Iniciando procesamiento masivo de ECG sobre la cohorte WESAD (15 sujetos)...\n"
)

for sub in sujetos_validos:
    path_pkl = encontrar_ruta_pkl(sub, base_dir)

    if not path_pkl:
        print(f"⚠️ No se encontró el archivo {sub}.pkl en {base_dir}")
        continue

    print(f"Procesando {sub} desde: {path_pkl}...")
    try:
        # 1. Fase 1: Preprocesamiento y Pan-Tompkins con corrección de polaridad
        res_sub = procesar_sujeto_ecg(path_pkl)

        # 2. Fase 2: Ventanado滑动 60s / 0.25s
        ventanas_sub = ventanar_sujeto_ecg(res_sub)

        # 3. Fase 3: Extracción de características HRV (Tiempo y Frecuencia)
        df_sub = extraer_caracteristicas_hrv_sujeto(ventanas_sub)

        dataframes_sujetos.append(df_sub)
        print(f"  ✓ {sub} finalizado con éxito: {len(df_sub)} ventanas.\n")

    except Exception as e:
        print(f"  ❌ Error procesando {sub}: {e}\n")

# Concatenación y exportación final
if dataframes_sujetos:
    df_ecg_wesad_completo = pd.concat(dataframes_sujetos, ignore_index=True)

    nombre_csv = "caracteristicas_ecg_wesad.csv"
    df_ecg_wesad_completo.to_csv(nombre_csv, index=False)

    print("=" * 65)
    print("🎉 ¡PREPROCESAMIENTO ECG FINALIZADO AL 100%!")
    print(f"   • Archivo generado: {nombre_csv}")
    print(f"   • Total ventanas acumuladas: {len(df_ecg_wesad_completo)}")
    print(
        f"   • Dimensiones de la matriz: {df_ecg_wesad_completo.shape} filas × {df_ecg_wesad_completo.shape} columnas"
    )
    print("=" * 65)

import pandas as pd

df = pd.read_csv("caracteristicas_ecg_wesad.csv")

print(f"📊 Dimensiones totales: {df.shape[0]} filas × {df.shape[1]} columnas")
print("\n👥 Ventanas generadas por sujeto:")
print(df["subject"].value_counts())

print("\n🏷️ Distribución de clases de estrés:")
print(
    df["label"].map({1: "1 - Baseline", 2: "2 - Stress", 3: "3 - Amusement"})
    .value_counts()
)

print(f"\n⚠️ Valores nulos detectados: {df.isnull().sum().sum()}")