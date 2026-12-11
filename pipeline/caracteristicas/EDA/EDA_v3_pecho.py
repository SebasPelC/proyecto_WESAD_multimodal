"""
EDA_v3_pecho.py
Variante SOLO PECHO de EDA_v3.py (el original no se modifica).

Genera EDA_v3_pecho_todos.csv con 11 columnas:
  - 4 metadatos : sujeto, t_inicio, etiqueta, pureza   (no son predictores)
  - 7 pecho     : chest_*   (las mismas 7 de EDA_v3.py)

Motivo: en EDA_v3.py todo el descarte por calidad (20 135 ventanas) vienía de la muñeca; el pecho no
descartaba ninguna. Sin la rama de muñeca se recuperan las ventanas de estrés con movimiento.

PIPELINE (idéntico al de pecho en EDA_v3.py):
  señal cruda 700 Hz -> LP 5 Hz -> downsampling 20 Hz -> MAD sobre el gradiente -> validación
  morfológica -> interpolación -> cvxEDA -> extracción.

VENTANAS VÁLIDAS
  clase dominante en {1, 2, 3}, pureza >= 0.80 y fracción de artefactos del PECHO <= 0.30.
  Las características de pecho de las ventanas comunes con EDA_v3_todos.csv deben ser idénticas
  (misma señal, mismo cvxEDA): sirve como comprobación.

LIMITACIÓN METODOLÓGICA
  Las 7 características de pecho se eligieron dentro de la selección de 22 de EDA_v3.py, que usó
  información agregada de los 15 sujetos (sin selección anidada): posible sesgo optimista leve.

Dependencias: numpy, pandas, scipy, cvxEDA (pip install cvxEDA).

Uso:
    python EDA_v3_pecho.py --ruta ../data/WESAD --salida ./resultados_eda_pecho --procesos 4
"""

import argparse
import contextlib
import gc
import io
import os
import pickle
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from scipy.interpolate import interp1d
from scipy.ndimage import binary_dilation, label
from scipy.signal import butter, decimate, filtfilt, find_peaks, welch

try:
    from cvxeda import cvxEDA
except ImportError as exc:
    raise ImportError("No se encontró cvxEDA. Instálalo con: pip install cvxEDA") from exc


# =============================================================================
# CONFIGURACIÓN (mismos valores que EDA_v3.py)
# =============================================================================

SUJETOS_VALIDOS = [f'S{i}' for i in range(2, 18) if i != 12]   # excluye S1 y S12
NOMBRE_SALIDA = 'EDA_v3_pecho_todos.csv'

FS_LABEL = 700
FS_CHEST_RAW = 700
FS_CHEST = 20

LP_FC_HZ = 5
LP_ORDEN = 2

WINDOW_S = 60.0
STEP_S = 0.25

CLASES_VALIDAS = (1, 2, 3)
PUREZA_MIN = 0.80
MAX_FRAC_ART = 0.30

PECHO_MAD_K = 10
PECHO_MAD_DILATACION_S = 0.25
SCR_RISE_MIN, SCR_RISE_MAX = 0.3, 5.0
SCR_REC_MIN, SCR_REC_MAX = 1.0, 20.0
ONSET_MAX_RETROCESO_S = 10

CVX_TAU0, CVX_TAU1, CVX_DELTA_KNOT, CVX_ALPHA, CVX_GAMMA = 2.0, 0.7, 5.0, 8e-4, 1e-2

SCR_PROM_MIN = 0.01
SCR_DIST_MIN_S = 1.0
WELCH_SEG_S = 15
SPECTRAL_LOW_HZ = 0.5

_trapz = getattr(np, 'trapezoid', None) or np.trapz

META_COLS = ['sujeto', 't_inicio', 'etiqueta', 'pureza']
BASE_PECHO = ['scl_mean', 'scr_mean', 'scr_std', 'scr_min', 'scr_peak_count', 'scr_peak_mean_amp',
              'eda_spectral_power_low']
COLS_PECHO = [f'chest_{c}' for c in BASE_PECHO]
COLUMNAS_FINALES = META_COLS + COLS_PECHO
assert len(COLUMNAS_FINALES) == 11


# =============================================================================
# 1. CARGA
# =============================================================================

def cargar_sujeto(ruta, id_sujeto):
    ruta_archivo = os.path.join(ruta, id_sujeto, f'{id_sujeto}.pkl')
    with open(ruta_archivo, 'rb') as f:
        return pickle.load(f, encoding='latin1')


# =============================================================================
# 2. FUNCIONES COMUNES
# =============================================================================

def filtro_pasabajos(senal, fs):
    """Pasa-bajos Butterworth de 5 Hz, orden 2, fase cero."""
    nyquist = fs / 2
    assert LP_FC_HZ < nyquist, f'corte {LP_FC_HZ} Hz >= Nyquist {nyquist} Hz'
    b, a = butter(LP_ORDEN, LP_FC_HZ / nyquist, btype='low')
    return filtfilt(b, a, senal)


def interpolar_gaps(senal, mascara):
    """Interpola linealmente los tramos enmascarados (True = artefacto)."""
    idx_validos = np.flatnonzero(~mascara)
    if len(idx_validos) < 2:
        raise ValueError('Demasiadas muestras enmascaradas: señal no interpolable')
    limpia = np.array(senal, dtype=float)
    idx_mask = np.flatnonzero(mascara)
    if len(idx_mask):
        interp = interp1d(idx_validos, limpia[idx_validos], kind='linear',
                          bounds_error=False, fill_value='extrapolate')
        limpia[idx_mask] = interp(idx_mask)
    return limpia


def separar_tonico_fasico_cvxeda(senal, fs):
    """Descomposición tónico/fásico con cvxEDA sobre la señal z-normalizada de todo el registro."""
    senal = np.asarray(senal, dtype=np.float64)
    media, desv = np.mean(senal), np.std(senal)
    senal_z = (senal - media) / desv
    with contextlib.redirect_stdout(io.StringIO()):
        fasico_z, _, tonico_z, *_ = cvxEDA(senal_z, 1.0 / fs, tau0=CVX_TAU0, tau1=CVX_TAU1,
                                           delta_knot=CVX_DELTA_KNOT, alpha=CVX_ALPHA, gamma=CVX_GAMMA)
    fasico = np.asarray(fasico_z).flatten() * desv
    tonico = np.asarray(tonico_z).flatten() * desv + media
    return tonico, fasico


# =============================================================================
# 3. PECHO
# =============================================================================

def downsamplear_pecho(senal):
    """700 -> 100 Hz -> 20 Hz (decimate en dos etapas, con anti-aliasing)."""
    assert FS_CHEST_RAW // FS_CHEST == 7 * 5 and FS_CHEST_RAW % FS_CHEST == 0
    return decimate(decimate(senal, 7), 5)


def candidatos_mad_gradiente(senal, fs, k=PECHO_MAD_K, dilatacion_s=PECHO_MAD_DILATACION_S):
    """Candidatos a artefacto: gradiente (µS/s) fuera de mediana ± k*MAD*1.4826 (MAD global)."""
    senal = np.asarray(senal, dtype=float)
    x = np.diff(senal, prepend=senal[0]) * fs
    mediana = np.median(x)
    mad = np.median(np.abs(x - mediana))
    if mad == 0:
        mad = np.mean(np.abs(x - mediana)) or 1e-12
    umbral = k * mad * 1.4826
    candidatos = (x < mediana - umbral) | (x > mediana + umbral)
    if dilatacion_s > 0:
        candidatos = binary_dilation(candidatos, iterations=max(1, int(round(dilatacion_s * fs))))
    return candidatos


def validacion_morfologica_scr(senal, candidatos, fs):
    """Cada grupo candidato se conserva como artefacto salvo que su morfología sea la de un SCR válido."""
    artefactos = np.zeros_like(candidatos)
    grupos, n_grupos = label(candidatos)
    n = len(senal)

    for i in range(1, n_grupos + 1):
        idx_grupo = np.flatnonzero(grupos == i)
        ini, fin = idx_grupo[0], idx_grupo[-1]

        idx_onset = ini
        lim_o = max(0, ini - int(ONSET_MAX_RETROCESO_S * fs))
        while idx_onset > lim_o and senal[idx_onset - 1] <= senal[idx_onset]:
            idx_onset -= 1

        idx_pico = ini + np.argmax(senal[ini:fin + 1])
        lim_p = min(n - 1, idx_pico + int(SCR_RISE_MAX * fs))
        while idx_pico < lim_p and senal[idx_pico + 1] > senal[idx_pico]:
            idx_pico += 1

        rise = (idx_pico - idx_onset) / fs
        amp = senal[idx_pico] - senal[idx_onset]

        recuperacion = np.nan
        if amp > 0:
            objetivo = senal[idx_onset] + 0.5 * amp
            fin_busq = min(n, idx_pico + int(SCR_REC_MAX * fs) + 1)
            bajo = np.flatnonzero(senal[idx_pico:fin_busq] <= objetivo)
            if len(bajo):
                recuperacion = bajo[0] / fs

        es_scr_valido = (amp > 0 and SCR_RISE_MIN <= rise <= SCR_RISE_MAX
                         and SCR_REC_MIN <= recuperacion <= SCR_REC_MAX)
        if not es_scr_valido:
            artefactos[idx_grupo] = True
    return artefactos


def preprocesar_pecho(eda_pecho):
    """Señal cruda -> LP 5 Hz -> 20 Hz -> MAD sobre gradiente -> validación morfológica -> interpolación -> cvxEDA."""
    filtrada = filtro_pasabajos(np.asarray(eda_pecho, dtype=float).flatten(), FS_CHEST_RAW)
    eda_ds = downsamplear_pecho(filtrada)
    candidatos = candidatos_mad_gradiente(eda_ds, FS_CHEST)
    artefactos = validacion_morfologica_scr(eda_ds, candidatos, FS_CHEST)
    senal = interpolar_gaps(eda_ds, artefactos)
    tonico, fasico = separar_tonico_fasico_cvxeda(senal, FS_CHEST)
    return {'senal': senal, 'tonico': tonico, 'fasico': fasico, 'fs': FS_CHEST, 'mascara': artefactos}


# =============================================================================
# 4. VENTANEO Y ETIQUETADO
# =============================================================================

def calc_vent_indices(total_muestras, fs):
    """Ventanas de 60 s con paso de 0.25 s. El índice k de cada ventana es su t_inicio / 0.25."""
    n = max(int(np.floor((total_muestras / fs - WINDOW_S) / STEP_S)) + 1, 0)
    ini = (np.arange(n) * STEP_S * fs).astype(int)
    return ini, ini + int(WINDOW_S * fs)


def etiquetar_ventanas(ini, fin, fs, labels):
    """Clase dominante y pureza de cada ventana (las etiquetas están a 700 Hz)."""
    factor = FS_LABEL / fs
    i0 = np.clip(np.round(ini * factor).astype(int), 0, len(labels))
    i1 = np.clip(np.round(fin * factor).astype(int), 0, len(labels))
    conteos = np.zeros((len(ini), 8), dtype=np.int64)
    for c in range(8):
        acum = np.concatenate(([0], np.cumsum(labels == c)))
        conteos[:, c] = acum[i1] - acum[i0]
    dominante = conteos.argmax(axis=1)
    pureza = conteos.max(axis=1) / np.maximum(conteos.sum(axis=1), 1)
    return dominante, pureza


def fraccion_artefactos(ini, fin, mascara):
    acum = np.concatenate(([0], np.cumsum(np.asarray(mascara, dtype=bool))))
    return (acum[fin] - acum[ini]) / (fin - ini)


def evaluar_ventanas(prep, labels):
    fs = prep['fs']
    ini, fin = calc_vent_indices(len(prep['senal']), fs)
    dominante, pureza = etiquetar_ventanas(ini, fin, fs, labels)
    frac_art = fraccion_artefactos(ini, fin, prep['mascara'])
    return {'ini': ini, 'fin': fin, 'dominante': dominante, 'pureza': pureza,
            'ok_etiqueta': np.isin(dominante, CLASES_VALIDAS) & (pureza >= PUREZA_MIN),
            'ok_art': frac_art <= MAX_FRAC_ART}


# =============================================================================
# 5. EXTRACCIÓN DE CARACTERÍSTICAS
# =============================================================================

def extraer_features(prep, ini):
    """Características SCL/SCR/espectral-bajo para las ventanas que empiezan en `ini` (muestras)."""
    fs = prep['fs']
    fasico, tonico, senal = prep['fasico'], prep['tonico'], prep['senal']
    n_win = int(WINDOW_S * fs)
    fin = ini + n_win

    picos, props = find_peaks(fasico, prominence=SCR_PROM_MIN, distance=max(1, int(round(SCR_DIST_MIN_S * fs))),
                              wlen=n_win)
    prom = props['prominences']
    a_all, b_all = np.searchsorted(picos, ini), np.searchsorted(picos, fin)

    tc = np.arange(n_win) / fs
    tc = tc - tc.mean()
    den = float(tc @ tc)
    nperseg = min(n_win, int(WELCH_SEG_S * fs))

    X = np.zeros((len(ini), 11))
    for w, (i, j) in enumerate(zip(ini, fin)):
        f, t, s = fasico[i:j], tonico[i:j], senal[i:j]
        a, b = a_all[w], b_all[w]
        n_p, amp = b - a, prom[a:b]
        d = np.diff(t)
        fr, pxx = welch(s, fs=fs, nperseg=nperseg)
        low = fr <= SPECTRAL_LOW_HZ
        X[w] = [t.mean(), t.std(), float(tc @ t) / den, d.std() if len(d) > 1 else 0.0,
                f.mean(), f.std(), f.min(),
                n_p, amp.mean() if n_p else 0.0, amp.sum() if n_p else 0.0,
                _trapz(pxx[low], fr[low])]
    cols = ['scl_mean', 'scl_std', 'scl_slope', 'scl_variation', 'scr_mean', 'scr_std', 'scr_min',
            'scr_peak_count', 'scr_peak_mean_amp', 'scr_peak_sum_amp', 'eda_spectral_power_low']
    return pd.DataFrame(X, columns=cols)


# =============================================================================
# 6. PROCESAMIENTO POR SUJETO
# =============================================================================

def procesar_sujeto(datos, id_sujeto):
    """Devuelve (DataFrame con las 11 columnas, dict de QC) para un sujeto."""
    labels = np.asarray(datos['label']).astype(np.int64).ravel()
    pecho = preprocesar_pecho(datos['signal']['chest']['EDA'])
    vp = evaluar_ventanas(pecho, labels)

    sel = np.flatnonzero(vp['ok_etiqueta'] & vp['ok_art'])
    qc = {'sujeto': id_sujeto, 'ventanas': int(len(vp['ini'])),
          'desc_etiqueta': int((~vp['ok_etiqueta']).sum()),
          'desc_art_pecho': int((vp['ok_etiqueta'] & ~vp['ok_art']).sum()),
          'finales': int(len(sel)),
          'pct_mask_pecho': 100 * float(pecho['mascara'].mean()),
          'clases': {int(c): int(k) for c, k in zip(*np.unique(vp['dominante'][sel], return_counts=True))}}
    if len(sel) == 0:
        return pd.DataFrame(columns=COLUMNAS_FINALES), qc

    meta = pd.DataFrame({'sujeto': id_sujeto, 't_inicio': sel * STEP_S,
                         'etiqueta': vp['dominante'][sel], 'pureza': vp['pureza'][sel]})
    f_p = extraer_features(pecho, vp['ini'][sel])[BASE_PECHO].add_prefix('chest_')
    df = pd.concat([meta, f_p], axis=1)

    assert list(df.columns) == COLUMNAS_FINALES, 'El esquema de columnas no coincide con las 11 esperadas'
    assert np.isfinite(df.drop(columns='sujeto').to_numpy(dtype=float)).all(), f'{id_sujeto}: NaN/inf en características'
    return df, qc


def _tarea(ruta, id_sujeto):
    datos = cargar_sujeto(ruta, id_sujeto)
    resultado = procesar_sujeto(datos, id_sujeto)
    del datos
    gc.collect()
    return resultado


# =============================================================================
# 7. ORQUESTACIÓN, QC Y EJECUCIÓN
# =============================================================================

def imprimir_qc(qcs):
    enc = f"{'Sujeto':<7}{'Ventanas':>10}{'D.etiq/pur':>12}{'D.art pecho':>13}{'Finales':>9}{'%mask P':>9}"
    print('\n' + '=' * len(enc) + '\n QC: ventanas descartadas por sujeto (solo pecho)\n' + '=' * len(enc) + '\n' + enc)
    tot = {k: 0 for k in ('ventanas', 'desc_etiqueta', 'desc_art_pecho', 'finales')}
    clases = {}
    for q in qcs:
        print(f"{q['sujeto']:<7}{q['ventanas']:>10}{q['desc_etiqueta']:>12}{q['desc_art_pecho']:>13}"
              f"{q['finales']:>9}{q['pct_mask_pecho']:>9.2f}")
        for k in tot:
            tot[k] += q[k]
        for c, v in q['clases'].items():
            clases[c] = clases.get(c, 0) + v
    print('-' * len(enc))
    print(f"{'TOTAL':<7}{tot['ventanas']:>10}{tot['desc_etiqueta']:>12}{tot['desc_art_pecho']:>13}{tot['finales']:>9}")
    print(f"Ventanas finales por clase: {dict(sorted(clases.items()))}")
    for q in qcs:
        if q['finales'] == 0:
            print(f"[AVISO] {q['sujeto']}: ninguna ventana válida tras los filtros")


def procesar_todos(ruta, salida, procesos=1):
    """Procesa los 15 sujetos y escribe {salida}/EDA_v3_pecho_todos.csv. Si algún sujeto falla se aborta."""
    resultados, errores = {}, {}

    if procesos <= 1:
        for s in SUJETOS_VALIDOS:
            print(f'Procesando {s}...', flush=True)
            resultados[s] = _tarea(ruta, s)
    else:
        with ProcessPoolExecutor(max_workers=min(procesos, len(SUJETOS_VALIDOS))) as ex:
            futuros = {ex.submit(_tarea, ruta, s): s for s in SUJETOS_VALIDOS}
            for fut in as_completed(futuros):
                s = futuros[fut]
                try:
                    resultados[s] = fut.result()
                    print(f'{s} procesado ({len(resultados)}/{len(SUJETOS_VALIDOS)})', flush=True)
                except Exception:
                    errores[s] = traceback.format_exc()
                    for f in futuros:
                        f.cancel()
        if errores:
            for s, tb in errores.items():
                print(f'[ERROR] {s} falló:\n{tb}', file=sys.stderr)
            print(f'\nAbortado sin escribir {NOMBRE_SALIDA}. Sujetos con error: {sorted(errores)}', file=sys.stderr)
            raise SystemExit(1)

    imprimir_qc([resultados[s][1] for s in SUJETOS_VALIDOS])
    df = pd.concat([resultados[s][0] for s in SUJETOS_VALIDOS], ignore_index=True)
    os.makedirs(salida, exist_ok=True)
    ruta_csv = os.path.join(salida, NOMBRE_SALIDA)
    df.to_csv(ruta_csv, index=False)
    print(f'\n{NOMBRE_SALIDA}: {df.shape[0]} filas x {df.shape[1]} columnas -> {ruta_csv}')
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Pipeline EDA v3 solo pecho (WESAD): genera EDA_v3_pecho_todos.csv')
    ap.add_argument('--ruta', default='../data/WESAD', help='carpeta con S2..S17')
    ap.add_argument('--salida', default='./resultados_eda_pecho', help='carpeta de salida')
    ap.add_argument('--procesos', type=int, default=1,
                    help='nº de procesos; 1 (por defecto) = secuencial, >1 = paralelo por sujeto')
    args = ap.parse_args()
    if args.procesos < 1:
        ap.error('--procesos debe ser >= 1')
    procesar_todos(args.ruta, args.salida, args.procesos)
