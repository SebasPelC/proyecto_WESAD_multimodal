# ECG de pecho

`Caracteristicas_EGC.py` procesa la señal de electrocardiograma (ECG) del RespiBAN de los archivos `.pkl` en `datos/WESAD/` (15 sujetos válidos: `S2`–`S17`, sin `S1` ni `S12`) y genera `caracteristicas_ecg_wesad.csv`.

## Procesamiento

1. Corrección automática de polaridad (`|min| > |max|`) sobre la señal cruda a 700 Hz y re-muestreo polifásico a 200 Hz, sincronizando el vector de etiquetas.
2. Filtrado digital paso-banda estilo Pan-Tompkins (pasa-bajos ~11 Hz + pasa-altos ~5 Hz), derivador de 5 puntos, elevación al cuadrado e integración por ventana móvil de 30 muestras (150 ms), con compensación de retardo de 39 muestras.
3. Detección de picos R mediante umbralización adaptativa (`SPKI`, `NPKI`, `TH1`) con período refractario de 300 ms y refinamiento sobre la señal filtrada (±30 muestras).
4. Filtrado fisiológico de intervalos $R$-$R$ válidos entre 30 y 220 BPM (272.7 ms a 2000.0 ms).
5. Segmentación en ventanas de 60 s con paso de 0.25 s; se conservan los segmentos cuya etiqueta dominante (moda) corresponde a `1` (Baseline), `2` (Stress) o `3` (Amusement).
6. Extracción de 10 características de HRV por ventana: 7 en dominio del tiempo y 3 en dominio de la frecuencia (interpolación cúbica a 4 Hz y PSD de Welch).

## Uso

```bash
pip install numpy pandas scipy matplotlib
python Caracteristicas_EGC.py
```

El script está configurado para Kaggle: busca los archivos `.pkl` en `/kaggle/input/` (líneas 7 y 658). Para ejecutarlo en otro equipo, cambie esas dos rutas por la carpeta `datos/WESAD`.

## Salida

`caracteristicas_ecg_wesad.csv` (132,590 ventanas × 14 columnas): `subject`, `start_time_sec`, `end_time_sec`, `label` y las 10 métricas de HRV. En la tabla común multimodal (`EDA_ECG_RESP_pecho_fusion.csv`), las columnas de identificación pasan a `sujeto`, `t_inicio`, `etiqueta` y las métricas llevan el prefijo `ecg_`.

| Columna | Descripción |
|---|---|
| `mean_rr_ms` | Promedio de los intervalos $R$-$R$ (ms) |
| `sdnn_ms` | Desviación estándar de los intervalos $R$-$R$ (ms) |
| `mean_hr_bpm` | Frecuencia cardíaca promedio (BPM) |
| `std_hr_bpm` | Desviación estándar de la frecuencia cardíaca (BPM) |
| `rmssd_ms` | Raíz cuadrada de la media de diferencias sucesivas $R$-$R$ al cuadrado (ms) |
| `nn50` | Número de pares de intervalos $R$-$R$ consecutivos con diferencia > 50 ms |
| `pnn50` | Porcentaje de intervalos `nn50` respecto al total de diferencias (%) |
| `LF` | Potencia espectral en baja frecuencia (0.04–0.15 Hz) |
| `HF` | Potencia espectral en alta frecuencia (0.15–0.40 Hz) |
| `LF_HF` | Cociente entre potencia `LF` y `HF` |

