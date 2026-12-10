# ECG de pecho

> **Pendiente:** el script de extracción de esta señal lo sube su responsable (Santiago Jiménez Acosta).

## Qué debe contener esta carpeta

- El script de extracción (`.py`), que lea los `.pkl` de `datos/WESAD/` y produzca la tabla de características de ECG.
- Este README actualizado con el procesamiento (filtrado y detección de picos R), el uso del script y sus parámetros.

## Columnas que usa la tabla común (10)

`mean_rr_ms`, `sdnn_ms`, `mean_hr_bpm`, `std_hr_bpm`, `rmssd_ms`, `nn50`, `pnn50`, `LF`, `HF`, `LF_HF` (en la tabla común llevan el prefijo `ecg_`). La tabla debe tener además las columnas de sujeto, inicio del segmento y etiqueta, con segmentos de 60 s y paso de 0.25 s.
