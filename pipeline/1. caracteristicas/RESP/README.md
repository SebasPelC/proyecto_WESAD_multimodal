# Respiración de pecho

> **Pendiente:** el script de extracción de esta señal lo sube su responsable (Hamilton Sánchez).

## Qué debe contener esta carpeta

- El script de extracción (`.py`), que lea los `.pkl` de `datos/WESAD/` y produzca la tabla de características de respiración.
- Este README actualizado con el procesamiento (filtrado y detección de ciclos), el uso del script y sus parámetros.

## Columnas que usa la tabla común (15)

`RESP_n_ciclos`, `RESP_inhalacion_media`, `RESP_inhalacion_std`, `RESP_exhalacion_media`, `RESP_exhalacion_std`, `RESP_IE_media`, `RESP_IE_std`, `RESP_duracion_ciclo_media`, `RESP_duracion_ciclo_std`, `RESP_stretch_media`, `RESP_stretch_std`, `RESP_tasa_media`, `RESP_tasa_std`, `RESP_volumen_rel_media`, `RESP_volumen_rel_std` (en la tabla común el prefijo `RESP_` pasa a `resp_`). La tabla debe tener además las columnas de sujeto, inicio del segmento y etiqueta, con segmentos de 60 s y paso de 0.25 s.
