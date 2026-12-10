# Respiración de pecho (RESP)

Responsable: Hamilton Sánchez Gallón — Semillero de Investigación en Automática y Procesamiento de Bioseñales, UTP.

**Estado: reconstrucción pendiente de validación contra el CSV original.** El notebook definitivo `05_WESAD_RESP_extraccion_validada_LDA.ipynb` no se recuperó. Este script no debe presentarse como el código histórico exacto. Se basa en la bitácora 02 y en el esquema del README del repositorio.

## Uso
Desde la raíz del repositorio, con Python, NumPy, pandas y SciPy instalados:

```bash
python -m pip install numpy pandas scipy
python "pipeline/1. caracteristicas/RESP/extraccion_RESP.py" --datos datos/WESAD --salida WESAD_RESP_FINAL_PARA_MODELOS.csv
```
Los archivos deben estar en `datos/WESAD/S2/S2.pkl`, etc. Se puede cambiar la ruta con `--datos` y probar un sujeto con `--sujetos S5`. No incluir los datos en GitHub. Cargar únicamente pickle de origen confiable.

## Procesamiento
Según la bitácora: RESP de pecho a 700 Hz; filtro Butterworth SOS de 0,10–0,35 Hz; tramos continuos por etiqueta 1, 2 o 3; ventanas de 60 s y paso de 0,25 s; tiempos absolutos sin concatenar tramos. La banda 0,50 Hz fue una comparación exploratoria.

Decisiones de reconstrucción no verificadas en el original: orden 4, filtrado bidireccional, prominencia 0,1 veces la desviación del tramo, separación mínima de extremos de 1/0,35 s, ciclos valle-pico-valle completos dentro de cada ventana, cuadrícula absoluta de 0,25 s, desviación estándar poblacional, área relativa sobre el valle inicial como volumen y tasa de 60/duración. La polaridad inhalación/exhalación requiere comprobación. El volumen no está calibrado en litros. Si no hay ciclos se conserva la ventana con conteo cero y valores ausentes; no se inventan características.

## Salida
Metadatos: `sujeto`, `t_inicio` (s), `etiqueta` (1 baseline, 2 stress, 3 amusement), `pureza` (1 para ventanas homogéneas).

15 columnas: `RESP_n_ciclos`, `RESP_inhalacion_media`, `RESP_inhalacion_std`, `RESP_exhalacion_media`, `RESP_exhalacion_std`, `RESP_IE_media`, `RESP_IE_std`, `RESP_duracion_ciclo_media`, `RESP_duracion_ciclo_std`, `RESP_stretch_media`, `RESP_stretch_std`, `RESP_tasa_media`, `RESP_tasa_std`, `RESP_volumen_rel_media`, `RESP_volumen_rel_std`. Duraciones en segundos; tasa en respiraciones/min; amplitud y volumen en unidades relativas. La tabla común transforma el prefijo a minúsculas.

## Validación pendiente
Comparar claves (sujeto, tiempo, etiqueta), conteo y valores de las 15 características con la tabla histórica antes de considerar esta versión definitiva. La bitácora registra 121852 ventanas históricas; no es una garantía de esta reconstrucción. La salida tiene 19 columnas, no las 25 históricas, porque no se recuperó la definición de los otros metadatos.

Referencia: Schmidt et al. (2018), Introducing WESAD, https://doi.org/10.1145/3242969.3242985.
