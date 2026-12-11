# Respiración de pecho (RESP)

Responsable: Hamilton Sánchez Gallón — Semillero de Investigación en Automática y Procesamiento de Bioseñales, UTP.

## Uso
Desde la raíz del repositorio, con Python, NumPy, pandas y SciPy instalados:

```bash
python -m pip install numpy pandas scipy
python pipeline/caracteristicas/RESP/extraccion_RESP.py --datos datos/WESAD --salida WESAD_RESP_FINAL_PARA_MODELOS.csv
```
Los archivos deben estar en `datos/WESAD/S2/S2.pkl`, etc. Se puede cambiar la ruta con `--datos` y probar un sujeto con `--sujetos S5`. No incluir los datos en GitHub. Cargar únicamente pickle de origen confiable.

## Procesamiento
RESP de pecho a 700 Hz; filtro Butterworth SOS de 0,10–0,35 Hz; tramos continuos por etiqueta 1, 2 o 3; ventanas de 60 s y paso de 0,25 s; tiempos absolutos sin concatenar tramos. La banda 0,50 Hz fue una comparación exploratoria.

## Salida
Metadatos: `sujeto`, `t_inicio` (s), `etiqueta` (1 baseline, 2 stress, 3 amusement), `pureza` (1 para ventanas homogéneas).

15 columnas: `RESP_n_ciclos`, `RESP_inhalacion_media`, `RESP_inhalacion_std`, `RESP_exhalacion_media`, `RESP_exhalacion_std`, `RESP_IE_media`, `RESP_IE_std`, `RESP_duracion_ciclo_media`, `RESP_duracion_ciclo_std`, `RESP_stretch_media`, `RESP_stretch_std`, `RESP_tasa_media`, `RESP_tasa_std`, `RESP_volumen_rel_media`, `RESP_volumen_rel_std`. Duraciones en segundos; tasa en respiraciones/min; amplitud y volumen en unidades relativas. La tabla común transforma el prefijo a minúsculas.

Referencia: Schmidt et al. (2018), Introducing WESAD, https://doi.org/10.1145/3242969.3242985.
