# EDA de pecho

`EDA_v3_pecho.py` procesa la actividad electrodérmica del RespiBAN y genera `EDA_v3_pecho_todos.csv`.

## Procesamiento

1. Señal cruda a 700 Hz → filtro pasa bajos de 5 Hz → reducción a 20 Hz.
2. Detección de artefactos con la desviación absoluta mediana (MAD) sobre el gradiente, con validación morfológica de cada respuesta (subida de 0.3 a 5 s, recuperación de 1 a 20 s), e interpolación de los tramos marcados.
3. Separación de los componentes tónico (SCL) y fásico (SCR) con cvxEDA.
4. Segmentos de 60 s con paso de 0.25 s; se conservan los que tienen pureza de etiqueta ≥ 0.80 y fracción de artefactos ≤ 0.30.
5. Extracción de características del componente fásico, de sus picos y de la potencia espectral baja.

## Uso

```bash
pip install -r ../../../requirements.txt
python EDA_v3_pecho.py --ruta ../../../datos/WESAD --salida ./salida_eda --procesos 4
```

## Salida

`EDA_v3_pecho_todos.csv`: `sujeto`, `t_inicio`, `etiqueta`, `pureza` y 7 columnas `chest_*`. En la tabla común se usan 6, porque el nivel tónico medio (`chest_scl_mean`) se retiró: el modelo lo usaba como un rasgo propio de cada persona y no como un cambio de estado.

| Columna | Descripción |
|---|---|
| `chest_scr_mean` | Media del componente fásico |
| `chest_scr_std` | Desviación del componente fásico |
| `chest_scr_min` | Mínimo del componente fásico |
| `chest_scr_peak_count` | Número de respuestas electrodérmicas |
| `chest_scr_peak_mean_amp` | Amplitud media de las respuestas |
| `chest_eda_spectral_power_low` | Potencia de la EDA por debajo de 0.5 Hz |

Limitación declarada: estas características se eligieron con información agregada de los 15 participantes, sin selección anidada, lo que puede introducir un sesgo optimista leve.
