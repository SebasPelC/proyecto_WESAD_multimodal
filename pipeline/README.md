# Pipeline de análisis

Este README cubre el proceso completo, desde los datos crudos de WESAD hasta los resultados oficiales. La única excepción es la extracción de características: cada señal tiene un proceso propio, documentado en el README de su carpeta.

```
datos/WESAD (.pkl, pecho a 700 Hz)
  └─ caracteristicas/   EDA (6) · ECG (10) · RESP (15) por segmento de 60 s, paso de 0.25 s
       └─ fusion/        unión por sujeto y tiempo, misma etiqueta en las tres señales
            └─ tabla_comun/   121 852 segmentos × 31 características
                 └─ evaluacion/   LOSO · AdaBoost, Random Forest y LDA · ajuste anidado · SHAP
```

| Carpeta | Contenido |
|---|---|
| [`caracteristicas/`](caracteristicas/) | Un script de extracción por señal, cada uno con su README: [`EDA/`](caracteristicas/EDA/), [`ECG/`](caracteristicas/ECG/) y [`RESP/`](caracteristicas/RESP/) |
| [`fusion/`](fusion/) | `fusionar_senales_pecho.py` |
| [`tabla_comun/`](tabla_comun/) | `tabla_comun_EDA_ECG_RESP.csv.gz`, la tabla oficial |
| [`evaluacion/`](evaluacion/) | `comparacion_definitiva_loso.py` y `resultados_definitivos/` |

Todos los comandos de este README se ejecutan desde la raíz del repositorio, después de instalar las dependencias:

```bash
pip install -r requirements.txt
```

---

## 1. Extracción de características

Cada señal del pecho se procesa por separado y se resume en segmentos de 60 s que avanzan cada 0.25 s. Un segmento se conserva si al menos el 80 % de su duración pertenece a una sola condición del protocolo.

| Señal | Características en la tabla común | Responsable |
|---|---|---|
| [Actividad electrodérmica (EDA)](caracteristicas/EDA/) | 6 | Sebastián Peláez Chica |
| [Electrocardiograma (ECG)](caracteristicas/ECG/) | 10 | Santiago Jiménez Acosta |
| [Respiración (RESP)](caracteristicas/RESP/) | 15 | Hamilton Sánchez |

---

## 2. Fusión

`fusion/fusionar_senales_pecho.py` une las tres tablas de características:

1. Cada segmento se asigna al índice más cercano de una rejilla común de 0.25 s. La respiración ancla sus segmentos al inicio de cada tramo, así que se asigna al punto más cercano (desfase máximo medido: 0.124 s).
2. Unión interna por sujeto e índice: solo se conservan los segmentos presentes en las tres señales.
3. Se exige que la etiqueta coincida en las tres señales (en la corrida oficial no hubo ningún desacuerdo).
4. Se excluyen las columnas que delatan la condición del protocolo.

```bash
python pipeline/fusion/fusionar_senales_pecho.py \
    --eda <salida de caracteristicas/EDA>/EDA_v3_pecho_todos.csv \
    --ecg <tabla de características de ECG> \
    --resp <tabla de características de RESP> \
    --salida EDA_ECG_RESP_pecho_fusion.csv
```

La salida tiene 121 852 segmentos con `sujeto`, `t_inicio`, `etiqueta`, `pureza` y 32 características (7 de EDA, 10 de ECG y 15 de RESP).

---

## 3. Tabla común

Va comprimida para no superar el límite recomendado de GitHub. Descomprima `tabla_comun_EDA_ECG_RESP.csv.gz` en la misma carpeta antes de usarla; el `.csv` descomprimido está en `.gitignore`.

| Dato | Valor |
|---|---|
| Archivo descomprimido | `tabla_comun_EDA_ECG_RESP.csv` (51.4 MB) |
| MD5 del `.csv` | `b1c67baa45c6100e64c536f697ae42cc` |
| Filas | 121 852 segmentos de 60 s (15 participantes) |
| Columnas | 35: `sujeto`, `t_inicio`, `etiqueta`, `pureza` y 31 características |
| Clases | reposo 66 859 · estrés 36 279 · diversión 18 714 |

| Señal | Columnas |
|---|---|
| EDA (6) | `chest_scr_mean`, `chest_scr_std`, `chest_scr_min`, `chest_scr_peak_count`, `chest_scr_peak_mean_amp`, `chest_eda_spectral_power_low` |
| ECG (10) | `ecg_mean_hr_bpm`, `ecg_std_hr_bpm`, `ecg_mean_rr_ms`, `ecg_sdnn_ms`, `ecg_rmssd_ms`, `ecg_nn50`, `ecg_pnn50`, `ecg_LF`, `ecg_HF`, `ecg_LF_HF` |
| RESP (15) | `resp_tasa_media`, `resp_tasa_std`, `resp_n_ciclos`, `resp_inhalacion_media`, `resp_inhalacion_std`, `resp_exhalacion_media`, `resp_exhalacion_std`, `resp_IE_media`, `resp_IE_std`, `resp_duracion_ciclo_media`, `resp_duracion_ciclo_std`, `resp_stretch_media`, `resp_stretch_std`, `resp_volumen_rel_media`, `resp_volumen_rel_std` |

`sujeto`, `t_inicio`, `etiqueta` y `pureza` no son predictoras: identifican el segmento y su etiqueta. El MD5 corresponde al archivo oficial; una tabla regenerada puede diferir en la representación decimal de algunos valores sin cambiar su contenido numérico.

---

## 4. Evaluación

`evaluacion/comparacion_definitiva_loso.py` evalúa AdaBoost, Random Forest y LDA con un mismo protocolo:

- **Validación:** dejando un sujeto fuera (LOSO), 15 pliegues.
- **Problema:** binario, estrés frente a reposo y diversión.
- **En cada pliegue:** escalado y poda por correlación (|r| > 0.98) ajustados solo con los 14 sujetos de entrenamiento.
- **Entrenamiento:** 1 de cada 80 segmentos, con 5 desfases distintos (5 repeticiones). La prueba usa todos los segmentos del sujeto apartado.
- **Resultado oficial:** ajuste anidado de hiperparámetros (LOSO interno con los 14 de entrenamiento, 20 candidatos). La configuración fija de cada algoritmo es la referencia.
- **Comparación principal (pre-registrada):** F1 macro por sujeto, prueba exacta de signos con corrección de Holm.
- **Interpretación:** SHAP por permutación sobre la salida de cada modelo.

Antes de entrenar, el script escribe `config_usada.json` con la configuración y su firma; si después cambian la configuración, las versiones o el script, se detiene. También comprueba el MD5 de la tabla, que los tres algoritmos usen exactamente las mismas filas y que la corrida sea determinista.

```bash
python pipeline/evaluacion/comparacion_definitiva_loso.py \
    --tabla pipeline/tabla_comun/EDA_ECG_RESP_pecho_fusion_sin_scl.csv \
    --salida resultados_reproduccion --procesos 4
```

La corrida completa tarda unas 8 h con 4 procesos. Opciones útiles: `--prueba` (versión corta, no es resultado), `--fases` (ejecutar solo algunas fases), `--limite-horas` y `--reanudar-desde` (para entornos con límite de tiempo, como Kaggle).

### Resultados oficiales

[`evaluacion/resultados_definitivos/`](evaluacion/resultados_definitivos/) contiene la corrida oficial del 21 de noviembre de 2026 (Kaggle, 8.3 h, 4 procesos):

| Archivo | Contenido |
|---|---|
| `REPORTE.md` | Reporte completo: controles, métricas, comparaciones, líneas base, SHAP y referencia de WESAD |
| `resumen_metricas.csv` | Métricas por algoritmo y configuración, con dispersión entre semillas y entre sujetos |
| `comparaciones_pareadas.csv` | Comparaciones entre algoritmos y entre configuraciones |
| `metricas_por_sujeto*.csv` | Métricas por participante |
| `matrices_confusion.csv` | Matrices de confusión |
| `predicciones_modelos.csv.gz` | Probabilidad fuera de muestra de cada segmento, por modelo y repetición |
| `shap_*.csv` | Importancia SHAP por característica, grupo y sujeto |
| `lineas_base.csv` | Azar, clase mayoritaria y control de solo tiempo |
| `config_usada.json`, `control.csv`, `log.txt` | Pre-registro, controles y registro de la corrida |
| `figuras/` | F1 por sujeto y SHAP por algoritmo |
