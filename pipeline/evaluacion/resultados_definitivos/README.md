# Resultados definitivos

Corrida oficial del 21 de noviembre de 2026 (Kaggle, 8.3 h, 4 procesos), generada por [`comparacion_definitiva_loso.py`](../comparacion_definitiva_loso.py). Evalúa LDA, Random Forest y AdaBoost con validación dejando un sujeto fuera (LOSO, 15 participantes) sobre la tabla común de 121 852 segmentos y 31 características.

**Convenciones que se repiten en los archivos**

- `config`: `oficial` (ajuste anidado de hiperparámetros, el resultado oficial), `fija` (configuración elegida por cada integrante) y `fija_paso8` (configuración fija entrenando con 1 de cada 8 segmentos).
- `semilla`: cada una de las 5 repeticiones, que usan desfases distintos del submuestreo de entrenamiento.
- `media_agrupada`: métrica calculada sobre todos los segmentos de los 15 sujetos. `media_sujetos`: promedio de la métrica de cada sujeto.

## Empieza aquí

| Archivo | Contenido |
|---|---|
| [`REPORTE.md`](REPORTE.md) | Reporte completo de la corrida: pre-registro, controles, métricas, comparaciones, líneas base, SHAP y referencia de WESAD |

## ¿Qué tan bien funcionó cada algoritmo?

| Archivo | Contenido |
|---|---|
| [`resumen_metricas.csv`](resumen_metricas.csv) | Todas las métricas por algoritmo y configuración, con dispersión entre semillas y entre sujetos e IC 95 % |
| [`matrices_confusion.csv`](matrices_confusion.csv) | Matrices de confusión: conteo medio de segmentos y porcentaje por clase real |
| [`metricas_por_semilla.csv`](metricas_por_semilla.csv) | Métricas y matriz de confusión de cada repetición |
| [`metricas_por_sujeto.csv`](metricas_por_sujeto.csv) | Métricas de cada participante (media de las 5 repeticiones y su desviación) |
| [`metricas_por_sujeto_semilla.csv`](metricas_por_sujeto_semilla.csv) | Métricas de cada participante en cada repetición |
| [`varianzas.csv`](varianzas.csv) | Variación de cada métrica entre sujetos y entre semillas, e indicación de cuál se usa para comparar |

## ¿Hay diferencias entre algoritmos?

| Archivo | Contenido |
|---|---|
| [`comparaciones_pareadas.csv`](comparaciones_pareadas.csv) | Comparaciones entre algoritmos y entre configuraciones: diferencia por sujeto, IC 95 %, prueba exacta de signos y corrección de Holm. La comparación pre-registrada tiene `principal = True` |
| [`comparacion_wesad.csv`](comparacion_wesad.csv) | Referencia frente a las cifras del artículo de WESAD (Schmidt et al., 2018), con el mismo algoritmo y con el mejor del artículo |

## ¿Qué tan difícil es el problema?

| Archivo | Contenido |
|---|---|
| [`lineas_base.csv`](lineas_base.csv) | Métricas del azar, la clase mayoritaria y los controles que solo conocen el tiempo de la sesión |
| [`predicciones_lineas_base.csv.gz`](predicciones_lineas_base.csv.gz) | Probabilidad y predicción de cada línea base en cada segmento |

## ¿Qué predijo cada modelo en cada segmento?

| Archivo | Contenido |
|---|---|
| [`predicciones_modelos.csv.gz`](predicciones_modelos.csv.gz) | Probabilidad de estrés fuera de muestra de cada segmento, por algoritmo, configuración y repetición (columnas `p_<algoritmo>_<config>_s<semilla>`). Basta para recalcular cualquier métrica |

## ¿Qué configuración eligió cada algoritmo?

| Archivo | Contenido |
|---|---|
| [`candidatos.csv`](candidatos.csv) | Los 20 candidatos de hiperparámetros de cada algoritmo; el candidato 0 es la configuración fija |
| [`puntajes_internos.csv`](puntajes_internos.csv) | F1 interno de cada candidato en cada pliegue (validación interna con los 14 sujetos de entrenamiento) |
| [`hiperparametros_elegidos.csv`](hiperparametros_elegidos.csv) | Candidato elegido en cada pliegue, su F1 interno frente al de la configuración fija y si coincidió con ella |

## ¿En qué se apoya cada modelo? (SHAP)

Hay un archivo por algoritmo (`adaboost`, `lda`, `rf`) en cada fila marcada con `*`.

| Archivo | Contenido |
|---|---|
| [`shap_grupos_adaboost.csv`](shap_grupos_adaboost.csv) · [`lda`](shap_grupos_lda.csv) · [`rf`](shap_grupos_rf.csv) * | Porcentaje de la importancia por señal (ECG, EDA y respiración), con IC 95 % |
| [`shap_importancia_adaboost.csv`](shap_importancia_adaboost.csv) · [`lda`](shap_importancia_lda.csv) · [`rf`](shap_importancia_rf.csv) * | Importancia de cada característica: valor SHAP medio, puesto, IC 95 %, probabilidad de estar entre las 5 primeras y porcentaje del total |
| [`shap_direccion_adaboost.csv`](shap_direccion_adaboost.csv) · [`lda`](shap_direccion_lda.csv) · [`rf`](shap_direccion_rf.csv) * | Dirección del efecto de cada característica (si un valor alto empuja hacia más o menos estrés) y en cuántos sujetos se cumple |
| [`shap_por_sujeto_adaboost.csv`](shap_por_sujeto_adaboost.csv) · [`lda`](shap_por_sujeto_lda.csv) · [`rf`](shap_por_sujeto_rf.csv) * | Importancia de cada característica en cada participante |
| [`shap_consistencia_adaboost.csv`](shap_consistencia_adaboost.csv) · [`lda`](shap_consistencia_lda.csv) · [`rf`](shap_consistencia_rf.csv) * | Qué tanto se parece el ranking de importancia de cada participante al del resto |
| [`shap_estabilidad.csv`](shap_estabilidad.csv) | Estabilidad del ranking entre repeticiones y verificaciones de aditividad y determinismo |
| [`shap_comparacion_algoritmos.csv`](shap_comparacion_algoritmos.csv) | Concordancia de los rankings entre algoritmos y diferencias en el peso de cada señal |

## ¿Se puede confiar en la corrida?

| Archivo | Contenido |
|---|---|
| [`config_usada.json`](config_usada.json) | Pre-registro: configuración completa, fecha y firma, escritos antes de entrenar |
| [`control.csv`](control.csv) | Resultado de cada control automático (integridad de la tabla, LOSO estricto, determinismo, mismas filas en los tres algoritmos, SHAP) |
| [`fase0_control.json`](fase0_control.json) | Reproducción del resultado previo de AdaBoost antes de iniciar la corrida |
| [`huellas_pliegues.csv`](huellas_pliegues.csv) | Huella de las filas de entrenamiento y prueba de cada pliegue y repetición |
| [`huellas_por_tarea.csv`](huellas_por_tarea.csv) | Huella, número de columnas, duración y procesador de cada entrenamiento, para comprobar que los tres algoritmos usaron las mismas filas |
| [`sesiones.json`](sesiones.json) | Sesiones de ejecución: inicio, MD5 del script y argumentos |
| [`tiempos_fases.csv`](tiempos_fases.csv) | Duración de cada fase de la corrida |
| [`log.txt`](log.txt) | Registro completo de la ejecución |

## Figuras

| Archivo | Contenido |
|---|---|
| [`figuras/f1_por_sujeto_oficial.png`](figuras/f1_por_sujeto_oficial.png) | F1 macro por participante de los tres modelos oficiales |
| [`figuras/shap_grupos_algoritmos.png`](figuras/shap_grupos_algoritmos.png) | Importancia SHAP por señal en los tres algoritmos |
| [`figuras/shap_top15_adaboost.png`](figuras/shap_top15_adaboost.png) · [`lda`](figuras/shap_top15_lda.png) · [`rf`](figuras/shap_top15_rf.png) | Las 15 características más importantes de cada algoritmo |