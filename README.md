# Sistema Analítico para la Detección Temprana de Estrés Laboral en Personal de Salud

**Semillero en Procesamiento de Bioseñales · Grupo de Investigación en Automática · Facultad de Ingenierías · Universidad Tecnológica de Pereira**

Detección de estrés a partir de tres señales fisiológicas registradas en el pecho (electrocardiograma, actividad electrodérmica y respiración) con el dataset público [WESAD](https://doi.org/10.1145/3242969.3242985). El proyecto compara tres algoritmos de aprendizaje automático (AdaBoost, Random Forest y análisis discriminante lineal) con un protocolo común, pre-registrado y validado dejando una persona fuera, y presenta los resultados en un aplicativo de divulgación y en un video.

> Herramienta de investigación con datos de laboratorio. No es una herramienta de diagnóstico clínico.

## Resultados principales

Problema binario (estrés frente a no estrés), 15 participantes, validación dejando un sujeto fuera (LOSO), media de 5 repeticiones. Configuración oficial: ajuste anidado de hiperparámetros dentro de cada pliegue.

| Algoritmo | F1 macro | Sensibilidad (estrés detectado) | Especificidad | Falsas alarmas |
|---|---|---|---|---|
| LDA | 0.943 | 0.886 | 0.982 | 1.8 % |
| Random Forest | 0.919 | 0.880 | 0.954 | 4.6 % |
| AdaBoost | 0.904 | 0.885 | 0.932 | 6.8 % |

- Con la prueba pre-registrada (prueba exacta de signos sobre el F1 por sujeto, con corrección de Holm) **ninguna diferencia entre los tres algoritmos es detectable** con 15 participantes. Los tres detectan cerca del 88 % del estrés y se diferencian sobre todo en las falsas alarmas.
- Los valores de Shapley (SHAP) muestran que los tres modelos usan las tres señales, aunque con pesos distintos; la frecuencia cardiaca y la actividad fásica de la EDA aparecen en lo alto en todos.


El reporte completo de la corrida, con controles, intervalos de confianza y comparaciones, está en [`pipeline/evaluacion/resultados_definitivos/REPORTE.md`](pipeline/evaluacion/resultados_definitivos/REPORTE.md).

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| [`datos/`](datos/) | Instrucciones para descargar WESAD (los datos crudos no se incluyen) |
| [`pipeline/`](pipeline/) | Proceso completo: extracción de características por señal, fusión, tabla común de 31 características y evaluación con sus resultados oficiales |
| [`aplicativo/`](aplicativo/) | Aplicativo en Streamlit con simulador y resultados oficiales |
| [`docs/`](docs/) | Informe final, bitácoras por etapa y videos |

## Flujo del proyecto

```
WESAD (.pkl, pecho a 700 Hz)
  └─ pipeline/caracteristicas   EDA (6) · ECG (10) · RESP (15) por segmento de 60 s, paso de 0.25 s
       └─ pipeline/fusion        unión por sujeto y tiempo, misma etiqueta en las tres señales
            └─ pipeline/tabla_comun   121 852 segmentos × 31 características
                 └─ pipeline/evaluacion   LOSO · AdaBoost, Random Forest y LDA · ajuste anidado · SHAP
                      └─ aplicativo   simulador y resultados para el público
```

El detalle de cada paso está en [`pipeline/README.md`](pipeline/README.md).

## Cómo reproducir los resultados

Requiere Python 3.13 (la corrida oficial usó Python 3.13.18 en Kaggle).

```bash
pip install -r requirements.txt
```

**Desde la tabla común (recomendado).** Descomprima `pipeline/tabla_comun/tabla_comun_EDA_ECG_RESP.csv.gz` en la misma carpeta y ejecute:

```bash
python pipeline/evaluacion/comparacion_definitiva_loso.py \
    --tabla pipeline/tabla_comun/tabla_comun_EDA_ECG_RESP.csv \
    --salida resultados_reproduccion --procesos 4
```

El script verifica el MD5 de la tabla, pre-registra la configuración antes de entrenar y genera `REPORTE.md`, las métricas, las predicciones fuera de muestra y las figuras. La corrida completa tarda unas 8 h con 4 procesos; `--prueba` ejecuta una versión corta de comprobación.

**Desde los datos crudos.** Descargue WESAD (ver [`datos/`](datos/)) y siga los pasos de [`pipeline/README.md`](pipeline/README.md).

## Aplicativo

```bash
cd aplicativo
pip install -r requirements.txt
streamlit run app.py
```

En Windows basta con hacer doble clic en `aplicativo/INICIAR_WINDOWS.bat`. Detalles en [`aplicativo/README.md`](aplicativo/README.md).

## Equipo

- **Investigador principal:** Ph. D. Genaro Daza Santacoloma
- **Coinvestigador:** Ing. Jerónimo Quintero Clavijo
- **Estudiantes investigadores:**
  - Santiago Jiménez Acosta: electrocardiograma (ECG) y Random Forest
  - Sebastián Peláez Chica: actividad electrodérmica (EDA) y AdaBoost
  - Hamilton Sánchez: respiración (RESP) y LDA

## Agradecimientos

E.S.E. Salud Pereira · Vicerrectoría de Investigaciones, Innovación y Extensión de la Universidad Tecnológica de Pereira · Grupo de Investigación en Automática.

## Referencia del dataset

P. Schmidt, A. Reiss, R. Duerichen, C. Marberger y K. Van Laerhoven, "Introducing WESAD, a multimodal dataset for wearable stress and affect detection," en *Proc. 20th ACM Int. Conf. Multimodal Interaction (ICMI)*, 2018, pp. 400–408. doi: [10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985)
