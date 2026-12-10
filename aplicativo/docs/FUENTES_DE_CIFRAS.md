# Fuentes de las cifras del aplicativo

Todas las cifras que muestra el aplicativo provienen de la corrida definitiva del 21 de noviembre de 2026 (`pipeline/evaluacion/resultados_definitivos`) y de los análisis de cuestionarios del proyecto. Este documento es la referencia contra la que `tests/verificar_cifras.py` comprueba que cada número escrito en las páginas tenga fuente.

## 1. Fuentes (solo lectura, rutas relativas a la raíz del repositorio)

| Qué | Ruta | Notas |
|---|---|---|
| Resultados oficiales | `pipeline/evaluacion/resultados_definitivos/` | Ver §1.1 |
| Tabla de 31 características | `pipeline/tabla_comun/EDA_ECG_RESP_pecho_fusion_sin_scl.csv` (descomprimir el `.csv.gz`) | 121 852 filas. MD5 `b1c67baa45c6100e64c536f697ae42cc` |
| Señales crudas WESAD | `datos/WESAD/S{n}/S{n}.pkl` | S2–S17 sin S12. Solo para regenerar `data/senales` |

### 1.1 Archivos de `resultados_definitivos` que usa la app

| Archivo | Columnas clave | Filtro |
|---|---|---|
| `predicciones_modelos.csv.gz` | `sujeto, t_inicio, etiqueta, y_estres, p_{adaboost,rf,lda}_oficial_s{0..4}` | 121 852 ventanas. Las columnas `_fija_` y `_fija_paso8_` no se usan |
| `resumen_metricas.csv` | `modelo, config, metrica, media_agrupada, ic95_sujetos_inf, ic95_sujetos_sup, std_entre_sujetos, std_entre_semillas` | `config == "oficial"` |
| `matrices_confusion.csv` | `modelo, config, real, predicho, conteo_medio, pct_fila` | `config == "oficial"` |
| `metricas_por_sujeto.csv` | `modelo, config, sujeto, f1_macro, recall_estres, especificidad, precision_estres, …` | `config == "oficial"` |
| `comparaciones_pareadas.csv` | `familia, a, b, metrica, dif_media_sujetos, ic95_inf, ic95_sup, p_holm, detectable_holm_0.05` | `familia == "principal"`, `metrica == "f1_macro"` |
| `shap_importancia_{adaboost,rf,lda}.csv` | `caracteristica, grupo, pct_total, rango, ic95_inf, ic95_sup` | — |
| `shap_grupos_{adaboost,rf,lda}.csv` | `grupo` (`ECG`, `EDA_pecho`, `RESP`), `pct, ic95_inf, ic95_sup, n_columnas` | — |
| `comparacion_wesad.csv` | `algoritmo, config, f1_nuestro, f1_paper_mismo_alg, …` | `config == "oficial"` |

Nombres de modelo en los archivos: `adaboost`, `rf`, `lda`. En la app se muestran como **AdaBoost**, **Random Forest** y **LDA**.

Etiquetas: 1 = reposo (baseline), 2 = estrés (TSST), 3 = diversión. Problema binario: `y_estres = 1` si la etiqueta es 2; reposo y diversión son "no estrés".

## 2. Las 31 características

Nombres clínicos que usa el aplicativo. Las unidades marcadas con * dependen de la definición del script de extracción de cada señal.

### ECG (10)
| Columna | Nombre en la app | Unidad |
|---|---|---|
| `ecg_mean_hr_bpm` | Frecuencia cardíaca media | lpm |
| `ecg_std_hr_bpm` | Variación de la frecuencia cardíaca | lpm |
| `ecg_mean_rr_ms` | Intervalo RR medio | ms |
| `ecg_sdnn_ms` | SDNN (variabilidad global) | ms |
| `ecg_rmssd_ms` | RMSSD (variabilidad latido a latido) | ms |
| `ecg_nn50` | NN50 | intervalos |
| `ecg_pnn50` | pNN50 | % |
| `ecg_LF` | Potencia de baja frecuencia (LF) | |
| `ecg_HF` | Potencia de alta frecuencia (HF) | |
| `ecg_LF_HF` | Cociente LF/HF | — |

### EDA de pecho (6)
| Columna | Nombre en la app | Unidad |
|---|---|---|
| `chest_scr_mean` | Componente fásica media (SCR) | µS |
| `chest_scr_std` | Variación de la componente fásica | µS |
| `chest_scr_min` | Mínimo de la componente fásica | µS |
| `chest_scr_peak_count` | Número de respuestas electrodérmicas | respuestas por minuto |
| `chest_scr_peak_mean_amp` | Amplitud media de las respuestas | µS |
| `chest_eda_spectral_power_low` | Potencia de baja frecuencia de la EDA (< 0.5 Hz) | |

`chest_scl_mean` (nivel tónico) **no** forma parte de las 31 oficiales y no se muestra.

### RESP (15)
| Columna | Nombre en la app | Unidad |
|---|---|---|
| `resp_tasa_media` | Frecuencia respiratoria media | rpm |
| `resp_tasa_std` | Variación de la frecuencia respiratoria | rpm |
| `resp_n_ciclos` | Número de ciclos respiratorios | ciclos por minuto |
| `resp_inhalacion_media` | Duración media de la inspiración | s |
| `resp_inhalacion_std` | Variación de la inspiración | s |
| `resp_exhalacion_media` | Duración media de la espiración | s |
| `resp_exhalacion_std` | Variación de la espiración | s |
| `resp_IE_media` | Relación inspiración/espiración (I:E) | — |
| `resp_IE_std` | Variación de la relación I:E | — |
| `resp_duracion_ciclo_media` | Duración media del ciclo | s |
| `resp_duracion_ciclo_std` | Variación de la duración del ciclo | s |
| `resp_stretch_media` | Amplitud media de la expansión torácica | |
| `resp_stretch_std` | Variación de la expansión torácica | |
| `resp_volumen_rel_media` | Volumen corriente relativo medio | relativo |
| `resp_volumen_rel_std` | Variación del volumen relativo | relativo |

## 3. Datos del método (Metodología)

| Paso | Dato |
|---|---|
| Adquisición | WESAD, 15 participantes (S2–S17 sin S12). Banda de pecho RespiBAN: ECG, EDA y RESP a 700 Hz |
| Etiquetas | Vienen del protocolo del estudio, no de cuestionarios. Reposo ≈ 19–20 min, estrés (TSST) ≈ 10–11 min, diversión ≈ 6 min. Dos órdenes de protocolo: reposo → diversión → meditación → estrés → meditación (8 sujetos) y reposo → estrés → meditación → diversión → meditación (7 sujetos) |
| Preprocesamiento | Filtrado y control de calidad de cada señal (artefactos en EDA). No se detalla en la app |
| Ventanas | 60 s con desplazamiento de 0.25 s. Se conservan las ventanas con ≥ 80 % de una sola condición |
| Características | 31 por ventana: ECG 10, EDA 6 y RESP 15 |
| Selección | Se eliminan variables casi duplicadas (correlación \|r\| > 0.98), calculada solo con los participantes de entrenamiento |
| Modelos | AdaBoost, Random Forest y LDA. Configuración elegida por **ajuste anidado** (20 candidatos, validación interna dejando una persona fuera), solo con los 14 de entrenamiento. Normalización ajustada solo con entrenamiento. Corte de decisión 0.5 |
| Entrenamiento | 1 de cada 80 ventanas, repetido 5 veces con desfases distintos (5 repeticiones) |
| Validación | LOSO: 15 vueltas; en cada una se entrena con 14 participantes y se evalúa con el que quedó fuera |
| Interpretación | SHAP por permutación, con el mismo método para los tres modelos |

## 4. Cifras oficiales (config "oficial", media de 5 repeticiones)

### 4.1 Métricas
| Métrica | AdaBoost | Random Forest | LDA |
|---|---|---|---|
| F1 macro (principal) | 0.9039 | 0.9186 | 0.9432 |
| F1 macro por sujeto [IC 95 %] | 0.896 [0.830, 0.947] | 0.915 [0.865, 0.955] | 0.935 [0.877, 0.981] |
| Exactitud | 0.9184 | 0.9321 | 0.9535 |
| Sensibilidad (recall de estrés) | 0.8854 | 0.8798 | 0.8861 |
| Especificidad | 0.9324 | 0.9543 | 0.9821 |
| Valor predictivo positivo (precisión de estrés) | 0.8489 | 0.8909 | 0.9544 |
| AUC-ROC | 0.9684 | 0.9776 | 0.9882 |

**Comparación entre modelos** (diferencia de F1 por sujeto, prueba de signos con corrección de Holm): AdaBoost − RF −0.018 (p Holm 0.380); AdaBoost − LDA −0.039 (0.163); RF − LDA −0.020 (0.380). **Ninguna diferencia es detectable.**

### 4.2 Matrices de confusión (ventanas, media de 5 repeticiones)
| Modelo | VN (no estrés → no estrés) | FP (falsa alarma) | FN (estrés no detectado) | VP (estrés detectado) |
|---|---|---|---|---|
| AdaBoost | 79 791.0 | 5 782.0 | 4 156.0 | 32 123.0 |
| Random Forest | 81 663.0 | 3 910.0 | 4 360.4 | 31 918.6 |
| LDA | 84 038.4 | 1 534.6 | 4 132.6 | 32 146.4 |

Totales: 85 573 ventanas de no estrés y 36 279 de estrés. Falsas alarmas: 6.8 % (AdaBoost), 4.6 % (RF) y 1.8 % (LDA).

### 4.3 F1 macro por participante (oficial)
| Sujeto | AdaBoost | RF | LDA |
|---|---|---|---|
| S2 | 0.788 | 0.817 | 0.737 |
| S3 | 0.963 | 0.966 | 0.931 |
| S4 | 1.000 | 1.000 | 1.000 |
| S5 | 0.883 | 0.980 | 0.994 |
| S6 | 0.995 | 0.988 | 0.991 |
| S7 | 1.000 | 0.988 | 1.000 |
| S8 | 0.889 | 0.923 | 0.852 |
| S9 | 0.939 | 0.918 | 0.985 |
| S10 | 0.802 | 0.953 | 0.995 |
| S11 | 0.959 | 0.926 | 0.964 |
| S13 | 0.788 | 0.830 | 0.927 |
| S14 | 0.920 | 0.921 | 0.997 |
| S15 | 0.558 | 0.665 | 0.665 |
| S16 | 0.991 | 0.981 | 0.998 |
| S17 | 0.965 | 0.862 | 0.988 |

### 4.4 SHAP: aporte por señal (% de la importancia total del modelo)
| Señal | AdaBoost | Random Forest | LDA |
|---|---|---|---|
| ECG (10 variables) | 42.4 % | 28.3 % | 43.5 % |
| EDA (6) | 31.6 % | 33.5 % | 24.5 % |
| RESP (15) | 26.1 % | 38.2 % | 32.0 % |

Top 3 por modelo:
- AdaBoost: intervalo RR medio (13.2 %), frecuencia cardíaca media (13.0 %), mínimo de la componente fásica (10.4 %).
- RF: frecuencia cardíaca media (9.8 %), intervalo RR medio (9.7 %), componente fásica media (8.4 %).
- LDA: número de respuestas electrodérmicas (14.0 %), frecuencia cardíaca media (10.9 %), SDNN (7.0 %).

El ranking completo está en `pipeline/evaluacion/resultados_definitivos/shap_importancia_*.csv`.

### 4.5 Referencia publicada (Schmidt et al., 2018, tabla 4, binario, señales de pecho)
F1 macro del artículo con el mismo algoritmo: AdaBoost 87.11 %, RF 90.44 %, LDA 91.47 %. Nuestros oficiales: 90.39 %, 91.86 % y 94.32 %. **No son estrictamente comparables** (el artículo usa más señales, como EMG y temperatura, y otras ventanas y preprocesamiento). Se presenta como referencia, nunca como superación.

## 5. Cuestionarios (pruebas hechas con AdaBoost)

- **Instrumentos:** después de cada condición, los participantes respondieron PANAS (afecto positivo y negativo), STAI (ansiedad, versión de 6 ítems) y SAM (valencia y activación). Tras el estrés también respondieron el SSSQ.
- **Como entrada del modelo:** se añadió el cuestionario del reposo (único previo a las condiciones emocionales) como información fija de cada persona. **No mejoró:** F1 −0.008, IC 95 % [−0.024, +0.006]. El resultado real quedó en medio de 10 controles con cuestionarios barajados entre personas.
- **Como validación:** **los 15 de 15 participantes reportaron más ansiedad (STAI) durante el estrés.**

| Condición | STAI promedio | Probabilidad media de estrés del modelo |
|---|---|---|
| Reposo | 1.80 | 0.18 |
| Diversión | 1.54 | 0.24 |
| Estrés (TSST) | 3.09 | 0.74 |

- Dentro de cada persona, el modelo y el cuestionario se ordenan igual entre condiciones (STAI ρ = 0.66). Esa concordancia desaparece si se quita la condición de estrés.
- **Reporte frente a cuerpo:** S15 y S2 reportaron un aumento de ansiedad comparable al resto, pero la probabilidad media de estrés del modelo durante su TSST fue de 0.30 y 0.46 (el resto, entre 0.69 y 0.86). Es una hipótesis de disociación, no un hecho probado.

## 6. Identidad

- **Nombre oficial:** Sistema Analítico para la Detección Temprana de Estrés Laboral en Personal de Salud.
- **Línea institucional:** Semillero en Procesamiento de Bioseñales · Grupo de Investigación en Automática · Facultad de Ingenierías · Universidad Tecnológica de Pereira.
- **Colores de las señales** (los mismos del video): ECG teal `#35E0B8`, EDA ámbar `#F5B83D`, RESP azul `#5CB8FF`, estrés coral `#FF6B57`, fondo petróleo `#08161F`–`#0C2431`. Tipografía Inter.
