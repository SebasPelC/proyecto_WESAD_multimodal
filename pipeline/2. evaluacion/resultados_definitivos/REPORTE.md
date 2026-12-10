# REPORTE autogenerado — comparación definitiva AdaBoost / Random Forest / LDA (LOSO)

Generado: 2026-11-21T08:32:42 · Script: `comparacion_definitiva_loso.py` (MD5 `60729f885bdbf075fdcf404fdb9579d6`) · Tabla: `EDA_ECG_RESP_pecho_fusion_sin_scl.csv` (MD5 `b1c67baa45c6100e64c536f697ae42cc`)

Etiquetas: [RESULTADO] medido por este script; [DECISIÓN] fijado en el pre-registro; [LIMITACIÓN]; [PAPER] cifra de Schmidt et al. (2018).

## 1. Pre-registro [DECISIÓN]

- Fecha del pre-registro: 2026-11-21T00:16:49 · firma `17321e145e51d995`.
- Resultado **oficial** de cada algoritmo: ajuste anidado dentro de cada pliegue. **Referencia**: configuración fija. **Secundario**: fija con submuestreo 1/8.
- Comparación principal: **F1 macro por sujeto**, oficial contra oficial, en AdaBoost–RF, AdaBoost–LDA y RF–LDA; prueba exacta de signos con Holm; IC 95 % bootstrap de sujetos.
- Varianza oficial para comparar: **entre sujetos**. Se reportan todos los resultados.

## 2. Controles

| control | valor | esperado | estado | detalle |
|---|---|---|---|---|
| md5_tabla | b1c67baa45c6100e64c536f697ae42cc | b1c67baa45c6100e64c536f697ae42cc | OK |  |
| tabla_forma | (121852, 35) | (121852, 35) | OK |  |
| tabla_conteo_etiquetas | {1: 66859, 2: 36279, 3: 18714} | {1: 66859, 2: 36279, 3: 18714} | OK |  |
| tabla_sujetos_en_orden_loso | S10,S11,S13,S14,S15,S16,S17,S2,S3,S4,S5,S6,S7,S8,S9 | S10,S11,S13,S14,S15,S16,S17,S2,S3,S4,S5,S6,S7,S8,S9 | OK |  |
| tabla_columnas_predictoras | 31 en orden de tabla | 31 esperadas | OK |  |
| tabla_columnas_no_predictoras | sujeto,t_inicio,etiqueta,pureza | sujeto,t_inicio,etiqueta,pureza | OK |  |
| tabla_nan_en_predictoras | 0 | 0 | OK |  |
| tabla_duplicados_sujeto_t_inicio | 0 | 0 | OK |  |
| tabla_loso_estricto | ningún sujeto de prueba en su entrenamiento | nunca | OK |  |
| reproduccion_doc21_adaboost_fija | {"accuracy": 0.9283, "f1_macro": 0.9153, "recall_estres": 0.9011, "auc_roc": 0.9755} | {"accuracy": 0.9283, "f1_macro": 0.9153, "recall_estres": 0.9011, "auc_roc": 0.9755} | OK | tolerancia 0.003 |
| determinismo_adaboost_candidato0_anidado_vs_fija | 0.00e+00 | 0 | OK | el candidato 0 reentrenado en la fase 3 debe dar exactamente las mismas probabilidades |
| determinismo_rf_candidato0_anidado_vs_fija | 0.00e+00 | 0 | OK | el candidato 0 reentrenado en la fase 3 debe dar exactamente las mismas probabilidades |
| determinismo_lda_candidato0_anidado_vs_fija | 0.00e+00 | 0 | OK | el candidato 0 reentrenado en la fase 3 debe dar exactamente las mismas probabilidades |
| cobertura_ventanas_prueba | 0 | 0 | OK | ventanas sin predicción, sumadas en 19 configuraciones (cada ventana se predice exactamente una vez por semilla) |
| coherencia_prediccion_vs_p | 0 | 0 | OK | predicción = (p > 0.5) en los 9 modelos: las probabilidades guardadas bastan para reanalizar |
| cpu_unica_en_todas_las_tareas | Intel(R) Xeon(R) CPU @ 2.20GHz | un solo modelo de CPU | OK | si hubo sesiones en CPU distintas, la igualdad exacta entre ramas puede romperse por redondeo (efecto medido ~0.001 de F1); los resultados siguen siendo válidos, pero se declara |
| huellas_iguales_en_todas_las_ramas | 675/675 | 675/675 | OK | mismas filas de entrenamiento y prueba por pliegue y semilla en los 3 algoritmos |
| sujeto_semilla_con_prediccion_constante | 0 | informativo | NO EVALUABLE | en esos casos MCC = 0 por definición de scikit-learn |
| reproduccion_solo_tiempo_t_segundos_prof3_f1 | 0.9571 | 0.9571 | OK | control_tiempo.py (doc 19); es una línea base, no un modelo |
| reproduccion_solo_tiempo_t_fraccion_sesion_prof3_f1 | 0.8354 | 0.8354 | OK | control_tiempo.py (doc 19); es una línea base, no un modelo |
| shap_aditividad_adaboost | 8.01e-04 | ~0 (< 1e-2) | OK | base + suma(SHAP) = salida explicada |
| shap_determinismo_adaboost | 0.00e+00 | 0 | OK | el modelo reentrenado para SHAP = el de la fase 3 |
| shap_aditividad_rf | 1.10e-02 | ~0 (< 1e-2) | FALLA | base + suma(SHAP) = salida explicada |
| shap_determinismo_rf | 0.00e+00 | 0 | OK | el modelo reentrenado para SHAP = el de la fase 3 |
| shap_rf_fraccion_p_0_o_1 | 0.180 | informativo | NO EVALUABLE | ventanas explicadas con P(estrés) cruda exactamente 0 o 1; el suavizado (p·300+0.5)/301 acota su log-odds en ±6.4 sin crear zonas planas |
| shap_aditividad_lda | 1.36e-07 | ~0 (< 1e-2) | OK | base + suma(SHAP) = salida explicada |
| shap_determinismo_lda | 0.00e+00 | 0 | OK | el modelo reentrenado para SHAP = el de la fase 3 |
| script_igual_al_preregistro | 60729f885bdbf075fdcf404fdb9579d6 | 60729f885bdbf075fdcf404fdb9579d6 | OK |  |
| versiones_vs_referencia | iguales | iguales | OK | solo advertencia; el control de reproducción es el que decide |

## 3. Resultados principales [RESULTADO]

Agrupada = métrica sobre todas las ventanas de prueba de una semilla, media de las semillas (± std entre semillas). Por sujeto = media de las 15 métricas por sujeto [IC 95 % bootstrap] y su std entre sujetos (varianza oficial).

### f1_macro (MÉTRICA PRINCIPAL)

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.9153 ± 0.0067 | 0.9095 [0.8525, 0.9525] | 0.1012 | 0.631–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9201 ± 0.0130 | 0.9132 [0.8564, 0.9563] | 0.1032 | 0.614–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.9039 ± 0.0163 | 0.8961 [0.8295, 0.9474] | 0.1203 | 0.558–1.000 |
| rf | fija | REFERENCIA (fija) | 0.8736 ± 0.0013 | 0.8731 [0.8211, 0.9156] | 0.0965 | 0.651–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9146 ± 0.0033 | 0.9129 [0.8623, 0.9537] | 0.0931 | 0.674–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.9186 ± 0.0018 | 0.9145 [0.8654, 0.9546] | 0.0899 | 0.665–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9390 ± 0.0010 | 0.9320 [0.8784, 0.9759] | 0.0979 | 0.702–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9396 ± 0.0002 | 0.9328 [0.8799, 0.9762] | 0.0969 | 0.709–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9432 ± 0.0008 | 0.9349 [0.8771, 0.9808] | 0.1041 | 0.665–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.4785 ± 0.0012 | 0.4784 [0.4769, 0.4801] | 0.0034 | 0.472–0.484 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.4125 | 0.4126 [0.4107, 0.4141] | 0.0034 | 0.406–0.417 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9571 | 0.9585 [0.9315, 0.9815] | 0.0509 | 0.856–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9582 ± 0.0015 | 0.9596 [0.9321, 0.9825] | 0.0513 | 0.854–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9519 | 0.9531 [0.9244, 0.9783] | 0.0545 | 0.856–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9562 ± 0.0017 | 0.9574 [0.9302, 0.9803] | 0.0504 | 0.859–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.8354 | 0.8353 [0.8327, 0.8379] | 0.0054 | 0.824–0.844 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.8344 ± 0.0003 | 0.8342 [0.8317, 0.8367] | 0.0052 | 0.825–0.842 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.8312 | 0.8309 [0.8223, 0.8375] | 0.0164 | 0.779–0.844 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.8250 ± 0.0012 | 0.8244 [0.8125, 0.8341] | 0.0224 | 0.770–0.842 |

### balanced_accuracy

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.9205 ± 0.0053 | 0.9202 [0.8625, 0.9631] | 0.1040 | 0.626–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9235 ± 0.0090 | 0.9232 [0.8645, 0.9673] | 0.1065 | 0.615–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.9089 ± 0.0113 | 0.9089 [0.8446, 0.9584] | 0.1164 | 0.580–1.000 |
| rf | fija | REFERENCIA (fija) | 0.8933 ± 0.0026 | 0.8954 [0.8452, 0.9327] | 0.0875 | 0.657–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9247 ± 0.0027 | 0.9255 [0.8756, 0.9631] | 0.0897 | 0.658–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.9171 ± 0.0022 | 0.9178 [0.8659, 0.9594] | 0.0959 | 0.651–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9337 ± 0.0012 | 0.9327 [0.8746, 0.9811] | 0.1068 | 0.679–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9346 ± 0.0002 | 0.9335 [0.8758, 0.9817] | 0.1061 | 0.685–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9341 ± 0.0011 | 0.9332 [0.8715, 0.9832] | 0.1115 | 0.650–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.4998 ± 0.0013 | 0.4998 [0.4981, 0.5014] | 0.0034 | 0.493–0.504 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.5000 | 0.5000 [0.5000, 0.5000] | 0.0000 | 0.500–0.500 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9709 | 0.9710 [0.9525, 0.9868] | 0.0350 | 0.907–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9715 ± 0.0012 | 0.9715 [0.9523, 0.9876] | 0.0357 | 0.904–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9632 | 0.9633 [0.9409, 0.9824] | 0.0432 | 0.869–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9674 ± 0.0013 | 0.9675 [0.9474, 0.9846] | 0.0376 | 0.897–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.8897 | 0.8896 [0.8875, 0.8911] | 0.0040 | 0.876–0.892 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.8881 ± 0.0005 | 0.8881 [0.8862, 0.8897] | 0.0038 | 0.877–0.892 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.8836 | 0.8833 [0.8728, 0.8910] | 0.0212 | 0.813–0.892 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.8727 ± 0.0019 | 0.8723 [0.8566, 0.8841] | 0.0286 | 0.802–0.891 |

### mcc

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.8311 ± 0.0132 | 0.8456 [0.7572, 0.9151] | 0.1576 | 0.436–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8406 ± 0.0252 | 0.8528 [0.7647, 0.9225] | 0.1597 | 0.414–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.8085 ± 0.0315 | 0.8278 [0.7265, 0.9074] | 0.1827 | 0.337–1.000 |
| rf | fija | REFERENCIA (fija) | 0.7537 ± 0.0032 | 0.7761 [0.6935, 0.8458] | 0.1530 | 0.423–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8308 ± 0.0064 | 0.8456 [0.7628, 0.9133] | 0.1528 | 0.448–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.8371 ± 0.0036 | 0.8460 [0.7607, 0.9154] | 0.1542 | 0.423–1.000 |
| lda | fija | REFERENCIA (fija) | 0.8784 ± 0.0020 | 0.8760 [0.7856, 0.9532] | 0.1702 | 0.479–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8797 ± 0.0004 | 0.8773 [0.7867, 0.9540] | 0.1693 | 0.476–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.8876 ± 0.0016 | 0.8880 [0.7974, 0.9630] | 0.1675 | 0.480–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | -0.0004 ± 0.0025 | -0.0003 [-0.0034, 0.0025] | 0.0062 | -0.013–0.008 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.0000 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.000–0.000 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9167 | 0.9231 [0.8744, 0.9649] | 0.0921 | 0.747–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9187 ± 0.0029 | 0.9248 [0.8743, 0.9667] | 0.0934 | 0.741–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9055 | 0.9120 [0.8598, 0.9579] | 0.1011 | 0.727–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9141 ± 0.0033 | 0.9194 [0.8697, 0.9622] | 0.0936 | 0.746–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.7162 | 0.7160 [0.7111, 0.7206] | 0.0100 | 0.689–0.730 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.7135 ± 0.0009 | 0.7133 [0.7088, 0.7176] | 0.0093 | 0.691–0.725 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.7055 | 0.7051 [0.6851, 0.7198] | 0.0383 | 0.581–0.729 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.6873 ± 0.0032 | 0.6866 [0.6590, 0.7084] | 0.0514 | 0.562–0.723 |

### auc_roc

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.9755 ± 0.0020 | 0.9911 [0.9798, 0.9982] | 0.0194 | 0.924–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9752 ± 0.0013 | 0.9904 [0.9764, 0.9986] | 0.0255 | 0.900–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.9684 ± 0.0016 | 0.9922 [0.9833, 0.9979] | 0.0151 | 0.941–1.000 |
| rf | fija | REFERENCIA (fija) | 0.9704 ± 0.0004 | 0.9795 [0.9620, 0.9931] | 0.0322 | 0.881–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9774 ± 0.0008 | 0.9883 [0.9756, 0.9972] | 0.0229 | 0.913–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.9776 ± 0.0007 | 0.9877 [0.9740, 0.9967] | 0.0241 | 0.907–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9844 ± 0.0010 | 0.9869 [0.9760, 0.9959] | 0.0206 | 0.944–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9847 ± 0.0001 | 0.9871 [0.9765, 0.9960] | 0.0202 | 0.944–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9882 ± 0.0002 | 0.9931 [0.9855, 0.9993] | 0.0141 | 0.954–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.4998 ± 0.0016 | 0.4998 [0.4984, 0.5013] | 0.0030 | 0.495–0.505 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.5000 | 0.5000 [0.5000, 0.5000] | 0.0000 | 0.500–0.500 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9842 | 0.9863 [0.9715, 0.9975] | 0.0267 | 0.909–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9814 ± 0.0004 | 0.9829 [0.9661, 0.9955] | 0.0302 | 0.896–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9917 | 0.9886 [0.9765, 0.9976] | 0.0221 | 0.921–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9813 ± 0.0007 | 0.9788 [0.9624, 0.9916] | 0.0298 | 0.894–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.8949 | 0.8929 [0.8797, 0.9044] | 0.0249 | 0.829–0.922 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.8922 ± 0.0025 | 0.8917 [0.8803, 0.9018] | 0.0217 | 0.834–0.918 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.9009 | 0.8992 [0.8868, 0.9098] | 0.0233 | 0.843–0.926 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.8913 ± 0.0026 | 0.8903 [0.8752, 0.9037] | 0.0286 | 0.824–0.917 |

### auc_pr

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.9595 ± 0.0024 | 0.9809 [0.9577, 0.9956] | 0.0393 | 0.846–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9599 ± 0.0021 | 0.9807 [0.9532, 0.9969] | 0.0495 | 0.805–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.9499 ± 0.0041 | 0.9829 [0.9629, 0.9955] | 0.0344 | 0.864–1.000 |
| rf | fija | REFERENCIA (fija) | 0.9402 ± 0.0012 | 0.9533 [0.9178, 0.9837] | 0.0676 | 0.781–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9588 ± 0.0014 | 0.9747 [0.9476, 0.9936] | 0.0485 | 0.817–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.9577 ± 0.0011 | 0.9730 [0.9444, 0.9925] | 0.0504 | 0.809–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9727 ± 0.0007 | 0.9710 [0.9449, 0.9914] | 0.0485 | 0.829–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9732 ± 0.0001 | 0.9712 [0.9446, 0.9915] | 0.0487 | 0.827–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9773 ± 0.0002 | 0.9856 [0.9702, 0.9984] | 0.0283 | 0.913–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.2976 ± 0.0007 | 0.2981 [0.2938, 0.3034] | 0.0096 | 0.285–0.318 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.2977 | 0.2976 [0.2931, 0.3029] | 0.0099 | 0.286–0.317 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9185 | 0.9507 [0.9023, 0.9900] | 0.0895 | 0.724–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9080 ± 0.0014 | 0.9449 [0.8937, 0.9861] | 0.0940 | 0.709–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9772 | 0.9694 [0.9365, 0.9939] | 0.0612 | 0.782–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9532 ± 0.0017 | 0.9494 [0.9110, 0.9787] | 0.0705 | 0.750–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.7985 | 0.8176 [0.7979, 0.8381] | 0.0416 | 0.734–0.883 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.7824 ± 0.0145 | 0.8144 [0.7959, 0.8341] | 0.0398 | 0.742–0.881 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.8110 | 0.8257 [0.7998, 0.8493] | 0.0500 | 0.702–0.882 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.7926 ± 0.0058 | 0.8145 [0.7892, 0.8391] | 0.0502 | 0.703–0.875 |

### recall_estres

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.9011 ± 0.0055 | 0.9001 [0.7777, 0.9931] | 0.2218 | 0.253–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9011 ± 0.0033 | 0.9002 [0.7747, 0.9940] | 0.2272 | 0.229–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.8854 ± 0.0064 | 0.8849 [0.7457, 0.9905] | 0.2449 | 0.160–1.000 |
| rf | fija | REFERENCIA (fija) | 0.9034 ± 0.0080 | 0.9071 [0.8092, 0.9749] | 0.1735 | 0.354–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9192 ± 0.0022 | 0.9204 [0.8218, 0.9881] | 0.1770 | 0.338–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.8798 ± 0.0048 | 0.8809 [0.7759, 0.9673] | 0.1986 | 0.332–1.000 |
| lda | fija | REFERENCIA (fija) | 0.8946 ± 0.0025 | 0.8926 [0.7759, 0.9848] | 0.2079 | 0.358–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8962 ± 0.0005 | 0.8941 [0.7790, 0.9856] | 0.2065 | 0.369–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.8861 ± 0.0023 | 0.8843 [0.7590, 0.9819] | 0.2242 | 0.301–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.4996 ± 0.0022 | 0.4996 [0.4970, 0.5022] | 0.0055 | 0.489–0.506 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.0000 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.000–0.000 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9904 | 0.9902 [0.9779, 0.9998] | 0.0237 | 0.912–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9899 ± 0.0017 | 0.9897 [0.9783, 0.9979] | 0.0212 | 0.921–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9741 | 0.9741 [0.9449, 0.9998] | 0.0551 | 0.829–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9796 ± 0.0016 | 0.9795 [0.9616, 0.9941] | 0.0347 | 0.884–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.9980 | 0.9980 [0.9940, 1.0000] | 0.0078 | 0.970–1.000 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.9949 ± 0.0010 | 0.9949 [0.9913, 0.9977] | 0.0071 | 0.972–1.000 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.9857 | 0.9853 [0.9646, 0.9997] | 0.0418 | 0.845–1.000 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.9602 ± 0.0042 | 0.9594 [0.9290, 0.9816] | 0.0548 | 0.823–0.992 |

### precision_estres

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.8641 ± 0.0147 | 0.8984 [0.8406, 0.9513] | 0.1154 | 0.630–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8768 ± 0.0308 | 0.9073 [0.8547, 0.9535] | 0.1047 | 0.643–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.8489 ± 0.0389 | 0.8961 [0.8291, 0.9523] | 0.1290 | 0.594–1.000 |
| rf | fija | REFERENCIA (fija) | 0.7664 ± 0.0036 | 0.8030 [0.7325, 0.8720] | 0.1446 | 0.459–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8481 ± 0.0065 | 0.8752 [0.8084, 0.9302] | 0.1262 | 0.531–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.8909 ± 0.0030 | 0.9074 [0.8541, 0.9546] | 0.1050 | 0.650–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9333 ± 0.0016 | 0.9323 [0.8939, 0.9681] | 0.0788 | 0.763–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9336 ± 0.0004 | 0.9324 [0.8937, 0.9682] | 0.0787 | 0.761–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9544 ± 0.0013 | 0.9625 [0.9241, 0.9950] | 0.0731 | 0.769–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.2976 ± 0.0011 | 0.2974 [0.2930, 0.3028] | 0.0099 | 0.286–0.318 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.0000 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.000–0.000 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.8965 | 0.9095 [0.8513, 0.9596] | 0.1109 | 0.685–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.8995 ± 0.0035 | 0.9120 [0.8534, 0.9619] | 0.1105 | 0.686–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.8965 | 0.9093 [0.8506, 0.9606] | 0.1124 | 0.685–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9028 ± 0.0037 | 0.9138 [0.8574, 0.9622] | 0.1064 | 0.700–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.6593 | 0.6589 [0.6535, 0.6647] | 0.0116 | 0.647–0.681 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.6586 ± 0.0002 | 0.6582 [0.6529, 0.6640] | 0.0115 | 0.646–0.679 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.6566 | 0.6558 [0.6475, 0.6638] | 0.0170 | 0.615–0.680 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.6547 ± 0.0009 | 0.6536 [0.6425, 0.6642] | 0.0220 | 0.606–0.683 |

### especificidad

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.9398 ± 0.0074 | 0.9403 [0.9007, 0.9746] | 0.0770 | 0.752–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9459 ± 0.0158 | 0.9463 [0.9119, 0.9751] | 0.0666 | 0.767–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.9324 ± 0.0209 | 0.9330 [0.8816, 0.9745] | 0.0966 | 0.712–1.000 |
| rf | fija | REFERENCIA (fija) | 0.8832 ± 0.0033 | 0.8836 [0.8168, 0.9370] | 0.1252 | 0.506–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9302 ± 0.0034 | 0.9306 [0.8784, 0.9692] | 0.0952 | 0.629–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.9543 ± 0.0015 | 0.9546 [0.9209, 0.9810] | 0.0625 | 0.774–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9729 ± 0.0007 | 0.9728 [0.9573, 0.9867] | 0.0308 | 0.893–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9730 ± 0.0002 | 0.9729 [0.9575, 0.9867] | 0.0306 | 0.895–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9821 ± 0.0006 | 0.9821 [0.9638, 0.9978] | 0.0351 | 0.894–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.5000 ± 0.0012 | 0.5001 [0.4985, 0.5017] | 0.0033 | 0.494–0.506 |
| clase_mayoritaria | linea_base | LINEA_BASE | 1.0000 | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.000–1.000 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9515 | 0.9517 [0.9178, 0.9799] | 0.0629 | 0.815–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9531 ± 0.0018 | 0.9533 [0.9199, 0.9808] | 0.0620 | 0.817–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9523 | 0.9525 [0.9185, 0.9806] | 0.0629 | 0.815–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9553 ± 0.0019 | 0.9555 [0.9243, 0.9813] | 0.0578 | 0.832–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.7813 | 0.7813 [0.7798, 0.7825] | 0.0028 | 0.774–0.784 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.7813 ± 0.0000 | 0.7813 [0.7798, 0.7825] | 0.0028 | 0.774–0.784 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.7814 | 0.7814 [0.7799, 0.7826] | 0.0028 | 0.774–0.785 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.7853 ± 0.0009 | 0.7853 [0.7832, 0.7870] | 0.0038 | 0.776–0.791 |

### f1_estres

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.8822 ± 0.0090 | 0.8711 [0.7826, 0.9368] | 0.1591 | 0.402–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8886 ± 0.0171 | 0.8752 [0.7841, 0.9425] | 0.1654 | 0.373–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.8664 ± 0.0212 | 0.8533 [0.7467, 0.9306] | 0.1893 | 0.272–1.000 |
| rf | fija | REFERENCIA (fija) | 0.8292 ± 0.0021 | 0.8319 [0.7615, 0.8872] | 0.1268 | 0.490–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.8822 ± 0.0044 | 0.8802 [0.8065, 0.9367] | 0.1337 | 0.486–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.8853 ± 0.0026 | 0.8768 [0.8005, 0.9378] | 0.1386 | 0.473–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9135 ± 0.0014 | 0.8985 [0.8160, 0.9664] | 0.1527 | 0.527–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9145 ± 0.0003 | 0.8998 [0.8191, 0.9667] | 0.1509 | 0.539–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9190 ± 0.0012 | 0.9011 [0.8106, 0.9734] | 0.1655 | 0.462–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.3730 ± 0.0015 | 0.3728 [0.3690, 0.3773] | 0.0082 | 0.365–0.391 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.0000 | 0.0000 [0.0000, 0.0000] | 0.0000 | 0.000–0.000 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9411 | 0.9448 [0.9091, 0.9751] | 0.0669 | 0.813–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9426 ± 0.0021 | 0.9462 [0.9099, 0.9764] | 0.0675 | 0.810–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9337 | 0.9368 [0.8989, 0.9701] | 0.0728 | 0.808–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9396 ± 0.0023 | 0.9427 [0.9068, 0.9732] | 0.0670 | 0.816–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.7940 | 0.7937 [0.7893, 0.7984] | 0.0094 | 0.776–0.810 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.7925 ± 0.0005 | 0.7922 [0.7879, 0.7968] | 0.0090 | 0.777–0.807 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.7881 | 0.7873 [0.7749, 0.7975] | 0.0244 | 0.712–0.810 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.7785 ± 0.0018 | 0.7773 [0.7603, 0.7917] | 0.0328 | 0.700–0.806 |

### accuracy

| modelo | config | rol | agrupada | por_sujeto | std_sujetos | min–max |
|---|---|---|---|---|---|---|
| adaboost | fija | REFERENCIA (fija) | 0.9283 ± 0.0060 | 0.9285 [0.8908, 0.9596] | 0.0697 | 0.772–1.000 |
| adaboost | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9325 ± 0.0117 | 0.9327 [0.8961, 0.9631] | 0.0678 | 0.765–1.000 |
| adaboost | oficial | OFICIAL (anidado) | 0.9184 ± 0.0150 | 0.9188 [0.8740, 0.9554] | 0.0825 | 0.744–1.000 |
| rf | fija | REFERENCIA (fija) | 0.8892 ± 0.0010 | 0.8896 [0.8421, 0.9269] | 0.0856 | 0.652–1.000 |
| rf | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9269 ± 0.0029 | 0.9272 [0.8862, 0.9606] | 0.0752 | 0.739–1.000 |
| rf | oficial | OFICIAL (anidado) | 0.9321 ± 0.0014 | 0.9323 [0.8971, 0.9610] | 0.0643 | 0.775–1.000 |
| lda | fija | REFERENCIA (fija) | 0.9496 ± 0.0008 | 0.9491 [0.9132, 0.9798] | 0.0676 | 0.804–1.000 |
| lda | fija_paso8 | SECUNDARIO (fija, paso 8) | 0.9501 ± 0.0001 | 0.9496 [0.9137, 0.9800] | 0.0672 | 0.803–1.000 |
| lda | oficial | OFICIAL (anidado) | 0.9535 ± 0.0006 | 0.9531 [0.9169, 0.9839] | 0.0685 | 0.787–1.000 |
| azar_uniforme | linea_base | LINEA_BASE | 0.4999 ± 0.0012 | 0.4999 [0.4984, 0.5014] | 0.0030 | 0.494–0.505 |
| clase_mayoritaria | linea_base | LINEA_BASE | 0.7023 | 0.7024 [0.6971, 0.7069] | 0.0099 | 0.683–0.714 |
| tiempo_t_segundos_prof3 | linea_base | LINEA_BASE | 0.9631 | 0.9631 [0.9387, 0.9837] | 0.0459 | 0.868–1.000 |
| tiempo_t_segundos_prof3_paso80 | linea_base | LINEA_BASE | 0.9641 ± 0.0014 | 0.9641 [0.9392, 0.9847] | 0.0462 | 0.867–1.000 |
| tiempo_t_segundos_prof6 | linea_base | LINEA_BASE | 0.9588 | 0.9588 [0.9332, 0.9810] | 0.0484 | 0.868–1.000 |
| tiempo_t_segundos_prof6_paso80 | linea_base | LINEA_BASE | 0.9625 ± 0.0015 | 0.9626 [0.9386, 0.9828] | 0.0449 | 0.873–1.000 |
| tiempo_t_fraccion_sesion_prof3 | linea_base | LINEA_BASE | 0.8458 | 0.8458 [0.8439, 0.8477] | 0.0040 | 0.837–0.851 |
| tiempo_t_fraccion_sesion_prof3_paso80 | linea_base | LINEA_BASE | 0.8449 ± 0.0003 | 0.8449 [0.8430, 0.8467] | 0.0038 | 0.837–0.850 |
| tiempo_t_fraccion_sesion_prof6 | linea_base | LINEA_BASE | 0.8422 | 0.8421 [0.8351, 0.8474] | 0.0134 | 0.800–0.851 |
| tiempo_t_fraccion_sesion_prof6_paso80 | linea_base | LINEA_BASE | 0.8374 ± 0.0010 | 0.8372 [0.8272, 0.8451] | 0.0184 | 0.791–0.852 |

## 4. Comparación principal pre-registrada (F1 macro por sujeto, oficial) [RESULTADO]

| a | b | dif [IC 95 %] | p_signos_exacta | p_holm | detectable_holm_0.05 | mejor/peor/empate (a) |
|---|---|---|---|---|---|---|
| adaboost | rf | -0.0184 [-0.0515, +0.0117] | 0.2776 | 0.3804 | False | 6/6/3 |
| adaboost | lda | -0.0387 [-0.0773, -0.0057] | 0.0542 | 0.1626 | False | 3/8/4 |
| rf | lda | -0.0204 [-0.0485, +0.0077] | 0.1902 | 0.3804 | False | 3/9/3 |

Umbral mejor/peor: |dif| > 0.005. Las demás métricas y familias (fija, fija_paso8, efecto del ajuste, frente a solo tiempo) están en `comparaciones_pareadas.csv` y son descriptivas.

## 5. Efecto del ajuste anidado (oficial − fija, F1 macro por sujeto) [RESULTADO]

| a | dif [IC 95 %] | p_signos_exacta | sujetos_mejor_a | sujetos_peor_a |
|---|---|---|---|---|
| adaboost | -0.0133 [-0.0283, -0.0020] | 0.0596 | 2 | 5 |
| rf | +0.0415 [+0.0070, +0.0755] | 0.0399 | 11 | 3 |
| lda | +0.0029 [-0.0071, +0.0132] | 0.5925 | 5 | 5 |

## 6. Comparación con la configuración fija y con paso 8 (descriptivo)

**fija**

| a | b | dif [IC 95 %] | p_signos_exacta | sujetos_mejor_a | sujetos_peor_a |
|---|---|---|---|---|---|
| adaboost | rf | +0.0364 [-0.0020, +0.0738] | 0.0922 | 10 | 4 |
| adaboost | lda | -0.0226 [-0.0548, +0.0070] | 0.1835 | 4 | 8 |
| rf | lda | -0.0590 [-0.1128, -0.0045] | 0.0527 | 2 | 12 |

**fija_paso8**

| a | b | dif [IC 95 %] | p_signos_exacta | sujetos_mejor_a | sujetos_peor_a |
|---|---|---|---|---|---|
| adaboost | rf | +0.0003 [-0.0272, +0.0273] | 0.9827 | 7 | 5 |
| adaboost | lda | -0.0196 [-0.0489, +0.0096] | 0.2256 | 4 | 10 |
| rf | lda | -0.0199 [-0.0635, +0.0266] | 0.4253 | 4 | 9 |

## 7. Líneas base [RESULTADO]

| modelo | accuracy | auc_roc | f1_macro |
|---|---|---|---|
| azar_uniforme | 0.4999 | 0.4998 | 0.4785 |
| clase_mayoritaria | 0.7023 | 0.5000 | 0.4125 |
| tiempo_t_fraccion_sesion_prof3 | 0.8458 | 0.8949 | 0.8354 |
| tiempo_t_fraccion_sesion_prof3_paso80 | 0.8449 | 0.8922 | 0.8344 |
| tiempo_t_fraccion_sesion_prof6 | 0.8422 | 0.9009 | 0.8312 |
| tiempo_t_fraccion_sesion_prof6_paso80 | 0.8374 | 0.8913 | 0.8250 |
| tiempo_t_segundos_prof3 | 0.9631 | 0.9842 | 0.9571 |
| tiempo_t_segundos_prof3_paso80 | 0.9641 | 0.9814 | 0.9582 |
| tiempo_t_segundos_prof6 | 0.9588 | 0.9917 | 0.9519 |
| tiempo_t_segundos_prof6_paso80 | 0.9625 | 0.9813 | 0.9562 |

Ninguno de los modelos recibe el tiempo. El control de solo tiempo mide cuánto se puede acertar por el calendario del protocolo; se presenta junto a los modelos.

## 8. Hiperparámetros elegidos por el ajuste anidado [RESULTADO]

**AdaBoost** — eligió la fija en 4/15 pliegues; F1 interno medio elegido 0.9288 frente a 0.9192 de la fija.

| hiperparametros | pliegues |
|---|---|
| {"n_estimators": 400, "learning_rate": 1.0, "max_depth": 3, "min_samples_split": 50, "alfa": 0.5} | 5 |
| {"n_estimators": 100, "learning_rate": 1.0, "max_depth": null, "min_samples_split": 20, "alfa": 1.0} | 4 |
| {"n_estimators": 50, "learning_rate": 0.5, "max_depth": 3, "min_samples_split": 50, "alfa": 0.5} | 1 |
| {"n_estimators": 200, "learning_rate": 0.5, "max_depth": 5, "min_samples_split": 20, "alfa": 0.0} | 1 |
| {"n_estimators": 50, "learning_rate": 1.0, "max_depth": 2, "min_samples_split": 50, "alfa": 1.0} | 1 |
| {"n_estimators": 200, "learning_rate": 1.0, "max_depth": 5, "min_samples_split": 50, "alfa": 0.5} | 1 |
| {"n_estimators": 200, "learning_rate": 1.0, "max_depth": 3, "min_samples_split": 50, "alfa": 0.5} | 1 |
| {"n_estimators": 50, "learning_rate": 0.5, "max_depth": 1, "min_samples_split": 20, "alfa": 0.0} | 1 |

**Random Forest** — eligió la fija en 0/15 pliegues; F1 interno medio elegido 0.9243 frente a 0.8741 de la fija.

| hiperparametros | pliegues |
|---|---|
| {"max_depth": 20, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced_subsample", "max_samples": null} | 9 |
| {"max_depth": null, "min_samples_leaf": 10, "max_features": "sqrt", "class_weight": null, "max_samples": 0.5} | 2 |
| {"max_depth": 20, "min_samples_leaf": 5, "max_features": "sqrt", "class_weight": "balanced", "max_samples": 0.3} | 2 |
| {"max_depth": null, "min_samples_leaf": 5, "max_features": "sqrt", "class_weight": null, "max_samples": 0.3} | 1 |
| {"max_depth": 20, "min_samples_leaf": 1, "max_features": "sqrt", "class_weight": "balanced", "max_samples": 0.5} | 1 |

**LDA** — eligió la fija en 0/15 pliegues; F1 interno medio elegido 0.9431 frente a 0.9380 de la fija.

| hiperparametros | pliegues |
|---|---|
| {"solver": "lsqr", "shrinkage": 0.1, "priors": "empiricas"} | 15 |

## 9. F1 macro por sujeto (media de las semillas) [RESULTADO]

| sujeto | adaboost_fija | adaboost_fija_paso8 | adaboost_oficial | lda_fija | lda_fija_paso8 | lda_oficial | rf_fija | rf_fija_paso8 | rf_oficial |
|---|---|---|---|---|---|---|---|---|---|
| S10 | 0.8719 | 0.9159 | 0.8022 | 0.9972 | 0.9998 | 0.9952 | 0.8938 | 0.9804 | 0.9530 |
| S11 | 0.9536 | 0.9382 | 0.9595 | 0.9649 | 0.9637 | 0.9637 | 0.9043 | 0.9176 | 0.9256 |
| S13 | 0.8149 | 0.8253 | 0.7878 | 0.9527 | 0.9526 | 0.9267 | 0.6506 | 0.7328 | 0.8299 |
| S14 | 0.9206 | 0.9158 | 0.9204 | 0.9927 | 0.9924 | 0.9969 | 0.8561 | 0.8938 | 0.9210 |
| S15 | 0.6308 | 0.6140 | 0.5582 | 0.7016 | 0.7089 | 0.6647 | 0.6730 | 0.6740 | 0.6649 |
| S16 | 0.9920 | 0.9914 | 0.9908 | 1.0000 | 1.0000 | 0.9980 | 0.9490 | 0.9605 | 0.9814 |
| S17 | 0.9556 | 0.9614 | 0.9649 | 0.9959 | 0.9957 | 0.9880 | 0.8894 | 0.9155 | 0.8615 |
| S2 | 0.7879 | 0.7854 | 0.7879 | 0.7213 | 0.7197 | 0.7374 | 0.9396 | 0.9074 | 0.8172 |
| S3 | 0.9634 | 0.9665 | 0.9634 | 0.9045 | 0.9050 | 0.9306 | 0.8337 | 0.9891 | 0.9662 |
| S4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| S5 | 0.8833 | 0.9034 | 0.8833 | 0.9520 | 0.9542 | 0.9940 | 0.9017 | 0.9567 | 0.9804 |
| S6 | 0.9941 | 0.9916 | 0.9955 | 0.9970 | 0.9974 | 0.9914 | 0.8907 | 0.9467 | 0.9884 |
| S7 | 0.9983 | 1.0000 | 1.0000 | 0.9770 | 0.9773 | 1.0000 | 0.9701 | 1.0000 | 0.9875 |
| S8 | 0.9146 | 0.9310 | 0.8894 | 0.8587 | 0.8608 | 0.8520 | 0.8887 | 0.9275 | 0.9230 |
| S9 | 0.9611 | 0.9588 | 0.9387 | 0.9648 | 0.9651 | 0.9846 | 0.8553 | 0.8920 | 0.9178 |

## 10. SHAP de los modelos oficiales [RESULTADO]

Salida explicada: log-odds de P(estrés) en los tres. Las escalas difieren entre modelos: entre algoritmos solo se comparan rankings y porcentajes por grupo.

| algoritmo | grupo | n_columnas | pct [IC 95 %] |
|---|---|---|---|
| adaboost | EDA_pecho | 6 | 31.57 [26.64, 36.65] |
| adaboost | ECG | 10 | 42.36 [36.49, 48.55] |
| adaboost | RESP | 15 | 26.08 [22.87, 28.94] |
| rf | EDA_pecho | 6 | 33.47 [29.77, 36.68] |
| rf | ECG | 10 | 28.31 [24.02, 33.97] |
| rf | RESP | 15 | 38.22 [35.11, 40.95] |
| lda | EDA_pecho | 6 | 24.54 [21.00, 28.14] |
| lda | ECG | 10 | 43.46 [39.25, 48.04] |
| lda | RESP | 15 | 32.00 [27.34, 36.56] |

| algoritmo | n_sujetos | n_semillas | spearman_medio_entre_semillas | spearman_min_entre_semillas | top5_comun_a_todas_las_semillas | err_aditividad_max | dif_determinismo_max | frac_p_saturada_media | ventanas_explicadas_por_sujeto_semilla |
|---|---|---|---|---|---|---|---|---|---|
| adaboost | 15 | 5 | 0.9019 | 0.8185 | chest_scr_mean;chest_scr_min;ecg_mean_hr_bpm;ecg_mean_rr_ms | 0.0008 | 0.0000 |  | 812.9333 |
| rf | 15 | 5 | 0.9792 | 0.9601 | chest_scr_mean;chest_scr_min;chest_scr_peak_count;ecg_mean_hr_bpm;ecg_mean_rr_ms | 0.0110 | 0.0000 | 0.1804 | 812.9333 |
| lda | 15 | 5 | 0.9782 | 0.9681 | chest_scr_peak_count;ecg_mean_hr_bpm;ecg_rmssd_ms;ecg_sdnn_ms | 0.0000 | 0.0000 |  | 812.9333 |

| a | b | spearman_rankings | ic95_inf | ic95_sup | dif_pct_EDA_pecho | dif_pct_EDA_pecho_ic95 | dif_pct_ECG | dif_pct_ECG_ic95 | dif_pct_RESP | dif_pct_RESP_ic95 |
|---|---|---|---|---|---|---|---|---|---|---|
| adaboost | rf | 0.6270 | 0.4915 | 0.7460 | -1.9012 | [-5.19, +1.49] | 14.0421 | [+10.91, +17.23] | -12.1409 | [-13.13, -11.00] |
| adaboost | lda | 0.2714 | 0.1895 | 0.3807 | 7.0264 | [+4.09, +10.17] | -1.1087 | [-5.93, +4.11] | -5.9177 | [-10.17, -2.03] |
| rf | lda | 0.0641 | 0.0093 | 0.1222 | 8.9275 | [+5.83, +12.14] | -15.1507 | [-20.08, -9.66] | 6.2232 | [+1.80, +10.43] |

**AdaBoost: top 10**

| rango | caracteristica | grupo | mean_abs_shap | ic95_inf | ic95_sup | prob_top5 | pct_total |
|---|---|---|---|---|---|---|---|
| 1 | ecg_mean_rr_ms | ECG | 0.2079 | 0.1528 | 0.2811 | 1.0000 | 13.1831 |
| 2 | ecg_mean_hr_bpm | ECG | 0.2046 | 0.1520 | 0.2742 | 1.0000 | 12.9778 |
| 3 | chest_scr_min | EDA_pecho | 0.1646 | 0.1347 | 0.1944 | 1.0000 | 10.4374 |
| 4 | chest_scr_mean | EDA_pecho | 0.1063 | 0.0806 | 0.1365 | 1.0000 | 6.7438 |
| 5 | chest_scr_peak_count | EDA_pecho | 0.0718 | 0.0547 | 0.0907 | 0.4835 | 4.5547 |
| 6 | chest_eda_spectral_power_low | EDA_pecho | 0.0709 | 0.0547 | 0.0884 | 0.4190 | 4.4949 |
| 7 | resp_IE_std | RESP | 0.0551 | 0.0440 | 0.0665 | 0.0660 | 3.4917 |
| 8 | ecg_rmssd_ms | ECG | 0.0530 | 0.0383 | 0.0705 | 0.0315 | 3.3579 |
| 9 | chest_scr_peak_mean_amp | EDA_pecho | 0.0520 | 0.0406 | 0.0630 | 0.0000 | 3.2947 |
| 10 | ecg_std_hr_bpm | ECG | 0.0429 | 0.0340 | 0.0519 | 0.0000 | 2.7220 |

**Random Forest: top 10**

| rango | caracteristica | grupo | mean_abs_shap | ic95_inf | ic95_sup | prob_top5 | pct_total |
|---|---|---|---|---|---|---|---|
| 1 | ecg_mean_hr_bpm | ECG | 0.4510 | 0.3529 | 0.5896 | 1.0000 | 9.7842 |
| 2 | ecg_mean_rr_ms | ECG | 0.4474 | 0.3433 | 0.5909 | 1.0000 | 9.7066 |
| 3 | chest_scr_mean | EDA_pecho | 0.3871 | 0.3537 | 0.4215 | 1.0000 | 8.3985 |
| 4 | chest_scr_min | EDA_pecho | 0.3250 | 0.2650 | 0.3968 | 1.0000 | 7.0518 |
| 5 | chest_scr_peak_count | EDA_pecho | 0.2647 | 0.2303 | 0.2997 | 1.0000 | 5.7420 |
| 6 | chest_scr_std | EDA_pecho | 0.2168 | 0.1932 | 0.2417 | 0.0000 | 4.7032 |
| 7 | resp_exhalacion_std | RESP | 0.2016 | 0.1754 | 0.2248 | 0.0000 | 4.3743 |
| 8 | resp_exhalacion_media | RESP | 0.1899 | 0.1722 | 0.2076 | 0.0000 | 4.1195 |
| 9 | chest_scr_peak_mean_amp | EDA_pecho | 0.1830 | 0.1597 | 0.2057 | 0.0000 | 3.9695 |
| 10 | resp_duracion_ciclo_media | RESP | 0.1714 | 0.1570 | 0.1872 | 0.0000 | 3.7181 |

**LDA: top 10**

| rango | caracteristica | grupo | mean_abs_shap | ic95_inf | ic95_sup | prob_top5 | pct_total |
|---|---|---|---|---|---|---|---|
| 1 | chest_scr_peak_count | EDA_pecho | 2.6012 | 2.1900 | 3.0253 | 1.0000 | 14.0131 |
| 2 | ecg_mean_hr_bpm | ECG | 2.0183 | 1.5866 | 2.4786 | 1.0000 | 10.8728 |
| 3 | ecg_sdnn_ms | ECG | 1.3085 | 1.0892 | 1.6169 | 1.0000 | 7.0493 |
| 4 | ecg_rmssd_ms | ECG | 1.1069 | 0.8719 | 1.4767 | 0.8240 | 5.9634 |
| 5 | ecg_std_hr_bpm | ECG | 0.9890 | 0.8623 | 1.1277 | 0.5105 | 5.3278 |
| 6 | chest_scr_peak_mean_amp | EDA_pecho | 0.9569 | 0.7570 | 1.1847 | 0.3495 | 5.1551 |
| 7 | resp_volumen_rel_std | RESP | 0.9206 | 0.7576 | 1.1500 | 0.2335 | 4.9596 |
| 8 | ecg_mean_rr_ms | ECG | 0.8765 | 0.6858 | 1.0883 | 0.0825 | 4.7220 |
| 9 | ecg_nn50 | ECG | 0.7033 | 0.5815 | 0.8525 | 0.0000 | 3.7888 |
| 10 | resp_IE_media | RESP | 0.6366 | 0.5516 | 0.7264 | 0.0000 | 3.4293 |

## 11. Referencia de WESAD (orientativa) [PAPER]

| algoritmo | config | f1_nuestro | acc_nuestra | f1_paper_mismo_alg | acc_paper_mismo_alg | dif_f1_mismo_alg_pts | dif_acc_mismo_alg_pts | dif_f1_mejor_paper_pts | dif_acc_mejor_paper_pts |
|---|---|---|---|---|---|---|---|---|---|
| adaboost | oficial | 90.3900 | 91.8400 | 87.1100 | 89.7600 | 3.2800 | 2.0800 | -1.0800 | -1.2800 |
| adaboost | fija | 91.5300 | 92.8300 | 87.1100 | 89.7600 | 4.4200 | 3.0700 | 0.0600 | -0.2900 |
| rf | oficial | 91.8600 | 93.2100 | 90.4400 | 92.0100 | 1.4200 | 1.2000 | 0.3900 | 0.0900 |
| rf | fija | 87.3600 | 88.9200 | 90.4400 | 92.0100 | -3.0800 | -3.0900 | -4.1100 | -4.2000 |
| lda | oficial | 94.3200 | 95.3500 | 91.4700 | 93.1200 | 2.8500 | 2.2300 | 2.8500 | 2.2300 |
| lda | fija | 93.9000 | 94.9600 | 91.4700 | 93.1200 | 2.4300 | 1.8400 | 2.4300 | 1.8400 |

El paper usa ECG+EDA+EMG+RESP+TEMP ('chest physio'), otras ventanas y otro preprocesado. Una diferencia del tamaño de la variación entre semillas no permite afirmar que se supera al paper.

## 12. Limitaciones declaradas [LIMITACIÓN]

- 15 sujetos: los IC son amplios y pocos sujetos (S2, S15, S10, S13) dominan la variación.
- Las 5 semillas son 5 desfases fijos del submuestreo con random_state 42–46, no semillas aleatorias independientes.
- Ventanas solapadas al 99.6 %: el tamaño efectivo de muestra es mucho menor que 121 852.
- El bootstrap percentil con 15 sujetos tiende a quedarse corto en cobertura; por eso la decisión principal usa la prueba exacta de signos con Holm.
- Ajuste anidado: 20 candidatos por algoritmo (AdaBoost 4.2 % de 480, RF 2.3 % de 864; LDA exhaustivo); validación interna con 1 desfase y 1/8 de las ventanas (ruidosa).
- Espacio de RF: min_samples_leaf reescalado a {1, 2, 5, 10, 20, 50} por el submuestreo 1/80 (el de Santiago era para todas las ventanas).
- SHAP con masker independiente: con columnas correlacionadas cada modelo reparte la importancia de forma distinta; los porcentajes por grupo son más robustos que el ranking fino.
- SHAP del RF: muchas ventanas tienen P(estrés) cruda de 0 o 1 (ver control.csv); su log-odds suavizado queda acotado, lo que puede comprimir las magnitudes del RF (no afecta la comparación de rankings y porcentajes).
- Con las mismas librerías, máquinas distintas dan diferencias de redondeo que cambian algún árbol (medido al preparar este script: F1 0.9166 frente a 0.9153 del doc 21 con el mismo código); por eso el control usa tolerancia 0.003 y se registra la CPU de cada tarea.
- Las 7 columnas de pecho se eligieron en etapas previas con los 15 sujetos (sesgo optimista leve).
- Normalización global solamente (la normalización por sujeto offline está prohibida).

## 13. Tiempos y entorno

| fase | minutos_esta_sesion |
|---|---|
| 0a_verificacion | 0.1000 |
| 0b_control | 2.8000 |
| 1_lineas_base | 0.1000 |
| 2_fijas | 32.8000 |
| 3_anidado | 142.5000 |
| 4_shap | 316.6000 |

```
{
  "python": "3.13.18",
  "numpy": "2.1.3",
  "pandas": "2.3.3",
  "scikit-learn": "1.6.1",
  "joblib": "1.6.0",
  "scipy": "1.16.3",
  "shap": "0.52.0"
}
```
