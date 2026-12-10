"""Nombres clínicos de las 31 variables y textos largos del aplicativo.

Fuente de los nombres: docs/FUENTES_DE_CIFRAS.md §2. Cuando la unidad depende de la
definición del script de extracción, se deja vacía (None).
"""
from __future__ import annotations

# columna -> (nombre en la app, unidad o None si no está confirmada)
VARIABLES: dict[str, dict[str, tuple[str, str | None]]] = {
    "ECG": {
        "ecg_mean_hr_bpm": ("Frecuencia cardíaca media", "lpm"),
        "ecg_std_hr_bpm": ("Variación de la frecuencia cardíaca", "lpm"),
        "ecg_mean_rr_ms": ("Intervalo RR medio", "ms"),
        "ecg_sdnn_ms": ("SDNN (variabilidad global)", "ms"),
        "ecg_rmssd_ms": ("RMSSD (variabilidad latido a latido)", "ms"),
        "ecg_nn50": ("NN50", "intervalos"),
        "ecg_pnn50": ("pNN50", "%"),
        "ecg_LF": ("Potencia de baja frecuencia (LF)", None),
        "ecg_HF": ("Potencia de alta frecuencia (HF)", None),
        "ecg_LF_HF": ("Cociente LF/HF", "—"),
    },
    "EDA": {
        "chest_scr_mean": ("Componente fásica media (SCR)", "µS"),
        "chest_scr_std": ("Variación de la componente fásica", "µS"),
        "chest_scr_min": ("Mínimo de la componente fásica", "µS"),
        "chest_scr_peak_count": ("Número de respuestas electrodérmicas", "respuestas por minuto"),
        "chest_scr_peak_mean_amp": ("Amplitud media de las respuestas", "µS"),
        "chest_eda_spectral_power_low": ("Potencia de baja frecuencia de la EDA (< 0.5 Hz)", None),
    },
    "RESP": {
        "resp_tasa_media": ("Frecuencia respiratoria media", "rpm"),
        "resp_tasa_std": ("Variación de la frecuencia respiratoria", "rpm"),
        "resp_n_ciclos": ("Número de ciclos respiratorios", "ciclos por minuto"),
        "resp_inhalacion_media": ("Duración media de la inspiración", "s"),
        "resp_inhalacion_std": ("Variación de la inspiración", "s"),
        "resp_exhalacion_media": ("Duración media de la espiración", "s"),
        "resp_exhalacion_std": ("Variación de la espiración", "s"),
        "resp_IE_media": ("Relación inspiración/espiración (I:E)", "—"),
        "resp_IE_std": ("Variación de la relación I:E", "—"),
        "resp_duracion_ciclo_media": ("Duración media del ciclo", "s"),
        "resp_duracion_ciclo_std": ("Variación de la duración del ciclo", "s"),
        "resp_stretch_media": ("Amplitud media de la expansión torácica", None),
        "resp_stretch_std": ("Variación de la expansión torácica", None),
        "resp_volumen_rel_media": ("Volumen corriente relativo medio", "relativo"),
        "resp_volumen_rel_std": ("Variación del volumen relativo", "relativo"),
    },
}

NOMBRE_SENAL = {
    "ECG": "Electrocardiograma (ECG)",
    "EDA": "Actividad electrodérmica (EDA)",
    "RESP": "Respiración (RESP)",
}
# Nombre del grupo en los archivos SHAP -> señal en la app
GRUPO_SHAP = {"ECG": "ECG", "EDA_pecho": "EDA", "RESP": "RESP"}


def nombre_variable(columna: str) -> str:
    for grupo in VARIABLES.values():
        if columna in grupo:
            return grupo[columna][0]
    return columna


def senal_de(columna: str) -> str:
    for senal, grupo in VARIABLES.items():
        if columna in grupo:
            return senal
    return "?"


# ---------------------------------------------------------------------------
# Inicio
# ---------------------------------------------------------------------------
INICIO_GANCHO = (
    "Este proyecto explora si tres señales fisiológicas, registradas con una banda en el pecho, "
    "permiten reconocer el estrés de forma objetiva, como apoyo a su detección temprana en el "
    "personal de salud."
)
INICIO_SENALES_INTRO = (
    "El estrés activa el sistema nervioso simpático y deja huellas medibles en el corazón, la piel y la "
    "respiración. Abajo, fragmentos reales de un participante en reposo."
)
# Una sola frase por señal: qué cambia con el estrés
INICIO_TARJETAS = {
    "ECG": "Con el estrés, el corazón se acelera y varía menos de un latido a otro.",
    "EDA": "Con el estrés, sube la conductancia de la piel y aparecen más respuestas rápidas.",
    "RESP": "Con el estrés, cambian el ritmo y la regularidad de la respiración.",
}
INICIO_WESAD = (
    "Usamos **WESAD**, un conjunto de datos público (Schmidt y colaboradores, 2018) creado para estudiar el "
    "estrés con sensores portátiles.\n\n"
    "- **15 participantes** con registros válidos (de 17 reclutados), de 27.5 ± 2.4 años: 12 hombres y "
    "3 mujeres.\n"
    "- **Banda de pecho RespiBAN Professional:** electrocardiograma, actividad electrodérmica y respiración "
    "a 700 Hz.\n"
    "- Las condiciones vienen del **protocolo**: se sabe cuándo empezó y terminó cada una."
)
INICIO_TSST = (
    "Prueba estándar de estrés psicosocial, ante un panel de 3 evaluadores:\n\n"
    "1. **Discurso.** 3 minutos de preparación y 5 minutos hablando de sus fortalezas y debilidades, como en "
    "una entrevista de trabajo.\n"
    "2. **Aritmética mental.** 5 minutos contando hacia atrás desde 2023, de 17 en 17; si se equivoca, "
    "vuelve a empezar."
)
INICIO_PRIMER_PASO = (
    "Este es el primer paso: validar el método con un estudio de referencia, de condiciones conocidas, "
    "antes de medir al personal de salud."
)


# ---------------------------------------------------------------------------
# Metodología: seis pasos, una frase por paso (el detalle se explica de forma oral)
# ---------------------------------------------------------------------------
METODO_PASOS = [
    ("preprocesamiento", "Preprocesamiento",
     "Se aplicaron métodos de procesamiento digital de señales para reducir el ruido y los artefactos."),
    ("segmentos", "Segmentos",
     "El registro se divide en segmentos de un minuto, y solo se usan los que corresponden casi por completo "
     "a una sola condición."),
    ("caracteristicas", "Características",
     "En cada segmento se calculan 31 variables fisiológicas de las tres señales."),
    ("modelos", "Modelos",
     "Tres algoritmos aprenden a separar los segmentos de estrés de los de no estrés."),
    ("entrenamiento", "Entrenamiento y evaluación",
     "En cada vuelta, el modelo se entrena con 14 participantes y se evalúa con el que quedó fuera, hasta "
     "evaluar a los 15."),
    ("interpretacion", "Interpretación",
     "Los valores de Shapley permiten establecer la contribución de cada variable en el resultado de cada "
     "modelo."),
]
PREPROCESAMIENTO_TITULOS = ("Señal original", "Señal procesada")
SEGMENTOS_NOTA = "Ilustración: en el análisis, los segmentos se solapan."
SEGMENTOS_NOTA_ECG = "En ECG se acortó la escala de tiempo para que se distingan los latidos."

# Variables agrupadas por afinidad, para los desplegables de Características.
# RESP: solo se muestran las 8 de mayor contribución (media de los valores de
# Shapley de los tres modelos); la lista sale de los datos y aquí solo se
# asigna su grupo. tests/verificar_cifras.py comprueba que coincidan.
GRUPOS_VARIABLES = {
    "ECG": [
        ("Frecuencia cardíaca", ["ecg_mean_hr_bpm", "ecg_std_hr_bpm", "ecg_mean_rr_ms"]),
        ("Variabilidad en el tiempo", ["ecg_sdnn_ms", "ecg_rmssd_ms", "ecg_nn50", "ecg_pnn50"]),
        ("Variabilidad en frecuencia", ["ecg_LF", "ecg_HF", "ecg_LF_HF"]),
    ],
    "EDA": [
        ("Componente fásica", ["chest_scr_mean", "chest_scr_std", "chest_scr_min"]),
        ("Respuestas electrodérmicas", ["chest_scr_peak_count", "chest_scr_peak_mean_amp"]),
        ("Análisis espectral", ["chest_eda_spectral_power_low"]),
    ],
    "RESP": [
        ("Ritmo respiratorio", ["resp_n_ciclos", "resp_tasa_std", "resp_duracion_ciclo_media",
                                "resp_duracion_ciclo_std"]),
        ("Fases del ciclo", ["resp_exhalacion_media", "resp_exhalacion_std", "resp_IE_std"]),
        ("Amplitud", ["resp_volumen_rel_std"]),
    ],
}
N_RESP_MOSTRADAS = 8
NOTA_RESP = "Se muestran las 8 de 15 variables con mayor contribución según los valores de Shapley."

# Nombre completo de cada algoritmo (subtítulo en Metodología)
NOMBRE_LARGO_MODELO = {
    "lda": "Análisis Discriminante Lineal",
    "rf": "Bosque aleatorio",
    "adaboost": "Refuerzo adaptativo (Adaptive Boosting)",
}

# Las 10 métricas oficiales (claves de resumen_metricas): nombre, qué mide y cómo se lee
METRICAS = [
    ("accuracy", "Exactitud", "Proporción total de segmentos bien clasificados",
     "De 0 a 1; puede engañar si una condición predomina"),
    ("balanced_accuracy", "Exactitud balanceada", "Promedio de aciertos en estrés y en no estrés",
     "0.5 equivale al azar; 1 es perfecto"),
    ("recall_estres", "Sensibilidad", "Qué parte del estrés se detecta", "Más alta = menos estrés sin detectar"),
    ("especificidad", "Especificidad", "Qué parte del tiempo sin estrés se reconoce como tal",
     "Más alta = menos falsas alarmas"),
    ("precision_estres", "Precisión (valor predictivo positivo)",
     "De las alertas de estrés, cuántas son estrés real", "Más alta = alertas más confiables"),
    ("f1_estres", "F1 de estrés", "Equilibrio entre sensibilidad y precisión para la condición de estrés",
     "De 0 a 1"),
    ("f1_macro", "F1 macro", "Promedio del F1 de las dos condiciones; métrica principal del proyecto", "De 0 a 1"),
    ("auc_roc", "AUC-ROC",
     "Capacidad de asignar más probabilidad de estrés a los segmentos de estrés que a los demás",
     "0.5 equivale al azar; 1 es una separación perfecta"),
    ("auc_pr", "AUC-PR", "Lo mismo, centrado en la condición de estrés",
     "Su referencia de azar es la proporción de segmentos de estrés"),
    ("mcc", "MCC (coeficiente de correlación de Matthews)",
     "Concordancia entre la condición real y la predicha, considerando los cuatro tipos de resultado",
     "De −1 a 1; 0 equivale al azar"),
]

# ---------------------------------------------------------------------------
# Simulador: textos del componente de reproducción (nucleo/simulador.py)
# ---------------------------------------------------------------------------
SIMULADOR = {
    "reproducir": "▶  Reproducir",
    "pausar": "❚❚  Pausar",
    "reiniciar": "↺  Reiniciar",
    "estado": "Minuto <b>{t}</b> de {total} analizados · <b>{condicion}</b>",
    "eje_x": "Minutos analizados",
    "eje_y": "Probabilidad de estrés",
    "umbral": "Umbral 0.5",
    "nota_curva": "Línea: media de las 5 repeticiones · franja: mínima y máxima",
    "acumulado": "Acumulado hasta ahora",
    "detectado": "Estrés detectado",
    "falsas": "Falsas alarmas",
    "no_detectado": "Estrés no detectado",
    "detalle": "{a} de {b} segmentos",
    "nota_contadores": "Estrés detectado y no detectado: sobre el tiempo de estrés transcurrido. Falsas alarmas: "
                       "sobre el tiempo sin estrés transcurrido. Media de las 5 repeticiones.",
    "resultado": "Resultado de la sesión completa de {sujeto}",
    "celdas": ["Estrés detectado", "Estrés no detectado", "Falsa alarma", "Sin estrés, bien reconocido"],
    "segmentos": "{n} segmentos",
    "nota_resultado": "Porcentajes por fila: sobre el tiempo de estrés o sobre el tiempo sin estrés. "
                      "Media de las 5 repeticiones.",
    "alt": "Probabilidad de estrés estimada para {sujeto} en reposo, estrés y diversión",
}

# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------
RESULTADOS_TITULO = "Resultados de los tres modelos con los 15 participantes"
# docs/FUENTES_DE_CIFRAS.md §5 (pruebas hechas con AdaBoost)
CUESTIONARIO_CONDICIONES = ["Reposo", "Diversión", "Estrés (TSST)"]
CUESTIONARIO_STAI = [1.80, 1.54, 3.09]
CUESTIONARIO_PROB = [0.18, 0.24, 0.74]
CUESTIONARIOS_TEXTO = (
    "- **Qué se intentó.** Usar el cuestionario de ansiedad del reposo como información adicional para el "
    "modelo.\n"
    "- **Resultado.** No mejoró la detección.\n"
    "- **Para qué sí sirven.** Confirman el protocolo: los 15 participantes reportaron más ansiedad en el "
    "estrés, cuando el modelo también da su probabilidad más alta.\n"
    "- **Lo que se dice y lo que muestra el cuerpo.** S15 y S2 reportaron más ansiedad, como el resto, pero "
    "su probabilidad media de estrés fue de 0.30 y 0.46 (en los demás, de 0.69 a 0.86): una hipótesis por "
    "confirmar."
)

# ---------------------------------------------------------------------------
# Proyección: mensaje general del piloto, sin métodos,
# duración ni detalles de la institución
# ---------------------------------------------------------------------------
PROYECCION_PILOTO = [
    ("Qué se medirá", "monitor_heart", "Electrocardiograma, actividad electrodérmica y respiración."),
    ("Reporte de percepción", "edit_note", "Cada persona llenará un breve reporte sobre cómo se sintió."),
]
PROYECCION_REQUISITOS = [
    ("Consentimiento informado", "Cada persona decide si participa, sabe qué se mide y puede retirarse en "
     "cualquier momento."),
    ("Protección de datos personales", "Las señales fisiológicas son datos sensibles: se almacenan "
     "seudonimizadas, con acceso restringido y conforme a la normativa colombiana de protección de datos."),
    ("Seguridad eléctrica", "Los equipos en contacto con la piel deben cumplir las normas de seguridad "
     "eléctrica para uso en personas."),
    ("Validación con personas nuevas", "El modelo debe evaluarse de nuevo con el personal de salud, siempre "
     "con personas que no participaron en su entrenamiento."),
]
PROYECCION_LABORATORIO = (
    "En el laboratorio, el estrés tiene un inicio y un final conocidos y la persona permanece casi quieta. En el "
    "trabajo real, el estrés se mezcla con el movimiento, la actividad física, la cafeína, el cansancio y las "
    "emociones positivas, que también activan el cuerpo. Por eso lo aprendido con WESAD es un punto de partida "
    "y debe confirmarse con personal de salud."
)

# Precios de referencia del fabricante. Euros.
# PsychoBIT: precio de la ficha oficial (pluxbiosignals.com/products/psychobit, 24 nov 2026);
# la respiración no se menciona en la tarjeta (se explica de forma oral).
EUR_A_COP = 3840  # Portafolio, 23 nov 2026
PROYECCION_EQUIPOS = [
    {
        "nombre": "BITalino PsychoBIT",
        "foto": "static/equipos/psychobit.jpg",
        "mide": "Electrocardiograma y actividad electrodérmica.",
        "detalle_precio": None,
        "precio_eur": 395,
    },
    {
        "nombre": "biosignalsplux (4 canales)",
        "foto": "static/equipos/biosignalsplux_4_canales.jpg",
        "mide": "Electrocardiograma, actividad electrodérmica y respiración, con un sensor para cada señal.",
        "detalle_precio": "Hub de 4 canales (1 950 €, sin sensores) y tres sensores de 140 € cada uno.",
        "precio_eur": 1950 + 3 * 140,
    },
]
PROYECCION_CREDITO_FOTO = "Imagen: PLUX Biosignals"
PROYECCION_NOTA_PRECIOS = (
    "Precio de referencia del fabricante (noviembre de 2026), sin envío ni impuestos de importación. "
    "Conversión aproximada con 1 € ≈ $3 840 COP (23 de noviembre de 2026); la tasa varía a diario."
)
PROYECCION_ACLARACION = (
    "Este aplicativo es una herramienta de investigación y divulgación. No es una herramienta de diagnóstico "
    "clínico ni reemplaza la valoración de un profesional."
)

# Cifras de precios y tasa de cambio (fuentes en los comentarios de arriba).
# tests/verificar_cifras.py las acepta como cifras con fuente.
CIFRAS_PRECIOS = {
    395: "PsychoBIT, € (ficha oficial de PLUX, 24 nov 2026)",
    1950: "4-Channel biosignalsplux Kit, € (pluxbiosignals.com)",  # SKU 820201026
    140: "sensor ECG, EDA o respiración PZT de biosignalsplux, €",
    2370: "biosignalsplux con ECG, EDA y respiración, € (1 950 + 3 × 140)",
    3840: "tasa EUR → COP (Portafolio, 23 nov 2026)",
    3840.30: "tasa EUR → COP sin redondear (Investing.com)",
    1.5: "PsychoBIT en millones de pesos (395 × 3 840)",
    9.1: "biosignalsplux en millones de pesos (2 370 × 3 840)",
    1516800: "PsychoBIT en pesos",
    9100800: "biosignalsplux en pesos",
    4: "canales del hub biosignalsplux",
    23: "día de la tasa de cambio (noviembre de 2026)",
    24: "día de la consulta de precios (noviembre de 2026)",
    2026: "año de la consulta de precios y de la tasa",
}


# ---------------------------------------------------------------------------
# Equipo. Sin atribuir entregables a ninguna persona.
# ---------------------------------------------------------------------------
EQUIPO_INSTITUCION = (
    "Universidad Tecnológica de Pereira · Facultad de Ingenierías",
    "Grupo de Investigación en Automática · Semillero en Procesamiento de Bioseñales",
)
EQUIPO_DIRECCION = [
    {"nombre": "Ph. D. Genaro Daza Santacoloma", "iniciales": "GD", "rol": "Investigador principal",
     "correo": "genaro.santacoloma@utp.edu.co"},
    {"nombre": "Ing. Jerónimo Quintero Clavijo", "iniciales": "JQ", "rol": "Coinvestigador",
     "correo": "jeronimo.quintero@utp.edu.co"},
]
# Equipo técnico en el orden de las señales de la app (ECG → EDA → RESP); el círculo va en el color de su señal
EQUIPO_TECNICO = [
    {"nombre": "Santiago Jiménez Acosta", "iniciales": "SJ", "rol": "Estudiante investigador",
     "aporte": "Electrocardiograma · Random Forest", "senal": "ECG", "correo": "s.jimenez7@utp.edu.co"},
    {"nombre": "Sebastián Peláez Chica", "iniciales": "SP", "rol": "Estudiante investigador",
     "aporte": "Actividad electrodérmica · AdaBoost", "senal": "EDA", "correo": "s.pelaez3@utp.edu.co"},
    {"nombre": "Hamilton Sánchez", "iniciales": "HS", "rol": "Estudiante investigador",
     "aporte": "Respiración · LDA", "senal": "RESP", "correo": "hamilton.sanchez@utp.edu.co"},
]

# ---------------------------------------------------------------------------
# Agradecimientos
# ---------------------------------------------------------------------------
AGRADECIMIENTOS = [
    {"entidad": "E.S.E. Salud Pereira", "logo": "static/logos/ese_salud_pereira.jpg",
     "texto": "Por ofrecernos la oportunidad de desarrollar este proyecto y por su interés en el bienestar de su "
              "personal de salud."},
    {"entidad": "Vicerrectoría de Investigaciones, Innovación y Extensión",
     "detalle": "Universidad Tecnológica de Pereira", "logo": "static/logos/vicerrectoria.png",
     "texto": "Por su apoyo institucional a la investigación y a los semilleros de la universidad."},
    {"entidad": "Grupo de Investigación en Automática", "logo": None,
     "texto": "Por acoger al Semillero en Procesamiento de Bioseñales y acompañar su formación."},
]
AGRADECIMIENTOS_CIERRE = "Gracias por su atención."


# Cifras tomadas del artículo de WESAD (Schmidt et al., 2018), §3.1–3.3.
# tests/verificar_cifras.py las acepta como cifras con fuente.
CIFRAS_ARTICULO = {
    17: "participantes reclutados (§3.1)",
    27.5: "edad media en años (§3.1)",
    2.4: "desviación estándar de la edad (§3.1)",
    12: "hombres (§3.1)",
    3: "mujeres (§3.1); minutos de preparación del discurso y evaluadores del panel (§3.3)",
    700: "frecuencia de muestreo de la banda de pecho, Hz (§3.2)",
    20: "minutos de reposo (§3.3)",
    392: "segundos de la condición de diversión (§3.3)",
    11: "videos cortos de la diversión (§3.3)",
    5: "minutos del discurso y de la aritmética del TSST (§3.3)",
    10: "minutos aproximados del TSST y del descanso posterior (§3.3)",
    7: "minutos de cada meditación guiada (§3.3)",
    2023: "número inicial de la cuenta regresiva (§3.3)",
    2018: "año de publicación del artículo",
}
