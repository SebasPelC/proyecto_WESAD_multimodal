# Aplicativo: Sistema Analítico para la Detección Temprana de Estrés Laboral en Personal de Salud

Aplicativo en Streamlit que acompañó la sustentación del proyecto ante administrativos del sector salud. Tiene siete páginas (Inicio, Metodología, Simulador, Resultados, Proyección, Equipo y Agradecimientos) con los resultados oficiales de LDA, Random Forest y AdaBoost sobre WESAD. No entrena modelos: reproduce los resultados guardados de la corrida oficial (`pipeline/evaluacion/resultados_definitivos`).

El **simulador** muestra la sesión completa de un participante (ECG, EDA y respiración) y anima la probabilidad de estrés que cada modelo asignó a cada segmento cuando esa persona no formaba parte del entrenamiento. Sus contadores reproducen exactamente las matrices de confusión oficiales.

## Cómo iniciar

**Windows:** doble clic en `INICIAR_WINDOWS.bat`. Comprueba que Python esté instalado (3.12 o superior), crea el entorno `.venv` si hace falta e instala las dependencias (la primera vez necesita internet). Después abre el navegador en <http://localhost:8501> (o en el 8502 si el 8501 está ocupado). Para cerrar la app, cierre la ventana de la consola.

**Cualquier sistema:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

Probado con Python 3.14.7 en Windows 10; las versiones fijadas en `requirements.txt` tienen paquetes para Python 3.12, 3.13 y 3.14.

## Datos

`data/` ya viene preparada: resultados oficiales en Parquet, señales filtradas para visualización (`data/senales/`) y fragmentos de señal original frente a procesada. Para regenerarla desde las fuentes del repositorio:

```bash
python scripts/preparar_datos.py       # resultados oficiales y tabla común (verifica el MD5)
python scripts/preparar_senales.py     # señales de WESAD para el simulador (requiere datos/WESAD)
python scripts/preparar_fragmentos.py  # fragmentos de la página Metodología (requiere datos/WESAD)
```

`preparar_datos.py` necesita la tabla común descomprimida en `pipeline/tabla_comun/`. Los filtros de `data/senales/` son solo para visualización y están documentados en `data/senales/info.json`.

## Verificación

```bash
python tests/verificar_cifras.py
```

Realiza 24 comprobaciones: el MD5 de la tabla, los 121 852 segmentos, el F1 oficial recalculado desde las predicciones, que los contadores del simulador reproducen las matrices de confusión oficiales y que cada cifra escrita en las páginas tiene una fuente en [`docs/FUENTES_DE_CIFRAS.md`](docs/FUENTES_DE_CIFRAS.md) o en `data/`.

## Organización

- `app.py`: configuración, encabezado, pestañas y enrutado.
- `paginas/`: una página por pestaña.
- `nucleo/`: datos (`datos.py`), estilo y paleta (`estilo.py`), textos y nombres clínicos (`textos.py`), componentes comunes (`componentes.py`) y el componente del simulador (`simulador.py`, con su JavaScript y CSS en `nucleo/web/`).
- `scripts/`: preparación de datos y revisión del entorno (`verificar_entorno.py`).
- `tests/`: verificación de cifras.
- `docs/FUENTES_DE_CIFRAS.md`: fuente de cada cifra que muestra el aplicativo.
- `static/`: logos, imágenes de equipos y tipografía.

Herramienta de investigación y divulgación: no es una herramienta de diagnóstico clínico.
