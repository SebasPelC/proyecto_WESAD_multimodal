"""Paleta, CSS y formato común de las gráficas Plotly.

El tema base (colores de fondo, texto y primario) está en .streamlit/config.toml
y no se cambia. Aquí van los colores propios del proyecto y el CSS de la franja
superior, las pestañas tipo carpeta y las tarjetas.
"""
from __future__ import annotations

import plotly.graph_objects as go

# --- Tema base (copiado de config.toml para usarlo en gráficas y CSS) ---
PRIMARIO = "#0e7979"
FONDO = "#f4f8f5"
FONDO_2 = "#eaf4ef"
TEXTO = "#173e45"
TEXTO_SUAVE = "#4f6f73"
BORDE = "#d3e3dc"
BLANCO = "#ffffff"
FRANJA_INICIO = "#122b3b"
FRANJA_FIN = "#145767"

# --- Señales (colores del video ajustados a fondo claro) ---
SENALES = {
    "ECG": "#0e9478",   # teal
    "EDA": "#c98a0c",   # ámbar
    "RESP": "#2a7fd4",  # azul
}
ESTRES = "#e5533f"      # coral

# --- Condiciones del protocolo (franjas suaves) ---
CONDICIONES = {
    1: {"nombre": "Reposo", "color": "#8aa6b4"},
    2: {"nombre": "Estrés", "color": ESTRES},
    3: {"nombre": "Diversión", "color": "#b9a3dd"},
}
OPACIDAD_FRANJA = {1: 0.16, 2: 0.16, 3: 0.22}

# --- Modelos: colores propios + estilo de línea (redundancia para daltonismo) ---
# Elegidos para no confundirse con las señales ni con las condiciones, también
# en deuteranopía y protanopía (simulación Machado 2009).
MODELOS = {
    "adaboost": {"nombre": "AdaBoost", "color": "#7b1fa2", "linea": "solid", "simbolo": "circle"},
    "rf": {"nombre": "Random Forest", "color": "#795548", "linea": "dash", "simbolo": "diamond"},
    "lda": {"nombre": "LDA", "color": "#212121", "linea": "dot", "simbolo": "square"},
}
# Orden de presentación en toda la app: de menos a más complejo
ORDEN_MODELOS = ["lda", "rf", "adaboost"]
ORDEN_SENALES = ["ECG", "EDA", "RESP"]

# Configuración de la barra de Plotly: mínima y sin logo
CONFIG_PLOTLY = {
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "select2d", "lasso2d", "autoScale2d", "toggleSpikelines",
        "hoverClosestCartesian", "hoverCompareCartesian",
    ],
    "locale": "es",
}

# Pestañas: ancho fijo para poder calcular la posición del marcador
ANCHO_PESTANA = 168
SEPARACION_PESTANA = 6


def con_alfa(color_hex: str, alfa: float) -> str:
    c = color_hex.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alfa})"


def formato_grafica(fig: go.Figure, alto: int = 360, leyenda: bool = True,
                    margen: dict | None = None) -> go.Figure:
    """Estilo común de todas las gráficas."""
    fig.update_layout(
        height=alto,
        font=dict(family="Inter, sans-serif", size=13, color=TEXTO),
        paper_bgcolor=BLANCO,
        plot_bgcolor=BLANCO,
        margin=margen or dict(l=64, r=24, t=36, b=48),
        showlegend=leyenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family="Inter, sans-serif", size=12), bgcolor=BLANCO),
        separators=". ",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#edf2ef", zeroline=False,
                     linecolor=BORDE, ticks="outside", tickcolor=BORDE)
    fig.update_yaxes(showgrid=True, gridcolor="#edf2ef", zeroline=False,
                     linecolor=BORDE, ticks="outside", tickcolor=BORDE)
    return fig


# ---------------------------------------------------------------------------
# CSS global
# ---------------------------------------------------------------------------
CSS = f"""
<style>
/* Los st.html que solo traen un script (idioma, volver arriba) no ocupan lugar ni suman separación;
   si no, dejan una franja blanca sobre el encabezado */
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > script:only-child) {{ display: none; }}
/* Sin encabezado nativo ni anclas junto a los títulos */
header[data-testid="stHeader"] {{ display: none; }}
[data-testid="stHeaderActionElements"], .stMarkdown h1 a, .stMarkdown h2 a,
.stMarkdown h3 a, .stMarkdown h4 a {{ display: none !important; }}

/* Contenedor principal: ancho máximo legible y sin margen superior */
[data-testid="stMain"] {{ overflow-x: hidden; }}
[data-testid="stMainBlockContainer"] {{
  max-width: 1320px; padding: 0 2.5rem 3rem 2.5rem;
}}

/* ---------- Franja superior (ancho completo) ---------- */
.st-key-franja {{
  width: 100vw !important; min-width: 100vw; max-width: 100vw; margin-left: calc(50% - 50vw);
  background: radial-gradient(circle at 92% 0%, #2a7f86 0%, transparent 42%),
              linear-gradient(112deg, {FRANJA_INICIO}, {FRANJA_FIN});
  padding: 2.4rem 0 0 0; gap: 1.6rem;
}}
.st-key-franja > div {{ max-width: 1320px; margin: 0 auto; width: 100%;
  padding-left: 2.5rem; padding-right: 2.5rem; box-sizing: border-box; }}
.encabezado-titulo {{ color: #ffffff; font-size: 1.62rem; font-weight: 750;
  line-height: 1.22; letter-spacing: -0.01em; margin: 0; }}
.encabezado-linea {{ color: #cfe6e4; font-size: 0.93rem; font-weight: 450;
  margin: 0.35rem 0 0 0; letter-spacing: 0.005em; }}

/* ---------- Pestañas tipo carpeta ---------- */
.st-key-pestanas {{ position: relative; align-items: flex-end; flex-wrap: nowrap;
  gap: {SEPARACION_PESTANA}px !important; margin-bottom: -1px; }}
.st-key-pestanas .stButton button {{
  width: {ANCHO_PESTANA}px; min-height: 42px; margin-top: 6px;
  background: #c9dcd4; color: #2f5459; border: none;
  border-radius: 12px 12px 0 0; font-weight: 600;
  box-shadow: inset 0 -7px 9px -7px rgba(9, 35, 45, 0.35);
  transition: background 160ms ease, color 160ms ease, margin-top 160ms ease, min-height 160ms ease;
}}
.st-key-pestanas .stButton button:hover {{ background: #dbe9e3; color: {TEXTO}; }}
.st-key-pestanas .stButton button:focus:not(:active) {{ border: none; }}
.st-key-pestanas .stButton button p {{ font-size: 0.98rem; }}

/* Marcador que se desliza sobre la pestaña activa (pseudo-elemento de la fila) */
.st-key-pestanas::before {{ content: ""; position: absolute; left: 0; top: 0;
  width: {ANCHO_PESTANA}px; height: 4px; z-index: 3; pointer-events: none; border-radius: 4px 4px 0 0;
  background: linear-gradient(90deg, {SENALES['ECG']}, {SENALES['EDA']}, {SENALES['RESP']}); }}

/* Entrada del contenido de cada página */
@keyframes entrar {{
  from {{ opacity: 0; transform: translateY(10px); }}
  to   {{ opacity: 1; transform: translateY(0); }}
}}
[class*="st-key-pagina_"] {{ animation: entrar 300ms ease-out both; padding-top: 1.6rem; }}
/* Resultados y Proyección: menos espacio entre secciones y filas */
.st-key-pagina_resultados, .st-key-pagina_proyeccion {{ gap: 0.75rem; }}
:is(.st-key-pagina_resultados, .st-key-pagina_proyeccion) h2 {{ padding-top: 0.5rem; padding-bottom: 0.2rem; }}
:is(.st-key-pagina_resultados, .st-key-pagina_proyeccion) h3 {{ padding-top: 0.2rem; padding-bottom: 0.1rem; }}

/* ---------- Recuadros ----------
   Un solo relleno por tipo de recuadro, definido aquí y en ningún otro sitio.
   Las páginas usan estas variables (también el componente del simulador, que
   las hereda dentro de su raíz). */
:root {{
  --relleno-recuadro: 1.1rem 1.3rem;  /* tarjetas, contenedores con borde, matrices, listas */
  --relleno-celda: 0.7rem 0.85rem;    /* celdas de matriz y cajas de contadores */
  --relleno-mensaje: 0.9rem 1.2rem;   /* mensajes clave */
  --relleno-gancho: 2.2rem 2.4rem;    /* bloque oscuro al inicio de cada página */
  --radio-recuadro: 16px;
}}
/* Contenedores con borde de Streamlit: todos llevan clave "recuadro_…" */
[class*="st-key-recuadro_"], [class*="st-key-siguiente_"] {{
  padding: var(--relleno-recuadro) !important; background: #ffffff; justify-content: center;
}}
[class*="st-key-siguiente_"] {{ border-left: 5px solid {PRIMARIO} !important; }}
[class*="st-key-clave_"] {{
  background: #ffffff; border: 1px solid {BORDE}; border-left: 5px solid {PRIMARIO};
  border-radius: 12px; padding: var(--relleno-mensaje); height: auto !important; justify-content: center;
}}
[class*="st-key-clave_"] p {{ margin: 0; font-size: 1.02rem; text-align: center !important; }}
[class*="st-key-clave_"] [data-testid="stIconMaterial"] {{ color: {PRIMARIO}; }}
/* Recuadros hechos con HTML propio */
.recuadro {{
  background: #ffffff; border: 1px solid {BORDE}; border-radius: var(--radio-recuadro);
  padding: var(--relleno-recuadro); display: flex; flex-direction: column; justify-content: center;
}}
/* Sin huecos arriba o abajo por los márgenes del primer y el último párrafo */
:is([class*="st-key-recuadro_"], [class*="st-key-siguiente_"], [class*="st-key-clave_"], .recuadro, .gancho)
  :is(p, ul, ol, li):first-child {{ margin-top: 0; }}
:is([class*="st-key-recuadro_"], [class*="st-key-siguiente_"], [class*="st-key-clave_"], .recuadro, .gancho)
  :is(p, ul, ol, li):last-child {{ margin-bottom: 0; }}
/* Streamlit compensa el margen del último párrafo con un margen negativo en el contenedor de
   Markdown; como aquí ese margen es 0, el contenedor también va sin margen (si no, el texto se sale
   por abajo y queda pegado al borde) */
:is([class*="st-key-recuadro_"], [class*="st-key-siguiente_"], [class*="st-key-clave_"])
  [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
/* Texto justificado con división de palabras en español (lang="es" en el documento).
   Solo párrafos sin clase y elementos de lista: títulos, cifras y etiquetas tienen clase y no cambian. */
:is([class*="st-key-recuadro_"], [class*="st-key-clave_"], .recuadro, .gancho, [data-testid="stExpanderDetails"])
  :is(p:not([class]), li) {{
  text-align: justify; hyphens: auto; -webkit-hyphens: auto;
}}

/* ---------- Componentes ---------- */
.gancho {{
  border-radius: 20px; padding: var(--relleno-gancho); color: #ffffff;
  background: radial-gradient(circle at 90% 10%, #2a8c8a 0%, transparent 45%),
              linear-gradient(112deg, {FRANJA_INICIO}, {FRANJA_FIN});
}}
.gancho h2 {{ color: #ffffff; font-size: 2.05rem; line-height: 1.2; margin: 0; font-weight: 750; }}
.gancho p {{ color: #d6ecea; font-size: 1.08rem; margin: 0.8rem 0 0 0; line-height: 1.55; max-width: 60rem; }}

.tarjeta-siguiente {{ border-left: 5px solid {PRIMARIO}; }}
.etiqueta-siguiente {{ color: {PRIMARIO}; font-size: 0.8rem; font-weight: 700;
  letter-spacing: 0.08em; text-transform: uppercase; margin: 0; }}

.cifra {{ font-size: 2.6rem; font-weight: 780; line-height: 1.05; margin: 0; }}
.cifra-texto {{ color: {TEXTO_SUAVE}; font-size: 0.95rem; margin: 0.25rem 0 0 0; }}

.mensaje-clave {{ display: flex; gap: 0.7rem; align-items: center;
  background: #ffffff; border: 1px solid {BORDE}; border-left: 5px solid {PRIMARIO};
  border-radius: 12px; padding: 0.85rem 1.1rem; font-weight: 600; color: {TEXTO}; }}

.paleta {{ display: flex; gap: 0.6rem; flex-wrap: wrap; }}
.muestra {{ display: flex; align-items: center; gap: 0.45rem; background: #ffffff;
  border: 1px solid {BORDE}; border-radius: 999px; padding: 0.3rem 0.8rem 0.3rem 0.35rem;
  font-size: 0.9rem; }}
.muestra span.punto {{ width: 1.05rem; height: 1.05rem; border-radius: 50%; display: inline-block; }}

/* Tarjetas de altura igual */
.st-key-tarjetas-iguales [data-testid="stVerticalBlockBorderWrapper"] {{ height: 100%; }}
[data-testid="stPlotlyChart"] {{ border-radius: 14px; overflow: hidden; border: 1px solid {BORDE}; }}
</style>
"""


def css_marcador(indice_anterior: int, indice_actual: int) -> str:
    """CSS del marcador: se desliza de la pestaña anterior a la actual.

    El nombre de la animación cambia con cada transición para que el navegador
    la vuelva a reproducir.
    """
    paso = ANCHO_PESTANA + SEPARACION_PESTANA
    x0, x1 = indice_anterior * paso, indice_actual * paso
    nombre = f"deslizar_{indice_anterior}_{indice_actual}"
    return f"""<style>
@keyframes {nombre} {{ from {{ transform: translateX({x0}px); }} to {{ transform: translateX({x1}px); }} }}
.st-key-pestanas::before {{ transform: translateX({x1}px); animation: {nombre} 320ms cubic-bezier(.3,.7,.3,1) both; }}
</style>"""


def css_pestana_activa(clave: str) -> str:
    """La pestaña activa toma el color del fondo y pierde el borde inferior."""
    return f"""<style>
.st-key-{clave} .stButton button, .st-key-{clave} button {{
  background: {FONDO} !important; color: {PRIMARIO} !important;
  min-height: 48px; margin-top: 0; box-shadow: none !important; font-weight: 700;
}}
</style>"""
