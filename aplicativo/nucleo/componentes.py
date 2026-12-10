"""Piezas visuales comunes: encabezado, pestañas, gancho y "siguiente paso"."""
from __future__ import annotations

from html import escape

import streamlit as st

from nucleo import estilo

# Registro de páginas: (identificador, título de la pestaña, archivo)
PAGINAS = [
    ("inicio", "Inicio", "paginas/inicio.py"),
    ("metodologia", "Metodología", "paginas/metodologia.py"),
    ("simulador", "Simulador", "paginas/simulador.py"),
    ("resultados", "Resultados", "paginas/resultados.py"),
    ("proyeccion", "Proyección", "paginas/proyeccion.py"),
    ("equipo", "Equipo", "paginas/equipo.py"),
    ("agradecimientos", "Agradecimientos", "paginas/agradecimientos.py"),
]
ARCHIVO = {ident: archivo for ident, _, archivo in PAGINAS}
INDICE = {ident: i for i, (ident, _, _) in enumerate(PAGINAS)}

NOMBRE_OFICIAL = "Sistema Analítico para la Detección Temprana de Estrés Laboral en Personal de Salud"
LINEA_INSTITUCIONAL = ("Semillero en Procesamiento de Bioseñales · Grupo de Investigación en Automática · "
                       "Facultad de Ingenierías · Universidad Tecnológica de Pereira")


def ir_a(ident: str) -> None:
    """Navega a otra página (un clic)."""
    st.switch_page(ARCHIVO[ident])


def encabezado(actual: str) -> None:
    """Franja superior petróleo con el nombre oficial y las pestañas tipo carpeta."""
    anterior = st.session_state.get("pagina_anterior", actual)
    with st.container(key="franja", gap=None):
        st.html(
            f'<p class="encabezado-titulo">{escape(NOMBRE_OFICIAL)}</p>'
            f'<p class="encabezado-linea">{escape(LINEA_INSTITUCIONAL)}</p>'
        )
        with st.container(key="pestanas", horizontal=True, gap=None):
            for ident, titulo, _ in PAGINAS:
                if st.button(titulo, key=f"tab_{ident}", width=estilo.ANCHO_PESTANA) and ident != actual:
                    ir_a(ident)
    st.html(estilo.css_pestana_activa(f"tab_{actual}"))
    st.html(estilo.css_marcador(INDICE.get(anterior, 0), INDICE[actual]))
    if anterior != actual:
        subir_al_inicio()
    st.session_state["pagina_anterior"] = actual


def subir_al_inicio() -> None:
    """Al cambiar de página, vuelve a la parte superior."""
    nonce = st.session_state.get("_nonce_scroll", 0) + 1
    st.session_state["_nonce_scroll"] = nonce
    st.html(
        f"""<script>/* {nonce} */
        for (const sel of ['[data-testid="stMain"]', '[data-testid="stAppScrollToBottomContainer"]',
                           '[data-testid="stAppViewContainer"]']) {{
          const el = document.querySelector(sel); if (el) el.scrollTo({{top: 0}});
        }}
        window.scrollTo({{top: 0}});
        </script>""",
        unsafe_allow_javascript=True,
    )


def titulo(texto: str, bajada: str | None = None) -> None:
    st.title(texto, anchor=False)
    if bajada:
        st.markdown(f"<p style='font-size:1.08rem;color:{estilo.TEXTO_SUAVE};margin-top:-0.4rem'>"
                    f"{bajada}</p>", unsafe_allow_html=True)


def gancho(pregunta: str, texto: str | None = None) -> None:
    """Bloque oscuro de impacto al inicio de una página."""
    cuerpo = f"<p>{texto}</p>" if texto else ""
    st.html(f'<div class="gancho"><h2>{pregunta}</h2>{cuerpo}</div>')


def mensaje_clave(texto: str, icono: str = "visibility_off", clave: str = "mensaje") -> None:
    """Mensaje destacado con ícono (Material Symbols, incluidos en Streamlit)."""
    with st.container(key=f"clave_{clave}"):
        st.markdown(f":material/{icono}: **{texto}**")


def siguiente_paso(texto: str, destino: str) -> None:
    """Tarjeta final que conecta con la página siguiente."""
    titulo_destino = dict((i, t) for i, t, _ in PAGINAS)[destino]
    st.space("medium")
    with st.container(border=True, key=f"siguiente_{destino}"):
        col_texto, col_boton = st.columns([4, 1.3], vertical_alignment="center")
        with col_texto:
            st.html(f'<p class="etiqueta-siguiente">Siguiente paso</p>'
                    f'<p style="font-size:1.2rem;font-weight:650;margin:0.25rem 0 0 0">{escape(texto)}</p>')
        with col_boton:
            if st.button(f"Ir a {titulo_destino}", key=f"ir_{destino}", type="primary",
                         icon=":material/arrow_forward:", icon_position="right", width="stretch"):
                ir_a(destino)


def muestra_paleta(colores: dict[str, str]) -> str:
    items = "".join(
        f'<div class="muestra"><span class="punto" style="background:{c}"></span>{escape(n)}</div>'
        for n, c in colores.items()
    )
    return f'<div class="paleta">{items}</div>'
