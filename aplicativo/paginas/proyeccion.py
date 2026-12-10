"""Proyección: el siguiente paso."""
from html import escape
from pathlib import Path

import streamlit as st

from nucleo import componentes, textos

APP = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Gancho: el siguiente paso, sin afirmar dónde ni cómo se hará
# ---------------------------------------------------------------------------
componentes.gancho(
    "Del laboratorio al personal de salud",
    "El estudio de referencia mostró que el método funciona con personas que el modelo no había visto. "
    "El paso siguiente es validar el método con personal de salud.",
)
st.space("small")

# Piloto: mensaje general en dos partes
columnas = st.columns(2, gap="medium")
for col, (titulo, icono, texto) in zip(columnas, textos.PROYECCION_PILOTO):
    with col, st.container(border=True, height="stretch", key=f"recuadro_piloto_{icono}"):
        st.markdown(f"#### :material/{icono}: {titulo}")
        st.markdown(texto)

# ---------------------------------------------------------------------------
# Requisitos antes de medir (desplegable cerrado)
# ---------------------------------------------------------------------------
st.space("small")
with st.expander("Requisitos antes de medir", key="requisitos"):
    col_req, col_lab = st.columns([1.1, 1], gap="large")
    with col_req:
        for titulo, texto in textos.PROYECCION_REQUISITOS:
            st.markdown(f"**{titulo}.** {texto}")
    with col_lab, st.container(border=True, key="recuadro_laboratorio"):
        st.markdown("**Estrés de laboratorio y estrés laboral**")
        st.markdown(textos.PROYECCION_LABORATORIO)


# ---------------------------------------------------------------------------
# Equipos posibles: foto, nombre y señales; el precio solo se ve al abrir su desplegable
# ---------------------------------------------------------------------------
def euros(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", " ") + " €"


def millones_cop(valor_eur: float) -> str:
    return f"≈ ${valor_eur * textos.EUR_A_COP / 1e6:.1f} millones COP"


st.space("small")
st.header("Equipos posibles", anchor=False)
ANCHO_FOTO = 300  # px: las fotos no dominan la tarjeta
c1, c2 = st.columns(2, gap="medium")
for col, equipo in zip((c1, c2), textos.PROYECCION_EQUIPOS):
    with col, st.container(border=True, height="stretch", key=f"recuadro_equipo_{Path(equipo['foto']).stem}"):
        with st.container(horizontal_alignment="center", gap=None):
            st.image(str(APP / equipo["foto"]), width=ANCHO_FOTO, alt=f"Fotografía del equipo {equipo['nombre']}")
            st.html(f'<p class="credito-foto">{escape(textos.PROYECCION_CREDITO_FOTO)}</p>', width="content")
        st.markdown(f"#### :material/memory: {equipo['nombre']}")
        st.markdown(equipo["mide"])
        with st.expander("Precio de referencia", key=f"precio_{Path(equipo['foto']).stem}"):
            detalle = (f'<p class="detalle-precio">{escape(equipo["detalle_precio"])}</p>'
                       if equipo["detalle_precio"] else "")
            st.html(f'<p class="precio-equipo">≈ {euros(equipo["precio_eur"])}'
                    f'<span>{millones_cop(equipo["precio_eur"])}</span></p>{detalle}'
                    f'<p class="nota-precio">{escape(textos.PROYECCION_NOTA_PRECIOS)}</p>')
st.html("""<style>
.credito-foto { font-size:0.75rem; color:#4f6f73; margin:0.2rem 0 0 0; text-align:center; }
/* Tarjetas de equipo: el desplegable del precio queda al pie, discreto y del ancho de la tarjeta */
[class*="st-key-recuadro_equipo_"] { justify-content:flex-start; }
[class*="st-key-precio_"] { margin-top:auto; border-color:#e4ece8; background:#f7faf8; }
[class*="st-key-precio_"] summary { padding-top:0.35rem; padding-bottom:0.35rem; }
[class*="st-key-precio_"] summary p { font-size:0.85rem; color:#4f6f73; font-weight:550; }
.precio-equipo { font-size:1.15rem; font-weight:720; margin:0; color:#173e45; }
.precio-equipo span { display:block; font-size:0.85rem; font-weight:550; color:#4f6f73; margin-top:0.1rem; }
.detalle-precio, .nota-precio { font-size:0.78rem; color:#4f6f73; margin:0.45rem 0 0 0; text-align:justify; hyphens:auto; }
[class*="st-key-recuadro_equipo_"] [data-testid="stImage"] img { border-radius:12px; }
</style>""")

# ---------------------------------------------------------------------------
# Aclaración final y paso a la página Equipo
# ---------------------------------------------------------------------------
st.space("small")
componentes.mensaje_clave(textos.PROYECCION_ACLARACION, icono="info", clave="no_diagnostico")

componentes.siguiente_paso("Conoce al equipo detrás del proyecto", "equipo")
