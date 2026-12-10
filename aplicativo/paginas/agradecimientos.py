"""Agradecimientos: entidades que apoyaron el proyecto. Última página: sin "siguiente paso".

Tres tarjetas iguales con logo (o, para el Grupo de Investigación en Automática,
que no tiene logo, su nombre sobre un recuadro petróleo del mismo tamaño) y una
frase de agradecimiento.
"""
from html import escape

import streamlit as st

from nucleo import componentes, estilo, textos

componentes.gancho("Agradecimientos", "Este proyecto fue posible gracias al apoyo de:")
st.space("small")


def zona_logo(entidad: dict) -> str:
    if entidad["logo"]:
        return (f'<div class="zona-logo"><img src="app/{escape(entidad["logo"])}" '
                f'alt="Logo de {escape(entidad["entidad"])}"></div>')
    # Sin logo: nombre destacado sobre petróleo, con un ícono discreto
    return (f'<div class="zona-logo sin-logo"><span class="icono">settings_suggest</span>'
            f'<span class="nombre-grande">{escape(entidad["entidad"])}</span></div>')


def nombre_entidad(entidad: dict) -> str:
    """Nombre bajo el logo; sin logo, el nombre ya va destacado en el recuadro petróleo."""
    if not entidad["logo"]:
        return ""
    detalle = f'<span>{escape(entidad["detalle"])}</span>' if entidad.get("detalle") else ""
    return f'<p class="entidad">{escape(entidad["entidad"])}{detalle}</p>'


tarjetas = "".join(
    f'<div class="recuadro gracias">{zona_logo(e)}{nombre_entidad(e)}'
    f'<p class="frase-gracias">{escape(e["texto"])}</p></div>'
    for e in textos.AGRADECIMIENTOS
)
st.html(f"""<div class="agradecimientos">{tarjetas}</div>
<p class="cierre-gracias">{escape(textos.AGRADECIMIENTOS_CIERRE)}</p>
<style>
.agradecimientos {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:1rem; }}
.gracias {{ justify-content:flex-start; gap:0.6rem; }}
.gracias .zona-logo {{ height:130px; display:flex; align-items:center; justify-content:center;
  border-radius:12px; padding:0.6rem; }}
.gracias .zona-logo img {{ max-height:100%; max-width:100%; width:auto; height:auto; object-fit:contain; }}
.gracias .zona-logo.sin-logo {{ background:{estilo.FRANJA_FIN}; color:#ffffff; flex-direction:column; gap:0.35rem; }}
.gracias .zona-logo .icono {{ font-family:'Material Symbols Rounded'; font-size:1.9rem; line-height:1;
  color:#9fd3cf; font-weight:400; }}
.gracias .zona-logo .nombre-grande {{ font-size:1.25rem; font-weight:750; text-align:center; line-height:1.2; }}
.gracias .entidad {{ font-weight:720; font-size:1.02rem; margin:0.3rem 0 0 0; color:{estilo.TEXTO};
  text-align:center; }}
.gracias .entidad span {{ display:block; font-weight:500; font-size:0.85rem; color:{estilo.TEXTO_SUAVE}; }}
.gracias .frase-gracias {{ margin:0; text-align:justify; hyphens:auto; color:{estilo.TEXTO}; }}
.cierre-gracias {{ text-align:center; font-size:1.5rem; font-weight:700; color:{estilo.TEXTO}; margin:2.2rem 0 1rem 0; }}
</style>""")
