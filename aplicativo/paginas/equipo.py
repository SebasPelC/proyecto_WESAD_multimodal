"""Equipo: quiénes hicieron el proyecto.

Página simple: gancho, recuadro con los logos institucionales y tarjetas de
personas (círculo con iniciales, nombre, rol, aporte y correo). Los logos se
sirven desde static/logos/ (copias; las fuentes no se modifican).
"""
from html import escape

import streamlit as st

from nucleo import componentes, estilo, textos

STATIC = "app/static/logos"

componentes.gancho("Conoce al equipo detrás del proyecto", componentes.NOMBRE_OFICIAL)
st.space("small")

# ---------------------------------------------------------------------------
# Logos institucionales y la línea de la institución
# ---------------------------------------------------------------------------
lineas = "".join(f"<p class=\"linea\">{escape(t)}</p>" for t in textos.EQUIPO_INSTITUCION)
st.html(f"""<div class="recuadro institucion">
  <div class="logos">
    <img src="{STATIC}/utp.svg" alt="Logo de la Universidad Tecnológica de Pereira" class="logo-utp">
    <span class="divisor"></span>
    <img src="{STATIC}/semillero.jpg" alt="Logo del Semillero en Procesamiento de Bioseñales" class="logo-semillero">
  </div>
  <div class="lineas">{lineas}</div>
</div>""")


# ---------------------------------------------------------------------------
# Tarjetas de personas
# ---------------------------------------------------------------------------
def tarjeta(persona: dict, color: str) -> str:
    aporte = f'<p class="aporte">{escape(persona["aporte"])}</p>' if persona.get("aporte") else ""
    return (f'<div class="recuadro persona">'
            f'<div class="iniciales" style="background:{color}">{escape(persona["iniciales"])}</div>'
            f'<p class="nombre">{escape(persona["nombre"])}</p>'
            f'<p class="rol">{escape(persona["rol"])}</p>{aporte}'
            f'<a class="correo" href="mailto:{escape(persona["correo"])}">{escape(persona["correo"])}</a></div>')


direccion = "".join(tarjeta(p, estilo.FRANJA_FIN) for p in textos.EQUIPO_DIRECCION)
tecnico = "".join(tarjeta(p, estilo.SENALES[p["senal"]]) for p in textos.EQUIPO_TECNICO)
st.html(f"""<p class="titulo-grupo-equipo">Dirección del proyecto</p>
<div class="personas dos">{direccion}</div>
<p class="titulo-grupo-equipo">Equipo técnico</p>
<div class="personas tres">{tecnico}</div>
<style>
.institucion {{ align-items:center; gap:0.9rem; }}
.institucion .logos {{ display:flex; align-items:center; justify-content:center; gap:2.4rem; flex-wrap:wrap; }}
.institucion .logo-utp {{ height:92px; width:auto; }}
.institucion .logo-semillero {{ height:140px; width:auto; }}
.institucion .divisor {{ width:1px; align-self:stretch; background:{estilo.BORDE}; }}
.institucion .lineas p {{ margin:0.15rem 0; text-align:center; color:{estilo.TEXTO}; font-weight:550; }}
.titulo-grupo-equipo {{ font-size:1.35rem; font-weight:720; color:{estilo.TEXTO}; margin:1.4rem 0 0.7rem 0;
  text-align:center; }}
.personas {{ display:grid; gap:1rem; margin:0 auto; }}
.personas.dos {{ grid-template-columns:repeat(2, 1fr); max-width:44rem; }}
.personas.tres {{ grid-template-columns:repeat(3, 1fr); }}
.persona {{ align-items:center; text-align:center; gap:0.25rem; }}
.persona .iniciales {{ width:4.2rem; height:4.2rem; border-radius:50%; color:#ffffff; font-weight:750;
  font-size:1.35rem; display:flex; align-items:center; justify-content:center; margin-bottom:0.5rem;
  letter-spacing:0.02em; }}
.persona .nombre {{ font-weight:720; font-size:1.08rem; margin:0; color:{estilo.TEXTO}; }}
.persona .rol {{ margin:0; color:{estilo.TEXTO_SUAVE}; font-size:0.95rem; }}
.persona .aporte {{ margin:0.35rem 0 0 0; font-weight:600; font-size:0.92rem; color:{estilo.TEXTO}; }}
.persona .correo {{ margin-top:0.5rem; font-size:0.8rem; color:{estilo.PRIMARIO}; text-decoration:none; }}
.persona .correo:hover {{ text-decoration:underline; }}
</style>""")

componentes.siguiente_paso("Agradecimientos", "agradecimientos")
