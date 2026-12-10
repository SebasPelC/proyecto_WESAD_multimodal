"""Componente del simulador: la animación corre en el navegador.

Python calcula una sola vez los datos del participante (`datos.simulacion_sujeto`)
y se los entrega al componente; la curva, la línea del instante actual y los
contadores se animan en JavaScript sin volver a ejecutar Python, así que la
gráfica no parpadea. Los textos vienen de `textos.SIMULADOR`.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from nucleo import datos, estilo, textos

WEB = Path(__file__).resolve().parent / "web"
DURACION_REPRODUCCION = 40  # segundos para recorrer las tres condiciones

_COMPONENTE = st.components.v2.component(
    "simulador_estres",
    html="""<div class="simulador">
  <div class="barra">
    <button type="button" class="reproducir"></button>
    <button type="button" class="reiniciar"></button>
    <span class="estado"></span>
  </div>
  <div class="lienzo"><div class="leyenda"></div><div class="grafica"></div></div>
  <div class="contadores"></div>
  <div class="resultado" hidden></div>
</div>""",
    css=(WEB / "simulador.css").read_text(encoding="utf-8"),
    js=(WEB / "simulador.js").read_text(encoding="utf-8"),
)


def simulador(sujeto: str, modelo: str) -> None:
    """Monta el componente para un participante y un modelo ("todos" = los tres).

    La clave cambia con el participante y el modelo, así que el componente se
    reinicia limpio cada vez que cambian.
    """
    orden = list(estilo.ORDEN_MODELOS) if modelo == "todos" else [modelo]
    d = datos.simulacion_sujeto(sujeto, tuple(orden))
    t = textos.SIMULADOR
    carga = {
        **d,
        "id": f"{sujeto}-{modelo}",
        "orden": orden,
        "duracion": DURACION_REPRODUCCION,
        "umbral": datos.UMBRAL,
        "salto": 2 / 60,  # minutos: más separación que esto corta la curva
        "condiciones": {k: {"nombre": c["nombre"], "color": c["color"], "opacidad": estilo.OPACIDAD_FRANJA[k]}
                        for k, c in estilo.CONDICIONES.items()},
        "estilo_modelos": {m: estilo.MODELOS[m] for m in orden},
        "colores": {"texto": estilo.TEXTO, "suave": estilo.TEXTO_SUAVE, "rejilla": "#e4ece8"},
        "textos": {**t, "resultado": t["resultado"].format(sujeto=sujeto),
                   "alt": t["alt"].format(sujeto=sujeto)},
    }
    _COMPONENTE(data=carga, key=f"simulador_{sujeto}_{modelo}", width="stretch")
