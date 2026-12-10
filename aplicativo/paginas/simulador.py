"""Simulador: señales y decisión del modelo (sección prioritaria).

Arriba, la sesión completa de un participante (ECG, EDA y RESP). Abajo, la
reproducción de la probabilidad de estrés que dieron los modelos oficiales,
solo en reposo, estrés y diversión (eje comprimido). La reproducción corre en
el navegador (nucleo/simulador.py) para que la gráfica no parpadee.
"""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from nucleo import componentes, datos, estilo, textos
from nucleo.simulador import simulador

datos.verificar_o_detener()

MARGEN = dict(l=78, r=24, t=30, b=46)
UNIDADES = {"ECG": "mV", "EDA": "µS", "RESP": "%"}
OPCIONES_MODELO = [*estilo.ORDEN_MODELOS, "todos"]
DETALLE_S = 30.0   # segundos que muestra el acercamiento

st.session_state.setdefault("sim_sujeto", "S2")
st.session_state.setdefault("sim_modelo", "todos")


@st.cache_data(show_spinner=False, max_entries=20)
def vista_general(sujeto: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Diezmado mín/máx (unos 5 000 puntos por panel), tiempo en minutos."""
    s = datos.senal(sujeto)
    salida = {}
    for senal in estilo.ORDEN_SENALES:
        t, x = (s["t_ecg"], s["ecg"]) if senal == "ECG" else (s["t_lenta"], s[senal.lower()])
        tt, xx = datos.min_max(t, x, 5000)
        salida[senal] = (tt / 60, xx)
    return salida


def tramos_de(sujeto: str):
    tr = datos.tramos()
    return tr[tr["sujeto"] == sujeto].sort_values("inicio_s")


def agregar_franjas(fig: go.Figure, sujeto: str, etiquetas: bool = True) -> None:
    """Franjas de condición (reposo, estrés, diversión) en toda la altura de la figura."""
    for _, f in tramos_de(sujeto).iterrows():
        cond = estilo.CONDICIONES[int(f["etiqueta"])]
        fig.add_shape(type="rect", xref="x", yref="paper", x0=f["inicio_s"] / 60, x1=f["fin_s"] / 60,
                      y0=0, y1=1, fillcolor=cond["color"], opacity=estilo.OPACIDAD_FRANJA[int(f["etiqueta"])],
                      line_width=0, layer="below")
        if etiquetas:
            fig.add_annotation(x=(f["inicio_s"] + f["fin_s"]) / 120, y=1.0, xref="x", yref="paper",
                               text=f"<b>{cond['nombre']}</b>", showarrow=False, yanchor="bottom",
                               font=dict(size=12, color=estilo.ESTRES if f["etiqueta"] == 2 else estilo.TEXTO))


@st.cache_data(show_spinner=False, max_entries=20)
def rango_robusto(sujeto: str) -> dict[str, list[float]]:
    """Rango vertical por percentiles (0.05–99.95 %) para que los artefactos no aplasten la señal."""
    s = datos.senal(sujeto)
    salida = {}
    for senal in estilo.ORDEN_SENALES:
        x = s["ecg"] if senal == "ECG" else s[senal.lower()]
        a, b = np.nanpercentile(x, [0.05, 99.95])
        margen = 0.12 * (b - a)
        salida[senal] = [float(a - margen), float(b + margen)]
    return salida


def figura_senales(sujeto: str, datos_senal: dict, x_rango: tuple[float, float], alto: int,
                   franjas: bool = True, marca: tuple[float, float] | None = None,
                   rangos: dict[str, list[float]] | None = None) -> go.Figure:
    """Tres paneles iguales y apilados, con eje de tiempo compartido."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.045)
    for fila, senal in enumerate(estilo.ORDEN_SENALES, start=1):
        t, x = datos_senal[senal]
        fig.add_trace(go.Scatter(x=t, y=x, mode="lines", name=textos.NOMBRE_SENAL[senal],
                                 line=dict(color=estilo.SENALES[senal], width=1.1),
                                 hovertemplate="%{x:.2f} min<br>%{y:.2f} " + UNIDADES[senal] + "<extra></extra>"),
                      row=fila, col=1)
        fig.update_yaxes(title_text=f"{senal} ({UNIDADES[senal]})", row=fila, col=1,
                         title_font=dict(color=estilo.SENALES[senal], size=13))
        if rangos:
            fig.update_yaxes(range=rangos[senal], row=fila, col=1)
    if franjas:
        agregar_franjas(fig, sujeto)
    if marca:
        fig.add_shape(type="rect", xref="x", yref="paper", x0=marca[0], x1=marca[1], y0=0, y1=1,
                      line=dict(color=estilo.TEXTO, width=1.5), fillcolor="rgba(0,0,0,0)")
    estilo.formato_grafica(fig, alto=alto, leyenda=False, margen=MARGEN)
    fig.update_xaxes(range=list(x_rango))
    fig.update_xaxes(title_text="Tiempo desde el inicio del registro (min)", row=3, col=1)
    return fig


# ---------------------------------------------------------------------------
# Gancho: la señal completa
# ---------------------------------------------------------------------------
componentes.titulo("Lo que registra el cuerpo y lo que decide el modelo")

sujeto = st.session_state["sim_sujeto"]
duracion = datos.senal(sujeto)["duracion"]

with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    st.selectbox("Participante", datos.SUJETOS, key="sim_sujeto", width=200)
    st.caption(f"Sesión completa de {sujeto}: {duracion / 60:.0f} minutos de registro con la banda de pecho. "
               "Las franjas marcan las condiciones del protocolo.")

# Tramo del acercamiento (se marca con un recuadro en la vista general)
tr_s = tramos_de(sujeto)
estres = tr_s[tr_s["etiqueta"] == 2]
maximo = float((duracion - DETALLE_S) / 60)
defecto = round(min(float(estres["inicio_s"].iloc[0] / 60 + 2) if len(estres) else 1.0, maximo), 1)
clave_minuto = f"sim_minuto_{sujeto}"
marca = None
if st.session_state.get("sim_detalle"):
    m0 = st.session_state.get(clave_minuto, defecto)
    marca = (m0, m0 + DETALLE_S / 60)

fig_general = figura_senales(sujeto, vista_general(sujeto), (0, duracion / 60), alto=450, marca=marca,
                             rangos=rango_robusto(sujeto))
st.plotly_chart(fig_general, config=estilo.CONFIG_PLOTLY, key="sim_general",
                alt=f"Electrocardiograma, actividad electrodérmica y respiración de {sujeto} durante la sesión completa")

# Acercamiento a resolución completa
detalle = st.expander("Acercar a resolución completa: latidos y ciclos respiratorios",
                      icon=":material/zoom_in:", key="sim_detalle", on_change="rerun")
if detalle.open:
    with detalle:
        inicio_min = st.slider("Minuto de inicio", 0.0, maximo, value=defecto, step=0.1,
                               format="%.1f min", key=clave_minuto)
        a, b = inicio_min * 60, inicio_min * 60 + DETALLE_S
        s = datos.senal(sujeto)
        cerca = {}
        for senal in estilo.ORDEN_SENALES:
            t, x = (s["t_ecg"], s["ecg"]) if senal == "ECG" else (s["t_lenta"], s[senal.lower()])
            m = (t >= a) & (t <= b)
            cerca[senal] = (t[m] / 60, x[m])
        st.plotly_chart(figura_senales(sujeto, cerca, (a / 60, b / 60), alto=430, franjas=True),
                        config=estilo.CONFIG_PLOTLY, key="sim_cerca",
                        alt=f"Detalle de {DETALLE_S:.0f} segundos de las tres señales de {sujeto}")
        st.caption(f"{DETALLE_S:.0f} segundos a resolución completa del archivo de visualización "
                   f"(ECG a {datos.FS_ECG} muestras por segundo; EDA y RESP a {datos.FS_LENTA}). "
                   "El recuadro en la vista general marca este tramo.")

# ---------------------------------------------------------------------------
# La simulación (componente en el navegador)
# ---------------------------------------------------------------------------
st.space("small")
st.header("La decisión del modelo, minuto a minuto", anchor=False)
componentes.mensaje_clave("El modelo nunca vio a esta persona durante el entrenamiento",
                          icono="visibility_off", clave="nunca_vio")
st.segmented_control(
    "Modelo", OPCIONES_MODELO, key="sim_modelo", required=True,
    format_func=lambda m: "Los tres" if m == "todos" else estilo.MODELOS[m]["nombre"],
)
simulador(sujeto, st.session_state["sim_modelo"])

componentes.siguiente_paso("Los resultados de los 15 participantes", "resultados")
