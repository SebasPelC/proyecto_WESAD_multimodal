"""Inicio: el problema."""
import plotly.graph_objects as go
import streamlit as st

from nucleo import componentes, datos, estilo, textos

datos.verificar_o_detener()

# ---------------------------------------------------------------------------
# Gancho
# ---------------------------------------------------------------------------
componentes.gancho(
    "¿Pueden el corazón, la piel y la respiración indicar cuándo una persona está bajo estrés?",
    textos.INICIO_GANCHO,
)

# ---------------------------------------------------------------------------
# Las tres señales (tarjetas idénticas)
# ---------------------------------------------------------------------------
st.space("medium")
st.header("Tres señales del cuerpo", anchor=False)
st.markdown(textos.INICIO_SENALES_INTRO)

SUJETO_EJEMPLO = "S10"
DURACION_MINIATURA = {"ECG": 5.0, "EDA": 180.0, "RESP": 30.0}  # segundos que muestra cada miniatura


def miniatura(senal: str) -> go.Figure:
    """Fragmento real del registro en reposo, con el mismo tipo de gráfica para las tres señales."""
    s = datos.senal(SUJETO_EJEMPLO)
    tr = datos.tramos()
    inicio = float(tr[(tr["sujeto"] == SUJETO_EJEMPLO) & (tr["etiqueta"] == 1)]["inicio_s"].iloc[0]) + 120
    fin = inicio + DURACION_MINIATURA[senal]
    if senal == "ECG":
        t, x = s["t_ecg"], s["ecg"]
    else:
        t, x = s["t_lenta"], s[senal.lower()]
    m = (t >= inicio) & (t < fin)
    fig = go.Figure(go.Scatter(x=t[m] - inicio, y=x[m], mode="lines", hoverinfo="skip",
                               line=dict(color=estilo.SENALES[senal], width=1.8)))
    estilo.formato_grafica(fig, alto=120, leyenda=False, margen=dict(l=6, r=6, t=6, b=6))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


with st.container(key="tarjetas_senales"):
    columnas = st.columns(3, gap="medium")
    for col, senal in zip(columnas, estilo.ORDEN_SENALES):
        with col, st.container(border=True, height="stretch", key=f"recuadro_tarjeta_{senal}"):
            st.html(f'<p class="titulo-senal" style="--color:{estilo.SENALES[senal]}">'
                    f'{textos.NOMBRE_SENAL[senal]}</p>')
            st.plotly_chart(miniatura(senal), config={"staticPlot": True}, key=f"mini_{senal}",
                            alt=f"Fragmento real de {textos.NOMBRE_SENAL[senal]} en reposo")
            st.markdown(textos.INICIO_TARJETAS[senal])

st.html("""<style>
.titulo-senal { font-size: 1.15rem; font-weight: 700; margin: 0; padding-left: 0.7rem;
  border-left: 5px solid var(--color); color: #173e45; }
[class*="st-key-recuadro_tarjeta_"] [data-testid="stPlotlyChart"] { border: none; }
</style>""")

# ---------------------------------------------------------------------------
# El estudio de referencia
# ---------------------------------------------------------------------------
st.space("medium")
st.header("El estudio de referencia: WESAD", anchor=False)
col_texto, col_tsst = st.columns([1.35, 1], gap="large")
with col_texto:
    st.markdown(textos.INICIO_WESAD)
with col_tsst, st.container(border=True, key="recuadro_tsst"):
    st.markdown("**La prueba de estrés: TSST**")
    st.markdown(textos.INICIO_TSST)

# Línea de tiempo del protocolo (duraciones del artículo, §3.3)
SEGMENTOS = {
    "Reposo": (20.0, estilo.CONDICIONES[1]["color"], "20 min"),
    "Diversión": (392 / 60, estilo.CONDICIONES[3]["color"], "392 s"),
    "Estrés (TSST)": (10.0, estilo.CONDICIONES[2]["color"], "≈ 10 min"),
    "Descanso": (10.0, "#d5dfdb", "10 min"),
    "Meditación": (7.0, "#c4d3cd", "7 min"),
}
ORDENES = {
    "Orden A": ["Reposo", "Diversión", "Meditación", "Estrés (TSST)", "Descanso", "Meditación"],
    "Orden B": ["Reposo", "Estrés (TSST)", "Descanso", "Meditación", "Diversión", "Meditación"],
}
tr = datos.tramos().sort_values(["sujeto", "inicio_s"])
orden_sujeto = tr.groupby("sujeto")["etiqueta"].apply(lambda s: "A" if list(s)[1] == 3 else "B")
conteo = orden_sujeto.value_counts().to_dict()

filas = []
for nombre, partes in ORDENES.items():
    total = sum(SEGMENTOS[p][0] for p in partes)
    bloques = "".join(
        f'<div class="seg" style="flex:{SEGMENTOS[p][0] / total:.4f};background:{SEGMENTOS[p][1]}'
        f'{";color:#fff" if p.startswith("Estrés") else ""}">'
        f'<b>{p}</b><span>{SEGMENTOS[p][2]}</span></div>'
        for p in partes
    )
    n = conteo.get(nombre[-1], 0)
    filas.append(f'<div class="fila"><div class="orden">{nombre}<span>{n} participantes</span></div>'
                 f'<div class="barra">{bloques}</div></div>')
st.html(f"""<div class="protocolo recuadro">
<p class="protocolo-titulo">Protocolo del estudio · dos órdenes para evitar efectos de secuencia</p>
{''.join(filas)}
<p class="protocolo-nota">Para este proyecto se usan reposo, estrés y diversión. Los períodos de meditación
y descanso sirven para volver a la calma y no se analizan.</p>
</div>
<style>
.protocolo-titulo {{ font-weight:650; margin:0 0 0.8rem 0; }}
.protocolo .fila {{ display:flex; align-items:center; gap:1rem; margin:0.45rem 0; }}
.protocolo .orden {{ width:8.5rem; font-weight:650; font-size:0.95rem; line-height:1.2; }}
.protocolo .orden span {{ display:block; font-weight:450; font-size:0.82rem; color:{estilo.TEXTO_SUAVE}; }}
.protocolo .barra {{ flex:1; display:flex; gap:3px; height:3.1rem; }}
.protocolo .seg {{ border-radius:8px; padding:0.3rem 0.5rem; overflow:hidden; display:flex;
  flex-direction:column; justify-content:center; font-size:0.8rem; line-height:1.15; color:#173e45; }}
.protocolo .seg b {{ font-weight:650; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.protocolo .seg span {{ opacity:0.85; white-space:nowrap; }}
.protocolo-nota {{ font-size:0.86rem; color:{estilo.TEXTO_SUAVE}; margin:0.8rem 0 0 0; }}
</style>""")

st.space("small")
componentes.mensaje_clave(textos.INICIO_PRIMER_PASO, icono="flag", clave="primer_paso")

componentes.siguiente_paso("Cómo convertimos estas señales en una decisión", "metodologia")
