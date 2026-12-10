"""Metodología: del sensor a la decisión.

Arriba, un mapa de seis bloques; cada bloque lleva a su sección. Cada sección
dice lo esencial en una frase: el detalle lo explica el expositor.
"""
from html import escape

import plotly.graph_objects as go
import streamlit as st

from nucleo import componentes, datos, estilo, textos

datos.verificar_o_detener()

PASOS = textos.METODO_PASOS
FRASE = {ident: frase for ident, _, frase in PASOS}

# ---------------------------------------------------------------------------
# Gancho: mapa de la página (seis bloques; un clic baja a la sección)
# ---------------------------------------------------------------------------
bloques = '<span class="flecha">›</span>'.join(
    f'<a class="bloque" href="#paso-{ident}"><b>{i}</b><span>{escape(nombre)}</span></a>'
    for i, (ident, nombre, _) in enumerate(PASOS, start=1)
)
st.html(f"""<div class="gancho gancho-metodo"><h2>Del sensor a la decisión</h2>
<nav class="mapa">{bloques}</nav></div>
<style>
.gancho-metodo h2 {{ margin-bottom: 0; }}
.mapa {{ display:flex; align-items:stretch; gap:0.35rem; margin-top: 2.6rem; }}
.mapa .bloque {{ flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center;
  gap:0.35rem; padding:0.85rem 0.4rem; border-radius:14px; text-decoration:none;
  background:rgba(255,255,255,0.10); border:1px solid rgba(255,255,255,0.28); color:#ffffff;
  transition: background 160ms ease, transform 160ms ease; }}
.mapa .bloque:hover {{ background:rgba(255,255,255,0.22); transform:translateY(-2px); }}
.mapa .bloque b {{ width:1.9rem; height:1.9rem; border-radius:50%; background:#ffffff; color:{estilo.FRANJA_FIN};
  display:flex; align-items:center; justify-content:center; font-size:0.95rem; }}
.mapa .bloque span {{ font-weight:650; font-size:0.98rem; text-align:center; line-height:1.2; }}
.mapa .flecha {{ color:#9fd3cf; font-size:1.7rem; align-self:center; }}
.ancla-paso {{ scroll-margin-top: 1.2rem; }}
</style>""")
# Streamlit no sigue los enlaces "#ancla": cada bloque desplaza la página hasta su sección
st.html("""<script>
document.querySelectorAll('.mapa a.bloque').forEach((a) => {
  a.onclick = (e) => {
    e.preventDefault();
    const destino = document.getElementById(a.getAttribute('href').slice(1));
    if (destino) destino.scrollIntoView({behavior: 'smooth', block: 'start'});
  };
});
</script>""", unsafe_allow_javascript=True)


def seccion(ident: str) -> None:
    """Encabezado numerado de una sección, con el ancla del mapa y su frase."""
    i = next(n for n, (k, _, _) in enumerate(PASOS, start=1) if k == ident)
    nombre = PASOS[i - 1][1]
    st.space("medium")
    st.html(f'<div id="paso-{ident}" class="ancla-paso titulo-paso"><b>{i}</b><h2>{escape(nombre)}</h2></div>'
            f'<p class="frase-paso">{escape(FRASE[ident])}</p>')


st.html(f"""<style>
.titulo-paso {{ display:flex; align-items:center; gap:0.7rem; }}
.titulo-paso b {{ width:2.1rem; height:2.1rem; border-radius:50%; background:{estilo.PRIMARIO}; color:#ffffff;
  display:flex; align-items:center; justify-content:center; font-size:1.05rem; flex:none; }}
.titulo-paso h2 {{ margin:0; padding:0; font-size:1.75rem; font-weight:720; color:{estilo.TEXTO}; }}
.frase-paso {{ font-size:1.12rem; margin:0.55rem 0 0 2.8rem; max-width:62rem; color:{estilo.TEXTO}; }}
</style>""")

# ---------------------------------------------------------------------------
# 1 y 2. Preprocesamiento y segmentos: un mismo proceso, con la misma señal
# ---------------------------------------------------------------------------
UNIDADES = {"ECG": "mV", "EDA": "µS", "RESP": "%"}
GRIS_ORIGINAL = "#7c8f95"
frag, info_frag = datos.fragmentos()

seccion("preprocesamiento")
st.space("small")
senal_sel = st.segmented_control(
    "Señal", estilo.ORDEN_SENALES, default="ECG", required=True, key="metodo_senal",
    format_func=lambda s: textos.NOMBRE_SENAL[s], label_visibility="collapsed",
)
origen = info_frag[senal_sel]
# Misma escala vertical en las dos gráficas (la de la señal original), para comparar sin engañar
_orig = frag[(frag["senal"] == senal_sel) & (frag["tipo"] == "original")]["valor"]
_margen = 0.06 * float(_orig.max() - _orig.min())
RANGO_Y = [float(_orig.min()) - _margen, float(_orig.max()) + _margen]


def grafica_fragmento(tipo: str) -> go.Figure:
    """Fragmento original (700 Hz, reducido a sus mínimos y máximos para dibujar) o procesado."""
    f = frag[(frag["senal"] == senal_sel) & (frag["tipo"] == tipo)]
    t, x = f["t"].to_numpy(), f["valor"].to_numpy()
    if tipo == "original":
        t, x = datos.min_max(t, x, 6000)
    color = GRIS_ORIGINAL if tipo == "original" else estilo.SENALES[senal_sel]
    fig = go.Figure(go.Scatter(x=t, y=x, mode="lines", line=dict(color=color, width=1.2),
                               hovertemplate="%{x:.2f} s<br>%{y:.3f} " + UNIDADES[senal_sel] + "<extra></extra>"))
    estilo.formato_grafica(fig, alto=250, leyenda=False, margen=dict(l=64, r=16, t=16, b=44))
    fig.update_xaxes(title_text="Tiempo (s)")
    fig.update_yaxes(title_text=f"{senal_sel} ({UNIDADES[senal_sel]})", range=RANGO_Y)
    return fig


col_a, col_b = st.columns(2, gap="medium")
for col, tipo, titulo in zip((col_a, col_b), ("original", "procesada"), textos.PREPROCESAMIENTO_TITULOS):
    with col:
        st.html(f'<p class="titulo-grafica">{escape(titulo)}</p>')
        st.plotly_chart(grafica_fragmento(tipo), config=estilo.CONFIG_PLOTLY, key=f"frag_{tipo}",
                        alt=f"{titulo} de {textos.NOMBRE_SENAL[senal_sel]}")
duracion_frag = origen["fin_s"] - origen["inicio_s"]
nombre_senal = textos.NOMBRE_SENAL[senal_sel]
st.caption(f"Mismo fragmento real de {origen['sujeto']} en {origen['condicion'].lower()}: "
           f"{duracion_frag:.0f} s de {nombre_senal[0].lower() + nombre_senal[1:]}.")

# Segmentos: la señal procesada del mismo participante, dividida en segmentos de un minuto.
# En ECG, solo con fin estético, cada "segmento" dibuja 2 s para que se distingan los latidos
# (en 5 minutos el trazado sería una banda); el pie lo aclara.
seccion("segmentos")
N_SEGMENTOS = 5
DURACION_DIBUJO = 2.0 if senal_sel == "ECG" else datos.DURACION_VENTANA  # segundos por segmento dibujado
tr = datos.tramos()
tramo = tr[(tr["sujeto"] == origen["sujeto"]) & (tr["inicio_s"] <= origen["inicio_s"])
           & (tr["fin_s"] >= origen["fin_s"])].iloc[0]
inicio_seg = min(origen["inicio_s"], tramo["fin_s"] - N_SEGMENTOS * DURACION_DIBUJO)
inicio_seg = max(inicio_seg, tramo["inicio_s"])
fin_seg = inicio_seg + N_SEGMENTOS * DURACION_DIBUJO
s_sel = datos.senal(origen["sujeto"])
t_sel, x_sel = ((s_sel["t_ecg"], s_sel["ecg"]) if senal_sel == "ECG"
                else (s_sel["t_lenta"], s_sel[senal_sel.lower()]))
m = (t_sel >= inicio_seg) & (t_sel < fin_seg)
# Eje en "segmentos": 1 unidad = un segmento
t_min, x_tr = datos.min_max((t_sel[m] - inicio_seg) / DURACION_DIBUJO, x_sel[m], 6000)

fig = go.Figure()
for k in range(N_SEGMENTOS):
    # Cada segmento es un recuadro visible: relleno en tonos alternos, borde y una pequeña separación
    fig.add_shape(type="rect", xref="x", yref="paper", x0=k + 0.015, x1=k + 0.985, y0=0, y1=1, layer="below",
                  fillcolor=estilo.con_alfa(estilo.PRIMARIO, 0.26 if k % 2 == 0 else 0.13),
                  line=dict(color=estilo.con_alfa(estilo.PRIMARIO, 0.75), width=1.5))
    fig.add_annotation(x=k + 0.5, y=1.0, xref="x", yref="paper", yanchor="bottom", showarrow=False,
                       text=f"<b>Segmento {k + 1}</b>", font=dict(size=13, color=estilo.PRIMARIO))
fig.add_trace(go.Scatter(x=t_min, y=x_tr, mode="lines", line=dict(color=estilo.SENALES[senal_sel], width=1.1),
                         hoverinfo="skip"))
estilo.formato_grafica(fig, alto=260, leyenda=False, margen=dict(l=64, r=16, t=30, b=44))
fig.update_xaxes(range=[0, N_SEGMENTOS], dtick=1, showgrid=False,
                 title_text="Tiempo" if senal_sel == "ECG" else "Tiempo (min)",
                 showticklabels=senal_sel != "ECG")
fig.update_yaxes(title_text=f"{senal_sel} ({UNIDADES[senal_sel]})")
st.plotly_chart(fig, config=estilo.CONFIG_PLOTLY, key="segmentos",
                alt="Señal procesada dividida en segmentos de un minuto")
st.caption(textos.SEGMENTOS_NOTA + (" " + textos.SEGMENTOS_NOTA_ECG if senal_sel == "ECG" else ""))
st.html(f"""<style>
.titulo-grafica {{ font-weight:700; margin:0 0 0.3rem 0; color:{estilo.TEXTO}; }}
.st-key-metodo_senal {{ margin-left: 2.8rem; }}
</style>""")

# ---------------------------------------------------------------------------
# 3. Características: tres desplegables (ECG, EDA, RESP) con sus variables agrupadas
# ---------------------------------------------------------------------------
seccion("caracteristicas")
st.space("small")
resp_principales = set(datos.variables_resp_principales(datos.tabla("shap_importancia.parquet"),
                                                        textos.N_RESP_MOSTRADAS))
TINTES = (0.07, 0.14, 0.22)  # un tono suave distinto por grupo, en la gama de la señal
columnas = st.columns(3, gap="medium")
for col, senal in zip(columnas, estilo.ORDEN_SENALES):
    variables = textos.VARIABLES[senal]
    grupos_html = ""
    n_mostradas = 0
    for (titulo_grupo, columnas_grupo), alfa in zip(textos.GRUPOS_VARIABLES[senal], TINTES):
        if senal == "RESP":
            columnas_grupo = [c for c in columnas_grupo if c in resp_principales]
        n_mostradas += len(columnas_grupo)
        filas = "".join(
            f"<tr><td>{escape(variables[c][0])}</td><td class='unidad'>{escape(variables[c][1] or '')}</td></tr>"
            for c in columnas_grupo
        )
        grupos_html += (f'<div class="grupo-var" style="background:{estilo.con_alfa(estilo.SENALES[senal], alfa)}">'
                        f'<p class="titulo-grupo">{escape(titulo_grupo)}</p><table>{filas}</table></div>')
    total = len(variables)
    etiqueta = (f"{textos.NOMBRE_SENAL[senal]} · {total} variables" if n_mostradas == total
                else f"{textos.NOMBRE_SENAL[senal]} · {n_mostradas} de {total} variables")
    with col, st.expander(etiqueta, key=f"variables_{senal}"):
        st.html(f'<div class="grupos" style="--color:{estilo.SENALES[senal]}">{grupos_html}</div>')
        if senal == "RESP":
            st.caption(textos.NOTA_RESP)
st.html(f"""<style>
.grupos {{ display:flex; flex-direction:column; gap:0.5rem; }}
.grupo-var {{ border-radius:12px; padding:var(--relleno-celda); border-left:4px solid var(--color); }}
.grupo-var .titulo-grupo {{ font-weight:700; font-size:0.86rem; margin:0 0 0.2rem 0; color:{estilo.TEXTO}; }}
.grupo-var table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
.grupo-var td {{ padding:0.18rem 0; vertical-align:top; }}
.grupo-var td.unidad {{ text-align:right; color:{estilo.TEXTO_SUAVE}; padding-left:0.6rem; white-space:nowrap; }}
</style>""")

# ---------------------------------------------------------------------------
# 4. Modelos: título y esquema visual de cada algoritmo
# ---------------------------------------------------------------------------
def esquema(modelo: str) -> str:
    """Esquema visual simple de cada algoritmo (SVG)."""
    c = estilo.MODELOS[modelo]["color"]
    gris, coral = "#9fb3bb", estilo.ESTRES

    def arbol(x: float, y: float, s: float = 1.0, color: str = c) -> str:
        return (f'<g transform="translate({x},{y}) scale({s})" stroke="{color}" stroke-width="2" fill="none">'
                f'<line x1="0" y1="0" x2="-14" y2="18"/><line x1="0" y1="0" x2="14" y2="18"/>'
                f'<line x1="-14" y1="18" x2="-22" y2="34"/><line x1="-14" y1="18" x2="-6" y2="34"/>'
                f'<circle cx="0" cy="0" r="4" fill="{color}"/><circle cx="-14" cy="18" r="3.5" fill="{color}"/>'
                f'<circle cx="14" cy="18" r="3.5" fill="#fff"/><circle cx="-22" cy="34" r="3" fill="#fff"/>'
                f'<circle cx="-6" cy="34" r="3" fill="#fff"/></g>')

    if modelo == "lda":
        puntos_a = [(40, 40), (55, 30), (48, 58), (70, 48), (35, 70), (62, 70), (80, 30), (28, 50)]
        puntos_b = [(150, 90), (170, 78), (160, 105), (185, 98), (140, 110), (178, 118), (195, 80), (155, 125)]
        a = "".join(f'<circle cx="{x}" cy="{y}" r="5" fill="{gris}"/>' for x, y in puntos_a)
        b = "".join(f'<circle cx="{x}" cy="{y}" r="5" fill="{coral}"/>' for x, y in puntos_b)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 230 140" font-family="Inter, Segoe UI, sans-serif">{a}{b}'
                f'<line x1="70" y1="135" x2="185" y2="10" stroke="{c}" stroke-width="3" stroke-dasharray="7 5"/>'
                f'<text x="8" y="132" font-size="11" fill="#4f6f73">no estrés</text>'
                f'<text x="182" y="135" font-size="11" fill="{coral}">estrés</text></svg>')
    if modelo == "rf":
        arboles = "".join(arbol(x, 22) for x in (35, 85, 135, 185))
        votos = "".join(
            f'<rect x="{x - 15}" y="80" width="30" height="18" rx="5" fill="{coral if v else gris}"/>'
            for x, v in zip((35, 85, 135, 185), (1, 1, 0, 1))
        )
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 230 140" font-family="Inter, Segoe UI, sans-serif">{arboles}{votos}'
                f'<text x="115" y="125" font-size="12" text-anchor="middle" fill="#173e45">'
                f'promedio de los árboles → probabilidad</text></svg>')
    # AdaBoost: secuencia de árboles con peso creciente sobre los errores
    seq = "".join(arbol(x, 25, s) for x, s in ((30, 0.8), (95, 0.95), (165, 1.1)))
    flechas = "".join(f'<text x="{x}" y="45" font-size="20" fill="{c}">→</text>' for x in (52, 122))
    errores = "".join(f'<circle cx="{x}" cy="95" r="{r}" fill="{coral}" opacity="0.85"/>'
                      for x, r in ((30, 4), (95, 7), (165, 10)))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 230 140" font-family="Inter, Segoe UI, sans-serif">{seq}{flechas}{errores}'
            f'<text x="115" y="130" font-size="12" text-anchor="middle" fill="#173e45">'
            f'cada árbol insiste en los errores previos</text></svg>')


seccion("modelos")
st.space("small")
columnas = st.columns(3, gap="medium")
for col, modelo in zip(columnas, estilo.ORDEN_MODELOS):
    m = estilo.MODELOS[modelo]
    with col, st.container(border=True, key=f"recuadro_algoritmo_{modelo}"):
        st.html(f'<p class="titulo-modelo" style="--color:{m["color"]}">{m["nombre"]}'
                f'<span>{escape(textos.NOMBRE_LARGO_MODELO[modelo])}</span></p>')
        st.image(esquema(modelo), width="stretch", alt=f"Esquema de cómo decide {m['nombre']}")
st.html("""<style>
.titulo-modelo { font-size:1.2rem; font-weight:720; margin:0; padding-left:0.7rem; border-left:5px solid var(--color); }
.titulo-modelo span { display:block; font-size:0.86rem; font-weight:500; color:#4f6f73; margin-top:0.1rem; }
</style>""")

# ---------------------------------------------------------------------------
# 5. Entrenamiento y evaluación: animación de las 15 vueltas
# ---------------------------------------------------------------------------
seccion("entrenamiento")
st.space("small")
SEG = 1.3  # segundos por vuelta
total = SEG * len(datos.SUJETOS)
fin_activo = 100 / len(datos.SUJETOS)
fichas = "".join(
    f'<div class="ficha" style="animation-delay:{i * SEG:.2f}s"><span>{s}</span></div>'
    for i, s in enumerate(datos.SUJETOS)
)
rotulos = "".join(
    f'<span class="vuelta" style="animation-delay:{i * SEG:.2f}s">Vuelta {i + 1} de {len(datos.SUJETOS)} · '
    f'se evalúa {s}</span>'
    for i, s in enumerate(datos.SUJETOS)
)
st.html(f"""<div class="loso recuadro">
  <div class="loso-cabecera"><div class="rotulos">{rotulos}</div>
    <div class="leyenda"><span class="m entrena"></span>Entrena
      <span class="m evalua"></span>Se evalúa (nunca visto)</div></div>
  <div class="fichas">{fichas}</div>
</div>
<style>
.loso-cabecera {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:0.9rem; }}
.rotulos {{ position:relative; height:1.6rem; flex:1; }}
.vuelta {{ position:absolute; left:0; top:0; opacity:0; font-weight:700; font-size:1.05rem; color:{estilo.TEXTO};
  animation: rotulo {total:.1f}s linear infinite; }}
@keyframes rotulo {{ 0% {{ opacity:1; }} {fin_activo - 0.2:.2f}% {{ opacity:1; }} {fin_activo:.2f}% {{ opacity:0; }} 100% {{ opacity:0; }} }}
.leyenda {{ font-size:0.88rem; color:{estilo.TEXTO_SUAVE}; display:flex; align-items:center; gap:0.4rem; }}
.leyenda .m {{ width:0.9rem; height:0.9rem; border-radius:50%; display:inline-block; margin-left:0.6rem; }}
.m.entrena {{ background:#d7ebe5; border:2px solid {estilo.PRIMARIO}; }}
.m.evalua {{ background:{estilo.FRANJA_INICIO}; border:2px solid {estilo.FRANJA_INICIO}; }}
.fichas {{ display:grid; grid-template-columns: repeat(15, 1fr); gap:0.5rem; }}
.ficha {{ aspect-ratio: 1; border-radius:50%; display:flex; align-items:center; justify-content:center;
  background:#d7ebe5; border:2px solid {estilo.PRIMARIO}; color:{estilo.TEXTO}; font-weight:650; font-size:0.85rem;
  animation: evaluar {total:.1f}s linear infinite; }}
@keyframes evaluar {{
  0% {{ background:{estilo.FRANJA_INICIO}; border-color:{estilo.FRANJA_INICIO}; color:#fff; transform:translateY(10px) scale(1.08); }}
  {fin_activo - 0.2:.2f}% {{ background:{estilo.FRANJA_INICIO}; border-color:{estilo.FRANJA_INICIO}; color:#fff; transform:translateY(10px) scale(1.08); }}
  {fin_activo:.2f}% {{ background:#d7ebe5; border-color:{estilo.PRIMARIO}; color:{estilo.TEXTO}; transform:none; }}
  100% {{ background:#d7ebe5; border-color:{estilo.PRIMARIO}; color:{estilo.TEXTO}; transform:none; }}
}}
</style>""")

# Métricas de evaluación: miden el resultado de la evaluación, por eso cierran esta sección
st.space("small")
filas_metricas = "".join(
    f"<tr><td class='nombre'>{escape(nombre)}</td><td>{escape(que)}</td><td>{escape(lectura)}</td></tr>"
    for _, nombre, que, lectura in textos.METRICAS
)
with st.expander("Métricas de evaluación", key="metricas_evaluacion"):
    st.html(f"""<table class="tabla-metricas"><thead><tr><th>Métrica</th><th>Qué mide</th><th>Cómo se lee</th></tr></thead>
<tbody>{filas_metricas}</tbody></table>
<style>
.tabla-metricas {{ width:100%; border-collapse:collapse; font-size:0.92rem; }}
.tabla-metricas th {{ text-align:left; padding:0.45rem 0.6rem; border-bottom:2px solid {estilo.PRIMARIO}; }}
.tabla-metricas td {{ padding:0.45rem 0.6rem; border-bottom:1px solid #eef3f0; vertical-align:top; }}
.tabla-metricas td.nombre {{ font-weight:650; white-space:nowrap; }}
</style>""")

# ---------------------------------------------------------------------------
# 6. Interpretación: valores de Shapley (solo su texto)
# ---------------------------------------------------------------------------
seccion("interpretacion")

componentes.siguiente_paso("Veamos qué registra el cuerpo y qué decide el modelo", "simulador")
