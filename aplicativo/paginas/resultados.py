"""Resultados de los 15 participantes, incluidos los cuestionarios.

Todas las cifras salen de data/ (resultados oficiales, config "oficial") salvo
las de cuestionarios, que vienen de docs/FUENTES_DE_CIFRAS.md §5.
"""
from html import escape

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from nucleo import componentes, datos, estilo, textos

datos.verificar_o_detener()

MODELOS = estilo.ORDEN_MODELOS
res = datos.tabla("resumen_metricas.parquet").set_index(["modelo", "metrica"])["media_agrupada"]
mat = datos.tabla("matrices_confusion.parquet")
por_sujeto = datos.tabla("metricas_por_sujeto.parquet")
imp = datos.tabla("shap_importancia.parquet")
grupos = datos.tabla("shap_grupos.parquet")
wesad = datos.tabla("comparacion_wesad.parquet").set_index("algoritmo")


def pct(v: float, dec: int = 1) -> str:
    return f"{100 * v:.{dec}f} %"


def miles(n: float, dec: int = 0) -> str:
    return f"{n:,.{dec}f}".replace(",", " ")


# ---------------------------------------------------------------------------
# Gancho: F1 de los tres modelos
# ---------------------------------------------------------------------------
tarjetas = "".join(
    f'<div class="f1-tarjeta" style="--color:{estilo.MODELOS[m]["color"]}">'
    f'<p class="f1-modelo">{estilo.MODELOS[m]["nombre"]}</p>'
    f'<p class="cifra">{pct(res[(m, "f1_macro")])}</p>'
    f'<p class="cifra-texto">F1 macro · media de 5 repeticiones</p></div>'
    for m in MODELOS
)
st.html(f"""<div class="gancho gancho-resultados"><h2>{escape(textos.RESULTADOS_TITULO)}</h2>
<div class="f1-fila">{tarjetas}</div></div>
<style>
.gancho-resultados h2 {{ font-size:1.7rem; max-width:62rem; }}
.f1-fila {{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin-top:1.4rem; }}
.f1-tarjeta {{ background:#ffffff; border-radius:var(--radio-recuadro); padding:var(--relleno-recuadro); border-top:5px solid var(--color); }}
.f1-tarjeta p.f1-modelo {{ margin:0; font-weight:700; color:{estilo.TEXTO}; font-size:1.05rem; }}
.f1-tarjeta p.cifra {{ color:{estilo.TEXTO}; margin-top:0.2rem; font-size:2.6rem; font-weight:780; line-height:1.05; }}
.f1-tarjeta p.cifra-texto {{ color:{estilo.TEXTO_SUAVE}; font-size:0.9rem; margin-top:0.3rem; }}
</style>""")
ref = ", ".join(f"{estilo.MODELOS[m]['nombre']} {wesad.loc[m, 'f1_paper_mismo_alg']:.2f} %" for m in MODELOS[:-1])
ref += f" y {estilo.MODELOS[MODELOS[-1]]['nombre']} {wesad.loc[MODELOS[-1], 'f1_paper_mismo_alg']:.2f} %"
st.caption(f"Referencia: el artículo original de WESAD (Schmidt et al., 2018) reportó un F1 macro de {ref}.")

# ---------------------------------------------------------------------------
# Otras métricas (desplegable cerrado): las 10 métricas oficiales por modelo
# ---------------------------------------------------------------------------


def valor_metrica(m: str, clave: str) -> str:
    v = res[(m, clave)]
    return f"{v:.3f}" if clave == "mcc" else f"{100 * v:.1f} %"


with st.expander("Otras métricas", key="otras_metricas"):
    columnas_m = st.columns(3, gap="medium")
    for col, m in zip(columnas_m, MODELOS):
        filas_m = "".join(f'<tr><td>{escape(nombre)}</td><td class="valor">{valor_metrica(m, clave)}</td></tr>'
                          for clave, nombre, _, _ in textos.METRICAS)
        with col:
            st.html(f'<div class="metricas-modelo recuadro" style="--color:{estilo.MODELOS[m]["color"]}">'
                    f'<p class="nombre-modelo">{estilo.MODELOS[m]["nombre"]}</p><table>{filas_m}</table></div>')
    st.caption("Media de las 5 repeticiones. MCC de −1 a 1; las demás, en porcentaje.")
st.html(f"""<style>
.metricas-modelo {{ border-top:5px solid var(--color); justify-content:flex-start; }}
.metricas-modelo .nombre-modelo {{ font-weight:720; margin:0 0 0.4rem 0; }}
.metricas-modelo table {{ width:100%; border-collapse:collapse; font-size:0.9rem; }}
.metricas-modelo td {{ padding:0.3rem 0; border-top:1px solid #eef3f0; }}
.metricas-modelo td.valor {{ text-align:right; font-weight:700; white-space:nowrap; padding-left:0.6rem; }}
</style>""")

# ---------------------------------------------------------------------------
# Matrices de confusión (entregable oficial del proyecto)
# ---------------------------------------------------------------------------
st.space("small")
st.header("Matrices de confusión", anchor=False)


def matriz_html(m: str) -> str:
    sub = mat[mat["modelo"] == m].set_index(["real", "predicho"])
    celdas = [
        ("Estres", "Estres", "Estrés detectado · <b>TP</b>", "ok"),
        ("Estres", "No_estres", "Estrés no detectado · <b>FN</b>", "falla"),
        ("No_estres", "Estres", "Falsa alarma · <b>FP</b>", "falla"),
        ("No_estres", "No_estres", "Sin estrés, bien reconocido · <b>TN</b>", "ok"),
    ]
    html = ""
    for real, pred, nombre, tipo in celdas:
        fila = sub.loc[(real, pred)]
        html += (f'<div class="celda {tipo}"><b>{fila["pct_fila"]:.1f} %</b><span>{nombre}</span>'
                 f'<small>{miles(fila["conteo_medio"], 1)} segmentos</small></div>')
    return (f'<div class="matriz recuadro" style="--color:{estilo.MODELOS[m]["color"]}"><p>{estilo.MODELOS[m]["nombre"]}</p>'
            f'<div class="rejilla">{html}</div></div>')


st.html(f"""<div class="matrices">{''.join(matriz_html(m) for m in MODELOS)}</div>
<p class="nota-matrices">Media de las 5 repeticiones. Porcentajes por fila: sobre el tiempo de estrés o sobre el
tiempo sin estrés.</p>
<style>
.matrices {{ display:grid; grid-template-columns:repeat(3,1fr); gap:1.1rem; }}
.matriz {{ border-top:5px solid var(--color); }}
.matriz p {{ margin:0 0 0.6rem 0; font-weight:720; font-size:1.1rem; }}
.rejilla {{ display:grid; grid-template-columns:1fr 1fr; gap:0.5rem; }}
.celda {{ border-radius:12px; padding:var(--relleno-celda); line-height:1.2; display:flex; flex-direction:column; justify-content:center; }}
.celda > b {{ display:block; font-size:1.65rem; font-weight:760; }}
.celda span {{ display:block; font-size:0.9rem; margin-top:0.15rem; }}
.celda small {{ display:block; font-size:0.78rem; color:{estilo.TEXTO_SUAVE}; margin-top:0.2rem; }}
.celda.ok {{ background:#e3f1ec; }}
.celda.falla {{ background:#fbe9e5; }}
.nota-matrices {{ font-size:0.88rem; color:{estilo.TEXTO_SUAVE}; margin:0.6rem 0 0 0; }}
</style>""")

# ---------------------------------------------------------------------------
# F1 por participante
# ---------------------------------------------------------------------------
st.space("small")
st.header("Resultado por participante", anchor=False)
orden = datos.SUJETOS
media_sujeto = por_sujeto.groupby("sujeto")["f1_macro"].mean().reindex(orden)
dificiles = media_sujeto.nsmallest(2).index.tolist()
st.markdown(f"El resultado varía de una persona a otra; los más difíciles para los tres modelos fueron "
            f"**{dificiles[0]}** y **{dificiles[1]}**.")

fig = go.Figure()
for m in MODELOS:
    info = estilo.MODELOS[m]
    sub = por_sujeto[por_sujeto["modelo"] == m].set_index("sujeto").reindex(orden)
    fig.add_trace(go.Scatter(
        x=orden, y=sub["f1_macro"] * 100, mode="markers+lines", name=info["nombre"],
        marker=dict(color=info["color"], symbol=info["simbolo"], size=11, line=dict(color="#fff", width=1)),
        line=dict(color=info["color"], width=1.2, dash=info["linea"]),
        hovertemplate=info["nombre"] + " · %{x}: %{y:.1f} %<extra></extra>",
    ))
estilo.formato_grafica(fig, alto=360, margen=dict(l=70, r=24, t=40, b=46))
fig.update_yaxes(title_text="F1 macro (%)", range=[50, 102])
fig.update_xaxes(title_text="Participante", type="category")
st.plotly_chart(fig, config=estilo.CONFIG_PLOTLY, key="f1_sujeto",
                alt="F1 macro de cada participante con los tres modelos")

# ---------------------------------------------------------------------------
# Valores de Shapley
# ---------------------------------------------------------------------------
st.space("small")
st.header("Valores de Shapley", anchor=False)

st.subheader("Aporte de cada señal", anchor=False)
fig = go.Figure()
for grupo, senal in textos.GRUPO_SHAP.items():
    valores = [float(grupos[(grupos["modelo"] == m) & (grupos["grupo"] == grupo)]["pct"].iloc[0]) for m in MODELOS]
    fig.add_trace(go.Bar(
        y=[estilo.MODELOS[m]["nombre"] for m in MODELOS], x=valores, orientation="h", name=senal,
        marker_color=estilo.SENALES[senal], text=[f"{senal} {v:.1f} %" for v in valores], textposition="inside",
        insidetextanchor="middle", textfont=dict(color="#ffffff", size=13),
        hovertemplate=senal + ": %{x:.1f} %<extra>%{y}</extra>",
    ))
estilo.formato_grafica(fig, alto=250, margen=dict(l=120, r=16, t=36, b=40))
fig.update_layout(barmode="stack", legend=dict(traceorder="normal"), bargap=0.32)
fig.update_xaxes(range=[0, 100], title_text="% de la importancia total del modelo")
fig.update_yaxes(autorange="reversed")
st.plotly_chart(fig, config=estilo.CONFIG_PLOTLY, key="shap_grupos",
                alt="Aporte del electrocardiograma, la actividad electrodérmica y la respiración en cada modelo")

st.subheader("Las cinco variables principales de cada modelo", anchor=False)
maximo = float(imp.groupby("modelo").apply(lambda d: d["pct_total"].max(), include_groups=False).max())
columnas_top = ""
for m in MODELOS:
    top = imp[imp["modelo"] == m].sort_values("rango").head(5)
    filas_top = "".join(
        f'<div class="var"><span class="rango">{int(f["rango"])}</span>'
        f'<div class="cuerpo"><p>{escape(textos.nombre_variable(f["caracteristica"]))}'
        f'<b>{f["pct_total"]:.1f} %</b></p>'
        f'<div class="barra"><div style="width:{100 * f["pct_total"] / maximo:.1f}%;'
        f'background:{estilo.SENALES[textos.GRUPO_SHAP[f["grupo"]]]}"></div></div></div></div>'
        for _, f in top.iterrows()
    )
    columnas_top += (f'<div class="top recuadro" style="--color:{estilo.MODELOS[m]["color"]}">'
                     f'<p class="nombre">{estilo.MODELOS[m]["nombre"]}</p>{filas_top}</div>')
leyenda = " ".join(f'<span><i style="background:{estilo.SENALES[s]}"></i>{s}</span>' for s in estilo.ORDEN_SENALES)
st.html(f"""<div class="tops">{columnas_top}</div>
<p class="leyenda-top">Porcentaje de la importancia total de cada modelo. Color de la barra: señal de origen
&nbsp; {leyenda}</p>
<style>
.tops {{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; }}
.top {{ border-top:5px solid var(--color); justify-content:flex-start; }}
.top .nombre {{ font-weight:720; margin:0 0 0.5rem 0; }}
.var {{ display:flex; gap:0.6rem; align-items:flex-start; margin:0.45rem 0; }}
.var .rango {{ width:1.4rem; height:1.4rem; border-radius:50%; background:#eef4f1; font-size:0.78rem;
  display:flex; align-items:center; justify-content:center; font-weight:700; flex:none; }}
.var .cuerpo {{ flex:1; }}
.var p {{ margin:0; font-size:0.9rem; display:flex; justify-content:space-between; gap:0.5rem; }}
.var .barra {{ height:6px; background:#eef4f1; border-radius:4px; margin-top:0.2rem; }}
.var .barra div {{ height:6px; border-radius:4px; }}
.leyenda-top {{ font-size:0.85rem; color:{estilo.TEXTO_SUAVE}; margin-top:0.6rem; }}
.leyenda-top span {{ margin-right:0.8rem; }}
.leyenda-top i {{ display:inline-block; width:0.75rem; height:0.75rem; border-radius:3px; margin-right:0.3rem;
  vertical-align:-1px; }}
</style>""")

# ---------------------------------------------------------------------------
# Cuestionarios (desplegable cerrado)
# ---------------------------------------------------------------------------
st.space("small")
cuestionarios = st.expander("Lo que dicen los cuestionarios", key="cuestionarios_desplegable")
col_texto, col_graf = cuestionarios.columns([1.15, 1], gap="large")
with col_texto:
    st.markdown(textos.CUESTIONARIOS_TEXTO)
with col_graf:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Ansiedad reportada (STAI, 1 a 4)",
                                                        "Probabilidad media de estrés"],
                        horizontal_spacing=0.14)
    colores = [estilo.CONDICIONES[1]["color"], estilo.CONDICIONES[3]["color"], estilo.ESTRES]
    for col, valores, fmt in ((1, textos.CUESTIONARIO_STAI, "{:.2f}"), (2, textos.CUESTIONARIO_PROB, "{:.2f}")):
        fig.add_trace(go.Bar(x=textos.CUESTIONARIO_CONDICIONES, y=valores, marker_color=colores,
                             text=[fmt.format(v) for v in valores], textposition="outside", cliponaxis=False,
                             showlegend=False, hovertemplate="%{x}: %{y:.2f}<extra></extra>"), row=1, col=col)
    fig.update_yaxes(range=[0, 4], row=1, col=1)
    fig.update_yaxes(range=[0, 1], row=1, col=2)
    estilo.formato_grafica(fig, alto=320, leyenda=False, margen=dict(l=40, r=16, t=50, b=40))
    st.plotly_chart(fig, config=estilo.CONFIG_PLOTLY, key="cuestionarios",
                    alt="Ansiedad reportada y probabilidad de estrés del modelo por condición")
    st.caption("Promedios de los 15 participantes. Pruebas hechas con AdaBoost.")

componentes.siguiente_paso("Hacia dónde va el proyecto", "proyeccion")
