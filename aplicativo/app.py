"""Aplicativo del proyecto: configuración, encabezado, pestañas y enrutado.

Iniciar desde esta carpeta:
    .venv\\Scripts\\streamlit.exe run app.py
"""
import streamlit as st

from nucleo import componentes, estilo

st.set_page_config(
    page_title="Detección temprana de estrés laboral · Semillero de Bioseñales",
    page_icon=":material/ecg_heart:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

paginas = [
    st.Page(archivo, title=titulo, url_path=ident, default=(i == 0))
    for i, (ident, titulo, archivo) in enumerate(componentes.PAGINAS)
]
actual = st.navigation(paginas, position="hidden")
ident_actual = actual.url_path or componentes.PAGINAS[0][0]

st.html(estilo.CSS)
# Idioma del documento: permite que el navegador divida palabras en español (hyphens: auto)
st.html("<script>document.documentElement.lang = 'es';</script>", unsafe_allow_javascript=True)
componentes.encabezado(ident_actual)

# Contenido de la página. La clave cambia con la página para que el contenido
# entre con una animación corta en cada cambio de pestaña.
with st.container(key=f"pagina_{ident_actual}"):
    actual.run()
