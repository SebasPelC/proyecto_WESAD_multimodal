"""Verifica que las cifras del aplicativo coinciden con las oficiales.

Uso (desde la carpeta aplicativo):
    .venv\\Scripts\\python.exe tests\\verificar_cifras.py

Sale con código 1 si alguna comprobación falla.

Comprobaciones:
 1. MD5 de la tabla de 31 columnas.
 2. 121 852 ventanas y 15 sujetos en las predicciones.
 3. F1 macro oficial por modelo, recalculado desde las predicciones como la
    media de los F1 de cada repetición, igual a FUENTES §4.1 (tolerancia 0.0005).
 4. Totales de los contadores del simulador sobre los 15 sujetos iguales a las
    matrices oficiales de FUENTES §4.2 (tolerancia 0.5 segmentos). Los contadores
    salen de `datos.simulacion`, la misma función que alimenta el componente,
    recorrida sobre el eje comprimido (reposo, estrés y diversión seguidos).
 5. Cifras de FUENTES §4 iguales a las de data/ (lo que la app lee).
 6. Cada cifra escrita en los textos de las páginas existe en
    docs/FUENTES_DE_CIFRAS.md, en data/ o en la lista de datos verificados del
    artículo de WESAD (nucleo/textos.py, CIFRAS_ARTICULO).
"""
from __future__ import annotations

import ast
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP / "scripts"))
sys.path.insert(0, str(APP))
from rutas import (  # noqa: E402
    DATA, MD5_TABLA_31, MODELOS, N_REPETICIONES, TABLA_31, decide_estres,
)
from nucleo import datos as datos_app  # noqa: E402  (funciones de la app)
from nucleo.textos import CIFRAS_ARTICULO, CIFRAS_PRECIOS  # noqa: E402

FICHA = APP / "docs" / "FUENTES_DE_CIFRAS.md"

# --- Cifras de docs/FUENTES_DE_CIFRAS.md §4 ---
F1_OFICIAL = {"adaboost": 0.9039, "rf": 0.9186, "lda": 0.9432}
METRICAS_OFICIALES = {  # §4.1
    "accuracy": {"adaboost": 0.9184, "rf": 0.9321, "lda": 0.9535},
    "recall_estres": {"adaboost": 0.8854, "rf": 0.8798, "lda": 0.8861},
    "especificidad": {"adaboost": 0.9324, "rf": 0.9543, "lda": 0.9821},
    "precision_estres": {"adaboost": 0.8489, "rf": 0.8909, "lda": 0.9544},
    "auc_roc": {"adaboost": 0.9684, "rf": 0.9776, "lda": 0.9882},
}
MATRICES_OFICIALES = {  # §4.2: VN, FP, FN, VP
    "adaboost": (79791.0, 5782.0, 4156.0, 32123.0),
    "rf": (81663.0, 3910.0, 4360.4, 31918.6),
    "lda": (84038.4, 1534.6, 4132.6, 32146.4),
}
F1_SUJETO_OFICIAL = {  # §4.3
    "S2": (0.788, 0.817, 0.737), "S3": (0.963, 0.966, 0.931), "S4": (1.000, 1.000, 1.000),
    "S5": (0.883, 0.980, 0.994), "S6": (0.995, 0.988, 0.991), "S7": (1.000, 0.988, 1.000),
    "S8": (0.889, 0.923, 0.852), "S9": (0.939, 0.918, 0.985), "S10": (0.802, 0.953, 0.995),
    "S11": (0.959, 0.926, 0.964), "S13": (0.788, 0.830, 0.927), "S14": (0.920, 0.921, 0.997),
    "S15": (0.558, 0.665, 0.665), "S16": (0.991, 0.981, 0.998), "S17": (0.965, 0.862, 0.988),
}
SHAP_GRUPOS_OFICIAL = {  # §4.4, % (ECG, EDA, RESP)
    "adaboost": (42.4, 31.6, 26.1), "rf": (28.3, 33.5, 38.2), "lda": (43.5, 24.5, 32.0),
}

resultados: list[tuple[bool, str]] = []


def comprobar(ok: bool, texto: str) -> None:
    resultados.append((bool(ok), texto))
    print(f"  [{'OK' if ok else 'FALLA'}] {texto}")


def md5_de(ruta: Path) -> str:
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def f1_macro(y: np.ndarray, d: np.ndarray) -> float:
    """F1 macro binario (media del F1 de no estrés y del F1 de estrés)."""
    f1s = []
    for clase in (0, 1):
        vp = np.sum((d == clase) & (y == clase))
        fp = np.sum((d == clase) & (y != clase))
        fn = np.sum((d != clase) & (y == clase))
        f1s.append(2 * vp / (2 * vp + fp + fn) if vp + fp + fn else 0.0)
    return float(np.mean(f1s))


TRAMOS = pd.read_parquet(DATA / "senales" / "tramos.parquet")
_SIM: dict[str, dict] = {}


def simulacion_de(sujeto: str, p_s: pd.DataFrame) -> dict:
    """Datos del componente del simulador para un participante (función de la app)."""
    if sujeto not in _SIM:
        p_s = p_s.sort_values("t_inicio").reset_index(drop=True)
        _SIM[sujeto] = datos_app.simulacion(p_s, TRAMOS[TRAMOS["sujeto"] == sujeto], list(MODELOS))
    return _SIM[sujeto]


def contadores_simulador(pred: pd.DataFrame, modelo: str) -> tuple[float, float, float, float]:
    """Totales del simulador: se reproduce cada participante completo sobre el
    eje comprimido y se suman los 15 al final."""
    vn = fp = fn = vp = 0.0
    for sujeto, p_s in pred.groupby("sujeto"):
        fin = simulacion_de(sujeto, p_s)["modelos"][modelo]["final"]
        vp += fin["vp"]
        fp += fin["fp"]
        fn += fin["fn"]
        vn += fin["n_no_estres"] - fin["fp"]
    return vn, fp, fn, vp


# ---------------------------------------------------------------------------
# 6. Cifras en los textos
# ---------------------------------------------------------------------------
NUMERO = re.compile(r"(?<![\w.])\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|(?<![\w.])\d+(?:[.,]\d+)?")
RUIDO = [
    re.compile(r"<style.*?(</style>|$)", re.S),               # bloques de CSS completos
    re.compile(r"<[^>]*>"),                                 # etiquetas HTML con sus atributos
    re.compile(r"#[0-9a-fA-F]{3,8}\b"),                       # colores
    re.compile(r"\d+(?:\.\d+)?(?:px|ms|rem|em|vh|vw|fr|deg)\b"),  # medidas CSS
    re.compile(r"\{[^{}]*\}"),                                # campos de f-string / CSS
    re.compile(r"\bS\d{1,2}\b"),                              # identificadores de sujeto
    re.compile(r"§\s*\d+(?:\.\d+)*"),                         # referencias a secciones
]


def normalizar(token: str) -> float:
    return float(token.replace(" ", "").replace(" ", "").replace(" ", "").replace(",", "."))


def cifras_permitidas() -> set[float]:
    """Todas las cifras de la ficha y los valores numéricos de data/ redondeados
    a 1–4 decimales (también en porcentaje). Un entero escrito solo se acepta si
    está en la ficha o si en data/ hay un valor entero exacto (conteos, rangos):
    redondear a entero dejaría pasar casi cualquier número."""
    permitidas: set[float] = set()
    # Documento de fuentes de las cifras
    for fuente in (FICHA,):
        for token in NUMERO.findall(fuente.read_text(encoding="utf-8")):
            permitidas.add(round(normalizar(token), 6))
    # Datos del artículo de WESAD verificados (nucleo/textos.py, CIFRAS_ARTICULO)
    permitidas.update(round(float(v), 6) for v in CIFRAS_ARTICULO)
    # Precios y tasa de cambio (nucleo/textos.py, CIFRAS_PRECIOS)
    permitidas.update(round(float(v), 6) for v in CIFRAS_PRECIOS)
    for ruta in DATA.glob("*.parquet"):
        if ruta.name in ("predicciones.parquet", "fragmentos.parquet"):  # muestras, no cifras de resultados
            continue
        df = pd.read_parquet(ruta)
        for col in df.select_dtypes("number").columns:
            for v in df[col].dropna().to_numpy(dtype=float):
                if float(v).is_integer():
                    permitidas.add(float(v))
                for x in (v, v * 100):
                    for dec in range(1, 5):
                        r = round(x, dec)
                        if not float(r).is_integer():
                            permitidas.add(round(r, 6))
    return permitidas


def cadenas_de(ruta: Path):
    """Cadenas literales de un archivo .py (incluidas las partes fijas de los f-strings)."""
    arbol = ast.parse(ruta.read_text(encoding="utf-8"))
    dentro_de_fstring = set()
    # Las docstrings documentan el código; no son textos de la app
    for nodo in ast.walk(arbol):
        if isinstance(nodo, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and nodo.body:
            primero = nodo.body[0]
            if isinstance(primero, ast.Expr) and isinstance(primero.value, ast.Constant):
                dentro_de_fstring.add(id(primero.value))
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.JoinedStr):
            # Un f-string se revisa entero: las partes variables quedan como {…}
            partes = []
            for v in nodo.values:
                if isinstance(v, ast.Constant):
                    dentro_de_fstring.add(id(v))
                    partes.append(str(v.value))
                else:
                    partes.append("{…}")
            yield nodo.lineno, "".join(partes)
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Constant) and isinstance(nodo.value, str) and id(nodo) not in dentro_de_fstring:
            yield nodo.lineno, nodo.value


def cifras_en_textos() -> list[tuple[str, int, str]]:
    archivos = sorted((APP / "paginas").glob("*.py")) + [APP / "nucleo" / "textos.py",
                                                         APP / "nucleo" / "componentes.py",
                                                         APP / "nucleo" / "simulador.py",
                                                         APP / "app.py"]
    encontradas = []
    for ruta in archivos:
        if not ruta.exists():
            continue
        for linea, texto in cadenas_de(ruta):
            limpio = texto
            for patron in RUIDO:
                limpio = patron.sub(" ", limpio)
            for token in NUMERO.findall(limpio):
                encontradas.append((str(ruta.relative_to(APP)), linea, token))
    return encontradas


def main() -> None:
    faltan = [n for n in ("predicciones.parquet", "resumen_metricas.parquet",
                          "matrices_confusion.parquet", "metricas_por_sujeto.parquet",
                          "shap_grupos.parquet", "comparaciones_pareadas.parquet")
              if not (DATA / n).exists()]
    if faltan:
        print(f"Faltan archivos en data/: {faltan}. Ejecute scripts/preparar_datos.py")
        sys.exit(1)

    print("1. Tabla de 31 características")
    comprobar(md5_de(TABLA_31) == MD5_TABLA_31, f"MD5 = {MD5_TABLA_31}")

    print("2. Predicciones")
    pred = pd.read_parquet(DATA / "predicciones.parquet")
    comprobar(len(pred) == 121852, f"{len(pred)} ventanas (esperado 121 852)")
    comprobar(pred["sujeto"].nunique() == 15, f"{pred['sujeto'].nunique()} sujetos (esperado 15)")

    print("3. F1 macro oficial recalculado (media de los F1 por repetición)")
    y = pred["y_estres"].to_numpy()
    for m in MODELOS:
        f1 = np.mean([f1_macro(y, decide_estres(pred[f"p_{m}_oficial_s{i}"].to_numpy()).astype(int))
                      for i in range(N_REPETICIONES)])
        comprobar(abs(f1 - F1_OFICIAL[m]) <= 0.0005, f"{m}: {f1:.4f} (ficha {F1_OFICIAL[m]})")

    print("4. Contadores del simulador (eje comprimido) frente a las matrices oficiales")
    # El eje comprimido conserva el orden temporal y cada segmento cae en la condición de su etiqueta
    problemas_eje = []
    for sujeto, p_s in pred.groupby("sujeto"):
        p_s = p_s.sort_values("t_inicio").reset_index(drop=True)
        x, bloques = datos_app.eje_comprimido(p_s, TRAMOS[TRAMOS["sujeto"] == sujeto])
        etiqueta = np.select([x < b["x1"] for b in bloques], [b["etiqueta"] for b in bloques], 0)
        if np.any(np.diff(x) <= 0) or np.any((etiqueta == 2) != (p_s["y_estres"].to_numpy() == 1))                 or len(bloques) != 3:
            problemas_eje.append(sujeto)
        sim = simulacion_de(sujeto, p_s)
        for m in MODELOS:  # el último punto que anima el componente es el resultado final exacto
            md = sim["modelos"][m]
            if any(abs(md[c][-1] - md["final"][c]) > 0.01 for c in ("vp", "fp", "fn")):
                problemas_eje.append((sujeto, m))
    comprobar(not problemas_eje, f"eje comprimido: orden temporal, etiquetas y último punto = resultado final "
                                 f"(15 participantes) {problemas_eje or ''}")
    for m in MODELOS:
        obtenido = contadores_simulador(pred, m)
        ok = all(abs(a - b) <= 0.5 for a, b in zip(obtenido, MATRICES_OFICIALES[m]))
        comprobar(ok, f"{m}: VN/FP/FN/VP = {'/'.join(f'{v:.1f}' for v in obtenido)} "
                      f"(ficha {'/'.join(f'{v:.1f}' for v in MATRICES_OFICIALES[m])})")

    # Por participante: al final de su reproducción, estrés detectado y falsas alarmas
    # coinciden con su sensibilidad y su 1 − especificidad oficiales
    ms = pd.read_parquet(DATA / "metricas_por_sujeto.parquet").set_index(["sujeto", "modelo"])
    errores = []
    for (sujeto, p_s) in pred.groupby("sujeto"):
        for m in MODELOS:
            fin = simulacion_de(sujeto, p_s)["modelos"][m]["final"]
            sens = fin["vp"] / fin["n_estres"]
            fa = fin["fp"] / fin["n_no_estres"]
            ref = ms.loc[(sujeto, m)]
            if abs(sens - ref["recall_estres"]) > 0.0005 or abs(fa - (1 - ref["especificidad"])) > 0.0005:
                errores.append((sujeto, m, round(sens, 4), round(ref["recall_estres"], 4)))
    comprobar(not errores, f"contadores finales por participante = sensibilidad y especificidad oficiales "
                           f"(45 casos) {errores or ''}")

    print("5. Ficha §4 frente a data/")
    res = pd.read_parquet(DATA / "resumen_metricas.parquet").set_index(["modelo", "metrica"])
    for m in MODELOS:
        v = res.loc[(m, "f1_macro"), "media_agrupada"]
        comprobar(abs(v - F1_OFICIAL[m]) <= 0.00005, f"F1 {m} en data/: {v:.4f}")
    errores = [(met, m, res.loc[(m, met), "media_agrupada"], ref)
               for met, por_modelo in METRICAS_OFICIALES.items()
               for m, ref in por_modelo.items()
               if abs(res.loc[(m, met), "media_agrupada"] - ref) > 0.00005]
    comprobar(not errores, f"exactitud, sensibilidad, especificidad, VPP y AUC ({errores or 'sin diferencias'})")

    mat = pd.read_parquet(DATA / "matrices_confusion.parquet")
    for m in MODELOS:
        sub = mat[mat["modelo"] == m].set_index(["real", "predicho"])["conteo_medio"]
        valores = (sub[("No_estres", "No_estres")], sub[("No_estres", "Estres")],
                   sub[("Estres", "No_estres")], sub[("Estres", "Estres")])
        comprobar(all(abs(a - b) <= 0.05 for a, b in zip(valores, MATRICES_OFICIALES[m])),
                  f"matriz {m} en data/")

    por_sujeto = pd.read_parquet(DATA / "metricas_por_sujeto.parquet").set_index(["sujeto", "modelo"])["f1_macro"]
    errores = [(s, m, round(por_sujeto[(s, m)], 3), ref[i])
               for s, ref in F1_SUJETO_OFICIAL.items() for i, m in enumerate(MODELOS)
               if abs(round(por_sujeto[(s, m)], 3) - ref[i]) > 0.0005]
    comprobar(not errores, f"F1 por participante (45 valores) {errores or ''}")

    grupos = pd.read_parquet(DATA / "shap_grupos.parquet").set_index(["modelo", "grupo"])["pct"]
    errores = [(m, g, round(grupos[(m, g)], 1), ref[i])
               for m, ref in SHAP_GRUPOS_OFICIAL.items()
               for i, g in enumerate(("ECG", "EDA_pecho", "RESP"))
               if abs(round(grupos[(m, g)], 1) - ref[i]) > 0.05]
    comprobar(not errores, f"SHAP por señal (9 valores) {errores or ''}")

    comp = pd.read_parquet(DATA / "comparaciones_pareadas.parquet")
    comprobar(len(comp) == 3 and not comp["detectable_holm_0.05"].any(),
              "comparaciones entre modelos: ninguna diferencia detectable")

    print("5b. Variables de Características (Metodología)")
    from nucleo.textos import GRUPOS_VARIABLES, N_RESP_MOSTRADAS, VARIABLES
    imp = pd.read_parquet(DATA / "shap_importancia.parquet")
    principales = set(datos_app.variables_resp_principales(imp, N_RESP_MOSTRADAS))
    en_grupos = {c for _, cols in GRUPOS_VARIABLES["RESP"] for c in cols}
    comprobar(principales == en_grupos, f"RESP: las {N_RESP_MOSTRADAS} de mayor contribución (media de los "
                                         f"valores de Shapley de los tres modelos) son las de los grupos "
                                         f"{sorted(principales ^ en_grupos) or ''}")
    completos = all([c for _, cols in GRUPOS_VARIABLES[s] for c in cols].__len__() == len(VARIABLES[s])
                    and {c for _, cols in GRUPOS_VARIABLES[s] for c in cols} == set(VARIABLES[s])
                    for s in ("ECG", "EDA"))
    comprobar(completos, "ECG y EDA: los tres grupos cubren todas sus variables, sin repetir")

    print("6. Cifras escritas en los textos de las páginas")
    encontradas = cifras_en_textos()
    if not encontradas:
        print("  (todavía no hay textos de páginas que revisar)")
    else:
        permitidas = cifras_permitidas()
        sin_fuente = [(a, l, t) for a, l, t in encontradas if round(normalizar(t), 6) not in permitidas]
        for a, l, t in sin_fuente:
            print(f"      sin fuente: {t!r} en {a}:{l}")
        comprobar(not sin_fuente, f"{len(encontradas)} cifras revisadas, {len(sin_fuente)} sin fuente")

    fallas = [t for ok, t in resultados if not ok]
    print(f"\n{len(resultados) - len(fallas)}/{len(resultados)} comprobaciones correctas.")
    sys.exit(1 if fallas else 0)


if __name__ == "__main__":
    main()
