"""Comprueba si el entorno .venv sirve en ESTE computador (lo usa INICIAR_WINDOWS.bat).

Un .venv copiado de otro computador guarda rutas de allá y no funciona aquí.
Se revisa pyvenv.cfg:
  - `home`: la carpeta del Python con que se creó debe existir aquí;
  - `command` (Python 3.11 o superior lo escribe): la ruta con que se creó el
    .venv debe ser la de esta carpeta.

Sale con código 0 si el .venv es de este computador y 1 si hay que recrearlo.
Uso: python scripts\\verificar_entorno.py
"""
from __future__ import annotations

import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
VENV = APP / ".venv"


def leer_cfg() -> dict[str, str]:
    cfg = {}
    for linea in (VENV / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in linea:
            clave, valor = linea.split("=", 1)
            cfg[clave.strip().lower()] = valor.strip()
    return cfg


def main() -> int:
    if not (VENV / "pyvenv.cfg").exists() or not (VENV / "Scripts" / "python.exe").exists():
        print("El entorno .venv no existe o está incompleto.")
        return 1
    cfg = leer_cfg()
    home = Path(cfg.get("home", ""))
    if not (home / "python.exe").exists():
        print(f"El entorno .venv se creó con un Python que no está en este computador ({home}).")
        return 1
    comando = cfg.get("command", "")
    if comando and str(VENV).lower() not in comando.lower():
        print("El entorno .venv se creó en otra carpeta u otro computador.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
