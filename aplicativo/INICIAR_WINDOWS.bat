@echo off
rem Inicia el aplicativo del proyecto de estres laboral.
rem La primera vez (o si el entorno no sirve en este computador) crea el entorno e instala
rem las dependencias: necesita internet. Despues funciona sin internet.
setlocal
cd /d "%~dp0"

rem ---------------------------------------------------------------------------
rem 1. Python instalado (3.12 o superior; se recomienda 3.14)
rem ---------------------------------------------------------------------------
set "PY="
for %%V in (3.14 3.13 3.12) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo No se encontro Python 3.12 o superior en este computador.
    echo Instala Python 3.14 desde python.org y marca 'Add python.exe to PATH'.
    echo Luego vuelve a abrir este archivo.
    echo.
    pause
    exit /b 1
)

rem ---------------------------------------------------------------------------
rem 2. Entorno .venv: se usa solo si es de este computador y tiene Streamlit
rem ---------------------------------------------------------------------------
set "RECREAR="
if not exist ".venv\Scripts\python.exe" (
    echo No hay un entorno .venv en esta carpeta.
    set "RECREAR=1"
)
if not defined RECREAR (
    %PY% scripts\verificar_entorno.py || set "RECREAR=1"
)
if not defined RECREAR (
    ".venv\Scripts\python.exe" -c "import streamlit" >nul 2>&1
    if errorlevel 1 (
        echo El entorno .venv no puede abrir Streamlit. Detalle:
        ".venv\Scripts\python.exe" -c "import streamlit"
        set "RECREAR=1"
    )
)

if defined RECREAR (
    echo Preparando el entorno de Python. La primera vez tarda unos minutos y necesita internet...
    if exist ".venv" (
        rmdir /s /q ".venv"
        if exist ".venv" (
            echo No se pudo borrar la carpeta .venv. Cierre otras ventanas de la app y vuelva a intentarlo.
            pause
            exit /b 1
        )
    )
    %PY% -m venv .venv
    if errorlevel 1 (
        echo No se pudo crear el entorno de Python.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo La instalacion de dependencias fallo. Revise la conexion a internet y vuelva a intentarlo.
        pause
        exit /b 1
    )
)

rem ---------------------------------------------------------------------------
rem 3. Abrir la app (puerto 8501, o 8502 si el 8501 esta ocupado)
rem ---------------------------------------------------------------------------
set PUERTO=8501
netstat -ano | findstr /r /c:":8501 .*LISTENING" >nul && set PUERTO=8502

echo Abriendo el aplicativo en http://localhost:%PUERTO% ...
echo Para cerrarlo, cierre esta ventana.
start "" cmd /c "timeout /t 4 /nobreak >nul & start http://localhost:%PUERTO%"
".venv\Scripts\python.exe" -m streamlit run app.py --server.port %PUERTO%
if errorlevel 1 (
    echo.
    echo La app se cerro con un error. Revise el mensaje de arriba.
    pause
    exit /b 1
)
endlocal
