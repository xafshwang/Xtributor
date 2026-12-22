@echo off
rem XAFS_analysis GUI launcher. Needs a Python with xraylarch, PySide6, pyqtgraph, scikit-learn (Anaconda is fine).
cd /d "%~dp0"
set "PYEXE="
if exist "%USERPROFILE%\anaconda3\python.exe" set "PYEXE=%USERPROFILE%\anaconda3\python.exe"
if not defined PYEXE if exist "%USERPROFILE%\miniconda3\python.exe" set "PYEXE=%USERPROFILE%\miniconda3\python.exe"
if not defined PYEXE (
    echo No Anaconda/Miniconda Python was found. Install one with xraylarch, PySide6, pyqtgraph first.
    pause
    exit /b 1
)
"%PYEXE%" -m xafs_analysis %*
if errorlevel 1 pause
