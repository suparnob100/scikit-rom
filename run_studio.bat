@echo off
rem scikit-rom studio launcher.
rem   run_studio.bat          find (or set up) Python, then replace this workspace's Studio sessions
rem   run_studio.bat setup    only find / set up, do not start
rem   run_studio.bat update   update this scikit-rom folder from GitHub (git pull, or the latest ZIP)
rem
rem Which Python runs the studio, first match wins:
rem   1. SCIKIT_ROM_PYTHON, if set (full path to a python.exe)
rem   2. the conda environment that is active now
rem   3. the conda environment called scikitrom, then other conda environments named *skrom* / *scikit*
rem   4. a .venv in this folder, or the launcher's own environment from an earlier run
rem An environment that has scikit-rom's packages but not the studio's 3D view packages
rem (pyvista, trame) gets just those added. Only when nothing is found is a new environment
rem made: a conda environment called scikitrom if conda is installed, otherwise a virtual
rem environment (installing Python 3.12 for this user first if no Python 3.11 / 3.12 exists).
rem scikit-rom itself is always run from this folder's src (PYTHONPATH), so edits here apply.

setlocal EnableExtensions
cd /d "%~dp0"
set "REPO=%CD%"
set "PYTHONPATH=%REPO%\src;%PYTHONPATH%"
set "PORT=8765"
if defined SCIKIT_ROM_PORT set "PORT=%SCIKIT_ROM_PORT%"
set "STUDIO_WORKSPACE=%LOCALAPPDATA%\skrom\studio-workspace"
set "VENV=%LOCALAPPDATA%\scikit-rom\studio-venv"
if defined SCIKIT_ROM_VENV set "VENV=%SCIKIT_ROM_VENV%"
set "ENVLIST=%USERPROFILE%\.conda\environments.txt"
set "PYVER=3.12.10"
set "NEEDGB=3"
set "PY="
set "COREPY="

rem ---- 1-4. look for an environment that already works --------------------------------
if defined SCIKIT_ROM_PYTHON call :try "%SCIKIT_ROM_PYTHON%"
if not defined PY if defined CONDA_PREFIX call :try "%CONDA_PREFIX%\python.exe"
if not defined PY if exist "%ENVLIST%" (
    for /f "usebackq delims=" %%E in ("%ENVLIST%") do if /i "%%~nxE"=="scikitrom" if not defined PY call :try "%%E\python.exe"
)
if not defined PY if exist "%ENVLIST%" (
    for /f "usebackq delims=" %%E in ("%ENVLIST%") do if not defined PY call :try_named "%%E"
)
if not defined PY if exist "%REPO%\.venv\Scripts\python.exe" call :try "%REPO%\.venv\Scripts\python.exe"
if not defined PY if exist "%VENV%\Scripts\python.exe" call :try "%VENV%\Scripts\python.exe"
if defined PY goto ready

rem ---- an environment with scikit-rom's packages: add the studio's 3D view packages ----
if defined COREPY (
    echo Using "%COREPY%". Adding the studio's 3D view packages: pyvista, trame...
    "%COREPY%" -m pip install "pyvista>=0.44" "trame>=3" trame-vtk trame-vuetify trame-pyvista
    if errorlevel 1 goto fail
    call :try "%COREPY%"
    if defined PY goto ready
    echo The packages installed, but the studio still cannot be imported with "%COREPY%".
    goto fail
)

rem ---- nothing usable: make a new environment ----------------------------------------
call :find_conda
if defined CONDA goto make_conda
goto make_venv

:make_conda
call :free_gb "%CONDA%"
if %FREEGB% LSS %NEEDGB% goto low_space
echo No scikit-rom environment was found. Creating the conda environment scikitrom (Python 3.12)...
call "%CONDA%" create -y -n scikitrom python=3.12
if errorlevel 1 goto fail
for /f "usebackq delims=" %%E in ("%ENVLIST%") do if /i "%%~nxE"=="scikitrom" set "NEWPY=%%E\python.exe"
if not exist "%NEWPY%" (
    echo The conda environment was created, but its python.exe was not found.
    goto fail
)
goto install_all

:make_venv
call :find_python
if defined BASEPY goto have_base
echo Python 3.12 or 3.11 was not found. Installing Python %PYVER% for this user...
call :install_python
call :find_python
if not defined BASEPY (
    echo.
    echo Python could not be installed automatically.
    echo Install Python 3.12 from https://www.python.org/downloads/ and run this file again.
    goto fail
)
:have_base
call :free_gb "%VENV%"
if %FREEGB% LSS %NEEDGB% goto low_space
echo Creating the virtual environment in "%VENV%" with "%BASEPY%"...
"%BASEPY%" -m venv "%VENV%"
if errorlevel 1 goto fail
set "NEWPY=%VENV%\Scripts\python.exe"

:install_all
rem pip unpacks into TEMP: keep that on the new environment's drive
for %%P in ("%NEWPY%") do set "TEMP=%%~dpP..\pip-tmp"
set "TMP=%TEMP%"
if not exist "%TEMP%" mkdir "%TEMP%"
echo Installing scikit-rom and the studio packages (first run only, several minutes)...
"%NEWPY%" -m pip install --no-cache-dir --upgrade pip
if errorlevel 1 goto fail
"%NEWPY%" -m pip install --no-cache-dir -e "%REPO%[studio]"
if errorlevel 1 goto fail
rmdir /s /q "%TEMP%" >nul 2>&1
call :try "%NEWPY%"
if defined PY goto ready
echo The packages installed, but the studio still cannot be imported.
goto fail

:ready
if /i "%~1"=="setup" (
    echo Ready: "%PY%"
    goto end
)
if /i "%~1"=="update" (
    "%PY%" -m skrom.studio.update
    pause
    goto end
)
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%REPO%\stop_studio_sessions.ps1" -Workspace "%STUDIO_WORKSPACE%" -Port "%PORT%" -Launcher "%~f0"
if errorlevel 1 goto fail
echo Starting scikit-rom studio with "%PY%" (port %PORT%, or the next free one; the address is printed below)
echo Studies are stored in "%STUDIO_WORKSPACE%"
"%PY%" -m skrom.studio --workspace "%STUDIO_WORKSPACE%" --port %PORT%
if errorlevel 1 (
    echo.
    echo The studio stopped with an error; see the lines above.
    goto fail
)
goto end

:low_space
echo.
echo Drive %DRV%: has %FREEGB% GB free; a new environment needs about %NEEDGB% GB.
echo Free some space, or point the launcher at a drive with room and run this file again:
echo     set SCIKIT_ROM_VENV=E:\scikit-rom\studio-venv
goto fail


rem ---- helpers --------------------------------------------------------------------------
:try
rem PY = %1 if it runs the studio; COREPY = the first %1 that has scikit-rom's own packages
if not exist "%~1" exit /b 0
"%~1" -c "import skfem, scipy, matplotlib, pyamg, meshio, h5py, pyvista, trame, trame_vtk, trame_vuetify, skrom.studio" >nul 2>&1
if not errorlevel 1 (
    set "PY=%~1"
    exit /b 0
)
if defined COREPY exit /b 0
"%~1" -c "import skfem, scipy, matplotlib, pyamg, meshio, h5py, skrom.studio" >nul 2>&1
if not errorlevel 1 set "COREPY=%~1"
exit /b 0

:try_named
rem conda environments whose name mentions skrom or scikit (the scikitrom one was tried already)
if /i "%~nx1"=="scikitrom" exit /b 0
echo %~nx1| findstr /i "skrom scikit" >nul || exit /b 0
call :try "%~1\python.exe"
exit /b 0

:find_conda
set "CONDA="
if defined CONDA_EXE if exist "%CONDA_EXE%" set "CONDA=%CONDA_EXE%"
if not defined CONDA for /f "delims=" %%C in ('where conda.bat 2^>nul') do if not defined CONDA set "CONDA=%%C"
if not defined CONDA for /f "delims=" %%C in ('where conda 2^>nul') do if not defined CONDA set "CONDA=%%C"
if not defined CONDA if exist "%ENVLIST%" (
    for /f "usebackq delims=" %%E in ("%ENVLIST%") do if not defined CONDA if exist "%%E\condabin\conda.bat" set "CONDA=%%E\condabin\conda.bat"
)
exit /b 0

:free_gb
rem whole GB free on the drive of %1, in FREEGB (and the drive letter in DRV)
set "DRV=%~d1"
set "DRV=%DRV:~0,1%"
set "FREEGB=0"
for /f "delims=" %%F in ('powershell -NoProfile -Command "[math]::Floor((Get-PSDrive %DRV%).Free / 1GB)"') do set "FREEGB=%%F"
exit /b 0

:find_python
rem Python 3.12 or 3.11 (scikit-rom pins matplotlib 3.8.4, which has no 3.13 wheels)
set "BASEPY="
for %%V in (3.12 3.11) do (
    if not defined BASEPY for /f "delims=" %%P in ('py -%%V -c "import sys; print(sys.executable)" 2^>nul') do set "BASEPY=%%P"
)
if defined BASEPY exit /b 0
for %%D in ("%LOCALAPPDATA%\Programs\Python\Python312" "%LOCALAPPDATA%\Programs\Python\Python311" "%ProgramFiles%\Python312" "%ProgramFiles%\Python311") do (
    if not defined BASEPY if exist "%%~D\python.exe" set "BASEPY=%%~D\python.exe"
)
if defined BASEPY exit /b 0
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable if sys.version_info[:2] in ((3, 11), (3, 12)) else '')" 2^>nul') do set "BASEPY=%%P"
exit /b 0

:install_python
where winget >nul 2>&1
if not errorlevel 1 (
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
    if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" exit /b 0
)
echo Downloading the installer from python.org...
set "PYEXE=%TEMP%\python-%PYVER%-amd64.exe"
curl -L --fail -o "%PYEXE%" "https://www.python.org/ftp/python/%PYVER%/python-%PYVER%-amd64.exe"
if errorlevel 1 exit /b 1
"%PYEXE%" /quiet InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0
del "%PYEXE%" >nul 2>&1
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1

:end
endlocal
exit /b 0
