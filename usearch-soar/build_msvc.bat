@echo off
rem Compila bench.exe, test_ivf_soar.exe y test_dense.exe con MSVC, sin necesitar CMake.
rem Uso: doble clic, o desde una terminal:  build_msvc.bat
setlocal
cd /d "%~dp0"

where cl >nul 2>nul
if errorlevel 1 (
    for %%E in (Professional Community Enterprise BuildTools) do (
        if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" (
            call "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
            goto :compile
        )
    )
    echo No se encontro el compilador de Visual Studio. Abre "x64 Native Tools Command Prompt for VS 2022" y vuelve a ejecutar.
    exit /b 1
)

:compile
if not exist build mkdir build
set FLAGS=/nologo /std:c++17 /O2 /fp:fast /arch:AVX2 /EHsc /W1 /wd4068 /wd4996 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DUSEARCH_USE_NUMKONG=0 /DUSEARCH_USE_OPENMP=0 /I..\USearch\include

cl %FLAGS% src\main.cpp /Fo:build\ /Fe:build\bench.exe
if errorlevel 1 exit /b 1
cl %FLAGS% src\test.cpp /Fo:build\ /Fe:build\test_ivf_soar.exe
if errorlevel 1 exit /b 1
cl %FLAGS% src\test_dense.cpp /Fo:build\ /Fe:build\test_dense.exe
if errorlevel 1 exit /b 1

echo.
echo Listo: build\bench.exe, build\test_ivf_soar.exe y build\test_dense.exe
endlocal
