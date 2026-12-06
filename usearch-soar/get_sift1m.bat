@echo off
rem Descarga SIFT-1M (corpus TEXMEX, ~160 MB comprimido) en data\sift\ usando curl y tar de Windows.
setlocal
cd /d "%~dp0"
if not exist data mkdir data
cd data
if exist sift\sift_base.fvecs (
    echo data\sift\sift_base.fvecs ya existe.
    exit /b 0
)
curl -L -o sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
if errorlevel 1 (
    echo Fallo la descarga. Descarga sift.tar.gz a mano desde http://corpus-texmex.irisa.fr/ y dejalo en data\
    exit /b 1
)
tar -xzf sift.tar.gz
echo.
echo Listo. Ejecuta:
echo   build\bench.exe data\sift\sift_base.fvecs data\sift\sift_query.fvecs data\sift\sift_groundtruth.ivecs --out results_sift1m.csv
endlocal
