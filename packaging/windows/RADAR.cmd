@echo off
setlocal
set "RADAR_IRENE_HOME=%~dp0runtime\Irene"
set "RADAR_CATIMA_BUNDLE=%~dp0runtime\share\radar\catima_hze.json"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "SPACEPY=%~dp0runtime"
set "TMPDIR=%~dp0runtime"
"%~dp0runtime\python.exe" -B -X utf8 -m launcher %*
exit /b %errorlevel%
