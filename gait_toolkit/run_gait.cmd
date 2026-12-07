@echo off

setlocal

rem Gait toolkit launcher. Set PY to your Python if "py" is not on PATH.

if "%PY%"=="" if exist "%USERPROFILE%\gems_motion_venv\Scripts\python.exe" set PY="%USERPROFILE%\gems_motion_venv\Scripts\python.exe"
if "%PY%"=="" set PY=py

set TK=%~dp0

echo.

echo  1  Create trials.csv from a recordings folder (pick folder, then edit table)

echo  2  Edit an existing trials.csv

echo  3  Convert tracker exports + verify frame counter + QC montages

echo  4  Frame-based analysis (no strides needed)

echo  5  Mark paw contacts -> strides.csv

echo  6  Full analysis with strides

echo  7  Statistics + report on the newest results folder

echo.

set /p CH=Choose 1-7: 

set /p TR=Path to trials.csv (default trials.csv): 

if "%TR%"=="" set TR=trials.csv

for %%I in ("%TR%") do set ROOT=%%~dpI

if "%CH%"=="1" %PY% "%TK%make_trials.py" --out "%TR%"

if "%CH%"=="2" %PY% "%TK%make_trials.py" --edit "%TR%"

if "%CH%"=="3" %PY% "%TK%adapt_coords.py" "%TR%"

if "%CH%"=="4" %PY% "%TK%gait_analysis.py" "%TR%" --out "%ROOT%results"

if "%CH%"=="5" %PY% "%TK%mark_strides.py" "%TR%" --strides "%ROOT%strides.csv"

if "%CH%"=="6" %PY% "%TK%gait_analysis.py" "%TR%" --strides "%ROOT%strides.csv" --out "%ROOT%results"

if "%CH%"=="7" call :report

pause

goto :eof



:report

set NEWEST=

for /f "delims=" %%D in ('dir /b /ad /o-n "%ROOT%results"') do if not defined NEWEST set NEWEST=%ROOT%results\%%D

if not defined NEWEST (echo No results folder yet - run step 4 or 6 first.& goto :eof)

%PY% "%TK%gait_stats.py" "%NEWEST%"

if exist "%ROOT%strides.csv" (%PY% "%TK%make_report.py" "%NEWEST%" "%TR%" --strides "%ROOT%strides.csv") else (%PY% "%TK%make_report.py" "%NEWEST%" "%TR%")

echo Report: %NEWEST%\README_report.md

goto :eof

