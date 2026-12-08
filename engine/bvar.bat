@echo off
rem bvar.bat NAME "DEFINES" : builds bin\q4moe_NAME.exe with extra /D flags (tuning variants)
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
if not exist bin\v mkdir bin\v
cl /nologo /std:c11 /O2 /arch:AVX2 /W3 /D_CRT_SECURE_NO_WARNINGS %~2 ^
   tools\q4moe.c src\gguf.c src\quant.c src\model.c src\cpu_kernels.c src\threads.c src\cpu_moe.c ^
   /Fobin\v\ /Febin\q4moe_%1.exe >nul || exit /b 1
