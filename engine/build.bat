@echo off
set NoDefaultCurrentDirectoryInExePath=
rem Builds the q4e tools with MSVC (Visual Studio Build Tools) and CUDA on Windows x64.
setlocal
set VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
if not exist bin mkdir bin
set CF=/nologo /std:c11 /O2 /arch:AVX2 /openmp /W3 /MT /D_CRT_SECURE_NO_WARNINGS
set CORE=src\gguf.c src\quant.c src\model.c
set CPU=src\cpu_kernels.c src\threads.c src\cpu_moe.c
set CUDALIB=/link /LIBPATH:"%CUDA_PATH%\lib\x64" cudart_static.lib
cl %CF% tools\q4ref.c %CORE% src\ref.c /Fobin\ /Febin\q4ref.exe || exit /b 1
cl %CF% tools\q4moe.c %CORE% %CPU% /Fobin\ /Febin\q4moe.exe || exit /b 1
nvcc -O3 -arch=sm_89 -Xcompiler "/MT /O2" -c src\gpu.cu -o bin\gpu.obj || exit /b 1
cl %CF% tools\q4gpu.c %CORE% %CPU% src\ref.c bin\gpu.obj /Fobin\ /Febin\q4gpu.exe %CUDALIB% || exit /b 1
cl %CF% tools\q4run.c %CORE% %CPU% src\ref.c src\ngram.c src\engine.c bin\gpu.obj /Fobin\ /Febin\q4run.exe %CUDALIB% || exit /b 1
cl %CF% tools\q4ngram.c %CORE% src\ngram.c /Fobin\ /Febin\q4ngram.exe || exit /b 1
cl %CF% /LD src\q4e_api.c %CORE% %CPU% src\ref.c src\ngram.c src\engine.c bin\gpu.obj /Fobin\ /Febin\q4e.dll %CUDALIB% || exit /b 1
rc /nologo /fo bin\paddock.res tools\paddock.rc || exit /b 1
cl /nologo /O2 /W3 /MT /D_CRT_SECURE_NO_WARNINGS tools\paddock.c bin\paddock.res /Fobin\ /Febin\paddock.exe /link /SUBSYSTEM:WINDOWS || exit /b 1
echo built
