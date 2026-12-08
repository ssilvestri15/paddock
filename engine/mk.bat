@echo off
set NoDefaultCurrentDirectoryInExePath=
rem mk.bat CMD...: runs a command inside the MSVC x64 environment, from the engine folder
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
%*
