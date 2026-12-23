@echo off
rem builds the inner loops of dyn.py:  dyn_core.bat   (Visual Studio 2022, x64). dyn.py loads the file whose name carries the version, so a new version never fights with a running Blender
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
cd /d "%~dp0"
cl /nologo /O2 /fp:precise /arch:AVX2 /LD dyn_core.c /Fo:"%TEMP%\dyn_core.obj" /Fe:dyn_core_%1.dll /link /NOIMPLIB /NOEXP
