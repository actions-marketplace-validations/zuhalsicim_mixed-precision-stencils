@echo off
rem Run a command inside the Visual Studio developer environment (cl.exe on PATH), as gt4py's
rem compiled CPU backend needs on Windows. Usage: scripts\msvc.bat python -m mpstencils.portability ...
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -prerelease -products * -property installationPath`) do set "VSROOT=%%i"
if not defined VSROOT (
  echo No Visual Studio installation found. 1>&2
  exit /b 1
)
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
%*
