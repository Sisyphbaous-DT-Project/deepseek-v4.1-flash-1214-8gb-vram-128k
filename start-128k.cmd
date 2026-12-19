@echo off
setlocal
if not defined DS1214_WSL set "DS1214_WSL=archlinux"
wsl.exe --distribution "%DS1214_WSL%" --cd "%~dp0." --exec bash ./start-128k.sh %*
exit /b %errorlevel%
