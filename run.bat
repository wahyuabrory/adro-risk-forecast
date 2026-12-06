@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
if errorlevel 1 (
    echo.
    echo Aplikasi gagal dijalankan. Periksa pesan error di atas.
    pause
)
