@echo off
setlocal
rem NInfer Launcher: local WebUI to configure and supervise ninfer-serve.exe.
rem
rem Usage:
rem   start-launcher.bat [launcher args...]
rem     --port 8100        UI port (default 8100)
rem     --no-browser       do not open the browser automatically
rem
  rem Python: a release archive ships a prepared embeddable Python 3.11 runtime in
  rem tools\launcher\runtime\python; bootstrap.ps1 uses it without any network access.
  rem In a source checkout (no bundled runtime) it finds a usable Python 3.10+
  rem (NINFER_LAUNCHER_PYTHON, py launcher, PATH, common install dirs, conda) or
  rem downloads a portable Python once into %LOCALAPPDATA%\NInfer-Launcher\runtime
  rem and installs the launcher dependencies there.
rem
rem First run: with no ninfer-serve.exe in the tree or the launcher home, the GPU
rem is detected and the latest GitHub release for its architecture (RTX 30 = sm86,
rem RTX 40 = sm89, RTX 50 = sm120a) is downloaded and extracted automatically.
rem NINFER_LAUNCHER_NO_PROMPT=1 skips that download.
rem
rem The launcher only listens on 127.0.0.1 and never modifies the engine.

set "BIN=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%BIN%tools\launcher\bootstrap.ps1" %*
exit /b %ERRORLEVEL%
