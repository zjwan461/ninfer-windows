@echo off
setlocal
rem NInfer: OpenAI + Anthropic compatible server for Qwen3.8-27B GSQ-RCO IQ3_S (GGUF blocks).
rem Tuned for the RTX 5060 Ti profile (16 GB, 36-SM build, sm_120a).
rem
rem The artifact keeps llama.cpp's own ggml blocks (IQ3_S/IQ4_XS/IQ3_XXS/Q4_K/... mixed, 3.5 bpw) and
rem needs an engine built with the GGUF block path (0.8.0 or newer; the work landed from branch
rem feat/gsq-rco). Upstream builds cannot load
rem it, and no other runtime can read a .ninfer container.
rem
rem Measured on a 16 GB RTX 5060 Ti with the text+MTP weights (12.13 GiB; the published file adds
rem the vision tower and the proposal head, 12.73 GiB in total):
rem   prefill 545 tok/s, decode 31.8 tok/s, --spec mtp --draft-tokens 2 -> 47-51 tok/s,
rem   perplexity 4.01 on the documentation corpus (llama.cpp 4.14 on the same file and windows).
rem
rem --max-context 49152 with --max-concurrency 2 and --spec mtp is the largest pairing measured to
rem start here: 65536 needs 2.80 GiB of runtime reservation against 2.60 GiB free after the 12.13 GiB
rem artifact. Without --spec, 81920 fits. The automatic capacity mode reserves an extra 1 GiB of
rem headroom and does not fit at any of these widths, so the token count is explicit.
rem
rem The published file carries the indexed proposal head, but on this 12 GiB trunk --lm-head-draft
rem measured inside the run-to-run noise, so it is not passed: the 0.33 GiB is left to context.
rem The same file serves images; add --vision (32768 tokens starts on this card), e.g.
rem   start-gsqrco-rtx5060ti.bat models\Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer --max-context 32768 --vision
rem
rem Usage:
rem   start-gsqrco-rtx5060ti.bat [MODEL] [extra ninfer-serve args...]
rem     MODEL  path to a .ninfer file, or to a directory containing one
rem            (omit it to use the resolution order below)
rem
rem Model resolution, first hit wins:
rem   1. the first command-line argument
rem   2. NINFER_MODEL      full path to a .ninfer file
rem   3. NINFER_MODEL_DIR  directory holding the artifact
rem   4. models\Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer beside this script
rem
rem Binary: set NINFER_SERVER to use a ninfer-serve.exe somewhere else.
rem Extra flags can also come from NINFER_SERVE_ARGS.
rem Download the artifact first:
rem   hf download zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer --local-dir models
rem API http://127.0.0.1:8080/v1   Monitor http://127.0.0.1:8080/monitor

set "BIN=%~dp0"
set "SCRIPT_NAME=%~nx0"
set "DEFAULT_NAME=Qwen3.8-27B-GSQ-RCO-IQ3_S.ninfer"
if not defined NINFER_SERVER set "NINFER_SERVER=%BIN%ninfer-serve.exe"

set "MODEL=%~1"
if not defined MODEL goto :model_from_environment
shift
goto :resolve_model

:model_from_environment
if defined NINFER_MODEL set "MODEL=%NINFER_MODEL%"
if not defined MODEL if defined NINFER_MODEL_DIR set "MODEL=%NINFER_MODEL_DIR%\%DEFAULT_NAME%"
if not defined MODEL set "MODEL=%BIN%models\%DEFAULT_NAME%"

:resolve_model
rem Everything after MODEL is forwarded to ninfer-serve. %* is unusable here: cmd's shift does
rem not drop the first argument from %*, so the remaining arguments are collected explicitly.
set "EXTRA="
:collect_extra
if "%~1"=="" goto :expand_directory
set "EXTRA=%EXTRA% "%~1""
shift
goto :collect_extra

:expand_directory
rem A directory is accepted as well: expand it to the .ninfer file inside it.
if not exist "%MODEL%\" goto :check_model
set "MODEL_DIR=%MODEL%"
set "MODEL="
for %%F in ("%MODEL_DIR%\*.ninfer") do if not defined MODEL set "MODEL=%%~fF"
if defined MODEL goto :check_model
echo No .ninfer file found in directory: %MODEL_DIR%
goto :usage

:check_model
if not defined MODEL goto :usage
if not exist "%MODEL%" goto :usage
if not exist "%NINFER_SERVER%" (
  echo Missing %NINFER_SERVER%
  echo Put this launcher beside ninfer-serve.exe, or set NINFER_SERVER.
  pause
  exit /b 1
)

echo Starting Qwen3.8-27B GSQ-RCO IQ3_S at http://127.0.0.1:8080/v1
echo Model: %MODEL%
"%NINFER_SERVER%" "%MODEL%" ^
  --host 127.0.0.1 --port 8080 --model-id qwen3.8-27b-gsq-rco ^
  --max-context 49152 --kv-capacity 49152 --kv-dtype rk4v4-e8 --max-concurrency 2 ^
  --prefill-chunk 768 --default-max-tokens 32768 ^
  --spec mtp --draft-tokens 2 %EXTRA% %NINFER_SERVE_ARGS%
set "SERVE_EXIT=%ERRORLEVEL%"
pause
exit /b %SERVE_EXIT%

:usage
echo Model not found.
echo Usage: %SCRIPT_NAME% [MODEL] [extra ninfer-serve args...]
echo   MODEL  path to a .ninfer file, or to a directory containing one
echo Resolution order: argument, NINFER_MODEL, NINFER_MODEL_DIR, %BIN%models\%DEFAULT_NAME%
echo Download it with:
echo   hf download zjwan461/Qwen3.8-27B-GSQ-RCO-NInfer %DEFAULT_NAME% --local-dir models
pause
exit /b 1