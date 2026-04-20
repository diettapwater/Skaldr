@echo off
REM Interactive launcher — runs the full Skaldr pipeline end-to-end.
REM Prompts for each stage so you can skip animation if you're in a hurry.

setlocal ENABLEDELAYEDEXPANSION

echo === Skaldr pipeline ===
echo.

REM 1. Episode
echo [1/4] Generating episode script...
python episode_agent.py
if errorlevel 1 goto :err

REM Ask user for the episode stem
set /p STEM="Enter episode filename (without .json) from episodes/: "
set EPJSON=episodes/%STEM%.json

REM 2. Images
echo.
echo [2/4] Rendering scene images via ComfyUI...
python generate_images.py "%EPJSON%"
if errorlevel 1 goto :err

REM 3. (Optional) Animation
echo.
set /p ANIM="Run Wan 2.2 animation? slow, ~5-10 min/clip (y/N): "
if /I "!ANIM!"=="y" (
    echo [3/4] Animating scenes via Wan 2.2 I2V...
    python wan_video.py "%EPJSON%"
    if errorlevel 1 goto :err
) else (
    echo [3/4] Skipped — will use static Ken-Burns style.
)

REM 4. Assemble
echo.
echo [4/4] Assembling final video with VoxCPM2 narration...
python youtube_assembler.py "%EPJSON%"
if errorlevel 1 goto :err

echo.
echo === Done. Look for %STEM%_youtube.mp4 ===
pause
exit /b 0

:err
echo.
echo FAILED. See errors above.
pause
exit /b 1
