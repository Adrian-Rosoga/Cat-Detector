@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%" >nul

if exist "config.env" (
	for /f "usebackq tokens=1,* delims==" %%A in ("config.env") do (
		set "KEY=%%A"
		set "VAL=%%B"
		if defined KEY (
			if not "!KEY:~0,1!"=="#" (
				set "!KEY!=!VAL!"
			)
		)
	)
)

if exist "secrets.env" (
	for /f "usebackq tokens=1,* delims==" %%A in ("secrets.env") do (
		set "KEY=%%A"
		set "VAL=%%B"
		if defined KEY (
			if not "!KEY:~0,1!"=="#" (
				set "!KEY!=!VAL!"
			)
		)
	)
)

if not defined CAT_DETECTOR_MODEL (
	set "CAT_DETECTOR_MODEL=yolo26s"
	echo Using default CAT_DETECTOR_MODEL: !CAT_DETECTOR_MODEL!
)

if not defined CAT_DETECTOR_DEVICE (
	set "CAT_DETECTOR_DEVICE=auto"
	echo Using default CAT_DETECTOR_DEVICE: !CAT_DETECTOR_DEVICE!
)

if not defined SNAPSHOT_COOLDOWN_SECONDS (
	set "SNAPSHOT_COOLDOWN_SECONDS=2"
	echo Using default SNAPSHOT_COOLDOWN_SECONDS: !SNAPSHOT_COOLDOWN_SECONDS!
)

if not defined CAT_DETECTOR_VIDEO_SOURCE (
	set "CAT_DETECTOR_VIDEO_SOURCE=rtsp://127.0.0.1:8554/tapo_cam1"
)

if not defined CAT_DETECTOR_ALTERNATE_VIDEO_SOURCE (
	set "CAT_DETECTOR_ALTERNATE_VIDEO_SOURCE=rtsp://127.0.0.1:8554/reolink_cam1"
)

if not defined CAT_DETECTOR_KEEP_AWAKE (
	set "CAT_DETECTOR_KEEP_AWAKE=false"
)

if not defined CAT_DETECTOR_AUTO_RECORD (
	set "CAT_DETECTOR_AUTO_RECORD=true"
)

if not defined CAT_DETECTOR_AUTO_RECORD_SECONDS (
	set "CAT_DETECTOR_AUTO_RECORD_SECONDS=5"
)

if not defined CAT_DETECTOR_AUTO_RECORD_PRE_ROLL_SECONDS (
	set "CAT_DETECTOR_AUTO_RECORD_PRE_ROLL_SECONDS=5"
)

REM Activate virtual environment if it exists
if exist "%SCRIPT_DIR%\.venv\Scripts\activate.bat" (
	call "%SCRIPT_DIR%\.venv\Scripts\activate.bat"
) else if exist "%SCRIPT_DIR%venv\Scripts\activate.bat" (
	call "%SCRIPT_DIR%venv\Scripts\activate.bat"
)

set "CAT_DETECTOR_VERSION=unknown"
for /f "tokens=2 delims== " %%V in ('findstr /b /c:"VERSION = " "%SCRIPT_DIR%cat_detector.py"') do set "CAT_DETECTOR_VERSION=%%~V"

echo.
echo Cat Detector v!CAT_DETECTOR_VERSION!
python --version
echo Model: !CAT_DETECTOR_MODEL!
echo Requested inference device: !CAT_DETECTOR_DEVICE! (effective device is reported after model initialization)
echo Inference settings: confidence=0.30, image-size=960, frame-skip=0
echo Snapshot cooldown: !SNAPSHOT_COOLDOWN_SECONDS! seconds
echo Automatic recording: !CAT_DETECTOR_AUTO_RECORD! (tail=!CAT_DETECTOR_AUTO_RECORD_SECONDS!s, pre-roll=!CAT_DETECTOR_AUTO_RECORD_PRE_ROLL_SECONDS!s)
echo Live audio and display: enabled; keep-awake: !CAT_DETECTOR_KEEP_AWAKE!
echo Starting the Cat Detector...
echo.

REM Leave GPU headroom to keep up with the live main stream.
set "KEEP_AWAKE_FLAG="
if /i "%CAT_DETECTOR_KEEP_AWAKE%"=="true" (
	set "KEEP_AWAKE_FLAG=--keep-awake"
)

REM Alternative sound file: --coco-sound-file "%SCRIPT_DIR%coco.wav"
:run_detector
python cat_detector.py ^
	--model "%CAT_DETECTOR_MODEL%" ^
	--device "%CAT_DETECTOR_DEVICE%" ^
	--conf 0.30 ^
	--imgsz 960 ^
	video ^
	--source "%CAT_DETECTOR_VIDEO_SOURCE%" ^
	--capture-buffer-size 1 ^
	--frame-skip 0 ^
	--inference-interval 0 ^
	--person-conf 0.50 ^
	--display ^
	--beep-cooldown 1.5 ^
	--coco-sound ^
	--coco-sound-file "%SCRIPT_DIR%coco_alina.wav" ^
	--snapshot-cooldown "%SNAPSHOT_COOLDOWN_SECONDS%" ^
	--telegram-send ^
	--telegram-config telegram-send.conf ^
	--no-alert-bird ^
	--no-alert-dog ^
	--no-alert-horse ^
	--no-alert-cow ^
	--no-alert-elephant ^
	--no-alert-bear ^
	%KEEP_AWAKE_FLAG% %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
	if "%EXIT_CODE%"=="73" goto detector_finished
	echo Cat Detector exited with code %EXIT_CODE%. Restarting in 15 seconds; press Ctrl+C to stop.
	timeout /t 15 /nobreak >nul 2>nul
	if errorlevel 1 powershell -NoProfile -Command "Start-Sleep -Seconds 15"
	goto run_detector
)

REM pause

:detector_finished
popd >nul
exit /b %EXIT_CODE%