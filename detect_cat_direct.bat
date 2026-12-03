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

if not defined TAPO_USERNAME (
	echo Missing TAPO_USERNAME in secrets.env
	popd >nul
	exit /b 1
)

if not defined TAPO_PASSWORD (
	echo Missing TAPO_PASSWORD in secrets.env
	popd >nul
	exit /b 1
)

if not defined CAT_DETECTOR_MODEL (
	set "CAT_DETECTOR_MODEL=yolo26s"
	echo Using default CAT_DETECTOR_MODEL: %CAT_DETECTOR_MODEL%
)

if not defined CAT_DETECTOR_DEVICE (
	set "CAT_DETECTOR_DEVICE=auto"
	echo Using default CAT_DETECTOR_DEVICE: %CAT_DETECTOR_DEVICE%
)

if not defined SNAPSHOT_COOLDOWN_SECONDS (
	set "SNAPSHOT_COOLDOWN_SECONDS=2"
	echo Using default SNAPSHOT_COOLDOWN_SECONDS: %SNAPSHOT_COOLDOWN_SECONDS%
)

if not defined TAPO_IP (
	echo Missing TAPO_IP in config.env
	popd >nul
	exit /b 1
)

if not defined CAT_DETECTOR_KEEP_AWAKE (
	set "CAT_DETECTOR_KEEP_AWAKE=false"
)

REM Activate virtual environment if it exists
if exist "%SCRIPT_DIR%\.venv\Scripts\activate.bat" (
	call "%SCRIPT_DIR%\.venv\Scripts\activate.bat"
) else if exist "%SCRIPT_DIR%venv\Scripts\activate.bat" (
	call "%SCRIPT_DIR%venv\Scripts\activate.bat"
)

echo.
echo.
echo Starting the Cat Detector directly against the Tapo camera...
echo.
echo.

REM Leave GPU headroom to keep up with the live main stream.
set "KEEP_AWAKE_FLAG="
if /i "%CAT_DETECTOR_KEEP_AWAKE%"=="true" (
	set "KEEP_AWAKE_FLAG=--keep-awake"
)

python cat_detector.py ^
	--model "%CAT_DETECTOR_MODEL%" ^
	--device "%CAT_DETECTOR_DEVICE%" ^
	--conf 0.30 ^
	--imgsz 960 ^
	video ^
	--tapo-ip %TAPO_IP% ^
	--tapo-username "%TAPO_USERNAME%" ^
	--tapo-password "%TAPO_PASSWORD%" ^
	--tapo-profile main ^
	--capture-buffer-size 1 ^
	--frame-skip 0 ^
	--inference-interval 0 ^
	--person-conf 0.50 ^
	--display ^
	--beep-cooldown 1.5 ^
	--snapshot-cooldown "%SNAPSHOT_COOLDOWN_SECONDS%" ^
	--telegram-send ^
	--telegram-config telegram-send.conf ^
	--no-alert-bird ^
	--no-alert-dog ^
	--no-alert-bear ^
	%KEEP_AWAKE_FLAG% %*
set "EXIT_CODE=%ERRORLEVEL%"

pause

popd >nul
exit /b %EXIT_CODE%
