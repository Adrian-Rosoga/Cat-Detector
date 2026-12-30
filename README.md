# Cat Detector (With 100% Artificial Intelligence)

Cat Detection & Beyond: Real-time Telegram alerts for every visitor.

### Video Stream

<img width="2560" height="1600" alt="image" src="https://github.com/user-attachments/assets/491983bc-4af6-42d0-b379-3f883e466fdd" />

### Alerts on Telegram

<img width="1161" height="1422" alt="image" src="https://github.com/user-attachments/assets/a27faee6-d5ea-4194-bc51-1c8b0a15da9c" />

An utility that checks whether a cat exists in:
- a single image
- a video stream (video file, webcam, or RTSP/HTTP stream)
- all images in a folder (batch mode)

## Configuration Files

Copy the provided example files and fill in your own values before first use:

```
secrets.env.EXAMPLE  ->  secrets.env
telegram-send.conf.EXAMPLE  ->  telegram-send.conf
```

`secrets.env` holds private credentials (camera username/password, Telegram bot token) and is never committed to git.
`config.env` holds non-secret runtime defaults such as the default model and snapshot file limit.

## Logs

Each run creates a log in `logs` under the current working directory. Its filename
contains the local start timestamp in `YYYYMMDD_HHMMSS` format, and the first line
records the start time. The file contains the detector's timestamped messages and
uncaught Python exception tracebacks; console output remains unchanged. Logs may
contain sensitive information and are excluded from git.

Recording and snapshot filenames use the same local timestamp format. When
multiple files of the same kind are created in one second, a sequence suffix
such as `-2` prevents existing files from being overwritten.

## Install

```
pip install -r requirements.txt
```

For Telegram alerts, also install `telegram-send` and configure it with the
provided example file. OpenVINO is optional; install it separately if using an
OpenVINO model.

## Windows Prerequisite

If you are running this project on Windows and `detect_cat.bat` fails during `import torch` with an error mentioning `c10.dll` or DLL initialization, install or update the Microsoft Visual C++ 2015+ Redistributable (x64).

This project was validated on Python 3.14 after upgrading the x64 runtime package to the current release.

Using `winget`:

```powershell
winget install --id Microsoft.VCRedist.2015+.x64 --exact --accept-package-agreements --accept-source-agreements
```

## Windows Quick Start (.bat)

Use the launcher file to run the utility on Windows:

```bat
detect_cat.bat --model yolo26n image --source "Cat Photo Samples\2026-03-22 15.49.09.jpg"
```

It will automatically:
- use `.venv\Scripts\python.exe` when available, otherwise `venv\Scripts\python.exe` if present
- load non-secret defaults from `config.env` if the file exists
- load environment variables from `secrets.env` if the file exists
- pass all arguments through to `cat_detector.py`

Load order is `config.env` first, then `secrets.env` (so secrets can override defaults when needed).

Only one Cat Detector process can run on a computer at a time, including image,
video, and batch modes. A second process exits with code 73; close the running
instance before starting another. The operating system releases the guard when
the process exits, including after a crash.

## VS Code Python Setup

The workspace is configured to use `venv\Scripts\python.exe` directly. Open a
new VS Code terminal and verify the environment with:

```bat
python --version
```

The prompt should show `(venv)`, and `python` should refer to
`venv\Scripts\python.exe`. If VS Code has already selected a different
interpreter, run **Python: Select Interpreter** and choose
`C:\Code\Cat-Detector\venv\Scripts\python.exe`.

Use the workspace tasks under **Terminal > Run Task** to compile or test with
the project interpreter without depending on the Windows `python` alias.

## Selectable Video Sources

`detect_cat.bat` uses these go2rtc RTSP sources from `config.env`:

```text
CAT_DETECTOR_VIDEO_SOURCE=rtsp://127.0.0.1:8554/tapo_cam1
CAT_DETECTOR_ALTERNATE_VIDEO_SOURCE=rtsp://127.0.0.1:8554/reolink_cam1
```

Configure the corresponding streams in go2rtc before using them. Press `c` or
`C` in the video window, or send `c` or `/c` to Telegram, to switch cameras.
The last selected camera is remembered across restarts in
`%LOCALAPPDATA%\CatDetector\camera.json`; on the first run the primary source
is selected. An unavailable camera is retried and you can switch back while
it reconnects. Live audio follows the selected camera. Active manual and
automatic recordings finish on a switch; new recordings use the new source.
An active `--output` recording also ends on a switch and must be restarted
by restarting the program.

Change either environment variable to use a different source. You can also override them for one run:

```bat
detect_cat.bat --source rtsp://127.0.0.1:8554/tapo_cam1 --alternate-source rtsp://127.0.0.1:8554/reolink_cam1
```

For other launchers or direct Python use, configure the second source using
`CAT_DETECTOR_ALTERNATE_VIDEO_SOURCE` or `--alternate-source`; camera switching
is unavailable when no second source is configured.

To connect directly to the Tapo camera instead, use:

```bat
detect_cat_direct.bat
```

## Supported Options

- `--model` (yolo26n, yolo26s, or path to .pt)
- `--conf` (confidence threshold)
- `--person-conf` (optional additional person confidence threshold in video mode)
- `--imgsz` (image size)
- `--display` (show annotated video window)
- `--fit-display` (fit preview to screen)
- `--output` (save annotated video)
- `--snapshot-dir` (where to save snapshots)
- `--snapshot-cooldown` (min seconds between snapshots)
- `--snapshot-max-files` (max files in snapshot dir)
- `--telegram-send` (enable Telegram snapshots and stream alerts)
- `--telegram-keepalive` / `--no-telegram-keepalive` (send an hourly Telegram stream snapshot; default ON, requires `--telegram-send`)
- `--telegram-config` (telegram-send.conf path)
- `--alert-person`, `--alert-bird`, `--alert-dog`, `--alert-bear`, `--alert-horse`, `--alert-cow`, `--alert-elephant` (enable/disable triggers with `--no-alert-...`)
- `--beep-on-cat` (audio alert)
- `--beep-cooldown` (min seconds between beeps)
- `--coco-sound` / `--no-coco-sound` (say "coco" from a WAV file instead of the beep)
- `--coco-sound-file` (WAV file for the coco sound)
- `--record-audio` (enable audio in manual and automatic MP4 recordings)
- `--record-audio-gain-db` (gain applied to recorded audio during mux)
- `--auto-record` / `--no-auto-record` (enable/disable automatic recordings)
- `--auto-record-seconds` (seconds to record after the last detection; default: 5)
- `--auto-record-pre-roll-seconds` (seconds of pre-detection video retained in RAM; default: 5)
- `--play-audio` / `--no-play-audio` (live source-audio playback on the PC)
- `--play-audio-gain-db` (gain applied to live source audio on the PC)
- `--timing-log` (print timing diagnostics)

### Video Window Controls
- `q` to end
- `o` to show current active options (popup window with dynamically sized font that auto-fits to window)
- `r` to toggle manual recording on/off (saved to `recordings/`)
- `s` to save a manual snapshot (saved to `snapshots_manual/`)
- `a` or `A` to toggle live source-audio playback on/off
- `t` to toggle Telegram alerts on/off
- `d` or `D` to toggle detection on/off while keeping the preview running
- `c` or `C` to switch cameras when a second source is configured

The `a`, `t`, `d`, and `c` labels turn yellow when they differ from their
defaults: the startup audio and Telegram settings, detection on, and the primary
camera. A remembered alternate camera is highlighted after restart.

With Telegram credentials configured, changes made with `a`, `t`, `d`, and `c`
send a confirmation to the configured chat, even when Telegram alerts are off.

Telegram commands:
- Send `h` or `/h` to get short descriptions of the available commands.
- Send `t`, `/t`, or `/telegram` to the configured bot chat to toggle Telegram alerts on/off.
- Send `d` or `/d` to toggle detection on/off and reduce PC usage while keeping the live image preview running.
- Send `a` or `/a` to toggle live source-audio playback on the PC on/off.
- Send `q` or `/q` to check detection, live audio, Telegram alerts, and the selected camera.
- Send `c` or `/c` to switch cameras when a second source is configured.
- Send `p` or `/p` to receive the latest camera frame, even when alerts are off.
  If no frame is available, the bot replies that the snapshot is unavailable.
- Unrecognized commands and other text messages return the command helper.
- Commands are case-insensitive.
- All commands work whether Telegram alerts are currently enabled or disabled.
- Messages from other Telegram chats are ignored.

## Changelog
- Added options to disable dog and bear detection
- Video window watermark updated for new controls
- On Windows, the fitted video window opens at the largest aspect-preserving size that fits the desktop
- Removed .vbs and extra .bat launcher
- Press `o` in video window to see current options
- Options popup now uses a dynamically sized font that auto-fits the text to the popup window, ensuring all options are visible and readable
- Added interactive recording toggle in the live window (`r`)
- Added blinking `REC` visual cue while recording is active
- Added manual snapshot capture from live window (`s`) with overlay/captions included
- Added short popup confirmation when manual snapshots are saved
- Added audio to manual MP4 recordings using the source stream audio
- Added live source-audio playback on the PC with runtime toggle (`a`)
- Added configurable live-audio gain via `config.env` / CLI
- Image mode now filters to cats only (consistent with video mode class filtering)
- All log messages now include `[YYYY-MM-DD HH:MM:SS]` datetime timestamps
- RTSP streams now use TCP transport with socket/I/O timeouts for reliable connectivity
- Stream reconnection uses exponential backoff (2s–15s) instead of flat 1s delay
- `cap.read()` is wrapped in a 15-second threaded timeout; timed-out captures are released only after the read returns
- Stream reconnection counter bug fixed — each attempt now gets a full retry window
- Successful stream reconnections are logged with `stream_reconnected=True`

Supported built-in aliases:
- `yolo26n` -> `yolo26n.pt`
- `yolo26s` -> `yolo26s.pt`

Model weight files (`*.pt`) are intentionally not committed to git. If a selected model file is missing locally, Ultralytics can download it automatically on first use.

You can choose model in three ways:
- pass alias: `--model yolo26s`
- pass file path: `--model path/to/custom.pt`
- set `CAT_DETECTOR_MODEL` in `config.env` for persistent local defaults
- set `CAT_DETECTOR_MODEL` as a regular environment variable for the current session

Small/distant cat tuning:
- lower `--conf` (for example `0.10`)
- raise `--imgsz` (for example `1280`)
- avoid `--frame-skip` and `--inference-interval` when maximum sensitivity matters

`config.env` example:

```env
CAT_DETECTOR_MODEL=yolo26s
CAT_DETECTOR_PLAY_AUDIO_GAIN_DB=12.0
CAT_DETECTOR_TELEGRAM_KEEPALIVE=true
```

PowerShell example:

```powershell
$env:CAT_DETECTOR_MODEL = "yolo26s"
```

## Run on an Image

```bash
python cat_detector.py --model yolo26n image --source path/to/photo.jpg --save out.jpg
```

Output example:

```text
cat_found=True
top_cat_confidence=0.9123
saved_annotated_image=out.jpg
```

## Run on Video / Stream

Video file:

```bash
python cat_detector.py --model yolo26s video --source path/to/video.mp4 --display --output out.mp4
```

Webcam (index 0):

```bash
python cat_detector.py --model yolo26n video --source 0 --display
```

RTSP stream:

```bash
python cat_detector.py --model yolo26s video --source rtsp://user:pass@ip:554/stream --display
```

Tapo C310 by IP (RTSP URL built automatically):

```bash
python cat_detector.py --model yolo26n video --tapo-ip 192.168.1.111 --tapo-username admin --tapo-password YOUR_PASSWORD --tapo-profile main --display
```

For non-interactive testing, limit processing:

```bash
python cat_detector.py --model yolo26s video --tapo-ip 192.168.1.111 --tapo-username admin --tapo-password YOUR_PASSWORD --tapo-profile main --max-frames 100
```

Notes:
- `--tapo-profile main` maps to `stream1`
- `--tapo-profile sub` maps to `stream2`
- In video mode, provide either `--source` or `--tapo-ip`.
- RTSP streams use TCP transport with 10-second socket/I/O timeouts.
- Network stream interruptions trigger unlimited reconnect attempts with exponential backoff (2s–15s); other sources stop after 20 attempts.
- With `--telegram-send` enabled, startup connection failures and stream interruptions send a Telegram alert, followed by a notification when a frame is received again. The stream label omits URL credentials.
- Stream reconnection notifications include the first recovered frame as a Telegram photo. An hourly photo keepalive is enabled by default and can be disabled with `--no-telegram-keepalive` or `CAT_DETECTOR_TELEGRAM_KEEPALIVE=false`.
- Hourly keepalive captions end with the current detection and Telegram alert states.
- Telegram sends use `telegram-send --timeout 40` (its ~5s default is too short for photo uploads); timed-out sends are logged as "delivery unknown" and not retried to avoid duplicates.
- A single failed Telegram command poll (e.g. `WinError 10054` connection reset) is retried silently after 1 second. Repeated failures are logged and retried every 5 seconds, then `telegram_command_poll_recovered=True` is logged when a poll succeeds. Connection-error retries for outgoing messages log `telegram_send_retry_succeeded=True` on success.
- If the audio output device drops, `live_audio_interrupted=...` is logged and playback restarts immediately. If the restart also fails (e.g. disconnected Remote Desktop), a `live_audio_warning` is logged once and retries continue silently every 30s. `live_audio_started=True` is logged when audio recovers.
- With `--display` enabled, the preview uses a full-size TV-static card with a bold red "NO INCOMING STREAM" message until frames arrive and during reconnects.
- `cap.read()` has a 15-second timeout. A timed-out capture is released by its reader when the read returns, avoiding concurrent access to its decoder.
- Successful reconnections are logged with `stream_reconnected=True`.
- `detect_cat.bat` restarts the detector after a nonzero exit, including a native crash, with a 15-second delay. A normal quit does not restart it; press Ctrl+C to stop a restart loop. Persistent configuration errors will also be retried and logged.
- Snapshot saving and Telegram sending run on a background worker to reduce frame-loop stalls.

When `--display` is enabled, use the bottom-left on-screen controls helper for live interaction.
On Windows, the default fitted preview starts in a centered window sized to the
image, filling the primary desktop's available height without side bars. If the
screen is too narrow, it fits the available width instead. The full frame remains
visible; manually resizing the window can add black bars to preserve its aspect
ratio.
Use `--no-fit-display` to pass the raw frame to OpenCV; window scaling then
depends on the display backend and may stretch it.

Live audio behavior:
- Live source audio is enabled by default for RTSP/file sources and plays on the PC speakers.
- Press `a` or `A` in the video window, or send `a` or `/a` to Telegram, to toggle live audio on or off.
- Use `--no-play-audio` to start with live audio disabled.
- Use `--play-audio-gain-db` or `CAT_DETECTOR_PLAY_AUDIO_GAIN_DB` to make live playback louder or quieter.
- If playback fails, the detector reports the error and retries every 30 seconds; audio still requires a working output device and driver.
- The `imageio-ffmpeg` dependency provides FFmpeg for decoding and recording.
  FFplay is optional and is preferred for live playback when available; otherwise
  the detector uses FFmpeg with `sounddevice`.
- On Windows, an optional [FFmpeg build with FFplay](https://www.gyan.dev/ffmpeg/builds/)
  can be installed with `winget install -e --id Gyan.FFmpeg`. Restart the
  terminal and detector, then check `ffplay -version`. Installing it may also
  change which FFmpeg executable is selected from `PATH`; `FFMPEG_PATH` and
  `FFPLAY_PATH` can select specific executables. Compare playback and
  performance on the actual stream; a new backend cannot fix a missing driver.
- Adjust `--record-audio-gain-db` gradually and listen to representative clips;
  increasing gain can also amplify noise or clip louder sounds.

Video overlay behavior:
- Status banner is shown on the left side at mid-height.
- Text is red on a pale-yellow background.
- `CAT DETECTED` and `NO CAT YET` use the same bold font style.
- A short two-tone chime (~250 ms) is played when a cat is detected.
- A blinking `REC` cue appears near the bottom-left when a recording is active.

Recording behavior:
- By default, detecting a supported snapshot trigger class starts an automatic
  recording in `recordings/`, named `recording_<datetime>_auto.mp4`. The last
  5 seconds of video are buffered in RAM and prepended when recording starts.
  The timer resets on each detection and stops the recording 5 seconds after the last one.
- Set `CAT_DETECTOR_AUTO_RECORD=false` in `config.env` or use
  `--no-auto-record` to disable this. Set `CAT_DETECTOR_AUTO_RECORD_SECONDS`
  or pass `--auto-record-seconds` to change the delay (non-negative seconds).
- Set `CAT_DETECTOR_AUTO_RECORD_PRE_ROLL_SECONDS` or pass
  `--auto-record-pre-roll-seconds` to change the pre-detection buffer duration
  (default: 5 seconds; buffered video uses RAM proportional to resolution and frame rate).
- Automatic recording works without a preview window and is independent of
  manual recording. It stops on shutdown, even if the delay has not elapsed.
- Press `r` to start/stop manual recording to `recordings/`.
- Both kinds of MP4 recording include audio from the source stream when available.
- Automatic recording audio begins at detection; pre-detection video has silence.
  Short audio is padded so it cannot truncate the recorded video.
- For live sources, recorded video preserves elapsed time when frames arrive
  slower than the camera's advertised frame rate by repeating the latest frame.
- Recording audio is muxed into the final MP4 on stop.
- Automatic recording finalization runs separately from detection; shutdown
  waits for pending recordings to finish.
- Use `--record-audio-gain-db` to increase or decrease recorded audio loudness.

Alert options:
- `--beep-on-cat` / `--no-beep-on-cat` to enable or disable the cat-only alert sound
- `--beep-cooldown` to control minimum seconds between alerts (default: 3.0)
- `--coco-sound` / `--no-coco-sound` to say "coco" from a WAV file instead of the two-tone beep (default: enabled; falls back to the beep if the file cannot be played)
- `--coco-sound-file` to choose the WAV file (default: `coco.wav` next to the script; replace it to change the sound)
System options:
- `--keep-awake` / `--no-keep-awake` to prevent system sleep and screen-off while running (default: disabled)

Detection tuning:
- `--imgsz` increases inference resolution; this helps small/far cats at the cost of speed
- lower `--conf` if small cats are being missed
- `--person-conf` sets a separate minimum for person detections in video mode;
  other classes retain `--conf`. The global threshold is applied first, so the
  effective person minimum is the higher of the two. It defaults to `--conf`
  when omitted; `detect_cat.bat` uses `--conf 0.30` and `--person-conf 0.50`.
  This may reduce false person alerts but can also miss real people. Filtered
  person boxes do not appear in results, snapshots, or Telegram alerts.
  Override the launcher's setting, for example, with `detect_cat.bat --person-conf 0.60`.

Performance options:
- `--frame-skip` skips frames between inference runs in live video mode
- `--inference-interval` enforces a minimum delay between inference runs
- `--capture-buffer-size` sets preferred OpenCV live capture queue depth (default: 1, lower reduces stale-frame delay)
- `--timing-log` prints timing diagnostics for inference, snapshot save, Telegram send, and video write

Live latency tuning:
- If live view is delayed, the most common cause is backlog: inference takes longer than incoming RTSP frame rate, so old frames queue up.
- Keep `--capture-buffer-size 1` to minimize queued stale frames.
- Use light throttling (`--frame-skip 1`) to reduce per-second inference load and help the loop keep up.
- If delay persists, lower model cost first (`--model yolo26n`) and then reduce resolution (`--imgsz 960`) while keeping low confidence.

Snapshot options (video mode):
- A timestamped snapshot is saved whenever a supported trigger class is detected (person, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra).
- Only trigger classes are passed to the YOLO inference engine (`classes=` filter); unrelated COCO classes such as `train` or `car` are suppressed entirely and will not appear in the overlay.
- `--snapshot-dir` sets output folder (default: `snapshots`)
- `--snapshot-cooldown` sets minimum seconds between snapshots (default: 2.0; `detect_coco.bat` uses 30 s to avoid Telegram flooding)
- `--snapshot-max-files` sets the maximum number of files to keep in the snapshot directory; the oldest files are deleted when the limit is exceeded (default from `SNAPSHOT_MAX_FILES` in `config.env`, or 1000; set to 0 to disable)
- If `--telegram-send` is enabled, snapshots are sent only when a supported trigger detection is present.
- Manual snapshots can be taken any time in display mode by pressing `s`; these are saved to `snapshots_manual/` and include current overlays/captions.

Telegram snapshot delivery:
- Enable with `--telegram-send`
- Bot token can be passed via `--telegram-token` or `TELEGRAM_BOT_TOKEN`
- Chat id can be passed via `--telegram-chat-id` or `TELEGRAM_CHAT_ID`
- Config file path can be set with `--telegram-config` (default: `telegram-send.conf`)
- Telegram connection failures are retried twice. Other failures, including a
  45-second subprocess timeout with unknown delivery status, are logged with the
  snapshot path; saved snapshots remain available locally.

Example:

```bash
python cat_detector.py --model yolo26s video --tapo-ip 192.168.1.111 --tapo-username tapocam --tapo-password YOUR_PASSWORD --display --telegram-send --telegram-chat-id YOUR_CHAT_ID
```

At the end of streaming, the tool prints:

```text
cat_seen_in_stream=True
```

## Run on a Folder (Batch)

```bash
python cat_detector.py --model yolo26n --conf 0.10 batch --source "Cat Photo Samples" --output-dir test_outputs_conf010
```

Example output:

```text
image=photo1.jpg cat_found=True top_cat_confidence=0.2115
image=photo2.jpg cat_found=False top_cat_confidence=0.0000
batch_total_images=2
batch_cat_images=1
batch_no_cat_images=1
saved_annotated_batch_dir=test_outputs_conf010
```

## Recent Validation and Hardening

Latest updates verified in this workspace:
- Model selection is configurable via `--model` aliases (`yolo26n`, `yolo26s`) and optional `CAT_DETECTOR_MODEL` environment variable.
- `yolo26s` was tested on the Tapo stream and completed successfully.
- A matched `yolo26n` vs `yolo26s` comparison run (same frame limit) completed successfully.
- Video mode now handles intermittent decode/read issues with retry and reconnect behavior instead of immediate termination.

Recommended quick validation command:

```bat
detect_cat.bat --model yolo26s video --tapo-ip 192.168.1.111 --tapo-username YOUR_USER --tapo-password YOUR_PASSWORD --tapo-profile main --capture-buffer-size 1 --frame-skip 1 --display --max-frames 300 --beep-cooldown 1.5
```

## UX and System Improvements

### Keep-Awake (Prevent Sleep)

By default, the program prevents the system from sleeping and the screen from turning off while running.

- Controlled via `--keep-awake` / `--no-keep-awake` (default: enabled).
- Uses the Windows `SetThreadExecutionState` API to block both system sleep and display power-off.
- Automatically restored to normal power policy when the program exits.

### Program Version Display

The program version (`Cat Detector 1.0`) is rendered in the bottom-right corner of the video window using the same font and color scheme as the controls watermark.

### Snapshot-Saved Popup

The popup shown after pressing `s` to take a manual snapshot now:
- Stays visible for 2 seconds (up from 1.5 s).
- Displays the full absolute path to the saved file below the title.

### Options Popup (o key)

Path-type settings in the options popup (`model`, `output`, `snapshot_dir`, `telegram_config`, `source`, `output_dir`, `save`) are now shown as full absolute paths.

### App Icon

A Google Android smiling cat emoji (😺) is used as the application icon in the OpenCV video window and all tkinter popups (Snapshot Saved, Current Options).

The icon file `cat_icon.png` in the project root is loaded automatically; a programmatic fallback is used if the file is absent.

### h-Key Popup Reliability Fix

The options popup (o key) could silently fail to appear ~2 in 10 presses due to concurrent `tk.Tk()` instances across threads. Fixed with a `threading.Event` guard that ensures only one popup exists at a time.

### Window Close Button

Clicking the X button on the video window now cleanly stops the program (same as pressing `q`). Previously the window would flicker — disappear and immediately reappear — because `cv2.imshow()` was recreating it on the next loop iteration.

### Preview Window Size

On Windows, the fitted video window starts at the largest aspect-preserving size
that fits the desktop work area, keeping the title bar and taskbar visible.

## Device Selection and GPU Acceleration

The detector now supports an explicit `--device` option for Ultralytics inference routing.

Examples:

```bash
python cat_detector.py --model yolo26s --device auto video --source 0 --display
python cat_detector.py --model yolo26s --device cpu video --source 0 --display
python cat_detector.py --model yolo26s_openvino_model --device GPU video --source 0 --display
```

Notes:
- `--device auto` is the default
- you can also set `CAT_DETECTOR_DEVICE` in your environment or `config.env`
- the program now prints `inference_device_requested=...`
- when available, it also prints `inference_device_effective=...`

For an NVIDIA GPU with a PyTorch `.pt` model, `auto` selects CUDA only when the
installed PyTorch build supports CUDA and the GPU is available to it. A working
`nvidia-smi` alone does not mean that PyTorch has CUDA support. For example, on
Windows with the project's `venv`, install compatible CUDA-enabled PyTorch and
TorchVision builds (this pair was verified with Python 3.15 and CUDA 13.0):

```powershell
.\venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Use the Python executable from `.venv` instead if that environment exists:
the launcher prefers it over `venv`. The last value in the check should be
`True`; after inference, look for `inference_device_effective=cuda:0`.
Set `CAT_DETECTOR_DEVICE=0` to require the first CUDA GPU rather than allowing
`auto` to fall back to CPU. OpenVINO models use a separate backend.

For Intel Iris Xe, CUDA and ROCm are not applicable. The practical acceleration path is OpenVINO.

Typical OpenVINO workflow:

```powershell
pip install --upgrade openvino ultralytics
yolo export model=yolo26s.pt format=openvino imgsz=640
python cat_detector.py --model yolo26s_openvino_model --device GPU video --tapo-ip 192.168.1.111 --tapo-username YOUR_USER --tapo-password YOUR_PASSWORD --tapo-profile main --display
```

If Intel GPU execution is unavailable or unstable on your system, retry with the exported OpenVINO model and `--device CPU`.

## M900-CFR OpenVINO Performance Optimization

A comprehensive OpenVINO inference optimization and benchmarking was performed on the M900-CFR machine (Intel Core i3-6100T @ 3.20GHz with 2 cores / 4 threads, Intel HD Graphics 530 GPU).

### Benchmark Results (M900-CFR)

| Scenario | Latency | FPS | Notes |
|----------|---------|-----|-------|
| PyTorch CPU (baseline, current) | 127.82 ms | 7.82 | End-to-end inference on yolo26n.pt |
| OpenVINO CPU (latency mode) | 61.78 ms | 16.16 | OpenVINO IR runtime on CPU |
| OpenVINO GPU (latency mode) | 58.97 ms | 16.92 | OpenVINO IR runtime on Intel HD Graphics 530 |
| OpenVINO CPU (throughput mode) | ~189.67 ms | 20.80 | Multi-stream parallel inference for batch processing |
| OpenVINO GPU (throughput mode) | ~225.75 ms | 17.66 | Multi-stream mode on GPU |

### Key Findings

- **OpenVINO CPU provides 2.07× speedup** over PyTorch CPU baseline for latency-sensitive live monitoring (61.78 ms vs 127.82 ms).
- **OpenVINO GPU provides 2.17× speedup** (58.97 ms vs 127.82 ms) and is optimal for single-inference latency, though GPU model compilation takes ~15.6 seconds one-time overhead.
- **For sustained throughput streaming**, OpenVINO CPU is superior to GPU on this hardware (20.80 FPS vs 17.66 FPS in throughput mode).
- Model export to OpenVINO IR format preserves detection accuracy while enabling hardware-specific optimizations.

## Recording Compatibility Update (Windows)

Recent updates improved manual recording compatibility for stricter MP4 viewers/extensions on Windows.

### What Was Fixed

- Recording writer selection now prefers the Windows Media Foundation backend first on Windows.
- Codec fallback now prioritizes H.264-compatible output (`avc1`) before legacy fallbacks.
- Output writer initialization uses the first processed frame dimensions to avoid size/header mismatches.
- Repeated write failures now disable the writer after the first error to prevent warning spam.
- Interactive recording remembers the last successful codec to reduce repeated probing noise.

### Why This Matters

Some viewers accepted older recordings while others rejected them when the file was written with less compatible stream tagging (for example `FMP4`). The updated backend/codec strategy produces more broadly compatible MP4 files on this machine.

### Runtime Diagnostics

Current recording/audio log lines focus on key events. Useful entries include:

- `interactive_recording_started=...`
- `interactive_recording_audio_started=...`
- `interactive_recording_audio_gain_db=...`
- `interactive_recording_muxed=...`
- `interactive_recording_stopped=...`
- `live_audio_started=True/False`

### REC Indicator UX

The `REC` cue animation was changed from hard on/off blinking to a smooth pulse for better visibility and reduced flicker.

### Recommended Configuration for M900-CFR

Use the optimized launcher **`detect_cat_m900_cfr.bat`** which hardcodes the recommended settings:

```bat
--model yolo26n_ov    # OpenVINO-exported nano model (9.7 MB)
--device CPU           # CPU inference (best sustained throughput for continuous streams)
```

Run with:

```powershell
.\detect_cat_m900_cfr.bat
```

This configuration trades ~58 ms per-frame latency (GPU) for reliable sustained throughput monitoring, making it suitable for the M900-CFR's dual-core CPU and integrated GPU architecture.

## Performance Tuning (Main PC)

The main PC (Intel i7-1360P) runs the Tapo C310 main stream at 2304×1296 @ 14 fps. Measured inference costs:

| Model / imgsz | Inference | Effective FPS |
|---|---|---|
| yolo26n @ 1280 | 139ms | 7.2 |
| yolo26n @ 960 | 85ms | 11.8 |
| yolo26n @ 640 | 51ms | 19.6 |

These are historical CPU measurements, not measurements of the current GPU launcher.
`detect_cat.bat` uses the main stream, `--imgsz 960`, `--frame-skip 0`, and
`--inference-interval 0`. The configured `yolo26l` model and `--conf 0.30`
are unchanged. Reducing inference resolution trades small-object detail for
headroom; it does not change the camera stream or saved image resolution.

On the RTX 5060 Ti 8 GB, 2304-size synthetic inference averaged 91 ms, exceeding
the camera's reported 14 fps (about 71 ms per frame). In a short live test at
960 with display enabled, 240 frames ran at 17.5 warmed frames per second, with
20.2 ms average warmed inference time. Audio, snapshots, and Telegram were
disabled for that test, and actual camera-to-screen latency was not measured.
Startup, camera/network buffering, other workloads, and those features can still
cause lag; zero latency is not guaranteed. Restarting the launcher opens a fresh
stream rather than retaining the previous process's backlog.

Use `--timing-log` and check `inference_device_effective` on the actual stream.
`auto` can fall back to CPU; configure `CAT_DETECTOR_DEVICE=0` to require CUDA.
If lag persists, lower the launcher's image size further or increase
`--frame-skip` (which trades detection opportunities for throughput). The capture
buffer size is only a request to the backend and may not prevent backlog.
