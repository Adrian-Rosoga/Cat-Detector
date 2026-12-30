import argparse
import builtins
import ctypes
import json
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta

_PROGRAM_STARTED = datetime.now()

import math
import os
import shutil
import sys
import tempfile
import threading
from queue import Queue
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from urllib.parse import quote, urlsplit
from typing import Callable, Iterable, Set, Union
import wave

import cv2
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None

try:
    import imageio_ffmpeg  # type: ignore[import-not-found]
except ImportError:
    imageio_ffmpeg = None

try:
    import sounddevice as sd  # type: ignore[import-not-found]
except ImportError:
    sd = None


_RAW_PRINT = builtins.print
_LOG_FILE = None
_LOG_LOCK = threading.Lock()

VERSION = "2.1"

SINGLE_INSTANCE_NAME = "CatDetector-2EAA6B62-9DD9-46C0-B6AE-1B12BC9C8BA9"
ALREADY_RUNNING_EXIT_CODE = 73

_LOG_COLORS = {
    "INFO": "\033[96m",
    "WARN": "\033[93m",
    "ERROR": "\033[91m",
}
_LOG_RESET = "\033[0m"


class AlreadyRunningError(Exception):
    pass


@contextmanager
def single_instance_guard():
    if os.name == "nt":
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        ctypes.set_last_error(0)
        handle = kernel32.CreateMutexW(None, False, f"Global\\{SINGLE_INSTANCE_NAME}")
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        already_exists = ctypes.get_last_error() == 183
        try:
            if already_exists:
                raise AlreadyRunningError
            yield
        finally:
            if not kernel32.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())
    else:
        import errno
        import fcntl
        import stat

        lock_path = os.path.join("/tmp", f"{SINGLE_INSTANCE_NAME}.lock")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK
        try:
            fd = os.open(lock_path, flags | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            fd = os.open(lock_path, flags)
        else:
            try:
                os.fchmod(fd, 0o644)
            except OSError:
                os.close(fd)
                raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise RuntimeError(f"Single-instance lock is not a regular file: {lock_path}")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN):
                    raise AlreadyRunningError from exc
                raise
            yield
        finally:
            os.close(fd)


def reserve_timestamped_path(
    directory: str, prefix: str, timestamp: str, extension: str,
    suffix: str = "", related_extension: str = "",
) -> str:
    sequence = 1
    while True:
        counter = "" if sequence == 1 else f"-{sequence}"
        stem = f"{prefix}{timestamp}{counter}{suffix}"
        path = os.path.join(directory, f"{stem}{extension}")
        if related_extension and os.path.lexists(os.path.join(directory, f"{stem}{related_extension}")):
            sequence += 1
            continue
        try:
            with open(path, "xb"):
                pass
        except FileExistsError:
            sequence += 1
            continue
        if related_extension and os.path.lexists(os.path.join(directory, f"{stem}{related_extension}")):
            os.remove(path)
            sequence += 1
            continue
        return path


def _classify_log_level(message: str) -> str:
    stripped = message.lstrip()
    upper = stripped.upper()
    if upper.startswith("ERROR:"):
        return "ERROR"
    if upper.startswith("WARN:"):
        return "WARN"
    if upper.startswith("INFO:"):
        return "INFO"

    lowered = stripped.lower()
    if "_error=" in lowered or lowered.startswith("error"):
        return "ERROR"
    if "_warning=" in lowered or lowered.startswith("warning"):
        return "WARN"
    return "INFO"


def print(*args, **kwargs):
    """Print with INFO/WARN/ERROR prefix and ANSI colors for console visibility."""
    if not args:
        return _RAW_PRINT(*args, **kwargs)

    sep = kwargs.get("sep", " ")
    end = kwargs.get("end", "\n")
    file = kwargs.get("file", sys.stdout)
    flush = kwargs.get("flush", False)
    message = sep.join(str(arg) for arg in args)

    # Preserve bell behavior used by the short alert fallback.
    if message == "\a" and end == "":
        return _RAW_PRINT(message, end=end, file=file, flush=flush)

    # Keep empty spacer lines unprefixed for readability.
    if message.strip() == "":
        return _RAW_PRINT(message, end=end, file=file, flush=flush)

    level = _classify_log_level(message)
    normalized = message
    if not message.lstrip().upper().startswith(("INFO:", "WARN:", "ERROR:")):
        normalized = f"{level}: {message}"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    normalized = f"[{timestamp}] {normalized}"

    with _LOG_LOCK:
        if _LOG_FILE is not None:
            _RAW_PRINT(normalized, end=end, file=_LOG_FILE, flush=True)

    color = _LOG_COLORS.get(level, "")
    no_color = bool(os.getenv("NO_COLOR"))
    supports_color = hasattr(file, "isatty") and file.isatty() and not no_color
    output = f"{color}{normalized}{_LOG_RESET}" if supports_color else normalized
    return _RAW_PRINT(output, end=end, file=file, flush=flush)


MODEL_ALIASES = {
    "yolo26n": "yolo26n.pt",
    "yolo26s": "yolo26s.pt",
    "yolo26n_ov": "yolo26n_openvino_model",
    "yolo26s_ov": "yolo26s_openvino_model",
}


def normalize_inference_device(device_value: str) -> str:
    """Normalize CLI device value used for model.predict device routing."""
    normalized = (device_value or "").strip()
    if not normalized:
        return "auto"
    lowered = normalized.lower()
    return "auto" if lowered == "auto" else normalized


def resolve_predict_device_arg(device_value: str):
    """Return device argument for Ultralytics predict call, using auto-routing when requested."""
    return None if device_value == "auto" else device_value


def print_inference_runtime_info(args: argparse.Namespace, model: YOLO) -> None:
    """Print selected and effective inference device/backend hints for diagnostics."""
    print(f"inference_device_requested={args.device}")
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        effective_device = getattr(predictor, "device", None)
        if effective_device is not None:
            print(f"inference_device_effective={effective_device}")


def resolve_model_path(model_value: str) -> str:
    """Resolve a configured model alias to a weights file path."""
    normalized = model_value.strip()
    if not normalized:
        raise RuntimeError("Model value cannot be empty.")

    lowered = normalized.lower()
    if lowered in MODEL_ALIASES:
        return MODEL_ALIASES[lowered]

    if lowered.endswith(".pt"):
        stem = lowered[:-3]
        if stem in MODEL_ALIASES:
            return MODEL_ALIASES[stem]

    return normalized


def parse_source(source: str) -> Union[int, str]:
    """Convert numeric camera index strings to int, leave other sources unchanged."""
    if source.isdigit():
        return int(source)
    return source


def build_tapo_rtsp_url(ip: str, username: str, password: str, profile: str) -> str:
    """Build an RTSP URL for a Tapo C310 camera profile."""
    stream_path = "stream1" if profile == "main" else "stream2"
    safe_user = quote(username, safe="")
    safe_password = quote(password, safe="")
    return f"rtsp://{safe_user}:{safe_password}@{ip}:554/{stream_path}"


def resolve_video_source(args: argparse.Namespace) -> tuple[Union[int, str], str]:
    """Resolve either a generic source or a Tapo-derived RTSP source."""
    if args.tapo_ip:
        if not args.tapo_username or not args.tapo_password:
            raise RuntimeError(
                "When using --tapo-ip, provide both --tapo-username and --tapo-password."
            )

        source = build_tapo_rtsp_url(
            args.tapo_ip,
            args.tapo_username,
            args.tapo_password,
            args.tapo_profile,
        )
        display_source = f"rtsp://<user>:<password>@{args.tapo_ip}:554/{'stream1' if args.tapo_profile == 'main' else 'stream2'}"
        return source, display_source

    if not args.source:
        raise RuntimeError("Provide either --source or --tapo-ip for video mode.")

    source = parse_source(args.source)
    return source, str(args.source)


class CameraSelection:
    """Persist the selected camera and signal the video loop when it changes."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.changed = threading.Event()
        self.selected = "primary"
        try:
            with open(path, encoding="utf-8") as state_file:
                saved = json.load(state_file)
            if saved not in ("primary", "reolink"):
                raise ValueError("unrecognized camera selection")
            self.selected = saved
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            print(f"camera_selection_warning=could not read saved selection: {exc}")

    def request_switch(self) -> str:
        with self.lock:
            selected = "reolink" if self.selected == "primary" else "primary"
            directory = os.path.dirname(self.path)
            temporary_path = None
            try:
                os.makedirs(directory, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=directory, delete=False,
                ) as state_file:
                    temporary_path = state_file.name
                    json.dump(selected, state_file)
                os.replace(temporary_path, self.path)
            except OSError as exc:
                if temporary_path and os.path.exists(temporary_path):
                    os.unlink(temporary_path)
                print(f"camera_selection_warning=could not save selection: {exc}")
                return "Camera switch failed: could not save the selected camera."
            self.selected = selected
            self.changed.set()
            name = "Reolink" if selected == "reolink" else "Primary"
            print(f"camera_switch_requested={name}")
            return f"Switching to {name}; connecting to the stream."

    def take_selection(self) -> str:
        with self.lock:
            self.changed.clear()
            return self.selected


def camera_state_path() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return os.path.join(base, "CatDetector", "camera.json")


def read_capture_with_timeout(cap, timeout_s: float):
    """Read one frame without releasing a capture concurrently with its reader."""
    lock = threading.Lock()
    state = {"done": False, "abandoned": False, "result": None, "error": None}

    def read() -> None:
        try:
            result = cap.read()
            error = None
        except Exception as exc:
            result = None
            error = exc
        with lock:
            abandoned = state["abandoned"]
            state["done"] = True
            state["result"] = result
            state["error"] = error
        if abandoned:
            if error is not None:
                print(f"stream_read_warning=timed-out read eventually failed: {error}")
            cap.release()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout=timeout_s)
    with lock:
        if not state["done"]:
            state["abandoned"] = True
            return False, None, True
        error = state["error"]
        result = state["result"]
    if error is not None:
        raise error
    ok, frame = result
    return ok, frame, False


def draw_status_banner(frame, text: str, cat_detected: bool = False) -> None:
    """Draw status text in the left-middle with red text on pale-yellow background.

    When cat_detected is True, a smooth sine-wave pulse is applied to the
    background alpha and text brightness so the banner visually pulses.
    """
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 2.7
    thickness = 4
    margin_x = 12
    margin_y = 14
    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    text_width, text_height = text_size

    # Place banner at upper right
    x2 = frame.shape[1] - margin_x
    x1 = x2 - (text_width + 16)
    y1 = margin_y
    y2 = y1 + text_height + baseline + 10

    if cat_detected:
        # Smooth pulse (same sine-wave approach as the REC indicator)
        pulse_hz = 1.2
        phase = time.monotonic() * 2.0 * math.pi * pulse_hz
        pulse = 0.5 + 0.5 * (1.0 + math.sin(phase)) * 0.5  # 0.0 – 1.0
        bg_alpha = 0.45 + 0.55 * pulse  # fades between ~0.45 and 1.0
        # Background pulses from orange-red to bright red
        bg_r = int(0 + 0 * pulse)
        bg_g = int(40 * (1.0 - pulse))
        bg_b = int(200 + 55 * pulse)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (bg_r, bg_g, bg_b), thickness=-1)
        cv2.addWeighted(overlay, bg_alpha, frame, 1.0 - bg_alpha, 0.0, frame)
        # Text pulses from light-yellow to white
        text_intensity = int(200 + 55 * pulse)
        text_color = (text_intensity, text_intensity, 255)
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 240, 255), thickness=-1)
        text_color = (0, 0, 255)

    cv2.putText(
        frame,
        text,
        (x1 + 8, y2 - 8),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )

def draw_watermark_q(
    frame,
    live_audio_enabled: bool,
    telegram_enabled: bool = True,
    detection_enabled: bool = True,
    camera_name: str = "",
    *,
    default_live_audio_enabled: bool = True,
    default_telegram_enabled: bool = True,
    recording_enabled: bool = False,
):
    """Draw current window control hints at bottom left, underlining each command letter."""
    audio_state = "ON" if live_audio_enabled else "OFF"
    telegram_state = "ON" if telegram_enabled else "OFF"
    detection_state = "ON" if detection_enabled else "OFF"
    # Each label starts with its command letter.
    controls = [
        ("Quit", False),
        ("Options", False),
        (f"Recording is {'ON' if recording_enabled else 'OFF'}", recording_enabled),
        ("Snapshot", False),
        (f"Audio is {audio_state}", live_audio_enabled != default_live_audio_enabled),
        (f"Telegram is {telegram_state}", telegram_enabled != default_telegram_enabled),
        (f"Detection is {detection_state}", not detection_enabled),
    ]
    if camera_name:
        controls.append((f"Camera: {camera_name}", camera_name != "Primary"))
    title = "Controls: "
    separator = " | "
    watermark = title + separator.join(text for text, _ in controls)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.2
    thickness = 2
    margin_x = 14
    margin_y = 34
    version_text = f"Cat Detector {VERSION}"
    version_size, _ = cv2.getTextSize(
        version_text, font, 1.6, 3
    )
    max_text_width = max(
        1, frame.shape[1] - 2 * margin_x - version_size[0] - 24
    )
    text_size, baseline = cv2.getTextSize(watermark, font, scale, thickness)
    while text_size[0] > max_text_width:
        scale *= max_text_width / text_size[0]
        text_size, baseline = cv2.getTextSize(watermark, font, scale, thickness)
    text_width, text_height = text_size
    x = margin_x
    y = frame.shape[0] - margin_y
    cv2.rectangle(
        frame,
        (x - 6, y - text_height - baseline - 6),
        (x + text_width + 6, y + baseline + 6),
        (200, 240, 255),
        thickness=-1,
    )
    cv2.putText(
        frame,
        watermark,
        (x, y),
        font,
        scale,
        (0, 0, 200),
        thickness,
        lineType=cv2.LINE_AA,
    )
    prefix = title
    empty_width = cv2.getTextSize("", font, scale, thickness)[0][0]
    underline_y = y + max(3, round(baseline * 0.6))
    for text, highlighted in controls:
        offset = cv2.getTextSize(prefix, font, scale, thickness)[0][0] - empty_width
        color = (0, 0, 200)
        if highlighted:
            color = (0, 255, 255)
            width = cv2.getTextSize(text, font, scale, thickness)[0][0] - empty_width
            cv2.rectangle(
                frame,
                (x + offset, y - text_height - baseline - 6),
                (x + offset + width, y + baseline + 6),
                (25, 25, 25),
                thickness=-1,
            )
            cv2.putText(
                frame, text, (x + offset, y), font, scale,
                color, thickness, lineType=cv2.LINE_AA,
            )
        letter_width = cv2.getTextSize(text[0], font, scale, thickness)[0][0] - empty_width
        cv2.line(
            frame,
            (x + offset, underline_y),
            (x + offset + letter_width, underline_y),
            color,
            thickness,
        )
        prefix += text + separator


def draw_version_banner(frame) -> None:
    """Draw program version at bottom right, styled like the controls watermark."""
    text = f"Cat Detector {VERSION}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.6
    thickness = 3
    margin_x = 14
    margin_y = 34
    text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
    text_width, text_height = text_size
    x = frame.shape[1] - text_width - margin_x - 12
    y = frame.shape[0] - margin_y
    cv2.rectangle(
        frame,
        (x - 6, y - text_height - baseline - 6),
        (x + text_width + 6, y + baseline + 6),
        (200, 240, 255),
        thickness=-1,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        scale,
        (0, 0, 200),
        thickness,
        lineType=cv2.LINE_AA,
    )


def draw_recording_indicator(frame, is_recording: bool) -> None:
    """Draw 'REC' indicator at bottom left when recording is active."""
    if not is_recording:
        return

    rec_text = "REC"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 2.0
    thickness = 3
    margin_x = 14
    margin_y = 170
    text_size, baseline = cv2.getTextSize(rec_text, font, scale, thickness)
    text_width, text_height = text_size
    x = margin_x
    y = frame.shape[0] - margin_y

    # Smooth pulse (sine wave) avoids harsh frame-by-frame flicker.
    pulse_hz = 1.2
    phase = time.monotonic() * 2.0 * math.pi * pulse_hz
    pulse = 0.5 + 0.5 * (1.0 + math.sin(phase)) * 0.5
    alpha = 0.35 + 0.55 * pulse

    x1 = x - 8
    y1 = y - text_height - baseline - 8
    x2 = x + text_width + 8
    y2 = y + baseline + 8

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), thickness=-1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0, frame)

    text_intensity = int(180 + 75 * pulse)
    cv2.putText(
        frame,
        rec_text,
        (x, y),
        font,
        scale,
        (text_intensity, text_intensity, text_intensity),
        thickness,
        lineType=cv2.LINE_AA,
    )


def play_beep_beep_alert() -> None:
    """Play a short, non-intrusive two-tone chime."""
    if winsound is not None:
        winsound.Beep(880, 90)
        time.sleep(0.04)
        winsound.Beep(1175, 120)
    else:
        print("\a", end="", flush=True)


DEFAULT_COCO_SOUND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "coco.wav")


def _play_wav_mci(sound_file: str) -> bool:
    """Play a WAV synchronously through MCI (independent of winsound/PlaySound)."""
    winmm = ctypes.windll.winmm
    alias = f"cocoalert{threading.get_ident()}"
    buf = ctypes.create_unicode_buffer(256)
    path = sound_file.replace('"', "")
    try:
        if winmm.mciSendStringW(f'open "{path}" type waveaudio alias {alias}', buf, 255, 0) != 0:
            return False
        return winmm.mciSendStringW(f"play {alias} wait", buf, 255, 0) == 0
    finally:
        winmm.mciSendStringW(f"close {alias}", buf, 255, 0)


def play_alert(alert_sound: str = "beep", sound_file: str = DEFAULT_COCO_SOUND) -> None:
    """Play the configured alert; 'coco' plays a user-replaceable WAV file."""
    if alert_sound == "coco":
        sound_file = os.path.abspath(sound_file)
        if winsound is None:
            print("alert_sound_warning=WAV playback needs Windows; using beep", flush=True)
        elif not os.path.isfile(sound_file):
            print(f"alert_sound_warning=file not found: {sound_file}; using beep", flush=True)
        else:
            try:
                with wave.open(sound_file, "rb") as wf:
                    expected_s = wf.getnframes() / float(wf.getframerate() or 1)
            except Exception:
                expected_s = 0.0
            print(f"alert_sound=coco file={sound_file}", flush=True)
            started = time.monotonic()
            try:
                winsound.PlaySound(sound_file, winsound.SND_FILENAME)
                # PlaySound can return instantly without sound if the device is unavailable
                if time.monotonic() - started >= expected_s * 0.5:
                    return
                print("alert_sound_warning=PlaySound returned too early; trying MCI", flush=True)
            except RuntimeError as exc:
                print(f"alert_sound_warning=PlaySound failed ({exc}); trying MCI", flush=True)
            try:
                if _play_wav_mci(sound_file):
                    return
                print("alert_sound_warning=MCI playback failed; using beep", flush=True)
            except Exception as exc:
                print(f"alert_sound_warning=MCI playback error ({exc}); using beep", flush=True)
    play_beep_beep_alert()


# Windows SetThreadExecutionState flags
_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


def set_keep_awake(enabled: bool) -> None:
    """Prevent or restore system sleep and screen-off via SetThreadExecutionState."""
    try:
        kernel32 = ctypes.windll.kernel32
        if enabled:
            kernel32.SetThreadExecutionState(
                _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED
            )
        else:
            kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
    except Exception:
        pass


_CAT_ICON_BYTES: bytes | None = None

_CAT_ICON_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cat_icon.png")


def _build_cat_icon_png_bytes() -> bytes:
    """Draw a 64x64 happy cat face and return PNG bytes (fallback if cat_icon.png is missing)."""
    import numpy as np
    img = np.zeros((64, 64, 4), dtype=np.uint8)
    ORANGE  = (30, 140, 255, 255)   # BGRA warm orange fur
    PINK    = (160, 100, 240, 255)  # BGRA inner ear / nose
    DARK    = (25,  25,  25, 255)   # BGRA outlines / features
    WHISKER = (25,  25,  25, 180)   # BGRA semi-transparent whiskers
    # Left ear
    cv2.fillPoly(img, [np.array([[5, 24], [17, 4], [27, 22]], np.int32)], ORANGE)
    cv2.fillPoly(img, [np.array([[10, 22], [17, 10], [23, 21]], np.int32)], PINK)
    # Right ear
    cv2.fillPoly(img, [np.array([[59, 24], [47, 4], [37, 22]], np.int32)], ORANGE)
    cv2.fillPoly(img, [np.array([[54, 22], [47, 10], [41, 21]], np.int32)], PINK)
    # Face circle
    cv2.circle(img, (32, 37), 27, ORANGE, -1)
    # Happy squint eyes (arcs opening downward)
    cv2.ellipse(img, (22, 31), (7, 5), 0, 195, 345, DARK, 2)
    cv2.ellipse(img, (42, 31), (7, 5), 0, 195, 345, DARK, 2)
    # Nose
    cv2.fillPoly(img, [np.array([[32, 40], [29, 44], [35, 44]], np.int32)], PINK)
    # Smile
    cv2.ellipse(img, (32, 44), (5, 3), 0, 5, 175, DARK, 1)
    # Whiskers
    cv2.line(img, (3, 37),  (25, 40), WHISKER, 1)
    cv2.line(img, (3, 42),  (25, 42), WHISKER, 1)
    cv2.line(img, (61, 37), (39, 40), WHISKER, 1)
    cv2.line(img, (61, 42), (39, 42), WHISKER, 1)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def _get_cat_icon_bytes() -> bytes:
    global _CAT_ICON_BYTES
    if _CAT_ICON_BYTES is None:
        if os.path.isfile(_CAT_ICON_FILE):
            try:
                with open(_CAT_ICON_FILE, "rb") as f:
                    _CAT_ICON_BYTES = f.read()
            except OSError:
                _CAT_ICON_BYTES = _build_cat_icon_png_bytes()
        else:
            _CAT_ICON_BYTES = _build_cat_icon_png_bytes()
    return _CAT_ICON_BYTES


def _apply_tk_icon(root) -> None:
    """Set the happy cat icon on a tkinter Tk window."""
    try:
        import base64
        import tkinter as tk
        png_bytes = _get_cat_icon_bytes()
        if not png_bytes:
            return
        img = tk.PhotoImage(data=base64.b64encode(png_bytes))
        root.iconphoto(True, img)
        root._cat_icon_ref = img  # prevent garbage collection
    except Exception:
        pass


def _apply_cv2_window_icon(window_name: str) -> None:
    """Set the happy cat icon on the OpenCV window (Windows only)."""
    if os.name != "nt":
        return
    try:
        import struct
        import tempfile
        png_bytes = _get_cat_icon_bytes()
        if not png_bytes:
            return
        # Build a minimal ICO file embedding the PNG directly (Vista+)
        img_offset = 6 + 16  # header(6) + one dir entry(16)
        ico_data = (
            struct.pack('<HHH', 0, 1, 1)  # reserved, type=icon, count=1
            + struct.pack('<BBBBHHII', 64, 64, 0, 0, 1, 32, len(png_bytes), img_offset)
            + png_bytes
        )
        with tempfile.NamedTemporaryFile(suffix='.ico', delete=False) as f:
            tmp_ico = f.name
            f.write(ico_data)
        try:
            hwnd = ctypes.windll.user32.FindWindowW(None, window_name)
            if hwnd:
                LR_LOADFROMFILE = 0x0010
                hicon_big   = ctypes.windll.user32.LoadImageW(None, tmp_ico, 1, 64, 64, LR_LOADFROMFILE)
                hicon_small = ctypes.windll.user32.LoadImageW(None, tmp_ico, 1, 16, 16, LR_LOADFROMFILE)
                WM_SETICON = 0x0080
                ctypes.windll.user32.SendMessageW(hwnd, WM_SETICON, 1, hicon_big)
                ctypes.windll.user32.SendMessageW(hwnd, WM_SETICON, 0, hicon_small)
        finally:
            try:
                os.unlink(tmp_ico)
            except OSError:
                pass
    except Exception:
        pass


def fitted_size(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    """Return the largest aspect-preserving size that fits within the bounds."""
    scale = min(max_width / width, max_height / height)
    return (
        min(max_width, max(1, round(width * scale))),
        min(max_height, max(1, round(height * scale))),
    )


def fit_frame_to_screen(frame, max_width: int, max_height: int):
    """Fit the frame within the display area and pad it to the area's size."""
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0 or max_width <= 0 or max_height <= 0:
        return frame

    new_width, new_height = fitted_size(width, height, max_width, max_height)
    interpolation = cv2.INTER_AREA if new_width < width or new_height < height else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_width, new_height), interpolation=interpolation)
    left = (max_width - new_width) // 2
    top = (max_height - new_height) // 2
    return cv2.copyMakeBorder(
        resized, top, max_height - new_height - top,
        left, max_width - new_width - left, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def create_no_signal_frame():
    """Create a 16:9 television-static card for periods without a live frame."""
    import numpy as np

    height, width = 720, 1280
    noise = np.random.default_rng().integers(0, 256, (height, width), dtype=np.uint8)
    noise[::4] //= 2
    frame = cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR)

    message = "NO INCOMING STREAM"
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 2.2
    thickness = 6
    (text_width, text_height), baseline = cv2.getTextSize(message, font, scale, thickness)
    if text_width > width - 80:
        scale *= (width - 80) / text_width
        (text_width, text_height), baseline = cv2.getTextSize(message, font, scale, thickness)
    x = (width - text_width) // 2
    y = (height + text_height - baseline) // 2

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - 30, y - text_height - 24),
        (x + text_width + 30, y + baseline + 24),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, message, (x, y), font, scale, (0, 0, 0), thickness + 5, cv2.LINE_AA)
    cv2.putText(frame, message, (x, y), font, scale, (0, 0, 255), thickness, cv2.LINE_AA)
    return frame


def size_preview_window(window_name: str, frame_width: int, frame_height: int) -> None:
    """Size a Windows preview window within the desktop work area."""
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.FindWindowW.restype = wintypes.HWND
    hwnd = user32.FindWindowW(None, window_name)
    if not hwnd:
        raise RuntimeError(f"Could not find preview window: {window_name}")

    work_area = wintypes.RECT()
    window_rect = wintypes.RECT()
    client_rect = wintypes.RECT()
    if not user32.SystemParametersInfoW(48, 0, ctypes.byref(work_area), 0):
        raise ctypes.WinError()
    if not user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(window_rect)):
        raise ctypes.WinError()
    if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(client_rect)):
        raise ctypes.WinError()

    work_width = work_area.right - work_area.left
    work_height = work_area.bottom - work_area.top
    border_width = (window_rect.right - window_rect.left) - (client_rect.right - client_rect.left)
    border_height = (window_rect.bottom - window_rect.top) - (client_rect.bottom - client_rect.top)
    max_width = work_width - border_width
    max_height = work_height - border_height
    if min(frame_width, frame_height, max_width, max_height) <= 0:
        raise RuntimeError("Cannot size preview window with empty image or work area")

    width, height = fitted_size(frame_width, frame_height, max_width, max_height)
    cv2.resizeWindow(window_name, width, height)


def create_video_writer_with_fallback(
    output_path: str,
    fps: float,
    frame_size: tuple[int, int],
    codec_candidates: tuple[str, ...] = ("avc1", "H264", "X264", "mp4v"),
):
    """Create a VideoWriter by trying preferred codecs in order."""
    width, height = frame_size
    if width <= 0 or height <= 0:
        return None, None, None

    safe_fps = fps if fps and fps > 0 else 30.0

    attempts: list[tuple[int | None, str, str]] = []
    if os.name == "nt":
        msmf_backend = getattr(cv2, "CAP_MSMF", None)
        if msmf_backend is not None:
            for codec in codec_candidates:
                attempts.append((msmf_backend, "CAP_MSMF", codec))

    for codec in codec_candidates:
        attempts.append((None, "default", codec))

    seen_attempts: set[tuple[int | None, str]] = set()
    for api_pref, backend_name, codec in attempts:
        key = (api_pref, codec)
        if key in seen_attempts:
            continue
        seen_attempts.add(key)
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            if api_pref is None:
                writer = cv2.VideoWriter(output_path, fourcc, safe_fps, (width, height))
            else:
                writer = cv2.VideoWriter(output_path, api_pref, fourcc, safe_fps, (width, height))
            if writer.isOpened():
                return writer, codec, backend_name
            writer.release()
        except cv2.error:
            continue

    return None, None, None


def resolve_ffmpeg_executable() -> str | None:
    """Resolve an ffmpeg executable path without requiring PATH to be preconfigured."""
    env_ffmpeg = os.getenv("FFMPEG_PATH", "").strip()
    if env_ffmpeg and os.path.isfile(env_ffmpeg):
        return env_ffmpeg

    path_ffmpeg = shutil.which("ffmpeg")
    if path_ffmpeg:
        return path_ffmpeg

    local_candidates = (
        os.path.join(os.getcwd(), "ffmpeg.exe"),
        os.path.join(os.getcwd(), "ffmpeg", "bin", "ffmpeg.exe"),
    )
    for candidate in local_candidates:
        if os.path.isfile(candidate):
            return candidate

    if imageio_ffmpeg is not None:
        try:
            candidate = imageio_ffmpeg.get_ffmpeg_exe()
            if candidate and os.path.isfile(candidate):
                return candidate
        except Exception:
            pass

    return None


def resolve_ffplay_executable(ffmpeg_executable: str | None) -> str | None:
    """Resolve an ffplay executable path, preferring the same bundle as ffmpeg."""
    env_ffplay = os.getenv("FFPLAY_PATH", "").strip()
    if env_ffplay and os.path.isfile(env_ffplay):
        return env_ffplay

    path_ffplay = shutil.which("ffplay")
    if path_ffplay:
        return path_ffplay

    if ffmpeg_executable:
        ffmpeg_dir = os.path.dirname(ffmpeg_executable)
        sidecar_ffplay = os.path.join(ffmpeg_dir, "ffplay.exe")
        if os.path.isfile(sidecar_ffplay):
            return sidecar_ffplay

    local_candidates = (
        os.path.join(os.getcwd(), "ffplay.exe"),
        os.path.join(os.getcwd(), "ffmpeg", "bin", "ffplay.exe"),
    )
    for candidate in local_candidates:
        if os.path.isfile(candidate):
            return candidate

    return None


class FFmpegPipeAudioPlayer:
    """Play live source audio by piping ffmpeg PCM output to local speakers."""

    def __init__(self, source: str, ffmpeg_executable: str, gain_db: float, quiet: bool = False) -> None:
        self._quiet = quiet
        self.output_failed = False
        self.output_open = False
        self.output_error = ""
        self._source = source
        self._ffmpeg_executable = ffmpeg_executable
        self._gain_db = gain_db
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._recording_wave: wave.Wave_write | None = None
        self._recording_lock = threading.Lock()

    def start(self) -> None:
        cmd = [self._ffmpeg_executable, "-loglevel", "error"]
        if self._source.lower().startswith("rtsp://"):
            cmd.extend(["-rtsp_transport", "tcp"])
        cmd.extend(
            [
                "-i",
                self._source,
                "-vn",
                "-af",
                f"volume={self._gain_db}dB",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ]
        )
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._thread = threading.Thread(target=self._audio_pump, daemon=True)
        self._thread.start()

    def _audio_pump(self) -> None:
        if self._process is None or self._process.stdout is None:
            return
        try:
            with sd.RawOutputStream(samplerate=44100, channels=1, dtype="int16", blocksize=2048) as stream:
                self.output_open = True
                while not self._stop_event.is_set():
                    chunk = self._process.stdout.read(4096)
                    if not chunk:
                        break
                    with self._recording_lock:
                        if self._recording_wave is not None:
                            self._recording_wave.writeframes(chunk)
                    stream.write(chunk)
        except Exception as exc:
            # Typically no audio sink (e.g. RDP session disconnected); supervisor retries quietly.
            self.output_failed = True
            self.output_error = str(exc)
            if not self._quiet:
                print(f"live_audio_interrupted={exc}; restarting")
        finally:
            self.output_open = False

    def stop(self) -> None:
        self._stop_event.set()
        if self._process is not None and self._process.poll() is None:
            try:
                if self._process.stdin is not None:
                    self._process.stdin.write(b"q\n")
                    self._process.stdin.flush()
            except Exception:
                pass

            try:
                self._process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(timeout=2.0)

        if self._thread is not None:
            self._thread.join(timeout=1.0)

        self.stop_recording()

    def poll(self) -> int | None:
        """Expose subprocess-like poll() for shared live-audio supervision logic."""
        if self._process is None:
            return 0
        return_code = self._process.poll()
        if return_code is not None:
            return return_code
        if self._thread is not None and not self._thread.is_alive():
            return 1
        return None

    def start_recording(self, output_path: str) -> None:
        """Mirror the live PCM stream into a WAV sidecar for interactive recording."""
        with self._recording_lock:
            if self._recording_wave is not None:
                self._recording_wave.close()
            wave_file = wave.open(output_path, "wb")
            wave_file.setnchannels(1)
            wave_file.setsampwidth(2)
            wave_file.setframerate(44100)
            self._recording_wave = wave_file

    def stop_recording(self) -> None:
        """Stop mirroring live PCM stream into the WAV sidecar."""
        with self._recording_lock:
            if self._recording_wave is not None:
                self._recording_wave.close()
                self._recording_wave = None


def start_live_audio_playback(
    source: Union[int, str],
    ffmpeg_executable: str | None,
    ffplay_executable: str | None,
    gain_db: float,
    quiet: bool = False,
) -> subprocess.Popen | FFmpegPipeAudioPlayer | None:
    """Start live source-audio playback on PC speakers using ffplay."""
    if not isinstance(source, str):
        print(
            "live_audio_warning="
            "live source-audio playback requires URL/file source; numeric webcam index has no routed audio"
        )
        return None

    if ffplay_executable:
        def _spawn(cmd: list[str]) -> subprocess.Popen | None:
            try:
                return subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                return None

        low_latency_cmd = [ffplay_executable, "-nodisp", "-loglevel", "error", "-fflags", "nobuffer"]
        if source.lower().startswith("rtsp://"):
            low_latency_cmd.extend(["-rtsp_transport", "tcp"])
        low_latency_cmd.extend(["-i", source, "-vn", "-af", f"volume={gain_db}dB", "-volume", "100"])

        basic_cmd = [ffplay_executable, "-nodisp", "-loglevel", "error"]
        if source.lower().startswith("rtsp://"):
            basic_cmd.extend(["-rtsp_transport", "tcp"])
        basic_cmd.extend(["-i", source, "-vn", "-af", f"volume={gain_db}dB", "-volume", "100"])

        for cmd in (low_latency_cmd, basic_cmd):
            process = _spawn(cmd)
            if process is None:
                continue
            time.sleep(0.35)
            if process.poll() is None:
                return process

        if not quiet:
            print("live_audio_warning=ffplay exited immediately; trying ffmpeg pipe fallback")

    if ffmpeg_executable and sd is not None:
        try:
            pipe_player = FFmpegPipeAudioPlayer(source, ffmpeg_executable, gain_db, quiet=quiet)
            pipe_player.start()
            return pipe_player
        except Exception as exc:
            print(f"live_audio_warning=ffmpeg pipe fallback failed: {exc}")
            return None

    if sd is None:
        print("live_audio_warning=sounddevice not installed and ffplay unavailable; live audio disabled")
    else:
        print("live_audio_warning=ffmpeg/ffplay unavailable for live audio playback")
    return None


def stop_live_audio_playback(process: subprocess.Popen | FFmpegPipeAudioPlayer | None) -> None:
    """Stop ffplay audio playback gracefully."""
    if isinstance(process, FFmpegPipeAudioPlayer):
        process.stop()
        return

    if process is None:
        return
    if process.poll() is not None:
        return

    try:
        if process.stdin is not None:
            process.stdin.write(b"q\n")
            process.stdin.flush()
    except Exception:
        pass

    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2.0)


def start_source_audio_capture(
    source: Union[int, str],
    output_path: str,
    ffmpeg_executable: str | None,
) -> subprocess.Popen | None:
    """Start capturing audio from the same source stream using ffmpeg."""
    if not ffmpeg_executable:
        print(
            "interactive_recording_audio_warning="
            "ffmpeg not found (checked PATH, FFMPEG_PATH, local ffmpeg.exe, imageio-ffmpeg); source audio capture disabled"
        )
        return None

    if not isinstance(source, str):
        print(
            "interactive_recording_audio_warning="
            "source audio capture requires URL/file source; numeric webcam index does not expose audio here"
        )
        return None

    cmd = [ffmpeg_executable, "-y", "-loglevel", "error"]
    if source.lower().startswith("rtsp://"):
        cmd.extend(["-rtsp_transport", "tcp"])
    cmd.extend(
        [
            "-i",
            source,
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "1",
            output_path,
        ]
    )

    try:
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        print(f"interactive_recording_audio_warning=failed to start source audio capture: {exc}")
        return None


def stop_source_audio_capture(process: subprocess.Popen | None) -> None:
    """Stop an ffmpeg audio capture process gracefully."""
    if process is None:
        return
    if process.poll() is not None:
        return

    try:
        if process.stdin is not None:
            process.stdin.write(b"q\n")
            process.stdin.flush()
    except Exception:
        pass

    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2.0)


def mux_video_with_audio(
    video_path: str,
    audio_path: str,
    output_path: str,
    ffmpeg_executable: str | None,
    gain_db: float,
    audio_delay_seconds: float = 0.0,
) -> bool:
    """Mux a silent MP4 and captured source audio into a final MP4 using ffmpeg."""
    if not ffmpeg_executable:
        print("interactive_recording_audio_warning=ffmpeg unavailable; keeping separate sidecar audio file")
        return False

    cmd = [
        ffmpeg_executable,
        "-y",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-i",
        audio_path,
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-af",
        f"volume={gain_db}dB,adelay={round(audio_delay_seconds * 1000)}:all=1,apad",
        "-shortest",
        output_path,
    ]
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as exc:
        print(f"interactive_recording_audio_warning=ffmpeg execution failed: {exc}")
        return False

    if completed.returncode != 0:
        error_tail = (completed.stderr or "").strip().splitlines()[-1:] or ["unknown ffmpeg error"]
        print(f"interactive_recording_audio_warning=ffmpeg mux failed: {error_tail[0]}")
        return False

    print(f"interactive_recording_audio_gain_db={gain_db}")

    return True


class Recording:
    def __init__(
        self,
        source: Union[int, str],
        fps: float,
        ffmpeg_executable: str | None,
        record_audio: bool,
        audio_gain_db: float,
        live_audio: Callable[[], subprocess.Popen | FFmpegPipeAudioPlayer | None],
        automatic: bool = False,
    ) -> None:
        self.source = source
        self.fps = fps
        self.ffmpeg_executable = ffmpeg_executable
        self.record_audio = record_audio
        self.audio_gain_db = audio_gain_db
        self.live_audio = live_audio
        self.automatic = automatic
        self.writer = None
        self.path: str | None = None
        self.size: tuple[int, int] | None = None
        self.preferred_codec: str | None = None
        self.audio_process: subprocess.Popen | None = None
        self.audio_path: str | None = None
        self.audio_tap: FFmpegPipeAudioPlayer | None = None
        self.audio_delay_seconds = 0.0

    def fresh(self) -> "Recording":
        recording = Recording(
            self.source, self.fps, self.ffmpeg_executable, self.record_audio,
            self.audio_gain_db, self.live_audio, automatic=self.automatic,
        )
        recording.preferred_codec = self.preferred_codec
        return recording

    def start(self, frame) -> None:
        if self.writer is not None:
            print(f"interactive_recording_already_running={self.path}")
            return

        self.audio_delay_seconds = 0.0
        height, width = frame.shape[:2]
        recordings_dir = os.path.join(os.getcwd(), "recordings")
        os.makedirs(recordings_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = reserve_timestamped_path(
            recordings_dir, "recording_", timestamp, ".mp4",
            suffix="_auto" if self.automatic else "", related_extension=".wav",
        )
        audio_output_path = os.path.splitext(output_path)[0] + ".wav"
        codec_candidates = ("avc1", "H264", "X264", "mp4v")
        if self.preferred_codec:
            codec_candidates = (self.preferred_codec,)
        candidate, codec, _ = create_video_writer_with_fallback(
            output_path, self.fps, (width, height), codec_candidates=codec_candidates
        )
        if candidate is None and self.preferred_codec:
            candidate, codec, _ = create_video_writer_with_fallback(
                output_path, self.fps, (width, height)
            )
        if candidate is None:
            if os.path.exists(output_path):
                os.remove(output_path)
            print(f"interactive_recording_warning=failed to open writer for {output_path}")
            return

        self.writer = candidate
        self.preferred_codec = codec
        self.path = output_path
        self.size = (width, height)
        print(f"interactive_recording_started={output_path}")

        if self.record_audio:
            try:
                live_audio_process = self.live_audio()
                if (
                    not self.automatic
                    and isinstance(live_audio_process, FFmpegPipeAudioPlayer)
                    and live_audio_process.poll() is None
                ):
                    live_audio_process.start_recording(audio_output_path)
                    self.audio_tap = live_audio_process
                    self.audio_path = audio_output_path
                else:
                    self.audio_process = start_source_audio_capture(
                        self.source, audio_output_path, self.ffmpeg_executable
                    )
                    if self.audio_process is not None:
                        self.audio_path = audio_output_path
                if self.audio_path:
                    print(f"interactive_recording_audio_started={self.audio_path}")
            except Exception as exc:
                self.audio_process = None
                self.audio_path = None
                self.audio_tap = None
                print(f"interactive_recording_audio_warning=audio capture disabled: {exc}")

    def stop(self) -> None:
        if self.writer is None:
            return
        self.writer.release()

        if self.audio_tap is not None:
            try:
                self.audio_tap.stop_recording()
            except Exception as exc:
                print(f"interactive_recording_audio_warning=failed to stop live audio recording tap: {exc}")
        else:
            try:
                stop_source_audio_capture(self.audio_process)
            except Exception as exc:
                print(f"interactive_recording_audio_warning=failed to stop source audio capture: {exc}")

        if self.audio_process is not None:
            return_code = self.audio_process.poll()
            if return_code not in (None, 0):
                print(f"interactive_recording_audio_warning=audio capture process exited with code {return_code}")

        if self.audio_path and not os.path.isfile(self.audio_path):
            print(f"interactive_recording_audio_warning=audio sidecar was not created at {self.audio_path}")
        if self.path and self.audio_path and os.path.isfile(self.path) and os.path.isfile(self.audio_path):
            merged_path = f"{self.path}.mux.mp4"
            if mux_video_with_audio(
                self.path, self.audio_path, merged_path, self.ffmpeg_executable,
                self.audio_gain_db, self.audio_delay_seconds,
            ):
                try:
                    os.replace(merged_path, self.path)
                    os.remove(self.audio_path)
                    print(f"interactive_recording_muxed={self.path}")
                except OSError as exc:
                    print(f"interactive_recording_audio_warning=post-mux file operation failed: {exc}")
                    if os.path.isfile(merged_path):
                        os.remove(merged_path)

        print(f"interactive_recording_stopped={self.path}")
        self.writer = None
        self.path = None
        self.size = None
        self.audio_process = None
        self.audio_path = None
        self.audio_tap = None

    def write(self, frame) -> None:
        if self.writer is None:
            return
        current_size = (frame.shape[1], frame.shape[0])
        if self.size is not None and current_size != self.size:
            print(f"interactive_recording_warning=frame size changed from {self.size} to {current_size}; stopping recording")
            self.stop()
            return
        try:
            self.writer.write(frame)
        except cv2.error as exc:
            print(f"interactive_recording_warning={exc}")
            self.stop()

    def set_audio_preroll_frames(self, frame_count: int) -> None:
        self.audio_delay_seconds = frame_count / self.fps


class AutomaticRecording:
    def __init__(
        self, recording: Recording, tail_seconds: float, pre_roll_seconds: float = 5.0,
        preserve_timing: bool = False,
    ) -> None:
        self.recording = recording
        self.tail_seconds = tail_seconds
        self.pre_roll_seconds = pre_roll_seconds
        self.preserve_timing = preserve_timing
        self.last_frame = None
        self.next_frame_at = 0.0
        self.pre_roll_frames: deque[tuple[float, object]] = deque()
        self.lock = threading.Lock()
        self.timer: threading.Timer | None = None
        self.deadline = 0.0
        self.closed = False
        self.finalizers: set[threading.Event] = set()

    def _write_timed(self, frame, timestamp: float) -> int:
        if self.last_frame is None:
            self.recording.write(frame)
            self.last_frame = frame
            self.next_frame_at = timestamp + 1.0 / self.recording.fps
            return 1
        count = self._fill_until(timestamp, inclusive=True)
        self.last_frame = frame
        return count

    def _fill_until(self, timestamp: float, inclusive: bool = False) -> int:
        count = 0
        epsilon = 1e-8
        limit = timestamp + epsilon if inclusive else timestamp - epsilon
        while self.last_frame is not None and self.recording.writer is not None and self.next_frame_at <= limit:
            self.recording.write(self.last_frame)
            self.next_frame_at += 1.0 / self.recording.fps
            count += 1
        return count

    def _trim_pre_roll(self, now: float) -> None:
        cutoff = now - self.pre_roll_seconds
        while self.pre_roll_frames and self.pre_roll_frames[0][0] <= cutoff:
            self.pre_roll_frames.popleft()

    def detection(self, frame) -> None:
        with self.lock:
            if self.closed:
                return
            now = time.monotonic()
            self.deadline = now + self.tail_seconds
            starting = self.recording.writer is None
            if starting:
                self.last_frame = None
                self.recording.start(frame)
            if self.recording.writer is None:
                return
            buffered_count = 0
            if self.pre_roll_seconds > 0:
                self._trim_pre_roll(now)
                frame_shape = getattr(frame, "shape", None)
                buffered_shape = (
                    getattr(self.pre_roll_frames[-1][1], "shape", None)
                    if self.pre_roll_frames else None
                )
                if (
                    frame_shape is not None
                    and buffered_shape is not None
                    and frame_shape[:2] != buffered_shape[:2]
                ):
                    self.pre_roll_frames.clear()
                buffered_frames = list(self.pre_roll_frames)
                self.pre_roll_frames.clear()
                for buffered_at, buffered_frame in buffered_frames:
                    if self.preserve_timing:
                        buffered_count += self._write_timed(buffered_frame, buffered_at)
                    else:
                        self.recording.write(buffered_frame)
                        buffered_count += 1
                    if self.recording.writer is None:
                        return
            if self.preserve_timing:
                written = self._write_timed(frame, now)
                if buffered_count:
                    buffered_count += written
            else:
                self.recording.write(frame)
            if self.recording.writer is None:
                return
            if starting and self.pre_roll_seconds > 0:
                self.recording.set_audio_preroll_frames(buffered_count)
            if self.timer is None:
                self._schedule(max(0.0, self.deadline - time.monotonic()))

    def _schedule(self, delay: float) -> None:
        self.timer = threading.Timer(delay, self._expire)
        self.timer.daemon = True
        self.timer.start()

    def _expire(self) -> None:
        with self.lock:
            self.timer = None
            if self.closed:
                return
            remaining = self.deadline - time.monotonic()
            if remaining > 0:
                self._schedule(remaining)
                return
            if self.preserve_timing:
                self._fill_until(self.deadline)
            recording = self.recording
            self.recording = recording.fresh()
            self.last_frame = None
            finished = threading.Event()
            self.finalizers.add(finished)
        try:
            recording.stop()
        finally:
            with self.lock:
                self.finalizers.remove(finished)
                finished.set()

    def write(self, frame) -> None:
        with self.lock:
            if self.closed:
                return
            if self.recording.writer is not None:
                if self.preserve_timing:
                    self._write_timed(frame, time.monotonic())
                else:
                    self.recording.write(frame)
                return
            if self.pre_roll_seconds <= 0:
                self.pre_roll_frames.clear()
                return
            now = time.monotonic()
            if self.pre_roll_frames:
                frame_shape = getattr(frame, "shape", None)
                buffered_shape = getattr(self.pre_roll_frames[-1][1], "shape", None)
                if (
                    frame_shape is not None
                    and buffered_shape is not None
                    and frame_shape[:2] != buffered_shape[:2]
                ):
                    self.pre_roll_frames.clear()
            # Keep references to pipeline frames; they are not mutated after this point.
            self.pre_roll_frames.append((now, frame))
            self._trim_pre_roll(now)

    def is_recording(self) -> bool:
        with self.lock:
            return self.recording.writer is not None

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.pre_roll_frames.clear()
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            if self.preserve_timing and self.recording.writer is not None:
                self._fill_until(min(time.monotonic(), self.deadline))
            recording = self.recording
            finalizers = tuple(self.finalizers)
        try:
            recording.stop()
        finally:
            for finished in finalizers:
                finished.wait()


def get_snapshot_trigger_class_ids(
    names: Union[dict, list], include_person: bool = True, include_bird: bool = True,
    include_dog: bool = True, include_bear: bool = True, include_horse: bool = True,
    include_cow: bool = True, include_elephant: bool = True,
) -> Set[int]:
    """Resolve class ids that should trigger snapshots and Telegram sends."""
    trigger_names = {
        "cat",
        "sheep",
        "zebra",
    }
    if include_horse:
        trigger_names.add("horse")
    if include_cow:
        trigger_names.add("cow")
    if include_elephant:
        trigger_names.add("elephant")
    if include_bear:
        trigger_names.add("bear")
    if include_dog:
        trigger_names.add("dog")
    if include_person:
        trigger_names.add("person")
    if include_bird:
        trigger_names.add("bird")

    trigger_ids: Set[int] = set()

    if isinstance(names, dict):
        for class_id, class_name in names.items():
            if str(class_name).strip().lower() in trigger_names:
                trigger_ids.add(int(class_id))
    elif isinstance(names, Iterable):
        for class_id, class_name in enumerate(names):
            if str(class_name).strip().lower() in trigger_names:
                trigger_ids.add(class_id)

    return trigger_ids


def frame_has_any_class(result, class_ids: Set[int]) -> bool:
    """Return True when at least one detection belongs to provided class ids."""
    if result.boxes is None or len(result.boxes) == 0:
        return False

    for cls_id in result.boxes.cls.tolist():
        if int(cls_id) in class_ids:
            return True
    return False


def extract_plot_detections(result) -> list[tuple[tuple[int, int, int, int], int, float]]:
    """Extract boxes for display reuse between inference frames."""
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes = result.boxes.xyxy.tolist()
    classes = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()
    extracted: list[tuple[tuple[int, int, int, int], int, float]] = []

    for xyxy, cls_id, conf in zip(boxes, classes, confidences):
        x1, y1, x2, y2 = xyxy
        extracted.append(
            (
                (int(x1), int(y1), int(x2), int(y2)),
                int(cls_id),
                float(conf),
            )
        )

    return extracted


def draw_cached_detections(
    frame, detections: list[tuple[tuple[int, int, int, int], int, float]], names: Union[dict, list]
) -> None:
    """Draw cached detections on frames that skip inference to avoid flashing overlays."""
    for (x1, y1, x2, y2), cls_id, conf in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if isinstance(names, dict):
            class_name = str(names.get(cls_id, cls_id))
        elif isinstance(names, Iterable):
            class_name = str(names[cls_id]) if 0 <= cls_id < len(names) else str(cls_id)
        else:
            class_name = str(cls_id)

        label = f"{class_name} {conf:.2f}"
        text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        text_w, text_h = text_size
        box_top = max(0, y1 - text_h - baseline - 8)
        box_bottom = box_top + text_h + baseline + 6
        box_right = x1 + text_w + 10
        cv2.rectangle(frame, (x1, box_top), (box_right, box_bottom), (0, 255, 0), thickness=-1)
        cv2.putText(
            frame,
            label,
            (x1 + 5, box_bottom - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Compute IoU between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def smooth_plot_detections(
    previous: list[tuple[tuple[int, int, int, int], int, float]],
    current: list[tuple[tuple[int, int, int, int], int, float]],
    alpha: float,
    iou_threshold: float,
) -> list[tuple[tuple[int, int, int, int], int, float]]:
    """Smooth current detection boxes against previous ones to reduce visible jitter."""
    if not previous or not current:
        return current

    used_previous: set[int] = set()
    smoothed: list[tuple[tuple[int, int, int, int], int, float]] = []

    for curr_box, curr_cls, curr_conf in current:
        best_idx = -1
        best_iou = 0.0

        for idx, (prev_box, prev_cls, _prev_conf) in enumerate(previous):
            if idx in used_previous or prev_cls != curr_cls:
                continue
            iou = box_iou(curr_box, prev_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx >= 0 and best_iou >= iou_threshold:
            prev_box, _prev_cls, prev_conf = previous[best_idx]
            used_previous.add(best_idx)

            px1, py1, px2, py2 = prev_box
            cx1, cy1, cx2, cy2 = curr_box

            sx1 = int(round(px1 * (1.0 - alpha) + cx1 * alpha))
            sy1 = int(round(py1 * (1.0 - alpha) + cy1 * alpha))
            sx2 = int(round(px2 * (1.0 - alpha) + cx2 * alpha))
            sy2 = int(round(py2 * (1.0 - alpha) + cy2 * alpha))
            sconf = prev_conf * (1.0 - alpha) + curr_conf * alpha

            smoothed.append(((sx1, sy1, sx2, sy2), curr_cls, sconf))
        else:
            smoothed.append((curr_box, curr_cls, curr_conf))

    return smoothed


def prune_snapshots(snapshot_dir: str, max_files: int) -> None:
    """Delete the oldest snapshot files when the directory exceeds max_files."""
    if max_files <= 0:
        return
    try:
        entries = [
            os.path.join(snapshot_dir, f)
            for f in os.listdir(snapshot_dir)
            if os.path.isfile(os.path.join(snapshot_dir, f))
        ]
        if len(entries) <= max_files:
            return
        entries.sort(key=lambda p: os.path.getmtime(p))
        to_delete = entries[: len(entries) - max_files]
        for path in to_delete:
            try:
                os.remove(path)
            except OSError as exc:
                print(f"snapshot_prune_warning={exc}")
        print(f"snapshot_pruned={len(to_delete)}")
    except OSError as exc:
        print(f"snapshot_prune_warning={exc}")


def write_telegram_config(config_path: str, token: str, chat_id: str) -> None:
    """Write a telegram-send config file with token and chat id."""
    config_text = "\n".join(
        [
            "[telegram]",
            f"token = {token}",
            f"chat_id = {chat_id}",
            "",
        ]
    )
    with open(config_path, "w", encoding="utf-8") as f:
        f.write(config_text)


def read_telegram_config(config_path: str) -> tuple[str, str]:
    """Read Telegram credentials from telegram-send config format."""
    token = ""
    chat_id = ""
    try:
        with open(config_path, "r", encoding="utf-8") as config_file:
            for line in config_file:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or stripped.startswith(";"):
                    continue
                if "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                key = key.strip().lower()
                value = value.strip()
                if key == "token":
                    token = value
                elif key == "chat_id":
                    chat_id = value
    except FileNotFoundError:
        pass
    except OSError as exc:
        print(f"telegram_command_warning=could not read {config_path}: {exc}")
    return token, chat_id


def resolve_telegram_credentials(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve credentials from CLI/environment values or the config file."""
    config_token, config_chat_id = read_telegram_config(args.telegram_config)
    token = args.telegram_token or config_token
    chat_id = args.telegram_chat_id or config_chat_id
    return token, chat_id


def send_telegram_bot_message(token: str, chat_id: str, message: str) -> bool:
    """Send a confirmation through the Telegram Bot API."""
    url = f"https://api.telegram.org/bot{quote(token, safe='')}/sendMessage"
    data = urllib.parse.urlencode(
        {"chat_id": chat_id, "text": message}
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
            if not payload.get("ok"):
                print("telegram_command_warning=Telegram rejected the confirmation")
                return False
            return True
    except urllib.error.URLError as exc:
        print(f"telegram_command_warning=confirmation send failed: {exc}")
    except (TimeoutError, json.JSONDecodeError, OSError) as exc:
        print(f"telegram_command_warning=confirmation send failed: {exc}")
    return False


TELEGRAM_COMMAND_HELP_MESSAGE = (
    "Command helper (case-insensitive):\n\n"
    "h - Show this helper (/h also works).\n"
    "d - Toggle detection on/off; the preview stays visible.\n"
    "a - Toggle live audio on/off (/a also works).\n"
    "q - Report detection, live audio, Telegram alerts, and camera status (/q also works).\n"
    "c - Switch cameras when a second source is configured (/c also works).\n"
    "t - Toggle Telegram alerts on/off (/t and /telegram also work).\n"
    "p - Send the latest camera frame as a photo (/p also works)."
)


def format_detector_status(detection_enabled: bool, telegram_alerts_enabled: bool) -> str:
    detection_state = "on" if detection_enabled else "off"
    alerts_state = "on" if telegram_alerts_enabled else "off"
    return f"Detection is {detection_state}; Telegram alerts are {alerts_state}."


def telegram_command_listener(
    args: argparse.Namespace,
    stop_event: threading.Event,
    toggle_telegram: Callable[[], bool],
    request_snapshot: Callable[[], None],
    toggle_detection: Callable[[], bool] | None = None,
    get_detector_status: Callable[[], str] | None = None,
    switch_camera: Callable[[], str] | None = None,
    toggle_audio: Callable[[], bool] | None = None,
) -> None:
    """Poll Telegram for authorized alert, detection, and snapshot commands."""
    token, chat_id = resolve_telegram_credentials(args)
    if not token:
        print("telegram_command_warning=Telegram bot token is not configured")
        return
    if not chat_id:
        print("telegram_command_warning=Telegram chat id is not configured")
        return

    args.telegram_token = token
    args.telegram_chat_id = chat_id
    offset = 0
    first_poll = True
    poll_failed = False
    connection_failures = 0
    get_updates_url = f"https://api.telegram.org/bot{quote(token, safe='')}/getUpdates"

    print("telegram_command_listener=True")
    while not stop_event.is_set():
        # A short poll after a dropped connection confirms recovery without waiting for a long poll.
        poll_timeout = 0 if first_poll or connection_failures else 20
        data = urllib.parse.urlencode(
            {"offset": offset, "timeout": poll_timeout, "allowed_updates": '["message"]'}
        ).encode("utf-8")
        request = urllib.request.Request(
            get_updates_url,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            connection_failures += 1
            # An isolated connection reset is routine for long polling; report only repeated failures.
            retry_delay = 1 if connection_failures == 1 else 5
            if connection_failures > 1 and not stop_event.is_set():
                print(f"telegram_command_warning=poll failed: {exc}; retrying in {retry_delay}s")
                poll_failed = True
            stop_event.wait(retry_delay)
            continue

        connection_failures = 0
        if not payload.get("ok"):
            print(f"telegram_command_warning=poll rejected: {payload.get('description', 'unknown error')}; retrying in 5s")
            poll_failed = True
            stop_event.wait(5)
            continue

        if poll_failed:
            print("telegram_command_poll_recovered=True")
            poll_failed = False

        for update in payload.get("result", []):
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                offset = max(offset, update_id + 1)

        if first_poll:
            if not payload.get("result"):
                first_poll = False
            continue

        for update in payload.get("result", []):
            message = update.get("message") or {}
            message_chat = message.get("chat") or {}
            incoming_chat_id = str(message_chat.get("id", ""))
            if incoming_chat_id != str(chat_id):
                continue

            text = str(message.get("text", "")).strip()
            command = text.split(maxsplit=1)[0].lower() if text else ""
            command = command.split("@", 1)[0]
            if command in ("h", "/h"):
                send_telegram_bot_message(token, chat_id, TELEGRAM_COMMAND_HELP_MESSAGE)
                print("telegram_command_received=h")
                continue
            if command in ("p", "/p"):
                request_snapshot()
                continue
            if command in ("d", "/d"):
                if toggle_detection is None:
                    continue
                enabled = toggle_detection()
                state = "on" if enabled else "off"
                print(f"telegram_command_received=d; detection_enabled={state}")
                send_telegram_bot_message(token, chat_id, f"Detection is {state}.")
                continue
            if command in ("a", "/a"):
                if toggle_audio is None:
                    send_telegram_bot_message(token, chat_id, "Live audio control is unavailable.")
                    continue
                enabled = toggle_audio()
                state = "on" if enabled else "off"
                print(f"telegram_command_received=a; live_audio_enabled={state}")
                send_telegram_bot_message(token, chat_id, f"Live audio is {state}.")
                continue
            if command in ("q", "/q"):
                status = (
                    get_detector_status()
                    if get_detector_status is not None
                    else "Detector status is unavailable."
                )
                print("telegram_command_received=q")
                send_telegram_bot_message(token, chat_id, status)
                continue
            if command in ("c", "/c"):
                response = (
                    switch_camera() if switch_camera is not None
                    else "Camera switching is unavailable; configure a second source."
                )
                print("telegram_command_received=c")
                send_telegram_bot_message(token, chat_id, response)
                continue
            if command not in ("t", "/t", "/telegram"):
                if text:
                    send_telegram_bot_message(token, chat_id, TELEGRAM_COMMAND_HELP_MESSAGE)
                continue

            enabled = toggle_telegram()
            state = "on" if enabled else "off"
            print(f"telegram_command_received=t; telegram_send_enabled={state}")
            send_telegram_bot_message(token, chat_id, f"Telegram alerts are {state}.")


# telegram-send defaults to ~5s, too short for photo uploads on slow links.
TELEGRAM_SEND_TIMEOUT_SECONDS = "40"


def send_telegram_message(args: argparse.Namespace, message: str) -> None:
    """Send a text message to the configured Telegram chat when enabled."""
    if not args.telegram_send:
        return

    command = ["telegram-send", "--timeout", TELEGRAM_SEND_TIMEOUT_SECONDS]
    if args.telegram_config:
        command.extend(["--config", args.telegram_config])
    command.append(message)

    for attempt in range(1, 4):
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
            if attempt > 1:
                print("telegram_send_retry_succeeded=True")
            return
        except FileNotFoundError:
            print("telegram_send_error=telegram-send command not found")
            return
        except OSError as exc:
            print(f"telegram_send_error=could not run telegram-send: {exc}")
            return
        except subprocess.TimeoutExpired:
            print("telegram_send_error=telegram-send timed out after 60s; delivery unknown")
            return
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            stdout = (exc.stdout or "").strip()
            details = stderr or stdout or f"exit code {exc.returncode} with no output"
            connection_error = "telegram.error.NetworkError: httpx.ConnectError" in stderr
            if connection_error and attempt < 3:
                delay = 2 ** (attempt - 1)
                print(f"telegram_send_warning={stderr.splitlines()[-1]}; retry {attempt}/2 in {delay}s")
                time.sleep(delay)
                continue
            print(f"telegram_send_error={details}")
            return


def next_hour_boundary(now: datetime) -> datetime:
    """Return the next local clock-hour boundary after now."""
    return now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)


def notify_telegram(args: argparse.Namespace, message: str) -> None:
    """Send stream alerts in the background so Telegram delays do not block reconnects."""
    if args.telegram_send:
        threading.Thread(
            target=send_telegram_message, args=(args, message), daemon=True
        ).start()


def send_snapshot_via_telegram(
    args: argparse.Namespace,
    snapshot_path: str,
    trigger_detected: bool,
    detected_names: list[str] | None = None,
    caption: str | None = None,
) -> None:
    """Send a snapshot image with telegram-send when enabled."""
    if not args.telegram_send:
        return

    command = ["telegram-send", "--timeout", TELEGRAM_SEND_TIMEOUT_SECONDS]
    if args.telegram_config:
        command.extend(["--config", args.telegram_config])

    if caption is None:
        if trigger_detected and detected_names:
            names_str = " ".join(f"{name.capitalize()}!" for name in detected_names)
            caption = f"{names_str} {time.strftime('%Y-%m-%d %H:%M:%S')}"
        elif trigger_detected:
            caption = f"Detection! {time.strftime('%Y-%m-%d %H:%M:%S')}"
        else:
            caption = f"Stream snapshot at {time.strftime('%Y-%m-%d %H:%M:%S')}"
    command.extend(["-i", snapshot_path, "--caption", caption])

    for attempt in range(1, 4):
        try:
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
            if attempt > 1:
                print(f"telegram_send_retry_succeeded=True; snapshot={snapshot_path}")
            return
        except FileNotFoundError:
            print(f"telegram_send_error=telegram-send command not found; snapshot={snapshot_path}")
            return
        except OSError as exc:
            print(f"telegram_send_error=could not run telegram-send: {exc}; snapshot={snapshot_path}")
            return
        except subprocess.TimeoutExpired:
            print(f"telegram_send_error=telegram-send timed out after 60s; delivery unknown; snapshot={snapshot_path}")
            return
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            stdout = (exc.stdout or "").strip()
            details = stderr or stdout or f"exit code {exc.returncode} with no output"
            if not stderr and "connection timed out" in stdout.lower():
                details = f"{details}; delivery unknown"
            connection_error = "telegram.error.NetworkError: httpx.ConnectError" in stderr
            if connection_error:
                details = stderr.splitlines()[-1]
                if attempt < 3:
                    delay = 2 ** (attempt - 1)
                    print(f"telegram_send_warning={details}; retry {attempt}/2 in {delay}s; snapshot={snapshot_path}")
                    time.sleep(delay)
                    continue
            print(f"telegram_send_error={details}; snapshot={snapshot_path}")
            return


def send_frame_via_telegram(args: argparse.Namespace, frame, caption: str) -> None:
    """Write a temporary image and send it as a captioned Telegram photo."""
    if not args.telegram_send:
        return

    snapshot_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            prefix="cat_detector_", suffix=".jpg", delete=False
        ) as snapshot_file:
            snapshot_path = snapshot_file.name
        if not cv2.imwrite(snapshot_path, frame):
            raise RuntimeError("OpenCV did not save the temporary stream snapshot")
        send_snapshot_via_telegram(args, snapshot_path, False, caption=caption)
    except (OSError, RuntimeError, cv2.error) as exc:
        print(f"telegram_send_error=could not send stream snapshot: {exc}")
    finally:
        if snapshot_path:
            try:
                os.remove(snapshot_path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                print(f"telegram_send_warning=could not remove temporary snapshot: {exc}")


def notify_telegram_snapshot(args: argparse.Namespace, frame, caption: str) -> None:
    """Send a snapshot asynchronously so Telegram delivery does not block video."""
    if args.telegram_send:
        threading.Thread(
            target=send_frame_via_telegram,
            args=(args, frame.copy(), caption),
            daemon=True,
        ).start()


def send_requested_telegram_snapshot(args: argparse.Namespace, frame) -> None:
    """Send an on-demand frame even when automatic alerts are disabled."""
    if frame is None:
        send_telegram_bot_message(
            args.telegram_token, args.telegram_chat_id,
            "Snapshot unavailable: no camera frame is available.",
        )
        return
    snapshot_args = argparse.Namespace(**vars(args))
    snapshot_args.telegram_send = True
    notify_telegram_snapshot(
        snapshot_args, frame, f"Requested stream snapshot at {time.strftime('%Y-%m-%d %H:%M:%S')}."
    )


def maybe_send_hourly_keepalive(
    args: argparse.Namespace,
    frame,
    next_send_at: datetime | None,
    detection_enabled: bool = True,
    telegram_alerts_enabled: bool | None = None,
) -> datetime | None:
    alerts_enabled = (
        args.telegram_send
        if telegram_alerts_enabled is None
        else telegram_alerts_enabled
    )
    if next_send_at is None or not alerts_enabled or not args.telegram_keepalive:
        return next_send_at

    now = datetime.now()
    if now < next_send_at:
        return next_send_at

    caption = (
        f"Hourly stream keepalive at {now.strftime('%Y-%m-%d %H:%M:%S')}.\n"
        f"{format_detector_status(detection_enabled, alerts_enabled)}"
    )
    notify_telegram_snapshot(args, frame, caption)
    return next_hour_boundary(now)


def get_class_ids_by_name(names: Union[dict, list], name: str) -> Set[int]:
    """Resolve all class ids matching a name in the loaded model."""
    class_ids: Set[int] = set()

    if isinstance(names, dict):
        for class_id, class_name in names.items():
            if str(class_name).strip().lower() == name:
                class_ids.add(int(class_id))
    elif isinstance(names, Iterable):
        for class_id, class_name in enumerate(names):
            if str(class_name).strip().lower() == name:
                class_ids.add(class_id)

    return class_ids


def get_cat_class_ids(names: Union[dict, list]) -> Set[int]:
    """Resolve all class ids named exactly 'cat' in the loaded model."""
    return get_class_ids_by_name(names, "cat")


def filter_person_detections(result, person_ids: Set[int], min_conf: float | None) -> None:
    """Remove low-confidence person boxes before display and alert processing."""
    if min_conf is None or not person_ids or result.boxes is None:
        return

    boxes = result.boxes
    ids = iter(person_ids)
    non_person = boxes.cls != next(ids)
    for class_id in ids:
        non_person &= boxes.cls != class_id
    result.boxes = boxes[non_person | (boxes.conf >= min_conf)]


def frame_has_cat(result, cat_ids: Set[int]) -> tuple[bool, float]:
    """Check if a result contains at least one cat and return top cat confidence."""
    if result.boxes is None or len(result.boxes) == 0:
        return False, 0.0

    top_conf = 0.0
    found = False

    class_ids = result.boxes.cls.tolist()
    confidences = result.boxes.conf.tolist()

    for cls_id, conf in zip(class_ids, confidences):
        if int(cls_id) in cat_ids:
            found = True
            top_conf = max(top_conf, float(conf))

    return found, top_conf


def detect_image(args: argparse.Namespace) -> None:
    model = YOLO(args.model)
    cat_ids = get_cat_class_ids(model.names)

    if not cat_ids:
        raise RuntimeError(
            "The loaded model has no class named 'cat'. Use weights that include a cat class."
        )

    result = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=resolve_predict_device_arg(args.device),
        classes=sorted(cat_ids),
        verbose=False,
    )[0]
    print_inference_runtime_info(args, model)
    found, top_conf = frame_has_cat(result, cat_ids)

    print(f"cat_found={found}")
    print(f"top_cat_confidence={top_conf:.4f}")

    if args.save:
        annotated = result.plot()
        cv2.imwrite(args.save, annotated)
        print(f"saved_annotated_image={args.save}")


def detect_video(args: argparse.Namespace) -> None:
    model = YOLO(args.model)
    cat_ids = get_cat_class_ids(model.names)
    person_ids = get_class_ids_by_name(model.names, "person")
    trigger_ids = get_snapshot_trigger_class_ids(
        model.names,
        include_person=args.alert_person,
        include_bird=args.alert_bird,
        include_dog=args.alert_dog,
        include_bear=args.alert_bear,
        include_horse=args.alert_horse,
        include_cow=args.alert_cow,
        include_elephant=args.alert_elephant,
    )

    if not cat_ids:
        raise RuntimeError(
            "The loaded model has no class named 'cat'. Use weights that include a cat class."
        )
    if not trigger_ids:
        raise RuntimeError(
            "The loaded model has no supported snapshot trigger classes. Use compatible weights."
        )

    primary_source, primary_display_source = resolve_video_source(args)
    camera_selection = CameraSelection(camera_state_path()) if args.alternate_source else None
    selected_camera = camera_selection.selected if camera_selection else "primary"

    def camera_source(selection: str) -> tuple[Union[int, str], str]:
        if selection == "reolink":
            return parse_source(args.alternate_source), args.alternate_source
        return primary_source, primary_display_source

    def describe_source(value: Union[int, str], display: str) -> tuple[bool, str]:
        is_network = isinstance(value, str) and value.lower().startswith(
            ("rtsp://", "http://", "https://")
        )
        if is_network:
            parsed = urlsplit(value)
            return True, f"{parsed.netloc.rsplit('@', 1)[-1]}{parsed.path}"
        return False, display

    source, display_source = camera_source(selected_camera)
    is_network_stream, stream_name = describe_source(source, display_source)
    if camera_selection:
        print(f"camera_selected={'Reolink' if selected_camera == 'reolink' else 'Primary'}")

    def _open_capture():
        """Create a VideoCapture with RTSP-over-TCP when the source is an RTSP URL."""
        if isinstance(source, str) and source.lower().startswith("rtsp://"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|stimeout;10000000|timeout;10000000"
            )
            _cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            _cap = cv2.VideoCapture(source)
        if args.capture_buffer_size > 0:
            _cap.set(cv2.CAP_PROP_BUFFERSIZE, float(args.capture_buffer_size))
        return _cap

    if args.keep_awake:
        set_keep_awake(True)
        print("keep_awake=enabled")

    cap = _open_capture()
    initial_capture_open = cap.isOpened()
    if not initial_capture_open and not is_network_stream:
        raise RuntimeError(f"Could not open video source: {display_source}")
    startup_connection_failed = is_network_stream and not initial_capture_open
    if startup_connection_failed:
        print(f"stream_connect_warning=unable to connect to {stream_name}; retrying")

    max_consecutive_read_failures = 15
    max_reconnect_attempts = 20
    read_retry_sleep_s = 0.05
    reconnect_base_sleep_s = 2.0
    reconnect_max_sleep_s = 15.0
    read_timeout_s = 15.0

    writer = None
    writer_codec: str | None = None
    writer_init_failed = False
    output_fps = cap.get(cv2.CAP_PROP_FPS)
    if output_fps <= 0:
        output_fps = 30.0
    if args.output:
        print("video_writer_info=will initialize output writer on first processed frame")

    interactive_recording_fps = cap.get(cv2.CAP_PROP_FPS)
    if interactive_recording_fps <= 0:
        interactive_recording_fps = 30.0
    ffmpeg_executable = resolve_ffmpeg_executable()
    ffplay_executable = resolve_ffplay_executable(ffmpeg_executable)
    live_audio_enabled = args.play_audio
    default_live_audio_enabled = args.play_audio
    default_telegram_enabled = args.telegram_send
    live_audio_process: subprocess.Popen | FFmpegPipeAudioPlayer | None = None
    live_audio_last_retry_ts = 0.0
    live_audio_quiet_retry = False
    live_audio_outage_logged = False
    live_audio_lock = threading.Lock()
    live_audio_changed = threading.Event()

    def enable_live_audio(log_state_change: bool = True, quiet: bool = False) -> None:
        nonlocal live_audio_process, live_audio_last_retry_ts
        if live_audio_process is not None and live_audio_process.poll() is None:
            return
        if live_audio_process is not None:
            stop_live_audio_playback(live_audio_process)
            live_audio_process = None
        live_audio_last_retry_ts = time.monotonic()
        live_audio_process = start_live_audio_playback(
            source,
            ffmpeg_executable,
            ffplay_executable,
            args.play_audio_gain_db,
            quiet=quiet,
        )
        if (
            not quiet
            and live_audio_process is not None
            and live_audio_process.poll() is None
            and log_state_change
        ):
            print("live_audio_started=True")

    def disable_live_audio() -> None:
        nonlocal live_audio_process, live_audio_quiet_retry, live_audio_outage_logged
        stop_live_audio_playback(live_audio_process)
        if live_audio_process is not None:
            print("live_audio_started=False")
        live_audio_process = None
        live_audio_quiet_retry = False
        live_audio_outage_logged = False

    def toggle_live_audio() -> bool:
        nonlocal live_audio_enabled
        with live_audio_lock:
            live_audio_enabled = not live_audio_enabled
            live_audio_changed.set()
            return live_audio_enabled

    def apply_live_audio_change() -> None:
        nonlocal live_audio_quiet_retry
        with live_audio_lock:
            if not live_audio_changed.is_set():
                return
            enabled = live_audio_enabled
            live_audio_changed.clear()
        live_audio_quiet_retry = False
        if enabled:
            enable_live_audio(log_state_change=True)
        else:
            disable_live_audio()

    runtime_state_lock = threading.Lock()
    inference_lock = threading.Lock()

    def toggle_telegram() -> bool:
        with runtime_state_lock:
            args.telegram_send = not args.telegram_send
            enabled = args.telegram_send
        state = "on" if enabled else "off"
        if enabled:
            if args.telegram_token and args.telegram_chat_id:
                write_telegram_config(
                    args.telegram_config,
                    args.telegram_token,
                    args.telegram_chat_id,
                )
            elif args.telegram_token and not args.telegram_chat_id and not os.path.isfile(args.telegram_config):
                print(
                    "telegram_send_warning=TELEGRAM_CHAT_ID is missing and telegram config file was not found"
                )
        print(f"telegram_send_enabled={state}")
        return enabled

    detection_enabled = threading.Event()
    detection_enabled.set()

    def toggle_detection() -> bool:
        with runtime_state_lock:
            if detection_enabled.is_set():
                detection_enabled.clear()
            else:
                detection_enabled.set()
            enabled = detection_enabled.is_set()
            if not enabled:
                with inference_lock:
                    pass
        print(f"detection_enabled={'on' if enabled else 'off'}")
        return enabled

    def get_detector_states() -> tuple[bool, bool]:
        with runtime_state_lock:
            return detection_enabled.is_set(), args.telegram_send

    def get_detector_status() -> str:
        detection, alerts = get_detector_states()
        with live_audio_lock:
            audio = live_audio_enabled
        lines = [
            f"\u2022 Detection: {'ON' if detection else 'OFF'}",
            f"\u2022 Live Audio: {'ON' if audio else 'OFF'}",
            f"\u2022 Telegram Alerts: {'ON' if alerts else 'OFF'}",
        ]
        if camera_selection:
            name = "Reolink" if selected_camera == "reolink" else "Primary"
            if camera_selection.changed.is_set():
                name += " (switch pending)"
            lines.append(f"\u2022 Camera: {name}")
        return "\n".join(lines)

    def ensure_live_audio_running() -> None:
        nonlocal live_audio_last_retry_ts, live_audio_quiet_retry, live_audio_outage_logged
        if not live_audio_enabled:
            return
        if live_audio_process is not None and live_audio_process.poll() is None:
            if (
                live_audio_quiet_retry
                and isinstance(live_audio_process, FFmpegPipeAudioPlayer)
                and live_audio_process.output_open
            ):
                live_audio_quiet_retry = False
                live_audio_outage_logged = False
                print("live_audio_started=True")
            return
        output_failed = (
            isinstance(live_audio_process, FFmpegPipeAudioPlayer) and live_audio_process.output_failed
        )
        now = time.monotonic()
        retry_delay = 2.0 if output_failed and not live_audio_quiet_retry else 30.0
        if now - live_audio_last_retry_ts < retry_delay:
            return
        # A brief device loss is restarted at once; warn only if the restart also fails
        # (e.g. disconnected RDP), then keep retrying silently.
        if output_failed:
            if live_audio_quiet_retry and not live_audio_outage_logged:
                print(
                    "live_audio_warning=audio output unavailable: "
                    f"{live_audio_process.output_error}; retrying every 30s"
                )
                live_audio_outage_logged = True
            live_audio_quiet_retry = True
        enable_live_audio(log_state_change=True, quiet=live_audio_quiet_retry)

    if live_audio_enabled:
        enable_live_audio(log_state_change=True)

    manual_recording = Recording(
        source, interactive_recording_fps, ffmpeg_executable, args.record_audio,
        args.record_audio_gain_db, lambda: live_audio_process,
    )
    auto_recording = AutomaticRecording(
        Recording(
            source, interactive_recording_fps, ffmpeg_executable, args.record_audio,
            args.record_audio_gain_db, lambda: live_audio_process, automatic=True,
        ),
        args.auto_record_seconds,
        args.auto_record_pre_roll_seconds if args.auto_record else 0.0,
        preserve_timing=is_network_stream or isinstance(source, int),
    )

    def save_manual_snapshot(frame_to_snapshot) -> None:
        snapshots_manual_dir = os.path.join(os.getcwd(), "snapshots_manual")
        os.makedirs(snapshots_manual_dir, exist_ok=True)
        snapshot_path = reserve_timestamped_path(
            snapshots_manual_dir, "snapshot_", time.strftime("%Y%m%d_%H%M%S"), ".jpg"
        )
        try:
            if not cv2.imwrite(snapshot_path, frame_to_snapshot):
                raise RuntimeError(f"failed to write {snapshot_path}")
            print(f"manual_snapshot_saved={snapshot_path}")
            
            def show_snapshot_popup(path=snapshot_path):
                try:
                    import tkinter as tk
                    root = tk.Tk()
                    _apply_tk_icon(root)
                    root.title("Snapshot Saved")
                    root.attributes("-topmost", True)
                    root.geometry("520x90")
                    tk.Label(root, text="Snapshot saved!", font=("Arial", 14, "bold"), fg="green").pack(pady=(10, 2))
                    tk.Label(root, text=path, font=("Arial", 9), fg="#333333", wraplength=500).pack(pady=(0, 8))
                    root.after(2000, lambda: root.destroy())
                    root.mainloop()
                except Exception:
                    pass

            threading.Thread(target=show_snapshot_popup, daemon=True).start()
        except (cv2.error, RuntimeError) as exc:
            os.remove(snapshot_path)
            print(f"manual_snapshot_warning={exc}")

    window_name = "Cat Detector"
    preview_aspect = None

    def prepare_display_frame(frame):
        nonlocal preview_aspect
        if not args.fit_display:
            return frame
        frame_height, frame_width = frame.shape[:2]
        divisor = math.gcd(frame_width, frame_height)
        if os.name == "nt" and divisor:
            aspect = (frame_width // divisor, frame_height // divisor)
            if aspect != preview_aspect:
                size_preview_window(window_name, frame_width, frame_height)
                preview_aspect = aspect
        _, _, width, height = cv2.getWindowImageRect(window_name)
        return fit_frame_to_screen(frame, width, height)

    def reset_preview_size() -> None:
        nonlocal preview_aspect
        if args.fit_display:
            preview_aspect = None

    no_signal_frame = create_no_signal_frame() if args.display else None
    no_signal_visible = False

    def show_no_signal() -> None:
        nonlocal no_signal_visible
        if not args.display or no_signal_visible or no_signal_frame is None:
            return
        try:
            reset_preview_size()
            display_frame = prepare_display_frame(no_signal_frame)
            cv2.imshow(window_name, display_frame)
            cv2.waitKey(1)
        except cv2.error as exc:
            print(f"display_warning={exc}")
            return
        no_signal_visible = True

    if args.display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.waitKey(1)  # pump message queue so the window is registered with the OS
        _apply_cv2_window_icon(window_name)
        if os.name != "nt" or not args.fit_display:
            try:
                if os.name == "nt":
                    import ctypes as _ct
                    hwnd = _ct.windll.user32.FindWindowW(None, window_name)
                    if hwnd:
                        SW_MAXIMIZE = 3
                        _ct.windll.user32.ShowWindow(hwnd, SW_MAXIMIZE)
                else:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            except Exception:
                pass
        telegram_state = "on" if args.telegram_send else "off"
        detection_state = "on" if detection_enabled.is_set() else "off"
        print(
            f"window_controls=q quit | o options | r toggle recording | s save snapshot "
            f"| a toggle live audio | t Telegram is {telegram_state} "
            f"| d Detection is {detection_state}"
            + (" | c switch camera" if camera_selection else "")
        )

    show_no_signal()

    if args.snapshot_dir:
        os.makedirs(args.snapshot_dir, exist_ok=True)

    telegram_token, telegram_chat_id = resolve_telegram_credentials(args)
    if telegram_token and telegram_chat_id:
        args.telegram_token = telegram_token
        args.telegram_chat_id = telegram_chat_id
        write_telegram_config(args.telegram_config, telegram_token, telegram_chat_id)
    elif telegram_token and not telegram_chat_id:
        print(
            "telegram_send_warning=TELEGRAM_CHAT_ID is missing and telegram config file was not found"
        )
    if startup_connection_failed:
        notify_telegram(
            args, f"Stream {stream_name} is unavailable at startup; retrying connection."
        )

    snapshot_queue: Queue[tuple[str, object, bool] | None] | None = None
    snapshot_worker: threading.Thread | None = None
    stop_event = threading.Event()
    quit_listener: threading.Thread | None = None
    telegram_listener: threading.Thread | None = None
    latest_frame = None
    latest_frame_lock = threading.Lock()

    def request_telegram_snapshot() -> None:
        with latest_frame_lock:
            frame = latest_frame
        send_requested_telegram_snapshot(args, frame)

    def request_camera_switch() -> str:
        nonlocal latest_frame
        if camera_selection is None:
            return "Camera switching is unavailable; configure a second source."
        response = camera_selection.request_switch()
        if camera_selection.changed.is_set():
            with latest_frame_lock:
                latest_frame = None
        return response

    control_notifications: Queue[str | None] | None = None
    control_notification_worker: threading.Thread | None = None
    if args.telegram_token and args.telegram_chat_id:
        control_notifications = Queue()

        def send_control_notifications(notifications: Queue[str | None]) -> None:
            while True:
                message = notifications.get()
                if message is None:
                    return
                send_telegram_bot_message(telegram_token, telegram_chat_id, message)

        control_notification_worker = threading.Thread(
            target=send_control_notifications,
            args=(control_notifications,),
            daemon=True,
            name="telegram-control-notifications",
        )
        control_notification_worker.start()
        listener_args = (
            args, stop_event, toggle_telegram, request_telegram_snapshot,
            toggle_detection, get_detector_status,
        )
        if camera_selection:
            listener_args += (request_camera_switch,)
        telegram_listener = threading.Thread(
            target=telegram_command_listener,
            args=listener_args,
            kwargs={"toggle_audio": toggle_live_audio},
            daemon=True,
            name="telegram-command-listener",
        )
        telegram_listener.start()

    def handle_window_control_key(key: int) -> bool:
        if key in (ord("a"), ord("A")):
            state = "on" if toggle_live_audio() else "off"
            message = f"Live audio is {state}."
            print(f"video_window_command_received=a; live_audio_enabled={state}")
        elif key == ord("t"):
            state = "on" if toggle_telegram() else "off"
            message = f"Telegram alerts are {state}."
        elif key in (ord("d"), ord("D")):
            state = "on" if toggle_detection() else "off"
            message = f"Detection is {state}."
        elif key in (ord("c"), ord("C")):
            message = request_camera_switch()
            print(message)
        else:
            return False
        if control_notifications is not None:
            control_notifications.put(f"Video window: {message}")
        else:
            print("telegram_control_warning=notification unavailable; Telegram credentials are not configured")
        return True

    def log_timing(label: str, started_at: float) -> None:
        if args.timing_log:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            print(f"timing_{label}_ms={elapsed_ms:.1f}")

    def pump_display_events() -> bool:
        if not args.display:
            return False
        try:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(
                window_name, cv2.WND_PROP_VISIBLE
            ) < 1:
                stop_event.set()
                return True
            if handle_window_control_key(key):
                apply_live_audio_change()
        except cv2.error as exc:
            print(f"display_warning={exc}")
            stop_event.set()
            return True
        return False

    def wait_before_reconnect(delay: float) -> bool:
        remaining = delay
        while remaining > 0 and not stop_event.is_set():
            apply_live_audio_change()
            if args.display and pump_display_events():
                return True
            if camera_selection and camera_selection.changed.is_set():
                return False
            interval = min(0.1, remaining)
            if stop_event.wait(interval):
                return True
            remaining -= interval
        return stop_event.is_set()

    if args.snapshot_dir:
        snapshot_queue = Queue()

        def _snapshot_worker() -> None:
            while True:
                item = snapshot_queue.get()
                try:
                    if item is None:
                        return

                    # Support old and new tuple formats for backward compatibility
                    if len(item) == 4:
                        snapshot_timestamp, snapshot_image, trigger_detected, detected_names = item
                    else:
                        snapshot_timestamp, snapshot_image, trigger_detected = item
                        detected_names = []

                    try:
                        snapshot_path = reserve_timestamped_path(
                            args.snapshot_dir, "snapshot_", snapshot_timestamp, ".jpg"
                        )
                    except OSError as exc:
                        print(f"snapshot_warning={exc}")
                        continue
                    save_started_at = time.perf_counter()
                    try:
                        if not cv2.imwrite(snapshot_path, snapshot_image):
                            raise RuntimeError(f"failed to write {snapshot_path}")
                    except (cv2.error, RuntimeError) as exc:
                        os.remove(snapshot_path)
                        print(f"snapshot_warning={exc}")
                        continue
                    log_timing("snapshot_save", save_started_at)

                    if args.snapshot_max_files > 0:
                        prune_snapshots(args.snapshot_dir, args.snapshot_max_files)

                    if args.telegram_send:
                        telegram_started_at = time.perf_counter()
                        send_snapshot_via_telegram(args, snapshot_path, trigger_detected, detected_names)
                        log_timing("telegram_send", telegram_started_at)
                finally:
                    snapshot_queue.task_done()

        snapshot_worker = threading.Thread(target=_snapshot_worker, daemon=True)
        snapshot_worker.start()

    def _quit_listener() -> None:
        while not stop_event.is_set():
            try:
                command = input().strip().lower()
            except EOFError:
                return
            if command == "q":
                stop_event.set()
                return

    print("Type 'q' and press Enter to stop the stream gracefully.")
    quit_listener = threading.Thread(target=_quit_listener, daemon=True)
    quit_listener.start()

    any_cat_seen = False
    processed_frames = 0
    last_beep_ts = 0.0
    last_snapshot_ts = 0.0
    snapshots_saved = 0
    consecutive_read_failures = (
        max_consecutive_read_failures - 1 if startup_connection_failed else 0
    )
    reconnect_attempts = 0
    stream_reconnecting = startup_connection_failed
    stream_alert_sent = startup_connection_failed
    stream_has_received_frame = False
    next_telegram_keepalive_at = (
        next_hour_boundary(datetime.now())
        if args.telegram_send and args.telegram_keepalive
        else None
    )
    last_inference_ts = 0.0
    last_status_text: str | None = None
    last_cat_found: bool = False
    last_plot_detections: list[tuple[tuple[int, int, int, int], int, float]] = []
    last_plot_detections_ts = 0.0
    detection_overlay_hold_s = 0.8
    detection_smoothing_alpha = 0.35
    detection_smoothing_iou_threshold = 0.3
    beep_lock = threading.Lock()
    beep_active = False
    runtime_info_printed = False
    options_popup_active = threading.Event()
    detection_was_enabled = True

    def trigger_beep_if_needed(found: bool) -> None:
        nonlocal last_beep_ts, beep_active
        if not args.beep_on_cat or not found:
            return

        now = time.monotonic()
        if now - last_beep_ts < args.beep_cooldown:
            return

        with beep_lock:
            if beep_active:
                return
            beep_active = True
            last_beep_ts = now

        def _beep_worker() -> None:
            nonlocal beep_active
            try:
                play_alert("coco" if args.coco_sound else "beep", args.coco_sound_file)
            finally:
                with beep_lock:
                    beep_active = False

        threading.Thread(target=_beep_worker, daemon=True).start()

    try:
        while True:
            if stop_event.is_set():
                break

            apply_live_audio_change()

            if camera_selection and camera_selection.changed.is_set():
                requested_camera = camera_selection.take_selection()
                if requested_camera != selected_camera:
                    manual_recording.stop()
                    auto_recording.close()
                    disable_live_audio()
                    if writer is not None:
                        writer.release()
                        writer = None
                    if args.output and not writer_init_failed:
                        writer_init_failed = True
                        print("video_writer_warning=output recording stopped on camera switch")
                    if cap is not None:
                        cap.release()
                    with latest_frame_lock:
                        latest_frame = None
                    selected_camera = requested_camera
                    source, display_source = camera_source(selected_camera)
                    is_network_stream, stream_name = describe_source(source, display_source)
                    last_plot_detections = []
                    last_status_text = None
                    last_cat_found = False
                    last_inference_ts = 0.0
                    stream_has_received_frame = False
                    stream_alert_sent = False
                    stream_reconnecting = True
                    reconnect_attempts = 0
                    no_signal_visible = False
                    show_no_signal()
                    print(f"camera_selected={'Reolink' if selected_camera == 'reolink' else 'Primary'}")
                    cap = _open_capture()
                    consecutive_read_failures = (
                        0 if cap.isOpened() else max_consecutive_read_failures - 1
                    )
                    interactive_recording_fps = cap.get(cv2.CAP_PROP_FPS)
                    if interactive_recording_fps <= 0:
                        interactive_recording_fps = 30.0
                    manual_recording = Recording(
                        source, interactive_recording_fps, ffmpeg_executable,
                        args.record_audio, args.record_audio_gain_db, lambda: live_audio_process,
                    )
                    auto_recording = AutomaticRecording(
                        Recording(
                            source, interactive_recording_fps, ffmpeg_executable,
                            args.record_audio, args.record_audio_gain_db,
                            lambda: live_audio_process, automatic=True,
                        ),
                        args.auto_record_seconds,
                        args.auto_record_pre_roll_seconds if args.auto_record else 0.0,
                        preserve_timing=is_network_stream or isinstance(source, int),
                    )
                    if live_audio_enabled:
                        enable_live_audio()
                    continue

            ensure_live_audio_running()

            try:
                if cap is not None and cap.isOpened():
                    ok, frame, timed_out = read_capture_with_timeout(cap, read_timeout_s)
                else:
                    ok, frame, timed_out = False, None, False
                if timed_out:
                    print(f"stream_read_warning=cap.read() timed out after {read_timeout_s:.0f}s")
                    # The reader owns the old capture until its read returns.
                    cap = None
                    consecutive_read_failures = max_consecutive_read_failures - 1
            except Exception as exc:
                ok, frame = False, None
                print(f"stream_read_warning={exc}")

            if camera_selection and camera_selection.changed.is_set():
                continue

            if not ok or frame is None or frame.size == 0:
                with latest_frame_lock:
                    latest_frame = None
                consecutive_read_failures += 1
                if consecutive_read_failures < max_consecutive_read_failures:
                    if pump_display_events():
                        break
                    time.sleep(read_retry_sleep_s)
                    continue

                reconnect_attempts += 1
                sleep_s = min(
                    reconnect_base_sleep_s * (1.5 ** min(reconnect_attempts - 1, 10)),
                    reconnect_max_sleep_s,
                )
                attempt_text = (
                    str(reconnect_attempts) if is_network_stream
                    else f"{reconnect_attempts}/{max_reconnect_attempts}"
                )
                print(
                    "stream_reconnect_warning="
                    f"read failures reached {consecutive_read_failures}; "
                    f"reconnect attempt {attempt_text} "
                    f"(waiting {sleep_s:.1f}s)"
                )
                show_no_signal()
                stream_reconnecting = True
                if is_network_stream and not stream_alert_sent:
                    alert_message = (
                        f"Stream {stream_name} connection lost; reconnecting."
                        if stream_has_received_frame
                        else f"Stream {stream_name} is unavailable at startup; retrying connection."
                    )
                    notify_telegram(args, alert_message)
                    stream_alert_sent = True

                if not is_network_stream and reconnect_attempts >= max_reconnect_attempts:
                    print(
                        "stream_ended="
                        "maximum reconnect attempts reached after repeated read/decode failures"
                    )
                    break

                if cap is not None:
                    cap.release()
                if wait_before_reconnect(sleep_s):
                    break
                if camera_selection and camera_selection.changed.is_set():
                    cap = None
                    continue
                cap = _open_capture()
                consecutive_read_failures = 0
                continue

            with latest_frame_lock:
                latest_frame = (
                    None if camera_selection and camera_selection.changed.is_set()
                    else frame
                )

            if stream_reconnecting:
                print("stream_reconnected=True")
                if is_network_stream:
                    notify_telegram_snapshot(
                        args, frame, f"Stream {stream_name} reconnected."
                    )
                stream_reconnecting = False
                stream_alert_sent = False
                reset_preview_size()
            stream_has_received_frame = True
            consecutive_read_failures = 0
            reconnect_attempts = 0
            detection_state, alert_state = get_detector_states()
            next_telegram_keepalive_at = maybe_send_hourly_keepalive(
                args, frame, next_telegram_keepalive_at, detection_state, alert_state
            )

            detection_is_enabled = detection_enabled.is_set()
            if detection_is_enabled != detection_was_enabled:
                last_plot_detections = []
                last_status_text = None
                last_cat_found = False
                detection_was_enabled = detection_is_enabled

            if not detection_is_enabled:
                processed_frames += 1
                recording_frame = frame
                if args.display:
                    display_frame = frame.copy()
                    draw_status_banner(display_frame, "DETECTION PAUSED")
                    draw_watermark_q(
                        display_frame, live_audio_enabled, args.telegram_send,
                        detection_enabled.is_set(),
                        ("Reolink" if selected_camera == "reolink" else "Primary")
                        if camera_selection else "",
                        default_live_audio_enabled=default_live_audio_enabled,
                        default_telegram_enabled=default_telegram_enabled,
                        recording_enabled=manual_recording.writer is not None or auto_recording.is_recording(),
                    )
                    draw_version_banner(display_frame)
                    draw_recording_indicator(
                        display_frame,
                        manual_recording.writer is not None or auto_recording.is_recording(),
                    )
                    try:
                        frame_for_display = prepare_display_frame(display_frame)
                        cv2.imshow(window_name, frame_for_display)
                        no_signal_visible = False
                    except cv2.error as exc:
                        print(f"display_warning={exc}")
                        break
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or cv2.getWindowProperty(
                        window_name, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        stop_event.set()
                        break
                    elif key == ord("r"):
                        if manual_recording.writer is not None:
                            manual_recording.stop()
                        else:
                            manual_recording.start(display_frame)
                    elif key == ord("s"):
                        save_manual_snapshot(display_frame)
                    elif handle_window_control_key(key):
                        pass
                    manual_recording.write(display_frame)
                    recording_frame = display_frame
                auto_recording.write(recording_frame)
                if args.max_frames > 0 and processed_frames >= args.max_frames:
                    break
                continue

            if args.frame_skip > 0 and processed_frames % (args.frame_skip + 1) != 0:
                processed_frames += 1
                recording_frame = frame
                if args.display:
                    display_frame = frame.copy()
                    if last_plot_detections:
                        draw_cached_detections(display_frame, last_plot_detections, model.names)
                    if last_status_text is not None:
                        draw_status_banner(display_frame, last_status_text, cat_detected=last_cat_found)
                    draw_watermark_q(
                        display_frame, live_audio_enabled, args.telegram_send,
                        detection_enabled.is_set(),
                        ("Reolink" if selected_camera == "reolink" else "Primary")
                        if camera_selection else "",
                        default_live_audio_enabled=default_live_audio_enabled,
                        default_telegram_enabled=default_telegram_enabled,
                        recording_enabled=manual_recording.writer is not None or auto_recording.is_recording(),
                    )
                    draw_version_banner(display_frame)
                    draw_recording_indicator(display_frame, manual_recording.writer is not None or auto_recording.is_recording())
                    try:
                        frame_for_display = prepare_display_frame(display_frame)
                        cv2.imshow(window_name, frame_for_display)
                        no_signal_visible = False
                    except cv2.error as exc:
                        print(f"display_warning={exc}")
                        break
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        stop_event.set()
                        break
                    elif key == ord("r"):
                        if manual_recording.writer is not None:
                            manual_recording.stop()
                        else:
                            manual_recording.start(display_frame)
                    elif key == ord("s"):
                        save_manual_snapshot(display_frame)
                    elif handle_window_control_key(key):
                        pass
                    manual_recording.write(display_frame)
                    recording_frame = display_frame
                auto_recording.write(recording_frame)
                if args.max_frames > 0 and processed_frames >= args.max_frames:
                    break
                continue

            now = time.monotonic()
            if args.inference_interval > 0 and now - last_inference_ts < args.inference_interval:
                processed_frames += 1
                recording_frame = frame
                if args.display:
                    display_frame = frame.copy()
                    if last_plot_detections:
                        draw_cached_detections(display_frame, last_plot_detections, model.names)
                    if last_status_text is not None:
                        draw_status_banner(display_frame, last_status_text, cat_detected=last_cat_found)
                    draw_watermark_q(
                        display_frame, live_audio_enabled, args.telegram_send,
                        detection_enabled.is_set(),
                        ("Reolink" if selected_camera == "reolink" else "Primary")
                        if camera_selection else "",
                        default_live_audio_enabled=default_live_audio_enabled,
                        default_telegram_enabled=default_telegram_enabled,
                        recording_enabled=manual_recording.writer is not None or auto_recording.is_recording(),
                    )
                    draw_version_banner(display_frame)
                    draw_recording_indicator(display_frame, manual_recording.writer is not None or auto_recording.is_recording())
                    try:
                        frame_for_display = prepare_display_frame(display_frame)
                        cv2.imshow(window_name, frame_for_display)
                        no_signal_visible = False
                    except cv2.error as exc:
                        print(f"display_warning={exc}")
                        break
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        stop_event.set()
                        break
                    elif key == ord("r"):
                        if manual_recording.writer is not None:
                            manual_recording.stop()
                        else:
                            manual_recording.start(display_frame)
                    elif key == ord("s"):
                        save_manual_snapshot(display_frame)
                    elif handle_window_control_key(key):
                        pass
                    manual_recording.write(display_frame)
                    recording_frame = display_frame
                auto_recording.write(recording_frame)
                if args.max_frames > 0 and processed_frames >= args.max_frames:
                    break
                continue

            try:
                inference_started_at = time.perf_counter()
                with inference_lock:
                    if detection_enabled.is_set():
                        result = model.predict(
                            source=frame,
                            conf=args.conf,
                            imgsz=args.imgsz,
                            device=resolve_predict_device_arg(args.device),
                            classes=sorted(trigger_ids),
                            verbose=False,
                        )[0]
                    else:
                        result = None
                if result is None:
                    auto_recording.write(frame)
                    continue
                if not runtime_info_printed:
                    print_inference_runtime_info(args, model)
                    runtime_info_printed = True
                last_inference_ts = time.monotonic()
                log_timing("inference", inference_started_at)
            except Exception as exc:
                print(f"frame_inference_warning={exc}")
                auto_recording.write(frame)
                continue

            filter_person_detections(result, person_ids, args.person_conf)
            found, top_conf = frame_has_cat(result, cat_ids)
            trigger_found = frame_has_any_class(result, trigger_ids)
            current_detections = extract_plot_detections(result)
            current_detections = smooth_plot_detections(
                last_plot_detections,
                current_detections,
                detection_smoothing_alpha,
                detection_smoothing_iou_threshold,
            )
            # Collect detected trigger class names for Telegram
            detected_trigger_names = []
            if result.boxes is not None and len(result.boxes) > 0:
                class_ids = result.boxes.cls.tolist()
                # model.names can be dict or list
                for cls_id in class_ids:
                    if int(cls_id) in trigger_ids:
                        if isinstance(model.names, dict):
                            name = str(model.names.get(int(cls_id), str(cls_id)))
                        else:
                            name = str(model.names[int(cls_id)]) if 0 <= int(cls_id) < len(model.names) else str(cls_id)
                        if name.capitalize() + '!' not in [n.capitalize() + '!' for n in detected_trigger_names]:
                            detected_trigger_names.append(name)
            now = time.monotonic()
            if current_detections:
                last_plot_detections = current_detections
                last_plot_detections_ts = now
            elif now - last_plot_detections_ts > detection_overlay_hold_s:
                last_plot_detections = []
            any_cat_seen = any_cat_seen or found
            trigger_beep_if_needed(found)

            annotated = result.plot()
            text = "THE CAT IS HERE!!!" if found else "NO CAT YET..."
            last_status_text = text
            last_cat_found = found

            draw_status_banner(annotated, text, cat_detected=found)



            should_capture_snapshot = trigger_found
            if should_capture_snapshot and args.snapshot_dir:
                now = time.monotonic()
                if now - last_snapshot_ts >= args.snapshot_cooldown:
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    last_snapshot_ts = now
                    snapshots_saved += 1
                    if snapshot_queue is not None:
                        snapshot_queue.put((timestamp, annotated.copy(), trigger_found, detected_trigger_names))

            if writer is not None:
                try:
                    write_started_at = time.perf_counter()
                    writer.write(annotated)
                    log_timing("video_write", write_started_at)
                except cv2.error as exc:
                    print(f"video_write_warning={exc}")
                    writer.release()
                    writer = None
                    writer_init_failed = True
                    print("video_writer_warning=writer disabled after write failure")
            elif args.output and not writer_init_failed:
                frame_height, frame_width = annotated.shape[:2]
                writer, writer_codec, writer_backend = create_video_writer_with_fallback(
                    args.output,
                    output_fps,
                    (frame_width, frame_height),
                )
                if writer is None:
                    writer_init_failed = True
                    print(
                        "video_writer_warning="
                        f"failed to initialize output writer for {args.output}; output recording disabled"
                    )
                else:
                    print(f"video_writer_codec={writer_codec}")
                    print(f"video_writer_backend={writer_backend}")
                    try:
                        write_started_at = time.perf_counter()
                        writer.write(annotated)
                        log_timing("video_write", write_started_at)
                    except cv2.error as exc:
                        print(f"video_write_warning={exc}")
                        writer.release()
                        writer = None
                        writer_init_failed = True
                        print("video_writer_warning=writer disabled after write failure")

            processed_frames += 1
            recording_frame = annotated
            if args.display:
                display_frame = frame.copy()
                if last_plot_detections:
                    draw_cached_detections(display_frame, last_plot_detections, model.names)
                if last_status_text is not None:
                    draw_status_banner(display_frame, last_status_text, cat_detected=last_cat_found)
                draw_watermark_q(
                    display_frame, live_audio_enabled, args.telegram_send,
                    detection_enabled.is_set(),
                    ("Reolink" if selected_camera == "reolink" else "Primary")
                    if camera_selection else "",
                    default_live_audio_enabled=default_live_audio_enabled,
                    default_telegram_enabled=default_telegram_enabled,
                    recording_enabled=manual_recording.writer is not None or auto_recording.is_recording(),
                )
                draw_version_banner(display_frame)
                draw_recording_indicator(display_frame, manual_recording.writer is not None or auto_recording.is_recording())
                try:
                    frame_for_display = prepare_display_frame(display_frame)
                    cv2.imshow(window_name, frame_for_display)
                    no_signal_visible = False
                except cv2.error as exc:
                    print(f"display_warning={exc}")
                    break
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    stop_event.set()
                    break
                elif key == ord("r"):
                    if manual_recording.writer is not None:
                        manual_recording.stop()
                    else:
                        manual_recording.start(display_frame)
                elif key == ord("s"):
                    save_manual_snapshot(display_frame)
                elif handle_window_control_key(key):
                    pass
                elif key == ord("o"):
                    # Show popup with current runtime options (custom tkinter, large font, always on top, threaded)
                    def show_options_popup(options_text):
                        try:
                            import tkinter as tk
                            from tkinter import scrolledtext
                            root = tk.Tk()
                            _apply_tk_icon(root)
                            root.title("Cat Detector: Current Options")
                            root.attributes("-topmost", True)
                            root.resizable(True, True)
                            window_width, window_height = 600, 750
                            root.geometry(f"{window_width}x{window_height}")

                            # Dynamically determine font size to fit text
                            min_font = 10
                            max_font = 32
                            font_family = "Consolas"
                            lines = options_text.splitlines()
                            n_lines = max(1, len(lines))
                            max_line_len = max((len(line) for line in lines), default=1)

                            # Estimate font size to fit both width and height
                            # Assume average char width is 0.6 * font size, height is 1.7 * font size
                            def estimate_font_size():
                                for font_size in range(max_font, min_font - 1, -1):
                                    est_text_width = int(max_line_len * font_size * 0.6)
                                    est_text_height = int(n_lines * font_size * 1.7)
                                    if est_text_width <= window_width - 40 and est_text_height <= window_height - 40:
                                        return font_size
                                return min_font

                            font_size = estimate_font_size()
                            font = (font_family, font_size)

                            text_widget = scrolledtext.ScrolledText(root, font=font, wrap=tk.WORD)
                            text_widget.insert(tk.END, options_text)
                            text_widget.configure(state="disabled")
                            text_widget.pack(expand=True, fill="both", padx=10, pady=10)
                            def close_popup(event=None):
                                root.destroy()
                            root.bind("<Key>", close_popup)
                            root.bind("<Button-1>", close_popup)
                            root.after(100, lambda: root.focus_force())
                            root.mainloop()
                        except Exception:
                            print(options_text)
                        finally:
                            options_popup_active.clear()
                    if not options_popup_active.is_set():
                        options_popup_active.set()
                        _path_keys = {
                            "model", "output", "snapshot_dir", "telegram_config",
                            "source", "output_dir", "save",
                        }
                        options = []
                        for k, v in sorted(vars(args).items()):
                            if k in _path_keys and isinstance(v, str) and v:
                                v = os.path.abspath(v)
                            options.append(f"{k} = {v}")
                        options_text = "\n".join(options)
                        threading.Thread(target=show_options_popup, args=(options_text,), daemon=True).start()
                manual_recording.write(display_frame)
                recording_frame = display_frame
            if args.auto_record and trigger_found:
                auto_recording.detection(recording_frame)
            else:
                auto_recording.write(recording_frame)
            if args.max_frames > 0 and processed_frames >= args.max_frames:
                break
    finally:
        stop_event.set()
        if control_notifications is not None:
            control_notifications.put(None)
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        auto_recording.close()
        manual_recording.stop()
        disable_live_audio()
        if args.keep_awake:
            set_keep_awake(False)
        if args.display:
            cv2.destroyAllWindows()
        if snapshot_queue is not None:
            snapshot_queue.put(None)
            snapshot_queue.join()
        if snapshot_worker is not None:
            snapshot_worker.join(timeout=5.0)
        if quit_listener is not None:
            quit_listener.join(timeout=0.2)
        if telegram_listener is not None:
            telegram_listener.join(timeout=1.0)
        if control_notification_worker is not None:
            control_notification_worker.join(timeout=10.5)
            if control_notification_worker.is_alive():
                print("telegram_control_warning=notifications still pending at shutdown")

    print(f"cat_seen_in_stream={any_cat_seen}")
    if args.output:
        print(f"saved_annotated_video={args.output}")
    if args.snapshot_dir:
        print(f"snapshots_saved={snapshots_saved}")
        print(f"snapshot_dir={args.snapshot_dir}")
    if args.telegram_send:
        print("telegram_send_enabled=True")


def detect_batch(args: argparse.Namespace) -> None:
    model = YOLO(args.model)
    cat_ids = get_cat_class_ids(model.names)

    if not cat_ids:
        raise RuntimeError(
            "The loaded model has no class named 'cat'. Use weights that include a cat class."
        )

    source_dir = args.source
    if not os.path.isdir(source_dir):
        raise RuntimeError(f"Batch source is not a directory: {source_dir}")

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    entries = sorted(os.listdir(source_dir))
    image_paths = [
        os.path.join(source_dir, name)
        for name in entries
        if os.path.isfile(os.path.join(source_dir, name))
        and os.path.splitext(name)[1].lower() in image_exts
    ]

    if not image_paths:
        print("batch_total_images=0")
        print("batch_cat_images=0")
        print("batch_no_cat_images=0")
        return

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    cat_images = 0
    no_cat_images = 0
    runtime_info_printed = False

    for image_path in image_paths:
        result = model.predict(
            source=image_path,
            conf=args.conf,
            imgsz=args.imgsz,
            device=resolve_predict_device_arg(args.device),
            verbose=False,
        )[0]
        if not runtime_info_printed:
            print_inference_runtime_info(args, model)
            runtime_info_printed = True
        found, top_conf = frame_has_cat(result, cat_ids)

        if found:
            cat_images += 1
        else:
            no_cat_images += 1

        print(
            f"image={os.path.basename(image_path)} cat_found={found} top_cat_confidence={top_conf:.4f}"
        )

        if args.output_dir:
            out_name = f"annotated_{os.path.basename(image_path)}"
            out_path = os.path.join(args.output_dir, out_name)
            cv2.imwrite(out_path, result.plot())

    print(f"batch_total_images={len(image_paths)}")
    print(f"batch_cat_images={cat_images}")
    print(f"batch_no_cat_images={no_cat_images}")
    if args.output_dir:
        print(f"saved_annotated_batch_dir={args.output_dir}")


def confidence_threshold(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("confidence must be a number between 0 and 1") from exc
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("confidence must be a number between 0 and 1")
    return threshold


def nonnegative_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seconds must be a non-negative finite number") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("seconds must be a non-negative finite number")
    return seconds


def env_boolean(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


def build_parser() -> argparse.ArgumentParser:
    default_model_value = os.getenv("CAT_DETECTOR_MODEL", "yolo26n")
    default_device_value = os.getenv("CAT_DETECTOR_DEVICE", "auto")
    default_play_audio_gain_db = float(os.getenv("CAT_DETECTOR_PLAY_AUDIO_GAIN_DB", "12.0"))
    parser = argparse.ArgumentParser(
        description="Detect whether a cat exists in an image or video stream using YOLO26 weights."
    )
    parser.add_argument(
        "--model",
        default=default_model_value,
        help=(
            "Model alias or path to weights. Supported aliases: yolo26n, yolo26s, yolo26n_ov, yolo26s_ov "
            "(default from CAT_DETECTOR_MODEL or yolo26n). Use _ov variants for OpenVINO optimization."
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size in pixels; higher can help small-object detection but is slower (default: 640)",
    )
    parser.add_argument(
        "--device",
        default=default_device_value,
        help=(
            "Inference device passed to Ultralytics (examples: auto, cpu, 0, cuda:0, GPU). "
            "Default from CAT_DETECTOR_DEVICE or auto."
        ),
    )

    subparsers = parser.add_subparsers(dest="mode", required=True)

    image_parser = subparsers.add_parser("image", help="Run detection on a single image")
    image_parser.add_argument("--source", required=True, help="Path to image")
    image_parser.add_argument(
        "--save",
        default="",
        help="Optional path to save annotated output image",
    )

    video_parser = subparsers.add_parser(
        "video", help="Run detection on a video file, webcam index, or stream URL"
    )
    video_parser.add_argument(
        "--source",
        default="",
        help="Video path, stream URL (rtsp/http), or webcam index like 0",
    )
    video_parser.add_argument(
        "--alternate-source",
        default=os.environ.get("CAT_DETECTOR_ALTERNATE_VIDEO_SOURCE", ""),
        help="Second video source for live camera switching",
    )
    video_parser.add_argument(
        "--capture-buffer-size",
        type=int,
        default=1,
        help="Preferred OpenCV capture buffer size for live video (default: 1, lower can reduce latency)",
    )
    video_parser.add_argument(
        "--tapo-ip",
        default="",
        help="Tapo camera IP (if set, source is built as RTSP URL)",
    )
    video_parser.add_argument(
        "--tapo-username",
        default="",
        help="Tapo camera username for RTSP",
    )
    video_parser.add_argument(
        "--tapo-password",
        default="",
        help="Tapo camera password for RTSP",
    )
    video_parser.add_argument(
        "--tapo-profile",
        choices=["main", "sub"],
        default="main",
        help="Tapo RTSP profile: main=stream1, sub=stream2 (default: main)",
    )
    video_parser.add_argument(
        "--display",
        action="store_true",
        help="Display annotated frames in a window (press q to quit)",
    )
    video_parser.add_argument(
        "--fit-display",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit preview to screen while preserving full frame (default: enabled)",
    )
    video_parser.add_argument(
        "--output",
        default="",
        help="Optional path to save annotated output video",
    )
    video_parser.add_argument(
        "--record-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable source audio capture for manual and automatic recordings (default: enabled)",
    )
    video_parser.add_argument(
        "--record-audio-gain-db",
        type=float,
        default=24.0,
        help="Gain in dB applied to recorded source audio during mux (default: 24.0)",
    )
    video_parser.add_argument(
        "--auto-record",
        action=argparse.BooleanOptionalAction,
        default=env_boolean("CAT_DETECTOR_AUTO_RECORD", True),
        help="Automatically record detected trigger classes (default from CAT_DETECTOR_AUTO_RECORD or enabled)",
    )
    video_parser.add_argument(
        "--auto-record-seconds",
        type=nonnegative_seconds,
        default=os.getenv("CAT_DETECTOR_AUTO_RECORD_SECONDS", "5"),
        help="Seconds to continue recording after the last detection (default from CAT_DETECTOR_AUTO_RECORD_SECONDS or 5)",
    )
    video_parser.add_argument(
        "--auto-record-pre-roll-seconds",
        type=nonnegative_seconds,
        default=os.getenv("CAT_DETECTOR_AUTO_RECORD_PRE_ROLL_SECONDS", "5"),
        help="Seconds of video to keep in RAM before a detection (default from CAT_DETECTOR_AUTO_RECORD_PRE_ROLL_SECONDS or 5)",
    )
    video_parser.add_argument(
        "--play-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable live playback of source audio on the PC (default: enabled; toggle at runtime with 'a')",
    )
    video_parser.add_argument(
        "--play-audio-gain-db",
        type=float,
        default=default_play_audio_gain_db,
        help="Gain in dB applied to live source audio playback (default from CAT_DETECTOR_PLAY_AUDIO_GAIN_DB or 12.0)",
    )
    video_parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional limit for processed frames; 0 means no limit",
    )
    video_parser.add_argument(
        "--frame-skip",
        type=int,
        default=0,
        help="Skip this many frames between inference runs in video mode (default: 0)",
    )
    video_parser.add_argument(
        "--inference-interval",
        type=float,
        default=0.0,
        help="Minimum seconds between inference runs in video mode (default: 0.0)",
    )
    video_parser.add_argument(
        "--person-conf",
        type=confidence_threshold,
        default=None,
        help=(
            "Minimum person confidence in video mode (0-1; default: use --conf). "
            "The global --conf remains the minimum for all classes."
        ),
    )
    video_parser.add_argument(
        "--beep-on-cat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable beep-beep alert when a cat is detected (default: enabled)",
    )
    video_parser.add_argument(
        "--coco-sound",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Say 'coco' from a WAV file instead of the two-tone beep when a cat is detected (default: enabled)",
    )
    video_parser.add_argument(
        "--coco-sound-file",
        default=DEFAULT_COCO_SOUND,
        help="WAV file played by --coco-sound (default: coco.wav next to the script)",
    )
    video_parser.add_argument(
        "--beep-cooldown",
        type=float,
        default=3.0,
        help="Minimum seconds between beep alerts (default: 3.0)",
    )
    video_parser.add_argument(
        "--snapshot-dir",
        default="snapshots",
        help="Directory for timestamped snapshots (animal detections, or periodic when --telegram-send is enabled)",
    )
    video_parser.add_argument(
        "--snapshot-cooldown",
        type=float,
        default=2.0,
        help="Minimum seconds between saved snapshots (default: 2.0)",
    )
    video_parser.add_argument(
        "--snapshot-max-files",
        type=int,
        default=int(os.getenv("SNAPSHOT_MAX_FILES", "1000")),
        help="Maximum number of files to keep in the snapshot directory; oldest deleted first (default from SNAPSHOT_MAX_FILES or 1000, 0=disabled)",
    )
    video_parser.add_argument(
        "--telegram-send",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Telegram snapshots, stream alerts, and optional keepalives",
    )
    video_parser.add_argument(
        "--telegram-keepalive",
        action=argparse.BooleanOptionalAction,
        default=env_boolean("CAT_DETECTOR_TELEGRAM_KEEPALIVE", True),
        help=(
            "Send an hourly Telegram stream snapshot (default from "
            "CAT_DETECTOR_TELEGRAM_KEEPALIVE or enabled)"
        ),
    )
    video_parser.add_argument(
        "--alert-person",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable person as a snapshot/Telegram trigger class (default: enabled)",
    )
    video_parser.add_argument(
        "--alert-bird",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable bird as a snapshot/Telegram trigger class (default: enabled)",
    )
    video_parser.add_argument(
        "--alert-dog",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable dog as a snapshot/Telegram trigger class (default: enabled)",
    )
    video_parser.add_argument(
        "--alert-bear",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable bear as a snapshot/Telegram trigger class (default: enabled)",
    )
    video_parser.add_argument(
        "--alert-horse",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable horse as a snapshot/Telegram trigger class (default: enabled)",
    )
    video_parser.add_argument(
        "--alert-cow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable cow as a snapshot/Telegram trigger class (default: enabled)",
    )
    video_parser.add_argument(
        "--alert-elephant",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable elephant as a snapshot/Telegram trigger class (default: enabled)",
    )
    video_parser.add_argument(
        "--telegram-token",
        default=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        help="Telegram bot token for telegram-send config (default from TELEGRAM_BOT_TOKEN)",
    )
    video_parser.add_argument(
        "--telegram-chat-id",
        default=os.getenv("TELEGRAM_CHAT_ID", ""),
        help="Telegram chat id for telegram-send config (default from TELEGRAM_CHAT_ID)",
    )
    video_parser.add_argument(
        "--telegram-config",
        default="telegram-send.conf",
        help="Path to telegram-send config file",
    )
    video_parser.add_argument(
        "--timing-log",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Print timing diagnostics for inference, snapshot save, telegram send, and video write",
    )
    video_parser.add_argument(
        "--keep-awake",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Prevent the system from sleeping and keep the screen on while running (default: disabled)",
    )

    batch_parser = subparsers.add_parser(
        "batch", help="Run detection on all images in a folder"
    )
    batch_parser.add_argument("--source", required=True, help="Path to image folder")
    batch_parser.add_argument(
        "--output-dir",
        default="",
        help="Optional folder to save annotated images",
    )

    return parser


def main() -> None:
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '?':
        # Show popup with help/options
        parser = build_parser()
        help_text = parser.format_help()
        try:
            user32 = ctypes.windll.user32
            user32.MessageBoxW(0, help_text, "Cat Detector Options", 0x40)
        except Exception:
            print(help_text)
        sys.exit(0)

    parser = build_parser()
    args = parser.parse_args()
    args.model = resolve_model_path(args.model)
    args.device = normalize_inference_device(args.device)

    try:
        with single_instance_guard():
            if args.mode == "image":
                detect_image(args)
            elif args.mode == "video":
                detect_video(args)
            elif args.mode == "batch":
                detect_batch(args)
            else:
                parser.error("Unknown mode")
    except AlreadyRunningError:
        print("ERROR: Cat Detector is already running; close it before starting another instance.")
        raise SystemExit(ALREADY_RUNNING_EXIT_CODE)


if __name__ == "__main__":
    import traceback

    os.makedirs("logs", exist_ok=True)
    log_path = reserve_timestamped_path("logs", "cat_detector_", _PROGRAM_STARTED.strftime("%Y%m%d_%H%M%S"), ".log")
    with open(log_path, "w", encoding="utf-8") as log_file:
        _LOG_FILE = log_file
        _RAW_PRINT(f"program_started={_PROGRAM_STARTED.isoformat(sep=' ', timespec='seconds')}", file=log_file, flush=True)
        try:
            main()
        except Exception:
            with _LOG_LOCK:
                traceback.print_exc(file=log_file)
                log_file.flush()
            raise
        finally:
            with _LOG_LOCK:
                _LOG_FILE = None
