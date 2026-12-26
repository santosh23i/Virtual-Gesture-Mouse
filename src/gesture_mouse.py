"""Virtual Gesture Mouse — angle-invariant background hand mouse for Linux."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
import select
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
from typing import Any, Callable, Mapping, Optional, Protocol

import cv2
import numpy as np

try:
    from src.hand_tracker import (
        DEFAULT_MIN_DETECTION_CONFIDENCE,
        DEFAULT_MIN_PRESENCE_CONFIDENCE,
        DEFAULT_MIN_TRACKING_CONFIDENCE,
        FINGER_EXTENDED_WRIST_RATIO,
        THUMB_OPEN_INDEX_RATIO,
        THUMB_OPEN_PINKY_RATIO,
        HandDetection,
        HandTracker,
    )
except ImportError:  # Support running directly via `python src/gesture_mouse.py`
    from hand_tracker import (
        DEFAULT_MIN_DETECTION_CONFIDENCE,
        DEFAULT_MIN_PRESENCE_CONFIDENCE,
        DEFAULT_MIN_TRACKING_CONFIDENCE,
        FINGER_EXTENDED_WRIST_RATIO,
        THUMB_OPEN_INDEX_RATIO,
        THUMB_OPEN_PINKY_RATIO,
        HandDetection,
        HandTracker,
    )

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_REDUCTION = 100
FRAME_REDUCTION_MARGIN = FRAME_REDUCTION

# Adaptive cursor smoothing (One Euro style velocity-adaptive EMA) & deadzone
DEADZONE = 3.0  # Minimum screen-pixel movement before updating cursor
MIN_SMOOTHING = 0.08  # Heavy smoothing when hand is stationary
MAX_SMOOTHING = 0.85  # Low-lag smoothing during rapid hand motion
VELOCITY_LOW = 60.0  # Screen px/s below which MIN_SMOOTHING applies
VELOCITY_HIGH = 1200.0  # Screen px/s above which MAX_SMOOTHING applies
VELOCITY_DERIVATIVE_CUTOFF = 1.0  # Velocity low-pass cutoff (Hz)

# 3D scale-normalized hysteresis thresholds (relative to palm_size = dist(0, 9))
CONNECT_THRESHOLD = 0.35
SEPARATE_THRESHOLD = 0.45
INDEX_MIDDLE_CONNECT_THRESHOLD = CONNECT_THRESHOLD
INDEX_MIDDLE_SEPARATE_THRESHOLD = SEPARATE_THRESHOLD
PINCH_CONNECT_THRESHOLD = 0.32
PINCH_SEPARATE_THRESHOLD = 0.42

# Fist / Open Palm hysteresis thresholds (wrist-to-tip / wrist-to-pip ratios)
FIST_EXIT_WRIST_RATIO = 1.24
PALM_EXIT_WRIST_RATIO = 1.06

# Tap & click timing
DOUBLE_CLICK_WINDOW = 0.45  # Seconds to detect a second tap for double-click
RIGHT_CLICK_COOLDOWN_SECONDS = 0.6  # Cooldown preventing repeated right clicks
GESTURE_DEBOUNCE_FRAMES = 2  # Consecutive frames to confirm right-click pinch
HAND_ABSENCE_RESET_SECONDS = 1.0

# Continuous smooth scroll configuration (Fist = Scroll Down, Open Palm = Scroll Up)
SCROLL_SPEED = 15.0  # Scroll steps per second accumulated continuously while held
SCROLL_DELAY = 0.04  # Minimum seconds between consecutive scroll wheel calls
SCROLL_INVERT = False  # Set True to flip Fist/Open Palm scroll directions

# MediaPipe confidence thresholds
MIN_DETECTION_CONFIDENCE = DEFAULT_MIN_DETECTION_CONFIDENCE
MIN_PRESENCE_CONFIDENCE = DEFAULT_MIN_PRESENCE_CONFIDENCE
MIN_TRACKING_CONFIDENCE = DEFAULT_MIN_TRACKING_CONFIDENCE


def _log(message: str) -> None:
    """Print an immediate status message to stdout."""
    print(message, flush=True)


class WaylandUnsupportedError(RuntimeError):
    """Raised when running on Wayland without an active Wayland input backend."""


class MouseBackend(Protocol):
    """Minimal OS mouse control interface."""

    name: str

    def screen_size(self) -> tuple[int, int]:
        """Return (width, height) of the active desktop in pixels."""

    def move_to(self, x: int, y: int) -> None:
        """Move the mouse cursor to absolute pixel coordinates (x, y)."""

    def click(self, clicks: int = 1) -> None:
        """Trigger `clicks` left mouse clicks at the current cursor position."""

    def right_click(self) -> None:
        """Trigger a right mouse click at the current cursor position."""

    def scroll(self, clicks: int) -> None:
        """Scroll vertically (positive = scroll up, negative = scroll down)."""

    def close(self) -> None:
        """Release backend resources."""


def detect_display_server(environ: Optional[Mapping[str, str]] = None) -> str:
    """Detect whether the current Linux session is running X11 or Wayland."""
    env = os.environ if environ is None else environ
    session_type = env.get("XDG_SESSION_TYPE", "").strip().lower()
    wayland_display = env.get("WAYLAND_DISPLAY", "").strip()
    x11_display = env.get("DISPLAY", "").strip()

    if session_type == "wayland" or (wayland_display and session_type != "x11"):
        return "wayland"
    if session_type == "x11" or x11_display:
        return "x11"
    return "unknown"


class PyAutoGUIBackend:
    """X11 mouse backend powered by PyAutoGUI."""

    name = "pyautogui (X11)"

    def __init__(self) -> None:
        if not os.environ.get("DISPLAY"):
            raise RuntimeError(
                "DISPLAY is not set. PyAutoGUI requires an active X11 display."
            )
        try:
            import pyautogui
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize PyAutoGUI for X11: {exc}. "
                "Verify python3-tk, python3-dev, and scrot are installed."
            ) from exc

        pyautogui.PAUSE = 0.0
        # Disable corner failsafe so mapping near (0, 0) never aborts tracking.
        pyautogui.FAILSAFE = False
        self._pyautogui = pyautogui
        width, height = pyautogui.size()
        self._screen_size = (max(1, int(width)), max(1, int(height)))

    def screen_size(self) -> tuple[int, int]:
        return self._screen_size

    def move_to(self, x: int, y: int) -> None:
        self._pyautogui.moveTo(x, y, _pause=False)

    def click(self, clicks: int = 1) -> None:
        if clicks == 2:
            self._pyautogui.doubleClick(_pause=False)
        else:
            self._pyautogui.click(clicks=clicks, _pause=False)

    def right_click(self) -> None:
        self._pyautogui.rightClick(_pause=False)

    def scroll(self, clicks: int) -> None:
        self._pyautogui.scroll(int(clicks), _pause=False)

    def close(self) -> None:
        return None


def _detect_wayland_screen_size(
    override: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    """Best-effort Wayland screen size discovery, defaulting to 1920x1080."""
    if override is not None:
        return (max(1, int(override[0])), max(1, int(override[1])))

    try:
        output = subprocess.check_output(
            ["wlr-randr"], text=True, stderr=subprocess.DEVNULL, timeout=1.5
        )
        for line in output.splitlines():
            line = line.strip()
            if "(current)" in line and "x" in line:
                dims = line.split()[0].split("x")
                if len(dims) == 2 and dims[0].isdigit() and dims[1].isdigit():
                    return (int(dims[0]), int(dims[1]))
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    if os.environ.get("DISPLAY"):
        try:
            import tkinter as tk

            root = tk.Tk()
            root.withdraw()
            w, h = root.winfo_screenwidth(), root.winfo_screenheight()
            root.destroy()
            if w > 0 and h > 0:
                return (int(w), int(h))
        except Exception:
            pass

    return (1920, 1080)


class UinputWaylandBackend:
    """Wayland-compatible virtual mouse backend using python-uinput (/dev/uinput)."""

    name = "python-uinput (Wayland)"

    def __init__(
        self, screen_size_override: Optional[tuple[int, int]] = None
    ) -> None:
        if not os.access("/dev/uinput", os.W_OK):
            raise PermissionError("/dev/uinput is not writable.")
        try:
            import uinput
        except ImportError as exc:
            raise ImportError("python-uinput is not installed.") from exc

        width, height = _detect_wayland_screen_size(screen_size_override)
        self._screen_size = (width, height)
        self._uinput = uinput
        self._device = uinput.Device(
            (
                uinput.ABS_X + (0, max(1, width - 1), 0, 0),
                uinput.ABS_Y + (0, max(1, height - 1), 0, 0),
                uinput.BTN_LEFT,
                uinput.BTN_RIGHT,
                uinput.REL_WHEEL,
            ),
            name="Virtual Gesture Mouse",
        )

    def screen_size(self) -> tuple[int, int]:
        return self._screen_size

    def move_to(self, x: int, y: int) -> None:
        self._device.emit(self._uinput.ABS_X, int(x), syn=False)
        self._device.emit(self._uinput.ABS_Y, int(y), syn=True)

    def click(self, clicks: int = 1) -> None:
        for idx in range(clicks):
            self._device.emit_click(self._uinput.BTN_LEFT)
            if idx + 1 < clicks:
                time.sleep(0.05)

    def right_click(self) -> None:
        self._device.emit_click(self._uinput.BTN_RIGHT)

    def scroll(self, clicks: int) -> None:
        self._device.emit(self._uinput.REL_WHEEL, int(clicks))

    def close(self) -> None:
        if hasattr(self._device, "destroy"):
            self._device.destroy()


def wayland_fallback_instructions() -> str:
    """Return actionable Linux compatibility guidance for Wayland sessions."""
    return (
        "Wayland session detected, and PyAutoGUI (X11/XTest) cannot reliably control\n"
        "native Wayland windows. Choose one of the following options:\n"
        "  1. Enable python-uinput (native Wayland virtual pointer):\n"
        "       pip install python-uinput\n"
        "       sudo modprobe uinput\n"
        "       sudo tee /etc/udev/rules.d/99-uinput.rules <<< "
        "'KERNEL==\"uinput\", MODE=\"0660\", GROUP=\"input\"'\n"
        "       sudo usermod -aG input \"$USER\"  # then log out and log back in\n"
        "  2. Or install ydotool and start its background daemon (`ydotoold`).\n"
        "  3. Or switch to an X11 desktop session (recommended for PyAutoGUI).\n"
        "  4. If XWayland is running (DISPLAY is set) and you only need XWayland\n"
        "     window control, re-run with `--allow-xwayland`."
    )


def select_mouse_backend(
    session_type: Optional[str] = None,
    allow_xwayland: bool = False,
    screen_size_override: Optional[tuple[int, int]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> MouseBackend:
    """Select an appropriate Linux mouse backend for X11 or Wayland."""
    env = os.environ if environ is None else environ
    detected = session_type or detect_display_server(env)

    if detected == "x11":
        return PyAutoGUIBackend()

    if detected == "wayland":
        if os.access("/dev/uinput", os.W_OK):
            try:
                return UinputWaylandBackend(screen_size_override)
            except ImportError:
                pass
        if allow_xwayland and env.get("DISPLAY"):
            _log(
                "[WARN] Wayland detected; using PyAutoGUI over XWayland "
                "(only XWayland windows may respond)."
            )
            backend = PyAutoGUIBackend()
            backend.name = "pyautogui (XWayland)"
            return backend
        raise WaylandUnsupportedError(wayland_fallback_instructions())

    raise RuntimeError(
        "Could not detect an active X11 or Wayland display server "
        "(DISPLAY and WAYLAND_DISPLAY are both unset)."
    )


def _update_hysteresis(
    active: bool,
    distance: float,
    connect_threshold: float,
    separate_threshold: float,
) -> bool:
    """Update a binary proximity state with a hysteresis deadband."""
    if active:
        return distance < separate_threshold
    return distance <= connect_threshold


class AdaptiveCursorFilter:
    """One Euro style velocity-adaptive exponential filter for 2D cursor coordinates."""

    def __init__(
        self,
        min_smoothing: float = MIN_SMOOTHING,
        max_smoothing: float = MAX_SMOOTHING,
        velocity_low: float = VELOCITY_LOW,
        velocity_high: float = VELOCITY_HIGH,
        d_cutoff: float = VELOCITY_DERIVATIVE_CUTOFF,
    ) -> None:
        if not (0.0 < min_smoothing <= max_smoothing <= 1.0):
            raise ValueError(
                "Expected 0.0 < min_smoothing <= max_smoothing <= 1.0, "
                f"got ({min_smoothing}, {max_smoothing})."
            )
        self.min_smoothing = min_smoothing
        self.max_smoothing = max_smoothing
        self.velocity_low = velocity_low
        self.velocity_high = max(velocity_high, velocity_low + 1e-6)
        self.d_cutoff = max(d_cutoff, 1e-3)

        self._x: Optional[float] = None
        self._y: Optional[float] = None
        self._vx: float = 0.0
        self._vy: float = 0.0
        self._last_time: Optional[float] = None
        self.last_alpha: float = min_smoothing

    def reset(self) -> None:
        """Clear filter state so the next update snaps directly to the target."""
        self._x = None
        self._y = None
        self._vx = 0.0
        self._vy = 0.0
        self._last_time = None
        self.last_alpha = self.min_smoothing

    def update(
        self, target_x: float, target_y: float, timestamp: float
    ) -> tuple[float, float]:
        """Filter raw screen coordinates `(target_x, target_y)` at `timestamp`."""
        if self._x is None or self._y is None or self._last_time is None:
            self._x = target_x
            self._y = target_y
            self._vx = 0.0
            self._vy = 0.0
            self._last_time = timestamp
            self.last_alpha = self.min_smoothing
            return (target_x, target_y)

        dt = max(timestamp - self._last_time, 1e-3)
        self._last_time = timestamp

        raw_vx = (target_x - self._x) / dt
        raw_vy = (target_y - self._y) / dt

        tau_d = 1.0 / (2.0 * math.pi * self.d_cutoff)
        d_alpha = 1.0 / (1.0 + (tau_d / dt))
        self._vx += d_alpha * (raw_vx - self._vx)
        self._vy += d_alpha * (raw_vy - self._vy)

        speed = math.hypot(self._vx, self._vy)
        ratio = min(
            1.0,
            max(0.0, (speed - self.velocity_low) / (self.velocity_high - self.velocity_low)),
        )
        alpha = self.min_smoothing + (self.max_smoothing - self.min_smoothing) * ratio
        self.last_alpha = alpha

        self._x += (target_x - self._x) * alpha
        self._y += (target_y - self._y) * alpha
        return (self._x, self._y)


@dataclass
class GestureMouseConfig:
    """Runtime configuration for Virtual Gesture Mouse."""

    camera_index: int = CAMERA_INDEX
    frame_width: int = FRAME_WIDTH
    frame_height: int = FRAME_HEIGHT
    frame_reduction: int = FRAME_REDUCTION
    deadzone: float = DEADZONE
    min_smoothing: float = MIN_SMOOTHING
    max_smoothing: float = MAX_SMOOTHING
    connect_threshold: float = CONNECT_THRESHOLD
    separate_threshold: float = SEPARATE_THRESHOLD
    pinch_connect_threshold: float = PINCH_CONNECT_THRESHOLD
    pinch_separate_threshold: float = PINCH_SEPARATE_THRESHOLD
    double_click_window: float = DOUBLE_CLICK_WINDOW
    right_click_cooldown: float = RIGHT_CLICK_COOLDOWN_SECONDS
    debounce_frames: int = GESTURE_DEBOUNCE_FRAMES
    scroll_speed: float = SCROLL_SPEED
    scroll_delay: float = SCROLL_DELAY
    scroll_invert: bool = SCROLL_INVERT
    min_detection_confidence: float = MIN_DETECTION_CONFIDENCE
    min_presence_confidence: float = MIN_PRESENCE_CONFIDENCE
    min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE
    allow_xwayland: bool = False
    screen_size_override: Optional[tuple[int, int]] = None


class GestureMouseController:
    """Translates 3D angle-invariant hand gestures into mouse actions."""

    def __init__(
        self,
        backend: MouseBackend,
        frame_width: int = FRAME_WIDTH,
        frame_height: int = FRAME_HEIGHT,
        frame_reduction: int = FRAME_REDUCTION,
        deadzone: float = DEADZONE,
        min_smoothing: float = MIN_SMOOTHING,
        max_smoothing: float = MAX_SMOOTHING,
        connect_threshold: float = CONNECT_THRESHOLD,
        separate_threshold: float = SEPARATE_THRESHOLD,
        pinch_connect_threshold: float = PINCH_CONNECT_THRESHOLD,
        pinch_separate_threshold: float = PINCH_SEPARATE_THRESHOLD,
        double_click_window: float = DOUBLE_CLICK_WINDOW,
        right_click_cooldown: float = RIGHT_CLICK_COOLDOWN_SECONDS,
        debounce_frames: int = GESTURE_DEBOUNCE_FRAMES,
        scroll_speed: float = SCROLL_SPEED,
        scroll_delay: float = SCROLL_DELAY,
        scroll_invert: bool = SCROLL_INVERT,
        clock: Callable[[], float] = time.monotonic,
        log_fn: Callable[[str], None] = _log,
    ) -> None:
        if frame_width <= 2 or frame_height <= 2:
            raise ValueError("Camera frame dimensions must be greater than 2x2.")
        if deadzone < 0.0:
            raise ValueError("deadzone must be non-negative.")
        if separate_threshold < connect_threshold:
            raise ValueError("separate_threshold must be >= connect_threshold.")
        if pinch_separate_threshold < pinch_connect_threshold:
            raise ValueError("pinch_separate_threshold must be >= pinch_connect_threshold.")
        if double_click_window <= 0.0:
            raise ValueError("double_click_window must be positive.")
        if right_click_cooldown < 0.0:
            raise ValueError("right_click_cooldown must be non-negative.")
        if debounce_frames < 1:
            raise ValueError("debounce_frames must be >= 1.")
        if scroll_speed <= 0.0:
            raise ValueError("scroll_speed must be positive.")
        if scroll_delay < 0.0:
            raise ValueError("scroll_delay must be non-negative.")

        self.backend = backend
        self.screen_width, self.screen_height = backend.screen_size()
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.margin_x = min(max(0, frame_reduction), (frame_width // 2) - 1)
        self.margin_y = min(max(0, frame_reduction), (frame_height // 2) - 1)
        self.deadzone = deadzone
        self.connect_threshold = connect_threshold
        self.separate_threshold = separate_threshold
        self.pinch_connect_threshold = pinch_connect_threshold
        self.pinch_separate_threshold = pinch_separate_threshold
        self.double_click_window = double_click_window
        self.right_click_cooldown = right_click_cooldown
        self.debounce_frames = debounce_frames
        self.scroll_speed = scroll_speed
        self.scroll_delay = scroll_delay
        self.scroll_invert = scroll_invert
        self._clock = clock
        self._log = log_fn

        self.cursor_filter = AdaptiveCursorFilter(
            min_smoothing=min_smoothing,
            max_smoothing=max_smoothing,
        )
        self._last_sent_pos: Optional[tuple[int, int]] = None
        self._last_hand_seen_time: Optional[float] = None
        self._active_mode: Optional[str] = None

        # Index + Middle V-shape -> tap-together state machine
        self._index_middle_connected: bool = False
        self._v_shape_armed: bool = False
        self._tap_count: int = 0
        self._first_tap_time: Optional[float] = None

        # Fist / Open Palm hysteresis + continuous float scroll accumulator
        self._fist_active: bool = False
        self._palm_active: bool = False
        self._scroll_mode: Optional[str] = None
        self._scroll_last_time: Optional[float] = None
        self._scroll_last_emit_time: float = -scroll_delay - 1.0
        self._scroll_accum: float = 0.0
        self._scroll_logged: bool = False

        # Thumb + Middle right-click pinch state
        self._right_pinched: bool = False
        self._right_click_latched: bool = False
        self._right_pinch_frames: int = 0
        self._last_right_click_time: float = -right_click_cooldown - 1.0

    def map_to_screen(self, frame_x: float, frame_y: float) -> tuple[float, float]:
        """Map camera pixel coords within reduction margins to full screen coords."""
        x_min, x_max = self.margin_x, self.frame_width - self.margin_x
        y_min, y_max = self.margin_y, self.frame_height - self.margin_y
        mapped_x = float(
            np.interp(frame_x, (x_min, x_max), (0.0, float(self.screen_width - 1)))
        )
        mapped_y = float(
            np.interp(frame_y, (y_min, y_max), (0.0, float(self.screen_height - 1)))
        )
        return mapped_x, mapped_y

    def _move_cursor_smooth(
        self, frame_x: float, frame_y: float, now: float
    ) -> None:
        target_x, target_y = self.map_to_screen(frame_x, frame_y)
        filtered_x, filtered_y = self.cursor_filter.update(target_x, target_y, now)

        clamped_x = float(np.clip(filtered_x, 0.0, float(self.screen_width - 1)))
        clamped_y = float(np.clip(filtered_y, 0.0, float(self.screen_height - 1)))

        if self._last_sent_pos is not None:
            dist = math.hypot(
                clamped_x - self._last_sent_pos[0],
                clamped_y - self._last_sent_pos[1],
            )
            if dist < self.deadzone:
                return

        next_pos = (int(round(clamped_x)), int(round(clamped_y)))
        if next_pos != self._last_sent_pos:
            self.backend.move_to(next_pos[0], next_pos[1])
            self._last_sent_pos = next_pos

    def _reset_tap_state(self) -> None:
        self._index_middle_connected = False
        self._v_shape_armed = False
        self._tap_count = 0
        self._first_tap_time = None

    def _reset_scroll_state(self) -> None:
        self._scroll_mode = None
        self._scroll_last_time = None
        self._scroll_accum = 0.0
        self._scroll_logged = False

    def _reset_right_pinch_state(self) -> None:
        self._right_pinched = False
        self._right_click_latched = False
        self._right_pinch_frames = 0

    def _expire_pending_tap(self, now: float) -> bool:
        """Fire Single Click if the tap window elapsed without a second tap."""
        if (
            self._tap_count == 1
            and self._first_tap_time is not None
            and (now - self._first_tap_time) > self.double_click_window
        ):
            self._tap_count = 0
            self._first_tap_time = None
            self.backend.click(clicks=1)
            self._log("Single Click")
            return True
        return False

    def _update_fist_hysteresis(self, detection: HandDetection) -> bool:
        """Check Fist (0 fingers up) with hysteresis to avoid boundary flicker."""
        if detection.is_fist:
            self._fist_active = True
            return True

        if not self._fist_active:
            return False

        assert detection.finger_wrist_ratios is not None
        assert detection.thumb_pinky_ratio is not None
        assert detection.thumb_index_ratio is not None
        fingers_stay_curled = all(
            r <= FIST_EXIT_WRIST_RATIO for r in detection.finger_wrist_ratios
        )
        thumb_stays_closed = (
            detection.thumb_pinky_ratio <= (THUMB_OPEN_PINKY_RATIO + 0.05)
            or detection.thumb_index_ratio <= (THUMB_OPEN_INDEX_RATIO + 0.07)
        )
        self._fist_active = fingers_stay_curled and thumb_stays_closed
        return self._fist_active

    def _update_palm_hysteresis(self, detection: HandDetection) -> bool:
        """Check Open Palm (5 fingers up) with hysteresis to avoid tremor flicker."""
        if detection.is_open_palm:
            self._palm_active = True
            return True

        if not self._palm_active:
            return False

        assert detection.finger_wrist_ratios is not None
        assert detection.thumb_pinky_ratio is not None
        assert detection.thumb_index_ratio is not None
        fingers_stay_open = all(
            r >= PALM_EXIT_WRIST_RATIO for r in detection.finger_wrist_ratios
        )
        thumb_stays_open = (
            detection.thumb_pinky_ratio >= (THUMB_OPEN_PINKY_RATIO - 0.09)
            and detection.thumb_index_ratio >= (THUMB_OPEN_INDEX_RATIO - 0.07)
        )
        self._palm_active = fingers_stay_open and thumb_stays_open
        return self._palm_active

    def _handle_continuous_scroll(
        self, mode: str, direction: int, now: float
    ) -> str:
        """Accumulate smooth continuous scroll steps while Fist or Open Palm is held."""
        if self._scroll_mode != mode or self._scroll_last_time is None:
            self._scroll_mode = mode
            self._scroll_last_time = now
            self._scroll_last_emit_time = now
            self._scroll_accum = 0.0
            self._scroll_logged = False
            self._active_mode = mode
            return f"{mode}_start"

        dt = min(max(now - self._scroll_last_time, 0.0), 0.25)
        self._scroll_last_time = now
        self._scroll_accum += self.scroll_speed * dt

        if (now - self._scroll_last_emit_time) < self.scroll_delay:
            return f"{mode}_waiting"

        steps = int(self._scroll_accum)
        if steps <= 0:
            return f"{mode}_accumulating"

        self._scroll_accum -= steps
        self._scroll_last_emit_time = now
        signed_steps = (-direction if self.scroll_invert else direction) * steps
        self.backend.scroll(signed_steps)

        if not self._scroll_logged:
            self._log("Scroll Up" if signed_steps > 0 else "Scroll Down")
            self._scroll_logged = True
        return mode

    def _handle_right_click(self, now: float) -> str:
        self._right_pinch_frames += 1
        if self._right_pinch_frames < self.debounce_frames:
            return "right_pinch_debouncing"
        if self._right_click_latched:
            return "right_pinch_held"
        if (now - self._last_right_click_time) < self.right_click_cooldown:
            return "right_click_cooldown"

        self.backend.right_click()
        self._last_right_click_time = now
        self._right_click_latched = True
        self._log("Right Click")
        return "right_click"

    def _handle_index_middle_pose(
        self, detection: HandDetection, now: float
    ) -> str:
        assert detection.index_middle_distance is not None
        assert detection.two_finger_midpoint is not None
        dist = detection.index_middle_distance
        was_connected = self._index_middle_connected
        self._index_middle_connected = _update_hysteresis(
            was_connected, dist, self.connect_threshold, self.separate_threshold
        )

        # V-shape -> connected transition registers a tap.
        if not was_connected and self._index_middle_connected and self._v_shape_armed:
            self._v_shape_armed = False
            if self._tap_count == 0:
                self._tap_count = 1
                self._first_tap_time = now
                self._active_mode = "tap_pending"
                return "tap_pending"

            assert self._first_tap_time is not None
            if (now - self._first_tap_time) <= self.double_click_window:
                self._tap_count = 0
                self._first_tap_time = None
                self.backend.click(clicks=2)
                self._log("Double Click")
                self._active_mode = "double_click"
                return "double_click"

        if not self._index_middle_connected:
            if dist >= self.separate_threshold:
                self._v_shape_armed = True
            self._active_mode = "v_shape"
            return "v_shape"

        # Hold cursor steady during the double-click window so single clicks land on target.
        if self._tap_count == 1:
            return "tap_pending"

        mid_x, mid_y = detection.two_finger_midpoint
        self._move_cursor_smooth(mid_x, mid_y, now=now)
        if self._active_mode != "move":
            self._log("Move")
            self._active_mode = "move"
        return "move"

    def process_detection(
        self, detection: Optional[HandDetection]
    ) -> Optional[str]:
        """Process one frame's HandDetection and execute the corresponding action."""
        now = self._clock()
        if self._expire_pending_tap(now):
            if detection is None:
                self._fist_active = False
                self._palm_active = False
                self._reset_scroll_state()
                self._reset_right_pinch_state()
                self._reset_tap_state()
            elif (
                detection.is_two_fingers_up
                and detection.index_middle_distance is not None
                and detection.index_middle_distance >= self.separate_threshold
            ):
                self._index_middle_connected = False
                self._v_shape_armed = True
            return "single_click"

        if detection is None:
            self._fist_active = False
            self._palm_active = False
            self._reset_scroll_state()
            self._reset_right_pinch_state()
            self._index_middle_connected = False
            self._v_shape_armed = False
            self._active_mode = None
            if (
                self._last_hand_seen_time is not None
                and (now - self._last_hand_seen_time) >= HAND_ABSENCE_RESET_SECONDS
            ):
                self.cursor_filter.reset()
                self._last_sent_pos = None
            return None

        self._last_hand_seen_time = now

        # 1. Fist (0 fingers) -> Continuous Scroll Down (with hysteresis)
        if not self._palm_active and self._update_fist_hysteresis(detection):
            self._palm_active = False
            self._reset_tap_state()
            self._reset_right_pinch_state()
            return self._handle_continuous_scroll("scroll_down", -1, now)
        self._fist_active = False

        # 2. Open Palm (5 fingers) -> Continuous Scroll Up (with hysteresis)
        if self._update_palm_hysteresis(detection):
            self._reset_tap_state()
            self._reset_right_pinch_state()
            return self._handle_continuous_scroll("scroll_up", +1, now)
        self._palm_active = False
        self._reset_scroll_state()

        # 3. Right Click: Thumb + Middle 3D pinch with Index extended
        assert detection.thumb_index_distance is not None
        assert detection.thumb_middle_distance is not None
        d_ti = detection.thumb_index_distance
        d_tm = detection.thumb_middle_distance

        self._right_pinched = _update_hysteresis(
            self._right_pinched,
            d_tm,
            self.pinch_connect_threshold,
            self.pinch_separate_threshold,
        )
        index_extended_and_clear = (
            detection.fingers[1] == 1 and d_ti >= self.pinch_separate_threshold
        )
        if self._right_pinched and index_extended_and_clear:
            self._reset_tap_state()
            self._active_mode = "right_click"
            return self._handle_right_click(now)
        self._reset_right_pinch_state()

        # 4. Cursor Move & Left Tap: Index + Middle extended (Ring & Pinky curled)
        if detection.is_two_fingers_up:
            return self._handle_index_middle_pose(detection, now)

        self._index_middle_connected = False
        self._v_shape_armed = False
        self._active_mode = "idle"
        return "idle"


class _TerminalHotkeyWatcher:
    """Non-blocking terminal hotkey listener ('q' or Esc) preserving Ctrl+C."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old_attrs: Optional[list[Any]] = None

    def __enter__(self) -> _TerminalHotkeyWatcher:
        if sys.stdin is not None and sys.stdin.isatty():
            try:
                fd = sys.stdin.fileno()
                self._old_attrs = tty.tcgetattr(fd)
                tty.setcbreak(fd)
                self._fd = fd
            except (OSError, termios.error):
                self._fd = None
                self._old_attrs = None
        return self

    def should_quit(self) -> bool:
        """Return True if user pressed 'q', 'Q', or plain Esc in the terminal."""
        if self._fd is None:
            return False
        try:
            readable, _, _ = select.select([self._fd], [], [], 0)
            if not readable:
                return False
            ch = os.read(self._fd, 1)
            if ch in (b"q", b"Q", b"\x03"):
                return True
            if ch == b"\x1b":
                more, _, _ = select.select([self._fd], [], [], 0.01)
                if not more:
                    return True
                while select.select([self._fd], [], [], 0)[0]:
                    os.read(self._fd, 64)
        except OSError:
            return False
        return False

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except (OSError, termios.error):
                pass
            self._fd = None
            self._old_attrs = None


def open_webcam(
    camera_index: int, frame_width: int, frame_height: int
) -> cv2.VideoCapture:
    """Open the webcam silently without creating any display window."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Unable to open webcam at index {camera_index}. "
            "Check that a camera is connected and your user belongs to the "
            "`video` group (`sudo usermod -aG video $USER`)."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def run(config: GestureMouseConfig) -> int:
    """Run the headless Virtual Gesture Mouse tracking loop."""
    session_type = detect_display_server()
    _log(f"Detected Linux session: {session_type.upper()}")

    try:
        backend = select_mouse_backend(
            session_type=session_type,
            allow_xwayland=config.allow_xwayland,
            screen_size_override=config.screen_size_override,
        )
    except WaylandUnsupportedError as exc:
        _log(f"[ERROR] {exc}")
        return 1
    except Exception as exc:
        _log(f"[ERROR] {exc}")
        return 1

    screen_w, screen_h = backend.screen_size()
    _log(f"Using mouse backend: {backend.name} ({screen_w}x{screen_h})")

    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_event.set()

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    cap: Optional[cv2.VideoCapture] = None
    tracker: Optional[HandTracker] = None

    try:
        cap = open_webcam(
            config.camera_index, config.frame_width, config.frame_height
        )
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or config.frame_width
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or config.frame_height

        tracker = HandTracker(
            max_num_hands=1,
            min_detection_confidence=config.min_detection_confidence,
            min_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            flip_horizontal=True,
        )
        controller = GestureMouseController(
            backend=backend,
            frame_width=actual_w,
            frame_height=actual_h,
            frame_reduction=config.frame_reduction,
            deadzone=config.deadzone,
            min_smoothing=config.min_smoothing,
            max_smoothing=config.max_smoothing,
            connect_threshold=config.connect_threshold,
            separate_threshold=config.separate_threshold,
            pinch_connect_threshold=config.pinch_connect_threshold,
            pinch_separate_threshold=config.pinch_separate_threshold,
            double_click_window=config.double_click_window,
            right_click_cooldown=config.right_click_cooldown,
            debounce_frames=config.debounce_frames,
            scroll_speed=config.scroll_speed,
            scroll_delay=config.scroll_delay,
            scroll_invert=config.scroll_invert,
        )

        _log(
            f"Tracking Started (camera={config.camera_index}, "
            f"frame={actual_w}x{actual_h}, margin={config.frame_reduction}px, "
            f"deadzone={config.deadzone}px, scroll_speed={config.scroll_speed}). "
            "Press 'q', Esc, or Ctrl+C to exit."
        )

        consecutive_failures = 0
        with _TerminalHotkeyWatcher() as hotkeys:
            while not stop_event.is_set():
                if hotkeys.should_quit():
                    break

                ok, frame = cap.read()
                if not ok:
                    consecutive_failures += 1
                    if consecutive_failures >= 300:
                        _log("[ERROR] Webcam stream lost after repeated read failures.")
                        return 1
                    continue

                consecutive_failures = 0
                ts_ms = int(time.monotonic() * 1000)
                _, detection = tracker.process_frame(frame, timestamp_ms=ts_ms)
                controller.process_detection(detection)

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        _log(f"[ERROR] {exc}")
        return 1
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        backend.close()
        _log("Tracking Stopped. Camera released cleanly.")

    return 0


def parse_args(argv: Optional[list[str]] = None) -> GestureMouseConfig:
    """Parse CLI arguments for Virtual Gesture Mouse."""
    parser = argparse.ArgumentParser(
        prog="gesture_mouse",
        description=(
            "Virtual Gesture Mouse — angle-invariant 3D MediaPipe hand gesture "
            "mouse controller for Linux (no preview window)."
        ),
    )
    parser.add_argument(
        "--camera", type=int, default=CAMERA_INDEX, help="Webcam device index."
    )
    parser.add_argument(
        "--width", type=int, default=FRAME_WIDTH, help="Capture width in pixels."
    )
    parser.add_argument(
        "--height", type=int, default=FRAME_HEIGHT, help="Capture height in pixels."
    )
    parser.add_argument(
        "--margin",
        type=int,
        default=FRAME_REDUCTION,
        help="Frame reduction margin in pixels.",
    )
    parser.add_argument(
        "--deadzone",
        type=float,
        default=DEADZONE,
        help="Screen-pixel deadzone threshold to suppress micro-jitter.",
    )
    parser.add_argument(
        "--min-smoothing",
        type=float,
        default=MIN_SMOOTHING,
        help="Minimum smoothing factor when hand is stationary in (0.0, 1.0].",
    )
    parser.add_argument(
        "--max-smoothing",
        type=float,
        default=MAX_SMOOTHING,
        help="Maximum smoothing factor during fast hand motion in (0.0, 1.0].",
    )
    parser.add_argument(
        "--double-click-window",
        type=float,
        default=DOUBLE_CLICK_WINDOW,
        help="Time window (seconds) for two taps to trigger a double left-click.",
    )
    parser.add_argument(
        "--right-click-cooldown",
        type=float,
        default=RIGHT_CLICK_COOLDOWN_SECONDS,
        help="Cooldown duration (seconds) between right-click pinches.",
    )
    parser.add_argument(
        "--scroll-speed",
        type=float,
        default=SCROLL_SPEED,
        help="Continuous scroll speed (wheel steps per second) for Fist/Palm.",
    )
    parser.add_argument(
        "--scroll-delay",
        type=float,
        default=SCROLL_DELAY,
        help="Minimum delay (seconds) between consecutive scroll wheel calls.",
    )
    parser.add_argument(
        "--scroll-invert",
        action="store_true",
        default=SCROLL_INVERT,
        help="Invert Fist/Open Palm scroll directions.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=MIN_DETECTION_CONFIDENCE,
        help="Minimum MediaPipe detection confidence in [0.0, 1.0].",
    )
    parser.add_argument(
        "--debounce",
        type=int,
        default=GESTURE_DEBOUNCE_FRAMES,
        help="Consecutive frames required before firing a right-click pinch.",
    )
    parser.add_argument(
        "--allow-xwayland",
        action="store_true",
        help="On Wayland, allow PyAutoGUI fallback via XWayland if DISPLAY is set.",
    )
    parser.add_argument(
        "--screen-width",
        type=int,
        default=None,
        help="Override screen width (useful with Wayland python-uinput).",
    )
    parser.add_argument(
        "--screen-height",
        type=int,
        default=None,
        help="Override screen height (useful with Wayland python-uinput).",
    )

    args = parser.parse_args(argv)
    screen_override = (
        (args.screen_width, args.screen_height)
        if args.screen_width and args.screen_height
        else None
    )
    return GestureMouseConfig(
        camera_index=args.camera,
        frame_width=args.width,
        frame_height=args.height,
        frame_reduction=args.margin,
        deadzone=args.deadzone,
        min_smoothing=args.min_smoothing,
        max_smoothing=args.max_smoothing,
        double_click_window=args.double_click_window,
        right_click_cooldown=args.right_click_cooldown,
        scroll_speed=args.scroll_speed,
        scroll_delay=args.scroll_delay,
        scroll_invert=args.scroll_invert,
        min_detection_confidence=args.confidence,
        min_presence_confidence=args.confidence,
        min_tracking_confidence=args.confidence,
        debounce_frames=args.debounce,
        allow_xwayland=args.allow_xwayland,
        screen_size_override=screen_override,
    )


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    config = parse_args(argv)
    return run(config)


if __name__ == "__main__":
    raise SystemExit(main())
