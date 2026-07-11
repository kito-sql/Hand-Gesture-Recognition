"""
gesture_engine.py
=================
Background gesture-detection engine for a Raspberry Pi kiosk.

- Captures frames from the default webcam using OpenCV.
- Uses MediaPipe Hands to track a single hand (supports tilted / downward palms).
- Applies Exponential Moving Average (EMA) smoothing to eliminate jitter.
- Detects CLICK/PINCH and SWIPE_LEFT/SWIPE_RIGHT gestures.
- Broadcasts real-time JSON (cursor + all 21 landmarks) over WebSocket (localhost:8765).
  The overlay.py process reads this to render the hand skeleton over the kiosk UI.

No GUI / cv2.imshow — fully headless.

MediaPipe compatibility
-----------------------
  < 0.10  →  mp.solutions.hands  (legacy API, model_complexity=1 for accuracy)
  >= 0.10 →  mediapipe.tasks     (Tasks API, auto-downloads model on first run)

Dependencies:
    pip install opencv-python mediapipe websockets

Usage:
    python gesture_engine.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import platform
import subprocess
import threading
import time
import sys
import urllib.request
from collections import deque
from typing import List, Optional

import cv2
cv2.setNumThreads(2)
import numpy as np

import depth_metrics

# ===========================================================================
# ── MediaPipe API Detection ───────────────────────────────────────────────
# ===========================================================================

try:
    import mediapipe as mp

    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        _USE_TASKS_API = False
        _hands_mod = mp.solutions.hands
        _api_label = "legacy solutions API"
    else:
        raise AttributeError("solutions namespace missing")

except AttributeError:
    try:
        import mediapipe as mp
        _USE_TASKS_API = True
        _api_label = "Tasks API (0.10+)"
    except ImportError as exc:
        raise SystemExit(
            f"mediapipe import failed: {exc}\n"
            "Install with:  pip install mediapipe"
        ) from exc

except ModuleNotFoundError as exc:
    raise SystemExit(
        f"mediapipe is not installed: {exc}\n"
        "Install with:  pip install mediapipe"
    ) from exc

import websockets

# ===========================================================================
# ── Logging ───────────────────────────────────────────────────────────────
# ===========================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("gesture_engine")
log.info("MediaPipe: %s", _api_label)

# ===========================================================================
# ── pynput — OS mouse control (optional) ─────────────────────────────────
# ===========================================================================

try:
    from pynput.mouse import Button as _Button, Controller as _MouseController
    _PYNPUT_AVAILABLE = True
    log.info("pynput available — OS mouse control enabled.")
except ImportError:
    _PYNPUT_AVAILABLE = False
    _Button          = None   # type: ignore[assignment]
    _MouseController = None   # type: ignore[assignment]
    log.warning(
        "pynput not installed — OS cursor/click injection disabled.\n"
        "  Install with:  pip install pynput"
    )

# ===========================================================================
# ── CONFIGURATION ─────────────────────────────────────────────────────────
# ===========================================================================

# ── Display Orientation / Auto-Detection ──────────────────────────────────────
# Fallback orientation if dynamic OS detection fails.
DISPLAY_ORIENTATION: str = "portrait"
_BASE_SHORT: int = 1080
_BASE_LONG:  int = 1920

# ── Camera Hardware ─────────────────────────────────────────────────────────
CAMERA_INDEX:  int = 0
CAMERA_WIDTH:  int = 640
CAMERA_HEIGHT: int = 480
TARGET_FPS:    int = 60
CAMERA_ROTATION: int = 0

# ── Camera Ergonomic Margins (Phase 2) ──────────────────────────────────────
# Defines the maximum percentage of the camera's field of view to use for 
# cursor movement (0.0 to 1.0). 
# - A smaller number means a FASTER cursor (less hand movement required).
# - A larger number means a SLOWER, more precise cursor.
# - Do NOT use 1.0, or you will have to reach the extreme edges of the camera 
#   where hand tracking is unreliable. A value of 0.80 leaves a 10% deadzone 
#   on each side.

CAMERA_MARGINS = {
    "landscape": {
        "x": 0.80,  # 80% of width (leaves a safe cushion, prevents clipping)
        "y": 0.60   # 60% of height (comfortable vertical reach)
    },
    "portrait": {
        "x": 0.50,  # 50% of width (slower, highly precise horizontal movement)
        "y": 0.80   # 80% of height (safe cushion for reaching top/bottom)
    }
}

def _detect_linux_geometry() -> tuple:
    """
    Parse ``xrandr --verbose`` to get the connected display's active resolution
    AND rotation.  Returns (width, height, rotation_degrees) on success,
    or (0, 0, 0) on failure.

    xrandr --verbose reports the active mode dimensions ALREADY swapped when
    the display is rotated (e.g. a 1920x1080 panel in "left" rotation appears
    as 1080x1920).  The rotation keyword is on the same "connected" line:
        HDMI-1 connected primary 720x1280+0+0 (0x45) left (...)

    Rotation keyword  → angle
        normal        →   0
        left          →  90   (CCW from panel default → content rotated 90 CW)
        inverted      → 180
        right         → -90   (CW from panel default → content rotated 90 CCW)

    Works on DietPi / Raspberry Pi OS with X11 or XWayland.
    """
    if platform.system() == "Windows":
        return 0, 0, 0
    try:
        env = dict(os.environ)
        env.setdefault("DISPLAY", ":0")
        r = subprocess.run(
            ["xrandr", "--verbose"],
            capture_output=True, text=True, timeout=3, env=env,
        )
        _ROTATION_MAP = {
            "normal":   0,
            "left":    90,
            "inverted": 180,
            "right":   -90,
        }
        for line in r.stdout.splitlines():
            if " connected" not in line:
                continue
            # Parse geometry token: "720x1280+0+0" or "1280x720+0+0"
            w, h = 0, 0
            for token in line.split():
                if "x" in token and "+" in token:
                    res = token.split("+")[0]
                    parts = res.split("x")
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        w, h = int(parts[0]), int(parts[1])
                        break
            # Parse rotation keyword on the same line
            rotation = 0
            for kw, angle in _ROTATION_MAP.items():
                # Match whole word only — "normal" must not match "(normal"
                if f" {kw} " in f" {line} ":
                    rotation = angle
                    break
            if w > 0 and h > 0:
                return w, h, rotation
    except Exception:
        pass
    return 0, 0, 0


class _SimpleEMA:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.val = None
    def update(self, new_val: float) -> float:
        if self.val is None:
            self.val = new_val
        else:
            self.val = self.alpha * new_val + (1.0 - self.alpha) * self.val
        return self.val


class DisplayManager:
    """
    Centralized geometry manager.

    Geometry source of truth (in priority order):
      1. overlay.py pushes Qt-verified geometry via set_external_geometry()
         (authoritative on all platforms).  Rotation is re-detected from xrandr
         on every geometry push so live display-rotation changes are handled.
      2. On Linux, _detect_linux_geometry() queries xrandr at startup for both
         resolution AND rotation so the engine starts correctly.
      3. On Windows, update() polls via GetSystemMetrics for local dev/testing.
         Rotation is always 0 on Windows (dev machines are not rotated).
      4. DISPLAY_ORIENTATION / _BASE_* constants are the last-resort fallback.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self.rotation: int = 0   # degrees: 0, 90, -90, or 180 — auto-detected

        # ── Step 1: static fallback (safe non-zero placeholder) ────────────
        if DISPLAY_ORIENTATION == "portrait":
            self.target_width, self.target_height = _BASE_SHORT, _BASE_LONG
            self.rotation = 90
        else:
            self.target_width, self.target_height = _BASE_LONG, _BASE_SHORT
            self.rotation = 0

        # ── Step 2: Linux auto-detection via xrandr ───────────────────────────
        # xrandr --verbose returns ALREADY-SWAPPED dimensions when the display
        # is rotated (e.g. "720x1280" for a 1280x720 panel rotated "left").
        # We take those swapped dimensions directly as target_width/height, and
        # store the rotation angle so GestureProcessor can rotate camera coords.
        if platform.system() != "Windows":
            xr_w, xr_h, xr_rot = _detect_linux_geometry()
            if xr_w > 0 and xr_h > 0:
                self.target_width  = xr_w
                self.target_height = xr_h
                self.rotation      = xr_rot
                log.info(
                    "Display detected via xrandr: %dx%d  rotation=%d°",
                    xr_w, xr_h, xr_rot,
                )
            else:
                log.warning(
                    "xrandr detection failed — using static fallback %dx%d. "
                    "overlay.py will push the correct geometry on connect.",
                    self.target_width, self.target_height,
                )

        self.active_x_min: float = 0.0
        self.active_x_max: float = 1.0
        self.active_y_min: float = 0.0
        self.active_y_max: float = 1.0
        self.scale_x: float = 0.0
        self.scale_y: float = 0.0
        self._base_ax_range: float = 1.0
        self._base_ay_range: float = 1.0
        
        self._bound_emas = {
            'xmin': _SimpleEMA(0.25),
            'xmax': _SimpleEMA(0.25),
            'ymin': _SimpleEMA(0.25),
            'ymax': _SimpleEMA(0.25),
        }
        self._recompute_margins()

    def _recompute_margins(self) -> None:
        """Shared math: derive symmetric active-region bounds from the
        current target_width/target_height. Called any time geometry changes,
        from whichever source (Windows polling or overlay.py's push)."""
        if self.target_width == 0 or self.target_height == 0:
            return

        orientation = "landscape" if self.target_width > self.target_height else "portrait"
        margins = CAMERA_MARGINS.get(orientation, CAMERA_MARGINS["landscape"])

        _ax_range = margins["x"]
        
        # ── DYNAMIC ASPECT RATIO ADAPTATION ──
        # Computes Y margin to perfectly match the display's aspect ratio.
        # This guarantees 1:1 physical-to-screen movement (isotropic scaling)
        # without stretching, on any display or orientation.
        _ay_range = (_ax_range * CAMERA_WIDTH * self.target_height) / (CAMERA_HEIGHT * self.target_width)
        
        # If the requested Y margin exceeds the camera's FOV (e.g. very tall screen),
        # clamp it and shrink the X margin instead to maintain perfect proportions.
        if _ay_range > 0.95:
            _ay_range = 0.95
            _ax_range = (_ay_range * CAMERA_HEIGHT * self.target_width) / (CAMERA_WIDTH * self.target_height)

        # Bounds are always derived symmetrically from the margin — the
        # margin is a WIDTH around center, never a raw max. Keeping this in
        # one helper prevents the classic bug where a margin value gets used
        # directly as a one-sided max, silently pushing the whole deadzone
        # onto one edge.
        with self._lock:
            self._base_ax_range = _ax_range
            self._base_ay_range = _ay_range
            self.active_x_min = round((1.0 - _ax_range) / 2, 4)
            self.active_x_max = round(1.0 - self.active_x_min, 4)
            self.active_y_min = round((1.0 - _ay_range) / 2, 4)
            self.active_y_max = round(1.0 - self.active_y_min, 4)

            self.scale_x = round(self.target_width  / _ax_range, 2) if _ax_range else 0.0
            self.scale_y = round(self.target_height / _ay_range, 2) if _ay_range else 0.0

        log.info(f"Geometry Update: {orientation.upper()} {self.target_width}x{self.target_height}")
        log.info(f" -> Camera Size: {CAMERA_WIDTH}x{CAMERA_HEIGHT}")
        log.info(f" -> Active Margins: X={_ax_range:.2f}, Y={_ay_range:.2f}")
        log.info(f" -> Active Min/Max: X[{self.active_x_min:.3f}, {self.active_x_max:.3f}], Y[{self.active_y_min:.3f}, {self.active_y_max:.3f}]")
        log.info(f" -> Engine Scales: scale_x={self.scale_x}, scale_y={self.scale_y}")

    def get_snapshot(self) -> dict:
        with self._lock:
            return {
                'active_x_min': self.active_x_min,
                'active_x_max': self.active_x_max,
                'active_y_min': self.active_y_min,
                'active_y_max': self.active_y_max,
                'target_width': self.target_width,
                'target_height': self.target_height,
                'scale_x': self.scale_x,
                'scale_y': self.scale_y,
                'rotation': self.rotation
            }

    def get_depth_adjusted_bounds(self, hand_size: float, ref_size: float) -> dict:
        """
        Dynamically adjusts the active tracking bounds based on hand depth.
        Window always centered at (0.5, 0.5) — no recentering drift.
        Bounds are smoothed via EMA to prevent jitter.
        """
        with self._lock:
            # Flip the z-ratio: close (large size) = large z, far (small size) = small z
            z = hand_size / max(0.001, ref_size)
            
            # Clamp window size: expand when close, shrink when far
            ax = max(0.3, min(1.0, self._base_ax_range * z))
            ay = max(0.3, min(1.0, self._base_ay_range * z))
            
            # Fixed center at (0.5, 0.5) — no rubber-band recentering
            raw_xmin = 0.5 - ax / 2.0
            raw_xmax = 0.5 + ax / 2.0
            raw_ymin = 0.5 - ay / 2.0
            raw_ymax = 0.5 + ay / 2.0
            
            # Bounds Smoothing / Hysteresis
            return {
                'active_x_min': self._bound_emas['xmin'].update(raw_xmin),
                'active_x_max': self._bound_emas['xmax'].update(raw_xmax),
                'active_y_min': self._bound_emas['ymin'].update(raw_ymin),
                'active_y_max': self._bound_emas['ymax'].update(raw_ymax),
                'target_width': self.target_width,
                'target_height': self.target_height
            }

    def set_external_geometry(self, w: int, h: int) -> bool:
        """
        Authoritative geometry push from overlay.py (Qt-verified — correct on
        Linux/X11/Wayland). This is the PRIMARY path on the Raspberry Pi kiosk.

        Also re-queries xrandr for the current rotation so that a live display
        rotation (e.g. user rotates the screen while the kiosk is running) is
        picked up immediately without restarting the engine.

        Returns True if geometry or rotation actually changed.
        """
        if w <= 0 or h <= 0:
            return False

        # Re-detect rotation from the live xrandr state every time the overlay
        # pushes geometry (i.e. on connect and on every screen-geometry change).
        # This is cheap (one subprocess call) and is the single place where
        # rotation can be updated at runtime without a restart.
        new_rotation = self.rotation
        if platform.system() != "Windows":
            _, _, xr_rot = _detect_linux_geometry()
            new_rotation = xr_rot
            
            # Wayland (e.g. Raspberry Pi OS Bookworm) often reports rotation=0 
            # via xrandr even when physically rotated. If the overlay pushes a 
            # portrait geometry but xrandr says 0, infer 90 degrees.
            if new_rotation == 0 and h > w:
                new_rotation = 90
            
            # If we still resolved 0, but the current rotation is already set 
            # to 90 (e.g. via DISPLAY_ORIENTATION fallback), preserve the fallback.
            if new_rotation == 0 and self.rotation != 0:
                new_rotation = self.rotation

        # XWayland handles display rotation by presenting an un-rotated virtual
        # root window (e.g. 1920x1080) to X11 applications and rotating the 
        # output at the compositor level. We MUST use these virtual dimensions
        # directly so pynput/xdotool clicks align with the system cursor.
        # (Do not swap w and h here).

        # xrandr already reports swapped dimensions when the display is rotated,
        # so w/h from the overlay are the "visual" dims — use them directly.
        changed = False
        with self._lock:
            if w != self.target_width or h != self.target_height or new_rotation != self.rotation:
                changed = True
                
                if new_rotation != self.rotation:
                    log.info("Display rotation changed: %d°", new_rotation)
                
                self.target_width  = w
                self.target_height = h
                self.rotation      = new_rotation

        if changed:
            self._recompute_margins()
        return changed

    def update(self) -> bool:
        """
        Windows-only convenience path (e.g. local dev/testing off-Pi).
        Returns True if geometry changed. Guaranteed no-op on any non-Windows
        platform — it will NOT overwrite geometry pushed by overlay.py with
        a hardcoded fallback; it simply does nothing.
        """
        if platform.system() != "Windows":
            return False

        with self._lock:
            prev_w, prev_h = self.target_width, self.target_height

        w, h = 0, 0
        try:
            import ctypes
            user32 = ctypes.windll.user32
            # SM_CXSCREEN / SM_CYSCREEN — the PRIMARY monitor only.
            # (Deliberately not SM_CXVIRTUALSCREEN/SM_CYVIRTUALSCREEN: on a
            # multi-monitor dev box those report the bounding box of ALL
            # monitors combined, which inflates target_width and reproduces
            # this exact "can't reach the true right edge" bug on Windows too.)
            w = user32.GetSystemMetrics(0)
            h = user32.GetSystemMetrics(1)
        except Exception:
            pass

        if w == 0 or h == 0:
            # Detection failed this cycle — keep the last known-good geometry
            # rather than resetting to a static, possibly-wrong fallback.
            return False

        new_rotation = 90 if h > w else 0

        with self._lock:
            if w == prev_w and h == prev_h and new_rotation == self.rotation:
                return False

            self.target_width = w
            self.target_height = h
            self.rotation = new_rotation
        self._recompute_margins()
        return True

display_manager = DisplayManager()


# ── Cursor Smoothing — One Euro Filter ────────────────────────────────────────────
# Adaptive low-pass filter: still positions get heavy smoothing, fast
# movements pass through with minimal lag.
# Ref: Casiez et al., "1€ Filter", CHI 2012.
#
# Tuned for Index Finger Tip (LM8).
#
#   OEF_MIN_CUTOFF  — Hz. Lower → smoother at rest, less micro-jitter.
#   OEF_BETA        — speed coeff. Higher → snappier tracking on fast moves.
#
OEF_MIN_CUTOFF: float = 0.4   # lower = highly stable at rest (great for dwell aiming)
OEF_BETA:       float = 5.0    # higher = snaps instantly to fast hand movements
OEF_D_CUTOFF:   float = 1.0    # Hz — derivative filter (rarely needs changing)

# ── Overlay landmark smoothing ────────────────────────────────────────────
# Gentle EMA applied to each of the 21 landmarks before sending to the
# overlay renderer — prevents dot flickering without adding noticeable lag.
# Lower alpha = more stable dots, Higher alpha = more responsive/accurate.
LM_EMA_ALPHA: float = 0.15     # 0.15 = heavily smoothed: suppresses micro-jitter for stability
# ── Dwell-to-Click Detection ──────────────────────────────────────────────
# A click fires when the hand cursor stays within DWELL_RADIUS_PX pixels
# of its starting position for DWELL_DURATION_S seconds.
DWELL_DURATION_S: float  = 1.2    # seconds of stillness required
DWELL_RADIUS_PX: int     = 30     # max pixel drift before resetting the timer
DWELL_COOLDOWN_S: float  = 1.5    # seconds to wait after a click before accepting another

# ── Swipe Detection ────────────────────────────────────────────────────────
SWIPE_HISTORY_LEN: int          = 10
SWIPE_VELOCITY_THRESHOLD: float = 0.018
SWIPE_COOLDOWN_FRAMES: int      = 20
MISS_TOLERANCE_FRAMES: int      = 5      # ~80ms at 60fps — tune to taste

# ── Hand Detection Sensitivity ────────────────────────────────────────────
# IMPORTANT: tracking confidence should be LOWER than (or equal to) detection
# confidence, not higher. MediaPipe only re-runs the (expensive) full-frame
# palm detector when tracking confidence drops below this threshold — set it
# too high and the tracker keeps "losing the lock" on a perfectly good hand,
# forcing a full re-detect every few frames. That's both a CPU/heat spike
# (full-frame search is far costlier than incremental tracking) and the
# direct cause of the hand "jumping" — re-detection finds the hand in a
# slightly different spot than the tracker would have, producing a visible
# snap. Keeping tracking confidence modest keeps the lock stable.
DETECT_CONFIDENCE: float   = 0.60
TRACK_CONFIDENCE: float    = 0.40   # lower to hold lock longer, prevent expensive redetects
PRESENCE_CONFIDENCE: float = 0.40   # Tasks API equivalent of TRACK_CONFIDENCE

# ── WebSocket ──────────────────────────────────────────────────────────────
WS_HOST: str = "localhost"
WS_PORT: int = 8765

# ── Pseudo-3D Physical Mapping ─────────────────────────────────────────────
# Distance-dependent size/velocity correction
REFERENCE_SIZE: float = 0.15   # baseline palm metric at comfortable distance
Z_MIN: float          = 0.4    # nearest zoom bound
Z_MAX: float          = 2.5    # furthest zoom bound
SIZE_EMA_ALPHA: float = 0.05   # slow time constant for depth metric




# ── Model complexity (legacy solutions API only) ───────────────────────────
#   0 = "lite"  — ~3x cheaper than complexity 1, small accuracy trade-off.
#                 Recommended on any Raspberry Pi.
#   1 = "full"  — heavier model, only worth it on desktop-class CPUs.
MODEL_COMPLEXITY: int = 0   # actually lite — matches the Pi recommendation above

# ── Motion-Adaptive Frame Skipping ─────────────────────────────────────────
# Run MediaPipe dynamically based on motion to save CPU/thermal budget.
# When hand moves > MOTION_THRESHOLD, we use ACTIVE_SKIP_TARGET.
# When hand is relatively still, we use DWELL_SKIP_TARGET.
MOTION_THRESHOLD: float   = 3.5
ACTIVE_SKIP_TARGET: int   = 4
DWELL_SKIP_TARGET: int    = 8

# ── Tier 1: Presence Gate & Idle Mode ──────────────────────────────────────
# Radically reduce CPU when no one is using the kiosk.
IDLE_FPS: int = 8
GATE_RESOLUTION = (160, 120)
GATE_DIFF_THRESH: int = 25
GATE_PIXEL_THRESH: int = 500
IDLE_TIMEOUT_S: float = 1.0
SAFETY_NET_INTERVAL: float = 2.0

# ── System Mouse Control ──────────────────────────────────────────────────
# Set False to keep gesture_engine as a pure WebSocket broadcaster without
# touching the OS cursor (useful when a browser / Electron frontend handles
# its own UI reactions from the WebSocket stream).
ENABLE_SYSTEM_MOUSE: bool = True

# ── Tasks API model ────────────────────────────────────────────────────────
_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
)


# ===========================================================================
# ── Model download (Tasks API) ────────────────────────────────────────────
# ===========================================================================

def _ensure_model() -> None:
    if os.path.exists(_MODEL_PATH):
        return
    log.info("Downloading hand_landmarker.task (~6 MB) …")
    try:
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        log.info("Model saved to: %s", _MODEL_PATH)
    except Exception as exc:
        raise SystemExit(
            f"Model download failed: {exc}\n"
            f"Download manually from:\n  {_MODEL_URL}\n"
            f"and place it next to gesture_engine.py as 'hand_landmarker.task'."
        ) from exc


# ===========================================================================
# ── Shared State ──────────────────────────────────────────────────────────
# ===========================================================================

class GestureState:
    """Thread-safe gesture state container."""
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._hand_detected = False
        self._gesture = "NONE"
        self._cursor_state = "MOVE"
        self._landmarks = []
        self._dwell_progress = 0.0
        self._cursor_x = 0
        self._cursor_y = 0
        self._hand_size = 1.0
        self._depth_z = 1.0

    @property
    def hand_detected(self) -> bool:
        with self._lock: return self._hand_detected
    
    @hand_detected.setter
    def hand_detected(self, value: bool) -> None:
        with self._lock: self._hand_detected = value
        
    @property
    def gesture(self) -> str:
        with self._lock: return self._gesture
    
    @gesture.setter
    def gesture(self, value: str) -> None:
        with self._lock: self._gesture = value

    @property
    def state(self) -> str:
        with self._lock: return self._cursor_state

    @state.setter
    def state(self, value: str) -> None:
        with self._lock: self._cursor_state = value

    @property
    def x(self) -> int:
        with self._lock: return self._cursor_x

    @x.setter
    def x(self, value: int) -> None:
        with self._lock: self._cursor_x = value

    @property
    def y(self) -> int:
        with self._lock: return self._cursor_y

    @y.setter
    def y(self, value: int) -> None:
        with self._lock: self._cursor_y = value

    @property
    def dwell_progress(self) -> float:
        with self._lock: return self._dwell_progress

    @dwell_progress.setter
    def dwell_progress(self, value: float) -> None:
        with self._lock: self._dwell_progress = value
        
    @property
    def landmarks(self) -> List[List[float]]:
        with self._lock: return list(self._landmarks)
        
    @landmarks.setter
    def landmarks(self, value: List[List[float]]) -> None:
        with self._lock: self._landmarks = value

    def snapshot(self) -> dict:
        """Get all state in single atomic operation."""
        with self._lock:
            return {
                'hand_detected': self._hand_detected,
                'gesture': self._gesture,
                'state': self._cursor_state,
                'landmarks': list(self._landmarks),
                'dwell_progress': self._dwell_progress,
                'x': self._cursor_x,
                'y': self._cursor_y,
                'hand_size': self._hand_size,
                'depth_z': self._depth_z,
            }

    def update(
        self,
        x: int,
        y: int,
        state: str,
        gesture: str,
        hand_detected: bool = False,
        dwell_progress: float = 0.0,
        landmarks: Optional[List[List[float]]] = None,
        hand_size: float = 1.0,
        depth_z: float = 1.0,
    ) -> None:
        with self._lock:
            self._cursor_x = x
            self._cursor_y = y
            self._cursor_state = state
            self._gesture = gesture
            self._hand_detected = hand_detected
            self._dwell_progress = dwell_progress
            self._landmarks = landmarks if landmarks is not None else []
            self._hand_size = hand_size
            self._depth_z = depth_z

    def to_json(self) -> str:
        d = self.snapshot()
        d['dwell_progress'] = round(d['dwell_progress'], 3)
        with self._lock:
            # Broadcast the complete camera→screen mapping contract so that
            # overlay.py (and any future renderer) never needs to recompute
            # geometry itself.  The overlay consumes scale_x / scale_y directly;
            # the active_* and screen_* fields are included for completeness
            # (calibration UIs, debug viewers, alternate renderers, etc.).
            dm_snap = display_manager.get_snapshot()
            d['active_x_min']  = dm_snap['active_x_min']
            d['active_x_max']  = dm_snap['active_x_max']
            d['active_y_min']  = dm_snap['active_y_min']
            d['active_y_max']  = dm_snap['active_y_max']
            d['screen_width']  = dm_snap['target_width']
            d['screen_height'] = dm_snap['target_height']
            d['scale_x']       = dm_snap['scale_x']
            d['scale_y']       = dm_snap['scale_y']
            d['depth_z']       = self._depth_z
            d['camera_width']  = CAMERA_WIDTH
            d['camera_height'] = CAMERA_HEIGHT
            d['cam_aspect']    = round(CAMERA_WIDTH / CAMERA_HEIGHT, 4) if CAMERA_HEIGHT else 1.333
            d['rotation']      = 0  # Force 0 so overlay.py doesn't swap camera aspect ratio
            # Legacy keys — kept so overlay.py has a safe fallback before the
            # first scale_x/scale_y arrives (uses window size as approximation).
            d['display_w'] = display_manager.target_width
            d['display_h'] = display_manager.target_height
            return json.dumps(d, separators=(",", ":"))


# ===========================================================================
# ── One Euro Filter ───────────────────────────────────────────────────────
# ===========================================================================

class _OneEuroFilter:
    """
    Adaptive low-pass filter for smooth pointer / cursor input.

    Slow or stationary input is heavily smoothed (removes jitter).
    Fast input passes through with minimal added lag.

    Parameters
    ----------
    freq        Nominal input sample rate in Hz (e.g. TARGET_FPS).
    min_cutoff  Minimum cutoff frequency (Hz).  Lower → smoother at rest.
    beta        Speed coefficient.  Higher → quicker response to fast motion.
    d_cutoff    Cutoff for the derivative estimate (usually 1.0 Hz).

    Reference: Géry Casiez et al., "1€ Filter: A Simple Speed-based Low-pass
               Filter for Noisy Input in Interactive Systems", CHI 2012.
    """

    def __init__(
        self,
        freq:       float,
        min_cutoff: float = 1.0,
        beta:       float = 0.007,
        d_cutoff:   float = 1.0,
    ) -> None:
        self._freq       = freq
        self._min_cutoff = min_cutoff
        self._beta       = beta
        self._d_cutoff   = d_cutoff
        self._x:  Optional[float] = None   # last filtered value
        self._dx: float           = 0.0    # last filtered derivative

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        """First-order low-pass coefficient for the given cutoff frequency."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te  = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float, dt: Optional[float] = None) -> float:
        """
        Filter a new sample.

        Parameters
        ----------
        x   Raw (noisy) sample.
        dt  Seconds since the last sample.  None → use constructor freq.
        """
        freq = (1.0 / dt) if (dt and dt > 0) else self._freq

        if self._x is None:          # bootstrap
            self._x = x
            return x

        # Filtered derivative
        dx_raw   = (x - self._x) * freq
        alpha_d  = self._alpha(self._d_cutoff, freq)
        self._dx = self._dx + alpha_d * (dx_raw - self._dx)

        # Adaptive cutoff: faster motion → higher cutoff → less lag
        cutoff = self._min_cutoff + self._beta * abs(self._dx)

        # Filtered signal
        alpha   = self._alpha(cutoff, freq)
        self._x = self._x + alpha * (x - self._x)
        return self._x

    def reset(self) -> None:
        """Reset to uninitialised state (call when tracking is lost)."""
        self._x  = None
        self._dx = 0.0


# ===========================================================================
# ── Gesture Processor ─────────────────────────────────────────────────────
# ===========================================================================

class GestureProcessor:
    """Stateful per-frame gesture interpreter."""
    
    def __init__(self, state: GestureState) -> None:
        self._state = state
        self._last_ts = 0.0
        
        # Adaptive cursor smoothing
        self._filter_x = _OneEuroFilter(TARGET_FPS)
        self._filter_y = _OneEuroFilter(TARGET_FPS)
        
        self._lm_ema_np = None   # populated on first frame

        # Depth size metric filter
        self._size_filter = depth_metrics.EMAFilter(alpha=SIZE_EMA_ALPHA)

        # Dwell-to-click state
        self._dwell_origin_x: Optional[int] = None
        self._dwell_origin_y: Optional[int] = None
        self._dwell_start_ts: float         = 0.0
        self._dwell_cooldown_until: float   = 0.0

        # Swipe detection
        self._x_history: deque[float] = deque(maxlen=SWIPE_HISTORY_LEN)
        self._swipe_cooldown: int     = 0

        # OS mouse controller (pynput) — None when pynput is unavailable or disabled
        self._mouse = (
            _MouseController()
            if (_PYNPUT_AVAILABLE and ENABLE_SYSTEM_MOUSE)
            else None
        )
        self._prev_cursor_state: str = "MOVE"
        
        # 5. Auto-Calibration for REFERENCE_SIZE
        self._ref_size: float = REFERENCE_SIZE
        self._calibrating: bool = True
        self._calibration_start_ts: float = 0.0
        self._calibration_samples: List[float] = []
        
        # Dedicated depth_z smoother — separate from the size metric EMA
        # used for bounds calculation. This one is specifically for the
        # skeleton scale factor sent to the overlay.
        self._depth_z_ema = _SimpleEMA(alpha=0.08)  # very smooth skeleton scaling

    def process(self, lms) -> None:
        """
        lms — iterable of 21 landmark objects with .x / .y (normalised 0-1).
              Works with both NormalizedLandmarkList.landmark (legacy)
              and list[NormalizedLandmark] (Tasks API).
        """
        now = time.perf_counter()

        # ── 1. Extract and Rotate Landmarks ─────────────────────────────────
        raw_lm_np = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float32)

        _rotation = display_manager.rotation
        
        # XWayland applies a rotation to its virtual root when outputting to a 
        # physically rotated display. To make the hand cursor match physical reality,
        # we must apply the exact INVERSE rotation to the camera landmarks.
        if _rotation == -90:
            # Display rotated 90 CW ("right"). Counter-rotate landmarks 90 CCW.
            raw_lm_np = raw_lm_np[:, [1, 0]]
            raw_lm_np[:, 1] = 1.0 - raw_lm_np[:, 1]
        elif _rotation == 90:
            # Display rotated 90 CCW ("left"). Counter-rotate landmarks 90 CW.
            raw_lm_np = raw_lm_np[:, [1, 0]]
            raw_lm_np[:, 0] = 1.0 - raw_lm_np[:, 0]
        elif _rotation == 180:
            # Display inverted.
            raw_lm_np = 1.0 - raw_lm_np

        # Anchor (Index Finger Tip = LM 8)
        raw_x = float(raw_lm_np[8, 0])
        raw_y = float(raw_lm_np[8, 1])

        def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
            return max(lo, min(hi, v))
        s_raw = depth_metrics.get_rigid_palm_metric(raw_lm_np)
        s = max(self._size_filter.filter(s_raw), 0.001)
        
        if self._calibrating:
            if self._calibration_start_ts == 0.0:
                self._calibration_start_ts = now
                log.info("Starting hand depth calibration...")
            
            self._calibration_samples.append(s)
            
            if now - self._calibration_start_ts > 1.5:  # 1.5s calibration window
                self._ref_size = sum(self._calibration_samples) / len(self._calibration_samples)
                self._calibrating = False
                log.info(f"Calibration complete. New REFERENCE_SIZE: {self._ref_size:.4f}")
            
            # During calibration, lock the cursor by not emitting mouse events
            # But we still update the filters so it doesn't jump wildly after calibration
            # We'll just exit early after updating EMAs.
        
        # Compute the depth ratio for skeleton scaling in overlay
        raw_depth_z = s / max(0.001, self._ref_size)
        # Clamp to a sane visual range, then smooth heavily to prevent
        # the skeleton from jittering/reshaping on every frame
        depth_z = max(0.5, min(2.0, self._depth_z_ema.update(raw_depth_z)))
        
        # ── Depth-adaptive One Euro Filter tuning ─────────────────────────
        # When close (depth_z > 1.0): mild extra smoothing via sqrt scaling
        # When far (depth_z <= 1.0): use defaults
        depth_factor = max(1.0, math.sqrt(depth_z))
        self._filter_x._min_cutoff = OEF_MIN_CUTOFF * depth_factor
        self._filter_y._min_cutoff = OEF_MIN_CUTOFF * depth_factor
        self._filter_x._beta = OEF_BETA / depth_factor
        self._filter_y._beta = OEF_BETA / depth_factor
        
        # ── 2. One Euro Filter — adaptive smooth cursor ─────────────────────
        dt      = (now - self._last_ts) if self._last_ts > 0 else None
        self._last_ts = now
        smooth_x = self._filter_x.filter(raw_x, dt)
        smooth_y = self._filter_y.filter(raw_y, dt)
        
        if self._calibrating:
            # Feed the display manager EMAs even while calibrating to pre-warm the center
            display_manager.get_depth_adjusted_bounds(s, REFERENCE_SIZE)
            return

        # ── 3. Normalised → screen pixels (mirror X for natural movement) ─
        # Get dynamic tracking bounds based on current depth
        dm_snap = display_manager.get_depth_adjusted_bounds(s, self._ref_size)
        active_x_min = dm_snap['active_x_min']
        active_x_max = dm_snap['active_x_max']
        active_y_min = dm_snap['active_y_min']
        active_y_max = dm_snap['active_y_max']
        target_width = dm_snap['target_width']
        target_height = dm_snap['target_height']

        mapped_x = clamp((smooth_x - active_x_min) / (active_x_max - active_x_min)) if (active_x_max - active_x_min) != 0 else 0.5
        mapped_y = clamp((smooth_y - active_y_min) / (active_y_max - active_y_min)) if (active_y_max - active_y_min) != 0 else 0.5

        def apply_edge_acceleration(val: float, power: float = 1.3) -> float:
            nx = (val - 0.5) * 2.0
            nx = math.copysign(abs(nx) ** power, nx)
            return (nx / 2.0) + 0.5

        mapped_x = apply_edge_acceleration(mapped_x)
        mapped_y = apply_edge_acceleration(mapped_y)

        screen_x = max(0, min(target_width  - 1, int((1.0 - mapped_x) * target_width)))
        screen_y = max(0, min(target_height - 1, int(mapped_y * target_height)))

        # ── 4. Dwell-to-click detection ───────────────────────────────────
        in_cooldown = now < self._dwell_cooldown_until

        if in_cooldown:
            # Suppress input during cooldown; keep progress at 0
            dwell_progress = 0.0
            cursor_state   = "MOVE"
            # Reset dwell origin so dwell restarts fresh after cooldown
            self._dwell_origin_x = screen_x
            self._dwell_origin_y = screen_y
            self._dwell_start_ts = now
        else:
            # Initialise origin on first frame after appearance / cooldown end
            if self._dwell_origin_x is None:
                self._dwell_origin_x = screen_x
                self._dwell_origin_y = screen_y
                self._dwell_start_ts = now
            else:
                # Check whether hand has drifted out of the dwell zone
                drift = math.hypot(
                    screen_x - self._dwell_origin_x,
                    screen_y - self._dwell_origin_y,
                )
                edge_factor = max(abs(mapped_x - 0.5), abs(mapped_y - 0.5)) * 2.0
                dynamic_radius = DWELL_RADIUS_PX + (DWELL_RADIUS_PX * 1.5 * edge_factor)
                
                if drift > dynamic_radius:
                    # Moved too much — restart the timer at the new position
                    self._dwell_origin_x = screen_x
                    self._dwell_origin_y = screen_y
                    self._dwell_start_ts = now

            elapsed        = now - self._dwell_start_ts
            dwell_progress = min(1.0, elapsed / DWELL_DURATION_S)

            if dwell_progress >= 1.0:
                cursor_state             = "CLICK"
                self._dwell_cooldown_until = now + DWELL_COOLDOWN_S
                # Reset origin — next dwell starts from scratch after cooldown
                self._dwell_origin_x = None
                log.info("Dwell click fired at (%d, %d)", screen_x, screen_y)
            else:
                cursor_state = "MOVE"

        # Swipe history uses the One-Euro-filtered value (same axis as cursor)
        self._x_history.append(smooth_x)
        gesture = "NONE"

        if self._swipe_cooldown > 0:
            self._swipe_cooldown -= 1
        elif len(self._x_history) == SWIPE_HISTORY_LEN:
            dx       = self._x_history[-1] - self._x_history[0]
            velocity = dx / SWIPE_HISTORY_LEN
            if abs(velocity) > SWIPE_VELOCITY_THRESHOLD:
                gesture = "SWIPE_RIGHT" if velocity < 0 else "SWIPE_LEFT"
                self._swipe_cooldown = SWIPE_COOLDOWN_FRAMES
                self._dwell_origin_x = None
                log.info("Gesture: %s  (vel=%.4f)", gesture, velocity)

        # ── 6. Per-landmark EMA for smooth overlay dots ────────────────────
        if self._lm_ema_np is None:
            # First frame after (re-)detection — seed EMA
            self._lm_ema_np = raw_lm_np.copy()
        else:
            a = LM_EMA_ALPHA
            b = 1.0 - a
            self._lm_ema_np = a * raw_lm_np + b * self._lm_ema_np

        publish_lm = self._lm_ema_np.tolist()

        # ── 7. Publish ────────────────────────────────────────────────────
        self._state.update(
            screen_x, screen_y, cursor_state, gesture,
            hand_detected=True,
            dwell_progress=dwell_progress,
            landmarks=publish_lm,   # smoothed dots sent to overlay
            hand_size=s,            # smoothed depth proxy
            depth_z=depth_z,        # depth ratio for skeleton scaling
        )

        # ── 8. OS mouse control (pynput) ──────────────────────────────────
        if self._mouse is not None:
            # Move the system cursor every frame
            self._mouse.position = (screen_x, screen_y)
            # Fire a single left-click only on the MOVE → CLICK transition
            if cursor_state == "CLICK" and self._prev_cursor_state != "CLICK":
                def _inject_click():
                    try:
                        # Cache the window IDs to avoid the 1-2 second 'xdotool search' penalty on every click
                        if not hasattr(self, "_cached_screenflex_wins"):
                            r = subprocess.run(["xdotool", "search", "--name", "Screenflex"],
                                               capture_output=True, text=True, timeout=3)
                            self._cached_screenflex_wins = [w for w in r.stdout.strip().split() if w.isdigit()]
                        
                        wins = self._cached_screenflex_wins
                        success = False
                        
                        if wins:
                            for wid in wins:
                                res = subprocess.run(["xdotool", "click", "--window", wid, "1"],
                                                     capture_output=True, timeout=3)
                                if res.returncode == 0:
                                    success = True
                            
                            # If all cached window IDs failed, invalidate the cache for next time
                            if not success:
                                delattr(self, "_cached_screenflex_wins")
                                log.warning("Cached Screenflex windows invalid, cache cleared.")
                        else:
                            # Only fire the generic click if the specific window wasn't found!
                            res = subprocess.run(["xdotool", "click", "1"],
                                                 capture_output=True, timeout=3)
                            if res.returncode != 0 and hasattr(self, "_cached_screenflex_wins"):
                                delattr(self, "_cached_screenflex_wins")

                        log.info("OS click injected at (%d, %d)", screen_x, screen_y)
                    except Exception as e:
                        log.warning("Click injection failed: %s", e)
                        if hasattr(self, "_cached_screenflex_wins"):
                            delattr(self, "_cached_screenflex_wins")
                
                # Run the click injection asynchronously so it doesn't freeze the camera loop
                threading.Thread(target=_inject_click, daemon=True).start()
                
        self._prev_cursor_state = cursor_state

    def reset(self) -> None:
        """Called when no hand is detected — clears transient state."""
        self._filter_x.reset()
        self._filter_y.reset()
        self._last_ts        = 0.0
        self._lm_ema_np      = None      # cleared so it re-seeds on next detection
        self._dwell_origin_x = None
        self._dwell_origin_y = None
        self._x_history.clear()
        self._swipe_cooldown     = 0
        self._prev_cursor_state  = "MOVE"
        self._state.update(
            self._state.x, self._state.y, "MOVE", "NONE",
            hand_detected=False,
            dwell_progress=0.0,
            landmarks=[],
            hand_size=1.0,
            depth_z=1.0,
        )


# ===========================================================================
# ── Camera helpers ────────────────────────────────────────────────────────
# ===========================================================================

LK_PARAMS = dict(
    winSize=(21, 21),  # Expanded window to catch fast swipes
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)

class FlowLandmark:
    __slots__ = ['x', 'y']
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

class CameraStream:
    """Background thread for grabbing frames from the camera."""
    def __init__(self, camera_index: int, width: int, height: int, fps: int, stop_event: threading.Event) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.stop_event = stop_event
        self.cap = None
        self.frame = None
        self.ret = False
        self.stopped = False
        self.lock = threading.Lock()

    def start(self) -> bool:
        log.info("Opening webcam (index=%d) …", self.camera_index)
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(self.camera_index, backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS,          self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        # Request MJPEG from the camera driver — delivers compressed frames over
        # USB, cutting bandwidth ~10× vs raw YUYV and reducing decode CPU on the Pi.
        # Falls back silently to YUYV if the camera doesn't support MJPEG.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

        if not self.cap.isOpened():
            log.error("Cannot open webcam index=%d.", self.camera_index)
            self.stop_event.set()
            return False

        log.info(
            "Webcam ready: %dx%d @ %.0f fps",
            self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            self.cap.get(cv2.CAP_PROP_FPS),
        )
        
        self.ret, frame = self.cap.read()
        if self.ret:
            self.frame = frame.copy()
        threading.Thread(target=self.update, daemon=True).start()
        return True

    def update(self) -> None:
        while not self.stopped and not self.stop_event.is_set():
            if self.cap is not None:
                ret, frame = self.cap.read()
                with self.lock:
                    self.ret = ret
                    if ret:
                        self.frame = frame.copy()
                if not ret:
                    time.sleep(0.01)
                else:
                    time.sleep(0.001)

    def read(self):
        with self.lock:
            if not self.ret or getattr(self, 'frame', None) is None:
                return False, None
            return self.ret, self.frame.copy()

    def release(self) -> None:
        self.stopped = True
        if self.cap is not None:
            self.cap.release()

def _open_camera(stop_event: threading.Event) -> Optional[CameraStream]:
    stream = CameraStream(CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, TARGET_FPS, stop_event)
    if stream.start():
        return stream
    return None


def _rate_limit(frame_interval: float, last_ts: float) -> None:
    """Sleep until the next frame deadline. Pure sleep — no spin-wait."""
    remaining = frame_interval - (time.perf_counter() - last_ts)
    if remaining > 0.001:          # only sleep if there's meaningful time left
        time.sleep(remaining)

def validate_camera_access() -> bool:
    """
    Test camera access at startup.
    Provides helpful error messages for permission issues.
    """
    log.info(f"Checking camera access ({CAMERA_INDEX})...")
    try:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            log.error(
                "❌ Camera not accessible. On Linux, run:\n"
                "   sudo usermod -aG video $USER\n"
                "   # Then log out and back in for changes to take effect"
            )
            return False
        ret, frame = cap.read()
        cap.release()
        if not ret:
            log.error("❌ Camera found but cannot read frames. Check drivers/permissions.")
            return False
        log.info(f"✓ Camera accessible ({frame.shape})")
        return True
    except Exception as e:
        log.error(f"❌ Camera check failed: {e}")
        return False


# ===========================================================================
# ── Camera loop — Legacy solutions API ───────────────────────────────────
# ===========================================================================

def _camera_loop_legacy(
    shared_state: GestureState, stop_event: threading.Event
) -> None:
    processor = GestureProcessor(shared_state)

    with _hands_mod.Hands(                      # type: ignore[name-defined]
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=MODEL_COMPLEXITY,      # 0 = lite (Pi), 1 = full (desktop)
        min_detection_confidence=DETECT_CONFIDENCE,
        min_tracking_confidence=TRACK_CONFIDENCE,
    ) as hands:

        cap = None
        reconnect_attempt = 0
        max_reconnect_attempts = 5
        reconnect_delay = 2.0
        frame_interval = 1.0 / TARGET_FPS
        last_ts  = 0.0
        skip_ctr = 0
        miss_streak = 0
        prev_gray = None
        prev_pts = None
        geometry_poll_ctr = 0
        read_fail_count = 0     # tolerate transient USB frame drops
        
        pipeline_mode = "ACTIVE"
        prev_gate_gray = None
        last_hand_seen_time = time.perf_counter()
        last_mp_time = 0.0

        while not stop_event.is_set():
            try:
                if cap is None:
                    log.info(f"Opening camera {CAMERA_INDEX}...")
                    cap = _open_camera(stop_event)
                    if cap is None:
                        raise RuntimeError(f"Camera {CAMERA_INDEX} not available")
                    log.info("Camera opened successfully")
                    reconnect_attempt = 0
                    read_fail_count = 0
                    
                    with shared_state._lock:
                        shared_state._hand_detected = False
                        shared_state._gesture = "NONE"

                current_fps = IDLE_FPS if pipeline_mode == "IDLE" else TARGET_FPS
                frame_interval = 1.0 / current_fps
                _rate_limit(frame_interval, last_ts)

                ret, frame = cap.read()
                if not ret or frame is None:
                    read_fail_count += 1
                    if read_fail_count > 10:
                        raise RuntimeError(
                            f"Camera returned {read_fail_count} consecutive "
                            "bad frames — likely disconnected"
                        )
                    continue
                read_fail_count = 0

                # Windows-only dev convenience: cheap poll for external geometry updates
                geometry_poll_ctr += 1
                if geometry_poll_ctr >= TARGET_FPS * 2:  # ~every 2 seconds
                    geometry_poll_ctr = 0
                    display_manager.update()

                now = time.perf_counter()
                last_ts = now
                
                # Convert frame to grayscale ONCE
                curr_gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # --- Tier 1: Presence Gate ---
                small_gray = cv2.resize(curr_gray_full, GATE_RESOLUTION)
                gate_active = True
                if prev_gate_gray is not None:
                    diff = cv2.absdiff(prev_gate_gray, small_gray)
                    _, thresh = cv2.threshold(diff, GATE_DIFF_THRESH, 255, cv2.THRESH_BINARY)
                    changed_pixels = cv2.countNonZero(thresh)
                    gate_active = (changed_pixels > GATE_PIXEL_THRESH)
                prev_gate_gray = small_gray
                
                # --- Tier 2: Idle Mode Logic ---
                if pipeline_mode == "IDLE":
                    if not gate_active and (now - last_mp_time) <= SAFETY_NET_INTERVAL:
                        continue
                    skip_ctr = 0 # Force MediaPipe pass
                
                # Default skip target is DWELL. We update it to ACTIVE if optical flow sees movement.
                current_skip_target = DWELL_SKIP_TARGET
                skip_ctr += 1
                
                # Check optical flow to see if we should skip this frame and update skip target
                flow_successful = False
                if prev_gray is not None and prev_pts is not None:
                    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray_full, prev_pts, None, **LK_PARAMS)
                    
                    valid_points = status is not None and np.sum(status) >= 10
                    if valid_points and miss_streak < DWELL_SKIP_TARGET:
                        status_mask = (status == 1).flatten()
                        deltas = curr_pts[status_mask] - prev_pts[status_mask]
                        
                        if len(deltas) > 0:
                            dx, dy = np.median(deltas, axis=0)[0]
                            
                            # Adaptive motion check
                            motion = math.hypot(dx, dy)
                            if motion > MOTION_THRESHOLD:
                                current_skip_target = ACTIVE_SKIP_TARGET
                            
                            if skip_ctr < current_skip_target:
                                rigid_pts = prev_pts + np.array([[[dx, dy]]], dtype=np.float32)
                                
                                prev_gray = curr_gray_full
                                prev_pts = rigid_pts
                                
                                h, w = frame.shape[:2]
                                flow_lms = [FlowLandmark(float(pt[0][0])/w, float(pt[0][1])/h) for pt in rigid_pts]
                                processor.process(flow_lms)
                                miss_streak += 1
                                flow_successful = True
                
                if flow_successful:
                    last_hand_seen_time = now
                    continue
                    
                # If we reach here, optical flow failed, was not initialized, or we hit our skip target.
                # Force full MediaPipe inference on this frame.
                skip_ctr = 0

                frame.flags.writeable = False
                
                # Downscale and crop for MediaPipe to reduce overhead
                h, w = frame.shape[:2]
                roi_x0, roi_y0, roi_x1, roi_y1 = 0, 0, w, h
                
                if prev_pts is not None:
                    pts_x = prev_pts[:, 0, 0]
                    pts_y = prev_pts[:, 0, 1]
                    min_x, max_x = np.min(pts_x), np.max(pts_x)
                    min_y, max_y = np.min(pts_y), np.max(pts_y)
                    margin_x = (max_x - min_x) * 0.5
                    margin_y = (max_y - min_y) * 0.5
                    
                    roi_x0 = max(0, int(min_x - margin_x))
                    roi_y0 = max(0, int(min_y - margin_y))
                    roi_x1 = min(w, int(max_x + margin_x))
                    roi_y1 = min(h, int(max_y + margin_y))
                    
                    if (roi_x1 - roi_x0) < 50 or (roi_y1 - roi_y0) < 50:
                        roi_x0, roi_y0, roi_x1, roi_y1 = 0, 0, w, h

                roi_frame = frame[roi_y0:roi_y1, roi_x0:roi_x1]
                roi_h, roi_w = roi_frame.shape[:2]
                
                scale = 480.0 / max(roi_h, roi_w)
                if scale < 1.0:
                    small_frame = cv2.resize(roi_frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                else:
                    rgb = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB)
                    
                last_mp_time = now
                results = hands.process(rgb)
                frame.flags.writeable = True

                if results.multi_hand_landmarks:
                    last_hand_seen_time = now
                    if pipeline_mode == "IDLE":
                        log.info("Hand detected! Waking up to ACTIVE mode (%.0f fps).", TARGET_FPS)
                        pipeline_mode = "ACTIVE"
                        
                    miss_streak = 0
                    
                    lm_list = results.multi_hand_landmarks[0].landmark
                    pts = np.zeros((21, 1, 2), dtype=np.float32)
                    full_lms = []
                    
                    for i, lm in enumerate(lm_list):
                        full_x = (lm.x * roi_w) + roi_x0
                        full_y = (lm.y * roi_h) + roi_y0
                        pts[i, 0, 0] = full_x
                        pts[i, 0, 1] = full_y
                        full_lms.append(FlowLandmark(full_x / w, full_y / h))
                        
                    # Store current frame and landmarks for optical flow
                    prev_gray = curr_gray_full
                    prev_pts = pts

                    processor.process(full_lms)
                else:
                    miss_streak += 1
                    processor.reset()
                    
                    # Reset tracking so next frame searches the full screen
                    prev_pts = None
                    prev_gray = None
                    
                    if (now - last_hand_seen_time) >= IDLE_TIMEOUT_S and not gate_active:
                        if pipeline_mode == "ACTIVE":
                            log.info("No hand/motion detected for %.1fs. Dropping to IDLE mode (%d fps).", IDLE_TIMEOUT_S, IDLE_FPS)
                            pipeline_mode = "IDLE"
                            
            except Exception as e:
                log.error(f"Camera error: {e}")
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    
                reconnect_attempt += 1
                if reconnect_attempt > max_reconnect_attempts:
                    log.critical(f"Camera reconnection failed after {max_reconnect_attempts} attempts.")
                    log.critical("Giving up. Check camera hardware/permissions.")
                    stop_event.set()
                    break
                    
                wait_time = reconnect_delay * (2 ** min(reconnect_attempt - 1, 3))
                log.info(f"Retrying camera in {wait_time:.1f}s (attempt {reconnect_attempt})")
                time.sleep(wait_time)

    if cap is not None:
        cap.release()
    log.info("Camera loop stopped.")


# ===========================================================================
# ── Camera loop — Tasks API (mediapipe 0.10+) ────────────────────────────
# ===========================================================================

def _camera_loop_tasks(
    shared_state: GestureState, stop_event: threading.Event
) -> None:
    from mediapipe.tasks import python as _mp_python
    from mediapipe.tasks.python import vision as _mp_vision

    _ensure_model()

    base_opts = _mp_python.BaseOptions(
        model_asset_path=_MODEL_PATH,
        num_threads=2,
    )
    options   = _mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=_mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=DETECT_CONFIDENCE,
        min_hand_presence_confidence=PRESENCE_CONFIDENCE,
        min_tracking_confidence=TRACK_CONFIDENCE,
    )

    processor = GestureProcessor(shared_state)

    with _mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        cap = None
        reconnect_attempt = 0
        max_reconnect_attempts = 5
        reconnect_delay = 2.0
        frame_interval = 1.0 / TARGET_FPS
        last_ts  = 0.0
        skip_ctr = 0
        miss_streak = 0
        prev_gray = None
        prev_pts = None
        geometry_poll_ctr = 0
        read_fail_count = 0     # tolerate transient USB frame drops
        
        pipeline_mode = "ACTIVE"
        prev_gate_gray = None
        last_hand_seen_time = time.perf_counter()
        last_mp_time = 0.0

        while not stop_event.is_set():
            try:
                if cap is None:
                    log.info(f"Opening camera {CAMERA_INDEX}...")
                    cap = _open_camera(stop_event)
                    if cap is None:
                        raise RuntimeError(f"Camera {CAMERA_INDEX} not available")
                    log.info("Camera opened successfully")
                    reconnect_attempt = 0
                    read_fail_count = 0
                    
                    with shared_state._lock:
                        shared_state._hand_detected = False
                        shared_state._gesture = "NONE"

                current_fps = IDLE_FPS if pipeline_mode == "IDLE" else TARGET_FPS
                frame_interval = 1.0 / current_fps
                _rate_limit(frame_interval, last_ts)

                ret, frame = cap.read()
                if not ret or frame is None:
                    read_fail_count += 1
                    if read_fail_count > 10:
                        raise RuntimeError(
                            f"Camera returned {read_fail_count} consecutive "
                            "bad frames — likely disconnected"
                        )
                    continue
                read_fail_count = 0

                # Windows-only dev convenience: cheap poll for external geometry updates
                geometry_poll_ctr += 1
                if geometry_poll_ctr >= TARGET_FPS * 2:  # ~every 2 seconds
                    geometry_poll_ctr = 0
                    display_manager.update()

                now = time.perf_counter()
                last_ts = now
                
                # Convert frame to grayscale ONCE
                curr_gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                # --- Tier 1: Presence Gate ---
                small_gray = cv2.resize(curr_gray_full, GATE_RESOLUTION)
                gate_active = True
                if prev_gate_gray is not None:
                    diff = cv2.absdiff(prev_gate_gray, small_gray)
                    _, thresh = cv2.threshold(diff, GATE_DIFF_THRESH, 255, cv2.THRESH_BINARY)
                    changed_pixels = cv2.countNonZero(thresh)
                    gate_active = (changed_pixels > GATE_PIXEL_THRESH)
                prev_gate_gray = small_gray
                
                # --- Tier 2: Idle Mode Logic ---
                if pipeline_mode == "IDLE":
                    if not gate_active and (now - last_mp_time) <= SAFETY_NET_INTERVAL:
                        continue
                    skip_ctr = 0 # Force MediaPipe pass
                
                # Default skip target is DWELL. We update it to ACTIVE if optical flow sees movement.
                current_skip_target = DWELL_SKIP_TARGET
                skip_ctr += 1
                
                # Check optical flow to see if we should skip this frame and update skip target
                flow_successful = False
                if prev_gray is not None and prev_pts is not None:
                    curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray_full, prev_pts, None, **LK_PARAMS)
                    
                    valid_points = status is not None and np.sum(status) >= 10
                    if valid_points and miss_streak < DWELL_SKIP_TARGET:
                        status_mask = (status == 1).flatten()
                        deltas = curr_pts[status_mask] - prev_pts[status_mask]
                        
                        if len(deltas) > 0:
                            dx, dy = np.median(deltas, axis=0)[0]
                            
                            # Adaptive motion check
                            motion = math.hypot(dx, dy)
                            if motion > MOTION_THRESHOLD:
                                current_skip_target = ACTIVE_SKIP_TARGET
                            
                            if skip_ctr < current_skip_target:
                                rigid_pts = prev_pts + np.array([[[dx, dy]]], dtype=np.float32)
                                
                                prev_gray = curr_gray_full
                                prev_pts = rigid_pts
                                
                                h, w = frame.shape[:2]
                                flow_lms = [FlowLandmark(float(pt[0][0])/w, float(pt[0][1])/h) for pt in rigid_pts]
                                processor.process(flow_lms)
                                miss_streak += 1
                                flow_successful = True
                
                if flow_successful:
                    last_hand_seen_time = now
                    continue
                    
                # Force re-detection
                skip_ctr = 0

                # Downscale and crop for MediaPipe to reduce overhead
                h, w = frame.shape[:2]
                roi_x0, roi_y0, roi_x1, roi_y1 = 0, 0, w, h
                
                if prev_pts is not None:
                    pts_x = prev_pts[:, 0, 0]
                    pts_y = prev_pts[:, 0, 1]
                    min_x, max_x = np.min(pts_x), np.max(pts_x)
                    min_y, max_y = np.min(pts_y), np.max(pts_y)
                    
                    margin_x = (max_x - min_x) * 0.5
                    margin_y = (max_y - min_y) * 0.5
                    
                    roi_x0 = max(0, int(min_x - margin_x))
                    roi_y0 = max(0, int(min_y - margin_y))
                    roi_x1 = min(w, int(max_x + margin_x))
                    roi_y1 = min(h, int(max_y + margin_y))
                    
                    if (roi_x1 - roi_x0) < 50 or (roi_y1 - roi_y0) < 50:
                        roi_x0, roi_y0, roi_x1, roi_y1 = 0, 0, w, h

                roi_frame = frame[roi_y0:roi_y1, roi_x0:roi_x1]
                roi_h, roi_w = roi_frame.shape[:2]
                
                scale = 480.0 / max(roi_h, roi_w)
                if scale < 1.0:
                    small_frame = cv2.resize(roi_frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                else:
                    rgb = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2RGB)

                last_mp_time = now
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms    = int(time.perf_counter() * 1000)
                result   = landmarker.detect_for_video(mp_image, ts_ms)

                if result.hand_landmarks:
                    last_hand_seen_time = now
                    if pipeline_mode == "IDLE":
                        log.info("Hand detected! Waking up to ACTIVE mode (%.0f fps).", TARGET_FPS)
                        pipeline_mode = "ACTIVE"
                        
                    miss_streak = 0
                    
                    lm_list = result.hand_landmarks[0]
                    pts = np.zeros((21, 1, 2), dtype=np.float32)
                    full_lms = []
                    
                    for i, lm in enumerate(lm_list):
                        full_x = (lm.x * roi_w) + roi_x0
                        full_y = (lm.y * roi_h) + roi_y0
                        pts[i, 0, 0] = full_x
                        pts[i, 0, 1] = full_y
                        full_lms.append(FlowLandmark(full_x / w, full_y / h))
                        
                    # Store current frame and landmarks for optical flow
                    prev_gray = curr_gray_full
                    prev_pts = pts

                    processor.process(full_lms)
                else:
                    miss_streak += 1
                    processor.reset()
                    
                    # Reset tracking so next frame searches the full screen
                    prev_pts = None
                    prev_gray = None
                    
                    if (now - last_hand_seen_time) >= IDLE_TIMEOUT_S and not gate_active:
                        if pipeline_mode == "ACTIVE":
                            log.info("No hand/motion detected for %.1fs. Dropping to IDLE mode (%d fps).", IDLE_TIMEOUT_S, IDLE_FPS)
                            pipeline_mode = "IDLE"
                            
            except Exception as e:
                log.error(f"Camera error: {e}")
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    
                reconnect_attempt += 1
                if reconnect_attempt > max_reconnect_attempts:
                    log.critical(f"Camera reconnection failed after {max_reconnect_attempts} attempts.")
                    log.critical("Giving up. Check camera hardware/permissions.")
                    stop_event.set()
                    break
                    
                wait_time = reconnect_delay * (2 ** min(reconnect_attempt - 1, 3))
                log.info(f"Retrying camera in {wait_time:.1f}s (attempt {reconnect_attempt})")
                time.sleep(wait_time)

    if cap is not None:
        cap.release()
    log.info("Camera loop stopped.")


# ===========================================================================
# ── Camera thread dispatcher ──────────────────────────────────────────────
# ===========================================================================

def camera_loop(shared_state: GestureState, stop_event: threading.Event) -> None:
    if _USE_TASKS_API:
        _camera_loop_tasks(shared_state, stop_event)
    else:
        _camera_loop_legacy(shared_state, stop_event)


# ===========================================================================
# ── WebSocket server ──────────────────────────────────────────────────────
# ===========================================================================

_connected_clients: set = set()


async def ws_handler(websocket) -> None:
    log.info("Client connected: %s", websocket.remote_address)
    _connected_clients.add(websocket)
    try:
        # overlay.py pushes {"type": "geometry", "width": W, "height": H}
        # on connect and whenever the OS reports a rotation/resolution
        # change. This is the authoritative geometry path — see
        # DisplayManager.set_external_geometry() for why.
        async for raw in websocket:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "geometry":
                try:
                    w = int(msg["width"])
                    h = int(msg["height"])
                except (KeyError, TypeError, ValueError):
                    continue
                if display_manager.set_external_geometry(w, h):
                    log.info("Geometry received from overlay.py: %dx%d", w, h)
    finally:
        _connected_clients.discard(websocket)
        log.info("Client disconnected: %s", websocket.remote_address)


async def broadcast_loop(
    shared_state: GestureState, stop_event: threading.Event
) -> None:
    interval = 1.0 / TARGET_FPS
    loop = asyncio.get_running_loop()

    while not stop_event.is_set():
        start = loop.time()

        if _connected_clients:
            # Only serialise when at least one client is connected
            payload = shared_state.to_json()
            await asyncio.gather(
                *[_send_safe(ws, payload) for ws in list(_connected_clients)],
                return_exceptions=True,
            )

        elapsed = loop.time() - start
        await asyncio.sleep(max(0.0, interval - elapsed))


async def _send_safe(ws, payload: str) -> None:
    try:
        await ws.send(payload)
    except Exception:
        pass


async def run_server(
    shared_state: GestureState, stop_event: threading.Event
) -> None:
    log.info("WebSocket server starting on ws://%s:%d", WS_HOST, WS_PORT)
    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        log.info("WebSocket server ready.")
        await broadcast_loop(shared_state, stop_event)



# ===========================================================================
# ── Entry Point ───────────────────────────────────────────────────────────
# ===========================================================================

def main() -> None:
    log.info("Starting engine. Camera and display will initialize shortly.")

    # Validate camera BEFORE spinning up threads
    if not validate_camera_access():
        raise SystemExit("Camera initialization failed")

    shared_state = GestureState()
    stop_event   = threading.Event()

    # ── Camera thread ──────────────────────────────────────────────────
    cam_thread = threading.Thread(
        target=camera_loop,
        args=(shared_state, stop_event),
        name="CameraThread",
        daemon=True,
    )
    cam_thread.start()

    # ── WebSocket server on a dedicated background thread ─────────────────
    # Qt must own the main thread, so the asyncio event loop moves here.
    def _run_ws() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(run_server(shared_state, stop_event))
        except Exception:
            pass
        finally:
            loop.close()

    ws_thread = threading.Thread(target=_run_ws, name="WSThread", daemon=True)
    ws_thread.start()

    # ── Headless: overlay.py handles the fullscreen skeleton display ────────
    # The built-in Qt overlay is disabled; overlay.py connects via WebSocket
    # and is the single source of truth for on-screen rendering.
    log.info("Running headless — overlay.py provides the skeleton display. Press Ctrl+C to stop.")
    try:
        ws_thread.join()
    except KeyboardInterrupt:
        log.info("Shutdown requested (Ctrl+C).")

    # ── Cleanup ──────────────────────────────────────────────────────────────────
    stop_event.set()
    cam_thread.join(timeout=3.0)
    log.info("Engine stopped cleanly.")


if __name__ == "__main__":
    main()