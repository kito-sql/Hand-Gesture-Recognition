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
import subprocess
import threading
import time
import sys
import urllib.request
from collections import deque
from typing import List, Optional, Tuple

import cv2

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
        from mediapipe.tasks import python as _mp_python          # noqa: F401
        from mediapipe.tasks.python import vision as _mp_vision   # noqa: F401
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

# Screen resolution the kiosk runs at — used to map normalised → pixel coords.
TARGET_WIDTH: int  = 1920
TARGET_HEIGHT: int = 1080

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
OEF_MIN_CUTOFF: float = 1.0    # higher = less lag when starting to move
OEF_BETA:       float = 0.8    # much snappier response on fast motion
OEF_D_CUTOFF:   float = 1.0    # Hz — derivative filter (rarely needs changing)

# ── Overlay landmark smoothing ────────────────────────────────────────────
# Gentle EMA applied to each of the 21 landmarks before sending to the
# overlay renderer — prevents dot flickering without adding noticeable lag.
# Lower alpha = more stable dots, Higher alpha = more responsive/accurate.
LM_EMA_ALPHA: float = 0.40     # 0.40 = highly responsive, tracks actual hand tightly

# ── Dwell-to-Click Detection ──────────────────────────────────────────────
# A click fires when the hand cursor stays within DWELL_RADIUS_PX pixels
# of its starting position for DWELL_DURATION_S seconds.
DWELL_DURATION_S: float  = 1.0    # seconds of stillness required
DWELL_RADIUS_PX: int     = 40     # max pixel drift before resetting the timer
DWELL_COOLDOWN_S: float  = 1.2    # seconds to wait after a click before accepting another

# ── Swipe Detection ────────────────────────────────────────────────────────
SWIPE_HISTORY_LEN: int          = 10
SWIPE_VELOCITY_THRESHOLD: float = 0.018
SWIPE_COOLDOWN_FRAMES: int      = 20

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
DETECT_CONFIDENCE: float   = 0.50   # lowered to 0.50 so hands don't easily disappear
TRACK_CONFIDENCE: float    = 0.50   # keeps an existing lock instead of re-detecting
PRESENCE_CONFIDENCE: float = 0.50   # Tasks API equivalent of TRACK_CONFIDENCE

# ── WebSocket ──────────────────────────────────────────────────────────────
WS_HOST: str = "localhost"
WS_PORT: int = 8765

# ── Camera ─────────────────────────────────────────────────────────────────
# User-requested high performance mode:
#   1280×720 @ 60 FPS.
#   WARNING: This pushes 4× the pixels of 640×480 and asks for double the
#   frame rate. If the camera hardware supports it via MJPEG, the Pi 5 will
#   attempt to run inference at 60Hz. If the Pi begins to thermal throttle or
#   the hand tracking starts to lag behind your real movements, you are hitting
#   the CPU ceiling. If so, drop TARGET_FPS back to 30, or resolution to 640×480.
CAMERA_INDEX: int  = 0
CAMERA_WIDTH: int  = 1280  #640
CAMERA_HEIGHT: int = 720   #480
TARGET_FPS: int    = 60    

# ── Model complexity (legacy solutions API only) ───────────────────────────
#   0 = "lite"  — ~3x cheaper than complexity 1, small accuracy trade-off.
#                 Recommended on any Raspberry Pi.
#   1 = "full"  — heavier model, only worth it on desktop-class CPUs.
MODEL_COMPLEXITY: int = 0   # lite model — the primary heat-reduction lever on Pi

# ── Frame skipping ─────────────────────────────────────────────────────────
# Run MediaPipe only every N camera frames.
#   1 = no skip — every frame gets landmarks. Pi 5 + lite model + 640×480
#       sustains this at 30 fps; this is the recommended setting for max accuracy.
MEDIAPIPE_EVERY_N_FRAMES: int = 1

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
    ) -> None:
        with self._lock:
            self._cursor_x = x
            self._cursor_y = y
            self._cursor_state = state
            self._gesture = gesture
            self._hand_detected = hand_detected
            self._dwell_progress = dwell_progress
            self._landmarks = landmarks if landmarks is not None else []

    def to_json(self) -> str:
        with self._lock:
            d = self.snapshot()
            d['dwell_progress'] = round(d['dwell_progress'], 3)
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
    """
    Stateful per-frame gesture interpreter.
    Accepts landmarks from both the legacy solutions API and the Tasks API —
    both expose per-element .x / .y attributes.

    Click mechanism: dwell-to-click.
    A CLICK fires when the cursor stays within DWELL_RADIUS_PX pixels of its
    starting position for DWELL_DURATION_S seconds. After firing, a cooldown
    prevents accidental repeat clicks.
    """

    def __init__(self, shared_state: GestureState) -> None:
        self._state = shared_state

        # One Euro Filter for the cursor anchor point (LM 9)
        self._filter_x = _OneEuroFilter(
            TARGET_FPS, min_cutoff=OEF_MIN_CUTOFF, beta=OEF_BETA, d_cutoff=OEF_D_CUTOFF
        )
        self._filter_y = _OneEuroFilter(
            TARGET_FPS, min_cutoff=OEF_MIN_CUTOFF, beta=OEF_BETA, d_cutoff=OEF_D_CUTOFF
        )
        self._last_ts: float = 0.0   # timestamp of previous frame

        # Per-landmark EMA for smooth overlay dots (21 x [x, y])
        self._lm_ema: List[List[float]] = []   # populated on first frame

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

    def process(self, lms, frame_width: int, frame_height: int) -> None:
        """
        lms — iterable of 21 landmark objects with .x / .y (normalised 0-1).
              Works with both NormalizedLandmarkList.landmark (legacy)
              and list[NormalizedLandmark] (Tasks API).
        """
        now = time.perf_counter()

        # ── 1. Anchor (Index Finger Tip = LM 8) ───────────────────────────
        anchor       = lms[8]
        raw_x: float = anchor.x
        raw_y: float = anchor.y

        # ── 2. One Euro Filter — adaptive smooth cursor ─────────────────────
        dt      = (now - self._last_ts) if self._last_ts > 0 else None
        self._last_ts = now
        smooth_x = self._filter_x.filter(raw_x, dt)
        smooth_y = self._filter_y.filter(raw_y, dt)

        # ── 3. Normalised → screen pixels (mirror X for natural movement) ─
        screen_x = max(0, min(TARGET_WIDTH  - 1, int((1.0 - smooth_x) * TARGET_WIDTH)))
        screen_y = max(0, min(TARGET_HEIGHT - 1, int(smooth_y * TARGET_HEIGHT)))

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
                if drift > DWELL_RADIUS_PX:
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
        raw_lm = [[lm.x, lm.y] for lm in lms]
        if not self._lm_ema:
            # First frame after (re-)detection — seed EMA
            self._lm_ema = [list(p) for p in raw_lm]
        else:
            a = LM_EMA_ALPHA
            b = 1.0 - a
            for i, (rx, ry) in enumerate(raw_lm):
                self._lm_ema[i][0] = a * rx + b * self._lm_ema[i][0]
                self._lm_ema[i][1] = a * ry + b * self._lm_ema[i][1]

        publish_lm = self._lm_ema

        # ── 7. Publish ────────────────────────────────────────────────────
        self._state.update(
            screen_x, screen_y, cursor_state, gesture,
            hand_detected=True,
            dwell_progress=dwell_progress,
            landmarks=publish_lm,   # smoothed dots sent to overlay
        )

        # ── 8. OS mouse control (pynput) ──────────────────────────────────
        if self._mouse is not None:
            # Move the system cursor every frame
            self._mouse.position = (screen_x, screen_y)
            # Fire a single left-click only on the MOVE → CLICK transition
            if cursor_state == "CLICK" and self._prev_cursor_state != "CLICK":
                try:
                    r = subprocess.run(["xdotool", "search", "--name", "Screenflex"],
                                       capture_output=True, text=True, timeout=3)
                    wins = [w for w in r.stdout.strip().split() if w.isdigit()]
                    if wins:
                        for wid in wins:
                            subprocess.run(["xdotool", "click", "--window", wid, "1"],
                                           capture_output=True, timeout=3)
                    subprocess.run(["xdotool", "click", "1"],
                                   capture_output=True, timeout=3)
                    log.info("OS click injected at (%d, %d)", screen_x, screen_y)
                except Exception as e:
                    log.warning("Click injection failed: %s", e)
        self._prev_cursor_state = cursor_state

    def reset(self) -> None:
        """Called when no hand is detected — clears transient state."""
        self._filter_x.reset()
        self._filter_y.reset()
        self._last_ts        = 0.0
        self._lm_ema         = []      # cleared so it re-seeds on next detection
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
        )


# ===========================================================================
# ── Camera helpers ────────────────────────────────────────────────────────
# ===========================================================================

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
        # Set format natively to BGR888 to avoid costly color-space conversions
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"BGR3"))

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
        
        self.ret, self.frame = self.cap.read()
        threading.Thread(target=self.update, daemon=True).start()
        return True

    def update(self) -> None:
        while not self.stopped and not self.stop_event.is_set():
            if self.cap is not None:
                ret, frame = self.cap.read()
                with self.lock:
                    self.ret = ret
                    if ret:
                        self.frame = frame
                if not ret:
                    time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.ret, self.frame.copy()
            return self.ret, None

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

        while not stop_event.is_set():
            try:
                if cap is None:
                    log.info(f"Opening camera {CAMERA_INDEX}...")
                    cap = _open_camera(stop_event)
                    if cap is None:
                        raise RuntimeError(f"Camera {CAMERA_INDEX} not available")
                    log.info("Camera opened successfully")
                    reconnect_attempt = 0
                    
                    with shared_state._lock:
                        shared_state._hand_detected = False
                        shared_state._gesture = "NONE"

                _rate_limit(frame_interval, last_ts)

                ret, frame = cap.read()
                if not ret:
                    raise RuntimeError("Failed to read frame (camera may be disconnected)")

                last_ts   = time.perf_counter()
                skip_ctr  = (skip_ctr + 1) % MEDIAPIPE_EVERY_N_FRAMES
                if skip_ctr != 0:
                    continue   # buffer already drained; skip MediaPipe this frame

                frame.flags.writeable = False
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                frame.flags.writeable = True

                if results.multi_hand_landmarks:
                    processor.process(
                        results.multi_hand_landmarks[0].landmark,
                        frame.shape[1], frame.shape[0],
                    )
                else:
                    processor.reset()
                    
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

    base_opts = _mp_python.BaseOptions(model_asset_path=_MODEL_PATH)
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

        while not stop_event.is_set():
            try:
                if cap is None:
                    log.info(f"Opening camera {CAMERA_INDEX}...")
                    cap = _open_camera(stop_event)
                    if cap is None:
                        raise RuntimeError(f"Camera {CAMERA_INDEX} not available")
                    log.info("Camera opened successfully")
                    reconnect_attempt = 0
                    
                    with shared_state._lock:
                        shared_state._hand_detected = False
                        shared_state._gesture = "NONE"

                _rate_limit(frame_interval, last_ts)

                ret, frame = cap.read()
                if not ret:
                    raise RuntimeError("Failed to read frame (camera may be disconnected)")

                last_ts   = time.perf_counter()
                skip_ctr  = (skip_ctr + 1) % MEDIAPIPE_EVERY_N_FRAMES
                if skip_ctr != 0:
                    continue   # buffer already drained; skip MediaPipe this frame

                rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms    = int(time.perf_counter() * 1000)
                result   = landmarker.detect_for_video(mp_image, ts_ms)

                if result.hand_landmarks:
                    processor.process(
                        result.hand_landmarks[0],
                        frame.shape[1], frame.shape[0],
                    )
                else:
                    processor.reset()
                    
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
        await websocket.wait_closed()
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
