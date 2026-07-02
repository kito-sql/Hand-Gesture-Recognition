# 🖐️ Gesture Engine — Headless Hand-Tracking Backend

A fully headless Python background service that detects hand gestures from a webcam and streams real-time cursor position and gesture events over a local WebSocket connection. Designed as a drop-in backend for kiosk applications, interactive displays, or any frontend that needs touch-free control.

---

## 📋 Table of Contents

- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Engine](#running-the-engine)
- [WebSocket Data Format](#websocket-data-format)
- [Connecting Your Frontend](#connecting-your-frontend)
- [Gesture Reference](#gesture-reference)
- [Calibration](#calibration)
- [Troubleshooting](#troubleshooting)

---

## How It Works

```
Webcam  ──►  OpenCV (frame capture)
               │
               ▼
         MediaPipe Hands
         (21 landmarks per hand)
               │
               ▼
        GestureProcessor
        ├── EMA Smoother      → eliminates camera jitter
        ├── Pinch Detector    → Landmark 4 ↔ Landmark 8 distance
        └── Swipe Detector    → horizontal velocity over last 10 frames
               │
               ▼
         GestureState         (shared memory, thread-safe)
               │
               ▼
      WebSocket Server        ws://localhost:8765
      (websockets 16, async)
               │
               ▼
        Any frontend client   receives JSON @ up to 60 FPS
```

**Key design decisions:**
- The camera loop runs in a **dedicated thread** so frame capture never blocks the async WebSocket server.
- MediaPipe runs with `model_complexity=0` (lightest model) and `max_num_hands=1` for best performance on embedded/kiosk hardware.
- No GUI is ever opened — the script is completely headless (`cv2.imshow` is never called).

---

## Project Structure

```
TestCV/
├── gesture_engine.py   ← Main engine (run this)
├── test_client.py      ← Console client to verify the stream
├── requirements.txt    ← Python dependencies
└── README.md           ← You are here
```

---

## Requirements

| Requirement | Version / Notes |
|---|---|
| **Python** | **3.11 required on Raspberry Pi / aarch64** — mediapipe has no PyPI wheels for 3.12+ on ARM |
| Python (x86-64) | 3.10 – 3.12 (3.12 tested ✅) |
| opencv-python-headless | ≥ 4.9.0, < 4.11 (headless build avoids GTK deps on Pi) |
| mediapipe | 0.10.14 (aarch64: installed via community `.whl` — see `setup_pi.sh`) |
| websockets | ≥ 12.0, < 14.0 |
| PyQt5 | ≥ 5.15.0 (overlay only; `apt install python3-pyqt5` on Pi) |
| Webcam | Any USB or CSI camera |

---

## Installation

### Raspberry Pi / DietPi (aarch64) — use `setup_pi.sh`

> ⚠️ **MediaPipe has no PyPI wheels for Python 3.12+ on ARM64.** You must use **Python 3.11** and install a pre-built community wheel. The script below handles everything automatically.

```bash
# Copy the project folder to your Pi, then:
chmod +x setup_pi.sh
./setup_pi.sh
```

The script will:
1. Install `python3.11` via apt (if not present)
2. Create `.venv` using Python 3.11
3. Download the pre-built `mediapipe-0.10.14-cp311-linux_aarch64.whl` from GitHub
4. Install `opencv-python-headless`, `websockets`, and `PyQt5`

After it finishes, activate and run:
```bash
source .venv/bin/activate
python gesture_engine.py
```

---

### Windows / Linux x86-64 / macOS

#### Step 1 — Clone or download the project

```powershell
git clone <your-repo-url>
cd TestCV
```

#### Step 2 — Create and activate a virtual environment (Python 3.11)

> ⚠️ **Critical:** Always install packages *inside* the virtual environment, not to the system Python.

```powershell
# Windows
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks the activation script, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### Step 3 — Install dependencies

With the virtual environment **activated** (you'll see `(.venv)` in your prompt):

```bash
pip install -r requirements.txt
```

Expected output ends with:
```
Successfully installed mediapipe-0.10.14 opencv-python-headless-4.x.x websockets-12.x ...
```

---

## Running the Engine

### Terminal 1 — Start the gesture engine

```powershell
# Make sure .venv is activated first
.venv\Scripts\Activate.ps1

python gesture_engine.py
```

Successful startup looks like this:
```
11:08:01 [INFO] Initialising webcam (index=0) …
11:08:02 [INFO] Webcam opened: 640x480 @ 60 fps
11:08:02 [INFO] Starting WebSocket server on ws://localhost:8765
11:08:02 [INFO] WebSocket server ready. Connect at ws://localhost:8765
```

The engine will now run silently in the background, processing your webcam at up to 60 FPS and broadcasting gesture data to any connected client.

### Terminal 2 — Verify with the test client (optional)

```powershell
# Open a second terminal and activate .venv again
.venv\Scripts\Activate.ps1

python test_client.py
```

You'll see live output that only prints when the gesture state changes:
```
Connecting to ws://localhost:8765 …
Connected. Receiving gesture data (Ctrl+C to quit):

  x= 960  y= 540  state=MOVE    gesture=NONE
  x= 960  y= 540  state=CLICK   gesture=NONE        ← pinch detected
  x= 960  y= 540  state=MOVE    gesture=SWIPE_RIGHT ← swipe detected
  x= 960  y= 540  state=MOVE    gesture=NONE
```

### Stop the engine

Press `Ctrl+C` in Terminal 1. The engine performs a clean shutdown:
```
11:09:15 [INFO] Shutdown requested (Ctrl+C).
11:09:15 [INFO] Camera loop stopped.
11:09:15 [INFO] Engine stopped cleanly.
```

---

## WebSocket Data Format

The engine broadcasts a compact JSON payload to **every connected client** at up to 60 times per second.

**Endpoint:** `ws://localhost:8765`

### Payload Schema

```json
{
  "x": 1042,
  "y": 530,
  "state": "MOVE",
  "gesture": "NONE"
}
```

| Field | Type | Possible Values | Description |
|---|---|---|---|
| `x` | `int` | `0` – `1919` | Cursor X in screen pixels (mirrored) |
| `y` | `int` | `0` – `1079` | Cursor Y in screen pixels |
| `state` | `string` | `"MOVE"`, `"CLICK"` | Current hand state |
| `gesture` | `string` | `"NONE"`, `"SWIPE_LEFT"`, `"SWIPE_RIGHT"` | Discrete gesture event |

> **Note:** `gesture` is only non-`"NONE"` for the duration of the cooldown window (default ~20 frames / ~0.33 sec). Your frontend should treat it as a momentary event trigger, not a persistent state.

---

## Connecting Your Frontend

### JavaScript (Browser)

```javascript
const ws = new WebSocket("ws://localhost:8765");

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);

  // Move your cursor element
  cursor.style.left = `${data.x}px`;
  cursor.style.top  = `${data.y}px`;

  // Handle click
  if (data.state === "CLICK") {
    cursor.classList.add("pinching");
  } else {
    cursor.classList.remove("pinching");
  }

  // Handle swipes
  if (data.gesture === "SWIPE_LEFT")  handleSwipeLeft();
  if (data.gesture === "SWIPE_RIGHT") handleSwipeRight();
};

ws.onerror = (err) => console.error("Gesture engine not running?", err);
```

### Python Client

```python
import asyncio, json, websockets

async def main():
    async with websockets.connect("ws://localhost:8765") as ws:
        async for message in ws:
            data = json.loads(message)
            print(data)

asyncio.run(main())
```

---

## Gesture Reference

### Hand Landmarks Used

```
MediaPipe Hand Landmark Map:

        8 (Index Tip)
        |
    7   |
    |   6
    5   |
     \  4 (Thumb Tip)  ← CLICK: measure distance 4 ↔ 8
      \ |
  9 ── MCP (Middle Finger MCP = Landmark 9)  ← CURSOR ANCHOR
```

| Gesture | Trigger | How to Perform |
|---|---|---|
| **MOVE** | Default state (always active) | Hold hand open in front of camera |
| **CLICK** | Thumb Tip (LM4) ↔ Index Tip (LM8) distance < threshold | Pinch thumb and index finger together |
| **SWIPE_RIGHT** | Hand moves right quickly | Sweep hand to your right |
| **SWIPE_LEFT** | Hand moves left quickly | Sweep hand to your left |

> **Mirror Note:** Camera X-axis is mirrored so gestures feel natural — moving your hand to the right moves the cursor to the right on screen.

---

## Calibration

All thresholds are defined as constants at the top of `gesture_engine.py` and are clearly commented. Edit them to suit your environment:

```python
# ── Target Resolution ───────────────────────────────────────────────────────
TARGET_WIDTH  = 1920   # Change to your kiosk screen width
TARGET_HEIGHT = 1080   # Change to your kiosk screen height

# ── EMA Smoothing ───────────────────────────────────────────────────────────
EMA_ALPHA = 0.20       # 0.10 = very smooth (laggy) | 0.50 = responsive (jittery)

# ── Pinch / Click ───────────────────────────────────────────────────────────
PINCH_THRESHOLD       = 0.055  # Smaller = tighter pinch required
PINCH_DEBOUNCE_FRAMES = 3      # Frames pinch must be held before click fires

# ── Swipe ───────────────────────────────────────────────────────────────────
SWIPE_VELOCITY_THRESHOLD = 0.018  # Larger = harder to trigger swipe
SWIPE_COOLDOWN_FRAMES    = 20     # Frames between consecutive swipes

# ── Camera ──────────────────────────────────────────────────────────────────
CAMERA_INDEX  = 0    # 0 = default webcam | 1 = second camera
TARGET_FPS    = 60   # Processing rate cap

# ── WebSocket ────────────────────────────────────────────────────────────────
WS_PORT = 8765       # Change if port is in use
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'websockets'`

You ran the script with a different Python than where the packages are installed.  
**Fix:** Always activate the virtual environment first:
```powershell
.venv\Scripts\Activate.ps1
python gesture_engine.py
```
Or run explicitly via the venv Python:
```powershell
.venv\Scripts\python.exe gesture_engine.py
```

---

### `Failed to open webcam. Check CAMERA_INDEX`

- Your webcam is index `0` by default. If you have multiple cameras, try `CAMERA_INDEX = 1` or `2`.
- Make sure no other application (Teams, Zoom, OBS) has exclusive lock on the camera.

---

### Cursor is very jittery

Lower `EMA_ALPHA` in `gesture_engine.py`:
```python
EMA_ALPHA = 0.10   # smoother (was 0.20)
```

---

### Swipes trigger accidentally

Increase `SWIPE_VELOCITY_THRESHOLD`:
```python
SWIPE_VELOCITY_THRESHOLD = 0.030   # harder to trigger (was 0.018)
```

---

### Port 8765 is already in use

Change `WS_PORT` to any free port (e.g. `8766`) and update your frontend's WebSocket URL accordingly.

---

### Slow performance / high CPU

- Set `model_complexity=0` in `gesture_engine.py` (already the default — lightest model).
- Lower `TARGET_FPS` to `30`.
- Lower camera resolution: `CAMERA_WIDTH = 320`, `CAMERA_HEIGHT = 240`.
