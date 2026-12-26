# 🖱️ Virtual Gesture Mouse

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7?style=for-the-badge&logo=google&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Linux%20(X11%20%7C%20Wayland)-FCC624?style=for-the-badge&logo=linux&logoColor=black)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)

A headless, angle-invariant Linux virtual mouse controller powered by **OpenCV**, **MediaPipe Hand Landmarker**, and **PyAutoGUI** (with automatic Linux display-server detection and optional `python-uinput` Wayland support). Runs silently in the background via webcam with **no preview window** shown on screen.

---

## 📖 Overview

**Virtual Gesture Mouse** turns a standard webcam into a responsive, hands-free desktop pointer for Linux without cluttering your workspace with a camera window (`cv2.imshow` is never used).

Instead of fragile 2D `x`/`y` coordinate checks that break whenever your hand tilts or moves closer to the lens, `src/hand_tracker.py` computes **isotropic 3D Euclidean distances** (`x`, `y`, `z`) normalized by your palm size (`WRIST [0]` → `MIDDLE_MCP [9]`). On top of those measurements, `src/gesture_mouse.py` runs a **One-Euro-style velocity-adaptive cursor filter**, a **hysteresis-protected gesture state machine**, and a **float scroll accumulator** for rock-steady precision and smooth scrolling.

---

## ✨ Key Features

- **👻 Silent Background Tracking (`src/gesture_mouse.py`)**:
  - Captures webcam frames headlessly in the background with `CAP_PROP_BUFFERSIZE = 1` and zero `cv2.imshow` / `namedWindow` / `waitKey` calls.
  - Emits concise terminal event logs (`Tracking Started`, `Move`, `Single Click`, `Double Click`, `Right Click`, `Scroll Down`, `Scroll Up`, `Tracking Stopped`).
- **📐 3D Angle- & Scale-Invariant Hand Tracking (`src/hand_tracker.py`)**:
  - Supports both the modern **MediaPipe Tasks API** (`mediapipe.tasks.python.vision.HandLandmarker` in `RunningMode.VIDEO` for Python 3.9–3.14+) and legacy `mp.solutions.hands` fallback.
  - Evaluates finger extension (`dist(WRIST, TIP) > dist(WRIST, PIP) * 1.15`) and thumb state in 3D space, handling both **left and right hands** (with automatic mirror correction for horizontally flipped frames) across roll, pitch, and yaw rotations.
- **🎯 Rock-Steady Adaptive Cursor Control (`AdaptiveCursorFilter`)**:
  - Tracks the sub-pixel midpoint between **Index (`8`)** and **Middle (`12`)** fingertips mapped inside `FRAME_REDUCTION` margins to full screen bounds.
  - Uses a One-Euro-style smoothed vector-velocity filter (`MIN_SMOOTHING = 0.08` when stationary → `MAX_SMOOTHING = 0.85` during rapid sweeps) combined with a `3.0` px `DEADZONE` to eliminate micro-jitter without lag.
- **👆 Two-Finger Tap & Pinch Clicking with Hysteresis**:
  - **Left Single & Double Click**: Non-blocking `DOUBLE_CLICK_WINDOW` (`0.45s`) state machine triggered when Index & Middle snap from separated V-shape (`>= 0.45`) to connected (`<= 0.35`), locking the cursor steady during the tap window so clicks land accurately on target.
  - **Right Click**: Thumb (`4`) + Middle (`12`) 3D pinch (`<= 0.32`) while Index stays extended, gated by frame debounce (`2` frames), release latch, and a `0.6s` cooldown.
- **📜 Smooth Continuous Scrolling**:
  - **Fist (`0` fingers)** scrolls down continuously and **Open Palm (`5` fingers)** scrolls up continuously using hysteresis exit thresholds (`FIST_EXIT_WRIST_RATIO`, `PALM_EXIT_WRIST_RATIO`) and a time-based float accumulator (`SCROLL_SPEED`, `SCROLL_DELAY`, `SCROLL_INVERT`).
- **🐧 Linux Display-Server Awareness & Clean Shutdown**:
  - Detects **X11** vs **Wayland** via `XDG_SESSION_TYPE`, `WAYLAND_DISPLAY`, and `DISPLAY` before lazily importing `pyautogui` (avoiding `DISPLAY` import crashes on Wayland/headless setups).
  - Supports `PyAutoGUIBackend` (`pyautogui.PAUSE = 0.0`, `FAILSAFE = False`) on X11, optional `UinputWaylandBackend` (`python-uinput` via `/dev/uinput`) or `--allow-xwayland` on Wayland, and graceful cleanup on `q`, `Esc`, `Ctrl+C` (`SIGINT`), or `SIGTERM`.

---

## 🖐️ Gesture Controls

| Gesture | Hand Pose | Detection Rule | Action |
| :--- | :--- | :--- | :--- |
| **Move Cursor** | Index (`8`) + Middle (`12`) extended & touching | `dist(8, 12) / palm_size <= 0.35` | Smooth cursor movement (midpoint of `8` & `12`) |
| **Single Left-Click** | V-shape → tap Index & Middle together once | `>= 0.45` → `<= 0.35`, no 2nd tap in `0.45s` | Single left-click (`"Single Click"`) |
| **Double Left-Click** | V-shape → tap Index & Middle together twice | Two taps within `0.45s` | Double left-click (`"Double Click"`) |
| **Right-Click** | Thumb (`4`) + Middle (`12`) pinch, Index up | `dist(4, 12) / palm_size <= 0.32` (`0.6s` cooldown) | Right-click (`"Right Click"`) |
| **Scroll Down** | Closed Fist (`0` fingers extended) | Wrist-to-tip / wrist-to-PIP `<= 1.15` (exit `1.24`) | Continuous smooth scroll down (`"Scroll Down"`) |
| **Scroll Up** | Open Palm (`5` fingers extended) | All 5 fingers extended (exit `1.06`) | Continuous smooth scroll up (`"Scroll Up"`) |

> **Note:** All proximity thresholds are dimensionless ratios scaled by `palm_size` = 3D Euclidean distance between `WRIST (0)` and `MIDDLE_MCP (9)`.

---

## 🏗️ Processing Pipeline

```text
Webcam (/dev/video*)
   │
   ▼
OpenCV Silent Capture (cv2.VideoCapture, horizontal mirror flip, no GUI window)
   │
   ▼
MediaPipe Hand Landmarker (VIDEO mode, 21 3D landmarks + Left/Right handedness)
   │
   ▼
3D Palm-Size Normalization (x*W, y*H, z*W scaled by dist(WRIST, MIDDLE_MCP))
   │
   ▼
Gesture State Machine (Fist/Palm Hysteresis · V-Shape Tap Timer · Pinch Cooldown)
   │
   ├──► AdaptiveCursorFilter (One Euro velocity EMA + 3 px deadzone)
   └──► Continuous Float Scroll Accumulator (SCROLL_SPEED / SCROLL_DELAY)
   │
   ▼
Linux Input Backend (X11 PyAutoGUI / Wayland python-uinput / XWayland fallback)
```

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python `3.10+` (verified on Python `3.14.8`) |
| **Computer Vision** | `opencv-python` (`cv2.VideoCapture`, frame mirroring & BGR→RGB) |
| **Hand Tracking** | `mediapipe` (`HandLandmarker` Tasks API + legacy `solutions.hands` fallback) |
| **Math & Filtering** | `numpy`, 3D Euclidean geometry, One-Euro-style `AdaptiveCursorFilter` |
| **Desktop Automation** | `pyautogui` (`python3-Xlib`, `PAUSE = 0.0`) on X11; optional `python-uinput` on Wayland |
| **Testing** | Python `unittest` & `unittest.mock` |

---

## 📂 Project Structure

```text
virtual-gesture-mouse/
├── models/
│   └── hand_landmarker.task   # MediaPipe Hand Landmarker float16 model (auto-downloaded if missing)
├── src/
│   ├── __init__.py
│   ├── gesture_mouse.py       # Headless controller, adaptive filter, Linux backends, CLI
│   └── hand_tracker.py        # 3D MediaPipe wrapper, palm-size normalization, finger classifier
├── tests/
│   └── test_gesture_mouse.py  # Unit tests (SO(3) 3D invariance, taps, scroll, backends, cleanup)
├── .gitignore                 # Excludes .venv/, __pycache__/, *.py[cod], *.tmp, .pytest_cache/
├── LICENSE                    # MIT License
├── requirements.txt           # Core Python dependencies
└── README.md
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/santosh23i/virtual-gesture-mouse.git
cd virtual-gesture-mouse
```

### 2. Install Linux System Packages

On **Kali Linux, Ubuntu, or Debian**, install Python virtual environment tools and the system dependencies required by `pyautogui`:

```bash
sudo apt update
sudo apt install -y python3-venv python3-tk python3-dev scrot
```

### 3. Configure Webcam Permissions (`video` group)

Verify your camera device and add your user to the `video` group if needed:

```bash
ls -l /dev/video*
sudo usermod -aG video "$USER"
```

Log out and log back in for the group membership to take effect, then verify with `groups`.

### 4. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Model Asset:** `models/hand_landmarker.task` is bundled/expected for MediaPipe's Hand Landmarker task API (`mediapipe >= 0.10.30` / `1.x`). If missing at startup, `ensure_hand_landmarker_model()` in `src/hand_tracker.py` downloads it automatically from Google's official MediaPipe storage bucket.

---

## 💻 Usage & Configuration

### Running the Controller

Activate the virtual environment and start tracking silently in the background:

```bash
source .venv/bin/activate
python src/gesture_mouse.py
```

Or run as a Python module:

```bash
python -m src.gesture_mouse
```

Press **`q`**, **`Esc`**, or **`Ctrl+C`** in the terminal to stop tracking and release the webcam cleanly.

### Default Constants (`src/gesture_mouse.py`)

| Constant | Default | Description |
| :--- | :--- | :--- |
| `CAMERA_INDEX` | `0` | Default OpenCV webcam index |
| `FRAME_WIDTH` / `FRAME_HEIGHT` | `640` / `480` | Requested capture resolution in pixels |
| `FRAME_REDUCTION` | `100` | Active tracking margin inset from frame borders (px) |
| `DEADZONE` | `3.0` | Minimum screen-pixel movement before updating cursor |
| `MIN_SMOOTHING` / `MAX_SMOOTHING` | `0.08` / `0.85` | Adaptive smoothing bounds (still vs. fast hand motion) |
| `CONNECT_THRESHOLD` / `SEPARATE_THRESHOLD` | `0.35` / `0.45` | 3D normalized Index–Middle connect & V-shape hysteresis thresholds |
| `PINCH_CONNECT_THRESHOLD` / `PINCH_SEPARATE_THRESHOLD` | `0.32` / `0.42` | 3D normalized Thumb–Middle pinch enter & release thresholds |
| `FIST_EXIT_WRIST_RATIO` / `PALM_EXIT_WRIST_RATIO` | `1.24` / `1.06` | Hysteresis exit ratios for Fist and Open Palm stability |
| `DOUBLE_CLICK_WINDOW` | `0.45` s | Maximum interval between two taps for double left-click |
| `RIGHT_CLICK_COOLDOWN_SECONDS` | `0.6` s | Cooldown preventing repeated right-click triggers |
| `GESTURE_DEBOUNCE_FRAMES` | `2` | Consecutive frames required to confirm a right-click pinch |
| `SCROLL_SPEED` / `SCROLL_DELAY` | `15.0` / `0.04` s | Continuous scroll rate (steps/sec) and minimum emit interval |
| `SCROLL_INVERT` | `False` | Flip Fist/Open Palm scroll direction |
| `MIN_DETECTION_CONFIDENCE` | `0.7` | Minimum MediaPipe hand detection confidence |

### CLI Options

View all flags with `python src/gesture_mouse.py --help`:

```bash
python src/gesture_mouse.py \
  --camera 0 \
  --margin 100 \
  --deadzone 3.0 \
  --min-smoothing 0.08 \
  --max-smoothing 0.85 \
  --double-click-window 0.45 \
  --right-click-cooldown 0.6 \
  --scroll-speed 15.0 \
  --scroll-delay 0.04
```

Additional supported flags: `--width`, `--height`, `--scroll-invert`, `--confidence`, `--debounce`, `--allow-xwayland`, `--screen-width`, `--screen-height`.

---

## 🖥️ Linux Display Server Support (X11 & Wayland)

At startup, `detect_display_server()` inspects `XDG_SESSION_TYPE`, `WAYLAND_DISPLAY`, and `DISPLAY`:

- **X11 (`x11`)**: Uses `PyAutoGUIBackend` (`python3-Xlib`) with `pyautogui.PAUSE = 0.0` and `pyautogui.FAILSAFE = False` for low-latency desktop cursor movement, clicks, and scrolling.
- **Wayland (`wayland`)**: Wayland blocks synthetic X11/XTest events across native Wayland windows, so `PyAutoGUI` alone cannot control the global compositor cursor.
  1. **Native Virtual Pointer (`python-uinput`)**: If `python-uinput` is installed and `/dev/uinput` is writable, `select_mouse_backend()` automatically activates `UinputWaylandBackend`:
     ```bash
     pip install python-uinput
     sudo modprobe uinput
     echo 'KERNEL=="uinput", MODE="0660", GROUP="input"' | sudo tee /etc/udev/rules.d/99-uinput.rules
     sudo udevadm control --reload-rules && sudo udevadm trigger
     sudo usermod -aG input "$USER"
     ```
     Log out and back in, and optionally pass your display dimensions if auto-detection (`wlr-randr` / `tkinter`) falls back to `1920x1080`:
     ```bash
     python src/gesture_mouse.py --screen-width 1920 --screen-height 1080
     ```
     *(Security note: Adding a user to the `input` group grants broad input-device access; configure only if needed.)*
  2. **XWayland Testing Fallback**: If `DISPLAY` is active on Wayland and you only need to control XWayland windows, run:
     ```bash
     python src/gesture_mouse.py --allow-xwayland
     ```
  3. **Alternative Options**: Switch to an X11 session from your login manager for full `PyAutoGUI` compatibility, or use system tools like `ydotool` (`ydotoold`).

---

## 🧪 Testing & Verification

Run the automated test suite from the project root:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The suite verifies:
- `SO(3)` 3D rotation invariance (pitch, yaw, roll) and scale invariance across left & right hands
- Blank-frame headless execution through `MediaPipe HandLandmarker`
- Adaptive velocity filtering, screen mapping, and deadzone micro-jitter suppression
- V-shape single/double tap state machine with hysteresis and `DOUBLE_CLICK_WINDOW`
- Fist/Open Palm continuous scrolling with hysteresis, float accumulation, and `SCROLL_INVERT`
- Thumb + Middle pinch right-click debounce and cooldown
- X11/Wayland detection, Wayland fallback errors, zero-`PAUSE` PyAutoGUI config, and clean resource release on `KeyboardInterrupt`

---

## 🛠️ Troubleshooting

| Issue | Resolution |
| :--- | :--- |
| **Unable to open webcam** | Check `ls -l /dev/video*`, ensure no other app holds the camera, confirm `video` group membership (`sudo usermod -aG video "$USER"`), or try `--camera 1`. |
| **Wayland error on startup** | Configure `python-uinput` + `/dev/uinput` permissions, pass `--allow-xwayland` for XWayland-only apps, or switch to an X11 desktop session. |
| **Model missing (`hand_landmarker.task`)** | Ensure internet connectivity on first run so `src/hand_tracker.py` can download the model into `models/hand_landmarker.task`. |
| **Jittery cursor or missed taps** | Tune `--deadzone`, `--min-smoothing`, `--max-smoothing`, or ensure even lighting with your full hand inside the frame. |
| **Scroll feels too fast/slow** | Adjust `--scroll-speed` and `--scroll-delay`, or pass `--scroll-invert` to reverse Fist/Palm direction. |

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Make your changes and run `.venv/bin/python -m unittest discover -s tests -v`.
4. Commit your changes (`git commit -m "Add your feature"`).
5. Push your branch and open a Pull Request.

---

## 👨‍💻 Author

**Santosh Ingle**

- GitHub: [@santosh23i](https://github.com/santosh23i)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
