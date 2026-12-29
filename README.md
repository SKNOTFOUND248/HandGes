<div align="center">
  <img src="assets/logo.png" width="140" alt="HandGes Logo" />

  <h1>HandGes</h1>

  <p><strong>Smooth, local-only Windows hand-gesture mouse controller.</strong><br/>
  No training. No cloud. No saved video. Just your webcam, MediaPipe Tasks (WebGPU/CPU), and a silky 90 Hz cursor.</p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11" />
    <img src="https://img.shields.io/badge/Platform-Windows-0078D6?logo=windows&logoColor=white" alt="Windows" />
    <img src="https://img.shields.io/badge/MediaPipe-Tasks_API-0097A7?logo=google&logoColor=white" alt="MediaPipe Tasks" />
    <img src="https://img.shields.io/badge/Acceleration-WebGPU_%2F_CPU-10B981" alt="WebGPU / CPU" />
    <img src="https://img.shields.io/badge/OpenCV-5.x-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV" />
    <img src="https://img.shields.io/badge/NumPy-2.x-013243?logo=numpy&logoColor=white" alt="NumPy" />
    <img src="https://img.shields.io/badge/Tests-39_passing-22C55E?logo=pytest&logoColor=white" alt="Tests passing" />
    <img src="https://img.shields.io/badge/Privacy-100%25_Local-0F766E" alt="100% Local Privacy" />
  </p>

  <p>
    <a href="#key-features">Features</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#gestures">Gestures</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="#configuration">Configuration</a> ·
    <a href="#benchmarks">Benchmarks</a> ·
    <a href="CONTRIBUTING.md">Contributing</a> ·
    <a href="SECURITY.md">Security</a>
  </p>
</div>

---

## Key Features

- **⚡ WebGPU-Accelerated Tracking** — Explicitly uses MediaPipe Tasks `HandLandmarker` on GPU (`delegate: auto` with automatic CPU fallback) for `~3.6 ms/frame` inference.
- **🧲 Magnetic UI Target Snapping** — Uses Windows UI Automation on an async background thread (`magnet.py`) to gently pull the cursor toward small clickable **buttons, tabs, links, checkboxes, and menu items** (boosted during pre-pinch, ignores large containers).
- **🎯 Nonlinear Trackpad Acceleration Curve** — Symmetric center-anchored curve (`accel_strength: 0.45`) giving **~2× finer precision** in the middle of your screen while preserving effortless corner reach.
- **🚀 Clamped Velocity Prediction** — Adds a bounded **`18 ms` velocity lead** (`prediction_s: 0.018`, zeroed on direction reversal) to mask webcam USB/shutter lag with no overshoot.
- **🧈 90 Hz Decoupled Cursor Interpolation** — Moves the OS cursor at `90 Hz` between camera frames using critically-damped smoothing, **weighted rigid palm centroid**, **outlier jump rejection**, **One Euro filtering**, and a **1.8 px micro-jitter deadzone**.
- **👌 Calibrated Click & Drag Stability** — Real-hand calibrated pinch thresholds (`0.25` / `0.32`), **fingertip separation guard** (rejects closed-fist false clicks), **foreshortening guard**, **1-frame deep clean tap**, **pre-pinch damping**, and cursor freeze during clicks.
- **⌨️ Global Hotkeys & Tray Control** — `Ctrl + Alt + P` pauses/resumes, **`Ctrl + Alt + Q`** exits cleanly from anywhere, and the `pystray` tray icon uses `assets/logo.png` with live active/paused badge.
- **💫 Optional Cursor Feedback Ring (`hud.py`)** — Click-through Vision Pro-style pinch arc, click flash, drag & snap ring. **Off by default** (`hud.enabled: false`) for maximum smoothness and zero compositor overhead — turn it on anytime in `config.yaml`.
- **🔒 100% Local & Safe** — Zero network calls, zero saved frames, single-instance mutex, `0.18 s` blur grace window, and guaranteed `release_all()` on hand loss, pause, error, or exit.

---

## Why HandGes?

Most DIY hand-tracking mouse scripts feel jittery, laggy, and unreliable on everyday laptop webcams. HandGes fixes those root causes in software:

| Problem in typical scripts | How HandGes solves it |
|---|---|
| Cursor shakes from single-landmark noise | **Weighted rigid palm centroid** (`0, 5, 9, 13, 17`) + **outlier jump gate** |
| Low-light / YUY2 capture throttles at ~15 FPS | Requests **`MJPG`** capture + conditional **gamma boost** only when frames are dim |
| CPU inference steals headroom & feels sluggish | Explicit **WebGPU GPU delegate** (`auto` with seamless CPU fallback) |
| Staircase cursor motion at webcam rate | Decoupled **90 Hz critically-damped interpolation thread** |
| Pinching nudges the cursor off small buttons | **Pre-pinch damping** + **palm-normalized hysteresis** + cursor freeze on click |
| Single blurred frame resets tracking | **`0.18 s` blur grace window** + **`15 FPS` idle scan** for instant wake-up |
| Stuck mouse button on crash or hand loss | `release_all()` enforced on hand loss, pause, signal, `atexit`, and `finally` |

---

## Tech Stack & Frameworks

| Layer | Technology | Role |
|---|---|---|
| Hand Tracking | **MediaPipe Tasks (`HandLandmarker`)** | 21-point hand landmarks in `VIDEO` mode (not legacy `mp.solutions`) |
| GPU Acceleration | **LiteRT WebGPU Delegate** | Hardware-accelerated inference with automatic XNNPACK CPU fallback |
| Video Capture | **OpenCV (`cv2`)** | Threaded DirectShow capture, `MJPG`, mirroring, conditional gamma, debug overlay |
| Math & Arrays | **NumPy** | Landmark arrays, normalization, and low-light LUT preprocessing |
| Cursor Smoothing | **One Euro + 90 Hz Predicted Chase** | Adaptive smoothing, micro-jitter deadzone, clamped 18 ms velocity lead |
| Target Assist | **Windows UI Automation (`comtypes`)** | Async magnetic snapping to clickable buttons, tabs, links, checkboxes |
| Visual Feedback | **Click-Through HUD (`tkinter` + Win32)** | Minimal Vision Pro-style pinch arc, click pop, drag & snap ring |
| OS Input & Hotkey | **`pynput`** | Mouse movement/clicks/scroll and global `<ctrl>+<alt>+p` pause hotkey |
| System Tray | **`pystray` + Pillow** | Background tray app using `assets/logo.png` with live active/paused badge |
| Config & Tests | **PyYAML + `pytest`** | Clean YAML tuning (`yaml.safe_load`) and deterministic unit tests |

---

## Benchmarks

Measured on a Windows laptop with an **NVIDIA GeForce RTX 3050 Laptop GPU** and built-in `640×480` webcam:

| Metric | Default / CPU | HandGes Upgrade | Improvement |
|---|---|---|---|
| MediaPipe inference latency | `9.22 ms/frame` (`CPU` / XNNPACK) | **`3.59 ms/frame`** (`WebGPU`) | **2.6× faster** (~279 max FPS) |
| Webcam capture rate | `15.5 FPS` (default YUY2) | **`24.8 FPS`** (`MJPG`) | **+60% more real frames** |
| Idle wake-up worst-case delay | `200 ms` (`5 FPS`) | **`≤ 67 ms`** (`15 FPS`) | **3× faster wake-up** |
| Cursor update rate | `15.5 Hz` (tied to camera) | **`90 Hz`** (decoupled ticker) | **5.8× smoother updates** |

*(MediaPipe's `DEFAULT` delegate silently stayed on CPU at `9.91 ms/frame` in testing — HandGes explicitly requests `Delegate.GPU` when `delegate: auto`.)*

---

## Architecture

```mermaid
flowchart LR
    Cam["camera.py<br/>MJPG latest-frame thread"] --> Trk["tracker.py<br/>HandLandmarker (WebGPU/CPU)"]
    Trk --> Map["mapping.py<br/>palm centroid + sensitivity"]
    Map --> Flt["filters.py<br/>One Euro + deadzone"]
    Trk --> Ges["gestures.py<br/>hysteresis + debounce"]
    Flt --> Ctl["controller.py<br/>state machine + pre-pinch"]
    Ges --> Ctl
    Ctl --> Interp["90 Hz Cursor Loop<br/>critically-damped chase"]
    Interp --> OS["Windows Mouse Events"]
    Tray["tray.py + Ctrl+Alt+P"] -.-> Ctl
```

---

## Gestures

| Gesture | Action |
|---|---|
| Move hand | Move cursor (smoothed rigid palm centroid) |
| Thumb + index pinch, quick release | Left click (twice rapidly for double-click) |
| Thumb + index pinch & hold (`0.35 s` or `12 px`) | Drag and drop |
| Thumb + middle pinch | Right click (latched — one click per pinch) |
| Index + middle fingers up, move vertically | Scroll up / down (keep ring & pinky curled) |
| Open palm quick flick up / down | Swipe **+1 / -1** scroll step (great for Reels / Shorts) |
| Closed fist (rock pose ✊) | Pause cursor movement & glide cleanly to screen center |
| Open palm held `1.5 s` | Pause or resume *(optional)* |
| `Ctrl + Alt + P` or tray icon | Global pause / resume |
| `Ctrl + Alt + Q` or tray → **Quit** | Cleanly exit HandGes from anywhere |

---

## Quick Start

### 1. Clone & set up Python 3.11

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```powershell
git clone https://github.com/SKNOTFOUND248/HandGes.git
cd HandGes
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Or with standard Python:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Download the MediaPipe model

The model binary (`~7.8 MB`) is intentionally excluded from Git:

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" `
  -OutFile "models\hand_landmarker.task"
```

### 3. Run

- **Background tray mode (recommended):** double-click [`start_handges.bat`](start_handges.bat)
  - No console window (`pythonw.exe`).
  - HandGes logo appears in the system tray (green dot = Active, grayscale + gray dot = Paused).
  - Right-click for **Pause / Resume**, **Open Config**, or **Quit**.
- **Debug preview mode** (landmarks, resized control box, delegate, live FPS, pinch ratios):
  ```powershell
  .\.venv\Scripts\python.exe main.py --debug
  ```
  Press `Q` or `Esc` to exit.

### How to Turn Off

- **Global quit hotkey (background or debug):** press **`Ctrl + Alt + Q`** from anywhere — releases held mouse buttons and exits cleanly. *(Bare `Esc` only closes the `--debug` window.)*
- **Tray menu:** click the `^` overflow arrow in the Windows taskbar → right-click the **HandGes** logo → **Quit**.
- **Force stop (if tray is hidden):** open Task Manager and end `pythonw.exe`, or run `Get-Process pythonw | Stop-Process` in PowerShell.
- **Disable auto-start:** open `shell:startup` (`Win + R`) and delete the `start_handges.bat` shortcut.

For a short offline cheat sheet, see [`instruction.txt`](instruction.txt).

---

## Auto-Start on Windows Login

1. Press `Win + R`, type `shell:startup`, and press Enter.
2. Create a **shortcut** to `start_handges.bat` inside the Startup folder.

*(Alternatively, schedule `start_handges.bat` in **Task Scheduler** triggered **At log on**. Do not register it as a Windows Service — services are isolated from the interactive desktop and cannot control your mouse.)*

---

## Configuration

Edit [`config.yaml`](config.yaml) (via tray icon → **Open Config**), save, and restart HandGes:

| Key | Default | Purpose |
|---|---|---|
| `camera.fourcc` | `MJPG` | Unlocks higher FPS on most laptop webcams |
| `camera.idle_fps` | `15` | Keeps wake-up fast (`≤ 67 ms`) when hand leaves |
| `camera.low_light_threshold` | `75.0` | Triggers mild gamma boost only when frames are dim |
| `tracker.delegate` | `auto` | `auto` (WebGPU → CPU fallback), `gpu`, or `cpu` |
| `mapping.sensitivity` | `1.0` | `> 1.0` = less hand movement; `< 1.0` = finer precision |
| `mapping.accel_strength` | `0.45` | Trackpad acceleration curve (`0.0` = linear) |
| `mapping.anchor_mode` | `palm_centroid` | `palm_centroid` (steadiest) or `landmark` |
| `mapping.max_jump_norm` | `0.22` | Rejects single-frame blur teleport glitches |
| `mapping.monitor` | `primary` | `primary`, `virtual` (all monitors), or 0-based index |
| `filter.min_cutoff` / `beta` | `0.28` / `0.018` | One Euro smoothing (lower `min_cutoff` = steadier) |
| `filter.deadzone_px` | `2.6` | Locks cursor against tiny stationary jitter |
| `filter.cursor_hz` | `90` | Decoupled OS cursor update rate (`0` disables) |
| `filter.prediction_s` | `0.018` | Clamped velocity lead (`18 ms`) masking webcam lag |
| `magnet.enabled` / `strength` | `true` / `0.42` | Gentle magnetic snapping to clickable UI controls |
| `hud.enabled` | `false` | Optional click-through cursor feedback ring (off by default) |
| `gestures.pinch_start_ratio` / `end_ratio` | `0.25` / `0.32` | Distance-independent pinch hysteresis band |
| `gestures.pre_pinch_ratio` | `0.36` | Damps cursor speed as thumb approaches index tip |
| `gestures.scroll_gain` | `0.08` | Vertical scroll speed multiplier |
| `gestures.enable_palm_pause` | `true` | Set `false` to pause only with hotkey / tray |
| `gestures.enable_fist_recenter` | `true` | Closed fist (rock pose) pauses & centers cursor |
| `gestures.enable_swipe` / `swipe_mode` | `true` / `scroll` | Open-palm flick up/down (`+1`/`-1` scroll or `arrow` keys) |
| `gestures.pause_hold_s` | `1.5` | Hold duration for open-palm pause/resume |
| `controller.pause_hotkey` | `<ctrl>+<alt>+p` | Global pause/resume shortcut |
| `controller.quit_hotkey` | `<ctrl>+<alt>+q` | Global clean exit shortcut (`""` disables) |
| `controller.hand_loss_grace_s` | `0.18` | Ignores brief blur drops before resetting |

---

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Current suite (**39 unit tests**) covers:
- One Euro 1D/2D filtering, jitter attenuation, non-positive `dt`, reset, micro-jitter deadzone
- `CursorInterpolator` convergence, damping scale, clamped velocity prediction & reversal damping
- `ScreenMapper` control box, sensitivity scaling, nonlinear acceleration curve, weighted palm centroid, outlier spike rejection
- Magnetic UI target pull math (`magnet.py`) & headless `CursorHud` state updates
- Scale-invariant pinch ratio, hysteresis, debounce, deep 1-frame tap, closed-fist rejection, scroll/open-palm classification
- State-machine click freeze & snap, twitch-safe drag thresholds, right-click latch, post-scroll cooldown, closed-fist (rock) pause/recenter, open-palm swipe `+1`/`-1` (scroll & arrow modes), hand-loss button release, pre-pinch damping, palm pause toggle

---

## Project Structure

```text
handges/
├── assets/
│   └── logo.png       # Application logo (README & system tray icon)
├── tests/
│   ├── test_filters.py
│   ├── test_gestures.py
│   ├── test_magnet.py
│   └── test_mapping.py
├── camera.py          # Threaded latest-frame MJPG capture + low-light gamma guard
├── tracker.py         # MediaPipe Tasks HandLandmarker (WebGPU/CPU, VIDEO mode)
├── mapping.py         # DPI-aware box, sensitivity, accel curve, palm centroid
├── filters.py         # One Euro 1D/2D, deadzone, 90 Hz predicted CursorInterpolator
├── gestures.py        # Calibrated pinch, separation & foreshortening guards
├── controller.py      # State machine, pre-pinch damping, safe button release
├── magnet.py          # Async Windows UI Automation magnetic target snapping
├── hud.py             # Optional click-through cursor feedback ring (off by default)
├── tray.py            # pystray system tray icon (uses assets/logo.png)
├── main.py            # Entry point, adaptive FPS, Ctrl+Alt+P/Q, single-instance lock
├── config.yaml        # All tunable settings
├── start_handges.bat  # Silent Windows startup launcher (pythonw.exe)
├── instruction.txt    # Plain-text quick user guide
├── CONTRIBUTING.md    # Contribution workflow & design invariants
├── SECURITY.md        # Security model & reproducible verification proofs
└── requirements.txt   # Python dependencies
```

---

## Privacy & Security

- **100% local processing:** No network imports, telemetry, or cloud APIs.
- **No frame storage:** Webcam frames live only in RAM and are never written to disk.
- **Safe input handling:** Held mouse buttons are guaranteed to release on hand loss, pause, exit, or crash.
- **Verifiable claims:** See [`SECURITY.md`](SECURITY.md) for exact static audit commands and line-by-line proofs.

---

## Troubleshooting

- **Camera fails or lags:** Try `camera.index: 1` or `camera.backend: msmf` in `config.yaml`.
- **WebGPU error after a GPU driver update:** Set `tracker.delegate: cpu` in `config.yaml`.
- **Accidental pauses:** Set `gestures.enable_palm_pause: false` and use `Ctrl + Alt + P` or the tray icon.
- **Logs:** Inspect `logs/handges.log` (status and errors only — never frames).

---

## Contributing

Contributions are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a PR.

## Roadmap

- [ ] Optional audio/toast indicator when toggling pause
- [ ] Configurable gesture bindings in `config.yaml`
- [ ] One-click Windows installer / PyInstaller bundle
- [ ] Auto-calibration wizard for lighting and hand distance
