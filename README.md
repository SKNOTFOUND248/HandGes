# HandGes

A lightweight, local-only **Windows hand-gesture mouse controller** built with Python 3.11, MediaPipe Tasks `HandLandmarker` (WebGPU/CPU), OpenCV, NumPy, `pynput`, and `pystray`.

No model training, no cloud calls, no saved video — frames are processed strictly in memory and turn your webcam into a smooth, low-latency mouse controller running quietly in your system tray.

## Highlights

- **GPU-accelerated tracking** — Automatically uses **WebGPU** via MediaPipe Tasks (`delegate: auto`) with seamless CPU fallback.
- **Smooth cursor feel** — Combines a **weighted rigid palm centroid** (immune to finger pinching), **outlier jump rejection**, a tuned **One Euro filter**, a **1.8 px micro-jitter deadzone**, **pre-pinch damping**, and a decoupled **90 Hz cursor interpolation thread**.
- **Higher webcam FPS** — Requests **`MJPG`** capture by default (often jumping from ~15 FPS to ~25+ FPS on laptop webcams) with conditional low-light gamma boost only when frames are dim.
- **Safe & lightweight** — Tracks one hand, shows no preview window unless `--debug` is passed, uses a `0.18 s` blur grace window without hard-resetting on single dropped frames, enforces a single-instance mutex, and always releases held mouse buttons on hand loss, pause, or crash.
- **DPI-aware & multi-monitor** — Supports `primary`, `virtual` desktop, or specific monitor indices, plus configurable **`sensitivity`**.
- **Background tray app** — Silent `pythonw.exe` launcher (`start_handges.bat`), dynamic green/gray tray icon, global hotkey (`Ctrl+Alt+P`), and rotating diagnostics log (`logs/handges.log`).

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
    Interp --> OS["Windows Mouse"]
    Tray["tray.py + Ctrl+Alt+P"] -.-> Ctl
```

## Gestures

| Gesture | Action |
|---|---|
| Move hand | Move cursor (smoothed palm centroid) |
| Thumb + index pinch, quick release | Left click (twice for double-click) |
| Thumb + index pinch & hold (`0.35 s` or `12 px`) | Drag and drop |
| Thumb + middle pinch | Right click (latched, one click per pinch) |
| Index + middle fingers up, move vertically | Scroll up / down |
| Open palm held `1.5 s` | Pause or resume *(configurable)* |
| `Ctrl+Alt+P` or tray icon | Global pause / resume |

## Quick Start (Windows)

### 1. Clone & create a Python 3.11 environment

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```powershell
git clone <your-repo-url>
cd handges
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Or with standard `python`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Download the MediaPipe HandLandmarker model

The model binary (`~7.8 MB`) is excluded from Git. Download it into `models/`:

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" `
  -OutFile "models\hand_landmarker.task"
```

### 3. Run

- **Background mode (tray icon, no console):** double-click `start_handges.bat`
- **Debug preview mode** (shows landmarks, active box, delegate, FPS, and pinch ratios):
  ```powershell
  .\.venv\Scripts\python.exe main.py --debug
  ```
  Press `Q` or `Esc` to quit.

For a plain-text end-user cheat sheet, see [`instruction.txt`](instruction.txt).

## Auto-Start at Windows Login

1. Press `Win+R`, enter `shell:startup`, and press Enter.
2. Create a shortcut to `start_handges.bat` inside that Startup folder.

Alternatively, add `start_handges.bat` in **Task Scheduler** with trigger **At log on** (do not install it as a Windows Service, because services cannot control the interactive desktop cursor).

## Configuration (`config.yaml`)

Right-click the tray icon → **Open Config**, edit, save, and restart HandGes.

| Key | Default | Notes |
|---|---|---|
| `camera.fourcc` | `MJPG` | Unlocks higher FPS on most laptop webcams |
| `camera.idle_fps` | `15` | Keeps wake-up fast (`≤67 ms`) when hand leaves |
| `tracker.delegate` | `auto` | `auto` (WebGPU → CPU fallback), `gpu`, or `cpu` |
| `mapping.sensitivity` | `1.0` | `> 1.0` = less hand movement; `< 1.0` = finer precision |
| `mapping.anchor_mode` | `palm_centroid` | `palm_centroid` (steadiest) or `landmark` |
| `mapping.monitor` | `primary` | `primary`, `virtual`, or 0-based monitor index |
| `filter.min_cutoff` / `beta` | `0.4` / `0.015` | One Euro smoothing (lower `min_cutoff` = steadier) |
| `filter.deadzone_px` | `1.8` | Suppresses stationary micro-jitter |
| `filter.cursor_hz` | `90` | Decoupled OS cursor update rate (`0` disables) |
| `gestures.pinch_start_ratio` / `end_ratio` | `0.25` / `0.40` | Palm-normalized pinch hysteresis thresholds |
| `gestures.pre_pinch_ratio` | `0.36` | Damps cursor speed as thumb approaches index tip |
| `gestures.scroll_gain` | `0.08` | Vertical scroll speed multiplier |
| `gestures.enable_palm_pause` | `true` | Set `false` to pause only via hotkey / tray |
| `gestures.pause_hold_s` | `1.5` | Hold duration for open-palm pause/resume |
| `controller.pause_hotkey` | `<ctrl>+<alt>+p` | Global pause/resume shortcut |
| `controller.hand_loss_grace_s` | `0.18` | Ignores brief blur drops before resetting |

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Unit tests cover the One Euro filter, micro-jitter deadzone, 90 Hz cursor interpolator, screen mapping & sensitivity scaling, palm-centroid anchor & outlier jump gate, palm-normalized pinch hysteresis, debounce, scroll/open-palm classification, pre-pinch damping, and button-release safety.

## Project Structure

```text
handges/
├── camera.py          # Threaded latest-frame MJPG capture + low-light gamma guard
├── tracker.py         # MediaPipe Tasks HandLandmarker (WebGPU/CPU, VIDEO mode)
├── mapping.py         # DPI-aware multi-monitor control box, sensitivity, palm centroid
├── filters.py         # One Euro 1D/2D filter, deadzone, 90 Hz CursorInterpolator
├── gestures.py        # Palm-normalized gestures, hysteresis, frame debounce
├── controller.py      # State machine, pre-pinch damping, safe button release
├── tray.py            # pystray system tray icon and menu
├── main.py            # Entry point, adaptive FPS, hotkey, single-instance lock, --debug
├── config.yaml        # All tunable parameters
├── start_handges.bat  # Silent Windows startup launcher (pythonw.exe)
├── instruction.txt    # Offline quick-reference usage guide
├── requirements.txt   # Python dependencies
└── tests/             # pytest unit tests (filters, mapping, gestures, controller)
```

## Troubleshooting

- **Webcam won't open or is sluggish:** Try `camera.index: 1` or `camera.backend: msmf` in `config.yaml`.
- **WebGPU issues after a driver update:** Set `tracker.delegate: cpu` in `config.yaml`.
- **Accidental pauses:** Set `gestures.enable_palm_pause: false` and use `Ctrl+Alt+P` or the tray icon.
- **Diagnostics:** Check `logs/handges.log` (status and errors only — never images).

## Privacy

All frames are processed locally in memory and immediately discarded. Nothing is recorded, saved to disk, or sent over the network.
