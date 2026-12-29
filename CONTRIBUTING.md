# Contributing to HandGes

Thank you for helping improve HandGes! Whether you're tuning smoothing math, fixing a webcam quirk, or adding a new gesture, these guidelines keep the project fast, safe, and easy to maintain.

---

## Development Setup

1. **Fork & clone** the repository:
   ```powershell
   git clone https://github.com/<your-username>/handges.git
   cd handges
   ```
2. **Create a Python 3.11 virtual environment** (using [`uv`](https://docs.astral.sh/uv/) or `venv`):
   ```powershell
   uv venv --python 3.11 .venv
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt
   ```
3. **Download the MediaPipe model** into `models/hand_landmarker.task` (see [`README.md`](README.md#2-download-the-mediapipe-model)).
4. **Verify tests pass:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

---

## Core Design Invariants

Every pull request must preserve these four rules:

1. **100% local & zero frame persistence:** Never add telemetry, cloud calls, HTTP clients, or image/video writes (`cv2.imwrite`, `VideoWriter`, etc.).
2. **No stuck mouse buttons:** Any new state or early return in `controller.py` / `main.py` must release held buttons via `release_all()` on hand loss, pause, error, or shutdown.
3. **No legacy `mp.solutions` dependency:** Keep all tracking on `mediapipe.tasks` and debug drawing on pure OpenCV.
4. **Headless by default:** Never open a GUI/preview window unless `--debug` is explicitly passed.

---

## Architecture Quick Map

- `camera.py` — Threaded latest-frame capture (never blocks consumer with stale frames).
- `tracker.py` — MediaPipe Tasks `HandLandmarker` wrapper (`delegate`: `auto` | `gpu` | `cpu`).
- `mapping.py` — DPI-aware multi-monitor coordinate mapping, sensitivity scaling, weighted palm centroid, outlier jump gate.
- `filters.py` — One Euro 1D/2D filter, soft micro-jitter deadzone, decoupled `CursorInterpolator`.
- `gestures.py` — Pure palm-normalized geometry, pinch hysteresis, frame debounce.
- `controller.py` — Injectable mouse state machine (always testable with a mock mouse).
- `tray.py` — `pystray` tray icon using `assets/logo.png`.
- `main.py` — Config loading, logging, single-instance mutex, hotkey, adaptive FPS, `--debug`.

---

## Coding Guidelines

- Target **Python 3.11+** with clear type annotations (`from __future__ import annotations`).
- Keep pure math (`filters.py`, `gestures.py`, `mapping.py`) decoupled from OS/hardware calls so tests run headlessly in `< 1 s`.
- Add every tunable magic number to `config.yaml` with a sensible default and short comment.
- Use `yaml.safe_load` — never `yaml.load`.
- Keep changes focused: one logical feature or fix per PR.

---

## Testing Expectations

- Add or update unit tests in `tests/` for any change to:
  - `filters.py` → `tests/test_filters.py`
  - `mapping.py` → `tests/test_mapping.py`
  - `gestures.py` or `controller.py` → `tests/test_gestures.py`
- Run the full suite before committing:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- For visual/hardware changes (`camera.py`, `tracker.py`, `tray.py`), test live with:
  ```powershell
  .\.venv\Scripts\python.exe main.py --debug
  ```

---

## Commit Style

HandGes uses concise **Conventional Commits**:

- `feat(scope): ...` — new user-facing feature
- `fix(scope): ...` — bug fix
- `perf(scope): ...` — FPS, latency, or smoothing improvement
- `test: ...` — unit or integration tests
- `docs: ...` — README, instructions, security, or comments
- `chore: ...` — tooling, config, dependencies

Examples:
```text
perf(tracker): add WebGPU delegate support with automatic CPU fallback
feat(mapping): use weighted palm centroid anchor and outlier jump gate
test: cover deadzone, interpolator, palm centroid, spike gate, and pre-pinch damping
```

---

## Pull Request Checklist

- [ ] Code follows the four core invariants above (local-only, no saved frames, safe button release, no preview without `--debug`).
- [ ] New parameters are documented in `config.yaml` and `README.md`.
- [ ] `pytest -v` passes with zero failures.
- [ ] No `.venv/`, `logs/`, or `models/*.task` files are staged.
- [ ] Commit messages match the style above.

---

## Reporting Bugs & Suggesting Features

When opening an issue, please include:
- Windows version, Python version, GPU model, and webcam model (if relevant)
- Relevant lines from `logs/handges.log` (logs contain no images or personal data)
- Whether the issue reproduces with `tracker.delegate: cpu` and `main.py --debug`
