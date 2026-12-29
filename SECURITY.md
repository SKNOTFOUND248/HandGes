# Security Policy & Privacy Proofs

HandGes processes live webcam video and controls OS mouse input — both sensitive capabilities. This document explains our security model, privacy guarantees, **verifiable proofs** you can reproduce on your own machine, and how to report vulnerabilities.

---

## Security & Privacy Guarantees

| Guarantee | Implementation |
|---|---|
| **Zero network communication** | No HTTP, socket, WebSocket, telemetry, or cloud API imports exist anywhere in the application. |
| **Zero frame persistence** | Camera frames exist solely in RAM (`numpy.ndarray`) and are overwritten on every capture cycle; nothing is written to disk. |
| **Safe YAML parsing** | Configuration is loaded exclusively via `yaml.safe_load()` (prevents arbitrary Python object execution). |
| **No dynamic code execution** | Zero calls to `eval()`, `exec()`, `pickle`, `subprocess`, or `os.system()`. |
| **Single-instance isolation** | Windows named mutex (`Local\HandGesMouseController`) restricts execution to the current user session and prevents duplicate controllers fighting for the mouse. |
| **Fail-safe input release** | Every exit path (hand loss past grace window, pause, signal, `atexit`, exception `finally`) calls `release_all()` to prevent stuck mouse buttons. |
| **Minimal logging** | `logs/handges.log` is rotated (`1 MB × 3 backups`) and records only startup status, pause/resume state, and errors — never images or landmark coordinates. |
| **No elevated privileges** | Runs as a standard user process (never as a Windows Service or Administrator). |

---

## Reproducible Verification Proofs

Because HandGes is fully open-source, you do not have to take these claims on faith. Run the checks below directly in the repository root.

### Proof 1 — Static audit (0 network, 0 disk frame writes, 0 unsafe exec)

Run this in PowerShell from the repo root:

```powershell
.\.venv\Scripts\python.exe -c "
import pathlib, re
patterns = {
    'network_imports': r'\b(socket|urllib|http\.client|requests|httpx|aiohttp|ftplib|smtplib|websocket)\b',
    'frame_disk_write': r'\b(imwrite|VideoWriter\(|imencode|tofile|save\()',
    'unsafe_exec': r'\b(eval\(|exec\(|pickle|subprocess|os\.system|shell\s*=\s*True)\b',
    'button_release': r'release_all|on_hand_lost|atexit\.register',
}
for name, pat in patterns.items():
    hits = [
        f'{f.name}:{i}: {line.strip()}'
        for f in sorted(pathlib.Path('.').glob('*.py'))
        for i, line in enumerate(f.read_text(encoding='utf-8').splitlines(), 1)
        if re.search(pat, line)
    ]
    print(f'=== {name} ({len(hits)} hits) ===')
    for h in hits:
        print(' ', h)
"
```

Verified output against this codebase:

```text
=== network_imports (0 hits) ===
=== frame_disk_write (0 hits) ===
=== unsafe_exec (0 hits) ===
=== button_release (10 hits) ===
  controller.py:112: def release_all(self) -> None:
  controller.py:121: def on_hand_lost(self) -> None:
  controller.py:123: self.release_all()
  controller.py:130: self.release_all()
  controller.py:172: self.release_all()
  main.py:180: atexit.register(self.controller.release_all)
  main.py:189: self.controller.release_all()
  main.py:318: self.controller.on_hand_lost()
  main.py:355: self.controller.release_all()
  main.py:432: self.controller.release_all()
```

*(Note: line numbers above may shift slightly after future edits; re-run the command anytime to verify current HEAD.)*

### Proof 2 — Offline execution

After dependencies and `models/hand_landmarker.task` are installed locally, you can **disconnect Wi-Fi / unplug Ethernet** (or block `.venv\Scripts\python.exe` and `.venv\Scripts\pythonw.exe` in Windows Firewall) and HandGes runs identically with zero errors.

### Proof 3 — Model provenance & integrity

The only external asset used at runtime is Google's official MediaPipe HandLandmarker model (`models/hand_landmarker.task`), downloaded once by the user from:

```text
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

You can record and verify its SHA-256 hash after download:

```powershell
Get-FileHash models\hand_landmarker.task -Algorithm SHA256
```

### Proof 4 — Safe shutdown & button-release tests

Run the automated test suite verifying that held mouse buttons are released on hand loss and pause transitions:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Proof 5 — Clean Git boundaries

[`.gitignore`](.gitignore) excludes `.venv/`, `logs/`, Python caches, and `models/*.task` so local logs and binaries are never accidentally pushed to a public repository.

---

## Known Limitations & Threat Model

HandGes is designed for **personal desktop convenience**, not high-security authentication:

- **Physical camera visibility:** Anyone standing in view of your webcam while HandGes is active (unpaused) could move your cursor. Use `Ctrl + Alt + P` or the tray icon to pause when stepping away.
- **Global hotkey scope:** `pynput.keyboard.GlobalHotKeys` registers a listener only for the configured pause shortcut (`<ctrl>+<alt>+p`) and does not log or store keystrokes.
- **Dependency supply chain:** Like any Python project, keep dependencies pinned/reviewed in `requirements.txt` and run inside an isolated virtual environment (`.venv`).
- **Windows desktop access:** Opening `config.yaml` from the tray menu uses `os.startfile(config_path)` on the resolved `config.yaml` path only.

---

## Supported Versions

Only the latest commit on the `main` branch receives security fixes.

## Reporting a Vulnerability

If you discover a security issue (e.g., unsafe config handling, unintended file/network I/O, or stuck-input exploit):

1. **Do not** open a public issue with exploit details.
2. Report privately via GitHub **Security Advisories** (*Security → Report a vulnerability*) on the repository, or contact the maintainer directly.
3. Include a minimal reproduction, affected file/line, and expected vs. actual behavior.
4. You can expect an initial response within 7 days and a verified fix committed to `main` as quickly as possible.
