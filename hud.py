"""Click-through transparent cursor feedback ring (Vision Pro-style HUD).

Renders a tiny borderless topmost overlay centered around the live cursor
using Python stdlib tkinter + Win32 WS_EX_TRANSPARENT / WS_EX_NOACTIVATE so
it never intercepts mouse clicks, never steals focus, and shows zero webcam UI.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_TRANSPARENT_KEY = "#010203"
_HUD_SIZE = 58
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000


@dataclass(frozen=True)
class HudState:
    visible: bool = False
    x: int = 0
    y: int = 0
    pinch_progress: float = 0.0   # 0.0 (open) -> 1.0 (pinch threshold)
    state: str = "IDLE"           # IDLE | PINCHED | DRAG | SCROLL | PAUSED
    snapped: bool = False         # True when magnetically locked to a UI target
    flash_kind: str = ""          # "" | "left" | "right"
    flash_until: float = 0.0


class CursorHud:
    """Thread-safe floating cursor feedback ring."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and (sys.platform == "win32")
        self._lock = threading.Lock()
        self._state = HudState()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def update(
        self,
        *,
        visible: bool,
        x: float = 0.0,
        y: float = 0.0,
        pinch_progress: float = 0.0,
        state: str = "IDLE",
        snapped: bool = False,
    ) -> None:
        with self._lock:
            self._state = HudState(
                visible=visible,
                x=int(round(x)),
                y=int(round(y)),
                pinch_progress=max(0.0, min(1.0, float(pinch_progress))),
                state=state,
                snapped=snapped,
                flash_kind=self._state.flash_kind,
                flash_until=self._state.flash_until,
            )

    def flash(self, kind: str = "left", duration_s: float = 0.18) -> None:
        """Trigger a crisp brief ring pop on left/right click."""
        with self._lock:
            s = self._state
            self._state = HudState(
                visible=s.visible,
                x=s.x,
                y=s.y,
                pinch_progress=s.pinch_progress,
                state=s.state,
                snapped=s.snapped,
                flash_kind=kind,
                flash_until=time.monotonic() + duration_s,
            )

    def hide(self) -> None:
        with self._lock:
            self._state = HudState(visible=False)

    def start(self) -> "CursorHud":
        if not self.enabled:
            return self
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_tk,
            name="handges-hud",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _apply_click_through(self, hwnd: int) -> None:
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
        style |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
        user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style)

    def _run_tk(self) -> None:
        try:
            import tkinter as tk
        except Exception as exc:
            logger.info("Cursor HUD disabled (tkinter unavailable): %s", exc)
            return

        root = None
        canvas = None
        try:
            root = tk.Tk()
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.attributes("-transparentcolor", _TRANSPARENT_KEY)
            root.attributes("-alpha", 0.90)
            root.configure(bg=_TRANSPARENT_KEY)
            root.geometry(f"{_HUD_SIZE}x{_HUD_SIZE}+-200+-200")
            root.withdraw()

            canvas = tk.Canvas(
                root,
                width=_HUD_SIZE,
                height=_HUD_SIZE,
                bg=_TRANSPARENT_KEY,
                highlightthickness=0,
                bd=0,
            )
            canvas.pack()

            root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
            self._apply_click_through(hwnd)

            shown = False
            c = _HUD_SIZE // 2
            logger.info("Cursor feedback HUD active (click-through ring)")

            def _tick() -> None:
                nonlocal shown
                if self._stop_event.is_set():
                    root.quit()
                    return

                with self._lock:
                    s = self._state

                now = time.monotonic()
                flashing = now < s.flash_until and s.flash_kind != ""

                if not s.visible or s.state == "PAUSED":
                    if shown:
                        root.withdraw()
                        shown = False
                    root.after(24, _tick)
                    return

                # Only draw when there's useful visual feedback (keeps screen calm!)
                show_ring = flashing or s.snapped or s.pinch_progress > 0.05 or s.state in ("PINCHED", "DRAG", "SCROLL")
                if not show_ring:
                    if shown:
                        root.withdraw()
                        shown = False
                    root.after(16, _tick)
                    return

                if not shown:
                    root.deiconify()
                    self._apply_click_through(hwnd)
                    shown = True

                px = s.x - c
                py = s.y - c
                root.geometry(f"{_HUD_SIZE}x{_HUD_SIZE}+{px}+{py}")

                canvas.delete("all")
                if flashing:
                    col = "#22c55e" if s.flash_kind == "left" else "#c084fc"
                    r = 21
                    canvas.create_oval(c - r, c - r, c + r, c + r, outline=col, width=4)
                elif s.state == "DRAG":
                    r = 16
                    canvas.create_oval(c - r, c - r, c + r, c + r, outline="#f59e0b", width=3)
                elif s.state == "SCROLL":
                    r = 16
                    canvas.create_oval(c - r, c - r, c + r, c + r, outline="#38bdf8", width=2)
                    # Up/down scroll ticks
                    canvas.create_line(c, c - 24, c - 4, c - 20, fill="#38bdf8", width=2)
                    canvas.create_line(c, c - 24, c + 4, c - 20, fill="#38bdf8", width=2)
                    canvas.create_line(c, c + 24, c - 4, c + 20, fill="#38bdf8", width=2)
                    canvas.create_line(c, c + 24, c + 4, c + 20, fill="#38bdf8", width=2)
                else:
                    if s.snapped:
                        r = 19
                        canvas.create_oval(c - r, c - r, c + r, c + r, outline="#34d399", width=2, dash=(4, 3))
                    if s.pinch_progress > 0.05 or s.state == "PINCHED":
                        r = 15
                        extent = 359.9 if s.state == "PINCHED" else max(8.0, s.pinch_progress * 359.9)
                        col = "#10b981" if s.state == "PINCHED" else "#38bdf8"
                        canvas.create_arc(
                            c - r, c - r, c + r, c + r,
                            start=90, extent=-extent,
                            style="arc", outline=col, width=3,
                        )

                root.after(16, _tick)

            root.after(16, _tick)
            root.mainloop()
        except Exception as exc:
            logger.info("Cursor HUD exited: %s", exc)
        finally:
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass
            canvas = None
            root = None
            import gc
            gc.collect()
