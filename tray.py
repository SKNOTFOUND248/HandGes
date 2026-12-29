"""System tray icon for HandGes background control using pystray."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable

import pystray
from PIL import Image, ImageDraw, ImageEnhance

logger = logging.getLogger(__name__)

_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"


def _create_fallback_icon(active: bool, size: int = 64) -> Image.Image:
    """Render a minimal circular status icon if assets/logo.png is missing."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bg = (22, 163, 74, 255) if active else (107, 114, 128, 255)
    ring = (187, 247, 208, 255) if active else (209, 213, 219, 255)

    draw.ellipse((4, 4, size - 4, size - 4), fill=bg, outline=ring, width=4)
    cx, cy = size // 2, size // 2 + 6
    draw.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=(255, 255, 255, 255))
    for dx, dy in ((-14, -14), (-5, -20), (5, -20), (14, -14)):
        draw.ellipse((cx + dx - 3, cy + dy - 3, cx + dx + 3, cy + dy + 3), fill=(255, 255, 255, 255))
    return img


def _create_icon_image(active: bool, size: int = 64) -> Image.Image:
    """Load assets/logo.png for the tray icon, adding a clear status indicator."""
    if not _LOGO_PATH.is_file():
        return _create_fallback_icon(active=active, size=size)

    img = Image.open(_LOGO_PATH).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    if not active:
        img = ImageEnhance.Color(img).enhance(0.0)
        img = ImageEnhance.Brightness(img).enhance(0.75)

    draw = ImageDraw.Draw(img)
    dot_r = max(6, size // 6)
    cx, cy = size - dot_r - 2, size - dot_r - 2
    dot_fill = (34, 197, 94, 255) if active else (156, 163, 175, 255)
    draw.ellipse(
        (cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r),
        fill=dot_fill,
        outline=(15, 23, 42, 255),
        width=max(1, size // 32),
    )
    return img


class TrayApp:
    """Windows system tray icon with Pause/Resume, Open Config, and Quit."""

    def __init__(
        self,
        is_paused: Callable[[], bool],
        on_toggle_pause: Callable[[], None],
        on_quit: Callable[[], None],
        config_path: Path,
    ) -> None:
        self._is_paused = is_paused
        self._on_toggle_pause = on_toggle_pause
        self._on_quit = on_quit
        self._config_path = config_path

        self._active_icon = _create_icon_image(active=True)
        self._paused_icon = _create_icon_image(active=False)

        menu = pystray.Menu(
            pystray.MenuItem(
                lambda item: f"HandGes: {'Paused' if self._is_paused() else 'Active'}",
                None,
                enabled=False,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda item: "Resume" if self._is_paused() else "Pause",
                self._handle_toggle_pause,
                default=True,
            ),
            pystray.MenuItem("Open Config", self._handle_open_config),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._handle_quit),
        )

        self._icon = pystray.Icon(
            "HandGes",
            self._active_icon,
            "HandGes Mouse Controller (Active)",
            menu,
        )

    def _handle_toggle_pause(self, icon: pystray.Icon, item: pystray.MenuItem) -> None:
        self._on_toggle_pause()
        self.refresh()

    def _handle_open_config(self, icon: pystray.Icon, item: pystray.MenuItem) -> None:
        try:
            if sys.platform == "win32":
                os.startfile(str(self._config_path))
            else:
                logger.info("Config path: %s", self._config_path)
        except OSError:
            logger.exception("Failed to open config file %s", self._config_path)

    def _handle_quit(self, icon: pystray.Icon, item: pystray.MenuItem) -> None:
        logger.info("Quit requested from tray icon.")
        self._on_quit()
        self.stop()

    def refresh(self) -> None:
        paused = self._is_paused()
        self._icon.icon = self._paused_icon if paused else self._active_icon
        self._icon.title = (
            "HandGes Mouse Controller (Paused)"
            if paused
            else "HandGes Mouse Controller (Active)"
        )
        try:
            self._icon.update_menu()
        except Exception:
            pass

    def run(self) -> None:
        """Run tray icon loop on the calling thread (blocks until stop())."""
        self._icon.run()

    def stop(self) -> None:
        try:
            self._icon.stop()
        except Exception:
            pass
