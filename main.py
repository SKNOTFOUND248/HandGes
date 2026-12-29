"""HandGes — Windows hand-gesture mouse controller entry point.

Runs headless with a system tray icon by default. Pass ``--debug`` to show a
live preview window with hand landmarks, control box, gesture, and pinch ratios.
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import logging
import signal
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

import cv2
import yaml
from pynput import keyboard

from camera import CameraStream
from controller import ControllerConfig, HandMouseController
from filters import OneEuroFilter2D
from gestures import GestureClassifier, GestureConfig
from mapping import ControlBox, ScreenMapper
from tracker import HandTracker, draw_landmarks

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = APP_DIR / "config.yaml"
LOG_DIR = APP_DIR / "logs"

logger = logging.getLogger("handges")


def _setup_logging(debug: bool) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    file_handler = RotatingFileHandler(
        LOG_DIR / "handges.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    # Under pythonw.exe, sys.stdout/sys.stderr are None.
    if sys.stdout is not None:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(fmt)
        root.addHandler(stream_handler)


def _acquire_single_instance_mutex(name: str = "Local\\HandGesMouseController"):
    """Prevent duplicate background instances on Windows."""
    if sys.platform != "win32":
        return None
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, name)
    ERROR_ALREADY_EXISTS = 183
    if handle and kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return False
    return handle


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (APP_DIR / path)


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


class HandGesApp:
    """Coordinates camera, tracker, filter, gestures, controller, hotkey, and tray."""

    def __init__(self, config_path: Path, debug: bool = False) -> None:
        self.config_path = config_path
        self.debug = debug
        self.cfg = _load_config(config_path)

        self._stop_event = threading.Event()
        self._tray = None
        self._hotkey: Optional[keyboard.GlobalHotKeys] = None

        cam_cfg = self.cfg.get("camera", {})
        trk_cfg = self.cfg.get("tracker", {})
        map_cfg = self.cfg.get("mapping", {})
        flt_cfg = self.cfg.get("filter", {})
        ges_cfg = self.cfg.get("gestures", {})
        ctl_cfg = self.cfg.get("controller", {})

        self.active_fps = max(1, int(cam_cfg.get("fps", 30)))
        self.idle_fps = max(1, int(cam_cfg.get("idle_fps", 5)))
        self.idle_timeout_s = float(cam_cfg.get("idle_timeout_s", 2.0))
        self.pause_hotkey = str(ctl_cfg.get("pause_hotkey", "<ctrl>+<alt>+p"))

        self.camera = CameraStream(
            index=int(cam_cfg.get("index", 0)),
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=self.active_fps,
            mirror=bool(cam_cfg.get("mirror", True)),
            backend=str(cam_cfg.get("backend", "dshow")),
        )
        self.tracker = HandTracker(
            model_path=_resolve_path(str(trk_cfg.get("model_path", "models/hand_landmarker.task"))),
            num_hands=int(trk_cfg.get("num_hands", 1)),
            min_hand_detection_confidence=float(trk_cfg.get("min_hand_detection_confidence", 0.5)),
            min_hand_presence_confidence=float(trk_cfg.get("min_hand_presence_confidence", 0.5)),
            min_tracking_confidence=float(trk_cfg.get("min_tracking_confidence", 0.5)),
        )
        self.mapper = ScreenMapper(
            box=ControlBox(
                x_min=float(map_cfg.get("x_min", 0.15)),
                x_max=float(map_cfg.get("x_max", 0.85)),
                y_min=float(map_cfg.get("y_min", 0.15)),
                y_max=float(map_cfg.get("y_max", 0.85)),
            ),
            monitor=map_cfg.get("monitor", "primary"),
            cursor_landmark=int(map_cfg.get("cursor_landmark", 5)),
            sensitivity=float(map_cfg.get("sensitivity", 1.0)),
        )
        self.cursor_filter = OneEuroFilter2D(
            min_cutoff=float(flt_cfg.get("min_cutoff", 1.0)),
            beta=float(flt_cfg.get("beta", 0.007)),
            d_cutoff=float(flt_cfg.get("d_cutoff", 1.0)),
        )
        self.classifier = GestureClassifier(
            GestureConfig(
                pinch_start_ratio=float(ges_cfg.get("pinch_start_ratio", 0.25)),
                pinch_end_ratio=float(ges_cfg.get("pinch_end_ratio", 0.40)),
                confirm_frames=int(ges_cfg.get("confirm_frames", 3)),
            )
        )
        self.controller = HandMouseController(
            config=ControllerConfig(
                drag_hold_s=float(ges_cfg.get("drag_hold_s", 0.35)),
                drag_move_px=float(ges_cfg.get("drag_move_px", 12.0)),
                double_click_s=float(ges_cfg.get("double_click_s", 0.40)),
                scroll_gain=float(ges_cfg.get("scroll_gain", 0.08)),
                scroll_deadzone_px=float(ges_cfg.get("scroll_deadzone_px", 2.0)),
                pause_hold_s=float(ges_cfg.get("pause_hold_s", 1.0)),
            ),
            screen_height=self.mapper.bounds.height,
        )

        atexit.register(self.controller.release_all)

    def _toggle_pause(self) -> None:
        paused = self.controller.toggle_pause()
        self.cursor_filter.reset()
        self.classifier.reset()
        if paused:
            self.controller.release_all()
        if self._tray is not None:
            self._tray.refresh()

    def _start_hotkey(self) -> None:
        try:
            self._hotkey = keyboard.GlobalHotKeys({self.pause_hotkey: self._toggle_pause})
            self._hotkey.daemon = True
            self._hotkey.start()
            logger.info("Global pause hotkey registered: %s", self.pause_hotkey)
        except Exception:
            logger.exception("Failed to register global hotkey %s", self.pause_hotkey)

    def _stop_hotkey(self) -> None:
        if self._hotkey is not None:
            try:
                self._hotkey.stop()
            except Exception:
                pass
            self._hotkey = None

    def request_stop(self) -> None:
        self._stop_event.set()
        if self._tray is not None:
            self._tray.stop()

    def _vision_loop(self) -> None:
        last_seq = 0
        last_hand_time = time.monotonic()
        last_process_time = 0.0
        was_paused = self.controller.paused

        try:
            self.camera.start()
            logger.info(
                "HandGes loop started (active=%d FPS, idle=%d FPS, debug=%s)",
                self.active_fps,
                self.idle_fps,
                self.debug,
            )

            while not self._stop_event.is_set():
                now = time.monotonic()
                idle = self.controller.paused or (now - last_hand_time) >= self.idle_timeout_s
                target_fps = self.idle_fps if idle else self.active_fps
                min_interval = 1.0 / target_fps

                wait_left = min_interval - (now - last_process_time)
                if wait_left > 0:
                    self._stop_event.wait(timeout=wait_left)
                    if self._stop_event.is_set():
                        break

                pkt = self.camera.wait_for_frame(
                    last_seq=last_seq,
                    timeout=0.2,
                    copy=self.debug,
                )
                if pkt is None:
                    if self.camera.last_error:
                        logger.error("Camera error: %s", self.camera.last_error)
                        break
                    continue

                last_seq = pkt.seq
                now = time.monotonic()
                dt = max(1e-4, now - last_process_time) if last_process_time > 0 else (1.0 / self.active_fps)
                last_process_time = now

                detection = self.tracker.detect(pkt.frame, pkt.timestamp_ms)

                if detection is None:
                    self.controller.on_hand_lost()
                    self.cursor_filter.reset()
                    self.classifier.reset()
                    if self.debug:
                        self._render_debug(pkt.frame, None, None, None, target_fps)
                else:
                    last_hand_time = now
                    raw_x, raw_y = self.mapper.map_landmarks(detection.landmarks)
                    smooth_pos = self.cursor_filter.filter(raw_x, raw_y, dt=dt)
                    reading = self.classifier.update(detection.landmarks)
                    self.controller.update(smooth_pos, reading, now)

                    if self.controller.paused != was_paused:
                        was_paused = self.controller.paused
                        if self._tray is not None:
                            self._tray.refresh()

                    if self.debug:
                        self._render_debug(pkt.frame, detection, reading, smooth_pos, target_fps)

                if self.debug:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        self.request_stop()
                        break
        except Exception:
            logger.exception("Unhandled error in vision loop")
        finally:
            self.controller.release_all()
            self.camera.stop()
            self.tracker.close()
            if self.debug:
                cv2.destroyAllWindows()
            logger.info("Vision loop exited cleanly.")

    def _render_debug(self, frame, detection, reading, pos, target_fps: int) -> None:
        self.mapper.draw_control_box(frame)
        if detection is not None and reading is not None:
            draw_landmarks(frame, detection, highlight_index=self.mapper.cursor_landmark)
            status = (
                f"{'PAUSED' if self.controller.paused else self.controller.state.value} | "
                f"{reading.gesture.value} | idx:{reading.index_pinch_ratio:.2f} "
                f"mid:{reading.middle_pinch_ratio:.2f} | sens:{self.mapper.sensitivity:.2f} | {target_fps}fps"
            )
            color = (0, 200, 255) if self.controller.paused else (0, 255, 0)
        else:
            status = f"{'PAUSED' if self.controller.paused else 'No hand'} | {target_fps}fps"
            color = (0, 180, 255)

        cv2.putText(
            frame,
            f"{status} (q/Esc quit)",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("HandGes Debug", frame)

    def run(self) -> int:
        self._start_hotkey()

        def _handle_signal(signum, frame) -> None:
            logger.info("Signal %s received; shutting down.", signum)
            self.request_stop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_signal)
            except (ValueError, OSError):
                pass

        try:
            if self.debug:
                self._vision_loop()
            else:
                from tray import TrayApp

                worker = threading.Thread(
                    target=self._vision_loop,
                    name="handges-vision",
                    daemon=True,
                )
                worker.start()

                self._tray = TrayApp(
                    is_paused=lambda: self.controller.paused,
                    on_toggle_pause=self._toggle_pause,
                    on_quit=self.request_stop,
                    config_path=self.config_path,
                )
                self._tray.run()
                self._stop_event.set()
                worker.join(timeout=3.0)
        finally:
            self.controller.release_all()
            self._stop_hotkey()

        return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HandGes hand-gesture mouse controller.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show live preview window with landmarks, control box, and ratios.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    _setup_logging(args.debug)

    mutex = _acquire_single_instance_mutex()
    if mutex is False:
        logger.warning("HandGes is already running; exiting duplicate instance.")
        return 0

    try:
        app = HandGesApp(config_path=args.config.resolve(), debug=args.debug)
        return app.run()
    except Exception:
        logger.exception("Fatal error starting HandGes")
        return 1
    finally:
        if mutex:
            ctypes.windll.kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    raise SystemExit(main())
