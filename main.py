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
from filters import CursorInterpolator, OneEuroFilter2D
from gestures import GestureClassifier, GestureConfig
from hud import CursorHud
from magnet import MagnetConfig, MagneticTargetSnapper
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
        mag_cfg = self.cfg.get("magnet", {})
        hud_cfg = self.cfg.get("hud", {})

        self.active_fps = max(1, int(cam_cfg.get("fps", 30)))
        self.idle_fps = max(1, int(cam_cfg.get("idle_fps", 15)))
        self.idle_timeout_s = float(cam_cfg.get("idle_timeout_s", 2.0))
        self.hand_loss_grace_s = max(0.0, float(ctl_cfg.get("hand_loss_grace_s", 0.18)))
        self.pause_hotkey = str(ctl_cfg.get("pause_hotkey", "<ctrl>+<alt>+p"))
        self.quit_hotkey = str(ctl_cfg.get("quit_hotkey", "<ctrl>+<alt>+q") or "")

        self.cursor_hz = max(0, int(flt_cfg.get("cursor_hz", 90)))
        self.interpolator = CursorInterpolator(
            response_hz=float(flt_cfg.get("response_hz", 28.0)),
            prediction_s=float(flt_cfg.get("prediction_s", 0.018)),
            max_lead_px=float(flt_cfg.get("max_lead_px", 18.0)),
        )
        self.magnet = MagneticTargetSnapper(
            MagnetConfig(
                enabled=bool(mag_cfg.get("enabled", True)),
                strength=float(mag_cfg.get("strength", 0.42)),
                radius_px=float(mag_cfg.get("radius_px", 34.0)),
                poll_hz=float(mag_cfg.get("poll_hz", 12.0)),
            )
        )
        self.hud = CursorHud(enabled=bool(hud_cfg.get("enabled", False)))
        self._last_snapped = False
        self._last_pinch_progress = 0.0
        self._last_hud_pos: tuple[float, float] = (0.0, 0.0)
        self._cursor_thread: Optional[threading.Thread] = None
        self._cursor_needs_snap: bool = True

        self.camera = CameraStream(
            index=int(cam_cfg.get("index", 0)),
            width=int(cam_cfg.get("width", 640)),
            height=int(cam_cfg.get("height", 480)),
            fps=self.active_fps,
            mirror=bool(cam_cfg.get("mirror", True)),
            backend=str(cam_cfg.get("backend", "dshow")),
            fourcc=str(cam_cfg.get("fourcc", "MJPG")),
            low_light_threshold=float(cam_cfg.get("low_light_threshold", 75.0)),
            low_light_gamma=float(cam_cfg.get("low_light_gamma", 1.45)),
        )
        self.tracker = HandTracker(
            model_path=_resolve_path(str(trk_cfg.get("model_path", "models/hand_landmarker.task"))),
            num_hands=int(trk_cfg.get("num_hands", 1)),
            min_hand_detection_confidence=float(trk_cfg.get("min_hand_detection_confidence", 0.5)),
            min_hand_presence_confidence=float(trk_cfg.get("min_hand_presence_confidence", 0.5)),
            min_tracking_confidence=float(trk_cfg.get("min_tracking_confidence", 0.5)),
            delegate=str(trk_cfg.get("delegate", "auto")),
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
            anchor_mode=str(map_cfg.get("anchor_mode", "palm_centroid")),
            sensitivity=float(map_cfg.get("sensitivity", 1.0)),
            accel_strength=float(map_cfg.get("accel_strength", 0.45)),
            max_jump_norm=float(map_cfg.get("max_jump_norm", 0.22)),
        )
        self.cursor_filter = OneEuroFilter2D(
            min_cutoff=float(flt_cfg.get("min_cutoff", 0.4)),
            beta=float(flt_cfg.get("beta", 0.015)),
            d_cutoff=float(flt_cfg.get("d_cutoff", 1.0)),
            deadzone_px=float(flt_cfg.get("deadzone_px", 1.8)),
        )
        self.classifier = GestureClassifier(
            GestureConfig(
                pinch_start_ratio=float(ges_cfg.get("pinch_start_ratio", 0.25)),
                pinch_end_ratio=float(ges_cfg.get("pinch_end_ratio", 0.32)),
                pinch_min_separation=float(ges_cfg.get("pinch_min_separation", 0.18)),
                deep_pinch_ratio=float(ges_cfg.get("deep_pinch_ratio", 0.18)),
                confirm_frames=int(ges_cfg.get("confirm_frames", 3)),
                pinch_confirm_frames=int(ges_cfg.get("pinch_confirm_frames", 2)),
            )
        )
        bounds = self.mapper.bounds
        self.controller = HandMouseController(
            config=ControllerConfig(
                drag_hold_s=float(ges_cfg.get("drag_hold_s", 0.55)),
                drag_min_move_px=float(ges_cfg.get("drag_min_move_px", 15.0)),
                drag_move_px=float(ges_cfg.get("drag_move_px", 45.0)),
                click_settle_s=float(ges_cfg.get("click_settle_s", 0.015)),
                click_hold_s=float(ges_cfg.get("click_hold_s", 0.030)),
                double_click_s=float(ges_cfg.get("double_click_s", 0.40)),
                scroll_gain=float(ges_cfg.get("scroll_gain", 0.08)),
                scroll_deadzone_px=float(ges_cfg.get("scroll_deadzone_px", 5.0)),
                scroll_exit_cooldown_s=float(ges_cfg.get("scroll_exit_cooldown_s", 0.45)),
                pause_hold_s=float(ges_cfg.get("pause_hold_s", 1.5)),
                enable_palm_pause=bool(ges_cfg.get("enable_palm_pause", True)),
                enable_fist_recenter=bool(ges_cfg.get("enable_fist_recenter", True)),
                enable_swipe=bool(ges_cfg.get("enable_swipe", True)),
                swipe_mode=str(ges_cfg.get("swipe_mode", "scroll")),
                swipe_scroll_ticks=int(ges_cfg.get("swipe_scroll_ticks", 1)),
                swipe_min_distance=float(ges_cfg.get("swipe_min_distance", 0.13)),
                swipe_min_speed=float(ges_cfg.get("swipe_min_speed", 0.65)),
                swipe_window_s=float(ges_cfg.get("swipe_window_s", 0.28)),
                swipe_cooldown_s=float(ges_cfg.get("swipe_cooldown_s", 0.65)),
                pre_pinch_ratio=float(ges_cfg.get("pre_pinch_ratio", 0.36)),
                pre_pinch_damping=float(ges_cfg.get("pre_pinch_damping", 0.25)),
            ),
            screen_height=bounds.height,
            screen_center=(bounds.left + bounds.width * 0.5, bounds.top + bounds.height * 0.5),
            direct_move=(self.cursor_hz <= 0),
            on_click=self.hud.flash,
        )

        atexit.register(self.controller.release_all)

    def _toggle_pause(self) -> None:
        paused = self.controller.toggle_pause()
        self.cursor_filter.reset()
        self.classifier.reset()
        self.mapper.reset_anchor()
        self._cursor_needs_snap = True
        if paused:
            self.controller.release_all()
        if self._tray is not None:
            self._tray.refresh()

    def _cursor_loop(self) -> None:
        """High-frequency cursor interpolation loop decoupled from camera FPS."""
        interval = 1.0 / max(1, self.cursor_hz)
        last_tick = time.monotonic()
        last_sent: Optional[tuple[int, int]] = None

        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = max(1e-4, min(0.05, now - last_tick))
            last_tick = now

            target, damping = self.controller.get_cursor_target()
            if target is not None and not self.controller.paused:
                if damping <= 0.0:
                    # Frozen (e.g. during click) — do not drift cursor.
                    self.interpolator.reset(target)
                else:
                    if self._cursor_needs_snap:
                        self.interpolator.reset(target)
                        self._cursor_needs_snap = False
                        pos = target
                    else:
                        pos = self.interpolator.step(target, dt=dt, damping_scale=damping)

                    px = (int(round(pos[0])), int(round(pos[1])))
                    if px != last_sent:
                        self.controller.apply_interpolated_cursor(pos[0], pos[1])
                        last_sent = px
                    self._last_hud_pos = pos
            else:
                last_sent = None

            self.hud.update(
                visible=(target is not None or self.controller.state.value == "SCROLL") and not self.controller.paused,
                x=self._last_hud_pos[0],
                y=self._last_hud_pos[1],
                pinch_progress=self._last_pinch_progress,
                state="PAUSED" if self.controller.paused else self.controller.state.value,
                snapped=self._last_snapped,
            )

            elapsed = time.monotonic() - now
            wait_s = interval - elapsed
            if wait_s > 0:
                self._stop_event.wait(timeout=wait_s)

    def _quit_from_hotkey(self) -> None:
        logger.info("Global quit hotkey pressed (%s); shutting down.", self.quit_hotkey)
        self.controller.release_all()
        self.request_stop()

    def _start_hotkey(self) -> None:
        bindings: dict[str, Any] = {}
        if self.pause_hotkey:
            bindings[self.pause_hotkey] = self._toggle_pause
        if self.quit_hotkey:
            if self.quit_hotkey == self.pause_hotkey:
                logger.warning("quit_hotkey matches pause_hotkey (%s); ignoring quit_hotkey.", self.quit_hotkey)
            else:
                bindings[self.quit_hotkey] = self._quit_from_hotkey
        if not bindings:
            return
        try:
            self._hotkey = keyboard.GlobalHotKeys(bindings)
            self._hotkey.daemon = True
            self._hotkey.start()
            logger.info(
                "Global hotkeys registered: pause=%s quit=%s",
                self.pause_hotkey or "disabled",
                self.quit_hotkey if self.quit_hotkey in bindings else "disabled",
            )
        except Exception:
            logger.exception("Failed to register global hotkeys %s", list(bindings))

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
        hand_was_absent = True
        fps_t0 = time.monotonic()
        fps_count = 0
        measured_fps = 0.0

        try:
            self.camera.start()
            self.magnet.start()
            self.hud.start()
            if self.cursor_hz > 0:
                self._cursor_thread = threading.Thread(
                    target=self._cursor_loop,
                    name="handges-cursor",
                    daemon=True,
                )
                self._cursor_thread.start()
            logger.info(
                "HandGes loop started (delegate=%s, active=%d FPS, idle=%d FPS, cursor=%d Hz, debug=%s)",
                self.tracker.active_delegate,
                self.active_fps,
                self.idle_fps,
                self.cursor_hz,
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

                fps_count += 1
                if (now - fps_t0) >= 1.0:
                    measured_fps = fps_count / (now - fps_t0)
                    fps_count = 0
                    fps_t0 = now

                detection = self.tracker.detect(pkt.frame, pkt.timestamp_ms)

                if detection is None:
                    lost_for = now - last_hand_time
                    if lost_for >= self.hand_loss_grace_s:
                        if not hand_was_absent:
                            self.controller.on_hand_lost()
                            self.cursor_filter.reset()
                            self.classifier.reset()
                            self.mapper.reset_anchor()
                            self.magnet.set_query_pos(None)
                            self.hud.hide()
                            self._last_snapped = False
                            self._last_pinch_progress = 0.0
                            self._cursor_needs_snap = True
                            hand_was_absent = True
                    if self.debug:
                        self._render_debug(pkt.frame, None, None, None, measured_fps)
                else:
                    last_hand_time = now
                    if hand_was_absent:
                        # Clean wake-up: snap immediately to new hand anchor with zero jump lag.
                        self.cursor_filter.reset()
                        self.mapper.reset_anchor()
                        self._cursor_needs_snap = True
                        hand_was_absent = False
                    raw_x, raw_y = self.mapper.map_landmarks(detection.landmarks)
                    smooth_pos = self.cursor_filter.filter(raw_x, raw_y, dt=dt)
                    reading = self.classifier.update(detection.landmarks)

                    # Compute pre-pinch HUD progress (0.0 -> 1.0 as thumb closes in)
                    pre_r = self.controller.config.pre_pinch_ratio
                    start_r = self.classifier.config.pinch_start_ratio
                    if pre_r > start_r and reading.index_pinch_ratio < pre_r:
                        self._last_pinch_progress = max(
                            0.0,
                            min(1.0, (pre_r - reading.index_pinch_ratio) / (pre_r - start_r)),
                        )
                    else:
                        self._last_pinch_progress = 0.0

                    # Gently magnetize toward clickable Windows UI controls when IDLE (not FIST)
                    snapped = False
                    eff_pos = smooth_pos
                    if (
                        self.controller.state.value == "IDLE"
                        and reading.gesture.value != "FIST"
                        and not self.controller.paused
                    ):
                        self.magnet.set_query_pos(smooth_pos)
                        boost = 1.4 if self._last_pinch_progress > 0.1 else 1.0
                        eff_pos, snapped = self.magnet.snap(smooth_pos, strength_boost=boost)
                    else:
                        self.magnet.set_query_pos(None)
                    self._last_snapped = snapped
                    self._last_hud_pos = eff_pos

                    self.controller.update(eff_pos, reading, now)

                    if self.controller.paused != was_paused:
                        was_paused = self.controller.paused
                        if self._tray is not None:
                            self._tray.refresh()

                    if self.debug:
                        self._render_debug(pkt.frame, detection, reading, eff_pos, measured_fps)

                if self.debug:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        self.request_stop()
                        break
        except Exception:
            logger.exception("Unhandled error in vision loop")
        finally:
            self.controller.release_all()
            self.hud.stop()
            self.magnet.stop()
            if self._cursor_thread is not None:
                self._cursor_thread.join(timeout=1.0)
                self._cursor_thread = None
            self.camera.stop()
            self.tracker.close()
            if self.debug:
                cv2.destroyAllWindows()
            logger.info("Vision loop exited cleanly.")

    def _render_debug(self, frame, detection, reading, pos, measured_fps: float) -> None:
        self.mapper.draw_control_box(frame)
        if detection is not None and reading is not None:
            draw_landmarks(frame, detection, highlight_index=self.mapper.cursor_landmark)
            status = (
                f"{self.tracker.active_delegate} | "
                f"{'PAUSED' if self.controller.paused else self.controller.state.value} | "
                f"{reading.gesture.value} | idx:{reading.index_pinch_ratio:.2f} "
                f"mid:{reading.middle_pinch_ratio:.2f} | sens:{self.mapper.sensitivity:.2f} | "
                f"{measured_fps:.1f}fps"
            )
            color = (0, 200, 255) if self.controller.paused else (0, 255, 0)
        else:
            status = (
                f"{self.tracker.active_delegate} | "
                f"{'PAUSED' if self.controller.paused else 'No hand'} | {measured_fps:.1f}fps"
            )
            color = (0, 180, 255)

        cv2.putText(
            frame,
            f"{status} (q/Esc quit)",
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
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
