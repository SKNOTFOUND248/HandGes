"""Threaded webcam capture that keeps only the latest frame in memory.

Frames are never written to disk. On Windows, DirectShow (CAP_DSHOW) is tried
first to avoid slow MSMF initialization, falling back to CAP_ANY if needed.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_BACKENDS: dict[str, int] = {
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "any": cv2.CAP_ANY,
}


@dataclass(frozen=True)
class FramePacket:
    """Immutable snapshot of the most recent captured frame."""

    frame: np.ndarray
    timestamp_ms: int
    seq: int


class CameraStream:
    """Background-thread OpenCV camera reader retaining only the newest frame."""

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
        backend: str = "dshow",
        fourcc: str = "MJPG",
        low_light_threshold: float = 75.0,
        low_light_gamma: float = 1.45,
        max_consecutive_failures: int = 30,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        self.backend = backend.lower()
        self.fourcc = (fourcc or "").upper()
        self.low_light_threshold = float(low_light_threshold)
        self.low_light_gamma = float(low_light_gamma)
        self.max_consecutive_failures = max_consecutive_failures

        self._gamma_lut: Optional[np.ndarray] = None
        if self.low_light_gamma > 0 and abs(self.low_light_gamma - 1.0) > 1e-3:
            inv = 1.0 / self.low_light_gamma
            self._gamma_lut = np.array(
                [min(255, int(round(((i / 255.0) ** inv) * 255.0))) for i in range(256)],
                dtype=np.uint8,
            )

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._new_frame_event = threading.Event()
        self._lock = threading.Lock()

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_timestamp_ms: int = 0
        self._seq: int = 0
        self._last_error: Optional[str] = None
        self._running: bool = False

    @property
    def is_running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    @property
    def actual_resolution(self) -> tuple[int, int]:
        if self._cap is None:
            return (0, 0)
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def _open_capture(self) -> cv2.VideoCapture:
        if self.backend not in _BACKENDS:
            raise ValueError(
                f"Unknown backend {self.backend!r}. Expected one of: {sorted(_BACKENDS)}"
            )

        candidates = [_BACKENDS[self.backend]]
        if sys.platform == "win32" and _BACKENDS[self.backend] != cv2.CAP_ANY:
            candidates.append(cv2.CAP_ANY)

        for api_pref in candidates:
            cap = cv2.VideoCapture(self.index, api_pref)
            if cap.isOpened():
                if len(self.fourcc) == 4:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()

        raise RuntimeError(f"Could not open camera index {self.index} (backend={self.backend!r}).")

    def start(self) -> "CameraStream":
        if self.is_running:
            return self

        self._stop_event.clear()
        self._new_frame_event.clear()
        with self._lock:
            self._last_error = None
            self._latest_frame = None
            self._latest_timestamp_ms = 0
            self._seq = 0

        self._cap = self._open_capture()
        self._running = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="camera-capture",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Camera %d started at %dx%d (requested %dx%d @ %d FPS, mirror=%s)",
            self.index,
            *self.actual_resolution,
            self.width,
            self.height,
            self.fps,
            self.mirror,
        )
        return self

    def stop(self) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._running = False
        with self._lock:
            self._latest_frame = None
        logger.info("Camera %d stopped.", self.index)

    def _capture_loop(self) -> None:
        failures = 0
        last_ts_ms = -1

        try:
            while not self._stop_event.is_set():
                cap = self._cap
                if cap is None:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures >= self.max_consecutive_failures:
                        msg = f"Camera read failed {failures} consecutive times."
                        logger.error(msg)
                        with self._lock:
                            self._last_error = msg
                        break
                    time.sleep(0.01)
                    continue

                failures = 0
                ts_ms = time.monotonic_ns() // 1_000_000
                if ts_ms <= last_ts_ms:
                    # Guarantee strictly increasing timestamps for MediaPipe VIDEO mode.
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                with self._lock:
                    self._latest_frame = frame
                    self._latest_timestamp_ms = ts_ms
                    self._seq += 1
                self._new_frame_event.set()
        except Exception as exc:  # pragma: no cover - hardware/driver edge cases
            logger.exception("Unhandled error in camera capture loop")
            with self._lock:
                self._last_error = str(exc)
        finally:
            self._running = False
            self._new_frame_event.set()

    def read(self, copy: bool = True) -> Optional[FramePacket]:
        """Return the latest frame packet, or None if no frame has arrived yet."""
        with self._lock:
            if self._latest_frame is None:
                return None
            frame = self._latest_frame
            ts_ms = self._latest_timestamp_ms
            seq = self._seq

        if self.mirror:
            frame = cv2.flip(frame, 1)
        elif copy:
            frame = frame.copy()

        # Mild conditional gamma boost only when frames are genuinely dim.
        if self._gamma_lut is not None and self.low_light_threshold > 0:
            if float(frame[::8, ::8].mean()) < self.low_light_threshold:
                frame = cv2.LUT(frame, self._gamma_lut)

        return FramePacket(frame=frame, timestamp_ms=ts_ms, seq=seq)

    def wait_for_frame(
        self,
        last_seq: int = 0,
        timeout: float = 0.5,
        copy: bool = True,
    ) -> Optional[FramePacket]:
        """Block until a frame newer than ``last_seq`` is ready or ``timeout`` expires."""
        deadline = time.monotonic() + timeout
        while not self._stop_event.is_set():
            with self._lock:
                has_new = self._latest_frame is not None and self._seq > last_seq
            if has_new:
                return self.read(copy=copy)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None

            self._new_frame_event.clear()
            with self._lock:
                if self._stop_event.is_set() or (
                    self._latest_frame is not None and self._seq > last_seq
                ):
                    continue
            self._new_frame_event.wait(timeout=remaining)

        return None

    def __enter__(self) -> "CameraStream":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Smoke-test CameraStream.")
    parser.add_argument("--index", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--backend", default="dshow", choices=sorted(_BACKENDS))
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Do not open a preview window; just print frame stats for 3 seconds.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with CameraStream(
        index=args.index,
        width=args.width,
        height=args.height,
        fps=args.fps,
        mirror=not args.no_mirror,
        backend=args.backend,
    ) as cam:
        last_seq = 0
        count = 0
        t0 = time.monotonic()
        display_fps = 0.0

        while True:
            packet = cam.wait_for_frame(last_seq=last_seq, timeout=1.0)
            if packet is None:
                if cam.last_error:
                    raise RuntimeError(cam.last_error)
                continue

            last_seq = packet.seq
            count += 1
            elapsed = time.monotonic() - t0
            if elapsed >= 1.0:
                display_fps = count / elapsed
                count = 0
                t0 = time.monotonic()
                if args.headless:
                    h, w = packet.frame.shape[:2]
                    print(f"seq={packet.seq} shape={w}x{h} fps={display_fps:.1f}")
                    if packet.seq >= args.fps * 3:
                        break

            if not args.headless:
                h, w = packet.frame.shape[:2]
                cv2.putText(
                    packet.frame,
                    f"{w}x{h} | {display_fps:.1f} FPS | seq {packet.seq} (q/Esc to quit)",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("camera.py test", packet.frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    _main()
