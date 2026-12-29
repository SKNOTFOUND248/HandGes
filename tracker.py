"""MediaPipe Tasks HandLandmarker wrapper (VIDEO mode, single-hand default).

Uses pure OpenCV for debug landmark drawing so it does not rely on the legacy
``mp.solutions`` namespace (removed in newer MediaPipe releases).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

logger = logging.getLogger(__name__)

# Standard MediaPipe 21-landmark hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
)


@dataclass(frozen=True)
class HandDetection:
    """Normalized 21-point hand landmark detection result."""

    landmarks: np.ndarray  # shape (21, 3), float32, normalized [0..1] in x, y
    handedness: str
    score: float


class HandTracker:
    """Wrapper around MediaPipe Tasks ``HandLandmarker`` in VIDEO running mode."""

    def __init__(
        self,
        model_path: str | Path = "models/hand_landmarker.task",
        num_hands: int = 1,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        delegate: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"HandLandmarker model not found at {self.model_path.resolve()}. "
                "Download hand_landmarker.task into models/ before running."
            )

        mode = (delegate or "auto").lower()
        if mode not in ("auto", "gpu", "cpu"):
            raise ValueError(f"Unknown delegate {delegate!r}. Expected 'auto', 'gpu', or 'cpu'.")

        candidates: list[tuple[str, mp_python.BaseOptions.Delegate]] = []
        if mode in ("auto", "gpu"):
            candidates.append(("GPU", mp_python.BaseOptions.Delegate.GPU))
        if mode in ("auto", "cpu"):
            candidates.append(("CPU", mp_python.BaseOptions.Delegate.CPU))

        self._landmarker = None
        self.active_delegate = "CPU"
        last_exc: Optional[Exception] = None

        for label, dlg in candidates:
            try:
                base_options = mp_python.BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=dlg,
                )
                options = mp_vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=num_hands,
                    min_hand_detection_confidence=min_hand_detection_confidence,
                    min_hand_presence_confidence=min_hand_presence_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
                self.active_delegate = label
                break
            except Exception as exc:
                last_exc = exc
                logger.warning("HandLandmarker delegate %s unavailable: %s", label, exc)

        if self._landmarker is None:
            raise RuntimeError(f"Failed to initialize HandLandmarker: {last_exc}")

        self._last_timestamp_ms: int = -1
        logger.info(
            "HandLandmarker initialized from %s (delegate=%s)",
            self.model_path,
            self.active_delegate,
        )

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: int) -> Optional[HandDetection]:
        """Run single-hand landmark detection on a BGR OpenCV frame."""
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return None

        raw_lms = result.hand_landmarks[0]
        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in raw_lms],
            dtype=np.float32,
        )

        handedness = "Unknown"
        score = 0.0
        if result.handedness and result.handedness[0]:
            top = result.handedness[0][0]
            handedness = top.category_name or "Unknown"
            score = float(top.score or 0.0)

        return HandDetection(landmarks=landmarks, handedness=handedness, score=score)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def draw_landmarks(
    frame: np.ndarray,
    detection: HandDetection,
    highlight_index: int = 5,
) -> np.ndarray:
    """Draw hand skeleton and landmarks onto a BGR frame in-place."""
    h, w = frame.shape[:2]
    pts = [
        (int(round(lm[0] * w)), int(round(lm[1] * h)))
        for lm in detection.landmarks
    ]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 220, 120), 2, cv2.LINE_AA)

    for idx, pt in enumerate(pts):
        if idx == highlight_index:
            cv2.circle(frame, pt, 7, (0, 165, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 9, (255, 255, 255), 1, cv2.LINE_AA)
        elif idx in (4, 8, 12):
            cv2.circle(frame, pt, 5, (255, 80, 80), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)

    return frame


def _main() -> None:
    import argparse
    import time
    from camera import CameraStream

    parser = argparse.ArgumentParser(description="Debug viewer for HandTracker landmarks.")
    parser.add_argument("--model", default="models/hand_landmarker.task")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", default="dshow")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with (
        CameraStream(index=args.camera, backend=args.backend) as cam,
        HandTracker(model_path=args.model) as tracker,
    ):
        last_seq = 0
        t0 = time.monotonic()
        frames = 0
        fps = 0.0

        while True:
            pkt = cam.wait_for_frame(last_seq=last_seq, timeout=1.0)
            if pkt is None:
                continue
            last_seq = pkt.seq
            det = tracker.detect(pkt.frame, pkt.timestamp_ms)

            frames += 1
            elapsed = time.monotonic() - t0
            if elapsed >= 1.0:
                fps = frames / elapsed
                frames = 0
                t0 = time.monotonic()

            if det is not None:
                draw_landmarks(pkt.frame, det)
                label = f"{det.handedness} ({det.score:.2f}) | {fps:.1f} FPS"
            else:
                label = f"No hand | {fps:.1f} FPS"

            cv2.putText(
                pkt.frame,
                f"{label} (q/Esc to quit)",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0) if det else (0, 200, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("tracker.py debug", pkt.frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    _main()
