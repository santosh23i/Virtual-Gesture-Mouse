"""MediaPipe 3D angle-invariant hand tracking and scale-normalized metrics."""

from __future__ import annotations

from dataclasses import dataclass
import enum
import math
from pathlib import Path
from typing import Any, Optional, Sequence
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
)
DEFAULT_MAX_NUM_HANDS = 1
DEFAULT_MIN_DETECTION_CONFIDENCE = 0.7
DEFAULT_MIN_PRESENCE_CONFIDENCE = 0.7
DEFAULT_MIN_TRACKING_CONFIDENCE = 0.7

# Angle-invariant 3D finger extension thresholds
FINGER_EXTENDED_WRIST_RATIO = 1.15
THUMB_OPEN_PINKY_RATIO = 0.95
THUMB_OPEN_INDEX_RATIO = 0.45


class HandLandmark(enum.IntEnum):
    """Canonical 21 MediaPipe hand landmark indices."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# (pip, tip) pairs for the four non-thumb fingers.
_FINGER_PIP_TIP_INDICES: tuple[tuple[int, int], ...] = (
    (HandLandmark.INDEX_PIP, HandLandmark.INDEX_TIP),
    (HandLandmark.MIDDLE_PIP, HandLandmark.MIDDLE_TIP),
    (HandLandmark.RING_PIP, HandLandmark.RING_TIP),
    (HandLandmark.PINKY_PIP, HandLandmark.PINKY_TIP),
)


def _landmark_xyz(
    landmark: Any, frame_width: int = 1, frame_height: int = 1
) -> tuple[float, float, float]:
    """Extract isotropic 3D coordinates `(x * W, y * H, z * W)` from a landmark.

    In MediaPipe NormalizedLandmark, `z` shares the same horizontal scale as `x`.
    """
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        z = float(getattr(landmark, "z", 0.0) or 0.0)
        return (
            float(landmark.x) * frame_width,
            float(landmark.y) * frame_height,
            z * frame_width,
        )
    x = float(landmark[0]) * frame_width
    y = float(landmark[1]) * frame_height
    z = float(landmark[2]) * frame_width if len(landmark) >= 3 else 0.0
    return (x, y, z)


def _to_3d_points(
    landmarks: Sequence[Any], frame_width: int = 1, frame_height: int = 1
) -> np.ndarray:
    """Convert 21 landmarks into an isotropic `(21, 3)` float64 array."""
    if len(landmarks) < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}.")
    pts = np.empty((21, 3), dtype=np.float64)
    for idx in range(21):
        pts[idx] = _landmark_xyz(landmarks[idx], frame_width, frame_height)
    return pts


def _cosine_angle_3d(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float:
    """Return 3D cos(angle) at `vertex` between `(a - vertex)` and `(b - vertex)`."""
    v1 = a - vertex
    v2 = b - vertex
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom <= 1e-9:
        return 1.0
    return float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))


def compute_hand_scale(
    landmarks: Sequence[Any], frame_width: int = 1, frame_height: int = 1
) -> float:
    """Return 3D palm size (`dist(WRIST [0], MIDDLE_MCP [9])`) in isotropic pixels."""
    wrist = _landmark_xyz(landmarks[HandLandmark.WRIST], frame_width, frame_height)
    middle_mcp = _landmark_xyz(
        landmarks[HandLandmark.MIDDLE_MCP], frame_width, frame_height
    )
    return max(math.dist(wrist, middle_mcp), 1e-6)


def normalized_landmark_distance(
    landmarks: Sequence[Any],
    idx_a: int,
    idx_b: int,
    frame_width: int = 1,
    frame_height: int = 1,
    hand_scale: Optional[float] = None,
) -> float:
    """Return 3D distance between landmarks `idx_a` and `idx_b` scaled by `palm_size`."""
    a = _landmark_xyz(landmarks[idx_a], frame_width, frame_height)
    b = _landmark_xyz(landmarks[idx_b], frame_width, frame_height)
    scale = (
        compute_hand_scale(landmarks, frame_width, frame_height)
        if hand_scale is None
        else max(hand_scale, 1e-6)
    )
    return math.dist(a, b) / scale


def compute_midpoint(
    landmarks: Sequence[Any],
    idx_a: int,
    idx_b: int,
    frame_width: int = 1,
    frame_height: int = 1,
) -> tuple[float, float]:
    """Return the 2D sub-pixel midpoint between landmarks `idx_a` and `idx_b`."""
    ax, ay, _ = _landmark_xyz(landmarks[idx_a], frame_width, frame_height)
    bx, by, _ = _landmark_xyz(landmarks[idx_b], frame_width, frame_height)
    return ((ax + bx) * 0.5, (ay + by) * 0.5)


def compute_two_finger_midpoint(
    landmarks: Sequence[Any], frame_width: int = 1, frame_height: int = 1
) -> tuple[float, float]:
    """Return the sub-pixel midpoint between INDEX_TIP (8) and MIDDLE_TIP (12)."""
    return compute_midpoint(
        landmarks,
        HandLandmark.INDEX_TIP,
        HandLandmark.MIDDLE_TIP,
        frame_width=frame_width,
        frame_height=frame_height,
    )


@dataclass(frozen=True)
class FingerMetrics:
    """Scale- and rotation-invariant 3D distance metrics for finger classification."""

    palm_size: float
    wrist_ratios: tuple[float, float, float, float]
    thumb_pinky_ratio: float
    thumb_pinky_ip_ratio: float
    thumb_index_ratio: float
    thumb_cmc_tip_gt_ip: bool
    thumb_ip_cos: float


def compute_finger_metrics(
    landmarks: Sequence[Any],
    frame_width: int = 640,
    frame_height: int = 480,
) -> FingerMetrics:
    """Compute angle-invariant 3D distance ratios from 21 hand landmarks."""
    pts = _to_3d_points(landmarks, frame_width, frame_height)
    wrist = pts[HandLandmark.WRIST]
    middle_mcp = pts[HandLandmark.MIDDLE_MCP]
    palm_size = max(float(np.linalg.norm(middle_mcp - wrist)), 1e-6)

    ratios: list[float] = []
    for pip_idx, tip_idx in _FINGER_PIP_TIP_INDICES:
        dist_wrist_tip = float(np.linalg.norm(pts[tip_idx] - wrist))
        dist_wrist_pip = max(float(np.linalg.norm(pts[pip_idx] - wrist)), 1e-6)
        ratios.append(dist_wrist_tip / dist_wrist_pip)

    thumb_cmc = pts[HandLandmark.THUMB_CMC]
    thumb_mcp = pts[HandLandmark.THUMB_MCP]
    thumb_ip = pts[HandLandmark.THUMB_IP]
    thumb_tip = pts[HandLandmark.THUMB_TIP]
    index_mcp = pts[HandLandmark.INDEX_MCP]
    pinky_mcp = pts[HandLandmark.PINKY_MCP]

    thumb_pinky_ratio = float(np.linalg.norm(thumb_tip - pinky_mcp)) / palm_size
    thumb_pinky_ip_ratio = float(np.linalg.norm(thumb_ip - pinky_mcp)) / palm_size
    thumb_index_ratio = float(np.linalg.norm(thumb_tip - index_mcp)) / palm_size
    thumb_cmc_tip_gt_ip = float(np.linalg.norm(thumb_tip - thumb_cmc)) > float(
        np.linalg.norm(thumb_ip - thumb_cmc)
    )
    thumb_ip_cos = _cosine_angle_3d(thumb_mcp, thumb_ip, thumb_tip)

    return FingerMetrics(
        palm_size=palm_size,
        wrist_ratios=(ratios[0], ratios[1], ratios[2], ratios[3]),
        thumb_pinky_ratio=thumb_pinky_ratio,
        thumb_pinky_ip_ratio=thumb_pinky_ip_ratio,
        thumb_index_ratio=thumb_index_ratio,
        thumb_cmc_tip_gt_ip=thumb_cmc_tip_gt_ip,
        thumb_ip_cos=thumb_ip_cos,
    )


def classify_finger_states(
    landmarks: Sequence[Any],
    frame_width: int = 640,
    frame_height: int = 480,
    raw_handedness: str = "Right",  # Kept for signature compatibility
    metrics: Optional[FingerMetrics] = None,
) -> tuple[int, int, int, int, int]:
    """Classify [thumb, index, middle, ring, pinky] as extended (1) or curled (0).

    Uses pure 3D Euclidean distances normalized by `palm_size` so detection
    is invariant to left/right hand and arbitrary 3D tilt/rotation.
    """
    del raw_handedness
    m = (
        compute_finger_metrics(landmarks, frame_width, frame_height)
        if metrics is None
        else metrics
    )
    thumb_open = int(
        m.thumb_pinky_ratio > THUMB_OPEN_PINKY_RATIO
        and m.thumb_pinky_ratio > m.thumb_pinky_ip_ratio
        and m.thumb_index_ratio > THUMB_OPEN_INDEX_RATIO
        and m.thumb_cmc_tip_gt_ip
        and m.thumb_ip_cos < -0.25
    )
    fingers = [int(r > FINGER_EXTENDED_WRIST_RATIO) for r in m.wrist_ratios]
    return (thumb_open, fingers[0], fingers[1], fingers[2], fingers[3])


@dataclass(frozen=True)
class HandDetection:
    """Single-hand 3D tracking result for one video frame."""

    landmarks: tuple[tuple[int, int], ...]
    normalized_landmarks: tuple[tuple[float, float, float], ...]
    handedness: str
    raw_handedness: str
    handedness_score: float
    fingers: tuple[int, int, int, int, int]
    hand_scale: Optional[float] = None
    index_middle_distance: Optional[float] = None
    thumb_index_distance: Optional[float] = None
    thumb_middle_distance: Optional[float] = None
    two_finger_midpoint: Optional[tuple[float, float]] = None
    finger_wrist_ratios: Optional[tuple[float, float, float, float]] = None
    thumb_pinky_ratio: Optional[float] = None
    thumb_index_ratio: Optional[float] = None
    frame_size: tuple[int, int] = (640, 480)

    def __post_init__(self) -> None:
        if self.normalized_landmarks:
            source = self.normalized_landmarks
            w, h = self.frame_size
        else:
            source = self.landmarks
            w, h = (1, 1)

        scale = (
            compute_hand_scale(source, w, h)
            if self.hand_scale is None
            else max(self.hand_scale, 1e-6)
        )
        if self.hand_scale is None:
            object.__setattr__(self, "hand_scale", scale)

        distance_specs = (
            ("index_middle_distance", HandLandmark.INDEX_TIP, HandLandmark.MIDDLE_TIP),
            ("thumb_index_distance", HandLandmark.THUMB_TIP, HandLandmark.INDEX_TIP),
            ("thumb_middle_distance", HandLandmark.THUMB_TIP, HandLandmark.MIDDLE_TIP),
        )
        for attr, idx_a, idx_b in distance_specs:
            if getattr(self, attr) is None:
                dist = normalized_landmark_distance(
                    source, idx_a, idx_b, w, h, hand_scale=scale
                )
                object.__setattr__(self, attr, dist)

        if self.two_finger_midpoint is None:
            object.__setattr__(
                self,
                "two_finger_midpoint",
                compute_two_finger_midpoint(self.landmarks, 1, 1),
            )

        if (
            self.finger_wrist_ratios is None
            or self.thumb_pinky_ratio is None
            or self.thumb_index_ratio is None
        ):
            m = compute_finger_metrics(source, w, h)
            if self.finger_wrist_ratios is None:
                object.__setattr__(self, "finger_wrist_ratios", m.wrist_ratios)
            if self.thumb_pinky_ratio is None:
                object.__setattr__(self, "thumb_pinky_ratio", m.thumb_pinky_ratio)
            if self.thumb_index_ratio is None:
                object.__setattr__(self, "thumb_index_ratio", m.thumb_index_ratio)

    @property
    def palm_size(self) -> float:
        """Alias for `hand_scale` (3D WRIST -> MIDDLE_MCP length)."""
        assert self.hand_scale is not None
        return self.hand_scale

    @property
    def finger_count(self) -> int:
        """Total count of extended fingers (0..5)."""
        return sum(self.fingers)

    @property
    def is_fist(self) -> bool:
        """True when all 5 fingers are curled (0 fingers extended)."""
        return self.fingers == (0, 0, 0, 0, 0)

    @property
    def is_open_palm(self) -> bool:
        """True when all 5 fingers are extended."""
        return self.fingers == (1, 1, 1, 1, 1)

    @property
    def is_two_fingers_up(self) -> bool:
        """True when Index and Middle are extended while Ring and Pinky are curled."""
        return self.fingers[1:] == (1, 1, 0, 0)


def ensure_hand_landmarker_model(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    model_url: str = DEFAULT_MODEL_URL,
) -> Path:
    """Ensure the MediaPipe `hand_landmarker.task` bundle exists locally."""
    target = Path(model_path)
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        tmp_path.replace(target)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Unable to download MediaPipe hand model to '{target}'. "
            f"Download it manually from {model_url} and place it at '{target}'."
        ) from exc
    return target


def resolve_physical_handedness(
    raw_handedness: str, flip_horizontal: bool
) -> str:
    """Map MediaPipe's image-space handedness to the user's physical hand."""
    normalized = raw_handedness.strip().capitalize()
    if normalized not in ("Left", "Right"):
        return "Unknown"
    if not flip_horizontal:
        return normalized
    return "Right" if normalized == "Left" else "Left"


class HandTracker:
    """Single-hand MediaPipe tracker supporting Tasks API (and legacy fallback)."""

    def __init__(
        self,
        max_num_hands: int = DEFAULT_MAX_NUM_HANDS,
        min_detection_confidence: float = DEFAULT_MIN_DETECTION_CONFIDENCE,
        min_presence_confidence: float = DEFAULT_MIN_PRESENCE_CONFIDENCE,
        min_tracking_confidence: float = DEFAULT_MIN_TRACKING_CONFIDENCE,
        flip_horizontal: bool = True,
        model_path: Path | str = DEFAULT_MODEL_PATH,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_presence_confidence = min_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.flip_horizontal = flip_horizontal
        self._last_timestamp_ms = 0
        self._use_tasks_api = hasattr(mp, "tasks")
        self._landmarker: Optional[Any] = None
        self._legacy_hands: Optional[Any] = None

        if self._use_tasks_api:
            resolved_model = ensure_hand_landmarker_model(model_path)
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(resolved_model)
                ),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._legacy_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            raise RuntimeError(
                "Unsupported MediaPipe installation: neither `mediapipe.tasks` "
                "nor `mediapipe.solutions.hands` is available."
            )

    def _next_timestamp_ms(self, timestamp_ms: Optional[int]) -> int:
        """Guarantee strictly monotonically increasing timestamps for VIDEO mode."""
        if timestamp_ms is None:
            candidate = self._last_timestamp_ms + 33
        else:
            candidate = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = candidate
        return candidate

    def process_frame(
        self, frame_bgr: np.ndarray, timestamp_ms: Optional[int] = None
    ) -> tuple[np.ndarray, Optional[HandDetection]]:
        """Process a BGR camera frame and return (oriented_frame, HandDetection | None)."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Received an empty camera frame.")

        oriented = (
            cv2.flip(frame_bgr, 1) if self.flip_horizontal else frame_bgr
        )
        frame_height, frame_width = oriented.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(oriented, cv2.COLOR_BGR2RGB))

        raw_landmarks = None
        raw_handedness = "Unknown"
        handedness_score = 0.0

        if self._use_tasks_api:
            assert self._landmarker is not None
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = self._next_timestamp_ms(timestamp_ms)
            result = self._landmarker.detect_for_video(mp_image, ts)
            if result.hand_landmarks:
                raw_landmarks = result.hand_landmarks[0]
                if result.handedness and result.handedness[0]:
                    top_cat = result.handedness[0][0]
                    raw_handedness = top_cat.category_name or "Unknown"
                    handedness_score = float(top_cat.score)
        else:
            assert self._legacy_hands is not None
            result = self._legacy_hands.process(rgb)
            if result.multi_hand_landmarks:
                raw_landmarks = result.multi_hand_landmarks[0].landmark
                if result.multi_handedness:
                    top_cls = result.multi_handedness[0].classification[0]
                    raw_handedness = top_cls.label or "Unknown"
                    handedness_score = float(top_cls.score)

        if raw_landmarks is None:
            return oriented, None

        pixel_landmarks = tuple(
            (
                int(round(lm.x * frame_width)),
                int(round(lm.y * frame_height)),
            )
            for lm in raw_landmarks
        )
        norm_landmarks = tuple(
            (float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0) or 0.0))
            for lm in raw_landmarks
        )
        physical_hand = resolve_physical_handedness(
            raw_handedness, self.flip_horizontal
        )
        metrics = compute_finger_metrics(
            raw_landmarks, frame_width=frame_width, frame_height=frame_height
        )
        fingers = classify_finger_states(
            raw_landmarks,
            frame_width=frame_width,
            frame_height=frame_height,
            raw_handedness=raw_handedness,
            metrics=metrics,
        )
        palm_size = metrics.palm_size
        index_middle_dist = normalized_landmark_distance(
            raw_landmarks,
            HandLandmark.INDEX_TIP,
            HandLandmark.MIDDLE_TIP,
            frame_width=frame_width,
            frame_height=frame_height,
            hand_scale=palm_size,
        )
        thumb_index_dist = normalized_landmark_distance(
            raw_landmarks,
            HandLandmark.THUMB_TIP,
            HandLandmark.INDEX_TIP,
            frame_width=frame_width,
            frame_height=frame_height,
            hand_scale=palm_size,
        )
        thumb_middle_dist = normalized_landmark_distance(
            raw_landmarks,
            HandLandmark.THUMB_TIP,
            HandLandmark.MIDDLE_TIP,
            frame_width=frame_width,
            frame_height=frame_height,
            hand_scale=palm_size,
        )
        two_finger_midpoint = compute_two_finger_midpoint(
            raw_landmarks, frame_width=frame_width, frame_height=frame_height
        )

        detection = HandDetection(
            landmarks=pixel_landmarks,
            normalized_landmarks=norm_landmarks,
            handedness=physical_hand,
            raw_handedness=raw_handedness,
            handedness_score=handedness_score,
            fingers=fingers,
            hand_scale=palm_size,
            index_middle_distance=index_middle_dist,
            thumb_index_distance=thumb_index_dist,
            thumb_middle_distance=thumb_middle_dist,
            two_finger_midpoint=two_finger_midpoint,
            finger_wrist_ratios=metrics.wrist_ratios,
            thumb_pinky_ratio=metrics.thumb_pinky_ratio,
            thumb_index_ratio=metrics.thumb_index_ratio,
            frame_size=(frame_width, frame_height),
        )
        return oriented, detection

    @staticmethod
    def get_two_finger_midpoint(detection: HandDetection) -> tuple[float, float]:
        """Return the midpoint between Index and Middle fingertips for `detection`."""
        assert detection.two_finger_midpoint is not None
        return detection.two_finger_midpoint

    @staticmethod
    def get_normalized_distance(
        detection: HandDetection, idx_a: int, idx_b: int
    ) -> float:
        """Return 3D distance between `idx_a` and `idx_b` scaled by `palm_size`."""
        if detection.normalized_landmarks:
            w, h = detection.frame_size
            return normalized_landmark_distance(
                detection.normalized_landmarks, idx_a, idx_b, w, h
            )
        return normalized_landmark_distance(detection.landmarks, idx_a, idx_b, 1, 1)

    @staticmethod
    def count_fingers(detection: HandDetection) -> int:
        """Return total extended finger count (0..5)."""
        return detection.finger_count

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
        if self._legacy_hands is not None:
            self._legacy_hands.close()
            self._legacy_hands = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
