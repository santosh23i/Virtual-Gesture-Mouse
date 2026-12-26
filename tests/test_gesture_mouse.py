"""Unit tests for Virtual Gesture Mouse."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

from src.gesture_mouse import (
    CONNECT_THRESHOLD,
    DOUBLE_CLICK_WINDOW,
    HAND_ABSENCE_RESET_SECONDS,
    PINCH_CONNECT_THRESHOLD,
    PINCH_SEPARATE_THRESHOLD,
    RIGHT_CLICK_COOLDOWN_SECONDS,
    SEPARATE_THRESHOLD,
    AdaptiveCursorFilter,
    GestureMouseConfig,
    GestureMouseController,
    PyAutoGUIBackend,
    WaylandUnsupportedError,
    detect_display_server,
    parse_args,
    run,
    select_mouse_backend,
)
from src.hand_tracker import (
    DEFAULT_MODEL_PATH,
    HandDetection,
    HandLandmark,
    HandTracker,
    classify_finger_states,
    compute_hand_scale,
    compute_two_finger_midpoint,
    normalized_landmark_distance,
    resolve_physical_handedness,
)


def _rotate_3d(
    pts: np.ndarray, pitch_deg: float, yaw_deg: float, roll_deg: float
) -> np.ndarray:
    """Apply full 3D rotation (Rx -> Ry -> Rz) to `(N, 3)` points."""
    rx, ry, rz = (
        math.radians(pitch_deg),
        math.radians(yaw_deg),
        math.radians(roll_deg),
    )
    mat_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(rx), -math.sin(rx)],
            [0.0, math.sin(rx), math.cos(rx)],
        ]
    )
    mat_y = np.array(
        [
            [math.cos(ry), 0.0, math.sin(ry)],
            [0.0, 1.0, 0.0],
            [-math.sin(ry), 0.0, math.cos(ry)],
        ]
    )
    mat_z = np.array(
        [
            [math.cos(rz), -math.sin(rz), 0.0],
            [math.sin(rz), math.cos(rz), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rot = mat_z @ mat_y @ mat_x
    return pts @ rot.T


def _make_synthetic_hand_3d(
    *,
    image_handedness: str = "Right",
    thumb_extended: bool = True,
    index_extended: bool = True,
    middle_extended: bool = True,
    ring_extended: bool = False,
    pinky_extended: bool = False,
    index_middle_gap: float = 20.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    scale: float = 1.0,
    frame_width: int = 640,
    frame_height: int = 480,
) -> list[tuple[float, float, float]]:
    """Build 21 3D normalized landmarks rotated in SO(3) for Left/Right hands."""
    sign = 1.0 if image_handedness == "Right" else -1.0

    pts: dict[int, tuple[float, float, float]] = {
        HandLandmark.WRIST: (0.0, 0.0, 0.0),
        HandLandmark.THUMB_CMC: (28.0 * sign, -22.0, -4.0),
        HandLandmark.THUMB_MCP: (48.0 * sign, -55.0, -8.0),
        HandLandmark.INDEX_MCP: (26.0 * sign, -110.0, 0.0),
        HandLandmark.MIDDLE_MCP: (0.0, -115.0, 0.0),
        HandLandmark.RING_MCP: (-24.0 * sign, -110.0, 0.0),
        HandLandmark.PINKY_MCP: (-46.0 * sign, -100.0, 0.0),
    }

    if thumb_extended:
        pts[HandLandmark.THUMB_IP] = (72.0 * sign, -82.0, -12.0)
        pts[HandLandmark.THUMB_TIP] = (96.0 * sign, -108.0, -15.0)
    else:
        pts[HandLandmark.THUMB_IP] = (24.0 * sign, -78.0, -24.0)
        pts[HandLandmark.THUMB_TIP] = (-6.0 * sign, -86.0, -32.0)

    mid_x = 13.0 * sign
    half_gap = index_middle_gap * 0.5
    idx_tip_x = mid_x + half_gap * sign
    mid_tip_x = mid_x - half_gap * sign

    finger_specs = [
        (
            HandLandmark.INDEX_PIP,
            HandLandmark.INDEX_DIP,
            HandLandmark.INDEX_TIP,
            index_extended,
            26.0 * sign,
            -110.0,
            idx_tip_x,
        ),
        (
            HandLandmark.MIDDLE_PIP,
            HandLandmark.MIDDLE_DIP,
            HandLandmark.MIDDLE_TIP,
            middle_extended,
            0.0,
            -115.0,
            mid_tip_x,
        ),
        (
            HandLandmark.RING_PIP,
            HandLandmark.RING_DIP,
            HandLandmark.RING_TIP,
            ring_extended,
            -24.0 * sign,
            -110.0,
            -24.0 * sign,
        ),
        (
            HandLandmark.PINKY_PIP,
            HandLandmark.PINKY_DIP,
            HandLandmark.PINKY_TIP,
            pinky_extended,
            -46.0 * sign,
            -100.0,
            -46.0 * sign,
        ),
    ]

    for pip_idx, dip_idx, tip_idx, is_ext, mx, my, tx in finger_specs:
        if is_ext:
            pts[pip_idx] = ((mx + tx) * 0.5, my - 42.0, 0.0)
            pts[dip_idx] = (mx * 0.25 + tx * 0.75, my - 72.0, 0.0)
            pts[tip_idx] = (tx, my - 98.0, 0.0)
        else:
            # Curled forward into the palm (-Z) so 3D distance to wrist drops sharply
            pts[pip_idx] = (mx, my - 25.0, -18.0)
            pts[dip_idx] = (mx * 0.9, my + 4.0, -32.0)
            pts[tip_idx] = (mx * 0.85, my + 24.0, -24.0)

    ordered = np.array([pts[idx] for idx in range(21)], dtype=np.float64) * scale
    rotated = _rotate_3d(ordered, pitch_deg, yaw_deg, roll_deg)
    cx, cy = frame_width * 0.5, frame_height * 0.72

    normalized: list[tuple[float, float, float]] = []
    for px, py, pz in rotated:
        normalized.append(
            ((px + cx) / frame_width, (py + cy) / frame_height, pz / frame_width)
        )
    return normalized


class _FakeMouseBackend:
    """In-memory MouseBackend for deterministic controller tests."""

    name = "fake"

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self._size = (width, height)
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[int] = []
        self.right_clicks: int = 0
        self.scrolls: list[int] = []

    def screen_size(self) -> tuple[int, int]:
        return self._size

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def click(self, clicks: int = 1) -> None:
        self.clicks.append(clicks)

    def right_click(self) -> None:
        self.right_clicks += 1

    def scroll(self, clicks: int) -> None:
        self.scrolls.append(clicks)

    def close(self) -> None:
        return None


def _make_detection(
    fingers: tuple[int, int, int, int, int] = (0, 1, 1, 0, 0),
    *,
    hand_scale: float = 100.0,
    index_middle_dist: float = 0.20,
    thumb_index_dist: float = 0.85,
    thumb_middle_dist: float = 0.90,
    two_finger_midpoint: tuple[float, float] = (320.0, 240.0),
    finger_wrist_ratios: tuple[float, float, float, float] | None = None,
    thumb_pinky_ratio: float | None = None,
    thumb_index_ratio: float | None = None,
    handedness: str = "Right",
) -> HandDetection:
    if finger_wrist_ratios is None:
        finger_wrist_ratios = tuple(
            1.35 if fingers[i] == 1 else 0.72 for i in range(1, 5)
        )  # type: ignore[assignment]
    if thumb_pinky_ratio is None:
        thumb_pinky_ratio = 1.15 if fingers[0] == 1 else 0.65
    if thumb_index_ratio is None:
        thumb_index_ratio = 0.62 if fingers[0] == 1 else 0.35

    landmarks = [(320, 350)] * 21
    landmarks[HandLandmark.WRIST] = (320, 350)
    landmarks[HandLandmark.MIDDLE_MCP] = (320, 250)
    landmarks[HandLandmark.INDEX_TIP] = (
        int(round(two_finger_midpoint[0])),
        int(round(two_finger_midpoint[1])),
    )
    landmarks[HandLandmark.MIDDLE_TIP] = (
        int(round(two_finger_midpoint[0])),
        int(round(two_finger_midpoint[1])),
    )
    norm = [(x / 640.0, y / 480.0, 0.0) for x, y in landmarks]
    return HandDetection(
        landmarks=tuple(landmarks),
        normalized_landmarks=tuple(norm),
        handedness=handedness,
        raw_handedness=handedness,
        handedness_score=0.99,
        fingers=fingers,
        hand_scale=hand_scale,
        index_middle_distance=index_middle_dist,
        thumb_index_distance=thumb_index_dist,
        thumb_middle_distance=thumb_middle_dist,
        two_finger_midpoint=two_finger_midpoint,
        finger_wrist_ratios=finger_wrist_ratios,
        thumb_pinky_ratio=thumb_pinky_ratio,
        thumb_index_ratio=thumb_index_ratio,
    )


class HandTrackerTests(unittest.TestCase):
    """Tests for 3D angle-invariant hand tracking and scale normalization."""

    def test_3d_distance_invariant_across_angles_and_scales(self) -> None:
        upright = _make_synthetic_hand_3d(scale=1.0, index_middle_gap=20.0)
        tilted_far = _make_synthetic_hand_3d(
            scale=0.45,
            index_middle_gap=20.0,
            pitch_deg=40.0,
            yaw_deg=-35.0,
            roll_deg=85.0,
        )

        s1 = compute_hand_scale(upright, 640, 480)
        s2 = compute_hand_scale(tilted_far, 640, 480)
        self.assertAlmostEqual(s2 / s1, 0.45, places=5)

        d1 = normalized_landmark_distance(
            upright, HandLandmark.INDEX_TIP, HandLandmark.MIDDLE_TIP, 640, 480, s1
        )
        d2 = normalized_landmark_distance(
            tilted_far, HandLandmark.INDEX_TIP, HandLandmark.MIDDLE_TIP, 640, 480, s2
        )
        self.assertAlmostEqual(d1, d2, places=6)
        self.assertLess(d2, CONNECT_THRESHOLD)

        v_tilted = _make_synthetic_hand_3d(
            scale=0.7, index_middle_gap=70.0, pitch_deg=35.0, roll_deg=90.0
        )
        dv = normalized_landmark_distance(
            v_tilted, HandLandmark.INDEX_TIP, HandLandmark.MIDDLE_TIP, 640, 480
        )
        self.assertGreater(dv, SEPARATE_THRESHOLD)

    def test_left_and_right_hands_across_3d_rotations(self) -> None:
        orientations = [
            (0.0, 0.0, 0.0),
            (35.0, -30.0, 45.0),
            (-25.0, 40.0, 90.0),
            (15.0, 20.0, -90.0),
        ]
        for handedness in ("Left", "Right"):
            for pitch, yaw, roll in orientations:
                fist = _make_synthetic_hand_3d(
                    image_handedness=handedness,
                    thumb_extended=False,
                    index_extended=False,
                    middle_extended=False,
                    ring_extended=False,
                    pinky_extended=False,
                    pitch_deg=pitch,
                    yaw_deg=yaw,
                    roll_deg=roll,
                )
                self.assertEqual(
                    classify_finger_states(fist, 640, 480, handedness),
                    (0, 0, 0, 0, 0),
                    msg=f"Fist failed for {handedness} at ({pitch}, {yaw}, {roll})",
                )

                palm = _make_synthetic_hand_3d(
                    image_handedness=handedness,
                    thumb_extended=True,
                    index_extended=True,
                    middle_extended=True,
                    ring_extended=True,
                    pinky_extended=True,
                    index_middle_gap=32.0,
                    pitch_deg=pitch,
                    yaw_deg=yaw,
                    roll_deg=roll,
                )
                self.assertEqual(
                    classify_finger_states(palm, 640, 480, handedness),
                    (1, 1, 1, 1, 1),
                    msg=f"Palm failed for {handedness} at ({pitch}, {yaw}, {roll})",
                )

                two_fingers = _make_synthetic_hand_3d(
                    image_handedness=handedness,
                    thumb_extended=False,
                    index_extended=True,
                    middle_extended=True,
                    ring_extended=False,
                    pinky_extended=False,
                    index_middle_gap=18.0,
                    pitch_deg=pitch,
                    yaw_deg=yaw,
                    roll_deg=roll,
                )
                self.assertEqual(
                    classify_finger_states(two_fingers, 640, 480, handedness),
                    (0, 1, 1, 0, 0),
                    msg=f"Two-finger failed for {handedness} at ({pitch}, {yaw}, {roll})",
                )

    def test_two_finger_midpoint_and_physical_handedness(self) -> None:
        norm_landmarks = [(0.0, 0.0, 0.0)] * 21
        norm_landmarks[HandLandmark.INDEX_TIP] = (0.25, 0.5, 0.0)
        norm_landmarks[HandLandmark.MIDDLE_TIP] = (0.75, 0.25, 0.0)
        self.assertEqual(
            compute_two_finger_midpoint(norm_landmarks, 640, 480),
            (320.0, 180.0),
        )
        self.assertEqual(resolve_physical_handedness("Left", True), "Right")
        self.assertEqual(resolve_physical_handedness("Right", True), "Left")
        self.assertEqual(resolve_physical_handedness("Left", False), "Left")
        self.assertEqual(resolve_physical_handedness("Right", False), "Right")

    def test_hand_tracker_processes_blank_frame_headlessly(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.is_file())
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        with HandTracker() as tracker:
            oriented, detection = tracker.process_frame(blank, timestamp_ms=10)
            self.assertEqual(oriented.shape, (480, 640, 3))
            self.assertIsNone(detection)


class GestureMouseControllerTests(unittest.TestCase):
    """Tests for adaptive smoothing, V-shape taps, Fist/Palm scroll, and Right Click."""

    def test_frame_reduction_mapping_and_clamping(self) -> None:
        backend = _FakeMouseBackend(1920, 1080)
        ctrl = GestureMouseController(
            backend=backend,
            frame_width=640,
            frame_height=480,
            frame_reduction=100,
        )
        self.assertEqual(ctrl.map_to_screen(0, 0), (0.0, 0.0))
        self.assertEqual(ctrl.map_to_screen(100, 100), (0.0, 0.0))
        self.assertEqual(ctrl.map_to_screen(540, 380), (1919.0, 1079.0))
        self.assertEqual(ctrl.map_to_screen(640, 480), (1919.0, 1079.0))

    def test_adaptive_filter_scales_smoothing_with_velocity(self) -> None:
        filt = AdaptiveCursorFilter(min_smoothing=0.1, max_smoothing=0.9)
        filt.update(500.0, 500.0, timestamp=0.0)

        for step in range(1, 7):
            offset = 2.0 if step % 2 else -2.0
            filt.update(500.0 + offset, 500.0 - offset, timestamp=step * 0.03)
        self.assertLess(filt.last_alpha, 0.25)

        for step in range(7, 11):
            filt.update(500.0 + (step - 6) * 200.0, 500.0, timestamp=step * 0.03)
        self.assertGreater(filt.last_alpha, 0.7)

    def test_connected_index_middle_moves_cursor_with_deadzone(self) -> None:
        backend = _FakeMouseBackend(1001, 1001)
        logs: list[str] = []
        now = 0.0
        ctrl = GestureMouseController(
            backend=backend,
            frame_width=600,
            frame_height=600,
            frame_reduction=100,
            deadzone=3.0,
            min_smoothing=0.5,
            max_smoothing=0.5,
            clock=lambda: now,
            log_fn=logs.append,
        )

        self.assertEqual(
            ctrl.process_detection(
                _make_detection(
                    (0, 1, 1, 0, 0),
                    index_middle_dist=0.20,
                    two_finger_midpoint=(200.0, 200.0),
                )
            ),
            "move",
        )
        self.assertEqual(backend.moves, [(250, 250)])
        self.assertEqual(logs, ["Move"])
        self.assertEqual(backend.clicks, [])

        now += 0.03
        ctrl.process_detection(
            _make_detection(
                (0, 1, 1, 0, 0),
                index_middle_dist=0.20,
                two_finger_midpoint=(200.5, 200.5),
            )
        )
        self.assertEqual(len(backend.moves), 1)

        now += 0.03
        ctrl.process_detection(
            _make_detection(
                (0, 1, 1, 0, 0),
                index_middle_dist=0.20,
                two_finger_midpoint=(300.0, 300.0),
            )
        )
        self.assertGreater(backend.moves[-1][0], 300)
        self.assertEqual(logs, ["Move"])

    def test_v_shape_single_and_double_tap_with_hysteresis(self) -> None:
        backend = _FakeMouseBackend()
        logs: list[str] = []
        now = 1.0
        ctrl = GestureMouseController(
            backend=backend,
            double_click_window=DOUBLE_CLICK_WINDOW,
            clock=lambda: now,
            log_fn=logs.append,
        )

        # V-shape -> Tap 1 -> hysteresis band -> expires to Single Click
        self.assertEqual(
            ctrl.process_detection(
                _make_detection(
                    (0, 1, 1, 0, 0), index_middle_dist=SEPARATE_THRESHOLD + 0.1
                )
            ),
            "v_shape",
        )
        now += 0.05
        self.assertEqual(
            ctrl.process_detection(
                _make_detection(
                    (0, 1, 1, 0, 0), index_middle_dist=CONNECT_THRESHOLD - 0.1
                )
            ),
            "tap_pending",
        )
        now += 0.05
        mid_deadband = (CONNECT_THRESHOLD + SEPARATE_THRESHOLD) * 0.5
        self.assertEqual(
            ctrl.process_detection(
                _make_detection((0, 1, 1, 0, 0), index_middle_dist=mid_deadband)
            ),
            "tap_pending",
        )
        now += DOUBLE_CLICK_WINDOW + 0.01
        self.assertEqual(ctrl.process_detection(None), "single_click")
        self.assertEqual(backend.clicks, [1])
        self.assertEqual(logs, ["Single Click"])

        # V-shape -> Tap 1 -> V-shape -> Tap 2 within 0.45s -> Double Click
        now += 0.2
        ctrl.process_detection(
            _make_detection((0, 1, 1, 0, 0), index_middle_dist=0.60)
        )
        now += 0.04
        ctrl.process_detection(
            _make_detection((0, 1, 1, 0, 0), index_middle_dist=0.20)
        )
        now += 0.08
        ctrl.process_detection(
            _make_detection((0, 1, 1, 0, 0), index_middle_dist=0.55)
        )
        now += 0.10
        self.assertEqual(
            ctrl.process_detection(
                _make_detection((0, 1, 1, 0, 0), index_middle_dist=0.22)
            ),
            "double_click",
        )
        self.assertEqual(backend.clicks, [1, 2])
        self.assertEqual(logs, ["Single Click", "Double Click"])

    def test_fist_scroll_down_and_open_palm_scroll_up_with_hysteresis(self) -> None:
        backend = _FakeMouseBackend()
        logs: list[str] = []
        now = 0.0
        ctrl = GestureMouseController(
            backend=backend,
            scroll_speed=20.0,  # 1 step every 0.05s
            scroll_delay=0.04,
            clock=lambda: now,
            log_fn=logs.append,
        )

        # Fist (0 fingers) -> Scroll Down continuously using float accumulator
        fist = _make_detection((0, 0, 0, 0, 0), thumb_middle_dist=0.25)
        self.assertEqual(ctrl.process_detection(fist), "scroll_down_start")
        self.assertEqual(backend.right_clicks, 0)  # Fist never triggers Right Click

        # Delay too short (0.02s < 0.04s) -> accumulates smoothly without emitting
        now += 0.02
        self.assertEqual(ctrl.process_detection(fist), "scroll_down_waiting")
        self.assertEqual(backend.scrolls, [])

        # Tremor finger slightly above 1.15 (at 1.20 <= FIST_EXIT_WRIST_RATIO 1.24)
        # stays locked in Fist via hysteresis and emits accumulated scroll down!
        now += 0.04  # total dt = 0.06s -> 20 * 0.06 = 1.2 steps -> emits -1
        tremor_fist = _make_detection(
            (0, 1, 0, 0, 0),
            finger_wrist_ratios=(1.20, 0.75, 0.75, 0.75),
            thumb_pinky_ratio=0.70,
            thumb_index_ratio=0.38,
        )
        self.assertEqual(ctrl.process_detection(tremor_fist), "scroll_down")
        self.assertEqual(backend.scrolls, [-1])
        self.assertEqual(logs, ["Scroll Down"])

        # Open Palm (5 fingers) -> Scroll Up continuously with hysteresis
        now += 0.05
        palm = _make_detection((1, 1, 1, 1, 1))
        self.assertEqual(ctrl.process_detection(palm), "scroll_up_start")

        now += 0.05  # 20 * 0.05 = 1.0 step -> emits +1
        tremor_palm = _make_detection(
            (1, 0, 1, 1, 1),
            finger_wrist_ratios=(1.10, 1.32, 1.32, 1.32),
            thumb_pinky_ratio=1.10,
            thumb_index_ratio=0.60,
        )
        self.assertEqual(ctrl.process_detection(tremor_palm), "scroll_up")
        self.assertEqual(backend.scrolls, [-1, 1])
        self.assertEqual(logs, ["Scroll Down", "Scroll Up"])

        # Verify scroll_invert swaps Fist/Palm scroll directions
        inv_backend = _FakeMouseBackend()
        inv_now = 0.0
        inv_ctrl = GestureMouseController(
            backend=inv_backend,
            scroll_speed=20.0,
            scroll_delay=0.04,
            scroll_invert=True,
            clock=lambda: inv_now,
            log_fn=lambda _: None,
        )
        inv_ctrl.process_detection(_make_detection((0, 0, 0, 0, 0)))
        inv_now += 0.05
        inv_ctrl.process_detection(_make_detection((0, 0, 0, 0, 0)))
        self.assertEqual(inv_backend.scrolls, [1])

    def test_thumb_middle_pinch_right_click_and_cooldown(self) -> None:
        backend = _FakeMouseBackend()
        logs: list[str] = []
        now = 5.0
        ctrl = GestureMouseController(
            backend=backend,
            right_click_cooldown=RIGHT_CLICK_COOLDOWN_SECONDS,
            debounce_frames=2,
            clock=lambda: now,
            log_fn=logs.append,
        )

        pinch = _make_detection(
            (0, 1, 0, 0, 0),
            thumb_index_dist=0.80,
            thumb_middle_dist=PINCH_CONNECT_THRESHOLD - 0.1,
        )
        self.assertEqual(ctrl.process_detection(pinch), "right_pinch_debouncing")
        now += 0.03
        self.assertEqual(ctrl.process_detection(pinch), "right_click")
        self.assertEqual(backend.right_clicks, 1)
        self.assertEqual(logs, ["Right Click"])

        release = _make_detection(
            (0, 1, 1, 0, 0),
            thumb_index_dist=0.80,
            thumb_middle_dist=PINCH_SEPARATE_THRESHOLD + 0.1,
        )
        now += 0.05
        ctrl.process_detection(release)
        now += 0.1
        ctrl.process_detection(pinch)
        now += 0.03
        self.assertEqual(ctrl.process_detection(pinch), "right_click_cooldown")
        self.assertEqual(backend.right_clicks, 1)

        ctrl.process_detection(release)
        now += RIGHT_CLICK_COOLDOWN_SECONDS
        ctrl.process_detection(pinch)
        now += 0.03
        self.assertEqual(ctrl.process_detection(pinch), "right_click")
        self.assertEqual(backend.right_clicks, 2)

        now += RIGHT_CLICK_COOLDOWN_SECONDS + 0.2
        self.assertEqual(ctrl.process_detection(pinch), "right_pinch_held")
        self.assertEqual(backend.right_clicks, 2)

    def test_hand_absence_resets_cursor_smoothing(self) -> None:
        backend = _FakeMouseBackend(1001, 1001)
        now = 0.0
        ctrl = GestureMouseController(
            backend=backend,
            frame_width=600,
            frame_height=600,
            frame_reduction=100,
            deadzone=0.0,
            clock=lambda: now,
            log_fn=lambda _: None,
        )
        ctrl.process_detection(
            _make_detection(
                (0, 1, 1, 0, 0),
                index_middle_dist=0.20,
                two_finger_midpoint=(100.0, 100.0),
            )
        )
        self.assertEqual(backend.moves[-1], (0, 0))

        now += HAND_ABSENCE_RESET_SECONDS + 0.1
        self.assertIsNone(ctrl.process_detection(None))

        now += 0.03
        ctrl.process_detection(
            _make_detection(
                (0, 1, 1, 0, 0),
                index_middle_dist=0.20,
                two_finger_midpoint=(500.0, 500.0),
            )
        )
        self.assertEqual(backend.moves[-1], (1000, 1000))


class LinuxSessionTests(unittest.TestCase):
    """Tests for X11 vs Wayland detection, PyAutoGUI setup, and headless guarantees."""

    def test_detect_display_server(self) -> None:
        self.assertEqual(
            detect_display_server({"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"}),
            "x11",
        )
        self.assertEqual(
            detect_display_server(
                {"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}
            ),
            "wayland",
        )
        self.assertEqual(
            detect_display_server({"WAYLAND_DISPLAY": "wayland-1"}),
            "wayland",
        )
        self.assertEqual(detect_display_server({"DISPLAY": ":1"}), "x11")
        self.assertEqual(detect_display_server({}), "unknown")

    def test_wayland_raises_helpful_instructions_without_uinput(self) -> None:
        with mock.patch("os.access", return_value=False):
            with self.assertRaises(WaylandUnsupportedError) as ctx:
                select_mouse_backend(session_type="wayland", environ={})
        msg = str(ctx.exception)
        self.assertIn("python-uinput", msg)
        self.assertIn("ydotool", msg)

    def test_cli_defaults_and_no_preview_windows_in_src(self) -> None:
        cfg = parse_args([])
        self.assertEqual(cfg.camera_index, 0)
        self.assertGreater(cfg.deadzone, 0.0)
        self.assertGreater(cfg.double_click_window, 0.0)
        self.assertGreater(cfg.scroll_speed, 0.0)
        self.assertGreater(cfg.scroll_delay, 0.0)
        self.assertFalse(cfg.scroll_invert)

        src_dir = Path(__file__).resolve().parent.parent / "src"
        for py_file in src_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            self.assertNotIn("cv2.imshow", content)
            self.assertNotIn("namedWindow", content)
            self.assertNotIn("waitKey", content)

    def test_run_releases_resources_on_keyboard_interrupt(self) -> None:
        fake_cap = mock.MagicMock()
        fake_cap.get.return_value = 640
        fake_cap.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)),
            KeyboardInterrupt(),
        ]
        fake_tracker = mock.MagicMock()
        fake_tracker.process_frame.return_value = (
            np.zeros((480, 640, 3), dtype=np.uint8),
            None,
        )
        fake_backend = mock.MagicMock()
        fake_backend.name = "fake"
        fake_backend.screen_size.return_value = (1920, 1080)

        with (
            mock.patch("src.gesture_mouse.detect_display_server", return_value="x11"),
            mock.patch("src.gesture_mouse.select_mouse_backend", return_value=fake_backend),
            mock.patch("src.gesture_mouse.open_webcam", return_value=fake_cap),
            mock.patch("src.gesture_mouse.HandTracker", return_value=fake_tracker),
            mock.patch("src.gesture_mouse._log"),
        ):
            exit_code = run(GestureMouseConfig())

        self.assertEqual(exit_code, 0)
        fake_cap.release.assert_called_once()
        fake_tracker.close.assert_called_once()
        fake_backend.close.assert_called_once()

    def test_pyautogui_backend_configures_zero_pause(self) -> None:
        fake_pyautogui = mock.MagicMock()
        fake_pyautogui.size.return_value = (1920, 1080)
        with (
            mock.patch.dict(os.environ, {"DISPLAY": ":0"}),
            mock.patch.dict(sys.modules, {"pyautogui": fake_pyautogui}),
        ):
            backend = PyAutoGUIBackend()
            self.assertEqual(fake_pyautogui.PAUSE, 0.0)
            self.assertFalse(fake_pyautogui.FAILSAFE)
            backend.move_to(100, 200)
            backend.click(1)
            backend.right_click()
            backend.scroll(3)

        fake_pyautogui.moveTo.assert_called_once_with(100, 200, _pause=False)
        fake_pyautogui.click.assert_called_once_with(clicks=1, _pause=False)
        fake_pyautogui.rightClick.assert_called_once_with(_pause=False)
        fake_pyautogui.scroll.assert_called_once_with(3, _pause=False)


if __name__ == "__main__":
    unittest.main()
