"""Gesture recognition and mouse action orchestration for AI Virtual Mouse."""

from __future__ import annotations

import os
import time
from collections import deque
from typing import Any, Deque, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

import config
from utils import FPSCounter, FrameCooldown, HoldTimer, distance, make_history, map_to_screen, smooth_coords


PointI = Tuple[int, int]

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

_HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


class GestureController:
    """Detect hand gestures from webcam frames and dispatch mouse actions."""

    def __init__(self) -> None:
        """Initialize MediaPipe, gesture state, smoothing, and cooldown systems."""
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                "hand_landmarker.task not found. Place the model file in the project root."
            )

        base_options = mp_tasks.BaseOptions(model_asset_path=_MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=config.MIN_HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )

        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

        self._fps_counter = FPSCounter()
        self._gesture_label = "Idle"

        self._cursor_history: Deque[Tuple[float, float]] = make_history(config.SMOOTHING_WINDOW)
        self._left_click_cooldown = FrameCooldown(config.CLICK_COOLDOWN_FRAMES)
        self._right_click_cooldown = FrameCooldown(config.CLICK_COOLDOWN_FRAMES)
        self._drag_hold = HoldTimer(config.DRAG_HOLD_SECONDS)

        self._drag_active = False
        self._scroll_prev_y: Optional[int] = None
        self._frame_latency_ms = 0.0

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Run the full gesture pipeline on a single frame and return an annotated frame."""
        start = time.perf_counter()

        frame_h, frame_w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._timestamp_ms += 33
        result = self._landmarker.detect_for_video(mp_image, self._timestamp_ms)

        self._left_click_cooldown.tick()
        self._right_click_cooldown.tick()

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            self._draw_landmarks(frame, landmarks, frame_w, frame_h)

            wrist = self._lm_to_px(landmarks, 0, frame_w, frame_h)
            thumb_tip = self._lm_to_px(landmarks, 4, frame_w, frame_h)
            index_mcp = self._lm_to_px(landmarks, 5, frame_w, frame_h)
            index_tip = self._lm_to_px(landmarks, 8, frame_w, frame_h)
            middle_mcp = self._lm_to_px(landmarks, 9, frame_w, frame_h)
            middle_tip = self._lm_to_px(landmarks, 12, frame_w, frame_h)

            index_up = index_tip[1] < index_mcp[1]
            middle_up = middle_tip[1] < middle_mcp[1]

            self._drag(
                thumb_tip=thumb_tip,
                index_tip=index_tip,
            )

            if self._left_click(thumb_tip=thumb_tip, index_tip=index_tip):
                self._gesture_label = "Left Click"
            elif self._right_click(thumb_tip=thumb_tip, middle_tip=middle_tip):
                self._gesture_label = "Right Click"
            elif self._scroll(index_tip=index_tip, middle_tip=middle_tip, index_up=index_up, middle_up=middle_up):
                self._gesture_label = "Scroll"
            else:
                self._move_cursor(index_tip=index_tip, frame_width=frame_w, frame_height=frame_h)
                self._gesture_label = "Drag" if self._drag_active else "Move"

            cv2.circle(frame, wrist, 5, (255, 255, 255), cv2.FILLED)
            cv2.circle(frame, thumb_tip, 7, (0, 200, 255), cv2.FILLED)
            cv2.circle(frame, index_tip, 7, (0, 255, 0), cv2.FILLED)
            cv2.circle(frame, middle_tip, 7, (255, 100, 0), cv2.FILLED)
        else:
            self._gesture_label = "No Hand"
            self._scroll_prev_y = None
            self._cursor_history.clear()
            self._drag_hold.reset()
            if self._drag_active:
                pyautogui.mouseUp()
                self._drag_active = False

        _, _ = self._fps_counter.tick()
        self._frame_latency_ms = (time.perf_counter() - start) * 1000.0
        if config.SHOW_HUD:
            self._draw_hud(frame)

        return frame

    def _move_cursor(self, index_tip: PointI, frame_width: int, frame_height: int) -> None:
        """Map index fingertip to screen coordinates and move the cursor with smoothing."""
        sx, sy = map_to_screen(index_tip[0], index_tip[1], frame_width, frame_height)
        smooth_x, smooth_y = smooth_coords(self._cursor_history, (sx, sy))
        pyautogui.moveTo(smooth_x, smooth_y)

    def _left_click(self, thumb_tip: PointI, index_tip: PointI) -> bool:
        """Trigger a left click when thumb and index fingertips pinch under threshold."""
        pinch_dist = distance(thumb_tip, index_tip)
        if pinch_dist <= config.CLICK_PINCH_THRESHOLD and self._left_click_cooldown.ready() and not self._drag_active:
            pyautogui.click()
            self._left_click_cooldown.trigger()
            return True
        return False

    def _right_click(self, thumb_tip: PointI, middle_tip: PointI) -> bool:
        """Trigger a right click when thumb and middle fingertips pinch under threshold."""
        pinch_dist = distance(thumb_tip, middle_tip)
        if pinch_dist <= config.CLICK_PINCH_THRESHOLD and self._right_click_cooldown.ready() and not self._drag_active:
            pyautogui.rightClick()
            self._right_click_cooldown.trigger()
            return True
        return False

    def _scroll(self, index_tip: PointI, middle_tip: PointI, index_up: bool, middle_up: bool) -> bool:
        """Scroll vertically using two-finger gesture and midpoint delta."""
        if not (index_up and middle_up):
            self._scroll_prev_y = None
            return False

        gap = distance(index_tip, middle_tip)
        if gap > config.SCROLL_FINGER_GAP_THRESHOLD:
            self._scroll_prev_y = None
            return False

        current_y = (index_tip[1] + middle_tip[1]) // 2
        if self._scroll_prev_y is None:
            self._scroll_prev_y = current_y
            return True

        delta = self._scroll_prev_y - current_y
        self._scroll_prev_y = current_y

        if abs(delta) <= config.SCROLL_DEADZONE_PX:
            return True

        scroll_amount = int(delta * config.SCROLL_SENSITIVITY)
        if scroll_amount != 0:
            pyautogui.scroll(scroll_amount)
        return True

    def _drag(self, thumb_tip: PointI, index_tip: PointI) -> bool:
        """Start drag after held pinch and release drag when pinch ends."""
        pinch_dist = distance(thumb_tip, index_tip)
        pinch_active = pinch_dist <= config.DRAG_PINCH_THRESHOLD

        if pinch_active:
            self._drag_hold.start()
            if self._drag_hold.held() and not self._drag_active:
                pyautogui.mouseDown()
                self._drag_active = True
                return True
            return self._drag_active

        self._drag_hold.reset()
        if self._drag_active:
            pyautogui.mouseUp()
            self._drag_active = False
        return False

    def _draw_hud(self, frame: np.ndarray) -> None:
        """Draw landmarks area, active gesture label, FPS, and frame latency."""
        h, w = frame.shape[:2]
        r = config.FRAME_REDUCTION
        cv2.rectangle(frame, (r, r), (w - r, h - r), (120, 120, 255), 1)

        fps = self._fps_counter.fps
        latency = self._frame_latency_ms
        latency_color = (0, 220, 0) if latency <= config.LATENCY_TARGET_MS else (0, 140, 255)

        cv2.putText(frame, f"Gesture: {self._gesture_label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 3)
        cv2.putText(frame, f"Gesture: {self._gesture_label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 180), 2)

        cv2.putText(frame, f"FPS: {fps:.1f}", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (15, 15, 15), 3)
        cv2.putText(frame, f"FPS: {fps:.1f}", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.putText(frame, f"Latency: {latency:.1f} ms", (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (15, 15, 15), 3)
        cv2.putText(frame, f"Latency: {latency:.1f} ms", (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, latency_color, 2)

        if self._drag_hold.progress() > 0.0 and not self._drag_active:
            progress = self._drag_hold.progress()
            bar_width = int((w - 2 * r) * progress)
            cv2.rectangle(frame, (r, h - r - 10), (r + bar_width, h - r), (255, 80, 80), cv2.FILLED)
            cv2.putText(frame, "Hold pinch to drag", (r + 4, h - r - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 80), 1)

        if self._drag_active:
            cv2.putText(frame, "DRAG ACTIVE", (w - 170, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    def close(self) -> None:
        """Release MediaPipe resources and ensure drag state is reset safely."""
        if self._drag_active:
            pyautogui.mouseUp()
            self._drag_active = False
        self._landmarker.close()

    def _draw_landmarks(self, frame: np.ndarray, landmarks: list[Any], w: int, h: int) -> None:
        """Render hand skeleton and joints on frame for visual debugging."""
        for start_idx, end_idx in _HAND_CONNECTIONS:
            p1 = self._lm_to_px(landmarks, start_idx, w, h)
            p2 = self._lm_to_px(landmarks, end_idx, w, h)
            cv2.line(frame, p1, p2, (0, 220, 0), 2)

        for lm in landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            cv2.circle(frame, (px, py), 3, (255, 255, 255), cv2.FILLED)
            cv2.circle(frame, (px, py), 3, (0, 120, 0), 1)

    def _lm_to_px(self, landmarks: list[Any], index: int, w: int, h: int) -> PointI:
        """Convert normalized landmark to pixel coordinates."""
        lm = landmarks[index]
        return int(lm.x * w), int(lm.y * h)
