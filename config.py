"""Global configuration values for the AI Virtual Mouse system."""

from __future__ import annotations

import pyautogui

# Disable PyAutoGUI's built-in pause to keep gesture actions responsive.
pyautogui.PAUSE = 0.0

# Keep fail-safe enabled so moving cursor to a corner can stop automation.
pyautogui.FAILSAFE = True

# Auto-detected monitor size for coordinate mapping.
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# Webcam source index (0 is typically the default built-in webcam).
CAMERA_INDEX: int = 0

# Lower capture resolution helps maintain <40 ms/frame on most laptops.
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480

# Ignore the outer frame border to reduce edge jitter and accidental clipping.
FRAME_REDUCTION: int = 90

# Number of recent cursor points used for moving-average smoothing.
# 7 is a strong default for visible jitter reduction with low added lag.
SMOOTHING_WINDOW: int = 7

# Pixel distance threshold for pinch-based click detection.
CLICK_PINCH_THRESHOLD: float = 28.0

# Slightly larger threshold for drag intent, avoiding accidental drags.
DRAG_PINCH_THRESHOLD: float = 36.0

# Minimum time that pinch must be held to start drag-and-drop.
DRAG_HOLD_SECONDS: float = 0.70

# Frame-based cooldown that prevents repeated click spam when fingers stay pinched.
CLICK_COOLDOWN_FRAMES: int = 8

# Two-finger gap threshold required to enter scroll mode.
SCROLL_FINGER_GAP_THRESHOLD: float = 45.0

# Dead-zone in pixels to ignore tiny vertical movement while scrolling.
SCROLL_DEADZONE_PX: int = 2

# Converts vertical delta into OS scroll amount.
SCROLL_SENSITIVITY: float = 0.65

# MediaPipe hand detector confidence threshold.
MIN_HAND_DETECTION_CONFIDENCE: float = 0.70

# MediaPipe hand presence confidence threshold.
MIN_HAND_PRESENCE_CONFIDENCE: float = 0.60

# MediaPipe tracker confidence threshold.
MIN_TRACKING_CONFIDENCE: float = 0.65

# Draw a compact HUD overlay when True.
SHOW_HUD: bool = True

# Informational performance target for this project.
LATENCY_TARGET_MS: float = 40.0
