"""Application entry point for the AI Virtual Mouse project."""

from __future__ import annotations

import sys

import cv2

import config
from gesture_controller import GestureController


def main() -> None:
    """Open webcam stream, process frames with gesture controller, and display output."""
    print("=" * 58)
    print("AI Virtual Mouse started")
    print(f"Screen: {config.SCREEN_WIDTH} x {config.SCREEN_HEIGHT}")
    print(f"Camera index: {config.CAMERA_INDEX}")
    print("Press Q to exit")
    print("=" * 58)

    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("[ERROR] Webcam unavailable. Verify camera permissions and CAMERA_INDEX.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        controller = GestureController()
    except Exception as exc:
        cap.release()
        print(f"[ERROR] Failed to initialize gesture pipeline: {exc}")
        sys.exit(1)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Frame capture failed; retrying.")
                continue

            frame = cv2.flip(frame, 1)
            annotated = controller.detect(frame)
            cv2.imshow("AI Virtual Mouse | Press Q to quit", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        controller.close()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
