# AI Virtual Mouse

AI Virtual Mouse is a production-quality computer vision application that controls the system cursor in real time using webcam hand gestures. It uses MediaPipe Hand Landmarker for robust 21-point tracking, OpenCV for frame processing and visualization, and PyAutoGUI for OS mouse actions with smoothing, cooldown protection, and drag-hold logic.

## Features

- Real-time cursor control from index finger trajectory.
- Left click via thumb-index pinch with anti-spam cooldown.
- Right click via thumb-middle pinch with independent cooldown.
- Two-finger vertical scrolling with dead-zone filtering.
- Hold-to-drag gesture with visual progress feedback.
- HUD overlay with gesture label, FPS, and per-frame latency.

## Requirements

- Python 3.10+
- Webcam
- Windows, macOS, or Linux desktop environment

## Installation

```bash
python -m venv .venv
```

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

- Press Q in the application window to exit.
- If webcam is not detected, adjust CAMERA_INDEX in config.py.

## Gesture Map

- Move cursor: raise and move index finger.
- Left click: pinch thumb + index.
- Right click: pinch thumb + middle.
- Scroll: raise index + middle close together and move vertically.
- Drag and drop: hold thumb + index pinch, then release.

## Project Structure

```text
virtual-mouse/
|-- config.py
|-- utils.py
|-- gesture_controller.py
|-- main.py
|-- requirements.txt
|-- hand_landmarker.task
|-- README.md
`-- demo/
```

## Performance Notes

- Target latency is under 40 ms per frame on a typical laptop webcam setup.
- Lower frame resolution and compact MediaPipe settings improve real-time responsiveness.
- Smoothing window and thresholds in config.py can be tuned for hardware and user preference.

## Troubleshooting

- Camera not opening: try different CAMERA_INDEX values (0, 1, 2).
- Cursor too jittery: increase SMOOTHING_WINDOW.
- Missed clicks: increase CLICK_PINCH_THRESHOLD slightly.
- Too many accidental clicks: increase CLICK_COOLDOWN_FRAMES.

## License

MIT License.
