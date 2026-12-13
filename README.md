
# Air Canvas – Virtual Whiteboard

An interactive computer vision application that allows
users to draw in the air using hand gestures detected
through a webcam.

## Features

- Real-time hand tracking using MediaPipe.
- Index finger drawing.
- Two-finger selection mode.
- Gesture-based colour selection.
- Virtual eraser.
- Open-palm canvas clearing.
- Drawing smoothing.
- PNG image exporting.

## Technologies

- Python
- OpenCV
- MediaPipe
- NumPy

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd AirCanvas
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
python main.py
```

## Controls

| Gesture / Key | Action |
|---|---|
| Index finger | Draw |
| Index + middle | Selection |
| Open palm | Clear canvas |
| C | Clear canvas |
| S | Save drawing |
| Q | Exit |

## Project Structure

- main.py: Application entry point.
- hand_tracking.py: Hand landmark detection.
- gestures.py: Gesture classification.
- canvas.py: Drawing engine.
- toolbar.py: Colour selection interface.

## Future Improvements

- Undo and redo functionality.
- Adjustable brush sizes.
- More drawing colours.
- Improved gesture recognition.
- Performance monitoring.
