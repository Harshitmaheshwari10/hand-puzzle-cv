# 🧩 Hand-Controlled Image Puzzle
### A Computer Vision Project using OpenCV, MediaPipe & Python

---

## 📌 Project Overview

An interactive puzzle game where **no mouse or keyboard is needed to play** — your hand controls everything via webcam.

1. The app captures your webcam feed in real-time.
2. You press **SPACE** to snapshot any scene (your face, an object, artwork).
3. The image is sliced into a **3×3 or 4×4** grid and shuffled.
4. You solve the puzzle by **pinching and dragging tiles** with your index finger and thumb.

---

## 🎯 Features

| Feature | Details |
|---|---|
| **Hand Tracking** | MediaPipe Hands – 21 landmark real-time tracking |
| **Gesture Control** | Index finger cursor + pinch-to-grab + release-to-drop |
| **Smooth Cursor** | Rolling-average buffer reduces jitter (configurable window) |
| **Face Detection** | Haar cascade detects faces before capture (green indicator) |
| **Two Grid Sizes** | 3×3 Easy or 4×4 Hard (press `3` / `4`) |
| **Two Game Modes** | **Swap** – drag any tile anywhere; **Slide** – classic 15-puzzle |
| **Auto-Solver** | Greedy swap solver (3×3 also uses A*) with animated playback |
| **Move Counter** | Counts every tile move |
| **Timer** | Starts on shuffle, stops on solve |
| **Best Times** | Persisted to `saves/best_times.json` per grid/mode |
| **Particle FX** | 150-particle burst animation on puzzle completion |
| **Success Overlay** | Displays moves, time, and "New Best!" badge |
| **Reference Image** | Side panel shows the original for guidance |
| **FPS Display** | Smoothed real-time frame rate counter |
| **Fullscreen** | Toggle with `F` key |
| **Dark Theme** | Full dark UI with cyan accent palette |

---

## 🗂 Folder Structure

```
hand_puzzle/
│
├── main.py                   ← App entry point & state machine
├── requirements.txt          ← Python dependencies
├── setup.py                  ← One-command environment setup
├── README.md                 ← This file
│
├── modules/
│   ├── __init__.py           ← Package exports
│   ├── hand_tracker.py       ← MediaPipe hand tracking & pinch detection
│   ├── puzzle_engine.py      ← Tile slicing, shuffle, solve, board render
│   ├── ui_renderer.py        ← HUD, panels, particles, overlays
│   ├── face_detector.py      ← Haar cascade face detection
│   └── score_manager.py      ← Persistent JSON best-time records
│
├── saves/
│   └── best_times.json       ← Auto-created on first solve
│
├── assets/                   ← (Optional) custom images / icons
└── sounds/                   ← (Optional) sound effect files
```

---

## ⚙️ Installation

### Requirements
- Python **3.9 – 3.11** (MediaPipe 0.10 requires ≤ 3.11)
- A **webcam** (built-in or USB)
- **Windows 10/11**, **macOS 12+**, or **Ubuntu 20.04+**

### Step-by-step

```bash
# 1. Clone / download the project
git clone https://github.com/yourname/hand-puzzle.git
cd hand-puzzle/hand_puzzle

# 2. Create a virtual environment (recommended)
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# OR use the helper script which also verifies imports
python setup.py
```

---

## 🚀 Running the Application

```bash
# Default (camera 0, 1280×720 window)
python main.py

# Specify a different camera
python main.py --camera 1

# Custom window size
python main.py --width 1920 --height 1080
```

---

## 🕹 Controls

### ✋ Hand Gestures (main gameplay)

| Gesture | Action |
|---|---|
| Move index finger | Move cursor over tiles |
| Pinch (thumb + index close) | Grab a tile |
| Move hand while pinching | Drag the tile |
| Release pinch | Drop / swap tile |

### ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `SPACE` | Capture image / restart puzzle |
| `S` | Shuffle current puzzle |
| `A` | Auto-solve (animated) |
| `3` | Switch to 3×3 grid |
| `4` | Switch to 4×4 grid |
| `M` | Toggle Swap ↔ Slide mode |
| `F` | Toggle fullscreen |
| `Q` / `ESC` | Quit |

---

## 🏗 Module Architecture

### `main.py` – Orchestrator
The application state machine. Manages the `START → PREVIEW → PLAYING → SOLVED` lifecycle, dispatches events to subsystems, and composes the final canvas each frame.

```
State machine:
  START   → camera live, waiting for SPACE
  PREVIEW → 3-second countdown overlay
  PLAYING → puzzle active, gestures tracked
  SOLVED  → success animation, waiting for replay
```

### `modules/hand_tracker.py` – Hand Tracking
- Wraps `mediapipe.solutions.hands`
- Extracts 21 landmark pixel positions
- Implements rolling-average cursor smoothing (configurable window)
- Pinch detection via Euclidean distance between thumb tip and index tip
- Returns a clean result dict per frame (detected, cursor, pinch state, landmarks)

### `modules/puzzle_engine.py` – Puzzle Logic
- **`slice_image()`** – resizes image to a perfect multiple of grid_size, then slices into tiles
- **`shuffle()`** – applies N random legal moves (guarantees solvability)
- **`try_move()`** – validates and applies swap or slide moves
- **`build_board_image()`** – composites all tiles into a single board image with hover/drag highlights
- **`auto_solve()`** – greedy O(N²) swap solver; 3×3 slide uses A* with Manhattan heuristic
- **`pos_from_pixel()`** – maps screen coordinates → grid position

### `modules/ui_renderer.py` – UI & Visual FX
- `build_canvas()` – fresh dark background
- `draw_webcam()` – blits the annotated camera feed with optional countdown
- `draw_panel()` – right-side HUD (stats, reference thumb, gesture guide, shortcuts)
- `draw_start_screen()` – semi-transparent welcome overlay
- `draw_dragged_tile()` – ghost tile follows the cursor while pinching
- `draw_success_overlay()` – animated results banner
- `Particle` class – each particle has velocity, gravity, drag, alpha fade

### `modules/face_detector.py` – Face Detection
- Uses `cv2.CascadeClassifier` with OpenCV's bundled Haar cascade
- Returns bounding boxes + boolean `face_detected`
- Draws teal corner tick-marks around detected faces

### `modules/score_manager.py` – Persistent Scores
- Saves/loads `saves/best_times.json` (one record per grid/mode combination)
- `submit()` returns `True` when a new best is set
- `all_bests()` returns display-ready dict for the side panel

---

## 🔧 Tuning & Customisation

| Parameter | Location | Description |
|---|---|---|
| `smooth_window` | `HandTracker.__init__` | Larger = smoother but laggier cursor |
| `pinch_threshold` | `HandTracker.__init__` | Smaller px = harder to trigger pinch |
| `detection_confidence` | `HandTracker.__init__` | Raise if too many false positives |
| `COUNTDOWN_SEC` | `main.py` | Seconds before capture |
| `AUTO_SOLVE_DELAY` | `main.py` | Seconds between auto-solve steps |
| `num_moves` in `shuffle()` | `puzzle_engine.py` | Shuffle difficulty |

---

## 🐛 Troubleshooting

**Camera not opening**
```bash
# Try a different index
python main.py --camera 1
```

**Low FPS / lag**
- Reduce window size: `python main.py --width 960 --height 540`
- Close other camera applications
- Use 3×3 grid instead of 4×4

**Hand not detected**
- Improve lighting (face the light source)
- Keep hand within 30–80 cm of camera
- Plain background improves detection

**MediaPipe install error (Python 3.12+)**
```bash
pip install mediapipe --pre   # pre-release may support newer Python
# or use Python 3.10/3.11 with pyenv / conda
```

---

## 📚 Technologies Used

| Library | Version | Role |
|---|---|---|
| `opencv-python` | ≥ 4.8 | Webcam capture, image processing, drawing |
| `mediapipe` | ≥ 0.10 | Hand landmark detection |
| `numpy` | ≥ 1.24 | Array operations, image math |
| `pygame` | ≥ 2.5 | (Optional) sound effects |
| `Pillow` | ≥ 10.0 | (Optional) extended image format support |

---

## 📄 License

MIT – free for personal and commercial use.

---

## 🌟 GitHub Portfolio Tips

Suggested repo description:
> "Real-time computer vision puzzle game – control tiles with hand gestures using OpenCV & MediaPipe. Includes A* auto-solver, particle effects, and persistent leaderboard."

Suggested topics: `python`, `opencv`, `mediapipe`, `computer-vision`, `hand-tracking`, `gesture-recognition`, `image-processing`, `game`
