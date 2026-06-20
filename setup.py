#!/usr/bin/env python3
"""
setup.py
========
One-command environment setup for the Hand Puzzle project.

Usage:
  python setup.py
"""

import subprocess
import sys
import os


def run(cmd: list, description: str):
    print(f"\n[SETUP] {description}…")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"[WARN] Command exited with code {result.returncode}. "
              f"Continuing anyway.")


def main():
    print("=" * 60)
    print(" Hand-Controlled Image Puzzle – Environment Setup")
    print("=" * 60)

    # 1. Upgrade pip
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
        "Upgrading pip")

    # 2. Install dependencies
    req = os.path.join(os.path.dirname(__file__), "requirements.txt")
    run([sys.executable, "-m", "pip", "install", "-r", req],
        "Installing requirements")

    # 3. Create directories
    for d in ["saves", "assets", "sounds"]:
        path = os.path.join(os.path.dirname(__file__), d)
        os.makedirs(path, exist_ok=True)
    print("\n[SETUP] Created project directories (saves/, assets/, sounds/)")

    # 4. Verify imports
    print("\n[SETUP] Verifying imports…")
    checks = {
        "cv2":       "OpenCV",
        "mediapipe": "MediaPipe",
        "numpy":     "NumPy",
        "pygame":    "Pygame",
        "PIL":       "Pillow",
    }
    all_ok = True
    for mod, name in checks.items():
        try:
            __import__(mod)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} – MISSING")
            all_ok = False

    print()
    if all_ok:
        print("[SETUP] ✓ All dependencies installed successfully!")
        print("\n  Run the application with:")
        print("      python main.py")
        print("\n  Optional flags:")
        print("      python main.py --camera 1   (if camera 0 is not your webcam)")
        print("      python main.py --width 1920 --height 1080")
    else:
        print("[SETUP] Some dependencies are missing. Try:")
        print("      pip install -r requirements.txt")


if __name__ == "__main__":
    main()
