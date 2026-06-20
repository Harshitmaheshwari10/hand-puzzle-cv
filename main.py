"""
main.py
=======
Hand-Controlled Image Puzzle – Main Application (Fixed Version)

Fixes applied:
  1. SPACE always captures a NEW photo (no re-shuffle of old image)
  2. No face detection requirement – capture anything (object, scene, etc.)
  3. All keyboard shortcuts fixed (S, A, 3, 4, M, R, F, Q)
  4. Layout swaps dynamically:
       BEFORE capture → webcam is large (full left area)
       AFTER  capture → puzzle is large (full left area), webcam is small

States:
  START   → large webcam, press SPACE to begin countdown
  PREVIEW → countdown overlay on large webcam, then capture
  PLAYING → large puzzle left, small webcam top-right, panel right
  SOLVED  → success overlay + particles, press SPACE for NEW photo

Keyboard Shortcuts:
  SPACE → NEW capture (always goes back to camera, never reshuffles)
  R     → Reshuffle same image (keeps current photo)
  S     → Shuffle (same as R)
  A     → Auto-solve
  3     → Switch to 3x3 grid
  4     → Switch to 4x4 grid
  M     → Toggle Swap / Slide mode
  F     → Toggle fullscreen
  Q/ESC → Quit
"""

import cv2
import numpy as np
import argparse
import time
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from modules.hand_tracker  import HandTracker
from modules.puzzle_engine import PuzzleEngine
from modules.ui_renderer   import UIRenderer
from modules.score_manager import ScoreManager

WINDOW_TITLE     = "Hand Puzzle – Computer Vision Project"
DEFAULT_CAM      = 0
DEFAULT_W        = 1280
DEFAULT_H        = 720
COUNTDOWN_SEC    = 3
AUTO_SOLVE_DELAY = 0.12

PANEL_W     = 260
SMALL_CAM_H = 200
SMALL_CAM_W = 280


class AppState:
    START   = "start"
    PREVIEW = "preview"
    PLAYING = "playing"
    SOLVED  = "solved"


class HandPuzzleApp:

    def __init__(self, cam_id: int, win_w: int, win_h: int):
        self.win_w = win_w
        self.win_h = win_h

        self.cap     = self._open_camera(cam_id)
        self.tracker = HandTracker(smooth_window=6, pinch_threshold=48)
        self.puzzle  = PuzzleEngine(grid_size=3, mode="swap")
        self.ui      = UIRenderer(win_w, win_h)
        self.scores  = ScoreManager()

        self.state           = AppState.START
        self.countdown_end   = 0.0
        self.captured_frame  = None
        self.pending_frame   = None
        self.fullscreen      = False
        self.is_best         = False

        self.dragging_from  = None
        self.dragging_tile  = None

        self.solve_queue  = []
        self.solve_next_t = 0.0

        self._particles_done = False

        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_TITLE, win_w, win_h)

    @staticmethod
    def _open_camera(cam_id):
        cap = cv2.VideoCapture(cam_id)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open camera {cam_id}.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def _read_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        return cv2.flip(frame, 1)

    def _board_rect(self):
        size = self.win_h
        return 0, 0, size

    def _panel_x(self):
        return self.win_w - PANEL_W

    def _cam_rect_large(self):
        w = self._panel_x()
        h = self.win_h
        return 0, 0, w, h

    def _cam_rect_small(self):
        bx, by, bsz = self._board_rect()
        x = bsz + 4
        y = 4
        return x, y, SMALL_CAM_W, SMALL_CAM_H

    def run(self):
        print("[INFO] Started. Press SPACE to capture a photo and begin the puzzle.")

        while True:
            raw_frame = self._read_frame()
            if raw_frame is None:
                time.sleep(0.05)
                continue

            fps = self.ui.tick_fps()

            hand_result = self.tracker.process(raw_frame)
            annotated   = hand_result["frame"]

            canvas = self.ui.build_canvas()

            self._auto_solve_tick()

            countdown = None

            if self.state == AppState.START:
                cx, cy, cw, ch = self._cam_rect_large()
                self.ui.draw_webcam(canvas, annotated, cx, cy, cw, ch,
                                    face_detected=False, countdown=None)
                self._draw_start_overlay(canvas, cw, ch)

            elif self.state == AppState.PREVIEW:
                remaining = self.countdown_end - time.time()
                if remaining <= 0:
                    self._do_capture(self.pending_frame)
                else:
                    countdown = int(remaining) + 1
                cx, cy, cw, ch = self._cam_rect_large()
                self.ui.draw_webcam(canvas, annotated, cx, cy, cw, ch,
                                    face_detected=False, countdown=countdown)

            elif self.state in (AppState.PLAYING, AppState.SOLVED):
                bx, by, bsz = self._board_rect()
                self._draw_board(canvas, hand_result, bx, by, bsz)

                sx, sy, sw, sh = self._cam_rect_small()
                small_feed = cv2.resize(annotated, (sw, sh))
                canvas[sy:sy+sh, sx:sx+sw] = small_feed
                cv2.rectangle(canvas, (sx-1, sy-1), (sx+sw, sy+sh), (0,200,255), 2)
                cv2.putText(canvas, "LIVE  [SPACE=new photo]",
                            (sx+4, sy+sh-6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.38, (0, 200, 255), 1, cv2.LINE_AA)

                if self.state == AppState.PLAYING:
                    self._handle_gestures(hand_result, bx, by, bsz)

                if hand_result["cursor"] and self.state == AppState.PLAYING:
                    hcx, hcy = hand_result["cursor"]
                    mapped_x, mapped_y = self._cam_to_board(hcx, hcy, bsz)
                    self.ui.draw_cursor(canvas, mapped_x, mapped_y,
                                        hand_result["pinching"])

                self.ui.update_particles(canvas)

                if self.state == AppState.SOLVED:
                    if not self._particles_done:
                        self.ui.trigger_particles(
                            bx + bsz // 2, self.win_h // 2, count=150)
                        self._particles_done = True
                    self.ui.draw_success_overlay(
                        canvas,
                        moves=self.puzzle.move_count,
                        elapsed=self.puzzle.get_elapsed(),
                        is_best=self.is_best,
                        region_x=bx, region_w=bsz,
                    )

            ref_img = None
            if self.captured_frame is not None:
                _, _, bsz = self._board_rect()
                ref_img = cv2.resize(self.captured_frame, (bsz, bsz))

            self.ui.draw_panel(
                canvas,
                px=self._panel_x(),
                ref_image=ref_img,
                moves=self.puzzle.move_count,
                elapsed=self.puzzle.get_elapsed(),
                grid_size=self.puzzle.grid_size,
                mode=self.puzzle.mode,
                pinching=hand_result["pinching"],
                hand_detected=hand_result["detected"],
                best_times=self.scores.all_bests(),
                fps=fps,
            )

            cv2.imshow(WINDOW_TITLE, canvas)

            key = cv2.waitKey(1) & 0xFF
            if not self._handle_key(key, raw_frame):
                break

        self._cleanup()

    def _draw_board(self, canvas, hand_result, bx, by, bsz):
        if not self.puzzle.tiles:
            return

        hover_pos  = None
        cursor_bxy = None

        if hand_result["cursor"] and self.state == AppState.PLAYING:
            hcx, hcy   = hand_result["cursor"]
            mapped_x, mapped_y = self._cam_to_board(hcx, hcy, bsz)
            cursor_bxy = (mapped_x, mapped_y)
            hover_pos  = self.puzzle.pos_from_pixel(
                mapped_x, mapped_y,
                board_origin=(bx, by),
                board_size=bsz,
            )

        board_img = self.puzzle.build_board_image(
            board_size=bsz,
            highlight_pos=hover_pos if self.state == AppState.PLAYING else None,
            drag_pos=self.dragging_from,
        )
        canvas[by:by+bsz, bx:bx+bsz] = board_img

        if self.dragging_tile is not None and cursor_bxy:
            mx, my = cursor_bxy
            self.ui.draw_dragged_tile(canvas, self.dragging_tile, mx, my,
                                      size=self.puzzle.tile_w)

    def _cam_to_board(self, cam_x, cam_y, board_size):
        cam_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)  or self.win_w
        cam_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self.win_h
        norm_x = cam_x / cam_w
        norm_y = cam_y / cam_h
        bx_out = int(norm_x * board_size)
        by_out = int(norm_y * board_size)
        return bx_out, by_out

    def _handle_gestures(self, hand_result, bx, by, bsz):
        if not hand_result["cursor"]:
            return

        hcx, hcy = hand_result["cursor"]
        mx, my   = self._cam_to_board(hcx, hcy, bsz)

        hover_pos = self.puzzle.pos_from_pixel(
            mx, my, board_origin=(bx, by), board_size=bsz
        )

        if hand_result["pinch_start"] and hover_pos is not None:
            tile_idx = self.puzzle.positions[hover_pos]
            if not (self.puzzle.mode == "slide" and
                    tile_idx == self.puzzle.n_tiles - 1):
                self.dragging_from = hover_pos
                self.dragging_tile = self.puzzle.tiles[tile_idx].copy()

        elif hand_result["pinch_end"] and self.dragging_from is not None:
            if hover_pos is not None and hover_pos != self.dragging_from:
                moved = self.puzzle.try_move(self.dragging_from, hover_pos)
                if moved and self.puzzle.solved:
                    self._on_solved()
            self.dragging_from = None
            self.dragging_tile = None

    def _start_countdown(self, frame):
        self.pending_frame = frame.copy()
        self.state         = AppState.PREVIEW
        self.countdown_end = time.time() + COUNTDOWN_SEC
        print("[INFO] Countdown started – hold still!")

    def _do_capture(self, frame):
        self.captured_frame  = frame.copy()
        self.puzzle.slice_image(frame)
        self.puzzle.shuffle()
        self.state           = AppState.PLAYING
        self.dragging_from   = None
        self.dragging_tile   = None
        self.solve_queue     = []
        self._particles_done = False
        print(f"[INFO] Captured! Puzzle started – "
              f"{self.puzzle.grid_size}x{self.puzzle.grid_size} {self.puzzle.mode} mode")

    def _reshuffle(self):
        if not self.puzzle.tiles:
            return
        self.puzzle.shuffle()
        self.state           = AppState.PLAYING
        self.dragging_from   = None
        self.dragging_tile   = None
        self.solve_queue     = []
        self._particles_done = False
        print("[INFO] Reshuffled same image.")

    def _on_solved(self):
        self.state   = AppState.SOLVED
        self.is_best = self.scores.submit(
            self.puzzle.grid_size, self.puzzle.mode,
            self.puzzle.move_count, self.puzzle.get_elapsed(),
        )
        self._particles_done = False
        print(f"[INFO] Solved! Moves={self.puzzle.move_count} "
              f"Time={self.puzzle.get_elapsed():.1f}s "
              f"{'★ NEW BEST' if self.is_best else ''}")

    def _trigger_auto_solve(self):
        if not self.puzzle.tiles or self.puzzle.solved:
            return
        self.solve_queue  = self.puzzle.auto_solve()
        self.solve_next_t = time.time()
        print(f"[INFO] Auto-solving in {len(self.solve_queue)} steps…")

    def _auto_solve_tick(self):
        if not self.solve_queue:
            return
        if time.time() < self.solve_next_t:
            return
        a, b = self.solve_queue.pop(0)
        self.puzzle.positions[a], self.puzzle.positions[b] = (
            self.puzzle.positions[b], self.puzzle.positions[a]
        )
        self.puzzle.move_count += 1
        self.solve_next_t = time.time() + AUTO_SOLVE_DELAY
        self.puzzle._check_solved()
        if self.puzzle.solved:
            self._on_solved()

    def _draw_start_overlay(self, canvas, w, h):
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, canvas, 0.5, 0, canvas)

        cx, cy = w // 2, h // 2
        font   = cv2.FONT_HERSHEY_DUPLEX

        lines = [
            ("HAND  PUZZLE",                           1.6, (0, 200, 255),   -120),
            ("Computer Vision Project",                0.6, (180, 180, 180),  -60),
            ("Point camera at any scene or object",   0.55, (200, 200, 200),    0),
            ("Press  SPACE  to capture",               0.7, (0, 255, 140),     50),
            ("[3] 3x3  |  [4] 4x4  |  [M] swap/slide mode", 0.45, (150,150,150), 100),
        ]

        for text, scale, color, dy in lines:
            ts = cv2.getTextSize(text, font, scale, 2)[0]
            tx = cx - ts[0] // 2
            ty = cy + dy
            cv2.putText(canvas, text, (tx+2, ty+2), font, scale, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(canvas, text, (tx, ty),     font, scale, color,   2, cv2.LINE_AA)

    def _handle_key(self, key, raw_frame):
        if key == 255:
            return True

        if key in (ord('q'), ord('Q'), 27):
            return False

        if key == ord(' '):
            self._start_countdown(raw_frame)

        elif key in (ord('r'), ord('R'), ord('s'), ord('S')):
            if self.captured_frame is not None:
                self._reshuffle()
            else:
                print("[INFO] No image captured yet. Press SPACE first.")

        elif key in (ord('a'), ord('A')):
            if self.state == AppState.PLAYING:
                self._trigger_auto_solve()

        elif key == ord('3'):
            self.puzzle = PuzzleEngine(grid_size=3, mode=self.puzzle.mode)
            if self.captured_frame is not None:
                self.puzzle.slice_image(self.captured_frame)
                self.puzzle.shuffle()
                self.state = AppState.PLAYING
            print("[INFO] Switched to 3x3 grid")

        elif key == ord('4'):
            self.puzzle = PuzzleEngine(grid_size=4, mode=self.puzzle.mode)
            if self.captured_frame is not None:
                self.puzzle.slice_image(self.captured_frame)
                self.puzzle.shuffle()
                self.state = AppState.PLAYING
            print("[INFO] Switched to 4x4 grid")

        elif key in (ord('m'), ord('M')):
            new_mode = "slide" if self.puzzle.mode == "swap" else "swap"
            self.puzzle = PuzzleEngine(grid_size=self.puzzle.grid_size, mode=new_mode)
            if self.captured_frame is not None:
                self.puzzle.slice_image(self.captured_frame)
                self.puzzle.shuffle()
                self.state = AppState.PLAYING
            print(f"[INFO] Mode → {new_mode}")

        elif key in (ord('f'), ord('F')):
            self.fullscreen = not self.fullscreen
            flag = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
            cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, flag)

        return True

    def _cleanup(self):
        print("[INFO] Exiting…")
        self.tracker.release()
        self.cap.release()
        cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser(description="Hand Puzzle – CV Project")
    p.add_argument("--camera", type=int, default=DEFAULT_CAM)
    p.add_argument("--width",  type=int, default=DEFAULT_W)
    p.add_argument("--height", type=int, default=DEFAULT_H)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        app = HandPuzzleApp(args.camera, args.width, args.height)
        app.run()
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
        sys.exit(0)