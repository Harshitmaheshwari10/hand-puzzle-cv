"""
modules/ui_renderer.py
======================
UI Renderer – draws all HUD elements, overlays, animations, and screens.
"""

import cv2
import numpy as np
import time
import random
import math
from typing import Optional, List, Tuple

BG_DARK     = (20,  20,  20)
BG_PANEL    = (35,  35,  40)
ACCENT      = (0,  200, 255)
ACCENT2     = (0,  255, 140)
WARNING     = (0,  140, 255)
TEXT_MAIN   = (230, 230, 230)
TEXT_DIM    = (140, 140, 140)
PINCH_COL   = (0,  255,   0)
NO_HAND     = (80,  80,  80)
SUCCESS_COL = (0,  255, 100)

FONT    = cv2.FONT_HERSHEY_DUPLEX
FONT_SM = cv2.FONT_HERSHEY_SIMPLEX


class Particle:
    def __init__(self, cx: int, cy: int):
        angle    = random.uniform(0, 2 * math.pi)
        speed    = random.uniform(3, 10)
        self.x   = float(cx)
        self.y   = float(cy)
        self.vx  = math.cos(angle) * speed
        self.vy  = math.sin(angle) * speed
        self.life   = random.uniform(0.6, 1.4)
        self.born   = time.time()
        self.color  = random.choice([
            (0, 255, 180), (255, 220, 0), (0, 180, 255),
            (255, 80, 200), (100, 255, 100),
        ])
        self.radius = random.randint(3, 8)

    def alive(self) -> bool:
        return (time.time() - self.born) < self.life

    def update_draw(self, canvas: np.ndarray):
        age   = time.time() - self.born
        alpha = max(0.0, 1.0 - age / self.life)
        self.x  += self.vx
        self.y  += self.vy
        self.vy += 0.3
        self.vx *= 0.97
        cx, cy = int(self.x), int(self.y)
        r = max(1, int(self.radius * alpha))
        h, w = canvas.shape[:2]
        if 0 <= cx < w and 0 <= cy < h:
            cv2.circle(canvas, (cx, cy), r, self.color, -1)


class UIRenderer:
    PANEL_W = 280

    def __init__(self, window_w: int = 1280, window_h: int = 720):
        self.window_w = window_w
        self.window_h = window_h
        self.particles: List[Particle] = []
        self._fps_buf = []
        self._last_t  = time.time()

    def build_canvas(self) -> np.ndarray:
        return np.full((self.window_h, self.window_w, 3), BG_DARK, dtype=np.uint8)

    def draw_webcam(self, canvas, frame, x, y, w, h,
                    face_detected=False, countdown=None):
        resized = cv2.resize(frame, (w, h))
        canvas[y:y+h, x:x+w] = resized
        cv2.rectangle(canvas, (x-1, y-1), (x+w, y+h), ACCENT, 2)
        cv2.putText(canvas, "Point camera at subject – press SPACE to capture",
                    (x+8, y+h-10), FONT_SM, 0.45, TEXT_DIM, 1, cv2.LINE_AA)
        if countdown is not None and countdown > 0:
            text = str(countdown)
            ts   = cv2.getTextSize(text, FONT, 4, 8)[0]
            tx   = x + (w - ts[0]) // 2
            ty   = y + (h + ts[1]) // 2
            cv2.putText(canvas, text, (tx, ty), FONT, 4, (0,0,0),  10, cv2.LINE_AA)
            cv2.putText(canvas, text, (tx, ty), FONT, 4, WARNING,   6, cv2.LINE_AA)

    def draw_panel(self, canvas, px, ref_image, moves, elapsed,
                   grid_size, mode, pinching, hand_detected, best_times, fps):
        pw = self.PANEL_W
        ph = self.window_h
        cv2.rectangle(canvas, (px, 0), (px + pw - 1, ph - 1), BG_PANEL, -1)
        cv2.line(canvas, (px, 0), (px, ph), ACCENT, 1)

        x = px + 12
        y = 20

        cv2.putText(canvas, "HAND PUZZLE", (x, y + 18), FONT, 0.7, ACCENT, 2, cv2.LINE_AA)
        y += 40
        cv2.line(canvas, (px+6, y), (px+pw-6, y), ACCENT, 1)
        y += 16

        mins  = int(elapsed) // 60
        secs  = int(elapsed) % 60
        t_str = f"{mins:02d}:{secs:02d}"

        for label, value, color in [
            ("Moves", str(moves),          TEXT_MAIN),
            ("Time",  t_str,               TEXT_MAIN),
            ("Grid",  f"{grid_size}x{grid_size}", ACCENT2),
            ("Mode",  mode.upper(),        ACCENT2),
        ]:
            cv2.putText(canvas, label,       (x,      y+14), FONT_SM, 0.42, TEXT_DIM,  1, cv2.LINE_AA)
            cv2.putText(canvas, value,       (x+90,   y+14), FONT_SM, 0.55, color,     1, cv2.LINE_AA)
            y += 26

        y += 4
        cv2.line(canvas, (px+6, y), (px+pw-6, y), (55,55,55), 1)
        y += 14

        cv2.putText(canvas, "Best Times", (x, y+12), FONT_SM, 0.45, TEXT_DIM, 1, cv2.LINE_AA)
        y += 22
        for key, val in best_times.items():
            if val:
                bm, bt = val
                cv2.putText(canvas, f"  {key}: {bm}mv  {bt:.0f}s",
                            (x, y+12), FONT_SM, 0.38, ACCENT2, 1, cv2.LINE_AA)
                y += 18
        y += 6
        cv2.line(canvas, (px+6, y), (px+pw-6, y), (55,55,55), 1)
        y += 14

        # Reference thumbnail – fixed width calculation
        if ref_image is not None:
            cv2.putText(canvas, "Reference", (x, y+12), FONT_SM, 0.45, TEXT_DIM, 1, cv2.LINE_AA)
            y += 16
            canvas_w = canvas.shape[1]
            x1_thumb = px + 12
            x2_thumb = min(canvas_w - 1, px + pw - 12)
            tw = x2_thumb - x1_thumb
            th = tw
            if tw > 0:
                thumb = cv2.resize(ref_image, (tw, th))
                ty1 = y
                ty2 = y + th
                if ty2 <= ph:
                    canvas[ty1:ty2, x1_thumb:x2_thumb] = thumb
                    cv2.rectangle(canvas, (x1_thumb, ty1), (x2_thumb-1, ty2-1), ACCENT, 1)
                y = ty2 + 12

        cv2.line(canvas, (px+6, y), (px+pw-6, y), (55,55,55), 1)
        y += 14

        if hand_detected:
            hc   = PINCH_COL if pinching else ACCENT
            hlbl = "PINCH active (grab)" if pinching else "Index finger tracked"
        else:
            hc   = NO_HAND
            hlbl = "No hand detected"
        cv2.putText(canvas, hlbl, (x, y+12), FONT_SM, 0.40, hc, 1, cv2.LINE_AA)
        y += 22

        guide = [
            ("SPACE", "New photo"),
            ("R/S",   "Reshuffle"),
            ("A",     "Auto-solve"),
            ("3",     "3x3 grid"),
            ("4",     "4x4 grid"),
            ("M",     "Swap/Slide"),
            ("F",     "Fullscreen"),
            ("Q",     "Quit"),
        ]
        cv2.line(canvas, (px+6, y), (px+pw-6, y), (55,55,55), 1)
        y += 12
        cv2.putText(canvas, "Shortcuts", (x, y+12), FONT_SM, 0.40, TEXT_DIM, 1, cv2.LINE_AA)
        y += 18
        for k, desc in guide:
            cv2.putText(canvas, f"[{k}]", (x,    y+12), FONT_SM, 0.38, ACCENT,   1, cv2.LINE_AA)
            cv2.putText(canvas, desc,     (x+52, y+12), FONT_SM, 0.35, TEXT_DIM, 1, cv2.LINE_AA)
            y += 16
            if y > ph - 10:
                break

        cv2.putText(canvas, f"FPS: {fps:.0f}", (px+8, ph-8),
                    FONT_SM, 0.38, (80,80,80), 1, cv2.LINE_AA)

    def draw_cursor(self, canvas, cx, cy, pinching, offset_x=0, offset_y=0):
        ax = cx + offset_x
        ay = cy + offset_y
        color = PINCH_COL if pinching else ACCENT
        cv2.circle(canvas, (ax, ay), 14, color, -1)
        cv2.circle(canvas, (ax, ay), 16, (255,255,255), 2)
        if pinching:
            cv2.circle(canvas, (ax, ay), 22, PINCH_COL, 1)

    def draw_dragged_tile(self, canvas, tile_img, cx, cy, size=100):
        resized = cv2.resize(tile_img, (size, size))
        x1 = cx - size // 2
        y1 = cy - size // 2
        x2 = x1 + size
        y2 = y1 + size
        h, w = canvas.shape[:2]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(w, x2), min(h, y2)
        dx1, dy1 = x1c - x1, y1c - y1
        dx2, dy2 = size - (x2 - x2c), size - (y2 - y2c)
        if x2c > x1c and y2c > y1c:
            roi  = canvas[y1c:y2c, x1c:x2c]
            tile = resized[dy1:dy2, dx1:dx2]
            cv2.addWeighted(tile, 0.75, roi, 0.25, 0, roi)
            canvas[y1c:y2c, x1c:x2c] = roi
            cv2.rectangle(canvas, (x1c, y1c), (x2c-1, y2c-1), ACCENT, 2)

    def trigger_particles(self, cx, cy, count=120):
        for _ in range(count):
            self.particles.append(Particle(cx, cy))

    def update_particles(self, canvas):
        self.particles = [p for p in self.particles if p.alive()]
        for p in self.particles:
            p.update_draw(canvas)

    def draw_success_overlay(self, canvas, moves, elapsed, is_best, region_x, region_w):
        cx = region_x + region_w // 2
        cy = self.window_h // 2
        overlay = canvas.copy()
        bw, bh = 420, 180
        cv2.rectangle(overlay, (cx-bw//2, cy-bh//2), (cx+bw//2, cy+bh//2), (20,20,20), -1)
        cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
        cv2.rectangle(canvas, (cx-bw//2, cy-bh//2), (cx+bw//2-1, cy+bh//2-1), SUCCESS_COL, 3)

        def ctext(text, scale, color, dy, thickness=2):
            ts = cv2.getTextSize(text, FONT, scale, thickness)[0]
            cv2.putText(canvas, text, (cx - ts[0]//2, cy + dy + ts[1]//2),
                        FONT, scale, color, thickness, cv2.LINE_AA)

        ctext("PUZZLE  SOLVED!", 1.1, SUCCESS_COL, -52)
        m, s = int(elapsed)//60, int(elapsed)%60
        ctext(f"Moves: {moves}   Time: {m:02d}:{s:02d}", 0.55, TEXT_MAIN, 0)
        if is_best:
            ctext("New Best!", 0.65, (0, 230, 255), 38)
        ctext("SPACE = new photo  |  R = reshuffle", 0.42, TEXT_DIM, 72)

    def tick_fps(self) -> float:
        now = time.time()
        self._fps_buf.append(now - self._last_t)
        self._last_t = now
        if len(self._fps_buf) > 30:
            self._fps_buf.pop(0)
        avg = sum(self._fps_buf) / len(self._fps_buf)
        return 1.0 / avg if avg > 0 else 0.0