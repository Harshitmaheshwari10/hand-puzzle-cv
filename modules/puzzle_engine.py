"""
modules/puzzle_engine.py
========================
Puzzle Logic Engine – grid management, shuffling, solving, and state.

Responsibilities:
  - Slice a captured image into NxN tiles
  - Randomly shuffle tiles (ensuring the puzzle is solvable)
  - Track tile positions and movements
  - Detect solved state
  - Provide an automatic solver (A* search)
  - Manage move counter and support for swap/slide mechanics

Author : Hand Puzzle Project
"""

import cv2
import numpy as np
import random
import heapq
import time
from copy import deepcopy
from typing import Optional, Tuple, List


class PuzzleEngine:
    """
    Core puzzle logic.

    The puzzle stores tiles as a 1-D list (row-major).  The 'blank' tile
    used for sliding is the last tile in the original ordering (index N²-1).
    When swap mode is active every tile can be swapped with any other tile.

    Parameters
    ----------
    grid_size : 3 for 3×3 (Easy) or 4 for 4×4 (Hard).
    mode      : 'slide' – classic 15-puzzle sliding, or
                'swap'  – drag any tile onto any other tile.
    """

    def __init__(self, grid_size: int = 3, mode: str = "swap"):
        self.grid_size   = grid_size
        self.n_tiles     = grid_size * grid_size
        self.mode        = mode          # 'swap' | 'slide'

        # Tile images (list of BGR np.ndarray, length n_tiles)
        self.tiles: List[Optional[np.ndarray]] = []
        # Original tile images for reference
        self.original_tiles: List[Optional[np.ndarray]] = []

        # Permutation: positions[i] = which original tile sits at position i
        self.positions: List[int] = list(range(self.n_tiles))

        # Tile pixel size (set when image is sliced)
        self.tile_w = 0
        self.tile_h = 0

        # State
        self.move_count   = 0
        self.start_time   = None
        self.elapsed_time = 0.0
        self.solved       = False
        self.active       = False        # puzzle has been started

        # Dragging state (for the UI layer)
        self.dragging_pos: Optional[int] = None   # board position being dragged

    # ──────────────────────────────────────────────────────────────────────
    # Image slicing
    # ──────────────────────────────────────────────────────────────────────

    def slice_image(self, image: np.ndarray) -> bool:
        """
        Divide *image* into self.grid_size × self.grid_size tiles.

        The image is resized to a square whose side is a multiple of
        grid_size for pixel-perfect alignment.

        Returns True on success.
        """
        n   = self.grid_size
        # Choose tile size: try to keep ~160 px per tile on a 480 px side
        target = max(120, min(200, 480 // n)) * n
        side   = target

        resized = cv2.resize(image, (side, side))

        self.tile_w = side // n
        self.tile_h = side // n

        self.tiles          = []
        self.original_tiles = []

        for row in range(n):
            for col in range(n):
                y1 = row * self.tile_h
                y2 = y1  + self.tile_h
                x1 = col * self.tile_w
                x2 = x1  + self.tile_w
                tile = resized[y1:y2, x1:x2].copy()
                self.tiles.append(tile)
                self.original_tiles.append(tile.copy())

        # Reset to solved order
        self.positions = list(range(self.n_tiles))
        self.move_count = 0
        self.solved     = False
        self.active     = False
        return True

    # ──────────────────────────────────────────────────────────────────────
    # Shuffle
    # ──────────────────────────────────────────────────────────────────────

    def shuffle(self, num_moves: int = 200):
        """
        Shuffle tiles by applying *num_moves* random valid moves.
        Guarantees the puzzle is solvable (since we start from a solved
        state and only apply legal moves).
        """
        if not self.tiles:
            return
        self.positions  = list(range(self.n_tiles))
        self.move_count = 0
        self.solved     = False

        if self.mode == "swap":
            # Simple random swap shuffle
            for _ in range(max(num_moves, self.n_tiles * 4)):
                a, b = random.sample(range(self.n_tiles), 2)
                self.positions[a], self.positions[b] = (
                    self.positions[b], self.positions[a]
                )
        else:
            # Slide shuffle – random blank moves
            blank = self.n_tiles - 1
            prev_blank = -1
            for _ in range(num_moves):
                neighbors = self._slide_neighbors(blank)
                # Avoid immediately reversing last move
                choices = [nb for nb in neighbors if nb != prev_blank]
                if not choices:
                    choices = neighbors
                nb      = random.choice(choices)
                self.positions[blank], self.positions[nb] = (
                    self.positions[nb], self.positions[blank]
                )
                prev_blank = blank
                blank      = nb

        self.start_time = time.time()
        self.active     = True

    # ──────────────────────────────────────────────────────────────────────
    # Move handling
    # ──────────────────────────────────────────────────────────────────────

    def try_move(self, from_pos: int, to_pos: int) -> bool:
        """
        Attempt to move/swap the tile at *from_pos* to *to_pos*.

        Swap mode  : always succeeds.
        Slide mode : succeeds only if one position is the blank and the
                     other is an adjacent neighbour.

        Returns True if the move was executed.
        """
        if from_pos == to_pos:
            return False

        if self.mode == "swap":
            self.positions[from_pos], self.positions[to_pos] = (
                self.positions[to_pos], self.positions[from_pos]
            )
            self.move_count += 1
            self._check_solved()
            return True

        # Slide mode
        blank_original = self.n_tiles - 1
        blank_pos = self.positions.index(blank_original)
        if from_pos == blank_pos:
            from_pos, to_pos = to_pos, from_pos

        if to_pos != blank_pos:
            return False
        if to_pos not in self._slide_neighbors(from_pos):
            return False

        self.positions[from_pos], self.positions[blank_pos] = (
            self.positions[blank_pos], self.positions[from_pos]
        )
        self.move_count += 1
        self._check_solved()
        return True

    # ──────────────────────────────────────────────────────────────────────
    # Auto-solve (A* for 3×3, random walk hint for 4×4)
    # ──────────────────────────────────────────────────────────────────────

    def auto_solve(self) -> List[Tuple[int, int]]:
        """
        Return a list of (from_pos, to_pos) swap pairs that solve the puzzle.
        For 3×3 uses A*, for 4×4 uses greedy selection (fast but not optimal).
        """
        if self.mode == "swap":
            return self._solve_by_swap()
        else:
            return self._solve_slide_astar() if self.grid_size == 3 else []

    def _solve_by_swap(self) -> List[Tuple[int, int]]:
        """Greedy: repeatedly put the smallest misplaced tile in its place."""
        perm = self.positions[:]
        moves = []
        for target in range(len(perm) - 1):
            if perm[target] == target:
                continue
            # Find where target tile currently is
            src = perm.index(target)
            perm[target], perm[src] = perm[src], perm[target]
            moves.append((target, src))
        return moves

    def apply_solution(self, moves: List[Tuple[int, int]]):
        """Apply a pre-computed solution list step by step."""
        for a, b in moves:
            self.positions[a], self.positions[b] = (
                self.positions[b], self.positions[a]
            )
            self.move_count += 1
        self._check_solved()

    # ──────────────────────────────────────────────────────────────────────
    # Rendering helpers
    # ──────────────────────────────────────────────────────────────────────

    def build_board_image(
        self,
        board_size: int,
        highlight_pos: Optional[int] = None,
        drag_pos: Optional[int]      = None,
        gap: int                     = 3,
    ) -> np.ndarray:
        """
        Compose the puzzle grid into a single image of size *board_size*×*board_size*.

        Parameters
        ----------
        board_size    : Pixel size of the output square.
        highlight_pos : Grid position to draw a hover highlight on.
        drag_pos      : Grid position currently being dragged (drawn semi-transparent).
        gap           : Pixel gap between tiles.
        """
        n       = self.grid_size
        canvas  = np.zeros((board_size, board_size, 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)   # dark background

        cell = (board_size - gap * (n + 1)) // n

        for pos in range(self.n_tiles):
            row = pos // n
            col = pos  % n
            x1  = gap + col * (cell + gap)
            y1  = gap + row * (cell + gap)
            x2  = x1 + cell
            y2  = y1 + cell

            tile_idx  = self.positions[pos]
            tile_img  = cv2.resize(self.tiles[tile_idx], (cell, cell))

            # Skip blank tile in slide mode (drawn as empty)
            if self.mode == "slide" and tile_idx == self.n_tiles - 1:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (50, 50, 50), -1)
                continue

            # Dragging tile – show ghost
            if pos == drag_pos:
                ghost = tile_img.copy()
                cv2.addWeighted(ghost, 0.3, canvas[y1:y2, x1:x2], 0.7, 0,
                                canvas[y1:y2, x1:x2])
                continue

            canvas[y1:y2, x1:x2] = tile_img

            # Hover highlight
            if pos == highlight_pos and pos != drag_pos:
                overlay = canvas[y1:y2, x1:x2].copy()
                cv2.rectangle(overlay, (0, 0), (cell, cell), (0, 220, 255), -1)
                cv2.addWeighted(overlay, 0.25, canvas[y1:y2, x1:x2], 0.75, 0,
                                canvas[y1:y2, x1:x2])
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 255), 2)

            # Thin border on each tile
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 70, 70), 1)

        # Green glow border when solved
        if self.solved:
            cv2.rectangle(canvas, (0, 0),
                          (board_size - 1, board_size - 1), (0, 255, 100), 4)

        return canvas

    def get_tile_rect(
        self, pos: int, board_size: int, gap: int = 3
    ) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) pixel rectangle of tile at grid *pos*."""
        n    = self.grid_size
        cell = (board_size - gap * (n + 1)) // n
        row  = pos // n
        col  = pos  % n
        x1   = gap + col * (cell + gap)
        y1   = gap + row * (cell + gap)
        return x1, y1, x1 + cell, y1 + cell

    def pos_from_pixel(
        self, px: int, py: int, board_origin: Tuple[int, int], board_size: int, gap: int = 3
    ) -> Optional[int]:
        """
        Map pixel (px, py) relative to *board_origin* onto a grid position.
        Returns None if the point is outside the board or in a gap.
        """
        ox, oy = board_origin
        lx     = px - ox
        ly     = py - oy
        if not (0 <= lx < board_size and 0 <= ly < board_size):
            return None
        n    = self.grid_size
        cell = (board_size - gap * (n + 1)) // n
        col  = lx // (cell + gap)
        row  = ly // (cell + gap)
        # Check we're not in a gap
        if lx - col * (cell + gap) < gap or ly - row * (cell + gap) < gap:
            return None
        if col >= n or row >= n:
            return None
        return int(row * n + col)

    # ──────────────────────────────────────────────────────────────────────
    # State helpers
    # ──────────────────────────────────────────────────────────────────────

    def _check_solved(self):
        if self.positions == list(range(self.n_tiles)):
            self.solved = True
            if self.start_time:
                self.elapsed_time = time.time() - self.start_time

    def get_elapsed(self) -> float:
        if self.solved or not self.start_time:
            return self.elapsed_time
        return time.time() - self.start_time

    def _slide_neighbors(self, pos: int) -> List[int]:
        n   = self.grid_size
        row = pos // n
        col = pos  % n
        nb  = []
        if row > 0:     nb.append(pos - n)
        if row < n - 1: nb.append(pos + n)
        if col > 0:     nb.append(pos - 1)
        if col < n - 1: nb.append(pos + 1)
        return nb

    # ──────────────────────────────────────────────────────────────────────
    # A* solver for 3×3 slide puzzle
    # ──────────────────────────────────────────────────────────────────────

    def _solve_slide_astar(self) -> List[Tuple[int, int]]:
        """A* using Manhattan distance heuristic for the 8-puzzle."""
        n    = self.grid_size
        goal = tuple(range(self.n_tiles))
        start = tuple(self.positions)

        def h(state):
            dist = 0
            for i, v in enumerate(state):
                if v == self.n_tiles - 1:
                    continue
                gr, gc = v // n, v % n
                cr, cc = i // n, i % n
                dist += abs(gr - cr) + abs(gc - cc)
            return dist

        open_set = []
        heapq.heappush(open_set, (h(start), 0, start, []))
        visited  = {start: 0}

        while open_set:
            f, g, state, path = heapq.heappop(open_set)
            if state == goal:
                return path
            blank = state.index(self.n_tiles - 1)
            for nb in self._slide_neighbors(blank):
                new_state = list(state)
                new_state[blank], new_state[nb] = new_state[nb], new_state[blank]
                new_state = tuple(new_state)
                ng = g + 1
                if new_state not in visited or visited[new_state] > ng:
                    visited[new_state] = ng
                    heapq.heappush(
                        open_set,
                        (ng + h(new_state), ng, new_state, path + [(nb, blank)]),
                    )
        return []   # unsolvable (shouldn't happen)
