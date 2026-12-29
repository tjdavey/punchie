"""Measure every hole position on a rectified card."""

import cv2
import numpy as np

from .formats import CardFormat
from .rectify import PIXELS_PER_INCH, RectifiedCard, holeness

UNCERTAIN_BELOW = 0.3
_FULL_CONTRAST = 40.0  # grey levels between card and background
_MAX_SHIFT = 4  # pixels
_BLOCK = 10  # columns that share one shift


_DOUBTFUL = 0.25  # highest confidence for a mark that is only partly like a hole
_WINDOW_EDGE = 3  # pixels around film that are also ignored


def covered_columns(card: RectifiedCard, card_format: CardFormat) -> tuple[int, ...]:
    """Return the columns that an aperture card's film covers.

    Film may graze a neighbouring column without hiding its holes, so at least a
    quarter of the hole width must be covered.
    """
    if card.window is None:
        return ()
    left, _, right, _ = card.window
    reach = card_format.hole_width * PIXELS_PER_INCH / 4
    xs = card_format.column_centres() * PIXELS_PER_INCH
    return tuple(int(i) for i in np.flatnonzero((xs + reach > left) & (xs - reach < right)))


def sample(card: RectifiedCard, card_format: CardFormat) -> tuple[np.ndarray, np.ndarray]:
    """Return (rows, columns) bool punches and (columns,) confidence.

    A hole shows the background evenly across its whole area and has card on
    every side. Printed ink is usually patchy or too pale, or runs on past the
    edges of the hole position. Marks that are like a hole in only some of these
    ways get low confidence.

    Positions covered by film are never punches and do not affect confidence.
    """
    raw = holeness(cv2.blur(card.image, (3, 3)), card.surface, card.ratio).astype(np.float32)
    if card.window:
        left, top, right, bottom = card.window
        raw[max(0, top - _WINDOW_EDGE):bottom + _WINDOW_EDGE,
            max(0, left - _WINDOW_EDGE):right + _WINDOW_EDGE] = 0
    # A pixel far past the background colour is ink or deep shadow, not a hole.
    level = np.where(raw > 1.25, np.maximum(2.5 - raw, 0.5), np.maximum(raw, -0.5))

    xs = np.rint(card_format.column_centres() * PIXELS_PER_INCH - 0.5).astype(int)
    ys = np.rint(card_format.row_centres() * PIXELS_PER_INCH - 0.5).astype(int)
    grid = _aligned_grid(level, ys, xs, card_format)
    # Compare each pixel with a hole as it would look with this image's blur.
    hole = _blurred_hole(card.blur, card_format)
    typical = float(hole.mean())
    needed = 0.8 - 0.04 * min(max(card.blur), 4.0)
    matched = np.clip((_patches(level, grid, hole.shape) / hole - needed) / 0.2 + 0.5, 0, 1)
    matched = matched.mean(axis=(2, 3))
    _, around = _measure(level, grid, card_format)
    sides = (around > 0.6 * typical).sum(axis=0)
    # A dark stroke through this position shows on two sides or more. On one side
    # only, it is more likely to be a printed line next to a real hole.
    _, dark_sides = _measure(np.clip((level / typical - 0.5) / 0.3, 0, 1), grid, card_format)
    spill = (dark_sides > 0.25).sum(axis=0) >= 2

    punches = (matched > 0.5) & (sides < 3)
    confidence = np.abs(matched - 0.5) * 2
    # Solid print, or print touching a hole.
    doubtful = (matched > 0.5) & spill
    # A solid, hole-shaped mark darker than the background may be a shaded hole.
    dark, dark_around = _measure((np.abs(raw) > 1.25).astype(np.float32), grid, card_format)
    doubtful |= ~punches & (dark > 0.8) & ((dark_around > 0.5).sum(axis=0) == 0)
    confidence[doubtful] = np.minimum(confidence[doubtful], _DOUBTFUL)

    contrast = np.linalg.norm(card.surface * (card.ratio - 1), axis=-1) / np.sqrt(3)
    visibility = np.clip(contrast[grid] / _FULL_CONTRAST, 0, 1)
    sharpness = np.clip((typical - 0.45) / 0.3, 0, 1)
    return punches, (confidence * visibility * sharpness).min(axis=0).astype(np.float64)


def _blurred_hole(blur: tuple[float, float], card_format: CardFormat) -> np.ndarray:
    """Return the levels expected in the middle of a hole, which blur lowers."""
    width, height = _core(card_format)
    ys, xs = np.mgrid[-60:61, -60:61]
    hole = ((np.abs(xs) <= card_format.hole_width * PIXELS_PER_INCH / 2)
            & (np.abs(ys) <= card_format.hole_height * PIXELS_PER_INCH / 2)).astype(np.float32)
    hole = cv2.GaussianBlur(hole, (0, 0), max(blur[0], 0.1), sigmaY=max(blur[1], 0.1))
    top, left = 60 - height // 2, 60 - width // 2
    return hole[top:top + height, left:left + width]


def _patches(values: np.ndarray, grid: tuple[np.ndarray, np.ndarray], shape: tuple[int, int]):
    """Return the pixels in the middle of every hole position."""
    height, width = shape
    ys, xs = grid
    return values[ys[..., None, None] + np.arange(height)[:, None] - height // 2,
                  xs[..., None, None] + np.arange(width) - width // 2]


def _core(card_format: CardFormat) -> tuple[int, int]:
    """Return the (width, height) in pixels of the middle of a hole."""
    return (max(1, round(card_format.hole_width * PIXELS_PER_INCH * 0.6)),
            max(1, round(card_format.hole_height * PIXELS_PER_INCH * 0.6)))


def _measure(values: np.ndarray, grid: tuple[np.ndarray, np.ndarray], card_format: CardFormat,
             maps: tuple[np.ndarray, ...] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Average over each hole position, and just outside its four sides."""
    middle, beside, beyond = maps or _filter(values, card_format)
    dx = round(card_format.column_pitch * PIXELS_PER_INCH / 2)
    dy = round(card_format.hole_height * PIXELS_PER_INCH / 2) + 6
    ys, xs = grid
    around = [beside[ys, np.maximum(xs - dx, 0)],
              beside[ys, np.minimum(xs + dx, values.shape[1] - 1)],
              beyond[ys - dy, xs], beyond[ys + dy, xs]]
    return middle[grid], np.stack(around)


def _filter(values: np.ndarray, card_format: CardFormat) -> tuple[np.ndarray, ...]:
    width, height = _core(card_format)
    return (cv2.blur(values, (width, height)), cv2.blur(values, (1, height)),
            cv2.blur(values, (width, 3)))


def _aligned_grid(level: np.ndarray, ys: np.ndarray, xs: np.ndarray, card_format: CardFormat):
    """Return (row, column) pixel arrays, shifting each block to centre its holes.

    The score favours marks with card around them, so that graphics have little
    influence. Squaring makes holes outweigh faint printed digits.
    """
    rows = np.repeat(ys[:, None], len(xs), axis=1)
    columns = np.repeat(xs[None], len(ys), axis=0)
    scores = {}
    maps = _filter(level, card_format)
    for dy in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
        for dx in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
            inside, around = _measure(level, (rows + dy, columns + dx), card_format, maps)
            distinct = np.clip(inside, 0, 1) - np.clip(around, 0, 1).max(axis=0)
            scores[dy, dx] = np.square(np.maximum(distinct, 0)).sum(axis=0)
    for first in range(0, len(xs), _BLOCK):
        block = slice(first, first + _BLOCK)
        dy, dx = max(scores, key=lambda shift: scores[shift][block].sum()
                     - 0.01 * (abs(shift[0]) + abs(shift[1])))
        rows[:, block] += dy
        columns[:, block] += dx
    return rows, columns
