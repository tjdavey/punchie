"""Measure every hole position on a rectified card."""

import cv2
import numpy as np

from .formats import CardFormat
from .rectify import PIXELS_PER_INCH, RectifiedCard, holeness

UNCERTAIN_BELOW = 0.3
_FULL_CONTRAST = 40.0  # grey levels between card and background
_MAX_SHIFT = 4  # pixels
_BLOCK = 10  # columns that share one shift


def sample(card: RectifiedCard, card_format: CardFormat) -> tuple[np.ndarray, np.ndarray]:
    """Return (rows, columns) bool punches and (columns,) confidence."""
    level = holeness(cv2.blur(card.image, (3, 3)), card.surface, card.ratio)
    # A pixel far past the background colour is ink or deep shadow. Treat it as
    # ambiguous, so that it lowers confidence instead of passing for a hole.
    level = np.where(level > 1.25, np.maximum(2.5 - level, 0.5), level)
    level = np.maximum(level, -0.5).astype(np.float32)
    # Average over the middle of each hole. For a circle this box also fits.
    box = (max(1, round(card_format.hole_width * PIXELS_PER_INCH * 0.6)),
           max(1, round(card_format.hole_height * PIXELS_PER_INCH * 0.6)))
    level = cv2.blur(level, box)
    contrast = np.linalg.norm(card.surface * (card.ratio - 1), axis=-1) / np.sqrt(3)

    xs = np.rint(card_format.column_centres() * PIXELS_PER_INCH - 0.5).astype(int)
    ys = np.rint(card_format.row_centres() * PIXELS_PER_INCH - 0.5).astype(int)
    values = np.empty((card_format.rows, card_format.columns), np.float32)
    for first in range(0, card_format.columns, _BLOCK):
        block = slice(first, first + _BLOCK)
        values[:, block] = _best_shift(level, ys, xs[block])

    punches = values > 0.5
    margin = np.clip(np.abs(values - 0.5) * 2, 0, 1)
    visibility = np.clip(contrast[np.ix_(ys, xs)] / _FULL_CONTRAST, 0, 1)
    return punches, (margin * visibility).min(axis=0).astype(np.float64)


def _best_shift(level: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Sample a block at the small shift that best centres its holes.

    Squaring makes holes outweigh the faint marks left by printed digits.
    """
    best, best_score = None, -np.inf
    for dy in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
        for dx in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
            values = level[np.ix_(ys + dy, xs + dx)]
            score = np.square(np.clip(values, 0, 1)).sum() - 0.01 * (abs(dx) + abs(dy))
            if score > best_score:
                best, best_score = values, score
    return best
