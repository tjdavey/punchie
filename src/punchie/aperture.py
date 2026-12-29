"""Find the microfilm window of an aperture card."""

import cv2
import numpy as np

_STEP = 8  # reduction used to look for the window
_COARSE_MEDIAN = 2.8  # inches; large enough that a window fills less than half
_DIFFERENCE = 0.3  # colour change from the card, relative to its brightness
_SIDE_LIMITS = (1.0, 2.6)  # inches
_MIN_FILL = 0.9


def find_window(card: np.ndarray, pixels_per_inch: int) -> tuple[int, int, int, int] | None:
    """Return the film window as (left, top, right, bottom) pixels, or None.

    A window is a solid rectangle, far larger than a hole, that does not match
    the card. Film that is nearly the colour of the card cannot be found.
    """
    small, surface = _reduce(card, pixels_per_inch)
    mask = _differs(small, surface)
    # Remove holes and print, which are much smaller than a window.
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((8, 8), np.uint8))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    low, high = (limit * pixels_per_inch for limit in _SIDE_LIMITS)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if not (low <= w * _STEP <= high and low <= h * _STEP <= high):
            continue
        filled = cv2.drawContours(np.zeros_like(mask), [contour], -1, 1, -1)
        if np.count_nonzero(filled) < _MIN_FILL * w * h:
            continue
        return _refine(card, surface, (x, y, w, h))
    return None


def coarse_surface(card: np.ndarray, pixels_per_inch: int) -> np.ndarray:
    """Estimate the card's colour, ignoring even large marks and windows."""
    _, surface = _reduce(card, pixels_per_inch)
    return cv2.resize(surface, (card.shape[1], card.shape[0])).astype(np.float32)


def _reduce(card: np.ndarray, pixels_per_inch: int) -> tuple[np.ndarray, np.ndarray]:
    small = cv2.resize(card, None, fx=1 / _STEP, fy=1 / _STEP, interpolation=cv2.INTER_AREA)
    return small, cv2.medianBlur(small, round(_COARSE_MEDIAN * pixels_per_inch / _STEP) | 1)


def _differs(image: np.ndarray, surface: np.ndarray) -> np.ndarray:
    surface = surface.astype(np.float32)
    change = np.linalg.norm(image - surface, axis=2)
    return (change > _DIFFERENCE * np.linalg.norm(surface, axis=2)).astype(np.uint8)


def _refine(card: np.ndarray, surface: np.ndarray, box: tuple[int, int, int, int]):
    """Measure the edges of a coarse window at full resolution."""
    x, y, w, h = (value * _STEP for value in box)
    pad = 2 * _STEP
    left, top = max(0, x - pad), max(0, y - pad)
    region = card[top:y + h + pad, left:x + w + pad]
    full = cv2.resize(surface, (card.shape[1], card.shape[0]))
    mask = _differs(region, full[top:y + h + pad, left:x + w + pad])
    across = np.flatnonzero(mask[pad:-pad].mean(axis=0) > 0.5)
    down = np.flatnonzero(mask[:, pad:-pad].mean(axis=1) > 0.5)
    if not len(across) or not len(down):
        return x, y, x + w, y + h
    return (left + int(across[0]), top + int(down[0]),
            left + int(across[-1]) + 1, top + int(down[-1]) + 1)
