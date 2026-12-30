"""Warp a located card to a standard size and turn it the right way up."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np

from .aperture import find_window
from .formats import CardFormat
from .geometry import flatten

PIXELS_PER_INCH = 200
MARGIN = 30  # pixels of background kept on every side
_GAP = 6  # pixels next to the card edge that are ignored
_TOO_DARK = 0.2  # a background darker than this, relative to the card, has no clear hue
_MIN_CUT = 0.45  # how much of a cut corner must show background; print may fill 0.42
_SAME_HUE = 0.15  # radians between two colours

ORIENTATIONS = ("auto", "normal", "rotated")


class Orientation(IntEnum):
    """How a card lies in an image, as the EXIF orientation tag.

    Each name is what turns the image upright, with angles clockwise. The mirrored ones,
    2, 4, 5 and 7, show the back of the card.
    """

    NORMAL = 1
    MIRROR_HORIZONTAL = 2
    ROTATE_180 = 3
    MIRROR_VERTICAL = 4
    TRANSPOSE = 5
    ROTATE_90 = 6
    TRANSVERSE = 7
    ROTATE_270 = 8


@dataclass(frozen=True)
class RectifiedCard:
    image: np.ndarray  # (h, w, 3) float32, card area only, the right way up
    surface: np.ndarray  # (h, w, 3) float32, local colour of the unpunched card
    ratio: np.ndarray  # (3,) background colour divided by card colour
    orientation: Orientation = Orientation.NORMAL  # before it was turned
    window: tuple[int, int, int, int] | None = None  # film: left, top, right, bottom
    blur: tuple[float, float] = (0.0, 0.0)  # sigma across and down, in pixels
    hidden: np.ndarray | None = None  # (h, w) bool, covered or outside the picture


def rectify(image: np.ndarray, corners: np.ndarray, card_format: CardFormat,
            orientation: str = "auto", hidden: Sequence[np.ndarray] = (),
            reversed: bool = False) -> RectifiedCard:
    """Flatten a card and turn it the right way up.

    `hidden` is the parts of it that cannot be seen, as polygons in the image. `reversed`
    says that the image shows the back.
    """
    width = round(card_format.width * PIXELS_PER_INCH)
    height = round(card_format.height * PIXELS_PER_INCH)

    canvas, transform = flatten(image, corners, (width, height), MARGIN)
    size = canvas.shape[1::-1]
    visible = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8), transform, size)

    inner = slice(MARGIN, MARGIN + height), slice(MARGIN, MARGIN + width)
    covered = visible < 255
    for part in hidden:
        outline = cv2.perspectiveTransform(part[None].astype(np.float32), transform)[0]
        mask = np.zeros(covered.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.rint(outline).astype(np.int32), 1)
        reach = _GAP + 1  # the edge of what covers the card is not exact
        covered |= cv2.dilate(mask, np.ones((reach, reach), np.uint8)) > 0
        visible[covered] = 0
    missing = covered[inner].copy() if covered[inner].any() else None
    if missing is not None:
        canvas[covered] = np.median(canvas[inner][~missing], axis=0)
    card = canvas[inner]
    window, coarse = find_window(card, PIXELS_PER_INCH)
    surface = _card_surface(card, card_format, window)
    ratio = _background_ratio(canvas, visible, surface)
    # A large block of dark print is not card surface.
    coarse = np.maximum(coarse, 1.0)
    printed = holeness(surface, coarse, ratio) > 0.5
    surface[printed] = coarse[printed]
    blur = _edge_blur(canvas, surface, ratio)

    card = card.astype(np.float32)
    upside_down = orientation == "rotated"
    if orientation == "auto":
        upside_down = _is_upside_down(card, surface, ratio, card_format)
    reverse_rows, reverse_columns = upside_down, upside_down != reversed
    found = _orientation(corners, upside_down, reversed)
    step = _turn(reverse_rows, reverse_columns)
    if window:
        left, top, right, bottom = window
        if reverse_columns:
            left, right = width - right, width - left
        if reverse_rows:
            top, bottom = height - bottom, height - top
        window = left, top, right, bottom
    return RectifiedCard(card[step].copy(), surface[step].copy(), ratio, found, window, blur,
                         None if missing is None else missing[step].copy())


def _card_surface(card: np.ndarray, card_format: CardFormat,
                  window: tuple[int, int, int, int] | None) -> np.ndarray:
    """Estimate the unpunched colour of the card at every pixel."""
    filled = card.copy()
    if window:
        _fill_window(filled, window)
    cut_w = round(card_format.cut_width * PIXELS_PER_INCH) + _GAP
    cut_h = round(card_format.cut_height * PIXELS_PER_INCH) + _GAP
    # Any corner may be cut away, so cover each with card colour from beside it.
    for rows in (slice(None), slice(None, None, -1)):
        for columns in (slice(None), slice(None, None, -1)):
            view = filled[rows, columns]
            view[:cut_h, :cut_w] = np.median(view[_GAP:cut_h, cut_w:3 * cut_w], axis=(0, 1))
    # Leave out the outermost pixels, which may be background.
    inner = filled[_GAP:-_GAP, _GAP:-_GAP].copy()
    # Holes cover less than half of any neighbourhood, so the median is card.
    blurred = cv2.medianBlur(inner, 61)
    blurred = cv2.copyMakeBorder(blurred, _GAP, _GAP, _GAP, _GAP, cv2.BORDER_REPLICATE)
    return np.maximum(blurred.astype(np.float32), 1.0)


def _fill_window(card: np.ndarray, window: tuple[int, int, int, int]) -> None:
    """Paint over film, blending the card colours found on either side."""
    left, top, right, bottom = window
    left, right = max(_GAP, left - _GAP), min(card.shape[1] - _GAP, right + _GAP)
    rows = slice(max(0, top - _GAP), bottom + _GAP)
    before = np.median(card[rows, max(0, left - 60):left], axis=(0, 1))
    after = np.median(card[rows, right:right + 60], axis=(0, 1))
    blend = np.linspace(0, 1, right - left)[:, None]
    card[rows, left:right] = before * (1 - blend) + after * blend


def _background_ratio(canvas: np.ndarray, visible: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """Compare background to the nearest card surface.

    A ratio, unlike a colour, is unaffected by shading across the image.
    """
    extended = cv2.copyMakeBorder(surface, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_REPLICATE)
    ring = visible == 255
    ring[MARGIN - _GAP:-(MARGIN - _GAP), MARGIN - _GAP:-(MARGIN - _GAP)] = False
    if not ring.any():
        return np.ones(3, np.float32)  # no contrast, so nothing will look certain
    return np.median(canvas[ring] / extended[ring], axis=0).astype(np.float32)


def _edge_blur(canvas: np.ndarray, surface: np.ndarray, ratio: np.ndarray) -> tuple[float, float]:
    """Estimate blur from how sharply the card's own edges meet the background.

    Unlike the holes, the edges cannot be confused with printed graphics.
    """
    extended = cv2.copyMakeBorder(surface, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_REPLICATE)
    level = np.clip(holeness(canvas.astype(np.float32), extended, ratio), 0, 1)

    def sigma(strip):  # rows cross the edge
        middle = strip[len(strip) // 5:-(len(strip) // 5)].astype(np.float32)
        steps = np.abs(np.diff(cv2.blur(middle, (1, 9)), axis=1)).max(axis=1)
        return 0.399 / max(float(np.median(steps)), 0.01)  # peak slope of a Gaussian edge

    across = min(sigma(level[:, :2 * MARGIN]), sigma(level[:, -2 * MARGIN:]))
    down = min(sigma(level[:2 * MARGIN].T), sigma(level[-2 * MARGIN:].T))
    return across, down


def holeness(image: np.ndarray, surface: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """Scale each pixel so that card surface is 0 and background is 1."""
    difference = surface * (ratio - 1)
    squared = np.maximum(np.einsum("...i,...i", difference, difference), 1.0)
    return np.einsum("...i,...i", image - surface, difference) / squared


def _is_upside_down(card: np.ndarray, surface: np.ndarray, ratio: np.ndarray,
                    card_format: CardFormat) -> bool:
    """Return whether the corner cut, which belongs at either end of the top edge, is below.

    If there is no cut, or there seem to be cuts both above and below, assume it is not.
    """
    card = cv2.blur(card, (5, 5))  # noise would blur the difference between light and dark
    level = holeness(card, surface, ratio)
    relative = card / surface
    cut_w = card_format.cut_width * PIXELS_PER_INCH
    cut_h = card_format.cut_height * PIXELS_PER_INCH
    ys, xs = np.mgrid[0:int(cut_h), 0:int(cut_w)]
    # The middle of the cut triangle, clear of its three edges.
    triangle = (xs / cut_w + ys / cut_h < 0.75) & (xs >= 4) & (ys >= 4)

    def is_cut(turn):
        dark = triangle & (level[turn][:int(cut_h), :int(cut_w)] > 0.5)
        return dark.sum() > _MIN_CUT * triangle.sum() and not _is_shaded_card(
            np.median(relative[turn][:int(cut_h), :int(cut_w)][dark], axis=0), ratio)

    above, below = (any(is_cut(_turn(upside_down, mirrored)) for mirrored in (False, True))
                    for upside_down in (False, True))
    return below and not above


def _orientation(corners: np.ndarray, upside_down: bool, reversed: bool) -> Orientation:
    across, down = corners[1] - corners[0]
    quarter_turns = round(np.arctan2(down, across) / (np.pi / 2)) + 2 * upside_down  # clockwise
    return Orientation(((2, 7, 4, 5) if reversed else (1, 8, 3, 6))[quarter_turns % 4])


def _turn(reverse_rows: bool, reverse_columns: bool) -> tuple[slice, slice]:
    return (slice(None, None, -1 if reverse_rows else 1),
            slice(None, None, -1 if reverse_columns else 1))


def _is_shaded_card(colour: np.ndarray, ratio: np.ndarray) -> bool:
    """Return whether a dark corner has the card's hue rather than the background's.

    Both colours are relative to the card. A shadow darkens the card but hardly changes
    its hue. If the background has nearly the same hue as the card, this cannot tell.
    """
    def angle(a, b):
        size = np.linalg.norm(a) * np.linalg.norm(b)
        return np.arccos(np.clip(a @ b / max(size, 1e-6), -1, 1))

    card = np.ones(3)
    if np.linalg.norm(ratio) < _TOO_DARK or angle(ratio, card) < _SAME_HUE:
        return False
    return bool(angle(colour, card) < angle(colour, ratio))
