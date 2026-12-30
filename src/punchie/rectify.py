"""Warp a located card to a standard size and turn it the right way up."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .aperture import coarse_surface, find_window
from .errors import OrientationError
from .formats import CardFormat

PIXELS_PER_INCH = 200
MARGIN = 30  # pixels of background kept on every side
_GAP = 6  # pixels next to the card edge that are ignored
_TOO_DARK = 0.2  # a background darker than this, relative to the card, has no clear hue
_SAME_HUE = 0.15  # radians between two colours

ORIENTATIONS = ("auto", "normal", "rotated", "flipped", "flipped-rotated")

# Whether to reverse (rows, columns) to return a card to normal.
_REVERSALS = {
    "normal": (False, False),
    "rotated": (True, True),
    "flipped": (False, True),
    "flipped-rotated": (True, False),
}


@dataclass(frozen=True)
class RectifiedCard:
    image: np.ndarray  # (h, w, 3) float32, card area only
    surface: np.ndarray  # (h, w, 3) float32, local colour of the unpunched card
    ratio: np.ndarray  # (3,) background colour divided by card colour
    window: tuple[int, int, int, int] | None = None  # film: left, top, right, bottom
    blur: tuple[float, float] = (0.0, 0.0)  # sigma across and down, in pixels
    hidden: np.ndarray | None = None  # (h, w) bool, covered or outside the picture


def rectify(image: np.ndarray, corners: np.ndarray, card_format: CardFormat,
            orientation: str = "auto", hidden: Sequence[np.ndarray] = ()) -> RectifiedCard:
    """Flatten a card. `hidden` is the parts of it that cannot be seen, as polygons in the image."""
    width = round(card_format.width * PIXELS_PER_INCH)
    height = round(card_format.height * PIXELS_PER_INCH)

    # Shrink large images first, because warping alone would alias.
    shrink = width / max(np.linalg.norm(corners[1] - corners[0]),
                         np.linalg.norm(corners[2] - corners[3]))
    if shrink < 0.7:
        image = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        corners = (corners + 0.5) * shrink - 0.5
        hidden = [(part + 0.5) * shrink - 0.5 for part in hidden]

    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    transform = cv2.getPerspectiveTransform(corners.astype(np.float32), target + MARGIN - 0.5)
    size = (width + 2 * MARGIN, height + 2 * MARGIN)
    canvas = cv2.warpPerspective(image, transform, size, flags=cv2.INTER_LINEAR)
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
    window = find_window(card, PIXELS_PER_INCH)
    surface = _card_surface(card, card_format, window)
    ratio = _background_ratio(canvas, visible, surface)
    # A large block of dark print is not card surface.
    coarse = np.maximum(coarse_surface(card, PIXELS_PER_INCH), 1.0)
    printed = holeness(surface, coarse, ratio) > 0.5
    surface[printed] = coarse[printed]
    blur = _edge_blur(canvas, surface, ratio)

    card = card.astype(np.float32)
    if orientation == "auto":
        orientation = _detect_orientation(card, surface, ratio, card_format)
    reverse_rows, reverse_columns = _REVERSALS[orientation]
    step = (slice(None, None, -1 if reverse_rows else 1),
            slice(None, None, -1 if reverse_columns else 1))
    if window:
        left, top, right, bottom = window
        if reverse_columns:
            left, right = width - right, width - left
        if reverse_rows:
            top, bottom = height - bottom, height - top
        window = left, top, right, bottom
    return RectifiedCard(card[step].copy(), surface[step].copy(), ratio, window, blur,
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
    squared = np.maximum(np.sum(difference**2, axis=-1), 1.0)
    return np.sum((image - surface) * difference, axis=-1) / squared


def _detect_orientation(card: np.ndarray, surface: np.ndarray, ratio: np.ndarray,
                        card_format: CardFormat) -> str:
    level = holeness(card, surface, ratio)
    relative = card / surface
    cut_w = card_format.cut_width * PIXELS_PER_INCH
    cut_h = card_format.cut_height * PIXELS_PER_INCH
    ys, xs = np.mgrid[0:int(cut_h), 0:int(cut_w)]
    # The middle of the cut triangle, clear of its three edges.
    triangle = (xs / cut_w + ys / cut_h < 0.75) & (xs >= 4) & (ys >= 4)
    found = []
    for name, (reverse_rows, reverse_columns) in _REVERSALS.items():
        turn = (slice(None, None, -1 if reverse_rows else 1),
                slice(None, None, -1 if reverse_columns else 1))
        corner = level[turn][:int(cut_h), :int(cut_w)][triangle]
        colour = np.median(relative[turn][:int(cut_h), :int(cut_w)][triangle], axis=0)
        if np.median(corner) > 0.5 and not _is_shaded_card(colour, ratio):
            found.append(name)
    if len(found) != 1:
        raise OrientationError(
            f"expected one cut corner but found {len(found)}; pass orientation explicitly")
    return found[0]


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
