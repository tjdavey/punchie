"""Measure every hole position on a rectified card."""

from dataclasses import replace

import cv2
import numpy as np

from .formats import CardFormat
from .marks import averages, core, find_marks, measure, patches
from .rectify import PIXELS_PER_INCH, RectifiedCard, holeness

UNCERTAIN_BELOW = 0.3
_FULL_CONTRAST = 40.0  # grey levels between card and background
_MAX_SHIFT = 4  # pixels
_BLOCK = 10  # columns that share one shift
_DOUBTFUL = 0.25  # highest confidence for a mark that is only partly like a hole
_SPECKLED = 0.025  # typical difference between neighbouring pixels in patchy ink
_COLOUR_TOLERANCE = 25.0  # colour difference put down to paper grain and lighting
_BACKED_MATCH = 0.9
_MAX_OFF_CENTRE = 5  # pixels between a hole-shaped mark and its grid position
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
    Positions hidden in the image are never punches either, but leave their column
    uncertain.
    """
    smooth = cv2.blur(card.image, (3, 3))
    raw, lenient, level = _levels(card, smooth)
    contrast = _contrast(card)

    xs = np.rint(card_format.column_centres() * PIXELS_PER_INCH - 0.5).astype(int)
    ys = np.rint(card_format.row_centres() * PIXELS_PER_INCH - 0.5).astype(int)
    grid = _aligned_grid(level, ys, xs, card_format)
    # Something else, such as another card, may lie behind some or all of the holes.
    marks = find_marks(smooth / card.surface, ys, xs, card_format)
    shaded_marks = marks.shaded(card.ratio)
    shaded_holes = shaded_marks & marks.likely
    marks.leave_out(averages(level, card_format)[0][marks.centres] > 0.5)
    backed_holes = np.zeros(shaded_holes.shape, bool)
    for ratio in marks.shared_colours():
        backed = replace(card, ratio=ratio)
        _, other_lenient, other_level = _levels(backed, smooth)
        lenient = np.maximum(lenient, other_lenient)
        level = np.maximum(level, other_level)
        backed_holes |= marks.likely & marks.alike(ratio)
        contrast = np.minimum(contrast, _contrast(backed))
        grid = _aligned_grid(level, ys, xs, card_format)
    centred = np.maximum(*(abs(a - b) for a, b in zip(marks.centres, grid))) <= _MAX_OFF_CENTRE
    backed_holes |= shaded_holes & centred
    # Compare each pixel with a hole as it would look with this image's blur.
    hole = _blurred_hole(card.blur, card_format)
    typical = float(hole.mean())
    needed = 0.8 - 0.04 * min(max(card.blur), 4.0)

    def middles(values):
        """Return the pixels in the middle of every hole position."""
        return patches(values, grid, *(np.arange(n) - n // 2 for n in hole.shape))

    def match(values):
        return np.clip((middles(values) / hole - needed) / 0.2 + 0.5, 0, 1).mean(axis=(2, 3))

    def around(values):
        return measure(averages(values, card_format), grid, card_format)

    matched = match(level)
    # Lighting varies the colour inside these, but their outline is exact.
    matched[backed_holes] = np.maximum(matched[backed_holes], _BACKED_MATCH)
    sides = (around(level)[1] > 0.6 * typical).sum(axis=0)
    # A dark stroke through this position shows on two sides or more. On one side
    # only, it is more likely to be a printed line next to a real hole.
    _, dark_sides = around(np.clip((level / typical - 0.5) / 0.3, 0, 1))
    spill = (dark_sides > 0.25).sum(axis=0) >= 2

    solid = (matched > 0.5) & (sides < 3)
    punches = solid & ~(spill & _speckled(card, middles, solid & ~spill))
    confidence = np.abs(matched - 0.5) * 2
    # Solid print, or print touching a hole.
    doubtful = (matched > 0.5) & spill
    # A solid, hole-shaped mark darker than the background may be a shaded hole.
    dark, dark_around = around((np.abs(raw) > 1.25).astype(np.float32))
    # So may one that is a darker shade of the background's own colour.
    shaded, _ = around(_shaded(card, smooth))
    doubtful |= (matched <= 0.5) & (match(lenient) > 0.5) & (shaded > 0.8)
    doubtful |= ~punches & (dark > 0.8) & ((dark_around > 0.5).sum(axis=0) == 0)
    doubtful |= (marks.clear | (shaded_marks & centred)) & ~punches
    confidence[doubtful] = np.minimum(confidence[doubtful], _DOUBTFUL)

    visibility = np.clip(contrast[grid] / _FULL_CONTRAST, 0, 1)
    sharpness = np.clip((typical - 0.45) / 0.3, 0, 1)
    if card.hidden is not None:
        hidden = cv2.dilate(card.hidden.astype(np.uint8), np.ones(hole.shape, np.uint8))[grid] > 0
        punches &= ~hidden
        confidence[hidden] = 0
    return punches, (confidence * visibility * sharpness).min(axis=0).astype(np.float64)


def _mismatch(card: RectifiedCard, image: np.ndarray, level: np.ndarray) -> np.ndarray:
    """Measure colour that no mixture of card and background explains.

    The scale is that of holeness: 1 is the difference between card and background.
    """
    difference = card.surface * (card.ratio - 1)
    residue = np.linalg.norm(image - card.surface - level[..., None] * difference, axis=-1)
    contrast = np.maximum(np.linalg.norm(difference, axis=-1), 1.0)
    return np.maximum(residue - _COLOUR_TOLERANCE, 0) / contrast


def _shaded(card: RectifiedCard, image: np.ndarray) -> np.ndarray:
    """Return 1 where a pixel could be background in shade, and 0 elsewhere."""
    background = card.surface * card.ratio
    shade = (image * background).sum(axis=-1) / np.maximum((background**2).sum(axis=-1), 1.0)
    residue = np.linalg.norm(image - shade[..., None] * background, axis=-1)
    return ((shade > 0.35) & (residue < _COLOUR_TOLERANCE)).astype(np.float32)


def _speckled(card: RectifiedCard, middles, clear_holes: np.ndarray) -> np.ndarray:
    """Return which positions have the uneven texture of ink rather than a hole.

    Medians ignore the edge of a hole that is slightly off centre. Clear holes
    elsewhere on the card show how much of the texture is only image noise.
    """
    level = holeness(card.image, card.surface, card.ratio).astype(np.float32)
    texture = np.median(middles(np.abs(level - cv2.blur(level, (3, 3)))), axis=(2, 3))
    noise = float(np.median(texture[clear_holes])) if clear_holes.any() else 0.0
    return texture > max(_SPECKLED, 2 * noise)


def _levels(card: RectifiedCard, image: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return how like the background each pixel is: raw, by brightness, and by colour."""
    raw = holeness(image, card.surface, card.ratio).astype(np.float32)
    if card.window:
        left, top, right, bottom = card.window
        raw[max(0, top - _WINDOW_EDGE):bottom + _WINDOW_EDGE,
            max(0, left - _WINDOW_EDGE):right + _WINDOW_EDGE] = 0
    # A pixel far past the background colour is ink or deep shadow, not a hole.
    lenient = np.where(raw > 1.25, np.maximum(2.5 - raw, 0.5), np.maximum(raw, -0.5))
    # Black ink is partly like a coloured background, so mark down other colours.
    level = np.where(lenient > 0, np.maximum(lenient - _mismatch(card, image, raw), 0), lenient)
    return raw, lenient, level


def _contrast(card: RectifiedCard) -> np.ndarray:
    return np.linalg.norm(card.surface * (card.ratio - 1), axis=-1) / np.sqrt(3)


def _blurred_hole(blur: tuple[float, float], card_format: CardFormat) -> np.ndarray:
    """Return the levels expected in the middle of a hole, which blur lowers."""
    width, height = core(card_format)
    ys, xs = np.mgrid[-60:61, -60:61]
    hole = ((np.abs(xs) <= card_format.hole_width * PIXELS_PER_INCH / 2)
            & (np.abs(ys) <= card_format.hole_height * PIXELS_PER_INCH / 2)).astype(np.float32)
    hole = cv2.GaussianBlur(hole, (0, 0), max(blur[0], 0.1), sigmaY=max(blur[1], 0.1))
    top, left = 60 - height // 2, 60 - width // 2
    return hole[top:top + height, left:left + width]


def _aligned_grid(level: np.ndarray, ys: np.ndarray, xs: np.ndarray, card_format: CardFormat):
    """Return (row, column) pixel arrays, shifting each block to centre its holes.

    The score favours marks with card around them, so that graphics have little
    influence. Squaring makes holes outweigh faint printed digits.
    """
    rows = np.repeat(ys[:, None], len(xs), axis=1)
    columns = np.repeat(xs[None], len(ys), axis=0)
    scores = {}
    averaged = averages(level, card_format)
    for dy in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
        for dx in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
            inside, around = measure(averaged, (rows + dy, columns + dx), card_format)
            distinct = np.clip(inside, 0, 1) - np.clip(around, 0, 1).max(axis=0)
            scores[dy, dx] = np.square(np.maximum(distinct, 0)).sum(axis=0)
    for first in range(0, len(xs), _BLOCK):
        block = slice(first, first + _BLOCK)
        dy, dx = max(scores, key=lambda shift: scores[shift][block].sum()
                     - 0.01 * (abs(shift[0]) + abs(shift[1])))
        rows[:, block] += dy
        columns[:, block] += dx
    return rows, columns
