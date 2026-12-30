"""Measure every hole position on a rectified card."""

from dataclasses import replace

import cv2
import numpy as np

from .backing import SAME_COLOUR, clear_holes, hole_colours
from .formats import CardFormat
from .rectify import PIXELS_PER_INCH, RectifiedCard, holeness

UNCERTAIN_BELOW = 0.3
_FULL_CONTRAST = 40.0  # grey levels between card and background
_MAX_SHIFT = 4  # pixels
_BLOCK = 10  # columns that share one shift


_DOUBTFUL = 0.25  # highest confidence for a mark that is only partly like a hole
_SPECKLED = 0.025  # typical difference between neighbouring pixels in patchy ink
_COLOUR_TOLERANCE = 25.0  # colour difference put down to paper grain and lighting
_MIN_TO_STRAIGHTEN = 8  # holes
_BACKED_MATCH = 0.9
_MIN_BACKED = 4  # holes needed to accept another background colour
_MAX_OFF_CENTRE = 5  # pixels between a hole-shaped mark and its grid position
_BLURRED_BRIGHTER = 0.1  # how much blur may lighten a hole, as a fraction of the card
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
    odd, likely, marks, colours, centres = clear_holes(
        smooth / card.surface, ys, xs, card_format, PIXELS_PER_INCH)
    shaded_holes, shaded_marks = _shaded_holes(card, odd, likely, marks, colours)
    unexplained = _filter(level, card_format)[0][centres] <= 0.5
    odd &= unexplained
    likely &= unexplained
    marks &= unexplained
    backed_holes = np.zeros(odd.shape, bool)
    for ratio in hole_colours(odd, likely, marks, colours, _MIN_BACKED):
        backed = replace(card, ratio=ratio)
        _, other_lenient, other_level = _levels(backed, smooth)
        lenient = np.maximum(lenient, other_lenient)
        level = np.maximum(level, other_level)
        backed_holes |= likely & (np.linalg.norm(colours - ratio, axis=-1) < SAME_COLOUR)
        contrast = np.minimum(contrast, _contrast(backed))
        grid = _aligned_grid(level, ys, xs, card_format)
    off_centre = np.maximum(abs(centres[0] - grid[0]), abs(centres[1] - grid[1]))
    backed_holes |= shaded_holes & (off_centre <= _MAX_OFF_CENTRE)
    shaded_marks &= off_centre <= _MAX_OFF_CENTRE
    # Compare each pixel with a hole as it would look with this image's blur.
    hole = _blurred_hole(card.blur, card_format)
    typical = float(hole.mean())
    needed = 0.8 - 0.04 * min(max(card.blur), 4.0)

    def match(values):
        patches = _patches(values, grid, hole.shape) / hole
        return np.clip((patches - needed) / 0.2 + 0.5, 0, 1).mean(axis=(2, 3))

    matched = match(level)
    # Lighting varies the colour inside these, but their outline is exact.
    matched[backed_holes] = np.maximum(matched[backed_holes], _BACKED_MATCH)
    _, around = _measure(level, grid, card_format)
    sides = (around > 0.6 * typical).sum(axis=0)
    # A dark stroke through this position shows on two sides or more. On one side
    # only, it is more likely to be a printed line next to a real hole.
    _, dark_sides = _measure(np.clip((level / typical - 0.5) / 0.3, 0, 1), grid, card_format)
    spill = (dark_sides > 0.25).sum(axis=0) >= 2

    solid = (matched > 0.5) & (sides < 3)
    punches = solid & ~(spill & _speckled(card, grid, hole.shape, solid & ~spill))
    confidence = np.abs(matched - 0.5) * 2
    # Solid print, or print touching a hole.
    doubtful = (matched > 0.5) & spill
    # A solid, hole-shaped mark darker than the background may be a shaded hole.
    dark, dark_around = _measure((np.abs(raw) > 1.25).astype(np.float32), grid, card_format)
    # So may one that is a darker shade of the background's own colour.
    shaded, _ = _measure(_shaded(card, smooth), grid, card_format)
    doubtful |= (matched <= 0.5) & (match(lenient) > 0.5) & (shaded > 0.8)
    doubtful |= ~punches & (dark > 0.8) & ((dark_around > 0.5).sum(axis=0) == 0)
    doubtful |= (odd | shaded_marks) & ~punches
    confidence[doubtful] = np.minimum(confidence[doubtful], _DOUBTFUL)

    visibility = np.clip(contrast[grid] / _FULL_CONTRAST, 0, 1)
    sharpness = np.clip((typical - 0.45) / 0.3, 0, 1)
    if card.hidden is not None:
        hidden = cv2.dilate(card.hidden.astype(np.uint8), np.ones(hole.shape, np.uint8))[grid] > 0
        punches &= ~hidden
        confidence[hidden] = 0
    return punches, (confidence * visibility * sharpness).min(axis=0).astype(np.float64)


def _shaded_holes(card: RectifiedCard, clear: np.ndarray, likely: np.ndarray,
                  marks: np.ndarray, colours: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return which marks are holes that show the background in shadow, and which may be.

    A card shades what lies behind it, more so where a shadow falls on the card, so its
    holes can be darker than the background around it. So can ink, but few printed marks
    have the exact outline of a hole. Against a background paler than the card, any ink
    is darker, so this says nothing.
    """
    brightness = colours.mean(axis=-1)
    dark = brightness < card.ratio.mean()
    if card.ratio.mean() < 1 and (dark & clear).sum() >= _MIN_BACKED:
        # Handwriting and pale print say nothing about marks as dark as the holes.
        limit = brightness[dark & clear].max()
        voting = dark & (brightness <= limit)
        if (voting & likely).sum() > 0.5 * (voting & marks).sum():
            dark &= brightness <= limit + _BLURRED_BRIGHTER
            return dark & likely, dark & marks
    return np.zeros(dark.shape, bool), np.zeros(dark.shape, bool)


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


def _speckled(card: RectifiedCard, grid: tuple[np.ndarray, np.ndarray],
              shape: tuple[int, int], clear_holes: np.ndarray) -> np.ndarray:
    """Return which positions have the uneven texture of ink rather than a hole.

    Medians ignore the edge of a hole that is slightly off centre. Clear holes
    elsewhere on the card show how much of the texture is only image noise.
    """
    level = holeness(card.image, card.surface, card.ratio).astype(np.float32)
    texture = np.median(_patches(np.abs(level - cv2.blur(level, (3, 3))), grid, shape),
                        axis=(2, 3))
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
    return _straightened(maps, level, rows, columns, ys, xs, card_format)


def _straightened(maps, level: np.ndarray, rows: np.ndarray, columns: np.ndarray,
                  ys: np.ndarray, xs: np.ndarray, card_format: CardFormat):
    """Correct drift that changes within a block, as on a card that is not quite flat.

    Fits a smooth drift to the holes themselves, and keeps it only if they line up better.
    """
    def distinct(y, x):
        inside, around = _measure(level, (y, x), card_format, maps)
        return np.maximum(np.clip(inside, 0, 1) - np.clip(around, 0, 1).max(axis=0), 0)

    before = distinct(rows, columns)
    best, best_rows, best_columns = before.copy(), rows.copy(), columns.copy()
    for dy in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
        for dx in range(-_MAX_SHIFT, _MAX_SHIFT + 1):
            score = distinct(rows + dy, columns + dx)
            better = score > best
            best[better] = score[better]
            best_rows[better], best_columns[better] = (rows + dy)[better], (columns + dx)[better]
    holes = best > 0.6
    if holes.sum() < _MIN_TO_STRAIGHTEN:
        return rows, columns
    down, across = np.meshgrid(np.linspace(-1, 1, len(ys)), np.linspace(-1, 1, len(xs)),
                               indexing="ij")
    terms = np.stack([np.ones_like(down), down, across, down * across], axis=-1)
    drift = np.stack([best_rows - ys[:, None], best_columns - xs], axis=-1).astype(float)
    a, b, weight = terms[holes], drift[holes], np.ones(int(holes.sum()))
    # The small penalty stops a few holes from implying a large drift far away.
    penalty = np.diag([0.0, 0.3, 0.3, 0.3])
    for _ in range(5):
        fit = np.linalg.solve(a.T @ (a * weight[:, None]) + penalty, a.T @ (b * weight[:, None]))
        weight = 1 / np.maximum(np.linalg.norm(a @ fit - b, axis=1), 1.0)
    moved = np.clip(np.rint(terms @ fit), -2 * _MAX_SHIFT, 2 * _MAX_SHIFT).astype(int)
    new_rows, new_columns = ys[:, None] + moved[..., 0], xs + moved[..., 1]
    if np.square(distinct(new_rows, new_columns)).sum() <= np.square(before).sum():
        return rows, columns
    return new_rows, new_columns
