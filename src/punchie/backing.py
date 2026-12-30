"""Find holes that show something other than the background around the card."""

import cv2
import numpy as np

from .formats import CardFormat

_SEARCH = range(-6, 7, 2)  # pixels
_MIN_DIFFERENCE = 0.12  # from the card's colour, as a fraction of it
SAME_COLOUR = 0.15


def clear_holes(relative: np.ndarray, ys: np.ndarray, xs: np.ndarray,
                card_format: CardFormat, pixels_per_inch: int):
    """Find marks that fill the exact outline of a hole evenly, whatever their colour.

    Takes the image divided by the card's own colour. Returns, for every hole position,
    whether it clearly has such a mark, whether it is likely to, whether it has a mark of
    any shape, the mark's colour, and its (rows, columns) centre.
    """
    width = round(card_format.hole_width * pixels_per_inch)
    height = round(card_format.hole_height * pixels_per_inch)
    colours, distinct, centres = _nearest_marks(relative, ys, xs, card_format, pixels_per_inch)

    # A window around each mark, wide enough to include the card beside it.
    down = np.arange(-(height // 2) - 5, height // 2 + 6)
    across = np.arange(-(width // 2) - 4, width // 2 + 5)
    rows = np.clip(centres[0][..., None, None] + down[:, None], 0, relative.shape[0] - 1)
    columns = np.clip(centres[1][..., None, None] + across, 0, relative.shape[1] - 1)
    change = relative[rows, columns] - 1
    target = (colours - 1)[:, :, None, None]
    size = np.maximum(np.linalg.norm(target, axis=-1), 1e-3)
    along = (change * target).sum(axis=-1) / size**2
    residue = np.linalg.norm(change - along[..., None] * target, axis=-1) / size
    solid = (along - np.maximum(residue - 0.25, 0) > 0.5)

    inside = solid[:, :, 6:-6, 5:-5].mean(axis=(2, 3))
    sides = np.concatenate([solid[:, :, 7:-7, 0], solid[:, :, 7:-7, -1]], axis=2).mean(axis=2)
    ends = np.concatenate([solid[:, :, 0, 6:-6], solid[:, :, -1, 6:-6]], axis=2).mean(axis=2)
    found = (distinct > 0) & (size[..., 0, 0] > _MIN_DIFFERENCE)
    outside = np.maximum(sides, ends)
    clear = found & (inside > 0.9) & (outside < 0.2)
    likely = found & (inside > 0.8) & (outside < 0.3)
    return clear, likely, found, colours, centres


def _nearest_marks(relative, ys, xs, card_format, pixels_per_inch):
    """Return the most distinct patch near each hole position."""
    width = round(card_format.hole_width * pixels_per_inch * 0.5)
    height = round(card_format.hole_height * pixels_per_inch * 0.6)
    middle = cv2.blur(relative, (width, height))
    # Scoring the whole hole, not just its middle, picks out its exact centre.
    whole = cv2.blur(relative, (round(card_format.hole_width * pixels_per_inch),
                                round(card_format.hole_height * pixels_per_inch)))
    beside = cv2.blur(relative, (1, height))
    beyond = cv2.blur(relative, (width, 3))
    dx = round(card_format.column_pitch * pixels_per_inch / 2)
    dy = round(card_format.hole_height * pixels_per_inch / 2) + 6
    rows, columns = np.meshgrid(ys, xs, indexing="ij")
    best = np.full(rows.shape, -np.inf)
    colours = np.ones((*rows.shape, 3), np.float32)
    best_rows, best_columns = rows.copy(), columns.copy()
    for shift_y in _SEARCH:
        for shift_x in _SEARCH:
            y, x = rows + shift_y, columns + shift_x
            colour = middle[y, x]
            around = np.stack([beside[y, np.maximum(x - dx, 0)],
                               beside[y, np.minimum(x + dx, relative.shape[1] - 1)],
                               beyond[y - dy, x], beyond[y + dy, x]])
            distinct = (np.linalg.norm(whole[y, x] - 1, axis=-1)
                        - 2 * np.linalg.norm(around - 1, axis=-1).max(axis=0))
            better = distinct > best
            best[better] = distinct[better]
            colours[better] = colour[better]
            best_rows[better], best_columns[better] = y[better], x[better]
    return colours, best, (best_rows, best_columns)


def hole_colours(clear: np.ndarray, likely: np.ndarray, marks: np.ndarray,
                 colours: np.ndarray, minimum: int) -> list[np.ndarray]:
    """Return each colour that at least this many clear holes share.

    On a densely printed card, a few digits can look just like holes. But then most
    marks of that colour do not.
    """
    def is_hole_colour(ratio):
        same = marks & (np.linalg.norm(colours - ratio, axis=-1) < SAME_COLOUR)
        return (same & likely).sum() > 0.5 * same.sum()

    return [ratio for ratio in _shared_colours(colours[clear], minimum) if is_hole_colour(ratio)]


def _shared_colours(colours: np.ndarray, minimum: int) -> list[np.ndarray]:
    found = []
    while len(colours) >= minimum:
        near = np.linalg.norm(colours[:, None] - colours[None], axis=-1) < SAME_COLOUR
        group = near[near.sum(axis=1).argmax()]
        if group.sum() < minimum:
            break
        found.append(np.median(colours[group], axis=0).astype(np.float32))
        colours = colours[~group]
    return found
