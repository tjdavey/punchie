"""Measure the marks at and near every hole position, whether or not they are holes."""

from dataclasses import dataclass

import cv2
import numpy as np

from .formats import CardFormat
from .rectify import PIXELS_PER_INCH

_SEARCH = range(-6, 7, 2)  # pixels
_MIN_DIFFERENCE = 0.12  # from the card's colour, as a fraction of it
_SAME_COLOUR = 0.15
_MIN_ALIKE = 4  # holes needed to accept that they show another colour
_BLURRED_BRIGHTER = 0.1  # how much blur may lighten a hole, as a fraction of the card


def core(card_format: CardFormat) -> tuple[int, int]:
    """Return the (width, height) in pixels of the middle of a hole."""
    return (max(1, round(card_format.hole_width * PIXELS_PER_INCH * 0.6)),
            max(1, round(card_format.hole_height * PIXELS_PER_INCH * 0.6)))


def averages(values: np.ndarray, card_format: CardFormat) -> tuple[np.ndarray, ...]:
    """Average an image over the middle of a hole, and strips along its sides and ends."""
    width, height = core(card_format)
    return (cv2.blur(values, (width, height)), cv2.blur(values, (1, height)),
            cv2.blur(values, (width, 3)))


def measure(averaged: tuple[np.ndarray, ...], grid: tuple[np.ndarray, np.ndarray],
            card_format: CardFormat) -> tuple[np.ndarray, np.ndarray]:
    """Return the averages over each hole position, and just outside its four sides."""
    middle, beside, beyond = averaged
    dx = round(card_format.column_pitch * PIXELS_PER_INCH / 2)
    dy = round(card_format.hole_height * PIXELS_PER_INCH / 2) + 6
    ys, xs = grid
    return middle[grid], np.stack([
        beside[ys, np.maximum(xs - dx, 0)], beside[ys, np.minimum(xs + dx, middle.shape[1] - 1)],
        beyond[ys - dy, xs], beyond[ys + dy, xs]])


def patches(values: np.ndarray, grid: tuple[np.ndarray, np.ndarray], down: np.ndarray,
            across: np.ndarray) -> np.ndarray:
    """Return the pixels at these offsets from every hole position."""
    ys, xs = grid
    return values[np.clip(ys[..., None, None] + down[:, None], 0, values.shape[0] - 1),
                  np.clip(xs[..., None, None] + across, 0, values.shape[1] - 1)]


@dataclass
class Marks:
    """The most distinct mark near each hole position. All arrays are (rows, columns)."""

    clear: np.ndarray  # whether it evenly fills the exact outline of a hole
    likely: np.ndarray  # whether it nearly does
    found: np.ndarray  # whether there is a mark of any shape
    colours: np.ndarray  # relative to the card
    centres: tuple[np.ndarray, np.ndarray]

    def leave_out(self, positions: np.ndarray) -> None:
        for marks in (self.clear, self.likely, self.found):
            marks &= ~positions

    def alike(self, colour: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.colours - colour, axis=-1) < _SAME_COLOUR

    def _mostly_holes(self, group: np.ndarray) -> bool:
        """On a densely printed card, a few digits look just like holes, but most do not."""
        return (group & self.likely).sum() > 0.5 * (group & self.found).sum()

    def shared_colours(self) -> list[np.ndarray]:
        """Return each colour that several clear holes share."""
        shared, colours = [], self.colours[self.clear]
        while len(colours) >= _MIN_ALIKE:
            near = np.linalg.norm(colours[:, None] - colours[None], axis=-1) < _SAME_COLOUR
            group = near[near.sum(axis=1).argmax()]
            if group.sum() < _MIN_ALIKE:
                break
            shared.append(np.median(colours[group], axis=0).astype(np.float32))
            colours = colours[~group]
        return [colour for colour in shared if self._mostly_holes(self.alike(colour))]

    def shaded(self, background: np.ndarray) -> np.ndarray:
        """Return which marks are as dark as holes that show the background in shadow.

        A card shades what lies behind it, more so where a shadow falls on the card, so
        its holes can be darker than the background around it. So can ink, but few printed
        marks have the exact outline of a hole. Against a background paler than the card,
        any ink is darker, so this says nothing.
        """
        brightness = self.colours.mean(axis=-1)
        dark = brightness < background.mean()
        if background.mean() < 1 and (dark & self.clear).sum() >= _MIN_ALIKE:
            # Handwriting and pale print say nothing about marks as dark as the holes.
            limit = brightness[dark & self.clear].max()
            if self._mostly_holes(dark & (brightness <= limit)):
                return dark & self.found & (brightness <= limit + _BLURRED_BRIGHTER)
        return np.zeros(dark.shape, bool)


def find_marks(relative: np.ndarray, ys: np.ndarray, xs: np.ndarray,
               card_format: CardFormat) -> Marks:
    """Find marks of any colour in an image divided by the card's own colour."""
    width = round(card_format.hole_width * PIXELS_PER_INCH)
    height = round(card_format.hole_height * PIXELS_PER_INCH)
    averaged = averages(relative, card_format)
    # Scoring the whole hole, not just its middle, picks out its exact centre.
    whole = cv2.blur(relative, (width, height))
    rows, columns = np.meshgrid(ys, xs, indexing="ij")
    best = np.full(rows.shape, -np.inf)
    colours = np.ones((*rows.shape, 3), np.float32)
    centres = rows.copy(), columns.copy()
    for shift_y in _SEARCH:
        for shift_x in _SEARCH:
            grid = rows + shift_y, columns + shift_x
            colour, around = measure(averaged, grid, card_format)
            distinct = (np.linalg.norm(whole[grid] - 1, axis=-1)
                        - 2 * np.linalg.norm(around - 1, axis=-1).max(axis=0))
            better = distinct > best
            for kept, new in zip((best, colours, *centres), (distinct, colour, *grid)):
                kept[better] = new[better]

    # A window around each mark, wide enough to include the card beside it.
    window = patches(relative, centres, np.arange(-(height // 2) - 5, height // 2 + 6),
                     np.arange(-(width // 2) - 4, width // 2 + 5))
    change, target = window - 1, (colours - 1)[:, :, None, None]
    size = np.maximum(np.linalg.norm(target, axis=-1), 1e-3)
    along = (change * target).sum(axis=-1) / size**2
    residue = np.linalg.norm(change - along[..., None] * target, axis=-1) / size
    solid = along - np.maximum(residue - 0.25, 0) > 0.5
    inside = solid[:, :, 6:-6, 5:-5].mean(axis=(2, 3))
    beside = solid[:, :, 7:-7, [0, -1]].mean(axis=(2, 3))
    beyond = solid[:, :, [0, -1], 6:-6].mean(axis=(2, 3))
    outside = np.maximum(beside, beyond)
    found = (best > 0) & (size[..., 0, 0] > _MIN_DIFFERENCE)
    return Marks(found & (inside > 0.9) & (outside < 0.2),
                 found & (inside > 0.8) & (outside < 0.3), found, colours, centres)
