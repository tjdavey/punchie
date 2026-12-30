"""Read a punched card from an image."""

import os
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .encodings import BINARY, decode, detect, get_table
from .errors import ImageLoadError
from .formats import get_format
from .locate import locate_card
from .rectify import ORIENTATIONS, Orientation, rectify
from .sample import UNCERTAIN_BELOW, covered_columns, sample


@dataclass(frozen=True, eq=False)
class Card:
    """The contents of one card. Column indexes start at 0."""

    punches: np.ndarray  # (rows, columns) bool, read-only
    confidence: np.ndarray  # (columns,) float, read-only
    encoding: str  # "binary" if the card does not hold text
    aperture_columns: tuple[int, ...] = ()  # covered by an aperture card's microfilm
    possible_encodings: tuple[str, ...] = ()  # others that fit, but give different text
    orientation: Orientation = Orientation.NORMAL  # how it lay in the image, as in EXIF

    @property
    def text(self) -> str | None:
        """The decoded text, or None for a binary card."""
        return self.decode()

    @property
    def uncertain_columns(self) -> tuple[int, ...]:
        """Columns that may be wrong, leaving out those covered by microfilm."""
        return tuple(int(i) for i in np.flatnonzero(self.confidence < UNCERTAIN_BELOW)
                     if i not in self.aperture_columns)

    def decode(self, encoding: str | None = None) -> str | None:
        encoding = encoding or self.encoding
        return None if encoding == BINARY else decode(self.punches, encoding)


def read(source: str | os.PathLike | np.ndarray, *, card_format: str = "ibm80",
         encoding: str = "auto", orientation: str = "auto", reversed: bool = False) -> Card:
    """Read one card from a path, or from a greyscale or BGR uint8 array.

    By default, the encoding is the likeliest for the symbols on the card, or "binary"
    if they make no sense as text. The corner cut shows which way up the card is, unless
    `orientation` does: "normal" if its top is at the top or left of the image, or
    "rotated" if at the bottom or right. With neither, it is taken to be "normal". The
    image is taken to show the front, or the back if `reversed`.
    """
    layout = get_format(card_format)
    if encoding not in ("auto", BINARY):
        get_table(encoding)  # check the name before doing any work
    if orientation not in ORIENTATIONS:
        raise ValueError(f"unknown orientation {orientation!r}; "
                         f"expected one of: {', '.join(ORIENTATIONS)}")
    image = _load(source)
    corners, hidden = locate_card(image, layout)
    rectified = rectify(image, corners, layout, orientation, hidden, reversed)
    punches, confidence = sample(rectified, layout)
    punches.setflags(write=False)
    confidence.setflags(write=False)
    card = Card(punches, confidence, encoding, covered_columns(rectified, layout),
                orientation=rectified.orientation)
    if encoding == "auto":
        likeliest, *others = detect(punches, card.uncertain_columns)
        card = replace(card, encoding=likeliest, possible_encodings=tuple(others))
    return card


def _load(source: str | os.PathLike | np.ndarray) -> np.ndarray:
    if isinstance(source, np.ndarray):
        if source.dtype != np.uint8 or source.size == 0:
            raise ValueError("image array must be non-empty and have dtype uint8")
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        if source.ndim == 3 and source.shape[2] == 3:
            return source
        raise ValueError(f"image array must be greyscale or BGR, not shape {source.shape}")
    try:
        data = np.frombuffer(Path(source).read_bytes(), np.uint8)
    except OSError as error:
        raise ImageLoadError(f"cannot read {source}: {error.strerror}") from error
    if data.size and data[0] != 0xFF:  # a JPEG has no transparency
        layers = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if layers is not None and layers.ndim == 3 and layers.shape[2] == 4:
            return _on_black(layers)
    # IMREAD_COLOR also applies EXIF rotation.
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ImageLoadError(f"cannot decode {source} as an image")
    return image


def _on_black(layers: np.ndarray) -> np.ndarray:
    """Replace transparent areas, whose hidden colours mean nothing, with black.

    The border lets the outline be found on a card cut out to its very edges.
    """
    full = np.iinfo(layers.dtype).max
    if layers.dtype != np.uint8:
        layers = np.rint(layers * (255 / full)).astype(np.uint8)
    image, partly = layers[..., :3].copy(), layers[..., 3] < 255
    if not partly.any():
        return image
    image[partly] = np.rint(image[partly] * (layers[..., 3:][partly] / 255))
    border = max(10, round(0.02 * max(image.shape[:2])))
    return cv2.copyMakeBorder(image, *[border] * 4, cv2.BORDER_CONSTANT, value=(0, 0, 0))
