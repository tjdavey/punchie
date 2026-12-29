"""Punched card layouts, described as data. All dimensions are in inches."""

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class CardFormat:
    name: str
    width: float
    height: float
    columns: int
    rows: int
    first_column_x: float  # centre of the first column, from the left edge
    column_pitch: float
    first_row_y: float  # centre of the top row, from the top edge
    row_pitch: float
    hole_width: float
    hole_height: float
    hole_shape: Literal["rectangle", "circle"]
    cut_width: float  # extent of the top-left corner cut along the top edge
    cut_height: float  # extent of the cut along the left edge

    @property
    def aspect(self) -> float:
        return self.width / self.height

    def column_centres(self) -> np.ndarray:
        return self.first_column_x + self.column_pitch * np.arange(self.columns)

    def row_centres(self) -> np.ndarray:
        return self.first_row_y + self.row_pitch * np.arange(self.rows)


IBM80 = CardFormat(
    name="ibm80",
    width=7.375,
    height=3.25,
    columns=80,
    rows=12,
    first_column_x=0.251,
    column_pitch=0.087,
    first_row_y=0.25,
    row_pitch=0.25,
    hole_width=0.055,
    hole_height=0.125,
    hole_shape="rectangle",
    cut_width=0.25,
    cut_height=0.433,
)

_FORMATS = {IBM80.name: IBM80}


def get_format(name: str) -> CardFormat:
    try:
        return _FORMATS[name]
    except KeyError:
        known = ", ".join(sorted(_FORMATS))
        raise ValueError(f"unknown card format {name!r}; expected one of: {known}") from None
