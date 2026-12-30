"""Draw what Punchie found in each sample, for checking by eye.

Run: pytest tests/test_samples.py --contact-sheet=sheet.png
"""

import cv2
import numpy as np

import punchie
from punchie.formats import IBM80
from punchie.locate import locate_card
from punchie.reader import _load
from punchie.rectify import PIXELS_PER_INCH, rectify

WIDTH, HEIGHT = 1160, 410  # of one tile
PHOTO = 400, 334  # largest size of the photo in a tile
CARD = WIDTH - PHOTO[0] - 30  # width of the flattened card
TOP = 60

# Colours are BGR.
BACKGROUND, WHITE, GREY = (38, 38, 38), (245, 245, 245), (150, 150, 150)
GREEN, RED, BLUE, YELLOW = (70, 200, 60), (50, 50, 255), (255, 130, 30), (0, 215, 255)
LEGEND = [("punch matches", GREEN), ("punch missed", RED), ("extra punch", BLUE),
          ("punch not checked", GREY), ("uncertain column", YELLOW), ("wrong column", RED)]


def draw_tile(path, view, title, result, passed, *, card=None, expected=None,
              unchecked=(), wrong=()):
    """Return a tile. `expected` holds the true punches, or None if they are unknown.

    `view` is the options that say how the card lies in the image.
    `card` is None if the image could not be read. Columns count from 0.
    """
    tile = np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8)
    _write(tile, title, (10, 22), WHITE)
    _write(tile, result, (10, 46), GREEN if passed else RED)
    image = _load(path)
    corners, hidden = None, []
    try:
        corners, hidden = locate_card(image, IBM80)
    except punchie.PunchieError:
        pass
    photo = _photo(image, corners, hidden)
    tile[TOP:TOP + photo.shape[0], 10:10 + photo.shape[1]] = photo
    if card is not None:
        flat = rectify(image, corners, IBM80, hidden=hidden, **view)
        drawn = _punches(flat, card, expected, set(unchecked), set(wrong))
        tile[TOP:TOP + drawn.shape[0], PHOTO[0] + 20:PHOTO[0] + 20 + drawn.shape[1]] = drawn
    return tile


def _photo(image, corners, hidden):
    """Return the photo with the outline of the card that was found."""
    scale = min(PHOTO[0] / image.shape[1], PHOTO[1] / image.shape[0])
    photo = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if hidden:
        shaded = photo.copy()
        for part in hidden:
            cv2.fillConvexPoly(shaded, _pixels(part * scale), RED)
        photo = cv2.addWeighted(photo, 0.6, shaded, 0.4, 0)
    if corners is not None:
        cv2.polylines(photo, [_pixels(corners * scale)], True, GREEN, 2, cv2.LINE_AA)
    return photo


def _punches(flat, card, expected, unchecked, wrong):
    """Return the flattened card with a box around each punch, and a bar over odd columns."""
    zoom = CARD / flat.image.shape[1]
    view = np.clip(flat.image, 0, 255).astype(np.uint8)
    if flat.hidden is not None:
        view[flat.hidden] = view[flat.hidden] // 2
    view = cv2.resize(view, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
    bar = 12
    view = cv2.copyMakeBorder(view, bar, 0, 0, 0, cv2.BORDER_CONSTANT, value=BACKGROUND)
    xs = IBM80.column_centres() * PIXELS_PER_INCH * zoom
    ys = IBM80.row_centres() * PIXELS_PER_INCH * zoom + bar
    half = np.array([IBM80.hole_width, IBM80.hole_height]) * PIXELS_PER_INCH * zoom / 2 + 1.5
    for column, x in enumerate(xs):
        if column in card.uncertain_columns:
            cv2.rectangle(view, _point(x - 3, 0), _point(x + 3, 4), YELLOW, -1)
        if column in wrong:
            cv2.rectangle(view, _point(x - 3, 6), _point(x + 3, 10), RED, -1)
        for row, y in enumerate(ys):
            read = card.punches[row, column]
            if expected is None or column in unchecked:
                colour = GREY if read else None
            else:
                true = expected[row, column]
                colour = {(True, True): GREEN, (False, True): RED,
                          (True, False): BLUE}.get((bool(read), bool(true)))
            if colour:
                cv2.rectangle(view, _point(x - half[0], y - half[1]),
                              _point(x + half[0], y + half[1]), colour, 2)
    return view


def join_tiles(tiles, columns=2):
    """Arrange tiles in rows under a legend."""
    header = np.full((44, WIDTH * columns, 3), BACKGROUND, np.uint8)
    x = 10
    for label, colour in LEGEND:
        solid = -1 if "column" in label else 2
        cv2.rectangle(header, (x, 14), (x + 12, 30), colour, solid)
        _write(header, label, (x + 20, 28), WHITE)
        x += 50 + 10 * len(label)
    tiles = list(tiles)
    while len(tiles) % columns:
        tiles.append(np.full((HEIGHT, WIDTH, 3), BACKGROUND, np.uint8))
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    return np.vstack([header, *rows])


def _write(image, text, position, colour):
    text = "".join(c if " " <= c <= "~" else "?" for c in text)  # the font is ASCII only
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.52, colour, 1, cv2.LINE_AA)


def _pixels(points):
    return np.rint(points).astype(np.int32)


def _point(x, y):
    return round(float(x)), round(float(y))
