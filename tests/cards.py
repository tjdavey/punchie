"""Draw synthetic cards with known contents."""

import cv2
import numpy as np

from punchie.encodings import get_table
from punchie.formats import IBM80

CREAM = (190, 222, 238)  # BGR
DARK = (45, 40, 38)
SCALE = 200  # pixels per inch of the flat drawing


def punch(text: str, encoding: str = "ibm029") -> np.ndarray:
    """Return the (12, 80) punches for some text."""
    values = {character: value for value, character in get_table(encoding).items()}
    grid = np.zeros((12, 80), bool)
    for column, character in enumerate(text.ljust(80)):
        for row in range(12):
            grid[row, column] = values[character] >> (11 - row) & 1
    return grid


def draw(punches, *, card=CREAM, background=DARK, digits=True, cut=True):
    """Return a flat card image and a mask that is 255 where there is card."""
    f = IBM80
    width, height = round(f.width * SCALE), round(f.height * SCALE)
    image = np.full((height, width, 3), card, np.uint8)
    mask = np.full((height, width), 255, np.uint8)
    for row, y in enumerate(f.row_centres() * SCALE):
        for column, x in enumerate(f.column_centres() * SCALE):
            if digits and row >= 2:
                cv2.putText(image, str(row - 2), (round(x) - 4, round(y) + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 110, 100), 1, cv2.LINE_AA)
            if punches[row, column]:
                half_w, half_h = f.hole_width * SCALE / 2, f.hole_height * SCALE / 2
                cv2.rectangle(mask, (round(x - half_w), round(y - half_h)),
                              (round(x + half_w) - 1, round(y + half_h) - 1), 0, -1)
    if cut:
        triangle = [[0, 0], [round(f.cut_width * SCALE), 0], [0, round(f.cut_height * SCALE)]]
        cv2.fillPoly(mask, [np.array(triangle)], 0)
    image[mask == 0] = background
    return image, mask


def place(image, mask, *, size=(1900, 1100), scale=1.0, angle=0.0, tilt=0.0,
          background=DARK, shadow=0.0, blur=0.0, noise=0.0, seed=0):
    """Photograph a flat card: turn, tilt, shade, blur and add noise."""
    height, width = mask.shape
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    centred = (corners - [width / 2, height / 2]) * scale
    radians = np.radians(angle)
    turn = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
    turned = centred @ turn
    depth = 1 + tilt * turned[:, 1:] / (height * scale)
    target = (turned / depth + np.array(size) / 2).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    photo = np.full((size[1], size[0], 3), background, np.float32)
    warped = cv2.warpPerspective(image.astype(np.float32), matrix, size, flags=cv2.INTER_AREA)
    alpha = cv2.warpPerspective(np.full(mask.shape, 1, np.float32), matrix, size)[..., None]
    photo = photo * (1 - alpha) + warped
    if shadow:
        ramp = np.linspace(1, 1 - shadow, size[0], dtype=np.float32)
        photo *= ramp[None, :, None]
    if blur:
        photo = cv2.GaussianBlur(photo, (0, 0), blur)
    if noise:
        photo += np.random.default_rng(seed).normal(0, noise, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8)


def print_logo(image, mask, centre, darkness, *, patchy=0.0, radius=84, seed=0):
    """Print a ring and a bar in ink. Darkness 1 is black; holes stay holes."""
    ink = np.zeros(mask.shape, np.uint8)
    cv2.circle(ink, centre, radius, 1, 13)
    cv2.rectangle(ink, (centre[0] - 55, centre[1] + 20), (centre[0] + 55, centre[1] + 36), 1, -1)
    texture = np.random.default_rng(seed).normal(0, patchy, mask.shape).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (0, 0), 1.0) * 3  # restore strength lost to blurring
    strength = np.clip(darkness + texture, 0, 1)[..., None]
    printed = (image * (1 - strength)).astype(np.uint8)
    where = (ink == 1) & (mask == 255)
    image[where] = printed[where]
