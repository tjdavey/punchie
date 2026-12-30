"""Points, lines and quadrilaterals. Points are (x, y) rows, with y pointing down."""

import cv2
import numpy as np


def cross(a: np.ndarray, b: np.ndarray):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def intersect(p: np.ndarray, u: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray | None:
    """Return where the lines p + s*u and q + t*v cross, or None if they are parallel."""
    denominator = cross(u, v)
    if abs(denominator) < 1e-6 * np.linalg.norm(u) * np.linalg.norm(v):
        return None
    return p + u * (cross(q - p, v) / denominator)


def fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a point on the line nearest to some points, and its direction."""
    u, v, x, y = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x, y], float), np.array([u, v], float)


def sides(quad: np.ndarray):
    """Return the (start, end) of each side."""
    return list(zip(quad, np.roll(quad, -1, axis=0)))


def side_lengths(quad: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)


def order_corners(quad: np.ndarray) -> np.ndarray:
    """Order corners clockwise, starting with the most nearly upright long edge."""
    if np.sum(cross(quad, np.roll(quad, -1, axis=0))) < 0:
        quad = quad[::-1]
    lengths = side_lengths(quad)
    first = 0 if lengths[0] + lengths[2] >= lengths[1] + lengths[3] else 1
    across = (np.roll(quad, -1, axis=0) - quad)[:, 0]
    if across[first] < across[first + 2]:
        first += 2
    return np.roll(quad, -first, axis=0)


def transform_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(source.astype(np.float32), target.astype(np.float32))


def apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    result = points @ transform[:, :2].T + transform[:, 2]
    return result[:, :2] / result[:, 2:]


def flatten(image: np.ndarray, corners: np.ndarray, size: tuple[int, int], margin: int,
            border: int = cv2.BORDER_CONSTANT) -> tuple[np.ndarray, np.ndarray]:
    """Return the card with these corners at a (width, height), and the transform to it.

    `margin` pixels around the card are kept.
    """
    width, height = size
    lengths = side_lengths(corners)
    # Skipping pixels of a large image would alias, so draw it larger and then shrink it.
    finer = int(np.ceil(max(lengths[0], lengths[2]) / (1.5 * width)))
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]]) + margin
    canvas = width + 2 * margin, height + 2 * margin
    card = cv2.warpPerspective(image, transform_between(corners, target * finer - 0.5),
                               (canvas[0] * finer, canvas[1] * finer), borderMode=border)
    if finer > 1:
        card = cv2.resize(card, canvas, interpolation=cv2.INTER_AREA)
    return card, transform_between(corners, target - 0.5)
