"""Find the four corners of a card in an image."""

import cv2
import numpy as np

from .errors import CardNotFoundError
from .formats import CardFormat
from .grid import hidden_parts, holes_fit, locate_by_holes

_WORKING_SIZE = 1600
_MIN_AREA_FRACTION = 0.05
_MIN_FILL = 0.94
_ASPECT_TOLERANCE = 1.4  # allows for foreshortening in angled photos
_MIN_SUPPORT = 0.75
# Outlines this poor are used only if holes are found where they should be.
_DOUBTFUL_ASPECT_TOLERANCE = 1.7
_DOUBTFUL_SUPPORT = 0.4


def locate(image: np.ndarray, card_format: CardFormat) -> np.ndarray:
    """Return corners as a (4, 2) float32 array, clockwise in the image.

    See locate_card.
    """
    return locate_card(image, card_format)[0]


def locate_card(image: np.ndarray, card_format: CardFormat):
    """Return the corners of a card, and a list of polygons that are hidden.

    The first edge is a long edge, and is the top edge if the card is turned by
    no more than 45 degrees. A cut corner is extrapolated to where the uncut
    corner would be, and so is one that is covered or outside the image.
    """
    scale = min(1.0, _WORKING_SIZE / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    best, best_score = None, 0.0
    doubtful = []
    for mask in _masks(small):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            quad, score, sound = _fit(contour, small.shape[:2], card_format)
            if quad is not None and not sound:
                doubtful.append((score, quad))
            elif quad is not None and score > best_score:
                best, best_score = quad, score
    if best is None:
        corners, hidden = locate_by_holes(image, small, scale, _distinct(doubtful), card_format)
        if corners is not None:
            return _order(corners).astype(np.float32), hidden
        raise CardNotFoundError("no card outline found; at least three sides of the card "
                                "must be visible, with some background around them")
    best = _snap(best, small)
    # Map pixel centres back to the original resolution.
    corners = (_order(best) + 0.5) / scale - 0.5
    if not holes_fit(image, corners, card_format):
        outlines = [_order(best), *_distinct(doubtful)]
        better, hidden = locate_by_holes(image, small, scale, outlines, card_format)
        if better is not None:
            return _order(better).astype(np.float32), hidden
    hidden = [(part + 0.5) / scale - 0.5 for part in hidden_parts(small, best, card_format)]
    return corners.astype(np.float32), hidden


def _distinct(scored: list, count: int = 4) -> list[np.ndarray]:
    """Return the best-scoring quadrilaterals that differ from one another."""
    chosen = []
    for _, quad in sorted(scored, key=lambda item: -item[0]):
        quad = _order(quad)
        if all(np.abs(quad - other).max() > 8 for other in chosen):
            chosen.append(quad)
    return chosen[:count]


def _masks(image: np.ndarray):
    """Yield binary images in which the card may be a solid region."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for channel in cv2.split(lab):
        if np.ptp(channel) < 8:
            continue
        _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        yield mask
        yield cv2.bitwise_not(mask)
        # Local thresholds and edges cope with shadows across the whole image.
        local = cv2.adaptiveThreshold(channel, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 151, 0)
        yield local
        yield cv2.bitwise_not(local)
        for low, high in ((20, 60), (50, 150)):
            yield cv2.dilate(cv2.Canny(channel, low, high), kernel)
    yield from _colour_masks(lab)


def _colour_masks(lab: np.ndarray, count: int = 6):
    """Group pixels by colour, to separate a card from another that it touches."""
    lab = lab.astype(np.float32)
    lab[..., 0] *= 0.5  # shading matters less than hue
    pixels = lab[::8, ::8].reshape(-1, 3)
    # Start from colours far apart, not random ones, so results are repeatable.
    centres = [np.median(pixels, axis=0)]
    while len(centres) < count:
        gap = np.min([np.linalg.norm(pixels - c, axis=1) for c in centres], axis=0)
        centres.append(pixels[np.argsort(gap)[int(0.98 * len(gap))]])
    centres = np.array(centres)
    for _ in range(12):
        nearest = np.linalg.norm(pixels[:, None] - centres, axis=-1).argmin(axis=1)
        centres = np.array([pixels[nearest == i].mean(axis=0) if (nearest == i).any()
                            else centres[i] for i in range(count)])
    distance = np.stack([np.square(lab - c).sum(axis=-1) for c in centres])
    labels = distance.argmin(axis=0)
    for i in range(count):
        mask = (labels == i).astype(np.uint8) * 255
        yield cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def _fit(contour: np.ndarray, shape: tuple[int, int], card_format: CardFormat):
    """Fit a quadrilateral to a contour and score it; (None, 0, False) if implausible.

    The last value says whether the outline is good enough to use by itself.
    """
    image_area = shape[0] * shape[1]
    x, y, w, h = cv2.boundingRect(contour)
    if w * h < _MIN_AREA_FRACTION * image_area:
        return None, 0.0, False
    if x <= 1 or y <= 1 or x + w >= shape[1] - 1 or y + h >= shape[0] - 1:
        return None, 0.0, False  # touches the image border
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area < _MIN_AREA_FRACTION * image_area:
        return None, 0.0, False
    quad = _enclosing_quad(cv2.approxPolyDP(hull, 0.004 * cv2.arcLength(hull, True), True))
    if quad is None:
        return None, 0.0, False
    quad = _refine(quad, contour.reshape(-1, 2).astype(np.float32))
    if quad is None or not cv2.isContourConvex(quad.astype(np.float32)):
        return None, 0.0, False
    quad_area = cv2.contourArea(quad.astype(np.float32))
    if quad_area <= 0:
        return None, 0.0, False
    fill = min(hull_area / quad_area, quad_area / hull_area)
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    pair = sorted((sides[0] + sides[2], sides[1] + sides[3]))
    error = max(pair[1] / pair[0] / card_format.aspect, card_format.aspect * pair[0] / pair[1])
    if fill < _MIN_FILL or error > _DOUBTFUL_ASPECT_TOLERANCE:
        return None, 0.0, False
    support = _edge_support(quad, contour.reshape(-1, 2).astype(np.float32))
    if support < _DOUBTFUL_SUPPORT:
        return None, 0.0, False
    sound = error <= _ASPECT_TOLERANCE and support >= _MIN_SUPPORT
    return quad, support * fill / error * np.sqrt(quad_area / image_area), sound


def _enclosing_quad(polygon: np.ndarray) -> np.ndarray | None:
    """Drop edges until four remain, each time adding the least area."""
    points = [p for p in polygon.reshape(-1, 2).astype(np.float64)]
    if not 4 <= len(points) <= 12:
        return None
    while len(points) > 4:
        best = None
        for i in range(len(points)):
            a, b = points[i - 1], points[i]
            c, d = points[(i + 1) % len(points)], points[(i + 2) % len(points)]
            corner = _intersect(a, b - a, d, c - d)
            if corner is None or np.dot(corner - b, b - a) < 0 or np.dot(corner - c, c - d) < 0:
                continue
            added = abs(_cross(c - b, corner - b)) / 2
            if best is None or added < best[0]:
                best = (added, i, corner)
        if best is None:
            return None
        _, i, corner = best
        points[i] = corner
        del points[(i + 1) % len(points)]
    return np.array(points)


def _refine(quad: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    """Refit each side to nearby contour points, avoiding the corners."""
    lines = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        length = np.linalg.norm(end - start)
        if length < 10:
            return None
        direction = (end - start) / length
        offset = points - start
        along = offset @ direction
        across = np.abs(offset @ np.array([-direction[1], direction[0]]))
        near = points[(along > 0.17 * length) & (along < 0.83 * length)
                      & (across < max(3.0, 0.01 * length))]
        if len(near) < 10:
            return None
        vx, vy, px, py = cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([px, py], float), np.array([vx, vy], float)))
    corners = []
    for i in range(4):
        corner = _intersect(*lines[i - 1], *lines[i])
        if corner is None:
            return None
        corners.append(corner)
    return np.array(corners)


def _snap(quad: np.ndarray, image: np.ndarray, reach: int = 6) -> np.ndarray:
    """Move each side to the strongest nearby colour change."""
    smooth = cv2.GaussianBlur(image, (0, 0), 1.0).astype(np.float32)
    steps = np.arange(-reach, reach + 1)
    centre = quad.mean(axis=0)
    lines = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        direction = (end - start) / np.linalg.norm(end - start)
        normal = np.array([-direction[1], direction[0]])
        if np.dot(start - centre, normal) < 0:
            normal = -normal
        base = start + np.linspace(0.17, 0.83, 120)[:, None] * (end - start)
        grid = (base[:, None] + steps[None, :, None] * normal).astype(np.float32)
        profile = cv2.remap(smooth, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        change = np.linalg.norm(profile[:, 2:] - profile[:, :-2], axis=-1)
        weight = np.where(change >= 0.5 * change.max(axis=1, keepdims=True), change, 0)
        weight += 1e-6
        shift = weight @ steps[1:-1] / weight.sum(axis=1)
        points = (base + shift[:, None] * normal).astype(np.float32)
        vx, vy, px, py = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([px, py], float), np.array([vx, vy], float)))
    corners = [_intersect(*lines[i - 1], *lines[i]) for i in range(4)]
    if any(c is None or np.linalg.norm(c - q) > 3 * reach for c, q in zip(corners, quad)):
        return quad
    return np.array(corners)


def _edge_support(quad: np.ndarray, points: np.ndarray) -> float:
    """Return the fraction of the weakest side that has contour points on it."""
    weakest = 1.0
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        length = np.linalg.norm(end - start)
        direction = (end - start) / length
        offset = points - start
        along = offset @ direction / length
        across = np.abs(offset @ np.array([-direction[1], direction[0]]))
        near = along[(across < max(2.0, 0.006 * length)) & (along >= 0) & (along < 1)]
        weakest = min(weakest, len(np.unique((near * 50).astype(int))) / 50)
    return weakest


def _order(quad: np.ndarray) -> np.ndarray:
    """Order corners clockwise, starting with the most nearly upright long edge."""
    following = np.roll(quad, -1, axis=0)
    if np.sum(_cross(quad, following)) < 0:  # y points down, so positive is clockwise
        quad = quad[::-1]
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    first = 0 if lengths[0] + lengths[2] >= lengths[1] + lengths[3] else 1
    if edges[first][0] < edges[first + 2][0]:
        first += 2
    return np.roll(quad, -first, axis=0)


def _cross(a: np.ndarray, b: np.ndarray):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _intersect(p: np.ndarray, u: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray | None:
    """Intersect the lines p + s*u and q + t*v."""
    denominator = _cross(u, v)
    if abs(denominator) < 1e-6 * np.linalg.norm(u) * np.linalg.norm(v):
        return None
    return p + u * (_cross(q - p, v) / denominator)
