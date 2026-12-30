"""Find the four corners of a card in an image."""

import cv2
import numpy as np

from .errors import CardNotFoundError
from .formats import CardFormat
from .geometry import cross, fit_line, intersect, order_corners, side_lengths, sides
from .grid import hidden_parts, holes_fit, locate_by_holes

_WORKING_SIZE = 1600
_MIN_AREA_FRACTION = 0.05
_MIN_FILL = 0.94
_ASPECT_TOLERANCE = 1.4  # allows for foreshortening in angled photos
_MIN_SUPPORT = 0.75


def locate_card(image: np.ndarray, card_format: CardFormat):
    """Return the corners of a card, and a list of polygons that are hidden.

    The first edge is the long edge nearest to the top or left of the image. A cut
    corner is extrapolated to where the uncut corner would be, and so is one that is
    covered or outside the image.
    """
    scale = min(1.0, _WORKING_SIZE / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    best, best_score = None, 0.0
    for mask in _masks(small):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            quad, score = _fit(contour, small.shape[:2], card_format)
            if score > best_score:
                best, best_score = quad, score
    if best is not None:
        best = order_corners(_snap(best, small))
        # Map pixel centres back to the original resolution.
        corners = (best + 0.5) / scale - 0.5
    if best is None or not holes_fit(image, corners, card_format):
        better, hidden = locate_by_holes(image, small, scale, card_format)
        if better is not None:
            return _from_top_or_left(better), hidden
    if best is None:
        raise CardNotFoundError("no card outline found; at least three sides of the card "
                                "must be visible, with some background around them")
    hidden = [(part + 0.5) / scale - 0.5 for part in hidden_parts(small, best, card_format)]
    return _from_top_or_left(corners), hidden


def _from_top_or_left(corners: np.ndarray) -> np.ndarray:
    """Start with the long edge that is nearest to the top or left of the image."""
    corners = order_corners(corners)
    across, down = corners[1] - corners[0]
    return np.roll(corners, 2 if down > across else 0, axis=0).astype(np.float32)


def _masks(image: np.ndarray):
    """Yield binary images in which the card may be a solid region."""
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for channel in cv2.split(lab):
        if np.ptp(channel) < 8:
            continue
        _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        yield mask
        # Local thresholds and edges cope with shadows across the whole image.
        yield cv2.adaptiveThreshold(channel, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 151, 0)
        yield cv2.dilate(cv2.Canny(channel, 20, 60), kernel)


def _fit(contour: np.ndarray, shape: tuple[int, int], card_format: CardFormat):
    """Fit a quadrilateral to a contour and score it; (None, 0) if implausible."""
    image_area = shape[0] * shape[1]
    x, y, w, h = cv2.boundingRect(contour)
    if w * h < _MIN_AREA_FRACTION * image_area:
        return None, 0.0
    if x <= 1 or y <= 1 or x + w >= shape[1] - 1 or y + h >= shape[0] - 1:
        return None, 0.0  # touches the image border
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area < _MIN_AREA_FRACTION * image_area:
        return None, 0.0
    quad = _enclosing_quad(cv2.approxPolyDP(hull, 0.004 * cv2.arcLength(hull, True), True))
    if quad is None:
        return None, 0.0
    quad = _refine(quad, contour.reshape(-1, 2).astype(np.float32))
    if quad is None or not cv2.isContourConvex(quad.astype(np.float32)):
        return None, 0.0
    quad_area = cv2.contourArea(quad.astype(np.float32))
    if quad_area <= 0:
        return None, 0.0
    fill = min(hull_area / quad_area, quad_area / hull_area)
    lengths = side_lengths(quad)
    pair = sorted((lengths[0] + lengths[2], lengths[1] + lengths[3]))
    error = max(pair[1] / pair[0] / card_format.aspect, card_format.aspect * pair[0] / pair[1])
    support = _edge_support(quad, contour.reshape(-1, 2).astype(np.float32))
    if fill < _MIN_FILL or error > _ASPECT_TOLERANCE or support < _MIN_SUPPORT:
        return None, 0.0
    return quad, support * fill / error * np.sqrt(quad_area / image_area)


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
            corner = intersect(a, b - a, d, c - d)
            if corner is None or np.dot(corner - b, b - a) < 0 or np.dot(corner - c, c - d) < 0:
                continue
            added = abs(cross(c - b, corner - b)) / 2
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
    for start, end in sides(quad):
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
        lines.append(fit_line(near))
    corners = [intersect(*lines[i - 1], *lines[i]) for i in range(4)]
    return None if any(corner is None for corner in corners) else np.array(corners)


def _snap(quad: np.ndarray, image: np.ndarray, reach: int = 6) -> np.ndarray:
    """Move each side to the strongest nearby colour change."""
    smooth = cv2.GaussianBlur(image, (0, 0), 1.0).astype(np.float32)
    steps = np.arange(-reach, reach + 1)
    centre = quad.mean(axis=0)
    lines = []
    for start, end in sides(quad):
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
        lines.append(fit_line(base + shift[:, None] * normal))
    corners = [intersect(*lines[i - 1], *lines[i]) for i in range(4)]
    if any(c is None or np.linalg.norm(c - q) > 3 * reach for c, q in zip(corners, quad)):
        return quad
    return np.array(corners)


def _edge_support(quad: np.ndarray, points: np.ndarray) -> float:
    """Return the fraction of the weakest side that has contour points on it."""
    weakest = 1.0
    for start, end in sides(quad):
        length = np.linalg.norm(end - start)
        direction = (end - start) / length
        offset = points - start
        along = offset @ direction / length
        across = np.abs(offset @ np.array([-direction[1], direction[0]]))
        near = along[(across < max(2.0, 0.006 * length)) & (along >= 0) & (along < 1)]
        weakest = min(weakest, len(np.unique((near * 50).astype(int))) / 50)
    return weakest
