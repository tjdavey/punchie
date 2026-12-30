"""Find a card by its holes, when its outline alone is not enough.

A card that overlaps another, is steeply tilted, or has corners covered or out of
the picture may have no clean outline.
Its holes still lie on a regular grid, and its straight edges say which column
of that grid comes first.
"""

import itertools

import cv2
import numpy as np

from .errors import CardNotFoundError
from .formats import CardFormat
from .geometry import (apply, cross, flatten, intersect, order_corners, side_lengths, sides,
                       transform_between)

_PPI = 200
_MARGIN = 40  # pixels kept around a flattened card
_MIN_EDGE = 45  # shortest straight edge that counts, in pixels of the small image
_MAX_EDGES = 26
_MAX_SKEW = 1.7  # how far foreshortening may change the proportions
_MAX_LEAN = 0.64  # sine of the angle between opposite sides, which perspective adds
_MIN_HOLES = 12
_MIN_ON_GRID = 0.9
_TOLERANCE = 2.5  # pixels between a hole and its place on the grid
_MIN_SIDE = 0.5  # how much of a side must show for it to count as seen
_OUTSIDE = 0.1  # how far past the picture a corner may be, as a fraction of its size
_MAX_MISSING = 0.75  # how much of a side a covered corner may take away
_MIN_CUT = 0.6  # how much of the line that cuts off a corner must be seen
_END_GONE = 0.35  # an end with less of it to be seen than this may be hidden entirely
_MIN_FITTING = 0.75  # an outline with fewer of its holes on the grid is wrong
_LENGTHS = (0.8, 0.9, 1.0, 1.12, 1.25)  # guesses, if an end is hidden
_FAINT_END = 0.55  # how much of an end must show against a card of the same colour
_SAMPLES = 80  # points tested along each side
_LOOK_BACK = 30  # how many of them a shadow may blur


def locate_by_holes(image: np.ndarray, small: np.ndarray, scale: float,
                    card_format: CardFormat):
    """Return (corners in `image`, in no particular order; list of hidden polygons).

    The polygons are the parts of the card that are covered or out of the picture.
    Returns (None, []) if there is no card. Raises CardNotFoundError if there is one
    but too little of its edges shows to tell which column is which.

    `small` is `image` resized by `scale`.
    """
    edges = _Edges(small)
    lines = edges.lines()
    any_fit = False
    for find_quads, open_end in ((_quads, False), (_open_quads, True)):
        corners, hidden, fitted = _search(image, scale, find_quads(lines, edges, card_format),
                                          edges, _Grid(card_format, open_end))
        if corners is not None:
            return corners, hidden
        any_fit |= fitted
    if any_fit:
        raise CardNotFoundError("a card was found, but its columns cannot be numbered; "
                                "the end nearest its punches must be visible")
    return None, []


def _search(image, scale, quads, edges, grid):
    """Return the card whose holes and edges best fit one of the quadrilaterals.

    The last value says whether any had holes on a grid, even if its edges did not fit.
    """
    fits = []
    for quad in quads:
        fit = grid.fit(image, (order_corners(quad) + 0.5) / scale - 0.5)
        if fit is not None:
            fits.append(fit)
    fits.sort(key=lambda fit: -fit[0])
    best, best_score = (None, []), 0.0
    for _, holes, to_image in fits[:4]:
        corners, hidden, score = grid.anchor(holes, to_image, edges, scale)
        if score > best_score:
            best, best_score = (corners, hidden), score
    return *best, bool(fits)


def hidden_parts(small: np.ndarray, quad: np.ndarray, card_format: CardFormat):
    """Return the polygons covered at the corners or ends of a card's outline."""
    return _Edges(small).seen_sides(quad, card_format)[1]


def holes_fit(image: np.ndarray, corners: np.ndarray, card_format: CardFormat) -> bool:
    """Return whether holes are where an outline says; True if there are too few to tell.

    If another card covers the end of this one, or touches it, the outline may look
    sound and yet be too short or too long. An outline that is a little to one side
    is fine: it moves all the holes alike.
    """
    grid = _Grid(card_format)
    holes = grid.find_holes(image, corners)
    if len(holes) < _MIN_HOLES:
        return True
    turn = 2 * np.pi * (holes - grid.first) / grid.pitch  # 0 on the grid
    offset = np.angle(np.exp(1j * turn).mean(axis=0))
    error = np.abs(np.angle(np.exp(1j * (turn - offset)))) / (2 * np.pi) * grid.pitch
    return bool((error.max(axis=1) < 1.6 * _TOLERANCE).mean() >= _MIN_FITTING)


class _Grid:
    """The holes of a card format, in pixels on a flattened card."""

    def __init__(self, card_format: CardFormat, open_end: bool = False):
        self.card_format = card_format
        self.size = np.array([card_format.width, card_format.height]) * _PPI
        self.first = np.array([card_format.first_column_x, card_format.first_row_y]) * _PPI
        self.pitch = np.array([card_format.column_pitch, card_format.row_pitch]) * _PPI
        self.hole = np.array([card_format.hole_width, card_format.hole_height]) * _PPI
        self.last = np.array([card_format.columns, card_format.rows]) - 1
        self.corners = self.size * [[0, 0], [1, 0], [1, 1], [0, 1]]
        near, far = (12, 100) if open_end else (42, 42)
        ends, lean, taper = (np.arange(-reach, reach + 1, 4.0) for reach in (far, 12, 8))
        distortions = np.stack(
            np.meshgrid(ends, ends, lean, taper, indexing="ij"), axis=-1).reshape(-1, 4)
        # Only the end that is hidden can be far from where it was thought to be.
        self.distortions = distortions[np.abs(distortions[:, :2]).min(axis=1) <= near]

    def fit(self, image: np.ndarray, corners: np.ndarray):
        """Return (score, holes in the image, transform from card to image)."""
        to_image = transform_between(self.corners, corners)
        holes = self.find_holes(image, corners)
        if len(holes) < _MIN_HOLES:
            return None
        best = None
        for start in (np.zeros(4), *self._starts(holes)):
            fitted = self._settle(holes, start)
            count = self._on_grid(holes, fitted).sum()
            if best is None or count > best[0]:
                best = count, fitted
        count, fitted = best
        if count < max(_MIN_HOLES, _MIN_ON_GRID * len(holes)):
            return None
        return count * count / len(holes), apply(to_image, holes), to_image @ fitted

    def find_holes(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """Return centres of hole-sized marks, on the card flattened from `corners`."""
        width, height = np.rint(self.size).astype(int)
        card, _ = flatten(image, corners, (width, height), _MARGIN, cv2.BORDER_REPLICATE)
        coarse = cv2.resize(card, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        surface = cv2.resize(cv2.medianBlur(coarse, 31), card.shape[1::-1]).astype(np.float32)
        change = np.linalg.norm(cv2.blur(card, (3, 3)) / np.maximum(surface, 1) - 1, axis=2)
        found = np.empty((0, 2))
        for threshold in (0.35, 0.55):
            mask = (change > threshold).astype(np.uint8)
            _, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=4)
            size, area = stats[:, 2:4], stats[:, 4]
            good = ((size > 0.62 * self.hole) & (size < 1.55 * self.hole)).all(axis=1)
            good &= area > 0.75 * size.prod(axis=1)
            for centre in centres[good] + 0.5 - _MARGIN:
                if not (np.abs(found - centre).max(axis=1) <= 5).any():
                    found = np.vstack([found, centre])
        return found

    def _starts(self, holes: np.ndarray, count: int = 4) -> list[np.ndarray]:
        """Return the simple distortions that best line holes up with columns."""
        u, v = (holes / self.size).T
        left, right, lean, taper = self.distortions.T[..., None]
        v = 2 * v - 1
        moved = holes[:, 0] - (left * (1 - u) + right * u + lean * v + taper * v * (2 * u - 1))
        column = (moved - self.first[0]) / self.pitch[0]
        nearest = np.rint(column)
        error = (column - nearest) * self.pitch[0]
        fits = np.where((nearest < 0) | (nearest > self.last[0]), 0, np.exp(-(error / 3) ** 2))
        # Prefer the smaller of two distortions that fit about as well.
        score = fits.mean(axis=1) - 0.0004 * np.abs(self.distortions).sum(axis=1)
        chosen = []
        for i in np.argsort(-score, kind="stable"):
            start = self.distortions[i]
            if all(np.abs(start - other).max() > 7 for other in chosen):
                chosen.append(start)
                if len(chosen) == count:
                    break
        return chosen

    def _settle(self, holes: np.ndarray, start: np.ndarray) -> np.ndarray:
        """Refine a distortion into a full perspective transform."""
        left, right, lean, taper = start
        u, v = (self.corners / self.size).T
        v = 2 * v - 1
        moved = self.corners.copy()
        moved[:, 0] += left * (1 - u) + right * u + lean * v + taper * v * (2 * u - 1)
        fitted = transform_between(self.corners, moved)
        for step in range(20):
            ideal = self.nearest(holes, fitted)
            error = np.linalg.norm((apply(fitted, ideal) - holes) / [1, 1.5], axis=1)
            weight = _trust(error, max(1.5, 5 - 0.4 * step))
            drift = np.linalg.norm(apply(fitted, self.corners) - self.corners, axis=1)
            fitted = _fit_transform(np.vstack([ideal, self.corners]),
                                    np.vstack([holes, self.corners]),
                                    np.concatenate([weight, 0.2 / (1 + (drift / 10) ** 2)]))
        return fitted

    def nearest(self, holes: np.ndarray, fitted: np.ndarray) -> np.ndarray:
        """Return the ideal position of the hole nearest to each one found."""
        index = np.rint((apply(np.linalg.inv(fitted), holes) - self.first) / self.pitch)
        return self.first + np.clip(index, 0, self.last) * self.pitch

    def _on_grid(self, holes: np.ndarray, fitted: np.ndarray) -> np.ndarray:
        ideal = self.nearest(holes, fitted)
        return np.linalg.norm(apply(fitted, ideal) - holes, axis=1) < _TOLERANCE

    def anchor(self, holes: np.ndarray, to_image: np.ndarray, edges: "_Edges", scale: float):
        """Use the card's edges to decide which column and row come first."""
        flat = apply(np.linalg.inv(to_image), holes)
        index = np.rint((flat - self.first) / self.pitch)
        ideal = self.first + index * self.pitch
        good = np.linalg.norm(flat - ideal, axis=1) < 1.6 * _TOLERANCE
        ideal, index, seen = ideal[good], index[good], holes[good]
        best, best_hidden, best_score = None, [], 0.0
        for shift in itertools.product(range(-4, 5), (-1, 0, 1)):
            moved = index - shift
            if ((moved < 0) | (moved > self.last)).any():
                continue
            transform = to_image @ np.array([[1, 0, shift[0] * self.pitch[0]],
                                             [0, 1, shift[1] * self.pitch[1]], [0, 0, 1.0]])
            transform = self._to_edges(ideal - shift * self.pitch, seen, transform,
                                       edges, scale)
            error = np.linalg.norm(
                apply(np.linalg.inv(transform), seen) - (ideal - shift * self.pitch), axis=1)
            corners = apply(transform, self.corners)
            support, hidden = edges.seen_sides((corners + 0.5) * scale - 0.5, self.card_format)
            # The grid is only a guess far from any hole, so judge by the nearer end.
            right, left = self.last[0] - moved[:, 0].max(), moved[:, 0].min()
            nearer = 1 if right < left else 3
            weight = np.array([1, 1 / (1 + right / 5), 1, 1 / (1 + left / 5)])
            score = (error < 1.2 * _TOLERANCE).mean() + weight @ support / weight.sum()
            seen_well = support > _MIN_SIDE
            if seen_well.sum() >= 3 and seen_well[nearer] and score > best_score:
                best, best_score = corners, score
                best_hidden = [(part + 0.5) / scale - 0.5 for part in hidden]
        return best, best_hidden, best_score

    def _to_edges(self, ideal: np.ndarray, holes: np.ndarray, transform: np.ndarray,
                  edges: "_Edges", scale: float) -> np.ndarray:
        """Refit to the holes and, where a side of the card shows, to that side."""
        along = np.linspace(0.06, 0.94, 40)[:, None]
        for reach in (40, 8):
            sources, targets = [ideal], [holes]
            offsets = np.arange(-reach, reach + 1, 2.0)
            near, far = (f.reshape(-1, 1) for f in np.meshgrid(offsets, offsets, indexing="ij"))
            near, far = near[abs(near - far) <= 24], far[abs(near - far) <= 24]
            offset = near + along * (far - near)  # one column for each way a side may lie
            for a, b in sides(self.corners):
                outward = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
                line = a + along * (b - a)
                points = apply(transform, (line[:, None] + offset[..., None] * outward)
                                .reshape(-1, 2))
                seen = edges.closeness((points + 0.5) * scale - 0.5)
                seen = seen.reshape(offset.shape).mean(axis=0) - 0.002 * (abs(near) + abs(far))
                best = seen.argmax()
                if seen[best] > _MIN_SIDE:
                    sources.append(line[::4])
                    targets.append(points.reshape(*offset.shape, 2)[::4, best])
            if len(sources) == 1:
                return transform  # holes alone may all be in one row, which fixes nothing
            weight = np.concatenate([np.ones(len(ideal))]
                                    + [np.full(len(s), len(ideal) / 40) for s in sources[1:]])
            sources, targets = np.vstack(sources), np.vstack(targets)
            for _ in range(5):
                error = np.linalg.norm(apply(np.linalg.inv(transform), targets) - sources, axis=1)
                transform = _fit_transform(sources, targets, weight * _trust(error, 4))
        return transform


class _Edges:
    """The straight edges in an image."""

    def __init__(self, image: np.ndarray):
        smooth = cv2.GaussianBlur(image, (5, 5), 0)
        self.smooth = smooth.astype(np.float32)
        self.segments = _segments(smooth)
        canvas = np.full(image.shape[:2], 255, np.uint8)
        for a, b in self.segments:
            cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), 0, 1)
        self.distance = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)

    def closeness(self, points: np.ndarray, reach: float = 2.5) -> np.ndarray:
        """Return 1 for each point on an edge, falling to 0 a few pixels away."""
        height, width = self.distance.shape
        x, y = np.rint(np.clip(points, -1, max(height, width))).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
        near = np.zeros(len(points))
        near[inside] = np.exp(-(self.distance[y[inside], x[inside]] / reach) ** 2)
        return near

    def profiles(self, quad: np.ndarray) -> np.ndarray:
        """Return how close to an edge each point along each side is."""
        along = np.linspace(0.06, 0.94, _SAMPLES)[:, None]
        return np.array([self.closeness(a + along * (b - a)) for a, b in sides(quad)])

    def _colours(self, points: np.ndarray) -> np.ndarray:
        return cv2.remap(self.smooth, points.astype(np.float32), None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def _faintly_shown(self, start: np.ndarray, end: np.ndarray) -> float:
        """Return how much of a line has a slight change of colour across it.

        This finds the end of a card that lies on another of the same colour. Averaging
        along each part of the line leaves out print and noise.
        """
        along = (end - start) / np.linalg.norm(end - start)
        line = start + np.linspace(0.08, 0.92, 240)[:, None, None] * (end - start)
        across = np.arange(-9, 10)[:, None] * [-along[1], along[0]]
        parts = np.median(self._colours(line + across).reshape(12, 20, 19, 3), axis=1)
        change = np.linalg.norm(parts[:, 2:] - parts[:, :-2], axis=2)
        offset = change.argmax(axis=1)
        return ((change.max(axis=1) > 6) & (abs(offset - np.median(offset)) <= 3)).mean()

    def seen_sides(self, quad: np.ndarray, card_format: CardFormat):
        """Return the support of each side, and the parts missing from the card as polygons.

        Any corner may be missing, or a whole end, which then does not count against the
        sides that meet there. An end is missing if it cannot be seen and the long sides stop
        short of it. To be believed, a missing corner must be cut off by the edge of something
        else or by the edge of the picture, unless little of the end can be seen either. A
        corner that hides no hole positions, such as the usual corner cut, is ignored.
        """
        profiles = self.profiles(quad)
        support = profiles.mean(axis=1)
        lengths = side_lengths(quad)
        inches = np.array([card_format.width, card_format.height] * 2)
        if lengths[0] + lengths[2] < lengths[1] + lengths[3]:
            inches = np.roll(inches, 1)
        steady = cv2.blur(profiles, (9, 1), borderType=cv2.BORDER_REPLICATE) > 0.5
        margin = card_format.first_column_x, card_format.first_row_y

        def unseen(i, j):
            """Return how many points are missing at the start of side i and the end of side j."""
            return [int(np.argmax(run)) if run.any() else _SAMPLES
                    for run in (steady[i], steady[j][::-1])]

        def hides_holes(i, after, before):
            """Return whether a cut this far along sides i and i - 1 reaches a hole position."""
            return max(margin) * (1 / (after * inches[i]) + 1 / (before * inches[i - 1])) <= 1

        def cut_off(i, missing):
            """Return the ends of the line that cuts off the corner before side i, or None."""
            if max(missing) == _SAMPLES:
                return None
            # Shadows blur where the covering edge crosses, so look for it nearby.
            offsets = [np.arange(max(m - _LOOK_BACK, 0), m + 5, 2.0) for m in missing]
            for reach in (10, 2.5):  # roughly, then exactly
                after, before = (0.06 + 0.88 * f.ravel() / _SAMPLES
                                 for f in np.meshgrid(*offsets, indexing="ij"))
                possible = np.maximum(after, before) <= _MAX_MISSING
                possible &= hides_holes(i, after, before)
                if not possible.any():
                    return None
                after, before = after[possible], before[possible]
                a = quad[i] + after[:, None] * (quad[(i + 1) % 4] - quad[i])
                b = quad[i] + before[:, None] * (quad[i - 1] - quad[i])
                cuts = a[:, None] + np.linspace(0.1, 0.9, 40)[:, None] * (b - a)[:, None]
                height, width = self.distance.shape
                beyond = ((cuts < 6) | (cuts > np.array([width, height]) - 7)).any(axis=2)
                near_edge = self.closeness(cuts.reshape(-1, 2), reach).reshape(beyond.shape)
                support = np.where(beyond, 1, near_edge).mean(axis=1)
                cut = int(np.argmax(support))
                offsets = [(f[cut] - 0.06) / 0.88 * _SAMPLES + np.arange(-2, 2.1, 0.2)
                           for f in (after, before)]
            return [a[cut], b[cut]] if support[cut] >= _MIN_CUT else None

        first, last = np.zeros(4, int), np.full(4, _SAMPLES)  # the part of each side to judge
        hidden, done = [], set()
        barely_seen = (inches == card_format.height) & (support < _END_GONE)
        for end in np.flatnonzero(barely_seen):
            # Print can look like a faint end too, so this must not count as support.
            barely_seen[end] = self._faintly_shown(*sides(quad)[end]) < _FAINT_END
        for end in np.flatnonzero(barely_seen & ~steady.any(axis=1)):
            after, before = (end + 1) % 4, (end - 1) % 4
            missing = np.array(unseen(after, before))
            gone = 0.06 + 0.88 * missing / _SAMPLES
            if margin[0] / card_format.width < gone.max() <= _MAX_MISSING:
                first[after], last[before] = missing[0], _SAMPLES - missing[1]
                hidden.append(np.array([
                    quad[end], quad[after],
                    quad[after] + gone[0] * (quad[(after + 1) % 4] - quad[after]),
                    quad[end] + gone[1] * (quad[before] - quad[end])]))
                done |= {end, after}
        for i in set(range(4)) - done:
            missing = unseen(i, i - 1)
            cut = cut_off(i, missing)
            if cut is None and max(missing) < _SAMPLES and (barely_seen[i] or barely_seen[i - 1]):
                along = 0.06 + 0.88 * np.array(missing) / _SAMPLES
                if hides_holes(i, *along):
                    cut = quad[i] + along[:, None] * (quad[[(i + 1) % 4, i - 1]] - quad[i])
            if cut is None:
                continue
            starts, ends = profiles[i], profiles[i - 1][::-1]
            if starts[missing[0]:].mean() + ends[missing[1]:].mean() > starts.mean() + ends.mean():
                first[i], last[i - 1] = missing[0], _SAMPLES - missing[1]
                hidden.append(np.array([quad[i], *cut]))
        seen = np.array([profile[a:b].mean() if a < b else 0.0
                         for profile, a, b in zip(profiles, first, last)])
        return seen, hidden

    def lines(self) -> list[tuple]:
        """Join segments into lines: (weight, point, direction, total length).

        The weight prefers the edges of things to printed lines, which have the same colour
        on both sides.
        """
        lines = []
        for a, b in self.segments:
            length = np.linalg.norm(b - a)
            direction = (b - a) / length
            middle = a + np.linspace(0.1, 0.9, 15)[:, None] * (b - a)
            beside = middle + np.array([[-7], [7]])[..., None] * [-direction[1], direction[0]]
            colours = self._colours(beside)
            step = np.linalg.norm(np.median(colours[0] - colours[1], axis=0)) / 80
            weight = length * (0.25 + min(1.0, step))
            for i, (other_weight, point, along, total) in enumerate(lines):
                if (abs(cross(along, direction)) < 0.07 and abs(cross(along, a - point)) < 6
                        and abs(cross(along, b - point)) < 6):
                    lines[i] = other_weight + weight, point, along, total + length
                    break
            else:
                lines.append((weight, a, direction, length))
        return sorted(lines, key=lambda line: -line[0])[:_MAX_EDGES]


def _segments(smooth: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (start, end), longest first, of long straight parts of connected edges.

    Requiring them to be connected leaves out rows of print and rough surfaces.
    """
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    edges = np.zeros(smooth.shape[:2], np.uint8)
    for channel in cv2.split(lab):
        edges |= cv2.Canny(channel, 15, 45)
    segments = []
    for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if np.hypot(*cv2.boundingRect(contour)[2:]) < 1.5 * _MIN_EDGE:
            continue
        points = cv2.approxPolyDP(contour, 2.5, True).reshape(-1, 2).astype(float)
        segments += [(a, b) for a, b in sides(points) if np.linalg.norm(b - a) >= _MIN_EDGE]
    return sorted(segments, key=lambda ends: -np.linalg.norm(ends[1] - ends[0]))


def _crossing(lines) -> tuple[list, dict]:
    """Return which pairs of lines could be opposite sides, and where others cross."""
    opposite, corners = [], {}
    for i, j in itertools.combinations(range(len(lines)), 2):
        sine = abs(cross(lines[i][2], lines[j][2]))
        if sine < _MAX_LEAN:
            opposite.append((i, j))
        else:
            corners[i, j] = corners[j, i] = intersect(*lines[i][1:3], *lines[j][1:3])
    return opposite, corners


def _open_quads(lines, edges: _Edges, card_format: CardFormat,
                count: int = 4) -> list[np.ndarray]:
    """Combine three straight edges into cards of which one end is hidden or faint.

    Where that end would be is a guess, so return several lengths of each card.
    """
    height, width = edges.distance.shape
    along = np.linspace(0.06, 0.94, 40)[:, None]
    opposite, corners = _crossing(lines)
    found = []
    for (a, b), c in itertools.product(opposite, range(len(lines))):
        if (a, c) not in corners or (b, c) not in corners:
            continue
        start, stop = corners[a, c], corners[b, c]
        length = np.linalg.norm(stop - start) * card_format.aspect
        if (min(start.min(), stop.min()) < 0
                or (np.maximum(start, stop) > [width, height]).any()
                or length ** 2 < 0.05 * width * height * card_format.aspect
                or edges.closeness(start + along * (stop - start)).mean() < _MIN_SIDE):
            continue
        forward = np.array([lines[a][2], lines[b][2]]) * length
        if forward[0] @ forward[1] < 0:
            forward[1] = -forward[1]
        for one, other in (forward, -forward):
            nearest = along * 0.25  # the parts of the long sides that must be visible
            if min(edges.closeness(start + nearest * one).mean(),
                   edges.closeness(stop + nearest * other).mean()) < _MIN_SIDE:
                continue
            quad = np.array([start, stop, stop + other, start + one])
            if not cv2.isContourConvex(quad.astype(np.float32)):
                continue
            seen, hidden = edges.seen_sides(quad, card_format)
            if (seen > _MIN_SIDE).sum() < 3:
                continue
            step = np.mean([lines[i][0] / lines[i][3] for i in (a, b, c)])
            covered = sum(cv2.contourArea(part.astype(np.float32)) for part in hidden)
            visible = 1 - covered / cv2.contourArea(quad.astype(np.float32))
            found.append((seen.sum() * step * length ** 0.5 * visible, quad))
    chosen = []
    for _, quad in sorted(found, key=lambda item: -item[0]):
        if len(chosen) < count and all(np.abs(quad - other).max() > 8 for other in chosen):
            chosen.append(quad)
    return [np.array([q[0], q[1], q[1] + f * (q[2] - q[1]), q[0] + f * (q[3] - q[0])])
            for q in chosen for f in _LENGTHS]


def _quads(lines, edges: _Edges, card_format: CardFormat,
           count: int = 16) -> list[np.ndarray]:
    """Combine straight edges into quadrilaterals that could be a card."""
    height, width = edges.distance.shape
    opposite, corners = _crossing(lines)
    found = []
    for (a, b), (c, d) in itertools.combinations(opposite, 2):
        around = ((a, c), (c, b), (b, d), (d, a))
        if not all(pair in corners for pair in around):
            continue
        quad = np.array([corners[pair] for pair in around])
        room = _OUTSIDE * max(width, height)
        if quad.min() < -room or (quad.max(axis=0) > [width + room, height + room]).any():
            continue
        if not cv2.isContourConvex(quad.astype(np.float32)):
            continue
        area = cv2.contourArea(quad.astype(np.float32))
        lengths = side_lengths(quad)
        short, long = sorted((lengths[0] + lengths[2], lengths[1] + lengths[3]))
        ratio = long / short / card_format.aspect
        skew = max(ratio, 1 / ratio)
        if area < 0.05 * width * height or skew > _MAX_SKEW:
            continue
        support = edges.profiles(quad).mean(axis=1)
        if support.min() < 0.2 or support.mean() < 0.55:
            continue
        step = np.mean([lines[i][0] / lines[i][3] for i in (a, b, c, d)])
        found.append((support.mean() ** 2 * step * area ** 0.25 / skew ** 0.5, quad))
    chosen = []
    for _, quad in sorted(found, key=lambda item: -item[0]):
        quad = order_corners(quad)
        # Leave room for a second card, whose outline may be less complete.
        nearby = sum(np.linalg.norm(quad.mean(axis=0) - other.mean(axis=0)) < 0.1 * width
                     for other in chosen)
        if nearby < count // 2 and all(np.abs(quad - other).max() > 8 for other in chosen):
            chosen.append(quad)
            if len(chosen) == count:
                break
    return chosen


def _trust(error: np.ndarray, scale: float) -> np.ndarray:
    """Weight points by how well they fit, so that strays count for little."""
    return 1 / (1 + (error / scale) ** 2) ** 2


def _fit_transform(source: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Return the perspective transform that best maps source to target."""
    def normaliser(points):
        centre, spread = points.mean(axis=0), np.abs(points - points.mean(axis=0)).max()
        return np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, spread]]) / spread

    before, after = normaliser(source), normaliser(target)
    x, y = apply(before, source).T
    u, v = apply(after, target).T
    one, zero = np.ones_like(x), np.zeros_like(x)
    rows = np.vstack([np.column_stack([x, y, one, zero, zero, zero, -u * x, -u * y, -u]),
                      np.column_stack([zero, zero, zero, x, y, one, -v * x, -v * y, -v])])
    rows *= np.sqrt(np.concatenate([weight, weight]))[:, None]
    fitted = np.linalg.svd(rows, full_matrices=False)[2][-1].reshape(3, 3)
    return np.linalg.inv(after) @ fitted @ before
