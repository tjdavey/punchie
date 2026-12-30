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

_PPI = 200
_PAD = 40  # pixels kept around a flattened card
_MIN_EDGE = 45  # shortest straight edge that counts, in pixels of the small image
_MAX_EDGES = 26
_MAX_SKEW = 1.7  # how far foreshortening may change the proportions
_MAX_LEAN = 0.64  # sine of the angle between opposite sides, which perspective adds
_MIN_HOLES = 12
_MIN_ON_GRID = 0.75
_MIN_SIDE = 0.5  # how much of a side must show for it to count as seen
_SIMILAR_HOLES = 0.7  # two cards with this ratio of holes are equally worth reading
_OUTSIDE = 0.1  # how far past the picture a corner may be, as a fraction of its size
_MAX_MISSING = 0.75  # how much of a side a covered corner may take away
_BENT = 2.5  # extra error allowed for a card that is not flat
_MIN_CUT = 0.6  # how much of the line that cuts off a corner must be seen
_END_GONE = 0.35  # an end with less of it to be seen than this may be hidden entirely
_MIN_FITTING = 0.75  # an outline with fewer of its holes on the grid is wrong
_LENGTHS = (0.8, 0.9, 1.0, 1.12, 1.25)  # guesses, if an end is hidden
_SAMPLES = 80  # points tested along each side
_LOOK_BACK = 30  # how many of them a shadow may blur


def locate_by_holes(image: np.ndarray, small: np.ndarray, scale: float,
                    outlines: list[np.ndarray], card_format: CardFormat):
    """Return (corners in `image`, in no particular order; list of hidden polygons).

    The polygons are the parts of the card that are covered or out of the picture.
    Returns (None, []) if there is no card. Raises CardNotFoundError if there is one
    but too little of its edges shows to tell which column is which.

    `small` is `image` resized by `scale`. `outlines` are doubtful quadrilaterals
    in `small` that are worth trying.
    """
    segments = _segments(small)
    distance = _distance_to(segments, small.shape[:2])
    steps = _steps(small, segments)
    lines = _lines(segments, steps)
    bent = distance / _BENT
    attempts = (
        lambda: (outlines + _quads(lines, distance, card_format), distance, _Grid(card_format)),
        lambda: (_open_quads(lines, distance, card_format), distance,
                 _Grid(card_format, open_end=True)),
        lambda: (outlines + _quads(_lines(segments, steps, _BENT), bent, card_format), bent,
                 _Grid(card_format, _BENT)),
    )
    any_fit = False
    for attempt in attempts:
        corners, hidden, fitted = _search(image, scale, *attempt())
        if corners is not None:
            return corners, hidden
        any_fit |= fitted
    if any_fit:
        raise CardNotFoundError("a card was found, but its columns cannot be numbered; "
                                "the end nearest its punches must be visible")
    return None, []


def _search(image, scale, quads, distance, grid):
    """Return the card whose holes and edges best fit one of the quadrilaterals.

    The last value says whether any had holes on a grid, even if its edges did not fit.
    """
    fits = []
    for quad in quads:
        corners = (_long_edge_first(quad) + 0.5) / scale - 0.5
        fit = grid.fit(image, corners)
        if fit is not None:
            fits.append(fit)
    fits.sort(key=lambda fit: -fit[0])
    best, best_score = (None, []), 0.0
    for count, holes, to_image in fits[:4]:
        if count < _SIMILAR_HOLES * fits[0][0]:
            break  # most likely another card
        corners, hidden, score = grid.anchor(holes, to_image, distance, scale)
        if score > best_score:
            best, best_score = (corners, hidden), score
    return *best, bool(fits)


def hidden_parts(small: np.ndarray, quad: np.ndarray, card_format: CardFormat):
    """Return the polygons covered at the corners or ends of a card's outline."""
    distance = _distance_to(_segments(small), small.shape[:2])
    return _seen_sides(distance, quad, card_format)[1]


def holes_fit(image: np.ndarray, corners: np.ndarray, card_format: CardFormat) -> bool:
    """Return whether holes are where an outline says; True if there are too few to tell.

    If another card covers the end of this one, or touches it, the outline may look
    sound and yet be too short or too long. An outline that is a little to one side
    is fine: it moves all the holes alike.
    """
    grid = _Grid(card_format)
    holes = grid.find_holes(image, _long_edge_first(corners))
    if len(holes) < _MIN_HOLES:
        return True
    turn = 2 * np.pi * (holes - grid.first) / grid.pitch  # 0 on the grid
    offset = np.angle(np.exp(1j * turn).mean(axis=0))
    error = np.abs(np.angle(np.exp(1j * (turn - offset)))) / (2 * np.pi) * grid.pitch
    return bool((error.max(axis=1) < 1.6 * grid.tolerance).mean() >= _MIN_FITTING)


class _Grid:
    """The holes of a card format, in pixels on a flattened card."""

    def __init__(self, card_format: CardFormat, bend: float = 1.0,
                 open_end: bool = False):
        self.card_format = card_format
        self.tolerance = 2.5 * bend ** 0.5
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
        to_image = _transform(self.corners, corners)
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
        return count * count / len(holes), _apply(to_image, holes), to_image @ fitted

    def find_holes(self, image: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """Return centres of hole-sized marks, on the card flattened from `corners`."""
        longest = max(np.linalg.norm(corners[1] - corners[0]),
                      np.linalg.norm(corners[2] - corners[3]))
        shrink = min(1.0, self.size[0] / longest)
        if shrink < 0.7:
            image = cv2.resize(image, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
            corners = corners * shrink
        width, height = np.rint(self.size + 2 * _PAD).astype(int)
        card = cv2.warpPerspective(image, _transform(corners, self.corners + _PAD),
                                   (width, height), borderMode=cv2.BORDER_REPLICATE)
        coarse = cv2.resize(card, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        surface = cv2.resize(cv2.medianBlur(coarse, 31), (width, height)).astype(np.float32)
        change = np.linalg.norm(cv2.blur(card, (3, 3)) / np.maximum(surface, 1) - 1, axis=2)
        found = []
        for threshold in (0.35, 0.55):
            mask = (change > threshold).astype(np.uint8)
            _, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=4)
            size, area = stats[:, 2:4], stats[:, 4]
            good = ((size > 0.62 * self.hole) & (size < 1.55 * self.hole)).all(axis=1)
            good &= area > 0.75 * size.prod(axis=1)
            for centre in centres[good] - _PAD:
                if all(np.abs(centre - other).max() > 5 for other in found):
                    found.append(centre)
        return np.array(found).reshape(-1, 2)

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
        fitted = _transform(self.corners, moved)
        for step in range(20):
            ideal = self.nearest(holes, fitted)
            error = np.linalg.norm((_apply(fitted, ideal) - holes) / [1, 1.5], axis=1)
            weight = _trust(error, max(1.5, 5 - 0.4 * step))
            drift = np.linalg.norm(_apply(fitted, self.corners) - self.corners, axis=1)
            fitted = _fit_transform(np.vstack([ideal, self.corners]),
                                    np.vstack([holes, self.corners]),
                                    np.concatenate([weight, 0.2 / (1 + (drift / 10) ** 2)]))
        return fitted

    def nearest(self, holes: np.ndarray, fitted: np.ndarray) -> np.ndarray:
        """Return the ideal position of the hole nearest to each one found."""
        index = np.rint((_apply(np.linalg.inv(fitted), holes) - self.first) / self.pitch)
        return self.first + np.clip(index, 0, self.last) * self.pitch

    def _on_grid(self, holes: np.ndarray, fitted: np.ndarray) -> np.ndarray:
        ideal = self.nearest(holes, fitted)
        return np.linalg.norm(_apply(fitted, ideal) - holes, axis=1) < self.tolerance

    def anchor(self, holes: np.ndarray, to_image: np.ndarray, distance: np.ndarray,
               scale: float):
        """Use the card's edges to decide which column and row come first."""
        flat = _apply(np.linalg.inv(to_image), holes)
        index = np.rint((flat - self.first) / self.pitch)
        ideal = self.first + index * self.pitch
        good = np.linalg.norm(flat - ideal, axis=1) < 1.6 * self.tolerance
        ideal, index, seen = ideal[good], index[good], holes[good]
        best, best_hidden, best_score = None, [], 0.0
        for shift in itertools.product(range(-4, 5), (-1, 0, 1)):
            moved = index - shift
            if ((moved < 0) | (moved > self.last)).any():
                continue
            transform = to_image @ np.array([[1, 0, shift[0] * self.pitch[0]],
                                             [0, 1, shift[1] * self.pitch[1]], [0, 0, 1.0]])
            transform = self._to_edges(ideal - shift * self.pitch, seen, transform,
                                       distance, scale)
            error = np.linalg.norm(
                _apply(np.linalg.inv(transform), seen) - (ideal - shift * self.pitch), axis=1)
            corners = _apply(transform, self.corners)
            sides, hidden = _seen_sides(distance, (corners + 0.5) * scale - 0.5,
                                        self.card_format)
            # The grid is only a guess far from any hole, so judge by the nearer end.
            right, left = self.last[0] - moved[:, 0].max(), moved[:, 0].min()
            nearer = 1 if right < left else 3
            weight = np.array([1, 1 / (1 + right / 5), 1, 1 / (1 + left / 5)])
            score = (error < 1.2 * self.tolerance).mean() + weight @ sides / weight.sum()
            seen_well = sides > _MIN_SIDE
            if seen_well.sum() >= 3 and seen_well[nearer] and score > best_score:
                best, best_score = corners, score
                best_hidden = [(part + 0.5) / scale - 0.5 for part in hidden]
        return best, best_hidden, best_score

    def _to_edges(self, ideal: np.ndarray, holes: np.ndarray, transform: np.ndarray,
                  distance: np.ndarray, scale: float) -> np.ndarray:
        """Refit to the holes and, where a side of the card shows, to that side."""
        along = np.linspace(0.06, 0.94, 40)[:, None]
        for reach in (40, 24, 12, 6):
            sources, targets = [ideal], [holes]
            for i in range(4):
                a, b = self.corners[i], self.corners[(i + 1) % 4]
                outward = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
                line = a + along * (b - a)
                best = None
                for near, far in itertools.product(np.arange(-reach, reach + 1, 2.0), repeat=2):
                    if abs(near - far) > 24:
                        continue
                    offset = near + along * (far - near)
                    points = _apply(transform, line + offset * outward)
                    seen = _closeness(distance, (points + 0.5) * scale - 0.5).mean()
                    seen -= 0.002 * (abs(near) + abs(far))
                    if best is None or seen > best[0]:
                        best = seen, points
                if best[0] > _MIN_SIDE:
                    sources.append(line[::4])
                    targets.append(best[1][::4])
            weight = np.concatenate([np.ones(len(ideal))]
                                    + [np.full(len(s), len(ideal) / 40) for s in sources[1:]])
            sources, targets = np.vstack(sources), np.vstack(targets)
            for _ in range(5):
                error = np.linalg.norm(_apply(np.linalg.inv(transform), targets) - sources, axis=1)
                transform = _fit_transform(sources, targets, weight * _trust(error, 4))
        return transform


def _segments(image: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Return (length, start, end) of long straight parts of connected edges.

    Requiring them to be connected leaves out rows of print and rough surfaces.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB)
    edges = np.zeros(image.shape[:2], np.uint8)
    for channel in cv2.split(lab):
        edges |= cv2.Canny(channel, 15, 45)
    segments = []
    for contour in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if np.hypot(*cv2.boundingRect(contour)[2:]) < 1.5 * _MIN_EDGE:
            continue
        points = cv2.approxPolyDP(contour, 2.5, True).reshape(-1, 2).astype(float)
        for a, b in zip(points, np.roll(points, -1, axis=0)):
            length = float(np.linalg.norm(b - a))
            if length >= _MIN_EDGE:
                segments.append((length, a, b))
    return sorted(segments, key=lambda segment: -segment[0])


def _steps(image: np.ndarray, segments) -> list[float]:
    """Return how much the colour differs between the two sides of each segment.

    It is 1 for a card against a contrasting background, and 0 for a printed line.
    """
    smooth = cv2.GaussianBlur(image, (5, 5), 0).astype(np.float32)
    steps = []
    for length, a, b in segments:
        normal = np.array([-(b - a)[1], (b - a)[0]]) / length
        line = a + np.linspace(0.1, 0.9, 15)[:, None] * (b - a)
        sides = [cv2.remap(smooth, *np.float32(line + offset * normal).T[..., None],
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                 for offset in (-7, 7)]
        difference = np.median(sides[0] - sides[1], axis=(0, 1))
        steps.append(min(1.0, float(np.linalg.norm(difference)) / 80))
    return steps


def _distance_to(segments, shape: tuple[int, int]) -> np.ndarray:
    canvas = np.full(shape, 255, np.uint8)
    for _, a, b in segments:
        cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), 0, 1)
    return cv2.distanceTransform(canvas, cv2.DIST_L2, 5)


def _closeness(distance: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Return 1 for each point on an edge, falling to 0 a few pixels away."""
    height, width = distance.shape
    x, y = np.rint(np.clip(points, -1, max(height, width))).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
    near = np.zeros(len(points))
    near[inside] = np.exp(-(distance[y[inside], x[inside]] / 2.5) ** 2)
    return near


def _support(distance: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Return how much of each side of a quadrilateral lies on an edge."""
    return _profiles(distance, quad).mean(axis=1)


def _profiles(distance: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Return how close to an edge each point along each side is."""
    along = np.linspace(0.06, 0.94, _SAMPLES)[:, None]
    return np.array([_closeness(distance, a + along * (b - a))
                     for a, b in zip(quad, np.roll(quad, -1, axis=0))])


def _seen_sides(distance: np.ndarray, quad: np.ndarray, card_format: CardFormat):
    """Return the support of each side, and the parts missing from the card as polygons.

    Any corner may be missing, or a whole end. A missing corner does not count against
    the sides that meet there. To be believed, a missing part must be cut off by the
    edge of something else or by the edge of the picture. A corner that hides no hole
    positions, such as the usual corner cut, is ignored.
    """
    profiles = _profiles(distance, quad)
    sides = profiles.mean(axis=1)
    lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    inches = np.array([card_format.width, card_format.height] * 2)
    if lengths[0] + lengths[2] < lengths[1] + lengths[3]:
        inches = np.roll(inches, 1)
    steady = cv2.blur(profiles, (9, 1), borderType=cv2.BORDER_REPLICATE) > 0.5
    margin = card_format.first_column_x, card_format.first_row_y

    def cut_off(i, j):
        """Cut off the start of side i and the end of side j; None if nothing does."""
        runs = steady[i], steady[j][::-1]
        if not (runs[0].any() and runs[1].any()):
            return None
        missing = [int(np.argmax(run)) for run in runs]
        # Shadows blur where the covering edge crosses, so look for it nearby.
        offsets = [np.arange(max(m - _LOOK_BACK, 0), m + 5, 2.0) for m in missing]
        for slack in (4, 1):  # roughly, then exactly
            after, before = (0.06 + 0.88 * f.ravel() / _SAMPLES
                             for f in np.meshgrid(*offsets, indexing="ij"))
            reach = after * inches[i], before * inches[j]
            possible = np.maximum(after, before) <= _MAX_MISSING
            # Leave out cuts too small to hide the hole position nearest the corner.
            if (i - j) % 4 == 1:
                possible &= max(margin) / reach[0] + max(margin) / reach[1] <= 1
            else:
                possible &= np.maximum(*reach) > margin[0]
            if not possible.any():
                return None
            after, before = after[possible], before[possible]
            end = quad[(j + 1) % 4]
            a = quad[i] + after[:, None] * (quad[(i + 1) % 4] - quad[i])
            b = end + before[:, None] * (quad[j] - end)
            cuts = a[:, None] + np.linspace(0.1, 0.9, 40)[:, None] * (b - a)[:, None]
            height, width = distance.shape
            beyond = ((cuts < 6) | (cuts > np.array([width, height]) - 7)).any(axis=2)
            near_edge = _closeness(distance / slack, cuts.reshape(-1, 2)).reshape(beyond.shape)
            support = np.where(beyond, 1, near_edge).mean(axis=1)
            cut = int(np.argmax(support))
            offsets = [(f[cut] - 0.06) / 0.88 * _SAMPLES + np.arange(-2, 2.1, 0.2)
                       for f in (after, before)]
        return (*missing, a[cut], b[cut]) if support[cut] >= _MIN_CUT else None

    first, last = np.zeros(4, int), np.full(4, _SAMPLES)  # the part of each side to judge
    hidden, done = [], set()
    for end in np.flatnonzero((inches == card_format.height) & (sides < _END_GONE)):
        after, before = (end + 1) % 4, (end - 1) % 4
        cut = cut_off(after, before)
        if cut is not None:
            first[after], last[before] = cut[0], _SAMPLES - cut[1]
            # A corner may be covered further in than the rest of the end is.
            clear = 0.06 + 0.88 * np.array(cut[:2]) / _SAMPLES
            far = np.array([quad[after] + clear[0] * (quad[(after + 1) % 4] - quad[after]),
                            quad[end] + clear[1] * (quad[before] - quad[end])])
            part = np.array([quad[end], quad[after], *cut[2:], *far], np.float32)
            hidden.append(cv2.convexHull(part)[:, 0].astype(float))
            done |= {end, after}
    for i in set(range(4)) - done:
        cut = cut_off(i, (i - 1) % 4)
        if cut is None:
            continue
        starts, ends = profiles[i], profiles[i - 1][::-1]
        if starts[cut[0]:].mean() + ends[cut[1]:].mean() > starts.mean() + ends.mean():
            first[i], last[i - 1] = cut[0], _SAMPLES - cut[1]
            hidden.append(np.array([quad[i], cut[2], cut[3]]))
    seen = np.array([profile[a:b].mean() if a < b else 0.0
                     for profile, a, b in zip(profiles, first, last)])
    return seen, hidden


def _lines(segments, steps, bend: float = 1.0) -> list:
    """Join segments into lines: [weight, point, direction, ends, total length]."""
    lines = []
    parallel = np.cos(np.radians(4 * bend ** 0.5))
    for (length, a, b), step in zip(segments, steps):
        weight = length * (0.25 + step)  # prefer the edges of things to printed lines
        direction = (b - a) / length
        for line in lines:
            normal = np.array([-line[2][1], line[2][0]])
            if (abs(line[2] @ direction) > parallel and abs(normal @ (a - line[1])) < 6 * bend
                    and abs(normal @ (b - line[1])) < 6 * bend):
                line[0] += weight
                line[4] += length
                line[3] += [a, b]
                break
        else:
            lines.append([weight, a, direction, [a, b], length])
    if bend > 1:  # the longest piece of a curve does not show its overall direction
        for line in lines:
            vx, vy, x, y = cv2.fitLine(np.float32(line[3]), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            line[1], line[2] = np.array([x, y], float), np.array([vx, vy], float)
    return sorted(lines, key=lambda line: -line[0])[:_MAX_EDGES]


def _sine(one, other) -> float:
    """Return the sine of the angle between two lines."""
    u, v = one[2], other[2]
    return abs(u[0] * v[1] - u[1] * v[0])


def _meet(one, other) -> np.ndarray:
    """Return where two lines cross."""
    (_, p, u, *_), (_, q, v, *_) = one, other
    return p + u * (((q - p)[0] * v[1] - (q - p)[1] * v[0]) / (u[0] * v[1] - u[1] * v[0]))


def _open_quads(lines, distance: np.ndarray, card_format: CardFormat,
                count: int = 4) -> list[np.ndarray]:
    """Combine three straight edges into cards of which one end is hidden.

    Where that end would be is a guess, so return several lengths of each card.
    """
    height, width = distance.shape
    found = []
    for a, b in itertools.combinations(lines, 2):
        if _sine(a, b) >= _MAX_LEAN:
            continue
        for c in lines:
            if c is a or c is b or min(_sine(a, c), _sine(b, c)) < 0.64:
                continue
            start, stop = _meet(a, c), _meet(b, c)
            size = np.linalg.norm(stop - start)
            if min(start.min(), stop.min()) < 0 or (np.maximum(start, stop)
                                                    > [width, height]).any():
                continue
            if card_format.aspect * size ** 2 < 0.05 * width * height:
                continue
            along = np.linspace(0.06, 0.94, 40)[:, None]
            if _closeness(distance, start + along * (stop - start)).mean() < _MIN_SIDE:
                continue
            forward = a[2], b[2] if a[2] @ b[2] > 0 else -b[2]
            for sign in (1, -1):
                sides = [sign * size * card_format.aspect * f for f in forward]
                quad = np.array([start, stop, stop + sides[1], start + sides[0]])
                if not cv2.isContourConvex(quad.astype(np.float32)):
                    continue
                seen, hidden = _seen_sides(distance, quad, card_format)
                if (seen > _MIN_SIDE).sum() < 3 or not any(len(part) > 3 for part in hidden):
                    continue
                step = np.mean([line[0] / line[4] for line in (a, b, c)])
                covered = sum(cv2.contourArea(part.astype(np.float32)) for part in hidden)
                visible = 1 - covered / cv2.contourArea(quad.astype(np.float32))
                found.append((seen.sum() * step * size ** 0.5 * visible, quad))
    chosen = []
    for _, quad in sorted(found, key=lambda item: -item[0]):
        if all(np.abs(quad - other).max() > 8 for other in chosen):
            chosen.append(quad)
            if len(chosen) == count:
                break
    return [np.array([q[0], q[1], q[1] + f * (q[2] - q[1]), q[0] + f * (q[3] - q[0])])
            for q in chosen for f in _LENGTHS]


def _quads(lines, distance: np.ndarray, card_format: CardFormat,
           count: int = 16) -> list[np.ndarray]:
    """Combine straight edges into quadrilaterals that could be a card."""
    height, width = distance.shape
    pairs = [p for p in itertools.combinations(lines, 2) if _sine(*p) < _MAX_LEAN]
    found = []
    for (a, b), (c, d) in itertools.combinations(pairs, 2):
        if len({id(line) for line in (a, b, c, d)}) < 4 or min(_sine(a, c), _sine(a, d), _sine(b, c), _sine(b, d)) < 0.64:
            continue
        quad = np.array([_meet(a, c), _meet(c, b), _meet(b, d), _meet(d, a)])
        room = _OUTSIDE * max(width, height)
        if quad.min() < -room or (quad.max(axis=0) > [width + room, height + room]).any():
            continue
        if not cv2.isContourConvex(quad.astype(np.float32)):
            continue
        area = cv2.contourArea(quad.astype(np.float32))
        lengths = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        short, long = sorted((lengths[0] + lengths[2], lengths[1] + lengths[3]))
        ratio = long / short / card_format.aspect
        skew = max(ratio, 1 / ratio)
        if area < 0.05 * width * height or skew > _MAX_SKEW:
            continue
        sides = _support(distance, quad)
        if sides.min() < 0.2 or sides.mean() < 0.55:
            continue
        step = np.mean([line[0] / line[4] for line in (a, b, c, d)])
        found.append((sides.mean() ** 2 * step * area ** 0.25 / skew ** 0.5, quad))
    chosen = []
    for _, quad in sorted(found, key=lambda item: -item[0]):
        quad = _long_edge_first(quad)
        # Leave room for a second card, whose outline may be less complete.
        nearby = sum(np.linalg.norm(quad.mean(axis=0) - other.mean(axis=0)) < 0.1 * width
                     for other in chosen)
        if nearby < count // 2 and all(np.abs(quad - other).max() > 8 for other in chosen):
            chosen.append(quad)
            if len(chosen) == count:
                break
    return chosen


def _long_edge_first(quad: np.ndarray) -> np.ndarray:
    """Order corners clockwise from the start of the uppermost long edge."""
    x, y = quad.T
    if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) < 0:
        quad = quad[::-1]
    lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    first = 0 if lengths[0] + lengths[2] >= lengths[1] + lengths[3] else 1
    if quad[(first + 1) % 4][0] < quad[first][0]:
        first += 2
    return np.roll(quad, -first, axis=0)


def _transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(source.astype(np.float32), target.astype(np.float32))


def _apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    result = np.column_stack([points, np.ones(len(points))]) @ transform.T
    return result[:, :2] / result[:, 2:]


def _trust(error: np.ndarray, scale: float) -> np.ndarray:
    """Weight points by how well they fit, so that strays count for little."""
    return 1 / (1 + (error / scale) ** 2) ** 2


def _fit_transform(source: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Return the perspective transform that best maps source to target."""
    def normaliser(points):
        centre, spread = points.mean(axis=0), np.abs(points - points.mean(axis=0)).max()
        return np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, spread]]) / spread

    before, after = normaliser(source), normaliser(target)
    x, y = _apply(before, source).T
    u, v = _apply(after, target).T
    one, zero = np.ones_like(x), np.zeros_like(x)
    rows = np.vstack([np.column_stack([x, y, one, zero, zero, zero, -u * x, -u * y, -u]),
                      np.column_stack([zero, zero, zero, x, y, one, -v * x, -v * y, -v])])
    rows *= np.sqrt(np.concatenate([weight, weight]))[:, None]
    fitted = np.linalg.svd(rows, full_matrices=False)[2][-1].reshape(3, 3)
    return np.linalg.inv(after) @ fitted @ before
