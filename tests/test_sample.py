import numpy as np
import pytest

from cards import CREAM, DARK, draw, punch
from punchie.formats import IBM80
from punchie.rectify import RectifiedCard
from punchie.sample import UNCERTAIN_BELOW, sample

PUNCHES = punch("SAMPLE 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def rectified(background=DARK, shift=(0, 0), edit=None):
    image, _ = draw(PUNCHES, background=background)
    if edit:
        edit(image)
    image = np.roll(image, shift, axis=(0, 1)).astype(np.float32)
    surface = np.broadcast_to(np.array(CREAM, np.float32), image.shape).copy()
    ratio = (np.array(background) / np.array(CREAM)).astype(np.float32)
    return RectifiedCard(image, surface, ratio)


@pytest.mark.parametrize("background", [DARK, (255, 255, 255)], ids=["dark", "white"])
def test_punches_are_read_with_confidence(background):
    punches, confidence = sample(rectified(background), IBM80)
    assert np.array_equal(punches, PUNCHES)
    assert confidence.shape == (80,)
    assert confidence.min() > 0.6 and confidence.max() <= 1


@pytest.mark.parametrize("shift", [(3, -3), (-3, 3)])
def test_small_drift_is_corrected(shift):
    punches, confidence = sample(rectified(shift=shift), IBM80)
    assert np.array_equal(punches, PUNCHES)
    assert confidence.min() > 0.6


def test_mostly_covered_hole_makes_only_its_column_uncertain():
    def cover(image):
        # Column index 7 holds "0": leave only a sliver of its hole.
        x = round(IBM80.column_centres()[7] * 200)
        y = round(IBM80.row_centres()[2] * 200)
        image[y - 14:y + 14, x - 7:x + 1] = CREAM

    _, confidence = sample(rectified(edit=cover), IBM80)
    assert np.flatnonzero(confidence < UNCERTAIN_BELOW).tolist() == [7]


def test_low_contrast_makes_every_column_uncertain():
    _, confidence = sample(rectified(background=(180, 212, 228)), IBM80)
    assert confidence.max() < UNCERTAIN_BELOW
