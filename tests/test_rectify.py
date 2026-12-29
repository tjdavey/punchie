import numpy as np
import pytest

from cards import CREAM, DARK, draw, place, punch
from punchie.errors import OrientationError
from punchie.formats import IBM80
from punchie.locate import locate
from punchie.rectify import rectify

CARD = draw(punch("ORIENT"))
VIEWS = {
    "normal": np.s_[:, :],
    "rotated": np.s_[::-1, ::-1],
    "flipped": np.s_[:, ::-1],
    "flipped-rotated": np.s_[::-1, :],
}


@pytest.mark.parametrize("name", VIEWS)
def test_automatic_orientation_matches_explicit(name):
    photo = place(*CARD)[VIEWS[name]].copy()
    corners = locate(photo, IBM80)
    automatic = rectify(photo, corners, IBM80)
    explicit = rectify(photo, corners, IBM80, name)
    assert np.array_equal(automatic.image, explicit.image)
    assert np.abs(automatic.image[20, 20] - DARK).max() < 5  # the cut is top left
    assert np.abs(automatic.image[-20, -20] - CREAM).max() < 5


def test_background_is_measured_relative_to_the_card():
    photo = place(*CARD, shadow=0.5)
    card = rectify(photo, locate(photo, IBM80), IBM80)
    assert card.ratio == pytest.approx(np.array(DARK) / np.array(CREAM), abs=0.03)


@pytest.mark.parametrize("blur", [1, 2, 4])
def test_blur_is_measured_at_the_card_edges(blur):
    photo = place(*CARD, blur=blur)
    across, down = rectify(photo, locate(photo, IBM80), IBM80).blur
    assert across == pytest.approx(blur, rel=0.25)
    assert down == pytest.approx(blur, rel=0.25)


def test_card_without_a_cut_needs_an_explicit_orientation():
    photo = place(*draw(punch("SQUARE"), cut=False))
    corners = locate(photo, IBM80)
    with pytest.raises(OrientationError, match="orientation"):
        rectify(photo, corners, IBM80)
    assert rectify(photo, corners, IBM80, "normal").image.shape == (650, 1475, 3)
