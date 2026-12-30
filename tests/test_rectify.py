import cv2
import numpy as np
import pytest

import punchie
from cards import CREAM, DARK, draw, place, punch
from punchie.errors import OrientationError
from punchie.formats import IBM80
from punchie.locate import locate_card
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
    corners, _ = locate_card(photo, IBM80)
    automatic = rectify(photo, corners, IBM80)
    explicit = rectify(photo, corners, IBM80, name)
    assert np.array_equal(automatic.image, explicit.image)
    assert np.abs(automatic.image[20, 20] - DARK).max() < 5  # the cut is top left
    assert np.abs(automatic.image[-20, -20] - CREAM).max() < 5


def test_background_is_measured_relative_to_the_card():
    photo = place(*CARD, shadow=0.5)
    card = rectify(photo, locate_card(photo, IBM80)[0], IBM80)
    assert card.ratio == pytest.approx(np.array(DARK) / np.array(CREAM), abs=0.03)


@pytest.mark.parametrize("blur", [1, 2, 4])
def test_blur_is_measured_at_the_card_edges(blur):
    photo = place(*CARD, blur=blur)
    across, down = rectify(photo, locate_card(photo, IBM80)[0], IBM80).blur
    assert across == pytest.approx(blur, rel=0.25)
    assert down == pytest.approx(blur, rel=0.25)


def test_card_without_a_cut_needs_an_explicit_orientation():
    photo = place(*draw(punch("SQUARE"), cut=False))
    corners, _ = locate_card(photo, IBM80)
    with pytest.raises(OrientationError, match="orientation"):
        rectify(photo, corners, IBM80)
    assert rectify(photo, corners, IBM80, "normal").image.shape == (650, 1475, 3)


def test_shadow_on_a_corner_is_not_a_corner_cut():
    yellow, grey = (75, 198, 247), (85, 117, 128)
    photo = place(*draw(punch("SHADOW"), card=yellow, background=grey), background=grey)
    # The 1475 x 650 card is centred, so this covers its bottom right corner.
    shadow = np.zeros(photo.shape[:2], np.uint8)
    cv2.fillConvexPoly(shadow, np.array([[1600, 900], [1720, 740], [1720, 900]]), 1)
    photo[shadow > 0] = (photo[shadow > 0] * [0.5, 0.58, 0.65]).astype(np.uint8)
    for picture in (photo, cv2.rotate(photo, cv2.ROTATE_180)):
        card = punchie.read(picture)
        assert np.array_equal(card.punches, punch("SHADOW"))
