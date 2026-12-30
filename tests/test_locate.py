import cv2
import numpy as np
import pytest

from cards import CREAM, draw, place, punch
from punchie.errors import CardNotFoundError
from punchie.formats import IBM80
from punchie.locate import locate_card

CARD = draw(punch("LOCATE ME 0123456789"))


def test_corners_are_accurate_including_the_cut_one():
    corners, _ = locate_card(place(*CARD), IBM80)
    # The 1475 x 650 card is centred in a 1900 x 1100 image.
    expected = np.array([[212.5, 225], [1687.5, 225], [1687.5, 875], [212.5, 875]]) - 0.5
    assert np.abs(corners - expected).max() < 2


@pytest.mark.parametrize("angle", [-40, 0, 40])
def test_first_edge_is_the_top_of_a_turned_card(angle):
    corners, _ = locate_card(place(*CARD, angle=angle, size=(1900, 1900)), IBM80)
    edge = corners[1] - corners[0]
    # Image y points down, so a positive angle here lifts the right-hand end.
    assert abs(np.degrees(np.arctan2(-edge[1], edge[0])) + angle) < 0.5


def test_small_card_in_a_large_image_is_found():
    corners, _ = locate_card(place(*CARD, scale=0.6, size=(1900, 1400)), IBM80)
    assert np.linalg.norm(corners[1] - corners[0]) == pytest.approx(885, abs=4)


@pytest.mark.parametrize("image", [
    np.full((600, 900, 3), 128, np.uint8),
    np.random.default_rng(0).integers(0, 255, (600, 900, 3), np.uint8),
    cv2.rectangle(np.zeros((900, 900, 3), np.uint8), (200, 200), (700, 700), CREAM, -1),
], ids=["blank", "noise", "square"])
def test_images_without_a_card_are_rejected(image):
    with pytest.raises(CardNotFoundError):
        locate_card(image, IBM80)
