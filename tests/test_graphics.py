"""Printed graphics must not be read as punches."""

import cv2
import numpy as np
import pytest

import punchie
from cards import DARK, draw, place, print_logo, punch

TEXT = "PRINTED GRAPHICS 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789 ABCDEFGHIJKLMN"
CENTRES = [(790, 320), (400, 250), (1100, 420)]


def logo_card(punches, centre, background=DARK, **ink):
    image, mask = draw(punches, background=background)
    print_logo(image, mask, centre, **ink)
    return image, mask


@pytest.mark.parametrize("centre", CENTRES)
@pytest.mark.parametrize("darkness", [0.3, 0.4, 0.5])
@pytest.mark.parametrize("punches", [punch(TEXT), punch("A"), punch("")],
                         ids=["text", "one-character", "blank"])
def test_patchy_ink_is_ignored(centre, darkness, punches):
    card = punchie.read(place(*logo_card(punches, centre, darkness=darkness, patchy=0.1)))
    assert np.array_equal(card.punches, punches)
    if darkness < 0.5:  # darker ink may fairly be called uncertain, but not a punch
        assert card.uncertain_columns == ()


@pytest.mark.parametrize("centre", CENTRES)
def test_dark_ink_on_a_light_background_is_ignored(centre):
    white = (255, 255, 255)
    photo = place(*logo_card(punch(TEXT), centre, white, darkness=0.6, patchy=0.1),
                  background=white)
    card = punchie.read(photo)
    assert np.array_equal(card.punches, punch(TEXT))


@pytest.mark.parametrize("centre", CENTRES)
@pytest.mark.parametrize("darkness", [0.6, 0.7, 0.8, 0.9, 1.0])
def test_ink_as_dark_as_a_hole_is_never_trusted(centre, darkness):
    card = punchie.read(place(*logo_card(punch(TEXT), centre, darkness=darkness)))
    wrong = np.flatnonzero((card.punches != punch(TEXT)).any(axis=0))
    assert set(wrong) <= set(card.uncertain_columns)


def test_solid_black_print_is_not_read_as_punches():
    image, mask = draw(punch(TEXT))
    cv2.rectangle(image, (600, 330), (760, 480), (30, 30, 30), -1)
    image[mask == 0] = DARK
    card = punchie.read(place(image, mask))
    # The middle of the block covers whole hole positions in rows 5 and 6.
    assert not card.punches[7:8, 34:40].any()
    assert set(range(34, 40)) <= set(card.uncertain_columns)


def test_shadowed_hole_on_a_light_background_is_flagged():
    white = (255, 255, 255)
    image, mask = draw(punch(TEXT), background=white)
    region = np.s_[:, 690:710]  # shade the holes of a few columns to dark grey
    shaded = image[region]
    shaded[mask[region] == 0] = (60, 60, 60)
    card = punchie.read(place(image, mask, background=white))
    wrong = np.flatnonzero((card.punches != punch(TEXT)).any(axis=0))
    assert set(wrong) <= set(card.uncertain_columns)
