"""Printed graphics must not be read as punches."""

import cv2
import numpy as np
import pytest

import punchie
from cards import DARK, draw, place, print_logo, punch
from punchie.formats import IBM80

TEXT = "PRINTED GRAPHICS 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789 ABCDEFGHIJKLMN"
CENTRES = [(790, 320), (400, 250), (1100, 420)]
COLOURS = {  # BGR
    "white": (245, 245, 245),
    "grey": (110, 110, 110),
    "green": (70, 140, 60),
    "blue": (150, 80, 30),
    "red": (40, 30, 190),
    "yellow": (60, 210, 240),
    "pink": (170, 120, 240),
}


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


@pytest.mark.parametrize("centre", CENTRES)
@pytest.mark.parametrize("noise", [0, 6, 12])
def test_holes_in_speckled_dark_ink_are_kept_and_mistakes_flagged(centre, noise):
    punches = np.zeros((12, 80), bool)
    punches[2:, ::7] = True  # many of these holes touch or lie inside the logo
    image, mask = logo_card(punches, centre, darkness=0.85, patchy=0.15)
    card = punchie.read(place(image, mask, noise=noise))
    assert not (punches & ~card.punches).any()
    wrong = np.flatnonzero((card.punches != punches).any(axis=0))
    assert set(wrong) <= set(card.uncertain_columns)


@pytest.mark.parametrize("photo", [{}, {"angle": 4, "shadow": 0.3, "blur": 1, "noise": 4}],
                         ids=["flat", "photo"])
@pytest.mark.parametrize("colour", COLOURS)
def test_cards_are_read_on_any_colour_of_background(colour, photo):
    background = COLOURS[colour]
    card = punchie.read(place(*draw(punch(TEXT), background=background),
                              background=background, **photo))
    assert np.array_equal(card.punches, punch(TEXT))
    assert card.uncertain_columns == ()


@pytest.mark.parametrize("colour", COLOURS)
def test_dark_logo_on_a_coloured_background(colour):
    background = COLOURS[colour]
    image, mask = logo_card(punch(TEXT), CENTRES[0], background, darkness=0.85, patchy=0.15)
    card = punchie.read(place(image, mask, background=background))
    wrong = np.flatnonzero((card.punches != punch(TEXT)).any(axis=0))
    assert set(wrong) <= set(card.uncertain_columns)
    if colour in {"white", "red", "yellow", "pink"}:  # nothing like black ink
        assert len(wrong) == 0


@pytest.mark.parametrize("colour", COLOURS)
def test_shaded_hole_on_a_coloured_background_is_never_lost_silently(colour):
    background = COLOURS[colour]
    punches = punch(TEXT)
    image, mask = draw(punches, background=background)
    row = int(np.argmax(punches[:, 20]))
    x, y = round(IBM80.column_centres()[20] * 200), round(IBM80.row_centres()[row] * 200)
    area = slice(y - 14, y + 14), slice(x - 7, x + 7)
    hole = mask[area] == 0
    image[area][hole] = (image[area][hole] * 0.45).astype(np.uint8)
    card = punchie.read(place(image, mask, background=background))
    wrong = np.flatnonzero((card.punches != punches).any(axis=0))
    assert set(wrong) <= set(card.uncertain_columns)
