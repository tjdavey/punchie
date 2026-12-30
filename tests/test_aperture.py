import json

import cv2
import numpy as np
import pytest

import punchie
from cards import CREAM, DARK, draw, place, punch
from punchie.cli import main

# Card columns 54 to 75, as on the real sample.
WINDOW = (4.84, 0.93, 6.72, 2.32)  # left, top, right, bottom in inches
COVERED = tuple(range(53, 75))
TEXT = "   T   81591   30A   2".ljust(77) + "A01"


def film(base, ink):
    """Draw a frame of microfilm showing a line drawing."""
    image = np.full((278, 376, 3), base, np.uint8)
    for x in range(30, 376, 45):
        cv2.line(image, (x, 20), (376 - x, 258), ink, 2)
    return image


FILMS = {
    "black": film((0, 0, 0), (0, 0, 0)),
    "negative": film((30, 25, 25), (200, 200, 200)),
    "blue": film((150, 70, 40), (235, 220, 210)),
}


def aperture_card(punches, picture=FILMS["black"], background=DARK):
    image, mask = draw(punches, background=background)
    left, top = round(WINDOW[0] * 200), round(WINDOW[1] * 200)
    image[top:top + picture.shape[0], left:left + picture.shape[1]] = picture
    return image, mask


@pytest.mark.parametrize("picture", FILMS)
@pytest.mark.parametrize("options", [
    {}, dict(angle=184), dict(angle=7, tilt=0.2, shadow=0.5, blur=1.5, noise=8, scale=0.8),
], ids=["plain", "upside-down", "distorted"])
def test_film_columns_are_reported_as_aperture_not_uncertain(picture, options):
    card = punchie.read(place(*aperture_card(punch(TEXT), FILMS[picture]), **options))
    assert card.aperture_columns == COVERED
    assert card.uncertain_columns == ()
    assert card.text == TEXT


def test_window_showing_a_light_background_is_found():
    white = (255, 255, 255)
    picture = np.full((278, 376, 3), 90, np.uint8)
    card = punchie.read(place(*aperture_card(punch(TEXT), picture, white), background=white))
    assert card.aperture_columns == COVERED
    assert card.text == TEXT


def test_mirrored_card_reports_the_same_columns():
    photo = place(*aperture_card(punch(TEXT)))[:, ::-1].copy()
    assert punchie.read(photo, reversed=True).aperture_columns == COVERED


def test_punches_above_and_below_the_window_are_kept():
    punches = punch(TEXT)
    punches[1, 60] = punches[11, 65] = True
    card = punchie.read(place(*aperture_card(punches)))
    assert np.array_equal(card.punches, punches)
    assert card.aperture_columns == COVERED


@pytest.mark.parametrize("punches", [
    np.zeros((12, 80), bool), np.ones((12, 80), bool), punch(TEXT)],
    ids=["empty", "fully-punched", "text"])
@pytest.mark.parametrize("options", [{}, dict(shadow=0.6), dict(blur=3)],
                         ids=["plain", "shadow", "blur"])
def test_ordinary_cards_have_no_aperture(punches, options):
    card = punchie.read(place(*draw(punches), **options))
    assert card.aperture_columns == ()
    assert np.array_equal(card.punches, punches)


def test_large_solid_logo_is_not_an_aperture():
    image, mask = draw(punch(TEXT))
    cv2.circle(image, (900, 330), 130, (60, 60, 60), -1)
    assert punchie.read(place(image, mask)).aperture_columns == ()


def test_partly_punched_card_colour_is_not_mistaken_for_film():
    image, mask = draw(punch(TEXT))
    image[186:464, 968:1344] = np.array(CREAM) * 0.93  # a faint stain
    assert punchie.read(place(image, mask)).aperture_columns == ()


def test_command_line_reports_the_aperture(tmp_path, capsys):
    path = tmp_path / "aperture.png"
    cv2.imwrite(str(path), place(*aperture_card(punch(TEXT))))
    assert main([str(path)]) == 0
    output = capsys.readouterr()
    assert output.out == TEXT + "\n"
    assert "aperture card: film covers card columns 54 to 75" in output.err
    assert "uncertain" not in output.err
    assert main([str(path), "--output", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["aperture_columns"] == list(COVERED)
