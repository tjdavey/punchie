"""Corners of a card may be out of the picture, or under something."""

import itertools

import cv2
import numpy as np
import pytest

import punchie
from cards import CREAM, draw, place, punch
from punchie.formats import IBM80
from punchie.grid import _Edges, _Grid

TEXT = "//STEP1   EXEC   PROC=FORTRANG,PARM.CMP='LIST,MAP' 0123456789 ABCDEFGHIJKLMNOPQR"[:80]
SIZE = (1900, 1500)
CORNERS = {"top-left": (-1, -1), "top-right": (1, -1),
           "bottom-right": (1, 1), "bottom-left": (-1, 1)}


def corner_position(corner, angle):
    """Return where a corner of the centred card is in the picture."""
    x, y = np.array(CORNERS[corner]) * [1475 / 2, 650 / 2]
    turn = np.radians(angle)
    return np.array([SIZE[0] / 2 + x * np.cos(turn) - y * np.sin(turn),
                     SIZE[1] / 2 + x * np.sin(turn) + y * np.cos(turn)])


def cropped(photo, corner, angle, depth):
    """Cut off the part of a picture that has a corner `depth` pixels past its edge."""
    x, y = corner_position(corner, angle)
    height, width = photo.shape[:2]
    distances = {"left": x, "right": width - x, "top": y, "bottom": height - y}
    # The outermost corner in one direction can be cropped without losing another.
    others = [corner_position(c, angle) for c in CORNERS if c != corner]
    clear = {"left": min(o[0] for o in others) - x, "right": x - max(o[0] for o in others),
             "top": min(o[1] for o in others) - y, "bottom": y - max(o[1] for o in others)}
    side = max(clear, key=clear.get)
    assert clear[side] > depth + 20
    cut = round(distances[side] + depth)
    return {"left": photo[:, cut:], "right": photo[:, :width - cut],
            "top": photo[cut:], "bottom": photo[:height - cut]}[side]


def covered(photo, corner, angle, reach=260):
    """Lay the edge of another card across a corner."""
    centre = np.array(SIZE) / 2
    x, y = corner_position(corner, angle)
    along = [corner_position(c, angle) - [x, y] for c in CORNERS
             if c != corner and sum(a != b for a, b in zip(CORNERS[c], CORNERS[corner])) == 1]
    a, b = ([x, y] + side / np.linalg.norm(side) * reach for side in along)
    across = (b - a) / np.linalg.norm(b - a)
    outward = np.array([-across[1], across[0]])
    if outward @ ((a + b) / 2 - centre) < 0:
        outward = -outward
    sheet = np.array([a - 60 * across, b + 60 * across,
                      b + 60 * across + 330 * outward, a - 60 * across + 330 * outward])
    result = photo.copy()
    cv2.fillConvexPoly(result, np.rint(sheet).astype(np.int32), (170, 205, 215), cv2.LINE_AA)
    cv2.polylines(result, [np.rint(sheet).astype(np.int32)], True, (70, 90, 95), 2, cv2.LINE_AA)
    return result


def check(photo, text, most_uncertain):
    card = punchie.read(photo, orientation="normal")
    wrong = set(np.flatnonzero((card.punches != punch(text)).any(axis=0)))
    assert wrong <= set(card.uncertain_columns), "wrong without a warning"
    assert len(card.uncertain_columns) <= most_uncertain
    return wrong


@pytest.mark.parametrize("angle", [15, -15])
@pytest.mark.parametrize("corner", CORNERS)
def test_corner_out_of_the_picture(corner, angle):
    photo = place(*draw(punch(TEXT)), angle=angle, size=SIZE, noise=3, blur=1)
    check(cropped(photo, corner, angle, 60), TEXT, most_uncertain=25)


@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("corner", CORNERS)
def test_corner_under_another_card(corner, angle):
    photo = place(*draw(punch(TEXT)), angle=angle, size=SIZE, noise=3, blur=1)
    check(covered(photo, corner, angle), TEXT, most_uncertain=25)


def test_nothing_is_lost_when_no_punches_are_hidden():
    text = "//STEP1   EXEC   PROC=FORTRANG"
    photo = place(*draw(punch(text)), size=SIZE, noise=3, blur=1)
    assert not check(covered(photo, "bottom-right", 0), text, most_uncertain=20)


@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("corners", [*itertools.combinations(CORNERS, 2),
                                     ("top-left", "top-right", "bottom-right")])
def test_several_corners_under_other_cards(corners, angle):
    photo = place(*draw(punch(TEXT)), angle=angle, size=SIZE, noise=3, blur=1)
    for corner in corners:
        photo = covered(photo, corner, angle)
    check(photo, TEXT, most_uncertain=45)


@pytest.mark.parametrize("gone, under", [("top-left", "bottom-right"), ("top-right", "top-left"),
                                         ("bottom-right", "top-right"),
                                         ("bottom-left", "top-left")])
def test_one_corner_out_of_the_picture_and_one_covered(gone, under):
    photo = place(*draw(punch(TEXT)), angle=15, size=SIZE, noise=3, blur=1)
    check(cropped(covered(photo, under, 15), gone, 15, 60), TEXT, most_uncertain=45)


def end_covered(photo, side, angle, depth):
    """Lay another card over a whole end, to `depth` pixels from it."""
    turn = np.radians(angle)
    along = np.array([np.cos(turn), np.sin(turn)]) * (1 if side == "right" else -1)
    across = np.array([-along[1], along[0]])
    middle = np.array(SIZE) / 2 + (1475 / 2 - depth) * along
    sheet = np.rint([middle - 420 * across, middle + 420 * across,
                     middle + 420 * across + 600 * along,
                     middle - 420 * across + 600 * along]).astype(np.int32)
    result = photo.copy()
    cv2.fillConvexPoly(result, sheet, (170, 205, 215), cv2.LINE_AA)
    cv2.polylines(result, [sheet], True, (70, 90, 95), 2, cv2.LINE_AA)
    return result


@pytest.mark.parametrize("depth", [100, 250])
@pytest.mark.parametrize("angle", [0, 15])
@pytest.mark.parametrize("side", ["left", "right"])
def test_end_under_another_card(side, angle, depth):
    photo = place(*draw(punch(TEXT)), angle=angle, size=SIZE, noise=3, blur=1)
    check(end_covered(photo, side, angle, depth), TEXT, most_uncertain=20)


@pytest.mark.parametrize("side", ["left", "right"])
def test_end_out_of_the_picture(side):
    photo = place(*draw(punch(TEXT)), size=SIZE, noise=3, blur=1)
    photo = photo[:, 350:] if side == "left" else photo[:, :-350]
    check(photo, TEXT, most_uncertain=20)


@pytest.mark.parametrize("corner", ["top-right", "bottom-right"])
def test_end_out_of_the_picture_with_a_corner_covered_further_in(corner):
    text = TEXT[:66] + "&&&&&&&&&&&&&&" if corner == "top-right" else TEXT[:66] + "99999999999999"
    photo = place(*draw(punch(text)), size=SIZE, noise=3, blur=1)
    check(covered(photo, corner, 0)[:, :-350], text, most_uncertain=25)


def test_columns_are_not_guessed_at_if_the_end_nearest_the_punches_is_hidden():
    photo = place(*draw(punch("//STEP1   EXEC   PROC=FORTRANG")), size=SIZE, noise=3, blur=1)
    with pytest.raises(punchie.CardNotFoundError, match="cannot be numbered"):
        punchie.read(end_covered(photo, "left", 0, 140), orientation="normal")


def test_end_against_a_card_of_the_same_colour_is_not_hidden():
    photo = place(*draw(punch(TEXT)), size=SIZE)
    background = (photo == photo[0, 0]).all(axis=2)
    end = (SIZE[0] + 1475) // 2
    under = np.zeros(background.shape, bool)
    under[300:1200, end - 60:end + 190] = True
    under[425:1075, :end] = False  # leave the holes alone
    photo[background & under] = CREAM
    photo[425:1075, end:end + 4] = np.array(CREAM) * 0.95  # a slight shadow at the edge
    photo = cv2.GaussianBlur(photo, (0, 0), 1)
    assert not check(photo, TEXT, most_uncertain=2)


def test_holes_all_in_one_row_do_not_fix_the_outline():
    grid = _Grid(IBM80)
    row = grid.first + np.arange(14)[:, None] * [grid.pitch[0], 0]
    blank = _Edges(np.full((700, 1500, 3), 200, np.uint8))
    assert np.array_equal(grid._to_edges(row, row, np.eye(3), blank, 1.0), np.eye(3))
