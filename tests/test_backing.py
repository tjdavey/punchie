"""Holes may show something other than the background around the card."""

import cv2
import numpy as np
import pytest

import punchie
from cards import DARK, draw, place, punch
from punchie.formats import IBM80

ORANGE = (60, 165, 245)  # BGR
YELLOW = (75, 198, 247)
TEXT = "//A6505    JOB PHENIX,"


def backed_card(punches, columns, colour=ORANGE, card=YELLOW):
    """Return a card with a sheet of paper behind some of its columns."""
    image, mask = draw(punches, card=card, digits=False)
    xs = IBM80.column_centres()[columns] * 200
    left, right = round(xs[0] - 8), round(xs[-1] + 8)
    top = round(IBM80.row_centres()[0] * 200) - 15  # clear of the cut corner
    behind = np.zeros(mask.shape, bool)
    behind[top:, left:right] = True
    behind[:round(IBM80.cut_height * 200) + 2, :round(IBM80.cut_width * 200) + 2] &= (
        cv2.erode(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((31, 15), np.uint8)),
                  np.ones((3, 3), np.uint8)) > 0)[
        :round(IBM80.cut_height * 200) + 2, :round(IBM80.cut_width * 200) + 2]
    image[behind & (mask == 0)] = colour
    return image, mask


@pytest.mark.parametrize("photo", [{}, {"angle": 4, "tilt": 0.1, "blur": 1, "noise": 4}],
                         ids=["flat", "photo"])
@pytest.mark.parametrize("columns", [slice(0, 80), slice(0, 13)], ids=["all", "some"])
def test_holes_over_another_card_are_read(columns, photo):
    card = punchie.read(place(*backed_card(punch(TEXT), columns), **photo))
    assert np.array_equal(card.punches, punch(TEXT))


def test_one_hole_over_another_colour_is_never_lost_silently():
    card = punchie.read(place(*backed_card(punch(TEXT), slice(3, 4))))
    wrong = np.flatnonzero((card.punches != punch(TEXT)).any(axis=0))
    assert set(wrong) <= set(card.uncertain_columns)


def test_card_lying_partly_on_another_is_found():
    image, mask = draw(punch(TEXT), card=YELLOW, digits=False)
    photo = place(image, mask, size=(2300, 1200))
    height, width = mask.shape
    left, top = (2300 - width) // 2, (1200 - height) // 2
    under = np.zeros(photo.shape[:2], bool)
    under[top + 18:top + height - 6, left - 330:left + 300] = True
    showing = np.zeros(photo.shape[:2], bool)
    showing[top:top + height, left:left + width] = mask > 0
    photo[under & ~showing] = ORANGE
    card = punchie.read(photo, orientation="normal")
    assert np.array_equal(card.punches, punch(TEXT))


def test_print_that_happens_to_be_hole_shaped_is_not_a_hole_colour():
    ink = (120, 130, 225)  # red, so not simply a paler black
    image, mask = draw(punch(TEXT))
    xs, ys = IBM80.column_centres() * 200, IBM80.row_centres() * 200
    marked = [40, 45, 50, 55, 60, 65]
    for column in range(24, 80):
        for row in range(2, 12):
            x, y = round(xs[column]), round(ys[row])
            if column in marked and row == 5:  # exactly the size of a hole
                cv2.rectangle(image, (x - 6, y - 12), (x + 5, y + 12), ink, -1)
            else:  # a bolder digit 1
                cv2.rectangle(image, (x - 3, y - 9), (x + 2, y + 9), ink, -1)
    card = punchie.read(place(image, mask))
    assert np.array_equal(card.punches, punch(TEXT))
    assert set(card.uncertain_columns) <= set(marked)


def test_holes_darker_than_the_background_are_read():
    image, mask = draw(punch(TEXT), card=YELLOW, digits=False)
    grey = (85, 117, 128)
    photo = place(image, mask, background=grey, noise=3, blur=0.8)
    # The card shades what is behind it, so its holes are much darker than the table.
    flat = place(*[np.where(mask[..., None] > 0, 255, 0).astype(np.uint8).repeat(3, axis=2), mask],
                 background=(255, 255, 255))
    photo[flat[..., 0] < 128] = (38, 57, 62)
    card = punchie.read(photo, orientation="normal")
    assert np.array_equal(card.punches, punch(TEXT))
    assert not card.uncertain_columns


@pytest.mark.parametrize("darkness", [0.6, 0.45, 0.3])
def test_a_few_holes_in_deep_shade_are_never_lost_silently(darkness):
    orange, teal = (80, 150, 235), (150, 140, 60)
    punches = punch("ABC 123 XYZ HELLO")
    image, mask = draw(punches, card=orange, background=teal)
    for row, column in np.argwhere(punches)[[3, 11]]:
        x, y = IBM80.column_centres()[column] * 200, IBM80.row_centres()[row] * 200
        hole = np.s_[round(y - 13):round(y + 13), round(x - 6):round(x + 6)]
        image[hole] = image[hole] * darkness
    card = punchie.read(place(image, mask, background=teal, blur=1, noise=3))
    wrong = np.flatnonzero((card.punches != punches).any(axis=0))
    assert set(wrong) <= set(card.uncertain_columns)
