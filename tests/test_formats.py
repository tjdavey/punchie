import pytest

from punchie.formats import get_format


def test_ibm80_grid_is_centred_on_the_card():
    card = get_format("ibm80")
    xs, ys = card.column_centres(), card.row_centres()
    assert len(xs) == 80 and len(ys) == 12
    assert xs[0] == pytest.approx(card.width - xs[-1], abs=0.001)
    assert ys[0] == pytest.approx(card.height - ys[-1], abs=0.001)


def test_unknown_format_is_rejected():
    with pytest.raises(ValueError, match="ibm80"):
        get_format("ibm96")
