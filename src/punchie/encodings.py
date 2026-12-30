"""Card character encodings.

A column is a 12-bit integer. Row 12 is bit 11, row 11 is bit 10, row 0 is
bit 9, and rows 1 to 9 are bits 8 to 0.
"""

from collections.abc import Iterable

import numpy as np

UNKNOWN = "\ufffd"
BINARY = "binary"  # stands in for an encoding on a card that does not hold text

_ROW_BITS = {"12": 1 << 11, "11": 1 << 10, "0": 1 << 9}
_ROW_BITS.update({str(n): 1 << (9 - n) for n in range(1, 10)})


def pattern(holes: str) -> int:
    """Convert hyphenated rows such as "12-8-3" to a column value."""
    value = 0
    for row in holes.split("-") if holes else ():
        value |= _ROW_BITS[row]
    return value


def _common() -> dict[int, str]:
    """Blank, digits and capital letters, shared by every encoding."""
    table = {0: " "}
    for digit in "0123456789":
        table[pattern(digit)] = digit
    for zone, first, letters in (
        ("12", 1, "ABCDEFGHI"),
        ("11", 1, "JKLMNOPQR"),
        ("0", 2, "STUVWXYZ"),
    ):
        for digit, letter in enumerate(letters, first):
            table[pattern(f"{zone}-{digit}")] = letter
    table[pattern("0-1")] = "/"
    return table


def _bcd(
    top: str, eights: str, twelves: str, elevens: str, zeros: str,
    twelve_zero: str = "", eleven_zero: str = "",
) -> dict[int, str]:
    """Build a keypunch-style table.

    `top` is the character for a lone 12 punch. The next four arguments are the
    characters for 8-2 to 8-7 with no zone, then zones 12, 11 and 0. "~" marks
    an unassigned pattern; no table built here contains a real tilde.
    """
    table = _common()
    table[pattern("12")] = top
    table[pattern("11")] = "-"
    for zone, characters in (("", eights), ("12-", twelves), ("11-", elevens), ("0-", zeros)):
        for digit, character in enumerate(characters, 2):
            if character != "~":
                table[pattern(f"{zone}8-{digit}")] = character
    if twelve_zero:
        table[pattern("12-0")] = twelve_zero
    if eleven_zero:
        table[pattern("11-0")] = eleven_zero
    return table


def _ebcdic() -> dict[int, str]:
    """FIPS 14 Table B1, with characters from code page 037."""
    upper = ["12-9", "11-9", "0-9", "9", "12-0-9", "12-11-9", "11-0-9", "12-11-0-9",
             "12-0", "12-11", "11-0", "12-11-0", "12", "11", "0", ""]
    lower = ["12-9", "11-9", "0-9", "9", "12", "11", "0", "",
             "12-0", "12-11", "11-0", "12-11-0", "12-0-9", "12-11-9", "11-0-9", "12-11-0-9"]
    exceptions = {
        0x00: "12-0-9-8-1", 0x10: "12-11-9-8-1", 0x20: "11-0-9-8-1", 0x30: "12-11-0-9-8-1",
        0x40: "", 0x50: "12", 0x60: "11", 0x70: "12-11-0",
        0xC0: "12-0", 0xD0: "11-0", 0xE0: "0-8-2", 0xF0: "0",
        0x61: "0-1", 0xE1: "11-0-9-1", 0x6A: "12-11",
    }
    table = {}
    for code in range(256):
        high, low = divmod(code, 16)
        if code in exceptions:
            holes = exceptions[code]
        else:
            last_upper_row = 8 if high < 8 else 9
            zone = upper[high] if low <= last_upper_row else lower[high]
            if low == 0 or (low == 9 and high < 8):
                digits = "8-1"
            elif low <= 9:
                digits = str(low)
            else:
                digits = f"8-{low - 8}"
            holes = f"{zone}-{digits}" if zone else digits
        table[pattern(holes)] = bytes([code]).decode("cp037")
    return table


# FIPS 14 Table 1, columns 0 to 7. One row per 16 ASCII codes; "." is no punch.
_ASCII_HOLES = """
12-0-9-8-1 12-9-1 12-9-2 12-9-3 9-7 0-9-8-5 0-9-8-6 0-9-8-7
11-9-6 12-9-5 0-9-5 12-9-8-3 12-9-8-4 12-9-8-5 12-9-8-6 12-9-8-7
12-11-9-8-1 11-9-1 11-9-2 11-9-3 9-8-4 9-8-5 9-2 0-9-6
11-9-8 11-9-8-1 9-8-7 0-9-7 11-9-8-4 11-9-8-5 11-9-8-6 11-9-8-7
. 12-8-7 8-7 8-3 11-8-3 0-8-4 12 8-5
12-8-5 11-8-5 11-8-4 12-8-6 0-8-3 11 12-8-3 0-1
0 1 2 3 4 5 6 7 8 9 8-2 11-8-6 12-8-4 8-6 0-8-6 0-8-7
8-4 12-1 12-2 12-3 12-4 12-5 12-6 12-7 12-8 12-9 11-1 11-2 11-3 11-4 11-5 11-6
11-7 11-8 11-9 0-2 0-3 0-4 0-5 0-6 0-7 0-8 0-9 12-8-2 0-8-2 11-8-2 11-8-7 0-8-5
8-1 12-0-1 12-0-2 12-0-3 12-0-4 12-0-5 12-0-6 12-0-7
12-0-8 12-0-9 12-11-1 12-11-2 12-11-3 12-11-4 12-11-5 12-11-6
12-11-7 12-11-8 12-11-9 11-0-2 11-0-3 11-0-4 11-0-5 11-0-6
11-0-7 11-0-8 11-0-9 12-0 12-11 11-0 11-0-1 12-9-7
""".split()


def _ascii() -> dict[int, str]:
    return {
        pattern("" if holes == "." else holes): chr(code)
        for code, holes in enumerate(_ASCII_HOLES)
    }


# Symbols without an ASCII form use these Unicode characters:
#   ⌑ lozenge, ␢ substitute blank, √ tape mark, ⯒ group mark, Δ mode change,
#   ⧧ record mark, ˅ word separator, ⧻ segment mark, ⏨ subscript ten
_TABLES: dict[str, dict[int, str]] = {
    # IBM keypunches. The 029 has no printed character for 0-8-2.
    "ibm029": _bcd("&", ":#@'=\"", "¢.<(+|", "!$*);¬", "~,%_>?"),
    "ibm026": _bcd("+", "~='~~~", "~.)~~~", "~$*~~~", "~,(~~~"),
    "ibm026-commercial": _bcd("&", "~#@~~~", "~.⌑~~~", "~$*~~~", "~,%~~~"),
    # IBM computers. These use 12-0 and 11-0 in place of 12-8-2 and 11-8-2.
    "ibm7040-report": _bcd("&", "␢#@'>√", "~.⌑[<⯒", "~$*];Δ", "⧧,%˅\\⧻", "?", "!"),
    "ibm7040-program": _bcd("+", "␢=':>√", "~.)[<⯒", "~$*];Δ", "⧧,(˅\\⧻", "?", "!"),
    "ibm1401": _bcd("&", "␢#@:>√", "~.⌑(<⯒", "~$*);Δ", "⧧,%='\"", "?", "!"),
    "ebcdic": _ebcdic(),
    "ascii": _ascii(),
}


def available() -> tuple[str, ...]:
    """Return the names of all supported encodings."""
    return tuple(_TABLES)


def get_table(name: str) -> dict[int, str]:
    """Return a copy of the column-value-to-character table."""
    try:
        return dict(_TABLES[name])
    except KeyError:
        known = ", ".join(_TABLES)
        raise ValueError(f"unknown encoding {name!r}; expected one of: {known}") from None


def decode(punches: np.ndarray, encoding: str = "ibm029") -> str:
    """Decode a (12, n) boolean array, ordered from row 12 down to row 9."""
    table = get_table(encoding)
    punches = np.asarray(punches, dtype=bool)
    if punches.ndim != 2 or punches.shape[0] != 12:
        raise ValueError(f"punches must have shape (12, n), not {punches.shape}")
    weights = 1 << np.arange(11, -1, -1)
    return "".join(table.get(int(value), UNKNOWN) for value in weights @ punches)


# The rest of this file guesses which encoding a card was punched in. A misfit is
# roughly how unlikely a reading is, so lower is better.

# How rare each encoding is, to choose between readings that make equal sense.
_RARITY = {"ibm029": 0, "ibm026": 1, "ibm026-commercial": 1.5, "ebcdic": 1.5, "ascii": 2,
           "ibm1401": 3, "ibm7040-report": 4, "ibm7040-program": 4}
# How unusual each symbol is on a card. Any that is not listed makes no sense in text.
_UNUSUAL = {
    **dict.fromkeys(" .,-/()=+*$'&", 0),
    **dict.fromkeys('#%":;?!_{}', 1),
    **dict.fromkeys("@<>[]|¬¢\\^`~⌑", 2),
}
_SENSELESS = 4
_MAX_UNUSUAL = 3  # a card may show a whole character set, unusual symbols and all
# A card is binary if, in every encoding, at least this many different patterns and
# this share of the punched columns are senseless.
_BINARY_PATTERNS = 3
_BINARY_SHARE = 0.25
_DOUBT = 2.5  # encodings closer than this to the best are possible too


def detect(punches: np.ndarray, uncertain: Iterable[int] = ()) -> tuple[str, ...]:
    """Return the likeliest encoding, then any others that fit about as well.

    Uncertain columns are ignored. Of encodings that read the rest as the same text,
    only the commonest is returned. For a card that makes no sense in any encoding,
    return only BINARY.
    """
    clear = np.delete(np.asarray(punches, dtype=bool), list(uncertain), axis=1)
    clear = clear[:, clear.any(axis=0)]
    different = np.unique(clear, axis=1)
    if all(_senseless(decode(different, name)) >= _BINARY_PATTERNS
           and _senseless(decode(clear, name)) >= _BINARY_SHARE * clear.shape[1]
           for name in _TABLES):
        return (BINARY,)
    misfits = {}
    for name in sorted(_TABLES, key=_RARITY.get):
        text = decode(clear, name)
        if text not in misfits:
            misfits[text] = _RARITY[name] + _misfit(text, decode(different, name)), name
    ranked = sorted(misfits.values(), key=lambda entry: entry[0])
    return tuple(name for misfit, name in ranked if misfit < ranked[0][0] + _DOUBT)


def _misfit(text: str, characters: str) -> float:
    """Judge a text, given also the character for each different pattern in it."""
    unusual = min(sum(_UNUSUAL.get(c, 0) for c in characters), _MAX_UNUSUAL)
    return _senseless(characters) * _SENSELESS + unusual + _brackets(text)


def _senseless(text: str) -> int:
    return sum(c not in _UNUSUAL and not (c.isascii() and c.isalnum()) for c in text)


def _brackets(text: str) -> int:
    """Return -1 if the text has brackets that pair up, or 2 if they do not."""
    if "(" not in text and ")" not in text:
        return 0
    depths = np.cumsum([(c == "(") - (c == ")") for c in text])
    return -1 if depths.min() >= 0 and depths[-1] == 0 else 2
