# punchie

Read IBM 80-column punched cards from scans and photos.

```python
import punchie

card = punchie.read("card.jpg")
card.text                       # 80 characters, or None for a binary card
card.encoding                   # the detected encoding, such as "ibm029"
card.possible_encodings         # others that fit too but give different text, or ()
card.punches                    # (12, 80) bool array, row 12 first
card.confidence                 # 80 values from 0 to 1
card.uncertain_columns          # column indexes to check by eye, from 0
card.aperture_columns           # columns covered by microfilm, or ()
card.decode(encoding="ibm026")  # decode again without the image
```

From the command line:

```bash
punchie card.jpg
punchie card.jpg --encoding ibm026 --output punches
punchie *.jpg --output json
```

Text and grids go to standard output. Warnings go to standard error and number
the columns from 1, as printed on the card. JSON numbers them from 0, like the
API. The exit status is 1 if any image could not be read.

## Encodings

Letters and digits are punched the same way in every encoding, but symbols are
not: one pattern is `%` on an IBM 029 keypunch and `(` on a 026. By default,
Punchie picks the encoding in which the symbols make most sense, and prefers
the commoner one, usually `ibm029`, if there is little to choose between them.
Any others that fit about as well are listed in `possible_encodings`, and the
command line prints a warning. If you know the encoding, pass `encoding` (or
`--encoding`), as a few symbols are often not enough to tell. The choices are in
`punchie.encodings.available()`.

A binary card, such as part of a compiled program, does not hold text. If many of
the punches make no sense in any encoding, `encoding` is `"binary"` and `text` is
`None`, and the command line prints the punches instead. Pass an encoding to
decode such a card anyway, or `binary` to treat any card this way.

## Aperture cards

Punchie detects the microfilm window of an aperture card. The columns it covers
are listed in `aperture_columns`, not `uncertain_columns`, and decode as blanks
unless there are punches above or below the window. Film that is nearly the same
colour as the card may not be detected.

## Taking a good image

- Show the whole card, with some background on every side. Corners, or one
  whole end, may be covered or out of the picture: columns with a hidden hole
  position are marked uncertain, and hidden positions read as unpunched. The end
  nearest the punches must be visible, or `CardNotFoundError` is raised.
- Use a background that contrasts with the card. Dark and plain is best.
- One card per image. If cards overlap, Punchie prefers one with a complete outline.
- In a cut-out image, transparent areas count as a black background.

Punchie works out which way up the card is from its corner cut, which it expects
at the top left of the printed side. For a card with no cut, or a cut elsewhere,
pass `orientation` (or `--orientation`): `normal`, `rotated`, `flipped` or
`flipped-rotated`.

Confidence is a ranking score, not a probability. So far it has been tuned on
generated images and 17 real cards.

Printed text and logos are ignored if they are paler or patchier than a hole.
Solid, even print as dark as the holes is usually marked uncertain, but a few such
marks can still be read as punches.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -n 4
```

To test real cards, see `tests/samples/README.md`.
