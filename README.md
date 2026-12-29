# punchie

Read IBM 80-column punched cards from scans and photos.

```python
import punchie

card = punchie.read("card.jpg")
card.text                       # 80 characters, IBM 029 by default
card.punches                    # (12, 80) bool array, row 12 first
card.confidence                 # 80 values from 0 to 1
card.uncertain_columns          # column indexes to check by eye, from 0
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

## Taking a good image

- Show the whole card, with some background on every side.
- Use a background that contrasts with the card. Dark and plain is best.
- One card per image.

Punchie works out which way up the card is from its corner cut, which it expects
at the top left of the printed side. For a card with no cut, or a cut elsewhere,
pass `orientation` (or `--orientation`): `normal`, `rotated`, `flipped` or
`flipped-rotated`.

Confidence is a ranking score, not a probability. So far it has been tuned only
on generated images.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -n 4
```

To test real cards, see `tests/samples/README.md`.
