# Real card samples

Put each image in a folder named after its encoding, beside a text file with the
same name that holds the card's exact contents:

```
tests/samples/ibm029/deck-01.jpg
tests/samples/ibm029/deck-01.txt
```

Transcribe the punches by eye, not from Punchie's own output. The first character
is card column 1, so keep any leading blanks. Trailing blanks may be left out.
Include flat scans and handheld photos, then run:

```bash
.venv/bin/pytest tests/test_samples.py
```

For each card, this prints the transcription above the decoded text, with a mark
under each problem column:

- `!` wrong, with no warning (the test fails)
- `x` wrong, but marked uncertain
- `?` correct, but marked uncertain
- `#` covered by the film of an aperture card; leave these columns blank in the
  text file

Without a text file, it prints only the decoded text and skips the check. Don't
use `-n` here, because it hides the comparison.
