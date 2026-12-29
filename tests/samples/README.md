# Real card samples

Put each image in a folder named after its encoding, beside a text file with the
same name that holds the card's exact contents:

```
tests/samples/ibm029/deck-01.jpg
tests/samples/ibm029/deck-01.txt
```

Transcribe the punches by eye, not from Punchie's own output. Trailing blanks
may be left out. Include flat scans and handheld photos, then run:

```bash
.venv/bin/pytest tests/test_samples.py -s
```

This prints the accuracy for each card, and fails if a wrong column was not
marked uncertain.
