"""Exceptions raised by Punchie."""


class PunchieError(Exception):
    """Base class for all Punchie errors."""


class ImageLoadError(PunchieError):
    """The image file is missing or cannot be decoded."""


class CardNotFoundError(PunchieError):
    """No plausible card outline was found in the image."""


class OrientationError(PunchieError):
    """The corner cut could not be identified."""
