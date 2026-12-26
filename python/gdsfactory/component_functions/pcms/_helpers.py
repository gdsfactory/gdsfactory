"""pcms._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from gdsfactory.component_functions import _geometry as geometry

# gdsfactory's `LINE_LENGTH` for the CD-SEM structures.
LINE_LENGTH = 420.0


_sequence = geometry.sequence


def nm_text(um: float) -> str:
    """A length in um as a whole number of nanometres, for a printed label.

    Rounded, not truncated: 0.3 + 3 * 0.01 is 0.32999..., a 330 nm line.
    """
    return str(round(um * 1e3))
