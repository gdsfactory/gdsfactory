"""pcms._helpers: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf


from gdsfactory.component_functions import _geometry as geometry

# gdsfactory's `LINE_LENGTH` for the CD-SEM structures.
LINE_LENGTH = 420.0


_sequence = geometry.sequence
