import pytest
import pytest as _pytest


import pandas as pd

import gdsfactory as gf

try:
    from gdsfactory.samples.sample_reticle import sample_reticle
except Exception:  # gdsfactory10 does not carry it
    sample_reticle = None


@pytest.mark.decided("needs `gdsfactory.samples`, a docs-only module")
def test_write_test_manifest() -> None:
    c = sample_reticle()
    gdspath = c.write_gds()
    csvpath = gdspath.with_suffix(".csv")
    gf.labels.write_test_manifest(component=c, csvpath=csvpath)
    df = pd.read_csv(csvpath)
    assert len(df) == 27
