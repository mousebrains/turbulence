"""``window_diss_length`` fallbacks for products older than #284 M3."""

import numpy as np
import pytest
import xarray as xr

from odas_tpw.processing.probe_consistency import window_diss_length


def test_a_scalar_length_variable_is_read_when_there_is_no_per_window_one():
    ds = xr.Dataset(
        {"e": ("time", np.ones(3)), "diss_length": ((), 1536)},
        attrs={"diss_length": 999},  # the variable comes first
    )
    length = window_diss_length(ds, default=512.0)
    assert length == 1536.0 and isinstance(length, float)


def test_no_length_anywhere_falls_back_to_the_default():
    ds = xr.Dataset({"e": ("time", np.ones(3))})
    length = window_diss_length(ds, default=512)
    assert length == 512.0 and isinstance(length, float)
    with pytest.raises(KeyError, match="diss_length"):
        window_diss_length(ds)
