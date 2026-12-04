"""Make tests/data/chi_gate_main_bdeeba5_SN479_0006.npz.

What main bdeeba5 (before chi.spectral_qc_criterion) computed for
tests/data/SN479_0006.p through perturb: chiMean, the QC flags and the mixing
coefficients, Method 1 and Method 2, on the configuration of
tests/test_chi_resolved_variance_gate.py::TestRealFile. Run it against THAT
commit's sources, e.g. a `git archive bdeeba5 | tar -x -C <dir>`:

    PYTHONPATH=<dir>/src python tests/data/make_chi_gate_main_fixture.py \
        tests/data/SN479_0006.p tests/data/chi_gate_main_bdeeba5_SN479_0006.npz
"""
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

import odas_tpw
from odas_tpw.perturb import pipeline as pl

SN, out = Path(sys.argv[1]), sys.argv[2]
VARS = ("chiMean", "chiQCFallback", "chiQCFallbackReason", "K_T", "Gamma", "K_rho", "mixing_flag")
ref = {}
for label, chi in (("m1", {}), ("m2", {"use_epsilon": False})):
    root = Path(tempfile.mkdtemp())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oc = pl.run_pipeline({
            "files": {"p_file_root": str(SN.parent), "output_root": str(root),
                      "trim": False, "merge": False},
            "chi": {"enable": True, **chi}, "ctd": {"enable": False},
            "parallel": {"jobs": 1}}, p_files=[SN])
    assert oc.ok
    (path,) = sorted((root / "chi_00").glob("*.nc"))
    with xr.open_dataset(path, decode_times=False) as ds:
        assert ds.attrs["chi_method"] == ("epsilon" if label == "m1" else "fit")
        for v in VARS:
            ref[f"{label}_{v}"] = ds[v].values
np.savez_compressed(out, source=np.array("main bdeeba5"), **ref)
print("code:", odas_tpw.__file__)
print({k: (v.shape, v.dtype) for k, v in ref.items()})
