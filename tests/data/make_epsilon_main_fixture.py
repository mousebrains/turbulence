"""Make epsilon_main_27aeaa1_SN479_0006.npz, the reference of
tests/test_issue284_epsilon.py::TestE10Model::test_older_products_are_reproducible.

It holds what the estimator gave BEFORE issue #284 (origin/main 27aeaa1), so it
must be run with that code, not with a checkout that has the new options:

    git worktree add /tmp/main-27aeaa1 27aeaa1
    PYTHONPATH=/tmp/main-27aeaa1/src python tests/data/make_epsilon_main_fixture.py \
        tests/data/SN479_0006.p tests/data/epsilon_main_27aeaa1_SN479_0006.npz

The script refuses to run on code that has the options.  There is no reason to
regenerate the file: it pins a past behavior.
"""

import inspect
import sys
import warnings

import numpy as np

from odas_tpw.rsi.dissipation import _compute_epsilon
from odas_tpw.scor160.l4 import _estimate_epsilon
from odas_tpw.scor160.nasmyth import nasmyth

if "e10_model" in inspect.signature(_estimate_epsilon).parameters:
    sys.exit("this is not the pre-#284 estimator: run it on 27aeaa1 (see the docstring)")

out = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dss = _compute_epsilon(sys.argv[1], fft_length=512)
for name in ("epsilon", "method", "K_max", "fom", "FM", "mad", "var_resolved"):
    out[f"file_{name}"] = np.concatenate([d[name].values for d in dss], axis=1)

# Deterministic synthetic spectra: Nasmyth times a closed-form ripple (no RNG
# stream to depend on), both sides of the old and the new switch.
rows, cases = [], []
for nu in (0.85e-6, 1.35e-6, 1.83e-6):
    for eps in (1e-9, 1e-7, 5e-6, 1.2e-5, 2.2e-5, 4e-5, 1e-3):
        K = np.arange(513) * 512.0 / 1024 / 0.7
        spec = np.zeros_like(K)
        spec[1:] = nasmyth(eps, nu, K[1:])
        spec *= np.exp(0.35 * np.sin(1.7 * np.arange(K.size)))
        r = _estimate_epsilon(K, spec, nu, 0.9 * 98.0 / 0.7, 3, num_ffts=5, n_v=2)
        cases.append((eps, nu))
        rows.append([float(r[i]) for i in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10)])
out["synth_cases"] = np.array(cases)
out["synth_out"] = np.array(rows)
np.savez_compressed(sys.argv[2], **out)
print({k: v.shape for k, v in out.items()}, "methods", out["synth_out"][:, 3])
