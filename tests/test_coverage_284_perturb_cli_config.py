# Dec-2026, Claude and Pat Welch, pat@mousebrains.com
"""Branches of the issue-#284 H7 `perturb bin` / `perturb combo` lookup that no
other test reaches: a directory's stored code fingerprint, a configuration
with a single reading, and stages whose inputs bin to nothing."""

import json

import numpy as np
import pytest
import xarray as xr

from odas_tpw.perturb import cli
from odas_tpw.perturb.cli import _load_and_merge, main

# ---------------------------------------------------------------------------
# _stored_engine
# ---------------------------------------------------------------------------


class TestStoredEngine:
    def test_no_signature_file_is_none(self, tmp_path):
        (tmp_path / "binned.nc").write_text("", encoding="utf-8")
        assert cli._stored_engine(tmp_path) is None

    @pytest.mark.parametrize("body", ["{not json", "[1, 2]", ""])
    def test_an_unreadable_signature_is_none(self, tmp_path, body):
        # Not JSON (ValueError), or JSON without .get (AttributeError).
        (tmp_path / ".params_sha256_abc").write_text(body, encoding="utf-8")
        assert cli._stored_engine(tmp_path) is None

    def test_the_fingerprint_of_a_readable_signature(self, tmp_path):
        (tmp_path / ".params_sha256_abc").write_text(
            json.dumps({"chi": {}, "_engine": {"fingerprint": "f00d"}}), encoding="utf-8"
        )
        assert cli._stored_engine(tmp_path) == "f00d"
        (tmp_path / ".params_sha256_abc").write_text(json.dumps({"chi": {}}), encoding="utf-8")
        assert cli._stored_engine(tmp_path) is None


# ---------------------------------------------------------------------------
# _resolve_upstream_dirs: with files.trim and files.merge false there is one reading
# ---------------------------------------------------------------------------


def _refusal(tmp_path, capsys, files):
    with pytest.raises(SystemExit) as exc:
        cli._resolve_upstream_dirs(
            "bin", {"files": files}, tmp_path, ("profiles",), "Run `perturb run`"
        )
    assert exc.value.code == 1
    return capsys.readouterr().err


def test_without_trim_or_merge_only_the_given_reading_is_tried(tmp_path, capsys):
    err = _refusal(tmp_path, capsys, {"trim": False, "merge": False})
    assert "configuration as given (what `perturb run` writes):" in err
    assert "with files.trim/merge false" not in err
    assert err.count("profiles: no profiles_NN directory at all") == 1
    # With trim on (the default) the standalone reading is listed beside it.
    err = _refusal(tmp_path, capsys, {"trim": True, "merge": False})
    assert "configuration with files.trim/merge false" in err
    assert err.count("profiles: no profiles_NN directory at all") == 2


# ---------------------------------------------------------------------------
# _cmd_bin / _cmd_combo: inputs that bin to nothing write no product
# ---------------------------------------------------------------------------


def test_stages_that_bin_to_nothing_write_no_binned_or_combo_file(tmp_path, capsys):
    from odas_tpw.perturb.pipeline import _setup_output_dirs

    root = tmp_path / "out"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("chi:\n  enable: true\nctd:\n  enable: false\n", encoding="utf-8")
    config = _load_and_merge(str(cfg))
    config.setdefault("files", {})["output_root"] = str(root)
    dirs = _setup_output_dirs(config)
    # Every input's depth is NaN: there is no depth range, so each binner
    # returns an empty dataset.
    for stage, var in (("profiles", "T1"), ("diss", "epsilonMean"), ("chi", "chiMean")):
        xr.Dataset(
            {"depth": ("time", np.full(4, np.nan)), var: ("time", np.ones(4))},
            coords={"time": np.arange(4.0)},
        ).to_netcdf(dirs[stage] / "p001.nc")

    main(["bin", "-c", str(cfg), "-o", str(root)])
    out = capsys.readouterr().out
    for stage in ("profiles", "diss", "chi"):
        assert f"Binning {stage} from" in out
    assert "Binning complete." in out
    binned = {stage: sorted(root.glob(f"{stage}_binned_[0-9][0-9]")) for stage in
              ("profiles", "diss", "chi")}
    for stage, found in binned.items():
        assert len(found) == 1, stage  # the directory is resolved ...
        assert not (found[0] / "binned.nc").exists(), stage  # ... and left without a product

    # combo then finds those (signed, empty) binned directories and has
    # nothing to assemble from any of them.
    main(["combo", "-c", str(cfg), "-o", str(root)])
    out = capsys.readouterr().out
    assert "Wrote" not in out
    assert "Combo assembly complete." in out
    for name in ("combo", "diss_combo", "chi_combo"):
        found = sorted(root.glob(f"{name}_[0-9][0-9]"))
        assert len(found) == 1, name
        assert not list(found[0].glob("*.nc")), name
