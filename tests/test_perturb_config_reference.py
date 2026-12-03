"""The perturb configuration reference and the ``perturb init`` template name every key.

A default that changes numbers and appears in neither place a user looks cannot
be found, let alone tuned: issue #284 (U7 F5) found ``top_trim``'s default-on
fall-rate residual, its 6 m window, and the ``bottom``/``anchor``/``bbl_*`` keys
missing from ``docs/perturb/configuration.md``, and ``gps.time_col`` documented
with a default the code does not have.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from odas_tpw.perturb.config import DEFAULTS, generate_template

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "perturb" / "configuration.md"

# Keys another change owns. `chi.spectral_qc` gets its reference row and its
# template key with the chi QC-conditioning fix of #284; drop it from both sets
# once that is merged.
PENDING_REFERENCE = {"chi.spectral_qc"}
# `files.config_dir` is stamped at load, never written by a user.
NOT_IN_TEMPLATE = {"chi.spectral_qc", "files.config_dir"}


def _reference_sections() -> dict[str, str]:
    """Body text of each ``### `section` `` block of the reference."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in REFERENCE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^### `(\w+)`", line)
        if m:
            current = m.group(1)
            sections[current] = []
        elif line.startswith("## "):
            current = None
        elif current is not None:
            sections[current].append(line)
    return {k: "\n".join(v) for k, v in sections.items()}


def _documented_keys(body: str) -> set[str]:
    """Backticked names in the first cell of every table row."""
    keys: set[str] = set()
    for row in re.findall(r"^\|([^|]*)\|", body, re.M):
        keys.update(re.findall(r"`(\w+)`", row))
    return keys


def _default_keys() -> list[tuple[str, str]]:
    return [(sec, key) for sec, d in DEFAULTS.items() if isinstance(d, dict) for key in d]


def test_reference_documents_every_default_key():
    sections = _reference_sections()
    missing = []
    for sec, key in _default_keys():
        if f"{sec}.{key}" in PENDING_REFERENCE:
            continue
        if key not in _documented_keys(sections.get(sec, "")):
            missing.append(f"{sec}.{key}")
    assert not missing, (
        "keys of perturb.config.DEFAULTS with no row in the matching section of "
        f"docs/perturb/configuration.md: {missing}"
    )


def test_reference_default_of_gps_time_col_is_the_codes():
    """The row said ``"t"``; the code default is null (source-dependent)."""
    assert DEFAULTS["gps"]["time_col"] is None
    body = _reference_sections()["gps"]
    row = next(ln for ln in body.splitlines() if ln.startswith("| `time_col`"))
    assert row.split("|")[3].strip() == "`null`"


def test_template_names_every_default_key(tmp_path):
    text = generate_template(tmp_path / "config.yaml").read_text(encoding="utf-8")
    # Section bodies: from a top-level "name:" line (commented out or not) to
    # the next one.
    bodies: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = re.match(r"^(?:# ?)?(\w+):\s*(?:#.*)?$", line)
        if m and m.group(1) in DEFAULTS:
            current = m.group(1)
            bodies[current] = []
        elif current is not None:
            bodies[current].append(line)
    missing = []
    for sec, key in _default_keys():
        if f"{sec}.{key}" in NOT_IN_TEMPLATE:
            continue
        body = "\n".join(bodies.get(sec, []))
        if not re.search(rf"^\s*(?:#\s*)?{re.escape(key)}:", body, re.M):
            missing.append(f"{sec}.{key}")
    assert not missing, f"DEFAULTS keys absent from the `perturb init` template: {missing}"


@pytest.mark.parametrize(
    "section, key",
    [
        ("files", "force"),
        ("hotel", "time_offset"),
        ("top_trim", "combine"),
        ("top_trim", "use_fall_rate_residual"),
        ("top_trim", "residual_smooth_m"),
        ("top_trim", "use_inclinometer"),
        ("top_trim", "incl_channel"),
        ("top_trim", "incl_threshold_deg"),
        ("top_trim", "incl_relax_deg"),
        ("top_trim", "incl_hold_m"),
        ("top_trim", "incl_margin_m"),
        ("epsilon", "bbl_diss_length"),
        ("epsilon", "bbl_overlap"),
        ("epsilon", "bbl_extent"),
        ("chi", "bbl_diss_length"),
        ("chi", "bbl_overlap"),
        ("chi", "bbl_extent"),
    ],
)
def test_template_value_of_an_added_key_is_the_default(tmp_path, section, key):
    """The keys #284 added to the template carry the code's default, uncommented."""
    path = generate_template(tmp_path / "config.yaml")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert loaded[section][key] == DEFAULTS[section][key]
