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

# No key is exempt from the reference.
PENDING_REFERENCE: set[str] = set()
# `files.config_dir` is stamped at load, never written by a user.
NOT_IN_TEMPLATE = {"files.config_dir"}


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


# Rows whose Default cell is not a value: `hotel.max_gap` is required and has
# no default to state.
NO_STATED_DEFAULT = {"hotel.max_gap"}
# Sections whose table has no Default column (key | type | description).
NO_DEFAULT_COLUMN = {"netcdf"}


def _same(doc: object, code: object) -> bool:
    """Equal, and a bool only ever equal to a bool (YAML's 1 is not true)."""
    if isinstance(doc, bool) or isinstance(code, bool):
        return isinstance(doc, bool) and isinstance(code, bool) and doc == code
    return doc == code


def _stated_defaults(sections: dict[str, str]) -> dict[str, str]:
    """``section.key`` -> the text of its Default cell, for one-key rows."""
    stated: dict[str, str] = {}
    for sec, body in sections.items():
        for line in body.splitlines():
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            if len(cells) < 4:
                continue
            m = re.fullmatch(r"`(\w+)`", cells[0])
            if m and m.group(1) in DEFAULTS.get(sec, {}):
                stated.setdefault(f"{sec}.{m.group(1)}", cells[2])
    return stated


def _default_mismatches(sections: dict[str, str]) -> tuple[list[str], list[str]]:
    """(rows whose stated default is not the code's, keys that were not compared)."""
    stated = _stated_defaults(sections)
    wrong: list[str] = []
    unchecked: list[str] = []
    for sec, key in _default_keys():
        name = f"{sec}.{key}"
        code = DEFAULTS[sec][key]
        cell = stated.get(name)
        m = re.fullmatch(r"`([^`]*)`", cell) if cell is not None else None
        if m is None:
            unchecked.append(name)
            continue
        text = m.group(1)
        if text.endswith("…"):
            # A truncated number (`2.7718…`): the digits shown must be the code's.
            if not repr(code).startswith(text[:-1]):
                wrong.append(f"{name}: documented {text}, code {code!r}")
            continue
        doc = yaml.safe_load(text)
        if isinstance(doc, str) and not text.startswith(('"', "'")):
            # YAML 1.1 reads a bare `1e-13` as a string.
            try:
                doc = float(doc)
            except ValueError:
                wrong.append(f"{name}: documented default {text} is not a value")
                continue
        if not _same(doc, code):
            wrong.append(f"{name}: documented {text}, code {code!r}")
    return wrong, unchecked


def test_reference_states_the_codes_default_for_every_key():
    """Every row with a Default cell states the default the code has."""
    wrong, unchecked = _default_mismatches(_reference_sections())
    assert not wrong, f"docs/perturb/configuration.md states a default the code lacks: {wrong}"
    allowed = NO_STATED_DEFAULT | {
        f"{sec}.{key}" for sec, key in _default_keys() if sec in NO_DEFAULT_COLUMN
    }
    assert set(unchecked) == allowed, (
        "keys whose documented default could not be compared with the code "
        f"(no one-key row with a backticked Default cell): {sorted(set(unchecked) - allowed)}; "
        f"allow-listed but now comparable: {sorted(allowed - set(unchecked))}"
    )


def test_a_wrong_documented_default_is_caught():
    """The comparison is not vacuous: a changed cell, a bool as 1, a lost row."""
    sections = _reference_sections()
    row = "| `time_col` | string | `null` |"
    assert row in sections["gps"]
    wrong, _ = _default_mismatches(
        {**sections, "gps": sections["gps"].replace(row, '| `time_col` | string | `"t"` |')}
    )
    assert [w.split(":")[0] for w in wrong] == ["gps.time_col"]
    row = "| `spectral_qc` | bool | `true` |"
    assert row in sections["chi"]
    wrong, _ = _default_mismatches(
        {**sections, "chi": sections["chi"].replace(row, "| `spectral_qc` | bool | `1` |")}
    )
    assert [w.split(":")[0] for w in wrong] == ["chi.spectral_qc"]
    _, unchecked = _default_mismatches(
        {**sections, "chi": sections["chi"].replace(row, "| `spectral_qc` | bool | on |")}
    )
    assert "chi.spectral_qc" in unchecked


def test_no_default_is_a_nested_mapping_with_keys():
    """Nested keys would need their own rows; today no default has any.

    The user-keyed mappings (``hotel.channels``, ``qc.rules``, ...) default to
    empty, so the per-key checks above cover every default there is.
    """
    nested = [
        f"{sec}.{key}" for sec, key in _default_keys()
        if isinstance(DEFAULTS[sec][key], dict) and DEFAULTS[sec][key]
    ]
    assert not nested, f"defaults with nested keys the reference tests do not walk: {nested}"


def _template_problems(text: str) -> list[str]:
    """Default keys the template does not carry as a live key with the default.

    The template is parsed as YAML, so only a real ``key: value`` line counts:
    a comment that happens to read ``# key: ...`` does not, and neither does a
    key under the wrong section.
    """
    loaded = yaml.safe_load(text) or {}
    problems = []
    for sec, key in _default_keys():
        if f"{sec}.{key}" in NOT_IN_TEMPLATE:
            continue
        section = loaded.get(sec)
        if not isinstance(section, dict) or key not in section:
            problems.append(f"{sec}.{key}: absent")
        elif not _same(section[key], DEFAULTS[sec][key]):
            problems.append(f"{sec}.{key}: {section[key]!r}, default {DEFAULTS[sec][key]!r}")
    return problems


def test_template_names_every_default_key(tmp_path):
    text = generate_template(tmp_path / "config.yaml").read_text(encoding="utf-8")
    problems = _template_problems(text)
    assert not problems, (
        f"DEFAULTS keys absent from the `perturb init` template, or off their default: {problems}"
    )


def test_a_template_key_in_prose_only_is_caught(tmp_path):
    """A key that survives only inside a comment, or with another value, fails."""
    text = generate_template(tmp_path / "config.yaml").read_text(encoding="utf-8")
    line = "  spectral_qc: true       # Soft spectral QC on chiMean"
    assert text.count(line) == 1
    prose = text.replace(line, "  # spectral_qc: true is the default soft QC on chiMean")
    assert _template_problems(prose) == ["chi.spectral_qc: absent"]
    changed = text.replace(line, "  spectral_qc: false      # Soft spectral QC on chiMean")
    assert _template_problems(changed) == ["chi.spectral_qc: False, default True"]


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
