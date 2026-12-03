"""CLI for SCOR/ATOMIX benchmark processing.

Usage:
    scor160-tpw l1-l2 data/*.nc       # L1->L2: section selection, despike, HP filter
    scor160-tpw l2-l3 data/*.nc       # L2->L3: wavenumber spectra (uses reference L2)
    scor160-tpw l1-l3 data/*.nc       # L1->L3: full pipeline through spectra
    scor160-tpw l3-l4 data/*.nc       # L3->L4: dissipation from spectra
    scor160-tpw l2-l4 data/*.nc       # L2->L4: spectra + dissipation
    scor160-tpw l1-l4 data/*.nc       # L1->L4: full pipeline
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from odas_tpw._version_info import add_version_argument


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for scor160-tpw."""
    parser = argparse.ArgumentParser(
        prog="scor160-tpw",
        description="SCOR/ATOMIX benchmark dataset processing",
    )
    add_version_argument(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    # --- l1-l2 ---
    p = sub.add_parser("l1-l2", help="L1->L2: section selection, despike, HP filter")
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--plot", action="store_true")

    # --- l2-l3 ---
    p = sub.add_parser("l2-l3", help="L2->L3: wavenumber spectra (reference L2 input)")
    p.add_argument("files", nargs="+", type=Path)

    # --- l1-l3 ---
    p = sub.add_parser("l1-l3", help="L1->L3: full pipeline through spectra")
    p.add_argument("files", nargs="+", type=Path)

    # --- l3-l4 ---
    p = sub.add_parser("l3-l4", help="L3->L4: dissipation from spectra")
    p.add_argument("files", nargs="+", type=Path)
    _add_isr_argument(p)

    # --- l2-l4 ---
    p = sub.add_parser("l2-l4", help="L2->L4: spectra + dissipation")
    p.add_argument("files", nargs="+", type=Path)
    _add_isr_argument(p)

    # --- l1-l4 ---
    p = sub.add_parser("l1-l4", help="L1->L4: full pipeline")
    p.add_argument("files", nargs="+", type=Path)
    _add_isr_argument(p)

    args = parser.parse_args(argv)

    dispatch = {
        "l1-l2": _cmd_l1_l2,
        "l2-l3": _cmd_l2_l3,
        "l1-l3": _cmd_l1_l3,
        "l3-l4": _cmd_l3_l4,
        "l2-l4": _cmd_l2_l4,
        "l1-l4": _cmd_l1_l4,
    }
    dispatch[args.command](args)


def _add_isr_argument(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--isr-log-bias-correction",
        action="store_true",
        help="remove the log bias of the inertial-subrange fit, as perturb and "
        "rsi-tpw do by default. Off here, because the ATOMIX reference values "
        "carry that bias: off compares like with like.",
    )


# ---------------------------------------------------------------------------
# Shared benchmark runner
# ---------------------------------------------------------------------------

# Level processing specs: (start, end, needs_plot)
_LEVEL_SPECS = {
    "l1-l2": {"levels": ["l2"]},
    "l2-l3": {"levels": ["l3"]},
    "l1-l3": {"levels": ["l2", "l3"]},
    "l3-l4": {"levels": ["l4"]},
    "l2-l4": {"levels": ["l3", "l4"]},
    "l1-l4": {"levels": ["l2", "l3", "l4"]},
}


def _run_benchmark(args: argparse.Namespace, levels: list[str]) -> None:
    """Run benchmark processing for the specified levels."""
    from odas_tpw.scor160.compare import (
        compare_l2,
        compare_l3,
        compare_l4,
        format_l2_report,
        format_l3_report,
        format_l4_report,
    )
    from odas_tpw.scor160.io import read_atomix
    from odas_tpw.scor160.l2 import process_l2
    from odas_tpw.scor160.l3 import process_l3
    from odas_tpw.scor160.l4 import process_l4

    for path in args.files:
        print(f"\nProcessing {path.name} ...")
        l1, l2_params, l2_ref, l3_params, l3_ref, l4_ref = read_atomix(path)

        if "l2" in levels:
            print(f"  L1: {l1.n_time} samples, {l1.n_shear} shear, {l1.n_vib} {l1.vib_type}")
            print(
                f"  Params: HP_cut={l2_params.HP_cut} Hz, despike_sh={l2_params.despike_sh}"
                f", speed_tau={l2_params.speed_tau} s"
                f", min_W={l2_params.profile_min_W} m/s"
            )
            l2_comp = process_l2(l1, l2_params)
            print()
            print(format_l2_report(compare_l2(l2_comp, l2_ref), filename=path.name))
            if getattr(args, "plot", False):
                _plot_l2(l1, l2_comp, l2_ref, path.stem)
        else:
            l2_comp = None

        if "l3" in levels:
            l2_input = l2_comp if l2_comp is not None else l2_ref
            if l2_comp is None:
                print(
                    f"  L2 ref: {l2_ref.shear.shape[1]} samples, "
                    f"{l2_ref.shear.shape[0]} shear, {l2_ref.vib.shape[0]} {l2_ref.vib_type}"
                )
                print(
                    f"  L3 params: fft={l3_params.fft_length}, diss={l3_params.diss_length}, "
                    f"overlap={l3_params.overlap}, goodman={l3_params.goodman}"
                )
            if l2_comp is not None:
                # The spectra are corrected for the high-pass at
                # l3_params.HP_cut, which must be the cutoff this run's L2
                # applied; the file's own attribute describes its L2.
                l3_params = replace(l3_params, HP_cut=l2_params.HP_cut)
            l3_comp = process_l3(l2_input, l1, l3_params)
            print()
            print(format_l3_report(compare_l3(l3_comp, l3_ref), filename=path.name))
        else:
            l3_comp = None

        if "l4" in levels:
            l3_input = l3_comp if l3_comp is not None else l3_ref
            if l3_comp is None:
                print(
                    f"  L3 ref: {l3_ref.n_spectra} spectra, "
                    f"{l3_ref.n_shear} shear, {l3_ref.n_wavenumber} wavenumbers"
                )
            # Use the dataset's own QC thresholds so the flag comparison
            # against the reference EPSI_FLAGS is like-for-like.
            from odas_tpw.scor160.io import read_l4_qc_limits

            qc = read_l4_qc_limits(path)
            # The reference values come from the ODAS inertial-subrange fit,
            # which carries its log bias, so the comparison is made in that
            # convention; --isr-log-bias-correction shows the production
            # default against the same reference.
            correct = bool(getattr(args, "isr_log_bias_correction", False))
            l4_comp = process_l4(
                l3_input,
                f_AA=l1.f_AA,
                num_ffts=2 * (l3_params.diss_length // l3_params.fft_length) - 1,
                n_v=l1.n_vib if l3_params.goodman else 0,
                fom_limit=qc["FOM_limit"],
                var_resolved_limit=qc["variance_resolved_limit"],
                despike_fraction_limit=qc["despike_shear_fraction_limit"],
                despike_passes_limit=int(qc["despike_shear_iterations_limit"]),
                diss_ratio_limit=qc["diss_ratio_limit"],
                diss_length_s=qc["diss_length_s"],
                isr_log_bias_correction=correct,
            )
            print()
            print(
                "  ISR log-bias correction: "
                + ("ON (production default)" if correct else "off (reference convention)")
            )
            print(format_l4_report(compare_l4(l4_comp, l4_ref), filename=path.name))


def _cmd_l1_l2(args: argparse.Namespace) -> None:
    _run_benchmark(args, ["l2"])


def _cmd_l2_l3(args: argparse.Namespace) -> None:
    _run_benchmark(args, ["l3"])


def _cmd_l1_l3(args: argparse.Namespace) -> None:
    _run_benchmark(args, ["l2", "l3"])


def _cmd_l3_l4(args: argparse.Namespace) -> None:
    _run_benchmark(args, ["l4"])


def _cmd_l2_l4(args: argparse.Namespace) -> None:
    _run_benchmark(args, ["l3", "l4"])


def _cmd_l1_l4(args: argparse.Namespace) -> None:
    _run_benchmark(args, ["l2", "l3", "l4"])


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _plot_l2(l1, l2_comp, l2_ref, title: str) -> None:
    """Plot L1 vs computed-L2 vs reference-L2 for visual inspection."""
    import matplotlib.pyplot as plt

    fs = l1.fs_fast
    t = np.arange(l1.n_time) / fs

    ref_sec = l2_ref.section_number
    sections = np.unique(ref_sec[ref_sec > 0])
    if len(sections) == 0:
        print("  No sections to plot.")
        return

    sec_mask = ref_sec == sections[0]
    idx = np.where(sec_mask)[0]
    t_sec = t[idx]

    n_sh = min(l1.n_shear, 2)
    n_vib = min(l1.n_vib, 2)
    n_rows = 1 + n_sh + n_vib

    _fig, axes = plt.subplots(n_rows, 1, figsize=(14, 3 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    ax = axes[0]
    ax.plot(t_sec, l2_ref.pspd_rel[idx], "b-", alpha=0.7, label="reference")
    ax.plot(t_sec, l2_comp.pspd_rel[idx], "r--", alpha=0.7, label="computed")
    ax.set_ylabel("W [m/s]")
    ax.legend(loc="upper right")
    ax.set_title(f"{title} -- Section {int(sections[0])}")

    for i in range(n_sh):
        ax = axes[1 + i]
        ax.plot(t_sec, l2_ref.shear[i, idx], "b-", alpha=0.5, lw=0.5, label="reference")
        ax.plot(t_sec, l2_comp.shear[i, idx], "r-", alpha=0.5, lw=0.5, label="computed")
        ax.set_ylabel(f"sh{i + 1} [s-1]")
        ax.legend(loc="upper right")

    for i in range(n_vib):
        ax = axes[1 + n_sh + i]
        ax.plot(t_sec, l2_ref.vib[i, idx], "b-", alpha=0.5, lw=0.5, label="reference")
        ax.plot(t_sec, l2_comp.vib[i, idx], "r-", alpha=0.5, lw=0.5, label="computed")
        label = "Acc" if l1.vib_type == "ACC" else "Vib"
        ax.set_ylabel(f"{label}{i + 1}")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time [s]")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
