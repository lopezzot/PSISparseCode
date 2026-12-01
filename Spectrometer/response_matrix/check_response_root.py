#!/usr/bin/env python3
"""Validate a Geant4 monoenergetic-response ROOT file.

The script checks the ntuple structure, number of events, monoenergetic truth,
primary multiplicity, layer-vector dimensions, and consistency of the stored
energy information. It does not calculate the response matrix; that is done by
BuildResponseMatrix.C.

Example:
    python check_response_root.py response_matrix.root
    python check_response_root.py response_matrix.root --events-per-energy 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

try:
    import awkward as ak
    import numpy as np
    import uproot
except ImportError as exc:  # pragma: no cover - gives a clear installation hint
    raise SystemExit(
        "Required packages are missing. Install them with: "
        "python -m pip install numpy uproot awkward"
    ) from exc


# These constants must match SimulationConfig.hh.
ENERGY_MIN_MEV = 0.1
ENERGY_MAX_MEV = 500.0
N_ENERGY_BINS = 50
N_LAYERS = 180
N_PRIMARY_GAMMAS = 10_000

TREE_NAME = "LayerSignals"
REQUIRED_BRANCHES = (
    "event",
    "n_primary_gammas",
    "total_primary_energy_MeV",
    "generated_mean_MeV",
    "generated_sigma_MeV",
    "layer_edep_MeV",
    "gamma_spectrum",
)


def find_tree(root_file: uproot.ReadOnlyFile, requested_name: str) -> Any:
    """Find the requested TTree, including when it is inside a ROOT directory."""
    try:
        obj = root_file[requested_name]
        if hasattr(obj, "num_entries"):
            return obj
    except KeyError:
        pass

    # Search recursively through ROOT directories as a fallback.
    for key, classname in root_file.classnames(recursive=True).items():
        if classname.startswith("TTree"):
            clean_key = key.split(";")[0]
            if clean_key.rsplit("/", 1)[-1] == requested_name:
                return root_file[clean_key]

    raise KeyError(
        f"Could not find TTree '{requested_name}'. Top-level keys: {root_file.keys()}"
    )


def to_2d_float_array(branch_array: Any, branch_name: str) -> np.ndarray:
    """Convert a ROOT vector branch to a regular 2D NumPy array."""
    values = ak.to_list(branch_array)
    try:
        result = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Branch '{branch_name}' is not a regular numeric vector branch"
        ) from exc

    if result.ndim != 2:
        raise ValueError(
            f"Branch '{branch_name}' must have two dimensions (events, vector elements); "
            f"found shape {result.shape}"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check a Geant4 monoenergetic-response ROOT dataset."
    )
    parser.add_argument(
        "root_file",
        nargs="?",
        default="response_matrix.root",
        help="Input ROOT file (default: response_matrix.root)",
    )
    parser.add_argument(
        "--tree",
        default=TREE_NAME,
        help=f"TTree name (default: {TREE_NAME})",
    )
    parser.add_argument(
        "--events-per-energy",
        type=int,
        default=10,
        help="Expected number of pulses per energy; use 0 to skip this check (default: 10)",
    )
    parser.add_argument(
        "--allow-missing-energies",
        action="store_true",
        help="Do not fail if some of the 50 configured energy points are missing",
    )
    args = parser.parse_args()

    path = Path(args.root_file)
    if not path.is_file():
        print(f"ERROR: ROOT file not found: {path}", file=sys.stderr)
        return 2

    print("=" * 78)
    print("GEANT4 MONOENERGETIC RESPONSE DATASET CHECK")
    print("=" * 78)
    print(f"Input file : {path.resolve()}")
    print(f"Tree       : {args.tree}")

    errors: list[str] = []
    try:
        with uproot.open(path) as root_file:
            tree = find_tree(root_file, args.tree)
            available_branches = set(tree.keys())
            missing = [
                name for name in REQUIRED_BRANCHES if name not in available_branches
            ]
            if missing:
                raise KeyError(
                    "Missing required branches: "
                    + ", ".join(missing)
                    + ". Available branches: "
                    + ", ".join(sorted(available_branches))
                )

            print(f"Entries    : {tree.num_entries}")
            if tree.num_entries == 0:
                raise ValueError("The TTree contains no entries")

            arrays = tree.arrays(list(REQUIRED_BRANCHES), library="ak")

            event_id = np.asarray(ak.to_numpy(arrays["event"]), dtype=np.int64)
            n_primary = np.asarray(
                ak.to_numpy(arrays["n_primary_gammas"]), dtype=np.int64
            )
            total_primary_energy = np.asarray(
                ak.to_numpy(arrays["total_primary_energy_MeV"]), dtype=np.float64
            )
            generated_mean = np.asarray(
                ak.to_numpy(arrays["generated_mean_MeV"]), dtype=np.float64
            )
            generated_sigma = np.asarray(
                ak.to_numpy(arrays["generated_sigma_MeV"]), dtype=np.float64
            )
            layer_edep = to_2d_float_array(arrays["layer_edep_MeV"], "layer_edep_MeV")
            gamma_spectrum = to_2d_float_array(
                arrays["gamma_spectrum"], "gamma_spectrum"
            )

    except Exception as exc:
        print(f"ERROR: Could not read/validate ROOT file: {exc}", file=sys.stderr)
        return 2

    n_events = len(event_id)

    # Stop before indexing arrays if one of the required vector branches has
    # an unexpected shape. This gives a clear diagnostic instead of a later
    # NumPy indexing error.
    if layer_edep.shape != (n_events, N_LAYERS):
        print(
            f"ERROR: layer_edep_MeV has shape {layer_edep.shape}; "
            f"expected ({n_events}, {N_LAYERS}).",
            file=sys.stderr,
        )
        return 2
    if gamma_spectrum.shape != (n_events, N_ENERGY_BINS):
        print(
            f"ERROR: gamma_spectrum has shape {gamma_spectrum.shape}; "
            f"expected ({n_events}, {N_ENERGY_BINS}).",
            file=sys.stderr,
        )
        return 2
    scalar_arrays = (n_primary, total_primary_energy, generated_mean, generated_sigma)
    if any(array.shape != (n_events,) for array in scalar_arrays):
        print(
            "ERROR: One or more scalar branches have inconsistent entry counts.",
            file=sys.stderr,
        )
        return 2

    bin_width = (ENERGY_MAX_MEV - ENERGY_MIN_MEV) / N_ENERGY_BINS
    expected_centers = ENERGY_MIN_MEV + (np.arange(N_ENERGY_BINS) + 0.5) * bin_width

    # Check event-level scalar and vector dimensions.
    print("\nSTRUCTURAL CHECKS")
    checks: list[tuple[str, bool, str]] = []
    checks.append(
        (
            "layer_edep_MeV shape",
            layer_edep.shape == (n_events, N_LAYERS),
            str(layer_edep.shape),
        )
    )
    checks.append(
        (
            "gamma_spectrum shape",
            gamma_spectrum.shape == (n_events, N_ENERGY_BINS),
            str(gamma_spectrum.shape),
        )
    )
    checks.append(
        (
            "n_primary_gammas = 10000",
            bool(np.all(n_primary == N_PRIMARY_GAMMAS)),
            f"min={n_primary.min()}, max={n_primary.max()}",
        )
    )
    checks.append(
        (
            "finite layer deposits",
            bool(np.all(np.isfinite(layer_edep))),
            f"finite values: {np.count_nonzero(np.isfinite(layer_edep))}/{layer_edep.size}",
        )
    )
    checks.append(
        (
            "non-negative layer deposits",
            bool(np.all(layer_edep >= -1e-12)),
            f"minimum={np.nanmin(layer_edep):.6g} MeV",
        )
    )
    checks.append(
        (
            "finite truth spectra",
            bool(np.all(np.isfinite(gamma_spectrum))),
            f"finite values: {np.count_nonzero(np.isfinite(gamma_spectrum))}/{gamma_spectrum.size}",
        )
    )
    checks.append(
        (
            "non-negative truth spectra",
            bool(np.all(gamma_spectrum >= 0.0)),
            f"minimum={np.nanmin(gamma_spectrum):.6g}",
        )
    )
    checks.append(
        (
            "truth spectrum sums to 10000",
            bool(
                np.allclose(
                    gamma_spectrum.sum(axis=1), N_PRIMARY_GAMMAS, rtol=0.0, atol=1e-6
                )
            ),
            f"sum range=[{gamma_spectrum.sum(axis=1).min():.6g}, {gamma_spectrum.sum(axis=1).max():.6g}]",
        )
    )
    checks.append(
        (
            "generated sigma is zero",
            bool(np.allclose(generated_sigma, 0.0, atol=1e-10)),
            f"max |sigma|={np.max(np.abs(generated_sigma)):.6g} MeV",
        )
    )
    checks.append(
        (
            "event IDs unique",
            len(np.unique(event_id)) == n_events,
            f"unique IDs={len(np.unique(event_id))}/{n_events}",
        )
    )

    for label, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {label:<34} {detail}")
        if not passed:
            errors.append(label)

    # The truth histogram identifies the monochromatic energy bin for each event.
    # Every event must have exactly one populated energy bin.
    positive_counts = np.count_nonzero(gamma_spectrum > 0.0, axis=1)
    energy_bin = np.argmax(gamma_spectrum, axis=1)
    max_bin_count = gamma_spectrum[np.arange(n_events), energy_bin]

    one_bin_only = bool(np.all(positive_counts == 1))
    print(
        f"{'PASS' if one_bin_only else 'FAIL'}  {'one non-zero truth bin per event':<34} "
        f"non-zero-bin counts range=[{positive_counts.min()}, {positive_counts.max()}]"
    )
    if not one_bin_only:
        errors.append("one non-zero truth bin per event")

    # Cross-check the stored mean energy against the bin center inferred from gamma_spectrum.
    expected_event_energy = expected_centers[energy_bin]
    mean_matches_bin = bool(
        np.allclose(generated_mean, expected_event_energy, rtol=0.0, atol=1e-6)
    )
    print(
        f"{'PASS' if mean_matches_bin else 'FAIL'}  {'generated_mean matches truth bin':<34} "
        f"max difference={np.max(np.abs(generated_mean - expected_event_energy)):.6g} MeV"
    )
    if not mean_matches_bin:
        errors.append("generated_mean matches truth bin")

    # Cross-check that total primary energy equals multiplicity times monoenergetic energy.
    expected_total_energy = n_primary * generated_mean
    total_energy_matches = bool(
        np.allclose(total_primary_energy, expected_total_energy, rtol=1e-9, atol=1e-6)
    )
    print(
        f"{'PASS' if total_energy_matches else 'FAIL'}  {'total primary energy consistency':<34} "
        f"max difference={np.max(np.abs(total_primary_energy - expected_total_energy)):.6g} MeV"
    )
    if not total_energy_matches:
        errors.append("total primary energy consistency")

    # Print a compact per-energy event count table.
    counts = np.bincount(energy_bin, minlength=N_ENERGY_BINS)
    populated_bins = np.flatnonzero(counts)
    print("\nEVENTS PER MONOENERGETIC POINT")
    print(
        f"{'Bin':>4} {'Energy [MeV]':>15} {'Events':>10} {'Truth count/event':>20} {'Status':>10}"
    )
    print("-" * 66)
    for j in range(N_ENERGY_BINS):
        status = "OK" if counts[j] > 0 else "MISSING"
        truth_ok = (
            bool(np.all(max_bin_count[energy_bin == j] == N_PRIMARY_GAMMAS))
            if counts[j]
            else False
        )
        if counts[j] and not truth_ok:
            status = "BAD TRUTH"
        print(
            f"{j:4d} {expected_centers[j]:15.3f} {counts[j]:10d} "
            f"{N_PRIMARY_GAMMAS if counts[j] and truth_ok else 'check':>20} {status:>10}"
        )

    print("\nSUMMARY")
    print(f"Total events                  : {n_events}")
    print(f"Distinct populated energies   : {len(populated_bins)} / {N_ENERGY_BINS}")
    if len(populated_bins):
        print(
            f"Events per populated energy   : min={counts[populated_bins].min()}, "
            f"max={counts[populated_bins].max()}"
        )
    print(f"Primary gamma per event       : {N_PRIMARY_GAMMAS}")
    print(
        f"Layer vector length           : {layer_edep.shape[1] if layer_edep.ndim == 2 else 'invalid'}"
    )
    print(
        f"Truth spectrum length         : {gamma_spectrum.shape[1] if gamma_spectrum.ndim == 2 else 'invalid'}"
    )

    if args.events_per_energy > 0:
        expected_total = N_ENERGY_BINS * args.events_per_energy
        count_check = bool(np.all(counts == args.events_per_energy))
        print(f"Expected events per energy    : {args.events_per_energy}")
        print(f"Expected total events         : {expected_total}")
        print(f"{'PASS' if count_check else 'FAIL'}  Events-per-energy count check")
        if not count_check:
            errors.append("events-per-energy count check")

    if len(populated_bins) != N_ENERGY_BINS and not args.allow_missing_energies:
        errors.append("all 50 energy points populated")

    if errors:
        print("\nRESULT: DATASET CHECK FAILED")
        for item in dict.fromkeys(errors):
            print(f"  - {item}")
        return 1

    print("\nRESULT: ALL CHECKS PASSED")
    print("The file is structurally consistent with the configured monoenergetic scan.")
    print(
        "This check does not by itself validate the Geant4 physics model or response statistics."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
