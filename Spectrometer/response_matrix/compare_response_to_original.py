#!/usr/bin/env python3
"""Compare a Geant4 monoenergetic response matrix with mixed-spectrum pulses.

The script validates the linear, bin-centre response approximation

    D_pred(event) = R @ n_true(event)

where:
    R[l, j] is the mean energy deposited in detector layer l per primary
             gamma at the centre of incident-energy bin j [MeV/gamma];
    n_true[j] is the number of primary photons in energy bin j for one
              mixed-spectrum pulse;
    D_pred[l] is the predicted total deposition in layer l for that pulse.

Input files:
    1. response_matrix_extracted.root, produced by BuildResponseMatrix.C
    2. layer_signals.root, the original mixed-spectrum Geant4 dataset

Important approximation:
    The original gamma energies are continuous, while R is evaluated at the
    centre of each of the 50 energy bins. The comparison therefore tests both
    the response model and the finite energy-bin-centre approximation.

The script also estimates approximate per-layer predictive uncertainties from
pulse_deposition_stddev_MeV. It uses only the diagonal variances; it does not
use the full 180x180 covariance matrices in a Mahalanobis test.

All comments in this source code are in English.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import uproot

# Keep these values synchronized with SimulationConfig.hh and the ROOT macro.
N_ENERGY_BINS = 50
N_LAYERS = 180
ENERGY_MIN_MEV = 0.1
ENERGY_MAX_MEV = 500.0
DEFAULT_N_PRIMARY = 10_000

TREE_NAME = "LayerSignals"
RESPONSE_HIST_NAME = "response_matrix_MeV_per_gamma"
PULSE_STD_HIST_NAME = "pulse_deposition_stddev_MeV"
EVENTS_PER_ENERGY_HIST_NAME = "events_per_energy"

ORIGINAL_BRANCHES = (
    "event",
    "n_primary_gammas",
    "layer_edep_MeV",
    "gamma_spectrum",
)


def vector_branch_to_2d(array: Any, branch_name: str) -> np.ndarray:
    """Convert a regular ROOT vector branch into a float64 2D NumPy array."""
    try:
        result = np.asarray(ak.to_list(array), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Branch '{branch_name}' cannot be converted to a regular numeric array"
        ) from exc

    if result.ndim != 2:
        raise ValueError(
            f"Branch '{branch_name}' must have shape (events, vector_length); "
            f"found shape {result.shape}"
        )
    return result


def read_histogram_2d(
    root_file: uproot.ReadOnlyFile,
    name: str,
    expected_shape_xy: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a TH2 and return values in ROOT axis order (x-bin, y-bin)."""
    try:
        hist = root_file[name]
    except KeyError as exc:
        raise KeyError(
            f"Histogram '{name}' not found. Available keys: {root_file.keys()}"
        ) from exc

    try:
        values, x_edges, y_edges = hist.to_numpy(flow=False)
    except Exception as exc:
        raise TypeError(f"Object '{name}' is not readable as a TH2 histogram") from exc

    values = np.asarray(values, dtype=np.float64)
    x_edges = np.asarray(x_edges, dtype=np.float64)
    y_edges = np.asarray(y_edges, dtype=np.float64)

    if values.shape != expected_shape_xy:
        raise ValueError(
            f"Histogram '{name}' has values shape {values.shape}; "
            f"expected {expected_shape_xy} (x-bins, y-bins)"
        )
    return values, x_edges, y_edges


def read_response_file(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Read response matrix and optional pulse-level standard deviations."""
    if not path.is_file():
        raise FileNotFoundError(f"Response ROOT file not found: {path}")

    with uproot.open(path) as root_file:
        # The saved TH2 has x = incident energy and y = detector layer.
        # Uproot returns a TH2 array in (x-bin, y-bin) order, so transpose it
        # to obtain R[layer, energy], matching the mathematical convention.
        response_xy, energy_edges, layer_edges = read_histogram_2d(
            root_file,
            RESPONSE_HIST_NAME,
            expected_shape_xy=(N_ENERGY_BINS, N_LAYERS),
        )
        response = response_xy.T.copy()

        expected_energy_edges = np.linspace(
            ENERGY_MIN_MEV, ENERGY_MAX_MEV, N_ENERGY_BINS + 1
        )
        expected_layer_edges = np.linspace(0.5, N_LAYERS + 0.5, N_LAYERS + 1)

        if not np.allclose(energy_edges, expected_energy_edges, rtol=0.0, atol=1e-8):
            raise ValueError(
                "Response histogram energy edges do not match the configured "
                "0.1-500 MeV, 50-bin truth spectrum."
            )
        if not np.allclose(layer_edges, expected_layer_edges, rtol=0.0, atol=1e-8):
            raise ValueError(
                "Response histogram layer axis does not match layers 1..180."
            )

        # Optional histogram: standard deviation of the total 10000-gamma
        # monoenergetic pulse, indexed as (energy-bin, layer) in the TH2.
        pulse_std = None
        if PULSE_STD_HIST_NAME in root_file:
            std_xy, std_energy_edges, std_layer_edges = read_histogram_2d(
                root_file,
                PULSE_STD_HIST_NAME,
                expected_shape_xy=(N_ENERGY_BINS, N_LAYERS),
            )
            if not np.allclose(
                std_energy_edges, expected_energy_edges, rtol=0.0, atol=1e-8
            ):
                raise ValueError(
                    "Pulse standard-deviation histogram has unexpected energy edges"
                )
            if not np.allclose(
                std_layer_edges, expected_layer_edges, rtol=0.0, atol=1e-8
            ):
                raise ValueError(
                    "Pulse standard-deviation histogram has unexpected layer edges"
                )
            pulse_std = std_xy.T.copy()  # (layer, energy)

        # Optional histogram: number of monoenergetic pulse simulations per bin.
        events_per_energy = None
        if EVENTS_PER_ENERGY_HIST_NAME in root_file:
            hist = root_file[EVENTS_PER_ENERGY_HIST_NAME]
            events_per_energy = np.asarray(hist.values(flow=False), dtype=np.float64)
            if events_per_energy.shape != (N_ENERGY_BINS,):
                raise ValueError(
                    f"'{EVENTS_PER_ENERGY_HIST_NAME}' has unexpected shape "
                    f"{events_per_energy.shape}"
                )

    if not np.all(np.isfinite(response)):
        raise ValueError("Response matrix contains non-finite values")
    if np.any(response < -1e-12):
        raise ValueError("Response matrix contains negative values")

    energy_centers = 0.5 * (energy_edges[:-1] + energy_edges[1:])
    return response, energy_centers, pulse_std, events_per_energy


def read_original_dataset(
    path: Path,
    tree_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the original mixed-spectrum pulse profiles and truth spectra."""
    if not path.is_file():
        raise FileNotFoundError(f"Original mixed-spectrum ROOT file not found: {path}")

    with uproot.open(path) as root_file:
        if tree_name not in root_file:
            raise KeyError(
                f"TTree '{tree_name}' not found in {path}. "
                f"Available keys: {root_file.keys()}"
            )
        tree = root_file[tree_name]
        available = set(tree.keys())
        missing = [name for name in ORIGINAL_BRANCHES if name not in available]
        if missing:
            raise KeyError(
                "Original dataset is missing branches: " + ", ".join(missing)
            )

        arrays = tree.arrays(list(ORIGINAL_BRANCHES), library="ak")

        event_id = np.asarray(ak.to_numpy(arrays["event"]), dtype=np.int64)
        n_primary = np.asarray(ak.to_numpy(arrays["n_primary_gammas"]), dtype=np.int64)
        observed = vector_branch_to_2d(arrays["layer_edep_MeV"], "layer_edep_MeV")
        truth_counts = vector_branch_to_2d(arrays["gamma_spectrum"], "gamma_spectrum")

    n_events = event_id.size
    if observed.shape != (n_events, N_LAYERS):
        raise ValueError(
            f"Original layer profiles have shape {observed.shape}; "
            f"expected ({n_events}, {N_LAYERS})"
        )
    if truth_counts.shape != (n_events, N_ENERGY_BINS):
        raise ValueError(
            f"Original truth spectra have shape {truth_counts.shape}; "
            f"expected ({n_events}, {N_ENERGY_BINS})"
        )
    if n_primary.shape != (n_events,):
        raise ValueError("n_primary_gammas branch has an unexpected shape")
    if not np.all(np.isfinite(observed)) or np.any(observed < -1e-10):
        raise ValueError("Original layer deposits contain invalid values")
    if not np.all(np.isfinite(truth_counts)) or np.any(truth_counts < 0.0):
        raise ValueError("Original gamma_spectrum contains invalid values")

    # The Geant4 truth histogram is stored as floating-point counts, but its
    # values should represent integer primary-photon counts.
    if not np.allclose(truth_counts, np.rint(truth_counts), rtol=0.0, atol=1e-7):
        raise ValueError("gamma_spectrum contains non-integer photon counts")

    if not np.array_equal(truth_counts.sum(axis=1).astype(np.int64), n_primary):
        raise ValueError(
            "For at least one pulse, sum(gamma_spectrum) differs from n_primary_gammas"
        )

    return event_id, n_primary, observed, truth_counts


def calculate_metrics(
    event_id: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate global and event-level comparison metrics."""
    residual = observed - predicted
    observed_norm = np.linalg.norm(observed, axis=1)
    residual_norm = np.linalg.norm(residual, axis=1)
    relative_l2 = np.divide(
        residual_norm,
        observed_norm,
        out=np.full_like(residual_norm, np.nan, dtype=np.float64),
        where=observed_norm > 0.0,
    )

    observed_total = observed.sum(axis=1)
    predicted_total = predicted.sum(axis=1)
    total_relative_bias = np.divide(
        predicted_total - observed_total,
        observed_total,
        out=np.full_like(observed_total, np.nan, dtype=np.float64),
        where=observed_total > 0.0,
    )

    rms_observed = float(np.sqrt(np.mean(observed**2)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    nrmse = rmse / rms_observed if rms_observed > 0.0 else math.nan

    mean_observed_profile = observed.mean(axis=0)
    mean_predicted_profile = predicted.mean(axis=0)
    if np.std(mean_observed_profile) > 0 and np.std(mean_predicted_profile) > 0:
        mean_profile_corr = float(
            np.corrcoef(mean_observed_profile, mean_predicted_profile)[0, 1]
        )
    else:
        mean_profile_corr = math.nan

    mean_observed_total = float(np.mean(observed_total))
    mean_predicted_total = float(np.mean(predicted_total))
    total_bias_percent = (
        100.0 * (mean_predicted_total - mean_observed_total) / mean_observed_total
        if mean_observed_total > 0.0
        else math.nan
    )

    valid_rel_l2 = relative_l2[np.isfinite(relative_l2)]
    valid_total_bias = total_relative_bias[np.isfinite(total_relative_bias)]

    return {
        "n_events": int(event_id.size),
        "global_layer_rmse_MeV": rmse,
        "global_layer_nrmse": float(nrmse),
        "mean_profile_pearson_correlation": mean_profile_corr,
        "mean_observed_total_deposition_MeV": mean_observed_total,
        "mean_predicted_total_deposition_MeV": mean_predicted_total,
        "mean_total_deposition_bias_percent": float(total_bias_percent),
        "event_relative_l2_mean": float(np.mean(valid_rel_l2)),
        "event_relative_l2_median": float(np.median(valid_rel_l2)),
        "event_relative_l2_p90": float(np.percentile(valid_rel_l2, 90)),
        "event_relative_l2_p95": float(np.percentile(valid_rel_l2, 95)),
        "event_total_bias_percent_mean": float(100.0 * np.mean(valid_total_bias)),
        "event_total_bias_percent_median": float(100.0 * np.median(valid_total_bias)),
    }


def save_plots(
    output_dir: Path,
    energy_centers: np.ndarray,
    observed: np.ndarray,
    predicted: np.ndarray,
    residual: np.ndarray,
    event_relative_l2: np.ndarray,
    predicted_sigma: np.ndarray | None,
) -> None:
    """Create diagnostic plots for the response-model validation."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plots. Install it with: pip install matplotlib"
        ) from exc

    layers = np.arange(1, observed.shape[1] + 1)
    mean_obs = observed.mean(axis=0)
    mean_pred = predicted.mean(axis=0)

    # Plot 1: average measured and predicted longitudinal profiles.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(layers, mean_obs, label="Original Geant4 mean", linewidth=2)
    ax.plot(layers, mean_pred, label="Response-matrix prediction", linewidth=2)
    ax.set_xlabel("Detector layer")
    ax.set_ylabel("Mean deposited energy per pulse [MeV]")
    ax.set_title("Mean longitudinal profile: original vs response prediction")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "mean_profile_comparison.png", dpi=180)
    plt.close(fig)

    # Plot 2: layer-dependent relative bias of the average profile.
    valid = np.abs(mean_obs) > max(np.max(np.abs(mean_obs)) * 1e-10, 1e-15)
    relative_bias = np.full_like(mean_obs, np.nan)
    relative_bias[valid] = (
        100.0 * (mean_pred[valid] - mean_obs[valid]) / mean_obs[valid]
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(0.0, color="black", linewidth=1)
    ax.plot(layers[valid], relative_bias[valid], linewidth=1.8)
    ax.set_xlabel("Detector layer")
    ax.set_ylabel("Relative bias of mean profile [%]")
    ax.set_title("Layer-by-layer response-model bias")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "mean_profile_relative_bias.png", dpi=180)
    plt.close(fig)

    # Plot 3: event-by-event relative L2 residual distribution.
    finite = event_relative_l2[np.isfinite(event_relative_l2)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(finite, bins=40, histtype="step", linewidth=1.8)
    ax.set_xlabel(r"Relative profile residual $||D_{obs}-D_{pred}||_2/||D_{obs}||_2$")
    ax.set_ylabel("Number of pulses")
    ax.set_title("Event-by-event response-model discrepancy")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "event_relative_l2_distribution.png", dpi=180)
    plt.close(fig)

    # Plot 4: representative pulse profiles selected by residual quantiles.
    order = np.argsort(
        np.where(np.isfinite(event_relative_l2), event_relative_l2, np.inf)
    )
    quantiles = [0.50, 0.90, 1.00]
    selected_indices = []
    for q in quantiles:
        position = min(int(round(q * (len(order) - 1))), len(order) - 1)
        idx = int(order[position])
        if idx not in selected_indices:
            selected_indices.append(idx)

    n_panels = len(selected_indices)
    fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3.6 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]
    for ax, idx in zip(axes, selected_indices):
        ax.plot(layers, observed[idx], label="Original Geant4", linewidth=1.5)
        ax.plot(layers, predicted[idx], label="Response prediction", linewidth=1.5)
        ax.set_ylabel("Deposited energy [MeV]")
        ax.set_title(
            f"Event {idx}: relative L2 residual = {event_relative_l2[idx]:.4g}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Detector layer")
    fig.tight_layout()
    fig.savefig(output_dir / "representative_pulse_profiles.png", dpi=180)
    plt.close(fig)

    # Plot 5: approximate standardized residuals, when mono-pulse standard
    # deviations are available in the response ROOT file.
    if predicted_sigma is not None:
        pulls = (observed - predicted) / predicted_sigma
        finite_pulls = pulls[np.isfinite(pulls)]
        finite_pulls = finite_pulls[np.abs(finite_pulls) < 20.0]
        if finite_pulls.size:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(
                finite_pulls, bins=80, range=(-8, 8), histtype="step", linewidth=1.8
            )
            ax.set_xlabel("Approximate per-layer standardized residual")
            ax.set_ylabel("Number of pulse-layer pairs")
            ax.set_title("Residuals normalized by predicted diagonal uncertainty")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(output_dir / "approximate_pulls.png", dpi=180)
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the monoenergetic Geant4 response matrix against the "
            "original mixed-spectrum pulse dataset."
        )
    )
    parser.add_argument(
        "response_file",
        nargs="?",
        default="response_matrix_extracted.root",
        help="ROOT file produced by BuildResponseMatrix.C",
    )
    parser.add_argument(
        "original_file",
        nargs="?",
        default="layer_signals.root",
        help="Original mixed-spectrum Geant4 ROOT file",
    )
    parser.add_argument("--tree", default=TREE_NAME, help="Original ROOT TTree name")
    parser.add_argument(
        "--output-dir",
        default="response_validation",
        help="Directory for plots, CSV, JSON, and NPZ outputs",
    )
    parser.add_argument(
        "--n-primary",
        type=int,
        default=DEFAULT_N_PRIMARY,
        help="Primary photons per original pulse (default: 10000)",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=0,
        help="Optional maximum number of original pulses to analyse (0 = all)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip matplotlib plots",
    )
    args = parser.parse_args()

    response_path = Path(args.response_file)
    original_path = Path(args.original_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("RESPONSE MATRIX VALIDATION AGAINST ORIGINAL MIXED-SPECTRUM PULSES")
    print("=" * 78)
    print(f"Response file : {response_path.resolve()}")
    print(f"Original file : {original_path.resolve()}")
    print(f"Output dir    : {output_dir.resolve()}")

    try:
        response, energy_centers, pulse_std, events_per_energy = read_response_file(
            response_path
        )
        event_id, n_primary, observed, truth_counts = read_original_dataset(
            original_path, args.tree
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.max_events > 0:
        event_id = event_id[: args.max_events]
        n_primary = n_primary[: args.max_events]
        observed = observed[: args.max_events]
        truth_counts = truth_counts[: args.max_events]

    if not np.all(n_primary == args.n_primary):
        print(
            "WARNING: Not all original pulses have the requested number of primary "
            f"photons ({args.n_primary}). The prediction will use the truth counts "
            "stored in gamma_spectrum, so each pulse can still be evaluated."
        )

    # Verify the response Monte Carlo statistics per energy, if available.
    if events_per_energy is not None:
        print("\nMONOENERGETIC RESPONSE STATISTICS")
        print(
            f"Events per energy: min={events_per_energy.min():.0f}, "
            f"max={events_per_energy.max():.0f}"
        )
        if np.any(events_per_energy <= 1):
            print(
                "WARNING: At least one energy has <=1 pulse; its covariance is not estimable."
            )
        if np.any(events_per_energy <= N_LAYERS):
            print(
                "NOTE: Sample covariance matrices are rank-deficient or not guaranteed "
                "full-rank with this number of response pulses."
            )

    # Main forward prediction: each original event has its own true binned
    # photon counts. The response is per gamma, so no extra N_gamma factor is
    # needed here: summing the counts already accounts for the pulse size.
    predicted = truth_counts @ response.T
    residual = observed - predicted

    metrics = calculate_metrics(event_id, observed, predicted)
    metrics["response_energy_bins"] = int(N_ENERGY_BINS)
    metrics["detector_layers"] = int(N_LAYERS)
    metrics["primary_photons_per_pulse_configured"] = int(args.n_primary)
    metrics["response_matrix_min"] = float(np.min(response))
    metrics["response_matrix_max"] = float(np.max(response))
    metrics["response_matrix_sum"] = float(np.sum(response))

    event_relative_l2 = np.linalg.norm(residual, axis=1) / np.maximum(
        np.linalg.norm(observed, axis=1), np.finfo(float).tiny
    )
    observed_total = observed.sum(axis=1)
    predicted_total = predicted.sum(axis=1)
    event_total_bias_percent = (
        100.0
        * (predicted_total - observed_total)
        / np.maximum(observed_total, np.finfo(float).tiny)
    )
    event_rmse = np.sqrt(np.mean(residual**2, axis=1))

    # Estimate diagonal predictive variance from the monoenergetic pulse
    # standard deviations, assuming independent primary-gamma shower responses.
    # For a monoenergetic 10000-gamma pulse:
    #   Var(D_pulse,j,l) = 10000 * Var(d_single_gamma,j,l).
    # For a mixed pulse with n_j photons in bin j:
    #   Var(D_mixed,l) = sum_j n_j * Var(D_pulse,j,l) / 10000.
    # We also add the Monte Carlo uncertainty on the estimated response mean.
    predicted_sigma = None
    approximate_pull_stats: dict[str, float] = {}
    if pulse_std is not None:
        if events_per_energy is None or np.any(events_per_energy <= 0):
            print(
                "WARNING: Cannot estimate response-mean uncertainty because "
                "events_per_energy is missing or contains zero values."
            )
            response_mean_events = None
        else:
            response_mean_events = events_per_energy

        n_ref = float(DEFAULT_N_PRIMARY)
        single_gamma_variance = (pulse_std**2) / n_ref  # (layer, energy)
        pulse_variance = truth_counts @ single_gamma_variance.T  # (events, layer)

        if response_mean_events is not None:
            # Variance of n_j times the estimated per-gamma mean response.
            # This term reflects finite statistics in the response-matrix MC.
            response_mean_variance_per_bin = pulse_std.T**2 / (
                n_ref**2 * response_mean_events[:, None]
            )  # (energy, layer)
            response_mean_variance = (truth_counts**2) @ response_mean_variance_per_bin
            total_predictive_variance = pulse_variance + response_mean_variance
        else:
            total_predictive_variance = pulse_variance

        predicted_sigma = np.sqrt(np.maximum(total_predictive_variance, 0.0))
        valid_sigma = predicted_sigma > 0.0
        pulls = np.full_like(residual, np.nan, dtype=np.float64)
        pulls[valid_sigma] = residual[valid_sigma] / predicted_sigma[valid_sigma]
        finite_pulls = pulls[np.isfinite(pulls)]
        if finite_pulls.size:
            approximate_pull_stats = {
                "approximate_pull_mean": float(np.mean(finite_pulls)),
                "approximate_pull_std": float(np.std(finite_pulls, ddof=1))
                if finite_pulls.size > 1
                else math.nan,
                "approximate_fraction_abs_pull_lt_1": float(
                    np.mean(np.abs(finite_pulls) < 1.0)
                ),
                "approximate_fraction_abs_pull_lt_2": float(
                    np.mean(np.abs(finite_pulls) < 2.0)
                ),
                "approximate_number_of_pulls": int(finite_pulls.size),
            }
        else:
            print(
                "WARNING: No positive predicted uncertainties; pull diagnostics skipped."
            )

    metrics.update(approximate_pull_stats)

    # Report the comparison results.
    print("\nDATASET SUMMARY")
    print(f"Original pulses analysed : {observed.shape[0]}")
    print(f"Observed profiles shape  : {observed.shape}")
    print(f"Truth-counts shape       : {truth_counts.shape}")
    print(f"Response matrix shape    : {response.shape} (layers, energy bins)")
    print(
        f"Energy range             : {energy_centers[0]:.3f} - {energy_centers[-1]:.3f} MeV"
    )

    print("\nFORWARD-MODEL VALIDATION")
    print(f"Global layer RMSE        : {metrics['global_layer_rmse_MeV']:.6g} MeV")
    print(f"Global layer NRMSE       : {metrics['global_layer_nrmse']:.6g}")
    print(
        f"Mean-profile correlation: {metrics['mean_profile_pearson_correlation']:.6f}"
    )
    print(
        f"Mean observed total      : {metrics['mean_observed_total_deposition_MeV']:.6g} MeV/pulse"
    )
    print(
        f"Mean predicted total     : {metrics['mean_predicted_total_deposition_MeV']:.6g} MeV/pulse"
    )
    print(
        f"Mean total-deposition bias: {metrics['mean_total_deposition_bias_percent']:+.4f} %"
    )
    print(f"Event relative L2 mean   : {metrics['event_relative_l2_mean']:.6g}")
    print(f"Event relative L2 median : {metrics['event_relative_l2_median']:.6g}")
    print(f"Event relative L2 p90    : {metrics['event_relative_l2_p90']:.6g}")
    print(f"Event relative L2 p95    : {metrics['event_relative_l2_p95']:.6g}")
    if approximate_pull_stats:
        print("\nAPPROXIMATE DIAGONAL-PULL DIAGNOSTICS")
        print(
            f"Pull mean               : {approximate_pull_stats['approximate_pull_mean']:.4f}"
        )
        print(
            f"Pull standard deviation : {approximate_pull_stats['approximate_pull_std']:.4f}"
        )
        print(
            f"Fraction |pull| < 1     : {approximate_pull_stats['approximate_fraction_abs_pull_lt_1']:.4f}"
        )
        print(
            f"Fraction |pull| < 2     : {approximate_pull_stats['approximate_fraction_abs_pull_lt_2']:.4f}"
        )
        print(
            "NOTE: These pulls use diagonal variances only and are diagnostic, not a full correlated test."
        )

    # Per-layer summary table.
    mean_observed = observed.mean(axis=0)
    mean_predicted = predicted.mean(axis=0)
    mean_residual = residual.mean(axis=0)
    std_observed = (
        observed.std(axis=0, ddof=1) if observed.shape[0] > 1 else np.zeros(N_LAYERS)
    )
    std_residual = (
        residual.std(axis=0, ddof=1) if residual.shape[0] > 1 else np.zeros(N_LAYERS)
    )

    layer_output = output_dir / "response_validation_per_layer.csv"
    with layer_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "layer",
                "mean_observed_MeV",
                "mean_predicted_MeV",
                "mean_residual_MeV",
                "observed_std_across_pulses_MeV",
                "residual_std_across_pulses_MeV",
                "relative_mean_bias_percent",
            ]
        )
        for layer in range(N_LAYERS):
            if abs(mean_observed[layer]) > max(
                np.max(np.abs(mean_observed)) * 1e-10, 1e-15
            ):
                relative_bias = (
                    100.0
                    * (mean_predicted[layer] - mean_observed[layer])
                    / mean_observed[layer]
                )
            else:
                relative_bias = math.nan
            writer.writerow(
                [
                    layer + 1,
                    mean_observed[layer],
                    mean_predicted[layer],
                    mean_residual[layer],
                    std_observed[layer],
                    std_residual[layer],
                    relative_bias,
                ]
            )

    # Per-event metrics help locate problematic pulses.
    event_output = output_dir / "response_validation_per_event.csv"
    with event_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "event_id",
                "n_primary_gammas",
                "observed_total_MeV",
                "predicted_total_MeV",
                "total_bias_percent",
                "profile_relative_L2",
                "profile_RMSE_MeV",
            ]
        )
        for i in range(event_id.size):
            writer.writerow(
                [
                    int(event_id[i]),
                    int(n_primary[i]),
                    float(observed_total[i]),
                    float(predicted_total[i]),
                    float(event_total_bias_percent[i]),
                    float(event_relative_l2[i]),
                    float(event_rmse[i]),
                ]
            )

    # Save the numerical arrays to make subsequent analyses reproducible.
    np.savez_compressed(
        output_dir / "response_validation_arrays.npz",
        response_matrix=response,
        energy_centers_MeV=energy_centers,
        event_ids=event_id,
        truth_counts=truth_counts,
        observed_profiles_MeV=observed,
        predicted_profiles_MeV=predicted,
        residual_profiles_MeV=residual,
        pulse_std_mono_MeV=pulse_std if pulse_std is not None else np.array([]),
        predicted_sigma_diagonal_MeV=(
            predicted_sigma if predicted_sigma is not None else np.array([])
        ),
    )

    with (output_dir / "response_validation_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metrics, handle, indent=2, allow_nan=True)

    # Generate plots unless explicitly disabled.
    if not args.no_plots:
        try:
            save_plots(
                output_dir,
                energy_centers,
                observed,
                predicted,
                residual,
                event_relative_l2,
                predicted_sigma,
            )
        except Exception as exc:
            print(f"WARNING: Could not create plots: {exc}", file=sys.stderr)

    print("\nOUTPUT FILES")
    print(f"  {layer_output}")
    print(f"  {event_output}")
    print(f"  {output_dir / 'response_validation_summary.json'}")
    print(f"  {output_dir / 'response_validation_arrays.npz'}")
    if not args.no_plots:
        print(f"  {output_dir}/*.png")

    print("\nSCIENTIFIC INTERPRETATION")
    print(
        "The prediction uses the truth photon counts per energy bin and the "
        "monoenergetic response at each bin centre. A discrepancy can therefore "
        "come from response-model non-linearity, finite MC statistics, or the "
        "approximation that all photons inside a 10 MeV bin have the bin-centre "
        "response. This comparison is a forward-model validation, not yet a "
        "Bayesian unfolding result."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
