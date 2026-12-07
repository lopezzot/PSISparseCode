#!/usr/bin/env python3
"""Create neural-network-style performance plots from Bayesian ROOT results."""

import argparse
import os

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import uproot

# ============================================================
# Configuration defaults
# ============================================================

TREE_NAME = "BayesianResults"
N_BINS = 50
ENERGY_MIN = 0.1
ENERGY_MAX = 500.0
DEFAULT_N_PLOTS = 4
DEFAULT_OUTPUT_DIR = "plots_bayesian"
N_PRIMARY_GAMMAS = 10000
DETECTOR_AREA_CM2 = 100.0
PEAK_MIN_ENERGY_MEV = 50.0


# ============================================================
# Fluence-to-ambient-dose-equivalent coefficients
# ============================================================

# Tabulated H*(10) / Phi conversion coefficients in Sv cm^2.
CONVERSION_ENERGY_MEV = np.array(
    [
        1.0e-02,
        1.5e-02,
        2.0e-02,
        3.0e-02,
        4.0e-02,
        5.0e-02,
        6.0e-02,
        8.0e-02,
        1.0e-01,
        1.5e-01,
        2.0e-01,
        3.0e-01,
        4.0e-01,
        5.0e-01,
        6.0e-01,
        8.0e-01,
        1.0e00,
        1.5e00,
        2.0e00,
        3.0e00,
        4.0e00,
        5.0e00,
        6.0e00,
        8.0e00,
        1.0e01,
        2.0e01,
        3.0e01,
        4.0e01,
        5.0e01,
        1.0e02,
        2.0e02,
        5.0e02,
        1.0e03,
        2.0e03,
        5.0e03,
        1.0e04,
    ],
    dtype=float,
)

CONVERSION_FACTOR_SV_CM2 = np.array(
    [
        8.33e-14,
        8.52e-13,
        1.05e-12,
        0.80e-12,
        0.62e-12,
        0.52e-12,
        0.51e-12,
        0.56e-12,
        0.62e-12,
        0.87e-12,
        1.23e-12,
        1.81e-12,
        2.36e-12,
        2.78e-12,
        3.46e-12,
        4.29e-12,
        5.18e-12,
        6.92e-12,
        8.25e-12,
        1.04e-11,
        1.07e-11,
        1.04e-11,
        9.58e-12,
        9.10e-12,
        8.76e-12,
        8.29e-12,
        8.23e-12,
        8.26e-12,
        8.64e-12,
        9.00e-12,
        1.02e-11,
        1.18e-11,
        1.17e-11,
        1.15e-11,
        1.33e-11,
        1.22e-11,
    ],
    dtype=float,
)


# ============================================================
# Data loading and validation
# ============================================================


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Create spectrum, peak-position and H*(10) plots from "
            "BayesianUnfolding_results.root."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Bayesian ROOT output file containing the BayesianResults TTree.",
    )
    parser.add_argument(
        "--tree",
        default=TREE_NAME,
        help=f"Name of the output TTree (default: {TREE_NAME}).",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory where plots are saved (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--n-plots",
        type=int,
        default=DEFAULT_N_PLOTS,
        help=(
            "Number of spectrum examples to select automatically when "
            "--events is not provided (default: "
            f"{DEFAULT_N_PLOTS})."
        ),
    )
    parser.add_argument(
        "--events",
        type=int,
        nargs="+",
        default=None,
        metavar="EVENT_ID",
        help=(
            "Specific event IDs to use for the individual spectrum plots, "
            "for example: --events 0 12 25 40. When provided, this option "
            "overrides --n-plots."
        ),
    )
    parser.add_argument(
        "--photons",
        type=int,
        default=N_PRIMARY_GAMMAS,
        help=(
            "Fixed number of primary photons per pulse. Used for legacy ROOT files "
            "or when multiplicity inference is disabled (default: "
            f"{N_PRIMARY_GAMMAS})."
        ),
    )
    parser.add_argument(
        "--area-cm2",
        type=float,
        default=DETECTOR_AREA_CM2,
        help=f"Transverse detector area in cm^2 (default: {DETECTOR_AREA_CM2}).",
    )
    parser.add_argument(
        "--peak-min-energy",
        type=float,
        default=PEAK_MIN_ENERGY_MEV,
        help=(
            "Minimum energy considered by the local peak finder in MeV "
            f"(default: {PEAK_MIN_ENERGY_MEV})."
        ),
    )
    return parser.parse_args()


def _to_numpy_matrix(branch, branch_name, n_bins):
    values = np.asarray(ak.to_list(branch), dtype=float)
    if values.ndim != 2 or values.shape[1] != n_bins:
        raise ValueError(
            f"Branch '{branch_name}' must have shape (n_events, {n_bins}); "
            f"received shape {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Branch '{branch_name}' contains non-finite values.")
    return values


def load_bayesian_results(root_path, tree_name):
    if not os.path.isfile(root_path):
        raise FileNotFoundError(f"Input ROOT file does not exist: {root_path}")

    with uproot.open(root_path) as root_file:
        if tree_name not in root_file:
            available = ", ".join(root_file.keys())
            raise KeyError(
                f"TTree '{tree_name}' was not found in '{root_path}'. "
                f"Available ROOT objects: {available}"
            )

        tree = root_file[tree_name]
        required_branches = [
            "event",
            "truth_spectrum",
            "reconstructed_spectrum",
        ]
        available_branches = set(tree.keys())
        missing = [name for name in required_branches if name not in available_branches]
        if missing:
            raise KeyError(
                "Missing required branches in BayesianResults: " + ", ".join(missing)
            )

        # Optional branches keep the script compatible with older ROOT files.
        timing_branch_available = "reconstruction_time_ms" in available_branches
        q16_available = "spectrum_q16" in available_branches
        q84_available = "spectrum_q84" in available_branches
        multiplicity_flag_available = (
            "multiplicity_inference_enabled" in available_branches
        )

        if q16_available != q84_available:
            raise KeyError(
                "The ROOT file must contain both 'spectrum_q16' and "
                "'spectrum_q84' branches to plot 68% credible intervals."
            )

        multiplicity_branches = [
            "truth_n_primary_gammas",
            "mean_n_primary_gammas",
            "n_primary_gammas_q16",
            "n_primary_gammas_q84",
        ]
        available_multiplicity_branches = [
            name for name in multiplicity_branches if name in available_branches
        ]
        if available_multiplicity_branches and (
            len(available_multiplicity_branches) != len(multiplicity_branches)
        ):
            missing_multiplicity = [
                name for name in multiplicity_branches if name not in available_branches
            ]
            raise KeyError(
                "The ROOT file contains an incomplete set of photon-multiplicity "
                "branches. Missing: " + ", ".join(missing_multiplicity)
            )

        branches_to_read = list(required_branches)
        if timing_branch_available:
            branches_to_read.append("reconstruction_time_ms")
        if q16_available:
            branches_to_read.extend(["spectrum_q16", "spectrum_q84"])
        if multiplicity_flag_available:
            branches_to_read.append("multiplicity_inference_enabled")
        if available_multiplicity_branches:
            branches_to_read.extend(multiplicity_branches)

        arrays = tree.arrays(branches_to_read, library="ak")

        event_ids = np.asarray(ak.to_list(arrays["event"]), dtype=np.int64)
        truth = _to_numpy_matrix(arrays["truth_spectrum"], "truth_spectrum", N_BINS)
        prediction = _to_numpy_matrix(
            arrays["reconstructed_spectrum"],
            "reconstructed_spectrum",
            N_BINS,
        )

        spectrum_q16 = None
        spectrum_q84 = None
        if q16_available:
            spectrum_q16 = _to_numpy_matrix(
                arrays["spectrum_q16"], "spectrum_q16", N_BINS
            )
            spectrum_q84 = _to_numpy_matrix(
                arrays["spectrum_q84"], "spectrum_q84", N_BINS
            )
            if np.any(spectrum_q16 < 0.0) or np.any(spectrum_q84 > 1.0):
                raise ValueError("Credible-interval branches must be in [0, 1].")
            if np.any(spectrum_q16 > spectrum_q84):
                raise ValueError(
                    "At least one lower 68% quantile exceeds its upper quantile."
                )

        # Determine whether the ROOT file was produced with multiplicity inference enabled.
        multiplicity_inference_enabled = False
        if multiplicity_flag_available:
            multiplicity_flags = np.asarray(
                ak.to_list(arrays["multiplicity_inference_enabled"]), dtype=np.int64
            )
            if multiplicity_flags.ndim != 1 or len(multiplicity_flags) != len(
                event_ids
            ):
                raise ValueError(
                    "Branch 'multiplicity_inference_enabled' must have one value per event."
                )
            if np.any((multiplicity_flags != 0) & (multiplicity_flags != 1)):
                raise ValueError(
                    "Branch 'multiplicity_inference_enabled' must contain only 0 or 1."
                )
            if multiplicity_flags.size and np.any(
                multiplicity_flags != multiplicity_flags[0]
            ):
                raise ValueError(
                    "The multiplicity-inference flag is not constant across events."
                )
            multiplicity_inference_enabled = (
                bool(multiplicity_flags[0]) if multiplicity_flags.size else False
            )

        true_n_primary_gammas = None
        mean_n_primary_gammas = None
        n_primary_gammas_q16 = None
        n_primary_gammas_q84 = None

        if multiplicity_inference_enabled:
            missing_multiplicity = [
                name for name in multiplicity_branches if name not in available_branches
            ]
            if missing_multiplicity:
                raise KeyError(
                    "Multiplicity inference is marked as enabled, but the ROOT file "
                    "is missing: " + ", ".join(missing_multiplicity)
                )

        # The true event multiplicity is also useful for dose validation when
        # the reconstruction itself assumes a fixed photon count.
        if "truth_n_primary_gammas" in available_branches:
            true_n_primary_gammas = np.asarray(
                ak.to_list(arrays["truth_n_primary_gammas"]), dtype=float
            )
            if true_n_primary_gammas.ndim != 1 or len(true_n_primary_gammas) != len(
                event_ids
            ):
                raise ValueError(
                    "Branch 'truth_n_primary_gammas' must have one value per event."
                )
            if not np.all(np.isfinite(true_n_primary_gammas)) or np.any(
                true_n_primary_gammas <= 0.0
            ):
                raise ValueError(
                    "Branch 'truth_n_primary_gammas' must contain finite positive counts."
                )
            if not np.allclose(
                true_n_primary_gammas,
                np.rint(true_n_primary_gammas),
                rtol=0.0,
                atol=1.0e-8,
            ):
                raise ValueError(
                    "Branch 'truth_n_primary_gammas' must contain integer counts."
                )

        if multiplicity_inference_enabled:
            mean_n_primary_gammas = np.asarray(
                ak.to_list(arrays["mean_n_primary_gammas"]), dtype=float
            )
            n_primary_gammas_q16 = np.asarray(
                ak.to_list(arrays["n_primary_gammas_q16"]), dtype=float
            )
            n_primary_gammas_q84 = np.asarray(
                ak.to_list(arrays["n_primary_gammas_q84"]), dtype=float
            )

            multiplicity_arrays = {
                "mean_n_primary_gammas": mean_n_primary_gammas,
                "n_primary_gammas_q16": n_primary_gammas_q16,
                "n_primary_gammas_q84": n_primary_gammas_q84,
            }
            for branch_name, values in multiplicity_arrays.items():
                if values.ndim != 1 or len(values) != len(event_ids):
                    raise ValueError(
                        f"Branch '{branch_name}' must have one value per event."
                    )
                if not np.all(np.isfinite(values)):
                    raise ValueError(
                        f"Branch '{branch_name}' contains non-finite values."
                    )
                if np.any(values <= 0.0):
                    raise ValueError(
                        f"Branch '{branch_name}' must contain positive values."
                    )

            if np.any(n_primary_gammas_q16 > n_primary_gammas_q84):
                raise ValueError(
                    "At least one lower photon-multiplicity quantile exceeds its upper quantile."
                )

        reconstruction_time_ms = None
        if timing_branch_available:
            reconstruction_time_ms = np.asarray(
                ak.to_list(arrays["reconstruction_time_ms"]), dtype=float
            )
            if reconstruction_time_ms.ndim != 1:
                raise ValueError(
                    "Branch 'reconstruction_time_ms' must be one-dimensional."
                )
            if len(reconstruction_time_ms) != len(event_ids):
                raise ValueError(
                    "Branch 'reconstruction_time_ms' has a different number "
                    "of entries than the event branch."
                )

            valid_times = np.isfinite(reconstruction_time_ms) & (
                reconstruction_time_ms > 0.0
            )
            invalid_count = np.count_nonzero(~valid_times)

            if invalid_count > 0:
                invalid_events = event_ids[~valid_times]
                print(
                    f"Warning: excluding {invalid_count} invalid reconstruction time(s). "
                    f"Event ID(s): {invalid_events.tolist()}"
                )

            reconstruction_time_ms = reconstruction_time_ms[valid_times]

            if reconstruction_time_ms.size == 0:
                raise ValueError("No valid reconstruction times available.")

    if len(event_ids) != len(truth) or len(truth) != len(prediction):
        raise ValueError(
            "Event identifiers and spectrum arrays have different lengths."
        )
    if len(event_ids) == 0:
        raise ValueError("The Bayesian ROOT tree contains no reconstructed events.")
    if np.any(truth < 0.0) or np.any(prediction < 0.0):
        raise ValueError("Spectra must not contain negative bin probabilities.")

    truth_sums = truth.sum(axis=1)
    prediction_sums = prediction.sum(axis=1)
    if not np.allclose(truth_sums, 1.0, rtol=1.0e-5, atol=1.0e-7):
        raise ValueError("At least one truth spectrum is not normalized to unity.")
    if not np.allclose(prediction_sums, 1.0, rtol=1.0e-5, atol=1.0e-7):
        raise ValueError(
            "At least one reconstructed spectrum is not normalized to unity."
        )

    return {
        "event_ids": event_ids,
        "truth": truth,
        "prediction": prediction,
        "spectrum_q16": spectrum_q16,
        "spectrum_q84": spectrum_q84,
        "reconstruction_time_ms": reconstruction_time_ms,
        "multiplicity_inference_enabled": multiplicity_inference_enabled,
        "true_n_primary_gammas": true_n_primary_gammas,
        "mean_n_primary_gammas": mean_n_primary_gammas,
        "n_primary_gammas_q16": n_primary_gammas_q16,
        "n_primary_gammas_q84": n_primary_gammas_q84,
    }


# ============================================================
# Spectral observables
# ============================================================


def find_spectral_peak(spectrum, energy_bins, min_energy_mev=PEAK_MIN_ENERGY_MEV):
    """Find the maximum bin after excluding the low-energy continuum region."""
    spectrum = np.asarray(spectrum, dtype=float)
    valid_indices = np.where(energy_bins >= min_energy_mev)[0]
    if len(valid_indices) == 0:
        return None
    local_index = np.argmax(spectrum[valid_indices])
    return valid_indices[local_index]


def calculate_dose_equivalent(spectra, conversion_factor_bins, n_photons, area_cm2):
    """Fold normalized spectra and event-wise photon counts with H*(10) coefficients."""
    photon_counts = np.asarray(n_photons, dtype=float)
    if photon_counts.ndim == 0:
        photon_counts = np.full(len(spectra), float(photon_counts))
    if photon_counts.ndim != 1 or len(photon_counts) != len(spectra):
        raise ValueError(
            "Photon counts must be a scalar or contain one value per event."
        )
    if not np.all(np.isfinite(photon_counts)) or np.any(photon_counts <= 0.0):
        raise ValueError("Photon counts must be finite and positive.")
    fluence = photon_counts[:, None] * spectra / area_cm2
    return np.sum(fluence * conversion_factor_bins[None, :], axis=1)


# ============================================================
# Plotting functions
# ============================================================


def _draw_spectrum_comparison(
    ax,
    truth_spectrum,
    prediction_spectrum,
    energy_bins,
    true_mean,
    predicted_mean,
    event_id,
    spectrum_q16=None,
    spectrum_q84=None,
):
    """Draw one truth/prediction comparison and its optional 68% intervals."""
    ax.step(
        energy_bins,
        truth_spectrum,
        where="mid",
        label="Truth",
        linewidth=2,
    )

    ax.step(
        energy_bins,
        prediction_spectrum,
        where="mid",
        label="Bayesian prediction",
        linewidth=2,
    )

    if spectrum_q16 is not None and spectrum_q84 is not None:
        # Center each asymmetric error bar between the 16th and 84th percentiles,
        # matching the interval representation used in the ROOT reconstruction plots.
        interval_center = 0.5 * (spectrum_q16 + spectrum_q84)
        y_errors = np.vstack(
            (interval_center - spectrum_q16, spectrum_q84 - interval_center)
        )
        x_errors = np.full_like(energy_bins, 0.5 * (ENERGY_MAX - ENERGY_MIN) / N_BINS)

        ax.errorbar(
            energy_bins,
            interval_center,
            xerr=x_errors,
            yerr=y_errors,
            fmt="none",
            ecolor="tab:red",
            elinewidth=0.8,
            capsize=1.5,
            alpha=0.8,
            label="68% credible interval",
            zorder=1,
        )

    ax.set_xlabel("Gamma energy [MeV]")
    ax.set_ylabel("Normalized counts")
    ax.set_title(
        f"Event {event_id} | "
        f"True mean = {true_mean:.2f} MeV | "
        f"Predicted mean = {predicted_mean:.2f} MeV"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)


def select_spectrum_event_indices(event_ids, requested_event_ids, n_plots):
    """Return row indices corresponding to requested ROOT event identifiers."""
    if requested_event_ids is None:
        number_to_plot = min(n_plots, len(event_ids))
        return np.linspace(0, len(event_ids) - 1, number_to_plot, dtype=int)

    if len(set(requested_event_ids)) != len(requested_event_ids):
        raise ValueError("--events contains duplicate event IDs.")

    event_to_index = {int(event_id): index for index, event_id in enumerate(event_ids)}
    missing = [
        event_id for event_id in requested_event_ids if event_id not in event_to_index
    ]
    if missing:
        raise ValueError(
            "The following requested event IDs are not present in the ROOT tree: "
            + ", ".join(str(value) for value in missing)
        )

    return np.asarray(
        [event_to_index[event_id] for event_id in requested_event_ids],
        dtype=int,
    )


def plot_spectrum_examples(
    event_ids,
    truth,
    prediction,
    energy_bins,
    output_dir,
    plot_indices,
    spectrum_q16=None,
    spectrum_q84=None,
):
    for index in plot_indices:
        event_id = int(event_ids[index])
        true_mean = np.sum(truth[index] * energy_bins)
        predicted_mean = np.sum(prediction[index] * energy_bins)

        fig, ax = plt.subplots(figsize=(9, 5))
        _draw_spectrum_comparison(
            ax,
            truth[index],
            prediction[index],
            energy_bins,
            true_mean,
            predicted_mean,
            event_id,
            None if spectrum_q16 is None else spectrum_q16[index],
            None if spectrum_q84 is None else spectrum_q84[index],
        )
        fig.tight_layout()

        filename = os.path.join(
            output_dir,
            f"spectrum_event_{event_id}.png",
        )
        fig.savefig(filename, dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Create a 2x2 overview when exactly four events were selected.
    if len(plot_indices) == 4:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for panel, index in enumerate(plot_indices):
            true_mean = np.sum(truth[index] * energy_bins)
            predicted_mean = np.sum(prediction[index] * energy_bins)

            _draw_spectrum_comparison(
                axes.flat[panel],
                truth[index],
                prediction[index],
                energy_bins,
                true_mean,
                predicted_mean,
                int(event_ids[index]),
                None if spectrum_q16 is None else spectrum_q16[index],
                None if spectrum_q84 is None else spectrum_q84[index],
            )

        fig.tight_layout()
        fig.savefig(
            os.path.join(output_dir, "reconstructed_spectra_examples.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

    return plot_indices


def plot_peak_position(
    true_peak_energy,
    predicted_peak_energy,
    peak_error,
    output_dir,
):
    plt.figure(figsize=(7, 7))

    plt.scatter(
        true_peak_energy,
        predicted_peak_energy,
        alpha=0.5,
    )

    min_energy = min(
        np.min(true_peak_energy),
        np.min(predicted_peak_energy),
    )
    max_energy = max(
        np.max(true_peak_energy),
        np.max(predicted_peak_energy),
    )
    if np.isclose(min_energy, max_energy):
        margin = max(1.0, 0.05 * abs(min_energy))
        min_energy -= margin
        max_energy += margin

    plt.plot(
        [min_energy, max_energy],
        [min_energy, max_energy],
        linestyle="--",
        linewidth=2,
        label="Ideal reconstruction",
    )

    plt.xlabel("True peak position [MeV]")
    plt.ylabel("Predicted peak position [MeV]")
    plt.title("True vs predicted peak position")

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "peak_position_scatter.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(peak_error, bins=100, range=(-70, 50))
    plt.axvline(
        0.0,
        linestyle="--",
        linewidth=2,
        label="Zero error",
    )
    plt.xlabel("Peak position error [MeV]")
    plt.ylabel("Number of test events")
    plt.title("Distribution of peak position errors")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "peak_position_error_histogram.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def plot_photon_multiplicity(
    event_ids,
    true_n_primary_gammas,
    mean_n_primary_gammas,
    q16_n_primary_gammas,
    q84_n_primary_gammas,
    output_dir,
):
    """Plot true versus inferred photon multiplicity and its residuals."""
    error = mean_n_primary_gammas - true_n_primary_gammas
    relative_error_percent = 100.0 * error / true_n_primary_gammas

    min_count = float(min(np.min(true_n_primary_gammas), np.min(mean_n_primary_gammas)))
    max_count = float(max(np.max(true_n_primary_gammas), np.max(mean_n_primary_gammas)))
    margin = max(100.0, 0.05 * (max_count - min_count))
    plot_min = max(0.0, min_count - margin)
    plot_max = max_count + margin

    # True versus posterior-mean photon multiplicity.
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.vlines(
        true_n_primary_gammas,
        q16_n_primary_gammas,
        q84_n_primary_gammas,
        alpha=0.25,
        linewidth=0.8,
        label="68% credible intervals",
    )
    ax.scatter(
        true_n_primary_gammas,
        mean_n_primary_gammas,
        alpha=0.5,
        label="Posterior means",
        zorder=3,
    )
    ax.plot(
        [plot_min, plot_max],
        [plot_min, plot_max],
        linestyle="--",
        linewidth=2,
        label="Ideal reconstruction",
    )
    ax.set_xlim(plot_min, plot_max)
    ax.set_ylim(plot_min, plot_max)
    ax.set_xlabel("True number of primary gamma rays")
    ax.set_ylabel("Posterior mean number of primary gamma rays")
    ax.set_title("True vs inferred photon multiplicity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    filename = os.path.join(output_dir, "n_primary_gammas_true_vs_predicted.png")
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Absolute residual in number of primary gamma rays.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(error, bins=60)
    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=2,
        label="Zero error",
    )
    ax.set_xlabel("Inferred - true number of primary gamma rays")
    ax.set_ylabel("Number of events")
    ax.set_title("Photon-multiplicity reconstruction errors")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    filename = os.path.join(output_dir, "n_primary_gammas_error_histogram.png")
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Relative residual in percent.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(relative_error_percent, bins=80, range=(-25, 55))
    ax.axvline(
        0.0,
        linestyle="--",
        linewidth=2,
        label="Zero error",
    )
    ax.set_xlabel("Relative photon-multiplicity error [%]")
    ax.set_ylabel("Number of events")
    ax.set_title("Relative photon-multiplicity reconstruction errors")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    filename = os.path.join(output_dir, "n_primary_gammas_relative_error_histogram.png")
    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Check whether the central 68% posterior intervals contain the true count.
    covered = (true_n_primary_gammas >= q16_n_primary_gammas) & (
        true_n_primary_gammas <= q84_n_primary_gammas
    )
    coverage = float(np.mean(covered))
    interval_width = q84_n_primary_gammas - q16_n_primary_gammas

    print("\nPhoton multiplicity reconstruction:")
    print("  Mean true number of primary gamma rays:", np.mean(true_n_primary_gammas))
    print(
        "  Mean inferred number of primary gamma rays:", np.mean(mean_n_primary_gammas)
    )
    print("  Mean error:", np.mean(error), "gamma rays")
    print("  Mean absolute error:", np.mean(np.abs(error)), "gamma rays")
    print("  RMSE:", np.sqrt(np.mean(error**2)), "gamma rays")
    print(
        "  Mean absolute relative error:", np.mean(np.abs(relative_error_percent)), "%"
    )
    print("  Mean 68% interval width:", np.mean(interval_width), "gamma rays")
    print("  68% interval coverage:", 100.0 * coverage, "%")
    print("  Multiplicity plots saved in:", output_dir)

    return error, relative_error_percent, coverage


def plot_dose_equivalent(
    true_hstar10,
    predicted_hstar10,
    output_dir,
):
    hstar10_error = predicted_hstar10 - true_hstar10
    relative_error = hstar10_error / true_hstar10

    plt.figure(figsize=(7, 7))
    plt.scatter(
        true_hstar10,
        predicted_hstar10,
        alpha=0.5,
    )

    min_hstar10 = min(
        np.min(true_hstar10),
        np.min(predicted_hstar10),
    )
    max_hstar10 = max(
        np.max(true_hstar10),
        np.max(predicted_hstar10),
    )
    if np.isclose(min_hstar10, max_hstar10):
        margin = max(1.0e-15, 0.05 * abs(min_hstar10))
        min_hstar10 -= margin
        max_hstar10 += margin

    plt.plot(
        [min_hstar10, max_hstar10],
        [min_hstar10, max_hstar10],
        linestyle="--",
        linewidth=2,
        label="Ideal reconstruction",
    )

    plt.xlabel("True H*(10) [Sv]")
    plt.ylabel("Predicted H*(10) [Sv]")
    plt.title("True vs predicted ambient dose equivalent")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "Hstar10_true_vs_predicted.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(hstar10_error, bins=30)
    plt.axvline(
        0.0,
        linestyle="--",
        linewidth=2,
        label="Zero error",
    )
    plt.xlabel("H*(10) error [Sv]")
    plt.ylabel("Number of test events")
    plt.title("Distribution of H*(10) reconstruction errors")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "Hstar10_error_histogram.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    relative_error_percent = relative_error * 100.0

    plt.figure(figsize=(8, 5))
    plt.hist(relative_error_percent, bins=100, range=(-25, 55))
    plt.axvline(
        0.0,
        linestyle="--",
        linewidth=2,
        label="Zero error",
    )
    plt.xlabel("Relative H*(10) error [%]")
    plt.ylabel("Number of test events")
    plt.title("Distribution of relative H*(10) reconstruction errors")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "Hstar10_relative_error_histogram.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()

    return hstar10_error, relative_error


def plot_reconstruction_time(reconstruction_time_ms, output_dir):
    """Plot the distribution of Bayesian reconstruction times per event."""
    if reconstruction_time_ms is None:
        print(
            "WARNING: Branch 'reconstruction_time_ms' was not found. "
            "The reconstruction-time plot will be skipped."
        )
        return None

    mean_time = float(np.mean(reconstruction_time_ms))
    median_time = float(np.median(reconstruction_time_ms))
    std_time = (
        float(np.std(reconstruction_time_ms, ddof=1))
        if len(reconstruction_time_ms) > 1
        else 0.0
    )
    p90_time = float(np.percentile(reconstruction_time_ms, 90.0))

    plt.figure(figsize=(8, 5))
    plt.hist(reconstruction_time_ms, bins=30)
    plt.axvline(
        mean_time,
        linestyle="--",
        linewidth=2,
        label=f"Mean = {mean_time:.2f} ms",
    )
    plt.axvline(
        median_time,
        linestyle=":",
        linewidth=2,
        label=f"Median = {median_time:.2f} ms",
    )
    plt.xlabel("Reconstruction time per event [ms]")
    plt.ylabel("Number of events")
    plt.title("Distribution of Bayesian reconstruction times")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = os.path.join(
        output_dir,
        "reconstruction_time_per_event.png",
    )
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()

    print("\nBayesian reconstruction time:")
    print("  Number of timed events:", len(reconstruction_time_ms))
    print("  Mean:", mean_time, "ms/event")
    print("  Median:", median_time, "ms/event")
    print("  Standard deviation:", std_time, "ms")
    print("  90th percentile:", p90_time, "ms/event")
    print("  Mean reconstruction rate:", 1000.0 / mean_time, "events/s")
    print("  Timing plot saved in:", filename)

    return filename


# ============================================================
# Main analysis
# ============================================================


def main():
    args = parse_arguments()

    if args.n_plots < 1:
        raise ValueError("--n-plots must be at least 1.")
    if args.photons <= 0:
        raise ValueError("--photons must be positive.")
    if args.area_cm2 <= 0.0:
        raise ValueError("--area-cm2 must be positive.")

    os.makedirs(args.output_dir, exist_ok=True)

    results = load_bayesian_results(args.input, args.tree)
    event_ids = results["event_ids"]
    truth = results["truth"]
    prediction = results["prediction"]
    spectrum_q16 = results["spectrum_q16"]
    spectrum_q84 = results["spectrum_q84"]
    reconstruction_time_ms = results["reconstruction_time_ms"]
    multiplicity_inference_enabled = results["multiplicity_inference_enabled"]
    true_n_primary_gammas = results["true_n_primary_gammas"]
    mean_n_primary_gammas = results["mean_n_primary_gammas"]
    n_primary_gammas_q16 = results["n_primary_gammas_q16"]
    n_primary_gammas_q84 = results["n_primary_gammas_q84"]

    n_events = len(event_ids)
    bin_width = (ENERGY_MAX - ENERGY_MIN) / N_BINS
    energy_bins = ENERGY_MIN + (np.arange(N_BINS) + 0.5) * bin_width

    print("Bayesian results loaded:")
    print("  Input file:", args.input)
    print("  Number of reconstructed events:", n_events)
    print("  Number of energy bins:", N_BINS)
    print("  Energy range:", f"{ENERGY_MIN}--{ENERGY_MAX} MeV")
    print(
        "  Photon-multiplicity inference:",
        "enabled" if multiplicity_inference_enabled else "disabled",
    )

    if n_events < 100:
        print(
            "WARNING: The ROOT file contains fewer than 100 events. "
            "The event-level scatter plots and histograms are only "
            "illustrative and should not be interpreted as dataset-wide "
            "performance measurements."
        )

    # Reconstructed and true mean photon energies.
    true_mean = np.sum(truth * energy_bins[None, :], axis=1)
    predicted_mean = np.sum(prediction * energy_bins[None, :], axis=1)
    mean_error = predicted_mean - true_mean

    print("\nSpectral mean:")
    print("  Mean error:", np.mean(mean_error), "MeV")
    print("  Mean absolute error:", np.mean(np.abs(mean_error)), "MeV")

    # Peak-position reconstruction using the same local-maximum definition.
    true_peak_energy = np.full(n_events, np.nan)
    predicted_peak_energy = np.full(n_events, np.nan)

    for index in range(n_events):
        true_index = find_spectral_peak(truth[index], energy_bins, args.peak_min_energy)
        predicted_index = find_spectral_peak(
            prediction[index], energy_bins, args.peak_min_energy
        )

        if true_index is not None:
            true_peak_energy[index] = energy_bins[true_index]
        if predicted_index is not None:
            predicted_peak_energy[index] = energy_bins[predicted_index]

    valid_peaks = np.isfinite(true_peak_energy) & np.isfinite(predicted_peak_energy)
    if not np.any(valid_peaks):
        raise RuntimeError("No valid true/predicted peak pairs were found.")

    true_peak_valid = true_peak_energy[valid_peaks]
    predicted_peak_valid = predicted_peak_energy[valid_peaks]
    peak_error = predicted_peak_valid - true_peak_valid

    print("\nPeak position:")
    print(
        "  Events with valid true and predicted peaks:",
        np.count_nonzero(valid_peaks),
        "/",
        n_events,
    )
    print("  Mean error:", np.mean(peak_error), "MeV")
    print("  Mean absolute error:", np.mean(np.abs(peak_error)), "MeV")
    print("  RMSE:", np.sqrt(np.mean(peak_error**2)), "MeV")

    plot_indices = select_spectrum_event_indices(
        event_ids,
        args.events,
        args.n_plots,
    )

    if spectrum_q16 is None:
        print(
            "WARNING: 'spectrum_q16' and 'spectrum_q84' are not available. "
            "Spectrum plots will be produced without 68% error bars. "
            "Rerun BayesianUnfolding.C with these branches enabled to include them."
        )

    plot_spectrum_examples(
        event_ids,
        truth,
        prediction,
        energy_bins,
        args.output_dir,
        plot_indices,
        spectrum_q16,
        spectrum_q84,
    )
    plot_peak_position(
        true_peak_valid,
        predicted_peak_valid,
        peak_error,
        args.output_dir,
    )

    if multiplicity_inference_enabled:
        multiplicity_error, multiplicity_relative_error, multiplicity_coverage = (
            plot_photon_multiplicity(
                event_ids,
                true_n_primary_gammas,
                mean_n_primary_gammas,
                n_primary_gammas_q16,
                n_primary_gammas_q84,
                args.output_dir,
            )
        )
        dose_true_photon_counts = true_n_primary_gammas
        dose_predicted_photon_counts = mean_n_primary_gammas
        print("\nH*(10) will use event-wise true and inferred photon multiplicities.")
        print(
            "NOTE: The predicted H*(10) is a plug-in estimate based on the "
            "posterior-mean photon count and posterior-mean normalized spectrum. "
            "The ROOT output does not contain joint posterior samples of photon "
            "count and spectrum, so their posterior correlation cannot be included."
        )
    else:
        dose_true_photon_counts = (
            true_n_primary_gammas if true_n_primary_gammas is not None else args.photons
        )
        dose_predicted_photon_counts = args.photons
        if true_n_primary_gammas is not None:
            print(
                "\nMultiplicity inference is disabled: H*(10) uses the true "
                "event-wise photon count for the reference and the fixed assumed "
                f"count ({args.photons}) for the reconstruction."
            )
        else:
            print(
                "\nUsing the fixed photon count for both H*(10) reference and "
                "reconstruction:",
                args.photons,
                "gamma rays per pulse.",
            )

    # Interpolate the fluence-to-H*(10) coefficients at the 50 bin centers.
    conversion_factor_bins = np.interp(
        energy_bins,
        CONVERSION_ENERGY_MEV,
        CONVERSION_FACTOR_SV_CM2,
    )

    true_hstar10 = calculate_dose_equivalent(
        truth,
        conversion_factor_bins,
        dose_true_photon_counts,
        args.area_cm2,
    )
    predicted_hstar10 = calculate_dose_equivalent(
        prediction,
        conversion_factor_bins,
        dose_predicted_photon_counts,
        args.area_cm2,
    )

    hstar10_error, hstar10_relative_error = plot_dose_equivalent(
        true_hstar10,
        predicted_hstar10,
        args.output_dir,
    )

    print("\nAmbient dose equivalent H*(10):")
    print("  Mean true H*(10):", np.mean(true_hstar10), "Sv")
    print("  Mean predicted H*(10):", np.mean(predicted_hstar10), "Sv")
    print("  Mean error:", np.mean(hstar10_error), "Sv")
    print("  Mean absolute error:", np.mean(np.abs(hstar10_error)), "Sv")
    print("  RMSE:", np.sqrt(np.mean(hstar10_error**2)), "Sv")
    print(
        "  Mean absolute relative error:",
        np.mean(np.abs(hstar10_relative_error)) * 100.0,
        "%",
    )

    spectral_mae = np.mean(np.abs(prediction - truth))
    print("\nGlobal spectral MAE:", spectral_mae)

    # Plot per-event reconstruction time when the timing branch is available.
    plot_reconstruction_time(reconstruction_time_ms, args.output_dir)

    print(
        "\nSpectrum examples plotted for event IDs:", event_ids[plot_indices].tolist()
    )
    print("Plots saved in:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
