#!/usr/bin/env python3
"""Train a multi-task network to reconstruct gamma spectra and pulse multiplicity."""

import argparse
import copy
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import uproot
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============================================================
# Configuration
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Train a neural network to reconstruct the normalized gamma spectrum "
        "and the number of primary gamma rays per pulse."
    )
)
parser.add_argument(
    "--input",
    required=True,
    help="Input ROOT file containing the LayerSignals TTree.",
)
parser.add_argument(
    "--events",
    type=int,
    nargs="+",
    default=None,
    metavar="EVENT_ID",
    help=(
        "Geant4 event IDs to use for the individual spectrum plots, e.g. "
        "--events 0 12 25. Requested events are reserved for the test set "
        "so that they are not used during training."
    ),
)
args = parser.parse_args()

ROOT_FILE = args.input
TREE_NAME = "LayerSignals"

N_LAYERS = 180
N_BINS = 50

ENERGY_MIN = 0.1
ENERGY_MAX = 500.0

MIN_PRIMARY_GAMMAS = 1000
MAX_PRIMARY_GAMMAS = 10000

RANDOM_SEED = 42

EPOCHS = 1000
LEARNING_RATE = 1e-3
PATIENCE = 75

# The multiplicity target is normalized to [0, 1]. This weight balances
# its scalar regression loss against the per-bin spectral MSE.
MULTIPLICITY_LOSS_WEIGHT = 1.0e-3

# Use a separate directory to preserve plots produced by the original script.
PLOT_DIR = "plots_accelerator_gammas"
os.makedirs(PLOT_DIR, exist_ok=True)

# ============================================================
# Reproducibility
# ============================================================

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ============================================================
# Load ROOT dataset
# ============================================================

with uproot.open(ROOT_FILE) as root_file:
    if TREE_NAME not in root_file:
        raise KeyError(
            f"TTree '{TREE_NAME}' was not found in '{ROOT_FILE}'. "
            f"Available ROOT objects: {', '.join(root_file.keys())}"
        )

    tree = root_file[TREE_NAME]
    required_branches = [
        "event",
        "n_primary_gammas",
        "layer_edep_MeV",
        "gamma_spectrum",
        "generated_mean_MeV",
        "generated_sigma_MeV",
    ]
    available_branches = set(tree.keys())
    missing_branches = [
        branch for branch in required_branches if branch not in available_branches
    ]
    if missing_branches:
        raise KeyError(
            "The input ROOT tree is missing required branch(es): "
            + ", ".join(missing_branches)
        )

    data = tree.arrays(required_branches, library="np")

# ============================================================
# Build input and target arrays
# ============================================================

# Detector input: one feature for each scintillator layer.
X = np.stack(data["layer_edep_MeV"]).astype(np.float32)

# True incident gamma spectrum and pulse multiplicity.
Y_counts = np.stack(data["gamma_spectrum"]).astype(np.float64)
N_primary = np.asarray(data["n_primary_gammas"], dtype=np.float64)

# Original Geant4 event identifiers.
event_ids = np.asarray(data["event"], dtype=np.int64)

# Keep the generated spectral parameters for compatibility with the
# original dataset diagnostics.
generated_mean = np.asarray(data["generated_mean_MeV"], dtype=float)
generated_sigma = np.asarray(data["generated_sigma_MeV"], dtype=float)

if X.ndim != 2 or X.shape[1] != N_LAYERS:
    raise ValueError(
        f"Expected detector inputs with shape (n_events, {N_LAYERS}); "
        f"received {X.shape}."
    )
if Y_counts.ndim != 2 or Y_counts.shape[1] != N_BINS:
    raise ValueError(
        f"Expected gamma spectra with shape (n_events, {N_BINS}); "
        f"received {Y_counts.shape}."
    )
if len(X) == 0:
    raise ValueError("The input ROOT tree contains no events.")
if not (len(X) == len(Y_counts) == len(N_primary) == len(event_ids)):
    raise ValueError("Input branches contain different numbers of events.")
if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y_counts)):
    raise ValueError("Detector inputs or gamma spectra contain non-finite values.")
if np.any(Y_counts < 0.0):
    raise ValueError("The true gamma spectrum contains negative bin counts.")
if not np.all(np.isfinite(N_primary)):
    raise ValueError("Branch 'n_primary_gammas' contains non-finite values.")
if not np.allclose(N_primary, np.rint(N_primary), rtol=0.0, atol=1.0e-8):
    raise ValueError("Branch 'n_primary_gammas' must contain integer values.")

N_primary = np.rint(N_primary).astype(np.int64)
if np.any(N_primary < MIN_PRIMARY_GAMMAS) or np.any(N_primary > MAX_PRIMARY_GAMMAS):
    raise ValueError(
        "The primary-gamma multiplicities must lie in the configured range "
        f"[{MIN_PRIMARY_GAMMAS}, {MAX_PRIMARY_GAMMAS}]. "
        f"Observed range: [{N_primary.min()}, {N_primary.max()}]."
    )

spectrum_sums = Y_counts.sum(axis=1)
if np.any(spectrum_sums <= 0.0):
    raise ValueError("At least one event has an empty generated gamma spectrum.")
if not np.allclose(spectrum_sums, N_primary, rtol=0.0, atol=0.0):
    max_difference = float(np.max(np.abs(spectrum_sums - N_primary)))
    raise ValueError(
        "The sum of 'gamma_spectrum' does not match 'n_primary_gammas' "
        f"for every event (maximum difference: {max_difference})."
    )

# Normalize the spectrum to obtain a probability distribution.
Y = (Y_counts / spectrum_sums[:, None]).astype(np.float32)

print("Dataset shape:")
print("X:", X.shape)
print("Y:", Y.shape)
print("N_primary:", N_primary.shape)
print()
print("Number of events:", len(X))
print("Number of detector layers:", X.shape[1])
print("Number of energy bins:", Y.shape[1])
print(
    "Primary-gamma multiplicity range:",
    f"{N_primary.min()}--{N_primary.max()}",
)
print(
    "Primary-gamma multiplicity mean:",
    f"{np.mean(N_primary):.2f}",
)

# ============================================================
# Train / validation / test split
# ============================================================

if args.events is None:
    # Preserve the original random split when no event IDs are requested.
    (
        X_train,
        X_temp,
        Y_train,
        Y_temp,
        N_train,
        N_temp,
        event_ids_train,
        event_ids_temp,
    ) = train_test_split(
        X,
        Y,
        N_primary,
        event_ids,
        test_size=0.30,
        random_state=RANDOM_SEED,
    )

    (
        X_val,
        X_test,
        Y_val,
        Y_test,
        N_val,
        N_test,
        event_ids_val,
        event_ids_test,
    ) = train_test_split(
        X_temp,
        Y_temp,
        N_temp,
        event_ids_temp,
        test_size=0.50,
        random_state=RANDOM_SEED,
    )
else:
    # Validate requested event IDs and reserve them exclusively for testing.
    if len(set(args.events)) != len(args.events):
        raise ValueError("--events contains duplicate event IDs.")
    if len(np.unique(event_ids)) != len(event_ids):
        raise ValueError(
            "The ROOT event branch contains duplicate IDs; explicit event "
            "selection would be ambiguous."
        )

    event_id_to_row = {int(event_id): row for row, event_id in enumerate(event_ids)}
    missing_event_ids = [
        event_id for event_id in args.events if event_id not in event_id_to_row
    ]
    if missing_event_ids:
        raise ValueError(
            "The following requested event IDs are not present in the ROOT "
            "dataset: " + ", ".join(str(value) for value in missing_event_ids)
        )

    requested_rows = np.asarray(
        [event_id_to_row[event_id] for event_id in args.events],
        dtype=int,
    )
    remaining_rows = np.setdiff1d(
        np.arange(len(X), dtype=int),
        requested_rows,
        assume_unique=True,
    )
    if len(remaining_rows) < 4:
        raise ValueError(
            "At least four non-requested events are required to create "
            "training, validation and test subsets."
        )

    # Split only the non-requested events, then append the explicitly selected
    # events to the test subset to prevent data leakage from training.
    (
        X_train,
        X_temp,
        Y_train,
        Y_temp,
        N_train,
        N_temp,
        event_ids_train,
        event_ids_temp,
    ) = train_test_split(
        X[remaining_rows],
        Y[remaining_rows],
        N_primary[remaining_rows],
        event_ids[remaining_rows],
        test_size=0.30,
        random_state=RANDOM_SEED,
    )

    (
        X_val,
        X_test_random,
        Y_val,
        Y_test_random,
        N_val,
        N_test_random,
        event_ids_val,
        event_ids_test_random,
    ) = train_test_split(
        X_temp,
        Y_temp,
        N_temp,
        event_ids_temp,
        test_size=0.50,
        random_state=RANDOM_SEED,
    )

    X_test = np.concatenate((X_test_random, X[requested_rows]), axis=0)
    Y_test = np.concatenate((Y_test_random, Y[requested_rows]), axis=0)
    N_test = np.concatenate((N_test_random, N_primary[requested_rows]), axis=0)
    event_ids_test = np.concatenate(
        (event_ids_test_random, event_ids[requested_rows]),
        axis=0,
    )

print()
print("Dataset split:")
print("Training:", X_train.shape[0])
print("Validation:", X_val.shape[0])
print("Test:", X_test.shape[0])

# ============================================================
# Standardize detector inputs
# ============================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Normalize the multiplicity target to [0, 1] for stable regression.
N_train_scaled = (N_train - MIN_PRIMARY_GAMMAS) / (
    MAX_PRIMARY_GAMMAS - MIN_PRIMARY_GAMMAS
)
N_val_scaled = (N_val - MIN_PRIMARY_GAMMAS) / (MAX_PRIMARY_GAMMAS - MIN_PRIMARY_GAMMAS)
N_test_scaled = (N_test - MIN_PRIMARY_GAMMAS) / (
    MAX_PRIMARY_GAMMAS - MIN_PRIMARY_GAMMAS
)

# ============================================================
# Convert to PyTorch tensors
# ============================================================

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

Y_train = torch.tensor(Y_train, dtype=torch.float32)
Y_val = torch.tensor(Y_val, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.float32)

N_train_scaled = torch.tensor(N_train_scaled, dtype=torch.float32)
N_val_scaled = torch.tensor(N_val_scaled, dtype=torch.float32)
N_test_scaled = torch.tensor(N_test_scaled, dtype=torch.float32)

# ============================================================
# Multi-task neural network
# ============================================================


class SpectrumNet(nn.Module):
    """Shared network with separate spectral and multiplicity output heads."""

    def __init__(self):
        super().__init__()

        self.shared_network = nn.Sequential(
            nn.Linear(N_LAYERS, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.spectrum_head = nn.Linear(128, N_BINS)
        self.multiplicity_head = nn.Sequential(
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        features = self.shared_network(x)
        spectrum_logits = self.spectrum_head(features)
        multiplicity_scaled = self.multiplicity_head(features).squeeze(1)
        return spectrum_logits, multiplicity_scaled


model = SpectrumNet()

train_losses = []
val_losses = []
train_spectrum_losses = []
val_spectrum_losses = []
train_multiplicity_losses = []
val_multiplicity_losses = []

best_val_loss = float("inf")
best_model_state = None
best_epoch = 0
epochs_without_improvement = 0

# ============================================================
# Loss and optimizer
# ============================================================

spectrum_loss_function = nn.MSELoss()
multiplicity_loss_function = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

# ============================================================
# Training
# ============================================================

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()

    train_logits, train_multiplicity_prediction = model(X_train)
    train_spectrum_prediction = torch.softmax(train_logits, dim=1)

    train_spectrum_loss = spectrum_loss_function(
        train_spectrum_prediction,
        Y_train,
    )
    train_multiplicity_loss = multiplicity_loss_function(
        train_multiplicity_prediction,
        N_train_scaled,
    )
    train_loss = (
        train_spectrum_loss + MULTIPLICITY_LOSS_WEIGHT * train_multiplicity_loss
    )

    train_loss.backward()
    optimizer.step()

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    model.eval()
    with torch.no_grad():
        val_logits, val_multiplicity_prediction = model(X_val)
        val_spectrum_prediction = torch.softmax(val_logits, dim=1)

        val_spectrum_loss = spectrum_loss_function(
            val_spectrum_prediction,
            Y_val,
        )
        val_multiplicity_loss = multiplicity_loss_function(
            val_multiplicity_prediction,
            N_val_scaled,
        )
        val_loss = val_spectrum_loss + MULTIPLICITY_LOSS_WEIGHT * val_multiplicity_loss

    train_loss_value = float(train_loss.item())
    val_loss_value = float(val_loss.item())
    train_spectrum_loss_value = float(train_spectrum_loss.item())
    val_spectrum_loss_value = float(val_spectrum_loss.item())
    train_multiplicity_loss_value = float(train_multiplicity_loss.item())
    val_multiplicity_loss_value = float(val_multiplicity_loss.item())

    train_losses.append(train_loss_value)
    val_losses.append(val_loss_value)
    train_spectrum_losses.append(train_spectrum_loss_value)
    val_spectrum_losses.append(val_spectrum_loss_value)
    train_multiplicity_losses.append(train_multiplicity_loss_value)
    val_multiplicity_losses.append(val_multiplicity_loss_value)

    # --------------------------------------------------------
    # Save best model using the combined validation loss
    # --------------------------------------------------------

    if val_loss_value < best_val_loss:
        best_val_loss = val_loss_value
        best_epoch = epoch + 1
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1:4d} | "
            f"Train total = {train_loss_value:.6e} | "
            f"Val total = {val_loss_value:.6e} | "
            f"Val spectrum = {val_spectrum_loss_value:.6e} | "
            f"Val multiplicity = {val_multiplicity_loss_value:.6e}"
        )

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    if epochs_without_improvement >= PATIENCE:
        print()
        print(
            f"Early stopping at epoch {epoch + 1}. "
            f"Best validation loss at epoch {best_epoch}."
        )
        break

if best_model_state is None:
    raise RuntimeError("Training did not produce a valid model checkpoint.")

# ============================================================
# Restore best model
# ============================================================

model.load_state_dict(best_model_state)

print()
print("Best epoch:", best_epoch)
print("Best combined validation loss:", best_val_loss)
print("Best validation spectral loss:", val_spectrum_losses[best_epoch - 1])
print(
    "Best validation multiplicity loss:",
    val_multiplicity_losses[best_epoch - 1],
)

# ============================================================
# Training history plot
# ============================================================

plt.figure(figsize=(8, 5))
epochs_completed = np.arange(1, len(train_losses) + 1)

plt.plot(
    epochs_completed,
    train_losses,
    label="Training loss",
    linewidth=2,
)
plt.plot(
    epochs_completed,
    val_losses,
    label="Validation loss",
    linewidth=2,
)
plt.axvline(
    best_epoch,
    linestyle="--",
    linewidth=1.5,
    label=f"Best epoch = {best_epoch}",
)
plt.xlabel("Training epoch")
plt.ylabel("Combined loss")
plt.title("Training history")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

loss_plot_filename = os.path.join(PLOT_DIR, "training_history.png")
plt.savefig(loss_plot_filename, dpi=200, bbox_inches="tight")
plt.close()

print()
print(f"Training history saved in: {loss_plot_filename}")

# ============================================================
# Test and inference timing
# ============================================================

model.eval()
with torch.no_grad():
    # Warm up the model before measuring inference latency.
    warmup_input = X_test[:1]
    for _ in range(10):
        _ = model(warmup_input)

    inference_time_ms = np.empty(len(X_test), dtype=float)
    test_spectrum_predictions = []
    test_multiplicity_predictions_scaled = []

    # Measure the joint spectrum and multiplicity inference for each pulse.
    for event_index in range(len(X_test)):
        event_input = X_test[event_index : event_index + 1]

        start_time = time.perf_counter()
        event_logits, event_multiplicity_scaled = model(event_input)
        event_spectrum_prediction = torch.softmax(event_logits, dim=1)
        elapsed_time = time.perf_counter() - start_time

        inference_time_ms[event_index] = elapsed_time * 1000.0
        test_spectrum_predictions.append(event_spectrum_prediction)
        test_multiplicity_predictions_scaled.append(event_multiplicity_scaled)

    test_prediction = torch.cat(test_spectrum_predictions, dim=0)
    test_multiplicity_prediction_scaled = torch.cat(
        test_multiplicity_predictions_scaled,
        dim=0,
    )

    test_spectrum_loss = spectrum_loss_function(test_prediction, Y_test)
    test_multiplicity_loss = multiplicity_loss_function(
        test_multiplicity_prediction_scaled,
        N_test_scaled,
    )
    test_combined_loss = (
        test_spectrum_loss + MULTIPLICITY_LOSS_WEIGHT * test_multiplicity_loss
    )

print()
print("Final test spectral MSE:", float(test_spectrum_loss.item()))
print("Final test normalized multiplicity MSE:", float(test_multiplicity_loss.item()))
print("Final test combined loss:", float(test_combined_loss.item()))

# Convert the normalized multiplicity output back to photon counts.
Y_pred = test_prediction.numpy()
Y_true = Y_test.numpy()
N_gamma_true = N_test.astype(np.float64)
N_gamma_pred = MIN_PRIMARY_GAMMAS + test_multiplicity_prediction_scaled.numpy() * (
    MAX_PRIMARY_GAMMAS - MIN_PRIMARY_GAMMAS
)

# ============================================================
# Neural-network inference timing plot
# ============================================================

mean_inference_time = np.mean(inference_time_ms)
median_inference_time = np.median(inference_time_ms)

print()
print("Neural-network inference time:")
print(f"  Mean: {mean_inference_time:.4f} ms/event")
print(f"  Median: {median_inference_time:.4f} ms/event")
if mean_inference_time > 0.0:
    print(f"  Inference rate: {1000.0 / mean_inference_time:.2f} events/s")

plt.figure(figsize=(8, 5))
plt.hist(inference_time_ms, bins=30)
plt.axvline(
    mean_inference_time,
    linestyle="--",
    linewidth=2,
    label=f"Mean = {mean_inference_time:.4f} ms",
)
plt.axvline(
    median_inference_time,
    linestyle=":",
    linewidth=2,
    label=f"Median = {median_inference_time:.4f} ms",
)
plt.xlabel("Inference time per event [ms]")
plt.ylabel("Number of test events")
plt.title("Distribution of neural-network inference times")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

inference_time_filename = os.path.join(
    PLOT_DIR,
    "inference_time_per_event.png",
)
plt.savefig(inference_time_filename, dpi=200, bbox_inches="tight")
plt.close()
print(f"Inference-time plot saved in: {inference_time_filename}")

# ============================================================
# Energy bin centers
# ============================================================

bin_width = (ENERGY_MAX - ENERGY_MIN) / N_BINS
energy_bins = ENERGY_MIN + (np.arange(N_BINS) + 0.5) * bin_width

# ============================================================
# Fluence-to-ambient-dose-equivalent conversion coefficients
# ============================================================

# Tabulated H*(10) / Phi conversion coefficients in Sv cm^2.
conversion_energy = np.array(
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

conversion_factor = np.array(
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

# Interpolate conversion coefficients at the 50 neural-network bin centers.
conversion_factor_bins = np.interp(
    energy_bins,
    conversion_energy,
    conversion_factor,
)

# ============================================================
# Reconstructed spectral mean
# ============================================================

true_mean = np.sum(Y_true * energy_bins[None, :], axis=1)
pred_mean = np.sum(Y_pred * energy_bins[None, :], axis=1)
mean_error = pred_mean - true_mean

print()
print("Spectral mean:")
print("  Mean error:", np.mean(mean_error), "MeV")
print("  Mean absolute error:", np.mean(np.abs(mean_error)), "MeV")

# ============================================================
# Photon multiplicity reconstruction
# ============================================================

N_gamma_error = N_gamma_pred - N_gamma_true
N_gamma_relative_error = N_gamma_error / N_gamma_true
N_gamma_mae = float(np.mean(np.abs(N_gamma_error)))
N_gamma_rmse = float(np.sqrt(np.mean(N_gamma_error**2)))
N_gamma_mean_error = float(np.mean(N_gamma_error))
N_gamma_mean_absolute_relative_error = float(
    np.mean(np.abs(N_gamma_relative_error)) * 100.0
)

print()
print("Primary-gamma multiplicity:")
print("  Mean true N_gamma:", float(np.mean(N_gamma_true)))
print("  Mean predicted N_gamma:", float(np.mean(N_gamma_pred)))
print("  Mean error:", N_gamma_mean_error, "photons")
print("  Mean absolute error:", N_gamma_mae, "photons")
print("  RMSE:", N_gamma_rmse, "photons")
print(
    "  Mean absolute relative error:",
    N_gamma_mean_absolute_relative_error,
    "%",
)

# True versus predicted photon multiplicity.
plt.figure(figsize=(7, 7))
plt.scatter(N_gamma_true, N_gamma_pred, alpha=0.5)

multiplicity_min = float(min(np.min(N_gamma_true), np.min(N_gamma_pred)))
multiplicity_max = float(max(np.max(N_gamma_true), np.max(N_gamma_pred)))
if np.isclose(multiplicity_min, multiplicity_max):
    multiplicity_margin = max(1.0, 0.05 * abs(multiplicity_min))
else:
    multiplicity_margin = 0.03 * (multiplicity_max - multiplicity_min)
line_min = multiplicity_min - multiplicity_margin
line_max = multiplicity_max + multiplicity_margin

plt.plot(
    [line_min, line_max],
    [line_min, line_max],
    linestyle="--",
    linewidth=2,
    label="Ideal reconstruction",
)
plt.xlabel("True number of primary gamma rays")
plt.ylabel("Predicted number of primary gamma rays")
plt.title("True vs predicted photon multiplicity")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

N_gamma_scatter_filename = os.path.join(
    PLOT_DIR,
    "n_primary_gammas_true_vs_predicted.png",
)
plt.savefig(N_gamma_scatter_filename, dpi=200, bbox_inches="tight")
plt.close()

# Absolute photon-count error distribution.
plt.figure(figsize=(8, 5))
plt.hist(N_gamma_error, bins=60)
plt.axvline(
    0.0,
    linestyle="--",
    linewidth=2,
    label="Zero error",
)
plt.xlabel("Photon multiplicity error [photons]")
plt.ylabel("Number of test events")
plt.title("Distribution of photon multiplicity reconstruction errors")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

N_gamma_error_filename = os.path.join(
    PLOT_DIR,
    "n_primary_gammas_error_histogram.png",
)
plt.savefig(N_gamma_error_filename, dpi=200, bbox_inches="tight")
plt.close()

# Relative photon-count error distribution.
N_gamma_relative_error_percent = N_gamma_relative_error * 100.0
plt.figure(figsize=(8, 5))
plt.hist(N_gamma_relative_error_percent, bins=100)
plt.axvline(
    0.0,
    linestyle="--",
    linewidth=2,
    label="Zero error",
)
plt.xlabel("Relative photon multiplicity error [%]")
plt.ylabel("Number of test events")
plt.title("Distribution of relative photon multiplicity errors")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

N_gamma_relative_error_filename = os.path.join(
    PLOT_DIR,
    "n_primary_gammas_relative_error_histogram.png",
)
plt.savefig(N_gamma_relative_error_filename, dpi=200, bbox_inches="tight")
plt.close()

print("Photon-multiplicity scatter plot saved in:", N_gamma_scatter_filename)
print("Photon-multiplicity error histogram saved in:", N_gamma_error_filename)
print(
    "Relative photon-multiplicity error histogram saved in:",
    N_gamma_relative_error_filename,
)

# ============================================================
# Ambient dose equivalent H*(10)
# ============================================================

# Transverse detector area: 10 cm x 10 cm = 100 cm^2.
DETECTOR_AREA_CM2 = 100.0

# The truth uses the generated photon multiplicity, while the prediction
# uses the network-inferred multiplicity for each test pulse.
true_fluence = N_gamma_true[:, None] * Y_true / DETECTOR_AREA_CM2
pred_fluence = N_gamma_pred[:, None] * Y_pred / DETECTOR_AREA_CM2

# Fold the fluence spectrum with the energy-dependent H*(10) coefficients.
true_Hstar10 = np.sum(
    true_fluence * conversion_factor_bins[None, :],
    axis=1,
)
pred_Hstar10 = np.sum(
    pred_fluence * conversion_factor_bins[None, :],
    axis=1,
)

# ============================================================
# H*(10) errors
# ============================================================

Hstar10_error = pred_Hstar10 - true_Hstar10
Hstar10_relative_error = Hstar10_error / true_Hstar10

Hstar10_mae = np.mean(np.abs(Hstar10_error))
Hstar10_rmse = np.sqrt(np.mean(Hstar10_error**2))
Hstar10_mean_error = np.mean(Hstar10_error)
Hstar10_mean_absolute_relative_error = np.mean(np.abs(Hstar10_relative_error)) * 100.0

print()
print("Ambient dose equivalent H*(10):")
print("  Mean true H*(10):", np.mean(true_Hstar10), "Sv")
print("  Mean predicted H*(10):", np.mean(pred_Hstar10), "Sv")
print("  Mean error:", Hstar10_mean_error, "Sv")
print("  Mean absolute error:", Hstar10_mae, "Sv")
print("  RMSE:", Hstar10_rmse, "Sv")
print(
    "  Mean absolute relative error:",
    Hstar10_mean_absolute_relative_error,
    "%",
)

# ============================================================
# Global spectral MAE
# ============================================================

spectral_mae = np.mean(np.abs(Y_pred - Y_true))
print()
print("Global spectral MAE:", spectral_mae)

# ============================================================
# Local peak finder
# ============================================================


def find_spectral_peak(spectrum, min_energy_MeV=50.0):
    """Find the global maximum after excluding the low-energy bins."""
    spectrum = np.asarray(spectrum, dtype=float)
    valid_indices = np.where(energy_bins >= min_energy_MeV)[0]
    if len(valid_indices) == 0:
        return None
    local_index = np.argmax(spectrum[valid_indices])
    return valid_indices[local_index]


# ============================================================
# Peak position reconstruction using local maxima
# ============================================================

true_peak_energy = np.full(len(Y_true), np.nan)
pred_peak_energy = np.full(len(Y_pred), np.nan)

for i in range(len(Y_true)):
    true_index = find_spectral_peak(Y_true[i])
    pred_index = find_spectral_peak(Y_pred[i])

    if true_index is not None:
        true_peak_energy[i] = energy_bins[true_index]
    if pred_index is not None:
        pred_peak_energy[i] = energy_bins[pred_index]

valid_peaks = np.isfinite(true_peak_energy) & np.isfinite(pred_peak_energy)
true_peak_valid = true_peak_energy[valid_peaks]
pred_peak_valid = pred_peak_energy[valid_peaks]
peak_error = pred_peak_valid - true_peak_valid

print(
    "Events with a detected true and predicted peak:",
    np.count_nonzero(valid_peaks),
    "/",
    len(Y_true),
)
if not np.any(valid_peaks):
    raise RuntimeError("No test events have both a valid true and predicted peak.")

# ============================================================
# Peak position statistics
# ============================================================

peak_mean_error = np.mean(peak_error)
peak_mae = np.mean(np.abs(peak_error))
peak_rmse = np.sqrt(np.mean(peak_error**2))

print()
print("Peak position:")
print("  Mean error:", peak_mean_error, "MeV")
print("  Mean absolute error:", peak_mae, "MeV")
print("  RMSE:", peak_rmse, "MeV")

# ============================================================
# True vs predicted peak position
# ============================================================

plt.figure(figsize=(7, 7))
plt.scatter(true_peak_valid, pred_peak_valid, alpha=0.5)

min_energy = float(min(np.min(true_peak_valid), np.min(pred_peak_valid)))
max_energy = float(max(np.max(true_peak_valid), np.max(pred_peak_valid)))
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

peak_scatter_filename = os.path.join(PLOT_DIR, "peak_position_scatter.png")
plt.savefig(peak_scatter_filename, dpi=200, bbox_inches="tight")
plt.close()

print()
print(f"Peak-position scatter plot saved in: {peak_scatter_filename}")

# ============================================================
# Peak position error distribution
# ============================================================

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

peak_error_hist_filename = os.path.join(
    PLOT_DIR,
    "peak_position_error_histogram.png",
)
plt.savefig(peak_error_hist_filename, dpi=200, bbox_inches="tight")
plt.close()
print(f"Peak-error histogram saved in: {peak_error_hist_filename}")

# ============================================================
# Save reconstructed spectra plots
# ============================================================

N_PLOTS = 20
if args.events is None:
    plot_indices = np.linspace(
        0,
        len(Y_test) - 1,
        min(N_PLOTS, len(Y_test)),
        dtype=int,
    )
else:
    event_id_to_test_index = {
        int(event_id): index for index, event_id in enumerate(event_ids_test)
    }
    plot_indices = np.asarray(
        [event_id_to_test_index[event_id] for event_id in args.events],
        dtype=int,
    )
    print("\nExplicit spectrum-plot event IDs:", args.events)

for plot_number, index in enumerate(plot_indices):
    plt.figure(figsize=(9, 5))
    plt.step(
        energy_bins,
        Y_true[index],
        where="mid",
        label="Truth",
        linewidth=2,
    )
    plt.step(
        energy_bins,
        Y_pred[index],
        where="mid",
        label="ML prediction",
        linewidth=2,
    )
    plt.xlabel("Gamma energy [MeV]")
    plt.ylabel("Normalized counts")
    plt.title(
        f"Event {event_ids_test[index]} | "
        f"True mean = {true_mean[index]:.2f} MeV | "
        f"Predicted mean = {pred_mean[index]:.2f} MeV"
    )
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = os.path.join(
        PLOT_DIR,
        f"spectrum_event_{event_ids_test[index]}.png",
    )
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()

print()
print(f"Event plots saved in: {PLOT_DIR}/")

# ============================================================
# True vs predicted H*(10)
# ============================================================

plt.figure(figsize=(7, 7))
plt.scatter(true_Hstar10, pred_Hstar10, alpha=0.5)

min_Hstar10 = float(min(np.min(true_Hstar10), np.min(pred_Hstar10)))
max_Hstar10 = float(max(np.max(true_Hstar10), np.max(pred_Hstar10)))
if np.isclose(min_Hstar10, max_Hstar10):
    margin_Hstar10 = max(1.0e-15, 0.05 * abs(min_Hstar10))
    min_Hstar10 -= margin_Hstar10
    max_Hstar10 += margin_Hstar10

plt.plot(
    [min_Hstar10, max_Hstar10],
    [min_Hstar10, max_Hstar10],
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

Hstar10_scatter_filename = os.path.join(
    PLOT_DIR,
    "Hstar10_true_vs_predicted.png",
)
plt.savefig(Hstar10_scatter_filename, dpi=200, bbox_inches="tight")
plt.close()

print()
print(f"H*(10) scatter plot saved in: {Hstar10_scatter_filename}")

# ============================================================
# H*(10) error distribution
# ============================================================

plt.figure(figsize=(8, 5))
plt.hist(Hstar10_error, bins=30)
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

Hstar10_error_filename = os.path.join(
    PLOT_DIR,
    "Hstar10_error_histogram.png",
)
plt.savefig(Hstar10_error_filename, dpi=200, bbox_inches="tight")
plt.close()
print(f"H*(10) error histogram saved in: {Hstar10_error_filename}")

# ============================================================
# Relative H*(10) error distribution
# ============================================================

Hstar10_relative_error_percent = Hstar10_relative_error * 100.0
plt.figure(figsize=(8, 5))
# Let Matplotlib determine the histogram limits from all test events.
plt.hist(Hstar10_relative_error_percent, bins=100)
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

Hstar10_relative_error_filename = os.path.join(
    PLOT_DIR,
    "Hstar10_relative_error_histogram.png",
)
plt.savefig(Hstar10_relative_error_filename, dpi=200, bbox_inches="tight")
plt.close()
print(f"Relative H*(10) error histogram saved in: {Hstar10_relative_error_filename}")

print()
print("All plots saved in:", os.path.abspath(PLOT_DIR))
