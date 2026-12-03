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
    description="Train the gamma spectrum reconstruction network."
)

parser.add_argument(
    "--input",
    required=True,
    help="Input ROOT file containing the detector dataset.",
)

args = parser.parse_args()

ROOT_FILE = args.input
TREE_NAME = "LayerSignals"

N_LAYERS = 180
N_BINS = 50

ENERGY_MIN = 0.1
ENERGY_MAX = 500.0

RANDOM_SEED = 42

EPOCHS = 1000
LEARNING_RATE = 1e-3
PATIENCE = 75  # for early stopping


# ============================================================
# Reproducibility
# ============================================================

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ============================================================
# Plot directory
# ============================================================

PLOT_DIR = "plots_accelerator"
os.makedirs(PLOT_DIR, exist_ok=True)

# ============================================================
# Load ROOT dataset
# ============================================================

with uproot.open(ROOT_FILE) as root_file:
    tree = root_file[TREE_NAME]

    data = tree.arrays(
        [
            "event",
            "layer_edep_MeV",
            "gamma_spectrum",
            "generated_mean_MeV",
            "generated_sigma_MeV",
        ],
        library="np",
    )


# ============================================================
# Build input and target arrays
# ============================================================

# Detector input:
# one feature for each scintillator layer.
X = np.stack(data["layer_edep_MeV"])

# True incident gamma spectrum.
Y_counts = np.stack(data["gamma_spectrum"])

# Original Geant4 event identifiers
event_ids = np.asarray(data["event"])

# Normalize the spectrum to obtain a probability distribution.
Y = Y_counts / Y_counts.sum(axis=1, keepdims=True)

# These quantities are kept only for diagnostics.
generated_mean = np.asarray(data["generated_mean_MeV"])
generated_sigma = np.asarray(data["generated_sigma_MeV"])


print("Dataset shape:")
print("X:", X.shape)
print("Y:", Y.shape)

print()
print("Number of events:", len(X))
print("Number of detector layers:", X.shape[1])
print("Number of energy bins:", Y.shape[1])


# ============================================================
# Train / validation / test split
# ============================================================

# ============================================================
# Train / validation / test split
# ============================================================

X_train, X_temp, Y_train, Y_temp, event_ids_train, event_ids_temp = train_test_split(
    X,
    Y,
    event_ids,
    test_size=0.30,
    random_state=RANDOM_SEED,
)

X_val, X_test, Y_val, Y_test, event_ids_val, event_ids_test = train_test_split(
    X_temp,
    Y_temp,
    event_ids_temp,
    test_size=0.50,
    random_state=RANDOM_SEED,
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


# ============================================================
# Convert to PyTorch tensors
# ============================================================

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

Y_train = torch.tensor(Y_train, dtype=torch.float32)
Y_val = torch.tensor(Y_val, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.float32)


# ============================================================
# Neural network
# ============================================================


class SpectrumNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(N_LAYERS, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, N_BINS),
        )

    def forward(self, x):
        return self.network(x)


model = SpectrumNet()

train_losses = []
val_losses = []

best_val_loss = float("inf")
best_model_state = None
best_epoch = 0
epochs_without_improvement = 0

# ============================================================
# Loss and optimizer
# ============================================================

loss_function = nn.MSELoss()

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

    logits = model(X_train)

    # Convert network output into a normalized spectrum.
    prediction = torch.softmax(logits, dim=1)

    loss = loss_function(
        prediction,
        Y_train,
    )

    loss.backward()

    optimizer.step()

    train_loss = loss.item()

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    model.eval()

    with torch.no_grad():
        val_logits = model(X_val)

        val_prediction = torch.softmax(
            val_logits,
            dim=1,
        )

        val_loss = loss_function(
            val_prediction,
            Y_val,
        )

    validation_loss = val_loss.item()

    train_losses.append(train_loss)
    val_losses.append(validation_loss)

    # --------------------------------------------------------
    # Save best model
    # --------------------------------------------------------

    if validation_loss < best_val_loss:
        best_val_loss = validation_loss
        best_epoch = epoch + 1
        best_model_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1:4d} | "
            f"Train loss = {loss.item():.6f} | "
            f"Val loss = {val_loss.item():.6f}"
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

# ============================================================
# Restore best model
# ============================================================

model.load_state_dict(best_model_state)

print()
print("Best epoch:", best_epoch)
print("Best validation loss:", best_val_loss)

# ============================================================
# Training history plot
# ============================================================

plt.figure(figsize=(8, 5))

epochs_completed = np.arange(
    1,
    len(train_losses) + 1,
)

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
plt.ylabel("MSE loss")
plt.title("Training history")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

loss_plot_filename = os.path.join(
    PLOT_DIR,
    "training_history.png",
)

plt.savefig(
    loss_plot_filename,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print()
print(f"Training history saved in: {loss_plot_filename}")

# ============================================================
# Test and inference timing
# ============================================================

model.eval()

# Warm up the model before measuring inference latency.
with torch.no_grad():
    warmup_input = X_test[:1]

    for _ in range(10):
        _ = torch.softmax(model(warmup_input), dim=1)

    inference_time_ms = np.empty(len(X_test), dtype=float)
    test_predictions = []

    # Measure inference time for each pulse individually.
    for event_index in range(len(X_test)):
        event_input = X_test[event_index : event_index + 1]

        start_time = time.perf_counter()

        event_logits = model(event_input)
        event_prediction = torch.softmax(event_logits, dim=1)

        elapsed_time = time.perf_counter() - start_time

        inference_time_ms[event_index] = elapsed_time * 1000.0

        test_predictions.append(event_prediction)

    test_prediction = torch.cat(test_predictions, dim=0)

    test_loss = loss_function(
        test_prediction,
        Y_test,
    )

print()
print("Final test MSE:", test_loss.item())

# ============================================================
# Neural-network inference timing plot
# ============================================================

mean_inference_time = np.mean(inference_time_ms)
median_inference_time = np.median(inference_time_ms)

print()
print("Neural-network inference time:")
print(f"  Mean: {mean_inference_time:.4f} ms/event")
print(f"  Median: {median_inference_time:.4f} ms/event")

if mean_inference_time > 0:
    print(f"  Inference rate: {1000.0 / mean_inference_time:.2f} events/s")

plt.figure(figsize=(8, 5))

plt.hist(
    inference_time_ms,
    bins=30,
)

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

plt.savefig(
    inference_time_filename,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print(f"Inference-time plot saved in: {inference_time_filename}")

# ============================================================
# Convert predictions back to NumPy
# ============================================================

Y_pred = test_prediction.numpy()
Y_true = Y_test.numpy()


# ============================================================
# Energy bin centers
# ============================================================

bin_width = (ENERGY_MAX - ENERGY_MIN) / N_BINS

energy_bins = ENERGY_MIN + (np.arange(N_BINS) + 0.5) * bin_width

# ============================================================
# Fluence-to-ambient-dose-equivalent conversion coefficients
# ============================================================

# Tabulated conversion coefficients:
# H*(10) / Phi [Sv cm^2]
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
    ]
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
    ]
)

# Interpolate the conversion coefficients at the centers
# of the 50 energy bins used by the neural network.
conversion_factor_bins = np.interp(
    energy_bins,
    conversion_energy,
    conversion_factor,
)

# ============================================================
# Reconstructed spectral mean
# ============================================================

true_mean = np.sum(
    Y_true * energy_bins[None, :],
    axis=1,
)

pred_mean = np.sum(
    Y_pred * energy_bins[None, :],
    axis=1,
)


# ============================================================
# Mean  errors
# ============================================================

mean_error = pred_mean - true_mean


print()
print("Spectral mean:")
print(
    "  Mean error:",
    np.mean(mean_error),
    "MeV",
)

print(
    "  Mean absolute error:",
    np.mean(np.abs(mean_error)),
    "MeV",
)

# ============================================================
# Ambient dose equivalent H*(10)
# ============================================================

# Number of primary gamma rays per event.
N_PRIMARY_GAMMAS = 10000

# Transverse detector area:
# 10 cm x 10 cm = 100 cm^2.
DETECTOR_AREA_CM2 = 100.0

# Convert the normalized spectra into fluence per energy bin.
#
# Y_true and Y_pred contain the fraction of photons
# in each energy bin.
#
# Therefore:
#
#   number of photons in bin = 10000 * spectrum_fraction
#
# and:
#
#   fluence = number of photons / detector area
#
true_fluence = N_PRIMARY_GAMMAS * Y_true / DETECTOR_AREA_CM2

pred_fluence = N_PRIMARY_GAMMAS * Y_pred / DETECTOR_AREA_CM2

# Calculate H*(10) by folding the fluence spectrum
# with the energy-dependent fluence-to-H*(10)
# conversion coefficients.
#
# H*(10) = sum_j Phi_j * k_j
#
# where:
#   Phi_j = fluence in energy bin j [1/cm^2]
#   k_j   = H*(10)/Phi [Sv cm^2]
#
# The resulting H*(10) is expressed in Sv per event.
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

print(
    "  Mean true H*(10):",
    np.mean(true_Hstar10),
    "Sv",
)

print(
    "  Mean predicted H*(10):",
    np.mean(pred_Hstar10),
    "Sv",
)

print(
    "  Mean error:",
    Hstar10_mean_error,
    "Sv",
)

print(
    "  Mean absolute error:",
    Hstar10_mae,
    "Sv",
)

print(
    "  RMSE:",
    Hstar10_rmse,
    "Sv",
)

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
    """
    Find the global maximum after excluding the low-energy bins.
    """
    spectrum = np.asarray(spectrum, dtype=float)

    # Consider only bins above the selected energy threshold.
    valid_indices = np.where(energy_bins >= min_energy_MeV)[0]

    if len(valid_indices) == 0:
        return None

    # Find the maximum within the restricted energy range.
    local_index = np.argmax(spectrum[valid_indices])

    # Return the index in the original spectrum.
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

peak_error = pred_peak_energy - true_peak_energy

valid_peaks = np.isfinite(true_peak_energy) & np.isfinite(pred_peak_energy)

print(
    "Events with a detected true and predicted peak:",
    np.count_nonzero(valid_peaks),
    "/",
    len(Y_true),
)


# ============================================================
# Peak position statistics
# ============================================================

peak_mean_error = np.mean(peak_error)

peak_mae = np.mean(np.abs(peak_error))

peak_rmse = np.sqrt(np.mean(peak_error**2))


print()
print("Peak position:")
print(
    "  Mean error:",
    peak_mean_error,
    "MeV",
)

print(
    "  Mean absolute error:",
    peak_mae,
    "MeV",
)

print(
    "  RMSE:",
    peak_rmse,
    "MeV",
)


# ============================================================
# True vs predicted peak position
# ============================================================

plt.figure(figsize=(7, 7))

plt.scatter(
    true_peak_energy,
    pred_peak_energy,
    alpha=0.5,
)

# Ideal reconstruction:
# predicted peak energy = true peak energy.
min_energy = min(
    true_peak_energy.min(),
    pred_peak_energy.min(),
)

max_energy = max(
    true_peak_energy.max(),
    pred_peak_energy.max(),
)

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

peak_scatter_filename = os.path.join(
    PLOT_DIR,
    "peak_position_scatter.png",
)

plt.savefig(
    peak_scatter_filename,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print()
print(f"Peak-position scatter plot saved in: {peak_scatter_filename}")

# ============================================================
# Peak position error distribution
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    peak_error,
    bins=100,
    range=(-70, 50),
)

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

plt.savefig(
    peak_error_hist_filename,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print(f"Peak-error histogram saved in: {peak_error_hist_filename}")

# ============================================================
# Save reconstructed spectra plots
# ============================================================

N_PLOTS = 20

# Select a few test events.
plot_indices = np.linspace(
    0,
    len(Y_test) - 1,
    N_PLOTS,
    dtype=int,
)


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

    plt.savefig(
        filename,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

print()
print(f"Event plots saved in: {PLOT_DIR}/")

# ============================================================
# True vs predicted H*(10)
# ============================================================

plt.figure(figsize=(7, 7))

plt.scatter(
    true_Hstar10,
    pred_Hstar10,
    alpha=0.5,
)

# Ideal reconstruction:
# predicted H*(10) = true H*(10).
min_Hstar10 = min(
    true_Hstar10.min(),
    pred_Hstar10.min(),
)

max_Hstar10 = max(
    true_Hstar10.max(),
    pred_Hstar10.max(),
)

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

plt.savefig(
    Hstar10_scatter_filename,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print()
print(f"H*(10) scatter plot saved in: {Hstar10_scatter_filename}")

# ============================================================
# H*(10) error distribution
# ============================================================

plt.figure(figsize=(8, 5))

plt.hist(
    Hstar10_error,
    bins=30,
)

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

plt.savefig(
    Hstar10_error_filename,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print(f"H*(10) error histogram saved in: {Hstar10_error_filename}")

# ============================================================
# Relative H*(10) error distribution
# ============================================================

# Convert the relative dose error from a fraction
# to a percentage.
Hstar10_relative_error_percent = Hstar10_relative_error * 100.0

plt.figure(figsize=(8, 5))

plt.hist(
    Hstar10_relative_error_percent,
    bins=100,
    range=(-2.0, 2.5),
)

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

plt.savefig(
    Hstar10_relative_error_filename,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print(f"Relative H*(10) error histogram saved in: {Hstar10_relative_error_filename}")
