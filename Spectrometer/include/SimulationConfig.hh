#ifndef SIMULATION_CONFIG_HH
#define SIMULATION_CONFIG_HH

#include "G4SystemOfUnits.hh"
#include "globals.hh"

// --------------------------------------------------
// Spectrum model selection
// --------------------------------------------------

// Available models:
//   SPECTRUM_GAUSSIAN
//   SPECTRUM_ACCELERATOR

#define SPECTRUM_ACCELERATOR

namespace SimulationConfig {

constexpr G4int NumberOfLayers = 180;
constexpr G4double LayerThickness = 5.0 * mm;
constexpr G4double LayerSizeXY = 100.0 * mm;
constexpr G4double LayerGap = 0.0 * mm;

// --------------------------------------------------
// Energy spectrum
// --------------------------------------------------

constexpr G4int NumberOfEnergyBins = 50;
constexpr G4double EnergyMin = 0.1 * MeV;
constexpr G4double EnergyMax = 500.0 * MeV;

// --------------------------------------------------
// Gaussian spectrum parameters
// --------------------------------------------------

constexpr G4double GaussianMeanMin = 10.0 * MeV;
constexpr G4double GaussianMeanMax = 90.0 * MeV;

constexpr G4double GaussianSigmaMin = 1.0 * MeV;
constexpr G4double GaussianSigmaMax = 10.0 * MeV;

// --------------------------------------------------
// Accelerator-like spectrum parameters
// --------------------------------------------------

//
// The parameters are randomized event by event within
// these ranges.

// Number of spectral peaks generated per event.
constexpr G4int AcceleratorNumberOfPeaksMin = 1;
constexpr G4int AcceleratorNumberOfPeaksMax = 1;

// Peak energy range.
constexpr G4double AcceleratorPeakEnergyMin = 1.0 * MeV;
constexpr G4double AcceleratorPeakEnergyMax = 450.0 * MeV;

// Peak width.
constexpr G4double AcceleratorPeakSigmaMin = 8.0 * MeV;
constexpr G4double AcceleratorPeakSigmaMax = 10.0 * MeV;

// Relative peak amplitude.
constexpr G4double AcceleratorPeakAmplitudeMin = 0.2;
constexpr G4double AcceleratorPeakAmplitudeMax = 2.0;

// Continuum power-law shape.
// These parameters are fixed to keep the background shape stable.
constexpr G4double AcceleratorContinuumPower = 1.0;

// Continuum normalization.
// The amplitude is allowed to vary slightly event by event.
constexpr G4double AcceleratorContinuumAmplitudeMin = 0.675;
constexpr G4double AcceleratorContinuumAmplitudeMax = 0.825;

// Low-energy smoothing scale.
// Fixed to keep the background shape stable.
constexpr G4double AcceleratorContinuumTurnOn = 5.0 * MeV;

// High-energy exponential cutoff.
// Fixed to keep the background shape stable.
constexpr G4double AcceleratorContinuumCutoff = 350.0 * MeV;

// --------------------------------------------------
// Primary statistics
// --------------------------------------------------

constexpr G4int NumberOfPrimaryGammas = 10000;

// --------------------------------------------------
// Variable primary photon multiplicity
// --------------------------------------------------

// Enable event-by-event variation of the photon multiplicity.
constexpr G4bool UseVariablePrimaryMultiplicity = true;

// Uniform integer range for the accelerator-spectrum simulation.
constexpr G4int MinPrimaryGammas = 1000;
constexpr G4int MaxPrimaryGammas = 10000;

static_assert(MinPrimaryGammas > 0,
              "Minimum primary photon multiplicity must be positive.");

static_assert(MaxPrimaryGammas >= MinPrimaryGammas,
              "Maximum primary multiplicity must be >= minimum.");

// --------------------------------------------------
// Events for response matrix
// -------------------------------------------------

// Select the simulation mode
constexpr G4bool UseMonoenergeticResponse = false;

// Number of independent pulses at each energy
constexpr G4int EventsPerMonoEnergy = 100;

// Number of energy points
constexpr G4int NumberOfResponseEnergies = NumberOfEnergyBins;

// Total number of Geant4 events
constexpr G4int TotalResponseEvents =
    EventsPerMonoEnergy * NumberOfResponseEnergies;

} // namespace SimulationConfig

#endif
