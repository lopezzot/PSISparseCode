// ============================================================================
// BayesianUnfolding.C
// Bayesian reconstruction of pulsed gamma-ray spectra
// ============================================================================

// Standard C++ libraries
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

// ROOT libraries
#include "TCanvas.h"
#include "TFile.h"
#include "TGraph.h"
#include "TGraphAsymmErrors.h"
#include "TH1D.h"
#include "TLegend.h"
#include "TMatrixD.h"
#include "TMatrixDSym.h"
#include "TRandom3.h"
#include "TStopwatch.h"
#include "TString.h"
#include "TTree.h"

// ============================================================================
// Main function
// ============================================================================

void BayesianUnfolding() {
  // ========================================================================
  // CONFIGURATION
  // ========================================================================

  const int nLayers = 180;
  const int nBins = 50;

  // Select the photon multiplicity inference mode.
  const bool inferPhotonMultiplicity = true;

  // Fixed photon multiplicity used in fixed-inference mode.
  const int fixedPhotonCount = 10000;

  // Photon multiplicity range for variable inference.
  const int minPhotonCount = 1000;
  const int maxPhotonCount = 10000;

  // Reference multiplicity used to calculate the response variances.
  const int responseReferencePhotonCount = 10000;

  // Temporary compatibility alias for the existing implementation.
  const int nPhotons = fixedPhotonCount;

  const double pi = 3.14159265358979323846;

  // ========================================================================
  // BLOCK 1: Load response matrix and experimental dataset
  // ========================================================================

  // ------------------------------------------------------------------------
  // Load response matrix
  // ------------------------------------------------------------------------

  std::unique_ptr<TFile> responseFile(
      TFile::Open("response_matrix_extracted.root", "READ"));

  if (!responseFile || responseFile->IsZombie()) {
    std::cerr << "Cannot open response matrix file." << std::endl;
    return;
  }

  TMatrixD *matrix = nullptr;

  responseFile->GetObject("R_layer_energy_MeV_per_gamma", matrix);

  if (!matrix || matrix->GetNrows() != nLayers || matrix->GetNcols() != nBins) {

    std::cerr << "Invalid response matrix." << std::endl;
    return;
  }

  TMatrixD R = *matrix;

  // ------------------------------------------------------------------------
  // Load covariance matrices
  // ------------------------------------------------------------------------

  // C[j][l] contains the pulse-level variance of layer l
  // for monoenergetic bin j.

  std::vector<std::vector<double>> C(nBins, std::vector<double>(nLayers, 0.0));

  for (int j = 0; j < nBins; ++j) {

    TString name = TString::Format("pulse_covariance_bin_%02d", j);

    TMatrixDSym *covariance = nullptr;

    responseFile->GetObject(name.Data(), covariance);

    if (!covariance || covariance->GetNrows() != nLayers) {

      std::cerr << "Missing covariance: " << name << std::endl;
      return;
    }

    for (int l = 0; l < nLayers; ++l) {

      C[j][l] = (*covariance)(l, l);

      if (!std::isfinite(C[j][l]) || C[j][l] < 0.0) {
        std::cerr << "Invalid variance." << std::endl;
        return;
      }
    }
  }

  // ------------------------------------------------------------------------
  // Load original dataset
  // ------------------------------------------------------------------------

  // events with fixed number of gammas
  // std::unique_ptr<TFile> dataFile(
  //    TFile::Open("../ml/layer_signals.root", "READ"));
  // events with changing number of gammas
  std::unique_ptr<TFile> dataFile(
      TFile::Open("../ml/layer_signals_wchanginggammas.root", "READ"));

  if (!dataFile || dataFile->IsZombie()) {
    std::cerr << "Cannot open original dataset." << std::endl;
    return;
  }

  TTree *tree = nullptr;

  dataFile->GetObject("LayerSignals", tree);

  if (!tree) {
    std::cerr << "TTree LayerSignals not found." << std::endl;
    return;
  }

  // ========================================================================
  // BLOCK 2: Load all experimental pulses
  // ========================================================================

  // ROOT branches
  Int_t nPrimary = 0;

  Int_t geant4EventID = -1;

  std::vector<double> *layerEdep = nullptr;
  std::vector<double> *gammaSpectrum = nullptr;

  tree->SetBranchAddress("n_primary_gammas", &nPrimary);
  tree->SetBranchAddress("layer_edep_MeV", &layerEdep);
  tree->SetBranchAddress("gamma_spectrum", &gammaSpectrum);
  tree->SetBranchAddress("event", &geant4EventID);

  // Store all observed profiles and their true spectra
  std::vector<std::vector<double>> observedProfiles;
  std::vector<std::vector<double>> trueSpectra;
  std::vector<Long64_t> originalEventIDs;
  // Store the true photon multiplicity for each event.
  std::vector<int> truePhotonCounts;

  const Long64_t nPulses = tree->GetEntries();

  for (Long64_t entry = 0; entry < nPulses; ++entry) {
    if (tree->GetEntry(entry) <= 0 || !layerEdep || !gammaSpectrum) {

      std::cerr << "Cannot read event: " << entry << std::endl;
      return;
    }

    if (layerEdep->size() != nLayers || gammaSpectrum->size() != nBins ||
        nPrimary <= 0) {

      std::cerr << "Invalid event: " << entry << std::endl;
      return;
    }

    // Check the allowed multiplicity range in variable-inference mode.
    if (inferPhotonMultiplicity &&
        (nPrimary < minPhotonCount || nPrimary > maxPhotonCount)) {

      std::cerr << "Photon multiplicity outside the configured range. "
                << "Event: " << entry << ", N_gamma: " << nPrimary << std::endl;
      return;
    }

    // Store observed detector profile
    observedProfiles.emplace_back(layerEdep->begin(), layerEdep->end());

    // Store true spectrum only for final validation
    std::vector<double> truth(gammaSpectrum->begin(), gammaSpectrum->end());

    double sum = 0.0;

    for (double value : truth) {
      sum += value;
    }

    if (std::abs(sum - static_cast<double>(nPrimary)) > 1e-6) {
      std::cerr << "Invalid truth spectrum: " << entry << std::endl;
      return;
    }

    // Normalize true spectrum
    for (double &value : truth) {
      value /= sum;
    }

    trueSpectra.push_back(std::move(truth));

    // Store the true photon multiplicity.
    truePhotonCounts.push_back(nPrimary);

    // Store the original Geant4 event ID.
    originalEventIDs.push_back(geant4EventID);
  }

  std::cout << "Loaded pulses: " << observedProfiles.size() << std::endl;

  // ========================================================================
  // BLOCK 3: Parametric spectrum and Bayesian prior
  // ========================================================================

  // Parameter vector:
  // theta[0] = Ap / Ac
  // theta[1] = Peak energy (MeV)
  // theta[2] = Peak sigma (MeV)
  // theta[3] = Number of primary gamma photons (integer-valued, variable mode
  // only)

  const double Emin = 0.1;
  const double Emax = 500.0;
  const double binWidth = (Emax - Emin) / nBins;

  // Original generator parameter ranges
  const double AcMin = 0.675;
  const double AcMax = 0.825;

  const double ApMin = 0.2;
  const double ApMax = 2.0;

  const double EpMin = 1.0;
  const double EpMax = 450.0;

  const double sigmaMin = 8.0;
  const double sigmaMax = 10.0;

  // ------------------------------------------------------------------------
  // 1. Precompute continuum integrals
  // ------------------------------------------------------------------------

  std::vector<double> continuumIntegral(nBins, 0.0);

  // Simpson integration
  const int nSteps = 20;

  for (int j = 0; j < nBins; ++j) {
    const double a = Emin + j * binWidth;
    const double b = a + binWidth;
    const double h = (b - a) / nSteps;

    double integral = 0.0;

    for (int k = 0; k <= nSteps; ++k) {
      const double E = a + k * h;

      const double value = std::pow(1.0 + E / 5.0, -1.0) * std::exp(-E / 350.0);

      if (k == 0 || k == nSteps)
        integral += value;
      else if (k % 2 == 0)
        integral += 2.0 * value;
      else
        integral += 4.0 * value;
    }

    continuumIntegral[j] = integral * h / 3.0;
  }

  // ------------------------------------------------------------------------
  // 2. Convert spectrum parameters into 50 normalized energy bins
  // ------------------------------------------------------------------------

  auto spectrumFromParameters =
      [&](const std::vector<double> &theta) -> std::vector<double> {
    const double ratio = theta[0];
    const double Ep = theta[1];
    const double sigma = theta[2];

    std::vector<double> p(nBins, 0.0);

    double sum = 0.0;

    for (int j = 0; j < nBins; ++j) {
      const double a = Emin + j * binWidth;
      const double b = a + binWidth;

      // Integrate the Gaussian peak analytically
      const double gaussianIntegral =
          sigma * std::sqrt(M_PI / 2.0) *
          (std::erf((b - Ep) / (std::sqrt(2.0) * sigma)) -
           std::erf((a - Ep) / (std::sqrt(2.0) * sigma)));

      // The common continuum amplitude Ac cancels
      const double weight = continuumIntegral[j] + ratio * gaussianIntegral;

      p[j] = weight;
      sum += weight;
    }

    // Normalize the spectrum
    for (double &value : p)
      value /= sum;

    return p;
  };

  // ------------------------------------------------------------------------
  // 3. Define the prior on the three parameters
  // ------------------------------------------------------------------------

  auto logPrior = [&](const std::vector<double> &theta) -> double {
    const size_t expectedSize = inferPhotonMultiplicity ? 4u : 3u;

    if (theta.size() != expectedSize)
      return -std::numeric_limits<double>::infinity();

    const double ratio = theta[0];
    const double Ep = theta[1];
    const double sigma = theta[2];

    // Check the spectral parameter limits.
    if (ratio <= 0.0 || Ep < EpMin || Ep > EpMax || sigma < sigmaMin ||
        sigma > sigmaMax)
      return -std::numeric_limits<double>::infinity();

    // Induced probability density of Ap / Ac.
    const double lower = std::max(AcMin, ApMin / ratio);
    const double upper = std::min(AcMax, ApMax / ratio);

    if (upper <= lower)
      return -std::numeric_limits<double>::infinity();

    const double ratioDensity = (upper * upper - lower * lower) /
                                (2.0 * (AcMax - AcMin) * (ApMax - ApMin));

    if (ratioDensity <= 0.0)
      return -std::numeric_limits<double>::infinity();

    // Independent uniform priors on Ep and sigma.
    double logPriorValue = std::log(ratioDensity) - std::log(EpMax - EpMin) -
                           std::log(sigmaMax - sigmaMin);

    // Add the discrete uniform prior on photon multiplicity.
    if (inferPhotonMultiplicity) {

      const double nGamma = theta[3];
      const double roundedNGamma = std::round(nGamma);

      if (!std::isfinite(nGamma) || std::abs(nGamma - roundedNGamma) > 1e-9 ||
          roundedNGamma < minPhotonCount || roundedNGamma > maxPhotonCount) {

        return -std::numeric_limits<double>::infinity();
      }

      const int numberOfAllowedValues = maxPhotonCount - minPhotonCount + 1;

      logPriorValue -= std::log(static_cast<double>(numberOfAllowedValues));
    }

    return logPriorValue;
  };

  std::cout << "\nParametric spectrum and prior initialized." << std::endl;

  // ========================================================================
  // BLOCK 4: Forward model, likelihood and log-posterior
  // ========================================================================

  // ------------------------------------------------------------------------
  // 1. Calculate the expected longitudinal detector profile
  // ------------------------------------------------------------------------

  auto predictProfile = [&](const std::vector<double> &p,
                            double nGamma) -> std::vector<double> {
    std::vector<double> predicted(nLayers, 0.0);

    for (int l = 0; l < nLayers; ++l) {
      for (int j = 0; j < nBins; ++j) {
        predicted[l] += nGamma * R(l, j) * p[j];
      }
    }

    return predicted;
  };
  // ------------------------------------------------------------------------
  // 2. Calculate the expected variance in each detector layer
  // ------------------------------------------------------------------------

  auto predictVariance = [&](const std::vector<double> &p,
                             double nGamma) -> std::vector<double> {
    std::vector<double> variance(nLayers, 0.0);

    for (int l = 0; l < nLayers; ++l) {

      double meanPerPhoton = 0.0;
      double secondMoment = 0.0;
      double showerVariance = 0.0;

      for (int j = 0; j < nBins; ++j) {

        const double response = R(l, j);

        meanPerPhoton += p[j] * response;

        secondMoment += p[j] * response * response;

        showerVariance += p[j] * C[j][l];
      }

      // Scale the shower variance to the current photon multiplicity.
      const double scaledShowerVariance =
          (nGamma / responseReferencePhotonCount) * showerVariance;

      // Account for fluctuations in the photon energy distribution.
      const double responseMeanVariance =
          std::max(0.0, secondMoment - meanPerPhoton * meanPerPhoton);

      const double spectrumVariance = nGamma * responseMeanVariance;

      // Combine the two independent variance contributions.
      variance[l] = scaledShowerVariance + spectrumVariance;
    }

    return variance;
  };
  // ------------------------------------------------------------------------
  // 3. Gaussian diagonal log-likelihood
  // ------------------------------------------------------------------------

  auto logLikelihood =
      [&](const std::vector<double> &theta,
          const std::vector<double> &observedProfile) -> double {
    if (observedProfile.size() != nLayers)
      return -std::numeric_limits<double>::infinity();

    // Convert parameters into a normalized spectrum.
    const std::vector<double> p = spectrumFromParameters(theta);

    // Select the photon multiplicity according to the inference mode.
    const double nGamma = inferPhotonMultiplicity
                              ? theta[3]
                              : static_cast<double>(fixedPhotonCount);

    // Calculate the predicted detector profile.
    const std::vector<double> predicted = predictProfile(p, nGamma);

    // Calculate the predicted variance.
    const std::vector<double> variance = predictVariance(p, nGamma);

    double logL = 0.0;

    for (int l = 0; l < nLayers; ++l) {
      if (!std::isfinite(variance[l]) || variance[l] <= 0.0) {
        return -std::numeric_limits<double>::infinity();
      }

      // Difference between observed and predicted deposition
      const double residual = observedProfile[l] - predicted[l];

      // Gaussian log-likelihood contribution
      logL += -0.5 * (std::log(2.0 * pi * variance[l]) +
                      residual * residual / variance[l]);
    }

    return logL;
  };

  // ------------------------------------------------------------------------
  // 4. Define the log-posterior
  // ------------------------------------------------------------------------

  auto logPosterior =
      [&](const std::vector<double> &theta,
          const std::vector<double> &observedProfile) -> double {
    const double lp = logPrior(theta);

    if (!std::isfinite(lp))
      return -std::numeric_limits<double>::infinity();

    const double ll = logLikelihood(theta, observedProfile);

    if (!std::isfinite(ll))
      return -std::numeric_limits<double>::infinity();

    return lp + ll;
  };

  std::cout << "Forward model and likelihood initialized." << std::endl;

  // ========================================================================
  // BLOCK 5: Metropolis-Hastings MCMC and event-by-event reconstruction
  // ========================================================================

  // ------------------------------------------------------------------------
  // 1. MCMC configuration
  // ------------------------------------------------------------------------

  const int nIterations = 10000;
  const int nBurnIn = 2500;
  const int thinning = 5;

  // Set to -1 to process all available pulses
  const Long64_t maxEventsToProcess = 1500;

  // Save plots for the first four pulses
  const Long64_t nEventsToPlot = 4;

  // Number of parameters sampled by the Markov chain.
  const int nParameters = inferPhotonMultiplicity ? 4 : 3;

  // Proposal widths for the spectral parameters.
  const double proposalWidth[3] = {
      0.05, // Relative amplitude ratio
      8.0,  // Peak energy in MeV
      0.10  // Peak width in MeV
  };

  // Maximum absolute integer step for photon multiplicity proposals.
  const int maxPhotonMultiplicityStep = 500;

  // Reproducible random-number generator
  TRandom3 rng(123456);

  double eventReconstructionTimeMs = 0.0;
  double totalReconstructionTimeMs = 0.0;

  Long64_t successfullyReconstructedEvents = 0;
  TStopwatch eventTimer;

  // ------------------------------------------------------------------------
  // 2. Create the output ROOT file
  // ------------------------------------------------------------------------

  std::unique_ptr<TFile> outputFile(
      TFile::Open("BayesianUnfolding_results.root", "RECREATE"));

  if (!outputFile || outputFile->IsZombie()) {
    std::cerr << "Cannot create output ROOT file." << std::endl;
    return;
  }

  // ------------------------------------------------------------------------
  // 3. Create a tree to store the reconstruction results
  // ------------------------------------------------------------------------

  TTree resultTree("BayesianResults",
                   "Bayesian reconstruction results for each pulse");

  resultTree.SetDirectory(outputFile.get());

  Long64_t eventIndex = 0;

  double meanRatio = 0.0;
  double meanPeakEnergy = 0.0;
  double meanPeakSigma = 0.0;
  double acceptanceRate = 0.0;

  int posteriorSampleCount = 0;

  // Photon multiplicity reconstruction results.
  int truthNPrimaryGammas = 0;
  double meanNPrimaryGammas = 0.0;
  double nPrimaryGammasQ16 = 0.0;
  double nPrimaryGammasQ84 = 0.0;

  // Store whether photon multiplicity was inferred or fixed.
  int multiplicityInferenceEnabled = inferPhotonMultiplicity ? 1 : 0;

  std::vector<double> outputTruthSpectrum(nBins, 0.0);
  std::vector<double> outputRecoSpectrum(nBins, 0.0);
  std::vector<double> outputSpectrumQ16(nBins, 0.0);
  std::vector<double> outputSpectrumQ84(nBins, 0.0);

  resultTree.Branch("event", &eventIndex, "event/L");

  resultTree.Branch("mean_ratio", &meanRatio, "mean_ratio/D");

  resultTree.Branch("mean_peak_energy_MeV", &meanPeakEnergy,
                    "mean_peak_energy_MeV/D");

  resultTree.Branch("mean_peak_sigma_MeV", &meanPeakSigma,
                    "mean_peak_sigma_MeV/D");

  resultTree.Branch("acceptance_rate", &acceptanceRate, "acceptance_rate/D");

  resultTree.Branch("posterior_sample_count", &posteriorSampleCount,
                    "posterior_sample_count/I");

  resultTree.Branch("truth_spectrum", &outputTruthSpectrum);

  resultTree.Branch("reconstructed_spectrum", &outputRecoSpectrum);

  resultTree.Branch("spectrum_q16", &outputSpectrumQ16);

  resultTree.Branch("spectrum_q84", &outputSpectrumQ84);

  resultTree.Branch("reconstruction_time_ms", &eventReconstructionTimeMs,
                    "reconstruction_time_ms/D");

  // Photon multiplicity information.
  resultTree.Branch("truth_n_primary_gammas", &truthNPrimaryGammas,
                    "truth_n_primary_gammas/I");

  resultTree.Branch("mean_n_primary_gammas", &meanNPrimaryGammas,
                    "mean_n_primary_gammas/D");

  resultTree.Branch("n_primary_gammas_q16", &nPrimaryGammasQ16,
                    "n_primary_gammas_q16/D");

  resultTree.Branch("n_primary_gammas_q84", &nPrimaryGammasQ84,
                    "n_primary_gammas_q84/D");

  resultTree.Branch("multiplicity_inference_enabled",
                    &multiplicityInferenceEnabled,
                    "multiplicity_inference_enabled/I");

  // ------------------------------------------------------------------------
  // 4. Quantile calculation
  // ------------------------------------------------------------------------

  auto calculateQuantile = [](std::vector<double> values,
                              double probability) -> double {
    if (values.empty())
      return 0.0;

    std::sort(values.begin(), values.end());

    const double position = probability * (values.size() - 1);

    const size_t lowerIndex = static_cast<size_t>(std::floor(position));

    const size_t upperIndex = static_cast<size_t>(std::ceil(position));

    const double fraction = position - lowerIndex;

    return values[lowerIndex] +
           fraction * (values[upperIndex] - values[lowerIndex]);
  };

  // ------------------------------------------------------------------------
  // 5. Determine the number of events to process
  // ------------------------------------------------------------------------

  const Long64_t nEventsToProcess = (maxEventsToProcess < 0)
                                        ? nPulses
                                        : std::min(nPulses, maxEventsToProcess);

  std::cout << "\nStarting MCMC reconstruction." << std::endl;

  std::cout << "Events to process: " << nEventsToProcess << std::endl;

  // ========================================================================
  // EVENT LOOP
  // ========================================================================

  for (Long64_t ievt = 0; ievt < nEventsToProcess; ++ievt) {
    // Start reconstruction timer
    eventTimer.Start(kTRUE);
    std::cout << "\nProcessing event " << ievt + 1 << " / " << nEventsToProcess
              << std::endl;

    // Get the measured longitudinal profile
    const std::vector<double> &observedProfile = observedProfiles[ievt];

    // --------------------------------------------------------------------
    // 6. Initialize the Markov chain from the prior
    // --------------------------------------------------------------------

    std::vector<double> currentTheta(nParameters, 0.0);

    double currentLogPosterior = -std::numeric_limits<double>::infinity();

    bool initialized = false;

    for (int attempt = 0; attempt < 1000; ++attempt) {
      // Sample the original independent amplitudes.
      const double Ac = rng.Uniform(AcMin, AcMax);
      const double Ap = rng.Uniform(ApMin, ApMax);

      // Sample peak energy and width.
      const double Ep = rng.Uniform(EpMin, EpMax);
      const double sigma = rng.Uniform(sigmaMin, sigmaMax);

      // Initialize the spectral parameters.
      currentTheta[0] = Ap / Ac;
      currentTheta[1] = Ep;
      currentTheta[2] = sigma;

      // Initialize photon multiplicity independently of the spectrum.
      if (inferPhotonMultiplicity) {

        const int allowedPhotonCounts = maxPhotonCount - minPhotonCount + 1;

        const int initialNGamma =
            minPhotonCount + static_cast<int>(rng.Integer(allowedPhotonCounts));

        currentTheta[3] = static_cast<double>(initialNGamma);
      }
      currentLogPosterior = logPosterior(currentTheta, observedProfile);

      if (std::isfinite(currentLogPosterior)) {
        initialized = true;
        break;
      }
    }

    if (!initialized) {
      std::cerr << "Cannot initialize chain for event " << ievt << std::endl;
      continue;
    }

    // --------------------------------------------------------------------
    // 7. Run the Metropolis-Hastings chain
    // --------------------------------------------------------------------

    std::vector<std::vector<double>> posteriorTheta;

    int acceptedTotal = 0;
    int acceptedProduction = 0;

    // Store the full Markov-chain history for diagnostic plots.
    std::vector<std::vector<double>> chainTrace;

    if (ievt < nEventsToPlot) {
      chainTrace.reserve(nIterations);
    }

    for (int iteration = 0; iteration < nIterations; ++iteration) {

      // Generate a new candidate from the current state.
      std::vector<double> proposedTheta = currentTheta;

      // Propose changes to the three spectral parameters.
      for (int k = 0; k < 3; ++k) {
        proposedTheta[k] += rng.Gaus(0.0, proposalWidth[k]);
      }

      // Propose an integer-valued multiplicity change when enabled.
      if (inferPhotonMultiplicity) {

        // Draw a symmetric non-zero integer step.
        const int draw =
            static_cast<int>(rng.Integer(2 * maxPhotonMultiplicityStep));

        const int deltaNGamma = (draw < maxPhotonMultiplicityStep)
                                    ? draw - maxPhotonMultiplicityStep
                                    : draw - maxPhotonMultiplicityStep + 1;

        proposedTheta[3] += deltaNGamma;
      }
      // Evaluate the proposed state
      const double proposedLogPosterior =
          logPosterior(proposedTheta, observedProfile);

      bool accepted = false;

      if (std::isfinite(proposedLogPosterior)) {
        const double logAcceptance = proposedLogPosterior - currentLogPosterior;

        // Symmetric Gaussian proposal
        if (logAcceptance >= 0.0 || std::log(rng.Uniform()) < logAcceptance) {
          currentTheta = proposedTheta;

          currentLogPosterior = proposedLogPosterior;

          accepted = true;
          ++acceptedTotal;
        }
      }

      if (iteration >= nBurnIn) {
        if (accepted)
          ++acceptedProduction;
      }

      // Store the current state after burn-in
      if (iteration >= nBurnIn && (iteration - nBurnIn) % thinning == 0) {
        posteriorTheta.push_back(currentTheta);
      }
      // Store the current chain state at every iteration.
      if (ievt < nEventsToPlot) {
        chainTrace.push_back(currentTheta);
      }
    }

    if (posteriorTheta.empty()) {
      std::cerr << "No posterior samples for event " << ievt << std::endl;
      continue;
    }

    acceptanceRate =
        static_cast<double>(acceptedProduction) / (nIterations - nBurnIn);

    posteriorSampleCount = static_cast<int>(posteriorTheta.size());

    std::cout << "Posterior samples: " << posteriorSampleCount << std::endl;

    std::cout << "Production acceptance rate: " << acceptanceRate << std::endl;

    // --------------------------------------------------------------------
    // 8. Calculate the posterior mean of the parameters
    // --------------------------------------------------------------------

    std::vector<double> meanTheta(nParameters, 0.0);

    for (const auto &theta : posteriorTheta) {
      for (int k = 0; k < nParameters; ++k) {
        meanTheta[k] += theta[k];
      }
    }
    for (double &value : meanTheta)
      value /= posteriorTheta.size();

    meanRatio = meanTheta[0];
    meanPeakEnergy = meanTheta[1];
    meanPeakSigma = meanTheta[2];

    if (inferPhotonMultiplicity) {
      std::cout << "Posterior mean photon multiplicity: " << meanTheta[3]
                << std::endl;
    }

    // --------------------------------------------------------------------
    // 9. Build the spectrum for every posterior sample
    // --------------------------------------------------------------------

    std::vector<double> meanSpectrum(nBins, 0.0);

    std::vector<std::vector<double>> samplesByBin(nBins);

    for (const auto &theta : posteriorTheta) {
      const std::vector<double> p = spectrumFromParameters(theta);

      for (int j = 0; j < nBins; ++j) {
        meanSpectrum[j] += p[j];

        samplesByBin[j].push_back(p[j]);
      }
    }

    // Calculate posterior mean spectrum
    for (double &value : meanSpectrum)
      value /= posteriorTheta.size();

    // --------------------------------------------------------------------
    // 10. Calculate the 68% credible interval for each bin
    // --------------------------------------------------------------------

    std::vector<double> spectrumQ16(nBins, 0.0);
    std::vector<double> spectrumQ84(nBins, 0.0);

    for (int j = 0; j < nBins; ++j) {
      spectrumQ16[j] = calculateQuantile(samplesByBin[j], 0.16);

      spectrumQ84[j] = calculateQuantile(samplesByBin[j], 0.84);
    }

    // Store the true photon multiplicity for validation.
    truthNPrimaryGammas = truePhotonCounts[ievt];

    if (inferPhotonMultiplicity) {

      // Collect photon multiplicity samples from the posterior.
      std::vector<double> photonMultiplicitySamples;
      photonMultiplicitySamples.reserve(posteriorTheta.size());

      for (const auto &theta : posteriorTheta) {
        photonMultiplicitySamples.push_back(theta[3]);
      }

      // Calculate posterior mean and 68% credible interval.
      meanNPrimaryGammas = meanTheta[3];

      nPrimaryGammasQ16 = calculateQuantile(photonMultiplicitySamples, 0.16);

      nPrimaryGammasQ84 = calculateQuantile(photonMultiplicitySamples, 0.84);

    } else {

      // The photon multiplicity is fixed and is not inferred.
      meanNPrimaryGammas = fixedPhotonCount;

      nPrimaryGammasQ16 = fixedPhotonCount;
      nPrimaryGammasQ84 = fixedPhotonCount;
    }

    // ------------------------------------------------------------------------
    // Measure reconstruction time
    // ------------------------------------------------------------------------

    eventReconstructionTimeMs = eventTimer.RealTime() * 1000.0;

    // Update global timing statistics
    totalReconstructionTimeMs += eventReconstructionTimeMs;

    ++successfullyReconstructedEvents;

    std::cout << "Reconstruction time: " << eventReconstructionTimeMs << " ms"
              << std::endl;
    // --------------------------------------------------------------------
    // 11. Store the results for this event
    // --------------------------------------------------------------------

    eventIndex = originalEventIDs[ievt];

    outputTruthSpectrum = trueSpectra[ievt];
    outputRecoSpectrum = meanSpectrum;
    outputSpectrumQ16 = spectrumQ16;
    outputSpectrumQ84 = spectrumQ84;

    resultTree.Fill();

    // ====================================================================
    // 12. Plot truth and reconstructed spectra for the first events
    // ====================================================================

    if (ievt < nEventsToPlot) {
      TString truthName =
          TString::Format("hTruth_event_%04lld", static_cast<long long>(ievt));

      TString recoName =
          TString::Format("hReco_event_%04lld", static_cast<long long>(ievt));

      TString bandName =
          TString::Format("g68_event_%04lld", static_cast<long long>(ievt));

      TString canvasName = TString::Format("cBayesian_event_%04lld",
                                           static_cast<long long>(ievt));

      TString canvasTitle = TString::Format(
          "Bayesian reconstruction - event %lld", static_cast<long long>(ievt));

      // Create truth and reconstructed histograms
      TH1D hTruth(truthName.Data(), canvasTitle.Data(), nBins, Emin, Emax);

      TH1D hReco(recoName.Data(), canvasTitle.Data(), nBins, Emin, Emax);

      hTruth.SetDirectory(nullptr);
      hReco.SetDirectory(nullptr);

      // Fill histograms with normalized spectra
      for (int j = 0; j < nBins; ++j) {
        hTruth.SetBinContent(j + 1, trueSpectra[ievt][j]);

        hReco.SetBinContent(j + 1, meanSpectrum[j]);
      }

      // Build the posterior 68% uncertainty band
      TGraphAsymmErrors band(nBins);

      band.SetName(bandName.Data());

      for (int j = 0; j < nBins; ++j) {
        const double x = Emin + (j + 0.5) * binWidth;

        const double y = 0.5 * (spectrumQ16[j] + spectrumQ84[j]);

        const double yErrorLow = y - spectrumQ16[j];

        const double yErrorHigh = spectrumQ84[j] - y;

        band.SetPoint(j, x, y);

        band.SetPointError(j, 0.5 * binWidth, 0.5 * binWidth, yErrorLow,
                           yErrorHigh);
      }

      // Set histogram styles
      hTruth.SetLineColor(kBlack);
      hTruth.SetLineWidth(2);

      hReco.SetLineColor(kRed + 1);
      hReco.SetLineWidth(2);
      hReco.SetLineStyle(2);

      band.SetFillColor(kRed - 9);
      band.SetFillStyle(3001);
      band.SetLineColor(kRed - 9);

      hTruth.GetXaxis()->SetTitle("Photon energy [MeV]");
      hTruth.GetYaxis()->SetTitle("Probability per energy bin");

      hTruth.SetStats(false);
      hReco.SetStats(false);

      const double plotMaximum =
          1.25 * std::max(hTruth.GetMaximum(), hReco.GetMaximum());

      hTruth.SetMaximum(plotMaximum);
      hTruth.SetMinimum(0.0);

      // Create canvas
      TCanvas canvas(canvasName.Data(), canvasTitle.Data(), 900, 650);

      // Draw truth, uncertainty band and posterior mean
      hTruth.Draw("HIST");

      band.Draw("2 SAME");

      hTruth.Draw("HIST SAME");
      hReco.Draw("HIST SAME");

      // Add legend
      TLegend legend(0.55, 0.72, 0.88, 0.88);

      legend.AddEntry(&hTruth, "Geant4 truth", "l");

      legend.AddEntry(&hReco, "Bayesian posterior mean", "l");

      legend.AddEntry(&band, "68% credible interval", "f");

      legend.Draw();

      canvas.Modified();
      canvas.Update();

      // Save the plot as PDF
      TString pngName = TString::Format("Bayesian_event_%04lld.pdf",
                                        static_cast<long long>(ievt));

      canvas.SaveAs(pngName.Data());

      // Save histograms and canvas in the ROOT output file
      outputFile->cd();

      hTruth.Write();
      hReco.Write();
      band.Write();
      canvas.Write();
    }

    if (ievt < nEventsToPlot) {
      // Calculate the posterior-mean predicted detector profile.
      std::vector<double> meanPredictedProfile(nLayers, 0.0);

      for (const auto &theta : posteriorTheta) {

        // Reconstruct the normalized spectrum for this posterior sample.
        const std::vector<double> p = spectrumFromParameters(theta);

        // Retrieve the photon multiplicity for this sample.
        const double nGamma = inferPhotonMultiplicity
                                  ? theta[3]
                                  : static_cast<double>(fixedPhotonCount);

        // Calculate the predicted longitudinal profile.
        const std::vector<double> predicted = predictProfile(p, nGamma);

        // Accumulate the predicted energy deposition.
        for (int l = 0; l < nLayers; ++l) {
          meanPredictedProfile[l] += predicted[l];
        }
      }

      // Normalize the accumulated profile.
      for (double &value : meanPredictedProfile) {
        value /= static_cast<double>(posteriorTheta.size());
      }

      // Create histograms for the observed and reconstructed profiles.
      const Long64_t eventID = originalEventIDs[ievt];

      TString observedName = TString::Format("hObservedProfile_%04lld",
                                             static_cast<long long>(eventID));

      TString predictedName = TString::Format("hPredictedProfile_%04lld",
                                              static_cast<long long>(eventID));

      TH1D hObservedProfile(observedName.Data(),
                            "Longitudinal energy-deposition profile", nLayers,
                            0.5, nLayers + 0.5);

      TH1D hPredictedProfile(predictedName.Data(),
                             "Longitudinal energy-deposition profile", nLayers,
                             0.5, nLayers + 0.5);

      hObservedProfile.SetDirectory(nullptr);
      hPredictedProfile.SetDirectory(nullptr);

      // Fill the histograms.
      for (int l = 0; l < nLayers; ++l) {

        hObservedProfile.SetBinContent(l + 1, observedProfile[l]);

        hPredictedProfile.SetBinContent(l + 1, meanPredictedProfile[l]);
      }

      // Configure the observed profile.
      hObservedProfile.SetMarkerStyle(20);
      hObservedProfile.SetMarkerSize(0.7);
      hObservedProfile.SetMarkerColor(kBlack);
      hObservedProfile.SetLineColor(kBlack);

      // Configure the reconstructed profile.
      hPredictedProfile.SetLineColor(kRed + 1);
      hPredictedProfile.SetLineWidth(2);
      hPredictedProfile.SetLineStyle(1);

      // Configure axes.
      hObservedProfile.GetXaxis()->SetTitle("Detector layer");
      hObservedProfile.GetYaxis()->SetTitle("Deposited energy [MeV]");

      hObservedProfile.SetStats(false);
      hPredictedProfile.SetStats(false);

      const double profileMaximum =
          1.2 * std::max(hObservedProfile.GetMaximum(),
                         hPredictedProfile.GetMaximum());

      hObservedProfile.SetMaximum(profileMaximum);
      hObservedProfile.SetMinimum(0.0);

      // Create canvas.
      TString depositionCanvasName = TString::Format(
          "cDeposition_%04lld", static_cast<long long>(eventID));

      TCanvas depositionCanvas(depositionCanvasName.Data(),
                               "Observed vs Bayesian reconstructed profile",
                               1000, 650);

      // Draw profiles.
      hObservedProfile.Draw("P");
      hPredictedProfile.Draw("HIST SAME");

      // Add legend.
      TLegend depositionLegend(0.48, 0.15, 0.72, 0.27);
      depositionLegend.SetTextSize(0.025);
      depositionLegend.SetBorderSize(0);
      depositionLegend.SetFillStyle(0);

      depositionLegend.AddEntry(&hObservedProfile, "Geant4 observed profile",
                                "p");

      depositionLegend.AddEntry(&hPredictedProfile,
                                "Bayesian posterior-mean prediction", "l");

      depositionLegend.Draw();

      depositionCanvas.Modified();
      depositionCanvas.Update();

      // Save the plot.
      TString depositionFilename =
          TString::Format("Bayesian_deposition_event_%04lld.pdf",
                          static_cast<long long>(eventID));

      depositionCanvas.SaveAs(depositionFilename.Data());

      std::cout << "Deposition profile plot saved: " << depositionFilename
                << std::endl;

      // Create MCMC trace plots for all inferred parameters.
      TString traceCanvasName =
          TString::Format("cTrace_%04lld", static_cast<long long>(eventID));

      TCanvas traceCanvas(traceCanvasName.Data(),
                          "Bayesian MCMC parameter traces", 1200, 900);

      traceCanvas.Divide(2, 2);

      // Initialize graphs.
      TGraph gRatio;
      TGraph gPeakEnergy;
      TGraph gPeakSigma;
      TGraph gPhotonMultiplicity;

      // Fill the graphs with the full chain history.
      for (int iteration = 0; iteration < nIterations; ++iteration) {

        const std::vector<double> &state = chainTrace[iteration];

        gRatio.SetPoint(iteration, iteration, state[0]);

        gPeakEnergy.SetPoint(iteration, iteration, state[1]);

        gPeakSigma.SetPoint(iteration, iteration, state[2]);

        if (inferPhotonMultiplicity) {
          gPhotonMultiplicity.SetPoint(iteration, iteration, state[3]);
        }
      }

      // Configure graph styles.
      gRatio.SetLineColor(kBlue + 1);
      gRatio.SetLineWidth(1);

      gPeakEnergy.SetLineColor(kRed + 1);
      gPeakEnergy.SetLineWidth(1);

      gPeakSigma.SetLineColor(kGreen + 2);
      gPeakSigma.SetLineWidth(1);

      gPhotonMultiplicity.SetLineColor(kMagenta + 1);
      gPhotonMultiplicity.SetLineWidth(1);

      // Draw amplitude-ratio trace.
      traceCanvas.cd(1);

      gRatio.SetTitle("Amplitude ratio;MCMC iteration;r");
      gRatio.Draw("AL");

      // Draw peak-energy trace.
      traceCanvas.cd(2);

      gPeakEnergy.SetTitle("Peak energy;MCMC iteration;E_{p} [MeV]");
      gPeakEnergy.Draw("AL");

      // Draw peak-width trace.
      traceCanvas.cd(3);

      gPeakSigma.SetTitle("Peak width;MCMC iteration;#sigma_{p} [MeV]");
      gPeakSigma.Draw("AL");

      // Draw photon-multiplicity trace.
      if (inferPhotonMultiplicity) {

        traceCanvas.cd(4);

        gPhotonMultiplicity.SetTitle(
            "Photon multiplicity;MCMC iteration;N_{#gamma}");

        gPhotonMultiplicity.Draw("AL");
      }

      // Save trace plots.
      traceCanvas.Modified();
      traceCanvas.Update();

      TString traceFilename = TString::Format("Bayesian_trace_event_%04lld.pdf",
                                              static_cast<long long>(eventID));

      traceCanvas.SaveAs(traceFilename.Data());

      std::cout << "MCMC trace plot saved: " << traceFilename << std::endl;
    }
    if ((ievt + 1) % 10 == 0) {
      std::cout << "Completed " << ievt + 1 << " events." << std::endl;
    }
  }

  std::cout << "Successfully reconstructed events: "
            << successfullyReconstructedEvents << std::endl;

  std::cout << "Total reconstruction time: "
            << totalReconstructionTimeMs / 1000.0 << " s" << std::endl;

  if (successfullyReconstructedEvents > 0) {
    const double averageTime =
        totalReconstructionTimeMs / successfullyReconstructedEvents;

    std::cout << "Average reconstruction time per event: " << averageTime
              << " ms" << std::endl;

    std::cout << "Average reconstruction rate: " << 1000.0 / averageTime
              << " events/s" << std::endl;
  }

  // ------------------------------------------------------------------------
  // 13. Save the complete result tree
  // ------------------------------------------------------------------------

  outputFile->cd();

  resultTree.Write();

  outputFile->Close();

  std::cout << "\nMCMC reconstruction completed." << std::endl;

  std::cout << "Output file: BayesianUnfolding_results.root" << std::endl;
}
