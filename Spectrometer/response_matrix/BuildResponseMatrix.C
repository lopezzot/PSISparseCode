// ============================================================================
// BuildResponseMatrix.C
//
// Read the Geant4 monoenergetic-response ntuple and calculate:
//   1. The mean energy deposition per primary gamma (response matrix).
//   2. The mean total deposition per 10000-gamma pulse.
//   3. The pulse-to-pulse covariance matrix for each incident energy.
//   4. The pulse-to-pulse standard deviation in every detector layer.
//
// Expected input tree and branches (from the existing Geant4 RunAction):
//   TTree: LayerSignals
//   event
//   n_primary_gammas
//   total_primary_energy_MeV
//   generated_mean_MeV
//   generated_sigma_MeV
//   layer_edep_MeV       (vector<double>, length 180)
//   gamma_spectrum       (vector<double>, length 50)
//
// The truth energy-bin index is obtained from gamma_spectrum. This avoids
// relying on the order in which events are written to the ROOT file (which is
// particularly important when Geant4 runs in multithreaded mode).
//
// Run from ROOT with:
//   root -l -q 'BuildResponseMatrix.C("response_matrix.root")'
// or interactively:
//   root [0] .L BuildResponseMatrix.C+
//   root [1] BuildResponseMatrix("response_matrix.root")
//
// Output:
//   response_matrix_extracted.root
//
// IMPORTANT STATISTICAL NOTE:
// With only 10 pulse events per energy, each sample covariance matrix is
// rank-deficient (rank <= 9 for a 180-dimensional vector). The covariance
// matrices are still written for inspection, but they must NOT be used as a
// final full-rank likelihood covariance without additional statistics and/or
// a justified regularization model.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "TCanvas.h"
#include "TColor.h"
#include "TFile.h"
#include "TH1D.h"
#include "TH2D.h"
#include "TMatrixD.h"
#include "TMatrixDSym.h"
#include "TNamed.h"
#include "TString.h"
#include "TStyle.h"
#include "TTree.h"
#include "TTreeReader.h"
#include "TTreeReaderValue.h"

namespace ResponseMatrixConfig {
// Keep these values synchronized with SimulationConfig.hh.
constexpr int kNumberOfLayers = 180;
constexpr int kNumberOfEnergyBins = 50;
constexpr int kNumberOfPrimaryGammas = 10000;
constexpr double kEnergyMinMeV = 0.1;
constexpr double kEnergyMaxMeV = 500.0;

// Tolerance for comparing the stored generated mean with the expected
// center of the energy bin. Values in the ROOT file are stored in MeV.
constexpr double kEnergyToleranceMeV = 1.0e-6;
} // namespace ResponseMatrixConfig

void BuildResponseMatrix(
    const char *inputFileName = "response_matrix.root",
    const char *outputFileName = "response_matrix_extracted.root",
    const char *treeName = "LayerSignals") {
  using namespace ResponseMatrixConfig;

  // ------------------------------------------------------------------------
  // 1. Open and validate the input ROOT file.
  // ------------------------------------------------------------------------
  std::unique_ptr<TFile> inputFile(TFile::Open(inputFileName, "READ"));
  if (!inputFile || inputFile->IsZombie()) {
    std::cerr << "ERROR: Cannot open input ROOT file: " << inputFileName
              << std::endl;
    return;
  }

  TTree *tree = dynamic_cast<TTree *>(inputFile->Get(treeName));
  if (!tree) {
    std::cerr << "ERROR: Cannot find TTree '" << treeName << "' in "
              << inputFileName << std::endl;
    inputFile->ls();
    return;
  }

  std::cout << "Input file : " << inputFileName << std::endl;
  std::cout << "Tree       : " << treeName << std::endl;
  std::cout << "Entries    : " << tree->GetEntries() << std::endl;

  // ------------------------------------------------------------------------
  // 2. Set up typed readers for all branches needed by the calculation.
  //    Geant4 G4AnalysisManager writes the vector columns as
  //    std::vector<double> in the ROOT ntuple for this application.
  // ------------------------------------------------------------------------
  TTreeReader reader(tree);

  TTreeReaderValue<Int_t> nPrimary(reader, "n_primary_gammas");
  TTreeReaderValue<Double_t> totalPrimaryEnergy(reader,
                                                "total_primary_energy_MeV");
  TTreeReaderValue<Double_t> generatedMean(reader, "generated_mean_MeV");
  TTreeReaderValue<Double_t> generatedSigma(reader, "generated_sigma_MeV");
  TTreeReaderValue<std::vector<double>> layerEdep(reader, "layer_edep_MeV");
  TTreeReaderValue<std::vector<double>> gammaSpectrum(reader, "gamma_spectrum");

  // ------------------------------------------------------------------------
  // 3. Allocate accumulators.
  //
  // meanPulse[j][l] is the running mean total deposition in layer l for
  //    monoenergetic pulses at energy bin j.
  //
  // m2[j] is the Welford accumulator used to calculate the unbiased sample
  // covariance of the 180-dimensional pulse-deposition vector. Welford's
  // algorithm is numerically more stable than E[x x^T] - E[x]E[x]^T.
  // ------------------------------------------------------------------------
  std::vector<Long64_t> eventCount(kNumberOfEnergyBins, 0);

  std::vector<std::vector<double>> meanPulse(
      kNumberOfEnergyBins, std::vector<double>(kNumberOfLayers, 0.0));

  std::vector<TMatrixDSym> m2;
  m2.reserve(kNumberOfEnergyBins);
  for (int j = 0; j < kNumberOfEnergyBins; ++j) {
    m2.emplace_back(kNumberOfLayers);
    m2.back().Zero();
  }

  Long64_t invalidEvents = 0;
  Long64_t processedEvents = 0;

  const double binWidth = (kEnergyMaxMeV - kEnergyMinMeV) / kNumberOfEnergyBins;

  // Temporary vectors reused for each event.
  std::vector<double> delta(kNumberOfLayers, 0.0);
  std::vector<double> deltaAfterUpdate(kNumberOfLayers, 0.0);

  // ------------------------------------------------------------------------
  // 4. Loop over the ROOT events.
  // ------------------------------------------------------------------------
  while (reader.Next()) {
    ++processedEvents;

    // Basic event-level consistency checks.
    if (*nPrimary != kNumberOfPrimaryGammas) {
      std::cerr << "WARNING: Event has " << *nPrimary
                << " primary gammas instead of " << kNumberOfPrimaryGammas
                << ". Event skipped." << std::endl;
      ++invalidEvents;
      continue;
    }

    if (static_cast<int>(layerEdep->size()) != kNumberOfLayers) {
      std::cerr << "WARNING: layer_edep_MeV has length " << layerEdep->size()
                << " instead of " << kNumberOfLayers << ". Event skipped."
                << std::endl;
      ++invalidEvents;
      continue;
    }

    if (static_cast<int>(gammaSpectrum->size()) != kNumberOfEnergyBins) {
      std::cerr << "WARNING: gamma_spectrum has length "
                << gammaSpectrum->size() << " instead of "
                << kNumberOfEnergyBins << ". Event skipped." << std::endl;
      ++invalidEvents;
      continue;
    }

    // Identify the monoenergetic bin from the truth histogram.
    // Exactly one bin should be populated for each monoenergetic event.
    int energyBin = -1;
    int nonZeroBins = 0;
    double truthCountSum = 0.0;
    double largestTruthCount = -1.0;

    for (int j = 0; j < kNumberOfEnergyBins; ++j) {
      const double value = gammaSpectrum->at(j);
      if (!std::isfinite(value) || value < 0.0) {
        energyBin = -1;
        nonZeroBins = -100;
        break;
      }
      truthCountSum += value;
      if (value > 0.0) {
        ++nonZeroBins;
      }
      if (value > largestTruthCount) {
        largestTruthCount = value;
        energyBin = j;
      }
    }

    if (nonZeroBins != 1 ||
        std::abs(truthCountSum - kNumberOfPrimaryGammas) > 1.0e-6 ||
        energyBin < 0 || energyBin >= kNumberOfEnergyBins) {
      std::cerr << "WARNING: Invalid gamma_spectrum truth in event. "
                << "Event skipped." << std::endl;
      ++invalidEvents;
      continue;
    }

    // Cross-check the stored monoenergetic mean against the expected
    // center of the bin inferred from gamma_spectrum.
    const double expectedEnergy = kEnergyMinMeV + (energyBin + 0.5) * binWidth;

    if (std::abs(*generatedMean - expectedEnergy) > kEnergyToleranceMeV) {
      std::cerr << "WARNING: generated_mean_MeV does not match truth bin "
                << energyBin << ". Event skipped." << std::endl;
      ++invalidEvents;
      continue;
    }

    // Check the stored total primary energy.
    const double expectedTotalEnergy =
        kNumberOfPrimaryGammas * (*generatedMean);

    if (std::abs(*totalPrimaryEnergy - expectedTotalEnergy) >
        1.0e-6 * std::max(1.0, expectedTotalEnergy)) {
      std::cerr << "WARNING: total_primary_energy_MeV is inconsistent. "
                << "Event skipped." << std::endl;
      ++invalidEvents;
      continue;
    }

    // Check the generated spread. For a perfectly monoenergetic pulse it
    // should be zero (within numerical precision).
    if (std::abs(*generatedSigma) > 1.0e-10) {
      std::cerr << "WARNING: generated_sigma_MeV is not zero. "
                << "Event skipped." << std::endl;
      ++invalidEvents;
      continue;
    }

    // Check that all layer deposits are finite and non-negative.
    bool validDeposits = true;
    for (int l = 0; l < kNumberOfLayers; ++l) {
      const double value = layerEdep->at(l);
      if (!std::isfinite(value) || value < -1.0e-12) {
        validDeposits = false;
        break;
      }
    }
    if (!validDeposits) {
      std::cerr << "WARNING: Invalid layer energy deposition. "
                << "Event skipped." << std::endl;
      ++invalidEvents;
      continue;
    }

    // --------------------------------------------------------------------
    // 5. Update mean and covariance for this energy using multivariate
    //    Welford accumulation.
    // --------------------------------------------------------------------
    const Long64_t newCount = ++eventCount[energyBin];

    // First calculate the difference with the previous mean.
    for (int l = 0; l < kNumberOfLayers; ++l) {
      delta[l] = layerEdep->at(l) - meanPulse[energyBin][l];
    }

    // Update the running mean.
    for (int l = 0; l < kNumberOfLayers; ++l) {
      meanPulse[energyBin][l] += delta[l] / static_cast<double>(newCount);
    }

    // Difference between the new sample and the updated mean.
    for (int l = 0; l < kNumberOfLayers; ++l) {
      deltaAfterUpdate[l] = layerEdep->at(l) - meanPulse[energyBin][l];
    }

    // Update the symmetric second-moment matrix. Averaging the two
    // algebraically equivalent off-diagonal expressions suppresses tiny
    // floating-point asymmetries.
    for (int row = 0; row < kNumberOfLayers; ++row) {
      for (int col = row; col < kNumberOfLayers; ++col) {
        const double increment = 0.5 * (delta[row] * deltaAfterUpdate[col] +
                                        delta[col] * deltaAfterUpdate[row]);
        m2[energyBin](row, col) += increment;
      }
    }
  }

  // ------------------------------------------------------------------------
  // 6. Verify the TTreeReader completed without branch-reading errors.
  // ------------------------------------------------------------------------
  if (reader.GetEntryStatus() != TTreeReader::kEntryBeyondEnd) {
    std::cerr << "ERROR: TTreeReader ended with status "
              << reader.GetEntryStatus() << std::endl;
    std::cerr << "Check the branch names and ROOT branch types." << std::endl;
    return;
  }
  if (processedEvents == 0) {
    std::cerr << "ERROR: No entries were read from the input TTree."
              << std::endl;
    return;
  }

  std::cout << "\nProcessed entries : " << processedEvents << std::endl;
  std::cout << "Valid events      : " << (processedEvents - invalidEvents)
            << std::endl;
  std::cout << "Skipped events    : " << invalidEvents << std::endl;

  // ------------------------------------------------------------------------
  // 7. Create output ROOT file and response products.
  // ------------------------------------------------------------------------
  std::unique_ptr<TFile> outputFile(TFile::Open(outputFileName, "RECREATE"));
  if (!outputFile || outputFile->IsZombie()) {
    std::cerr << "ERROR: Cannot create output ROOT file: " << outputFileName
              << std::endl;
    return;
  }
  outputFile->cd();

  // The response matrix is defined as:
  //   R(layer, energyBin) = mean pulse deposition in that layer
  //                        / number of incident primary photons.
  // Units: MeV deposited per incident gamma.
  // The TH2D x-axis is incident energy; the y-axis is detector layer.
  TH2D hResponse("response_matrix_MeV_per_gamma",
                 "Response matrix;Incident #gamma energy [MeV];Detector layer",
                 kNumberOfEnergyBins, kEnergyMinMeV, kEnergyMaxMeV,
                 kNumberOfLayers, 0.5, kNumberOfLayers + 0.5);

  // Store the mean total deposition per 10000-gamma pulse as well. This is
  // useful for direct comparison with the original mixed-spectrum pulses.
  TH2D hMeanPulse("mean_deposition_per_pulse_MeV",
                  "Mean total deposition per monoenergetic pulse;Incident "
                  "#gamma energy [MeV];Detector layer",
                  kNumberOfEnergyBins, kEnergyMinMeV, kEnergyMaxMeV,
                  kNumberOfLayers, 0.5, kNumberOfLayers + 0.5);

  // In addition to the display histograms, store the matrices explicitly
  // as ROOT TMatrixD objects. Their indexing is (layer, energyBin), i.e.
  // responseMatrix(layer, energyBin) = R_{layer,energyBin}.
  TMatrixD responseMatrix(kNumberOfLayers, kNumberOfEnergyBins);
  TMatrixD meanPulseMatrix(kNumberOfLayers, kNumberOfEnergyBins);
  responseMatrix.Zero();
  meanPulseMatrix.Zero();

  // Layer-by-layer standard deviation of the total pulse deposition.
  TH2D hStdPulse("pulse_deposition_stddev_MeV",
                 "Pulse-to-pulse standard deviation;Incident #gamma energy "
                 "[MeV];Detector layer",
                 kNumberOfEnergyBins, kEnergyMinMeV, kEnergyMaxMeV,
                 kNumberOfLayers, 0.5, kNumberOfLayers + 0.5);

  // Number of valid pulse events simulated at each energy.
  TH1D hEventsPerEnergy("events_per_energy",
                        "Valid pulse events per energy;Incident #gamma energy "
                        "[MeV];Number of events",
                        kNumberOfEnergyBins, kEnergyMinMeV, kEnergyMaxMeV);

  // ------------------------------------------------------------------------
  // 8. Fill the histograms and write one pulse covariance matrix per energy.
  // ------------------------------------------------------------------------
  for (int j = 0; j < kNumberOfEnergyBins; ++j) {
    const int rootEnergyBin = j + 1;
    const double energyCenter = kEnergyMinMeV + (j + 0.5) * binWidth;
    const Long64_t n = eventCount[j];

    hEventsPerEnergy.SetBinContent(rootEnergyBin, n);

    if (n == 0) {
      std::cerr << "WARNING: No valid events for energy bin " << j << " ("
                << energyCenter << " MeV)." << std::endl;
      continue;
    }

    for (int l = 0; l < kNumberOfLayers; ++l) {
      const int rootLayerBin = l + 1;
      const double meanTotalPulse = meanPulse[j][l];
      const double responsePerGamma = meanTotalPulse / kNumberOfPrimaryGammas;

      hMeanPulse.SetBinContent(rootEnergyBin, rootLayerBin, meanTotalPulse);
      hResponse.SetBinContent(rootEnergyBin, rootLayerBin, responsePerGamma);

      // Matrix convention: rows = detector layers, columns = incident
      // energy bins. Divide the mean pulse signal by 10000 to obtain
      // the response per single incident gamma.
      meanPulseMatrix(l, j) = meanTotalPulse;
      responseMatrix(l, j) = responsePerGamma;

      double standardDeviation = 0.0;
      if (n >= 2) {
        const double variance = m2[j](l, l) / (n - 1);
        standardDeviation = std::sqrt(std::max(0.0, variance));
      }
      hStdPulse.SetBinContent(rootEnergyBin, rootLayerBin, standardDeviation);
    }

    // Save the unbiased sample covariance of the pulse-level 180-vector.
    // For n < 2, a sample covariance cannot be estimated.
    TMatrixDSym pulseCovariance(kNumberOfLayers);
    pulseCovariance.Zero();
    if (n >= 2) {
      for (int row = 0; row < kNumberOfLayers; ++row) {
        for (int col = row; col < kNumberOfLayers; ++col) {
          const double value = m2[j](row, col) / (n - 1);
          pulseCovariance(row, col) = value;
          pulseCovariance(col, row) = value;
        }
      }
    }

    std::ostringstream covarianceName;
    covarianceName << "pulse_covariance_bin_" << std::setw(2)
                   << std::setfill('0') << j;
    pulseCovariance.Write(covarianceName.str().c_str());
  }

  // Save all histograms and basic metadata.
  hResponse.Write();
  hMeanPulse.Write();
  hStdPulse.Write();
  hEventsPerEnergy.Write();
  responseMatrix.Write("R_layer_energy_MeV_per_gamma");
  meanPulseMatrix.Write("mean_pulse_deposition_layer_energy_MeV");

  // ========================================================================
  // Create and save the response matrix visualization
  // ========================================================================

  // Disable the statistics box
  gStyle->SetOptStat(0);

  // Set the color palette
  gStyle->SetPalette(kBird);

  // Increase the number of color levels
  hResponse.SetContour(100);

  // Set axis titles
  hResponse.GetXaxis()->SetTitle("Incident photon energy [MeV]");
  hResponse.GetYaxis()->SetTitle("Detector layer");
  hResponse.GetZaxis()->SetTitle(
      "Mean deposited energy per incident gamma [MeV]");

  // Improve axis formatting
  hResponse.GetXaxis()->SetTitleSize(0.045);
  hResponse.GetYaxis()->SetTitleSize(0.045);
  hResponse.GetZaxis()->SetTitleSize(0.040);

  hResponse.GetXaxis()->SetLabelSize(0.040);
  hResponse.GetYaxis()->SetLabelSize(0.040);
  hResponse.GetZaxis()->SetLabelSize(0.035);

  hResponse.GetZaxis()->SetTitleOffset(1.25);

  // Create canvas
  TCanvas responseCanvas("responseCanvas", "Geant4 detector response matrix",
                         1200, 850);

  // Adjust canvas margins to make room for the color scale
  responseCanvas.SetLeftMargin(0.12);
  responseCanvas.SetRightMargin(0.16);
  responseCanvas.SetBottomMargin(0.12);
  responseCanvas.SetTopMargin(0.08);

  // Draw the response matrix with a numerical color scale
  hResponse.Draw("COLZ");

  // Update canvas
  responseCanvas.Modified();
  responseCanvas.Update();

  // Save publication-quality figures
  responseCanvas.SaveAs("response_matrix_MeV_per_gamma.png");
  responseCanvas.SaveAs("response_matrix_MeV_per_gamma.pdf");

  // Also save the canvas inside the ROOT file
  outputFile->cd();
  responseCanvas.Write("response_matrix_canvas");

  // Store numerical metadata as TNamed strings instead of TParameter.
  // This avoids an unnecessary TParameter.h -> Riostream.h ->
  // <chrono>/<charconv> include chain that can trigger a libc++/macOS SDK
  // compatibility problem in some conda ROOT installations when ACLiC invokes
  // rootcling.
  TNamed("number_of_energy_bins", std::to_string(kNumberOfEnergyBins).c_str())
      .Write();
  TNamed("number_of_detector_layers", std::to_string(kNumberOfLayers).c_str())
      .Write();
  TNamed("number_of_primary_gammas_per_pulse",
         std::to_string(kNumberOfPrimaryGammas).c_str())
      .Write();
  TNamed("energy_min_MeV", std::to_string(kEnergyMinMeV).c_str()).Write();
  TNamed("energy_max_MeV", std::to_string(kEnergyMaxMeV).c_str()).Write();

  TNamed responseDefinition(
      "response_matrix_definition",
      "R(layer,energy_bin) = mean layer_edep_MeV per pulse / "
      "number of primary gammas; units: MeV deposited per incident gamma.");
  responseDefinition.Write();

  TNamed covarianceDefinition(
      "pulse_covariance_definition",
      "Unbiased sample covariance of the 180 layer_edep_MeV values "
      "across independent 10000-gamma monoenergetic pulse events; "
      "units: MeV^2.");
  covarianceDefinition.Write();

  // Every histogram, matrix, and metadata object has been explicitly
  // written above. Closing the file flushes the output.
  outputFile->Close();

  // ------------------------------------------------------------------------
  // 9. Print a human-readable summary and statistical warnings.
  // ------------------------------------------------------------------------
  std::cout << "\nEVENT COUNTS AND RESPONSE SUMMARY\n";
  std::cout << std::setw(5) << "Bin" << std::setw(16) << "Energy [MeV]"
            << std::setw(12) << "Events" << std::setw(22) << "Covariance status"
            << std::endl;

  for (int j = 0; j < kNumberOfEnergyBins; ++j) {
    const double energyCenter = kEnergyMinMeV + (j + 0.5) * binWidth;
    std::string covarianceStatus;
    if (eventCount[j] < 2) {
      covarianceStatus = "not estimable";
    } else if (eventCount[j] <= kNumberOfLayers) {
      covarianceStatus = "rank deficient";
    } else {
      covarianceStatus = "not guaranteed full-rank";
    }

    std::cout << std::setw(5) << j << std::setw(16) << std::fixed
              << std::setprecision(3) << energyCenter << std::setw(12)
              << eventCount[j] << std::setw(22) << covarianceStatus
              << std::endl;
  }

  bool allEnergiesPresent = true;
  bool anyRankDeficientCovariance = false;
  for (int j = 0; j < kNumberOfEnergyBins; ++j) {
    if (eventCount[j] == 0)
      allEnergiesPresent = false;
    if (eventCount[j] <= kNumberOfLayers) {
      anyRankDeficientCovariance = true;
    }
  }

  std::cout << "\nOutput file: " << outputFileName << std::endl;
  std::cout << "Response histogram: response_matrix_MeV_per_gamma" << std::endl;
  std::cout << "Covariance objects: pulse_covariance_bin_00 ... "
               "pulse_covariance_bin_49"
            << std::endl;

  if (!allEnergiesPresent || invalidEvents > 0) {
    std::cout << "WARNING: Some input events were missing or invalid. "
              << "Inspect the summary before using the response matrix."
              << std::endl;
  } else {
    std::cout << "SUCCESS: Response products were written." << std::endl;
  }

  if (anyRankDeficientCovariance) {
    std::cout << "STATISTICAL WARNING: With the current number of events per "
              << "energy, the 180x180 sample covariance is rank-deficient. "
              << "Increase the number of independent pulse events per "
              << "energy before using it as a full likelihood covariance."
              << std::endl;
  }
}
