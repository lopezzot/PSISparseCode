#include "PrimaryGeneratorAction.hh"
#include "DetectorConstruction.hh"
#include "EventAction.hh"
#include "SimulationConfig.hh"
#include "SpectrumGenerator.hh"

#include "G4Event.hh"
#include "G4Exception.hh"
#include "G4Gamma.hh"
#include "G4ParticleGun.hh"
#include "G4SystemOfUnits.hh"
#include "G4ThreeVector.hh"
#include "Randomize.hh"

PrimaryGeneratorAction::PrimaryGeneratorAction(
    const DetectorConstruction *detector, EventAction *eventAction)
    : fDetector(detector), fEventAction(eventAction),
      fParticleGun(new G4ParticleGun(1)),
      fSpectrumGenerator(std::make_unique<SpectrumGenerator>()) {
  fParticleGun->SetParticleDefinition(G4Gamma::Definition());
  fParticleGun->SetParticleMomentumDirection(G4ThreeVector(0.0, 0.0, 1.0));
}

PrimaryGeneratorAction::~PrimaryGeneratorAction() { delete fParticleGun; }

void PrimaryGeneratorAction::GeneratePrimaries(G4Event *event) {
  fEventAction->ResetPrimaryTruth();

  // Monoenergetic response simulation
  if (SimulationConfig::UseMonoenergeticResponse) {
    // Determine the energy bin from the event ID
    const G4int eventID = event->GetEventID();

    const G4int energyBin = eventID / SimulationConfig::EventsPerMonoEnergy;

    // Check that the requested energy is valid
    if (energyBin < 0 ||
        energyBin >= SimulationConfig::NumberOfResponseEnergies) {
      G4Exception("PrimaryGeneratorAction::GeneratePrimaries",
                  "InvalidEnergyBin", FatalException,
                  "Energy bin outside the configured response range.");

      return;
    }

    // Calculate the center of the energy bin
    const G4double binWidth =
        (SimulationConfig::EnergyMax - SimulationConfig::EnergyMin) /
        SimulationConfig::NumberOfEnergyBins;

    const G4double monoEnergy =
        SimulationConfig::EnergyMin + (energyBin + 0.5) * binWidth;

    // Configure the gamma source
    fParticleGun->SetParticleDefinition(G4Gamma::Definition());

    fParticleGun->SetParticleEnergy(monoEnergy);

    fParticleGun->SetParticlePosition(
        G4ThreeVector(0.0, 0.0, fDetector->GetSourceZ()));

    fParticleGun->SetParticleMomentumDirection(G4ThreeVector(0.0, 0.0, 1.0));

    const G4int nGammas = SimulationConfig::NumberOfPrimaryGammas;

    // Generate 10000 gamma photons at the same energy
    fParticleGun->SetNumberOfParticles(nGammas);

    fParticleGun->GeneratePrimaryVertex(event);

    // Fill the existing truth information
    fEventAction->SetGeneratedSpectrumParameters(monoEnergy, 0.0);

    // Register all primary photons in the existing truth spectrum
    for (G4int i = 0; i < nGammas; ++i) {
      fEventAction->AddPrimaryGamma(monoEnergy);
    }

    return;
  }

  // Original accelerator-spectrum simulation
  fParticleGun->SetNumberOfParticles(1);

  // Determine the photon multiplicity for this event.
  G4int nGammas = SimulationConfig::NumberOfPrimaryGammas;

  if (SimulationConfig::UseVariablePrimaryMultiplicity) {
    const G4int multiplicityRange = SimulationConfig::MaxPrimaryGammas -
                                    SimulationConfig::MinPrimaryGammas + 1;

    nGammas = SimulationConfig::MinPrimaryGammas +
              static_cast<G4int>(G4UniformRand() * multiplicityRange);
  }

  // Generate photon energies independently of the selected multiplicity.
  const auto energies = fSpectrumGenerator->GenerateGammaEnergies(nGammas);

  fEventAction->SetGeneratedSpectrumParameters(
      fSpectrumGenerator->GetLastMean(), fSpectrumGenerator->GetLastSigma());

  for (const auto energy : energies) {
    fParticleGun->SetParticleEnergy(energy);

    fParticleGun->SetParticlePosition(
        G4ThreeVector(0.0, 0.0, fDetector->GetSourceZ()));

    fParticleGun->GeneratePrimaryVertex(event);

    fEventAction->AddPrimaryGamma(energy);
  }
}
