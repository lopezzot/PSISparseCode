# Spectrometer
A simple Geant4 simulation needed to understand if a longitudinally segmented calorimeter can work as a spectrometer for pulsed gamma fields with machine learning reconstruction.

## Build, compile and execute the spectrometer simulation
1. source Geant4 env
   ```sh
   source /relative_path_to/geant4-install/bin/geant4.sh
   ```
2. build directory, cmake and make
   ```sh
   mkdir build; cd build
   cmake -DGeant4_DIR=/absolute_path_to/geant4-install/lib/Geant4/ relative_path_to/Spectrometer
   make
   ```
3. execute with visualization
   ```sh
   ./Spectrometer
   ```
4. or, execute with macro card
   ```sh
   ./Spectrometer run.mac
   ```
5. To inspect the simulation output
   ```sh
   cd analysis
   root -l 'check_dataset.C("path-to/layer_signals.root")'
   ```
Optional. The variabile
   ```c++
   constexpr G4bool UseVariablePrimaryMultiplicity = true;
   ```
   let the number of primary photons per event being uniformly sampled in its range.
   To have a fixed number of gammas per event set it to `false`.

## Run the ML reconstruction
1. Create a python venv
   ```sh
   cd ml
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Train the net (spectrum and number of photons inference)
   ```sh
    python train_acceleratorspectrum_gammas.py --input layer_signals_wchanginggammas.root --events 0 1 2 3
   ```
   input file must contain events with a changing number of photons per event.
   `--events` selects the event numbers for which a spectrum plot is created.
2. Train the net (spectrum inference only)
   ```sh
   python3 train_acceleratorspectrum.py --input input_file.root
   ```
   input file must contain events with a fixed number of gammas per event.

## Build the response matrix and apply bayesian unfolding
1. The first step is to simulate mono-energetic photon pulses needed to build the response matrix.
   Change `include/SimulationConfig.hh`
   ```c++
   constexpr G4bool UseMonoenergeticResponse = true;
   ```
   Generate the dataset with Geant4
   ```sh
   ./Spectrometer response_matrix.mac
   ```
2. Check the output file create. Make sure it contains multiple events at the same energy in order to estimate fluctuations.
   ```sh
   cd response_matrix
   python check_response_root.py
   ```
   Assumes the file `response_matrix.root` is in the same path.
3. Build the response matrix and covariant matrices
   ```sh
   root -l -q 'BuildResponseMatrix.C+("response_matrix.root","response_matrix_extracted.root")'
   ```
   Uses as input `response_matrix.root` and generates `response_matrix_exctracted.root`.
4. Compare energy profiles on the input spectra in `response_matrix.root` obtained with the response matrix and with Geant4.
   ```sh
   python compare_response_to_original.py response_matrix_extracted.root layer_signals.root
   ```
   Here `layer_signals.root` refers to the G4 output file from the non mono-energetic spectrum.
5. Run the Bayesian unfolding using `response_matrix_extracted.root` and a Geant4 output file `layer_signals.root` (hardcoded paths)
   ```sh
   root -l -q 'BayesianUnfolding.C+()'
   ```
   The BayesianUnfolding inference is twofold: it can estimate the number of photons per event, or assume a fixed number of
   photons per event. The inference is selectable with
   ```cpp
   const bool inferPhotonMultiplicity = false;
   ```
6. Plot results from Bayesian unfolding.
   ```sh
   python plot_bayesian_results.py --input BayesianUnfolding_results.root --output-dir plots_bayesian --events 210 1900 997 1704
   ```
   `--events` let the user select for which events to plot the reconstructed spectrum (`210 1900 997 1704` are used in the publication).
