# WASABIF Demo

This repository contains a demonstration implementation of the core WASABI fingerprinting (WASABIF) workflow.

The demo performs the following steps:

1. MR simulation and generation of a WASABIF training dictionary
2. Construction and training of a deep neural network
3. Import of synthetic WASABIF DICOM images
4. Neural-network inference
5. Output of ΔB₀ and relative B₁ (rB₁) maps

## Requirements

### MATLAB

Download Pulseq-CEST from:

https://github.com/kherz/pulseq-cest

Add the Pulseq-CEST folders required by the simulation code to the MATLAB search path before running the demo.

Example:

```matlab
addpath(genpath('/path/to/pulseq-cest'));
```

Replace `/path/to/pulseq-cest` with the actual Pulseq-CEST installation path on your computer.

The demo also requires the MATLAB functions included in this repository.

### Python

Install Python and the libraries imported by:

```text
deep_reco_WASABI_share.py
```

These include PyTorch and the other packages used for model construction, training, inference, data loading, and map export.

A dedicated Python virtual environment is recommended.

Example:

```bash
python -m venv wasabif_env
source wasabif_env/bin/activate
pip install torch numpy scipy matplotlib
```

Additional packages may be required depending on the imports used in `deep_reco_WASABI_share.py`.

## Demo Data

The repository includes a synthetic WASABIF phantom image series in DICOM format.

The synthetic DICOM dataset contains no human-subject data.

## Before Running the Demo

The MATLAB and Python files are provided as demonstration scripts rather than as a fully packaged application. Before execution, open the scripts and modify the file and directory paths as appropriate for your local environment.

In particular, check and update paths referring to:

- the Pulseq-CEST installation directory
- the supplied synthetic DICOM image directory
- the generated `dict_WASABIF.mat` file
- intermediate MATLAB data files
- trained-model and map-output directories

The required paths may differ between Windows, macOS, and Linux. Absolute paths included in the scripts should be replaced with valid paths on your computer.

## Usage

Run the files in the following order.

### 1. Import the synthetic DICOM image series

In MATLAB, run:

```matlab
dicomtorikomi_share
```

This script reads the supplied synthetic WASABIF DICOM image series and prepares the image data for inference. Before running it, modify the DICOM input directory and output-file paths in the script as appropriate for your local environment.

### 2. Generate the WASABIF training dictionary

In MATLAB, run:

```matlab
generate_dict_WASABI_share
```

This script performs MR simulations and generates the training dataset. Before running it, modify the paths for Pulseq-CEST, the sequence and YAML files, and the output directory as appropriate for your local environment:

```text
dict_WASABIF.mat
```

The generated dataset contains simulated WASABIF signal evolutions and their corresponding parameter values for DNN training.

### 3. Train the DNN and perform inference

Run:

```bash
python deep_reco_WASABI_share.py
```

Before running the script, modify the input and output file paths in `deep_reco_WASABI_share.py` as appropriate for your local environment.

This script performs:

- DNN model construction
- DNN training using `dict_WASABIF.mat`
- preprocessing of the imported synthetic DICOM data
- neural-network inference
- output of ΔB₀ and rB₁ maps

## Workflow

```text
Synthetic DICOM series
        |
        v
dicomtorikomi_share.m
        |
        v
Imported WASABIF image data
        |
        +-----------------------------+
                                      |
MR simulation                         |
        |                             |
        v                             |
generate_dict_WASABI_share.m          |
        |                             |
        v                             |
dict_WASABIF.mat                      |
        |                             |
        +-------------+---------------+
                      |
                      v
deep_reco_WASABI_share.py
                      |
                      v
DNN training and inference
                      |
                      v
ΔB₀ and rB₁ maps
```

## Expected Outputs

The demo is expected to generate:

- a simulated WASABIF training dataset
- a trained DNN model
- a ΔB₀ map
- an rB₁ map

The exact output filenames and output directories are defined in `deep_reco_WASABI_share.py`.

## Notes

- The demo is intended to reproduce the core WASABIF processing workflow.
- The supplied DICOM data are fully synthetic.
- Scanner-specific sequence implementation and patient imaging data are not included.
- Execution time depends on the number of simulated samples, the number of training epochs, and the available CPU/GPU resources.
- For a quick installation test, the number of simulated samples and training epochs may be reduced. Such a reduced configuration is intended only to verify that the code runs and does not reproduce the quantitative performance reported in the manuscript.
- File paths in the MATLAB and Python scripts are examples and should be edited as appropriate for your local environment before execution.

## Recommended Repository Structure

```text
WASABIF/
├── README.md
├── dicomtorikomi_share.m
├── generate_dict_WASABI_share.m
├── deep_reco_WASABI_share.py
├── sample_data/
│   └── synthetic_DICOM/
├── output/
└── LICENSE
```

## Data Availability

The repository provides the code and synthetic test data required to execute the core WASABIF workflow, including MR simulation, training-data generation, DNN construction and training, DICOM image import, neural-network inference, and output of ΔB₀ and rB₁ maps.

Patient imaging data, scanner-specific sequence implementation, and internal development utilities are not included.

## Citation

Citation information will be added after publication.
