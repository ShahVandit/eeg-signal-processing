# EEG ICA Analysis

Artifact removal pipeline for 64-channel EEG data from the PhysioNet EEG Motor Movement/Imagery Dataset.

Preprocesses raw EEG with bandpass filtering (1-40 Hz) and average referencing, uses PCA to determine the optimal number of components, then runs Extended Infomax ICA to decompose and classify signals by spatial topography, kurtosis, and power spectral density across frequency bands. Identified artifact components (EOG, muscle) are removed and before/after comparisons are generated.

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
