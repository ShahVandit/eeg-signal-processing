"""Explore EEG data structure"""
import mne
from pathlib import Path

# Load one of the EDF files
data_file = Path("S001/S001R01.edf")

print("=" * 60)
print("Loading EEG data from:", data_file)
print("=" * 60)

# Load the raw EEG data
raw = mne.io.read_raw_edf(data_file, preload=True)

# Display basic information
print("\n Dataset Information:")
print(f"  Duration: {raw.times[-1]:.2f} seconds")
print(f"  Sampling rate: {raw.info['sfreq']} Hz")
print(f"  Number of channels: {len(raw.ch_names)}")
print(f"  Channel types: {set(raw.get_channel_types())}")

print("\n Channel Names:")
for i, ch in enumerate(raw.ch_names, 1):
    print(f"  {i:2d}. {ch}")

print("\n  Annotations (Events):")
if raw.annotations:
    for ann in raw.annotations:
        print(f"  {ann['onset']:6.2f}s - {ann['duration']:5.2f}s : {ann['description']}")
else:
    print("  No annotations found")

print("\n" + "=" * 60)
print("Data loaded successfully! Ready for ICA.")
print("=" * 60)
