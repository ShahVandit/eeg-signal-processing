"""Thoroughly understand the EEG data structure"""
import mne
import numpy as np
from pathlib import Path

# Load one of the EDF files
data_file = Path("S001/S001R01.edf")

print("=" * 70)
print("DETAILED EEG DATA ANALYSIS")
print("=" * 70)

# Load the raw EEG data
print(f"\nLoading: {data_file}")
raw = mne.io.read_raw_edf(data_file, preload=True)

# ============================================================================
# 1. BASIC INFORMATION
# ============================================================================
print("\n" + "=" * 70)
print("1. BASIC INFORMATION")
print("=" * 70)
print(f"Duration: {raw.times[-1]:.2f} seconds ({raw.times[-1]/60:.2f} minutes)")
print(f"Sampling rate: {raw.info['sfreq']} Hz")
print(f"Number of samples: {raw.n_times}")
print(f"Number of channels: {len(raw.ch_names)}")
print(f"Channel types: {set(raw.get_channel_types())}")

# ============================================================================
# 2. CHANNEL NAMES ANALYSIS
# ============================================================================
print("\n" + "=" * 70)
print("2. CHANNEL NAMES (Raw from file)")
print("=" * 70)
print("Index | Channel Name | Type | Unit")
print("-" * 70)
for i, ch in enumerate(raw.ch_names):
    ch_type = raw.get_channel_types()[i]
    # Get unit info
    ch_idx = raw.ch_names.index(ch)
    unit = raw.info['chs'][ch_idx]['unit']
    print(f"{i+1:3d}   | {ch:12s} | {ch_type:4s} | {unit}")

# Check if channel names have trailing characters
print("\n" + "=" * 70)
print("3. CHANNEL NAME ISSUES")
print("=" * 70)
has_dots = any(ch.endswith('.') for ch in raw.ch_names)
has_spaces = any(' ' in ch for ch in raw.ch_names)
print(f"Channels have trailing dots: {has_dots}")
print(f"Channels have spaces: {has_spaces}")

if has_dots:
    print("\nSample channel names:")
    for ch in raw.ch_names[:5]:
        print(f"  '{ch}' -> Cleaned: '{ch.rstrip('.')}'")

# ============================================================================
# 4. DATA STATISTICS
# ============================================================================
print("\n" + "=" * 70)
print("4. DATA STATISTICS (first 10 channels)")
print("=" * 70)
data = raw.get_data()
print("Channel         | Min      | Max      | Mean     | Std Dev")
print("-" * 70)
for i in range(min(10, len(raw.ch_names))):
    ch_name = raw.ch_names[i]
    ch_data = data[i]
    print(f"{ch_name:12s}    | {ch_data.min():8.2f} | {ch_data.max():8.2f} | "
          f"{ch_data.mean():8.2f} | {ch_data.std():8.2f}")

# ============================================================================
# 5. ANNOTATIONS (Events)
# ============================================================================
print("\n" + "=" * 70)
print("5. ANNOTATIONS (Events/Markers)")
print("=" * 70)
if raw.annotations:
    print(f"Number of annotations: {len(raw.annotations)}")
    print("\nOnset (s) | Duration (s) | Description")
    print("-" * 70)
    for ann in raw.annotations:
        print(f"{ann['onset']:9.2f} | {ann['duration']:12.2f} | {ann['description']}")

    # Unique event types
    unique_events = set(ann['description'] for ann in raw.annotations)
    print(f"\nUnique event types: {unique_events}")
else:
    print("No annotations found")

# ============================================================================
# 6. MONTAGE INFORMATION
# ============================================================================
print("\n" + "=" * 70)
print("6. MONTAGE (Electrode Positions)")
print("=" * 70)
montage = raw.get_montage()
if montage is None:
    print("No montage set in the file")
    print("\nAttempting to match with standard montages...")

    # Clean channel names
    cleaned_names = [ch.rstrip('.').strip() for ch in raw.ch_names]

    # Try different standard montages
    standard_montages = ['standard_1020', 'standard_1005', 'biosemi64']

    for montage_name in standard_montages:
        print(f"\nTrying: {montage_name}")
        try:
            test_montage = mne.channels.make_standard_montage(montage_name)
            montage_ch_names = test_montage.ch_names

            # Check how many channels match
            matches = [ch for ch in cleaned_names if ch in montage_ch_names]
            match_pct = len(matches) / len(cleaned_names) * 100

            print(f"  Matched: {len(matches)}/{len(cleaned_names)} channels ({match_pct:.1f}%)")
            if match_pct > 80:
                print(f"  ✓ Good match! This montage can be used.")
            elif match_pct > 50:
                print(f"  ~ Partial match. May work with warnings.")
            else:
                print(f"  ✗ Poor match. Not recommended.")

        except Exception as e:
            print(f"  Error: {e}")
else:
    print(f"Montage present: {montage}")
    print(f"Number of positions: {len(montage.ch_names)}")

# ============================================================================
# 7. RECOMMENDATIONS FOR ICA
# ============================================================================
print("\n" + "=" * 70)
print("7. RECOMMENDATIONS FOR ICA PREPROCESSING")
print("=" * 70)

recommendations = []

# Check sampling rate
if raw.info['sfreq'] >= 250:
    recommendations.append("✓ Sampling rate is good (>= 250 Hz)")
else:
    recommendations.append(f"⚠ Sampling rate is {raw.info['sfreq']} Hz. Consider if this is sufficient.")

# Check duration
if raw.times[-1] >= 30:
    recommendations.append(f"✓ Duration is adequate ({raw.times[-1]:.0f}s >= 30s)")
else:
    recommendations.append(f"⚠ Duration is short ({raw.times[-1]:.0f}s). ICA may be less reliable.")

# Check number of channels
if len(raw.ch_names) >= 20:
    recommendations.append(f"✓ Good number of channels ({len(raw.ch_names)})")
else:
    recommendations.append(f"⚠ Few channels ({len(raw.ch_names)}). Consider using fewer ICA components.")

# Channel names
if has_dots:
    recommendations.append("⚠ Channel names have trailing dots - need to be cleaned")
else:
    recommendations.append("✓ Channel names are clean")

# Montage
if montage is None:
    recommendations.append("⚠ No montage set - need to set standard montage for topographic plots")
else:
    recommendations.append("✓ Montage is present")

print("\nPreprocessing checklist:")
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec}")

print("\n" + "=" * 70)
print("NEXT STEPS FOR ICA:")
print("=" * 70)
print("1. Clean channel names (remove trailing dots)")
print("2. Set appropriate standard montage")
print("3. Apply bandpass filter (1-40 Hz recommended)")
print("4. Set EEG reference (average reference)")
print("5. Fit ICA with appropriate number of components")
print("   Recommended: 15-20 components for 64 channels")
print("=" * 70)
