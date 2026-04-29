"""Detailed comparison of before/after ICA cleaning"""
import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal as scipy_signal

# Load the ICA solution
print("Loading ICA solution...")
ica = mne.preprocessing.read_ica("ica_solution.fif")
print(f"Excluded components: {ica.exclude}")

# Load and preprocess the data (same as in ica_analysis.py)
print("\nLoading and preprocessing data...")
data_file = Path("S001/S001R01.edf")
raw = mne.io.read_raw_edf(data_file, preload=True, verbose='error')

# Clean channel names
old_names = raw.ch_names.copy()
new_names = [ch.rstrip('.').strip() for ch in old_names]
raw.rename_channels(dict(zip(old_names, new_names)))

# Apply same preprocessing as ICA analysis
raw_filtered = raw.copy().filter(l_freq=1.0, h_freq=40.0, fir_design='firwin', verbose='error')
raw_filtered.set_eeg_reference('average', projection=True, verbose='error')
raw_filtered.apply_proj(verbose='error')

# Create cleaned version
raw_cleaned = raw_filtered.copy()
ica.apply(raw_cleaned, verbose='error')

print("\nGenerating detailed comparisons...\n")

# Create output directory
output_dir = Path("ica_comparison")
output_dir.mkdir(exist_ok=True)
print(f"Saving plots to: {output_dir}/\n")

# ============================================================================
# 1. COMPONENT VISUALIZATION - What was removed
# ============================================================================
print("1. Visualizing removed components...")

fig, axes = plt.subplots(len(ica.exclude), 1, figsize=(12, 3 * len(ica.exclude)))
if len(ica.exclude) == 1:
    axes = [axes]

for idx, comp_idx in enumerate(ica.exclude):
    # Get component time series
    sources = ica.get_sources(raw_filtered).get_data()
    comp_data = sources[comp_idx, :]
    times = raw_filtered.times

    axes[idx].plot(times[:1600], comp_data[:1600])  # First 10 seconds
    axes[idx].set_title(f'ICA Component {comp_idx} (REMOVED - Artifact)', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Time (s)')
    axes[idx].set_ylabel('Amplitude')
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
output_file = output_dir / 'removed_components.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  Saved: {output_file}")
plt.close()

# ============================================================================
# 2. CHANNEL-BY-CHANNEL COMPARISON - Multiple channels
# ============================================================================
print("2. Creating multi-channel comparison...")

# Select channels that typically show artifacts (peripheral channels)
channels_to_compare = ['Fp1', 'Fp2', 'F7', 'F8', 'T7', 'T8', 'Fc5', 'Fc6']
available_channels = [ch for ch in channels_to_compare if ch in raw_filtered.ch_names][:6]

fig, axes = plt.subplots(len(available_channels), 2, figsize=(16, 3 * len(available_channels)))

for idx, ch_name in enumerate(available_channels):
    ch_idx = raw_filtered.ch_names.index(ch_name)

    # Plot first 5 seconds
    start, stop = 0, int(5 * raw_filtered.info['sfreq'])
    times = raw_filtered.times[start:stop]

    # Before
    data_before = raw_filtered.get_data(picks=[ch_idx], start=start, stop=stop)[0]
    axes[idx, 0].plot(times, data_before * 1e6, 'b-', linewidth=0.5)
    axes[idx, 0].set_title(f'{ch_name} - Before ICA', fontweight='bold')
    axes[idx, 0].set_ylabel('Amplitude (µV)')
    axes[idx, 0].grid(True, alpha=0.3)

    # After
    data_after = raw_cleaned.get_data(picks=[ch_idx], start=start, stop=stop)[0]
    axes[idx, 1].plot(times, data_after * 1e6, 'r-', linewidth=0.5)
    axes[idx, 1].set_title(f'{ch_name} - After ICA', fontweight='bold')
    axes[idx, 1].set_ylabel('Amplitude (µV)')
    axes[idx, 1].grid(True, alpha=0.3)

    if idx == len(available_channels) - 1:
        axes[idx, 0].set_xlabel('Time (s)')
        axes[idx, 1].set_xlabel('Time (s)')

plt.tight_layout()
output_file = output_dir / 'channel_comparison.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  Saved: {output_file}")
plt.close()

# ============================================================================
# 3. OVERLAY COMPARISON - Direct before/after overlay
# ============================================================================
print("3. Creating overlay comparison...")

fig, axes = plt.subplots(3, 1, figsize=(14, 10))

for plot_idx, ch_name in enumerate(available_channels[:3]):
    ch_idx = raw_filtered.ch_names.index(ch_name)

    start, stop = 0, int(10 * raw_filtered.info['sfreq'])
    times = raw_filtered.times[start:stop]

    data_before = raw_filtered.get_data(picks=[ch_idx], start=start, stop=stop)[0] * 1e6
    data_after = raw_cleaned.get_data(picks=[ch_idx], start=start, stop=stop)[0] * 1e6

    axes[plot_idx].plot(times, data_before, 'b-', label='Before ICA', alpha=0.7, linewidth=1)
    axes[plot_idx].plot(times, data_after, 'r-', label='After ICA', alpha=0.7, linewidth=1)
    axes[plot_idx].set_title(f'{ch_name} - Overlay Comparison', fontweight='bold', fontsize=12)
    axes[plot_idx].set_ylabel('Amplitude (µV)')
    axes[plot_idx].legend(loc='upper right')
    axes[plot_idx].grid(True, alpha=0.3)

axes[-1].set_xlabel('Time (s)')
plt.tight_layout()
output_file = output_dir / 'overlay_comparison.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  Saved: {output_file}")
plt.close()

# ============================================================================
# 4. DIFFERENCE SIGNAL - What was removed
# ============================================================================
print("4. Computing difference signals...")

fig, axes = plt.subplots(3, 1, figsize=(14, 9))

for plot_idx, ch_name in enumerate(available_channels[:3]):
    ch_idx = raw_filtered.ch_names.index(ch_name)

    start, stop = 0, int(10 * raw_filtered.info['sfreq'])
    times = raw_filtered.times[start:stop]

    data_before = raw_filtered.get_data(picks=[ch_idx], start=start, stop=stop)[0] * 1e6
    data_after = raw_cleaned.get_data(picks=[ch_idx], start=start, stop=stop)[0] * 1e6
    difference = data_before - data_after

    axes[plot_idx].plot(times, difference, 'g-', linewidth=0.8)
    axes[plot_idx].set_title(f'{ch_name} - Removed Signal (Difference)', fontweight='bold', fontsize=12)
    axes[plot_idx].set_ylabel('Amplitude (µV)')
    axes[plot_idx].grid(True, alpha=0.3)
    axes[plot_idx].axhline(y=0, color='k', linestyle='--', alpha=0.3)

axes[-1].set_xlabel('Time (s)')
plt.tight_layout()
output_file = output_dir / 'difference_signals.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  Saved: {output_file}")
plt.close()

# ============================================================================
# 5. POWER SPECTRAL DENSITY COMPARISON
# ============================================================================
print("5. Computing power spectral density...")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for plot_idx, ch_name in enumerate(available_channels[:6]):
    ch_idx = raw_filtered.ch_names.index(ch_name)

    # Get all data for this channel
    data_before = raw_filtered.get_data(picks=[ch_idx])[0]
    data_after = raw_cleaned.get_data(picks=[ch_idx])[0]

    # Compute PSD
    freqs_before, psd_before = scipy_signal.welch(data_before, fs=raw_filtered.info['sfreq'],
                                                   nperseg=512)
    freqs_after, psd_after = scipy_signal.welch(data_after, fs=raw_cleaned.info['sfreq'],
                                                nperseg=512)

    # Plot
    axes[plot_idx].semilogy(freqs_before, psd_before, 'b-', label='Before ICA', alpha=0.7)
    axes[plot_idx].semilogy(freqs_after, psd_after, 'r-', label='After ICA', alpha=0.7)
    axes[plot_idx].set_xlim([0, 50])
    axes[plot_idx].set_title(f'{ch_name} - Power Spectrum', fontweight='bold')
    axes[plot_idx].set_xlabel('Frequency (Hz)')
    axes[plot_idx].set_ylabel('Power (V²/Hz)')
    axes[plot_idx].legend()
    axes[plot_idx].grid(True, alpha=0.3)

plt.tight_layout()
output_file = output_dir / 'power_spectrum_comparison.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  Saved: {output_file}")
plt.close()

# ============================================================================
# 6. QUANTITATIVE METRICS
# ============================================================================
print("\n6. Computing quantitative metrics...\n")

print("=" * 70)
print("QUANTITATIVE COMPARISON")
print("=" * 70)

# Select representative channels
test_channels = available_channels[:5]

print(f"\nAnalyzing channels: {', '.join(test_channels)}")
print("\n" + "-" * 70)
print(f"{'Channel':<10} | {'Variance Before':<15} | {'Variance After':<15} | {'Change %':<10}")
print("-" * 70)

variance_changes = []
for ch_name in test_channels:
    ch_idx = raw_filtered.ch_names.index(ch_name)

    data_before = raw_filtered.get_data(picks=[ch_idx])[0]
    data_after = raw_cleaned.get_data(picks=[ch_idx])[0]

    var_before = np.var(data_before)
    var_after = np.var(data_after)
    var_change = ((var_after - var_before) / var_before) * 100

    variance_changes.append(var_change)

    print(f"{ch_name:<10} | {var_before:>13.2e} | {var_after:>13.2e} | {var_change:>9.1f}%")

print("-" * 70)
print(f"Average variance change: {np.mean(variance_changes):.1f}%")

# Compute RMS amplitude
print("\n" + "-" * 70)
print(f"{'Channel':<10} | {'RMS Before (µV)':<15} | {'RMS After (µV)':<15} | {'Change %':<10}")
print("-" * 70)

rms_changes = []
for ch_name in test_channels:
    ch_idx = raw_filtered.ch_names.index(ch_name)

    data_before = raw_filtered.get_data(picks=[ch_idx])[0] * 1e6
    data_after = raw_cleaned.get_data(picks=[ch_idx])[0] * 1e6

    rms_before = np.sqrt(np.mean(data_before**2))
    rms_after = np.sqrt(np.mean(data_after**2))
    rms_change = ((rms_after - rms_before) / rms_before) * 100

    rms_changes.append(rms_change)

    print(f"{ch_name:<10} | {rms_before:>13.2f} | {rms_after:>13.2f} | {rms_change:>9.1f}%")

print("-" * 70)
print(f"Average RMS change: {np.mean(rms_changes):.1f}%")

# High frequency power (muscle artifact indicator)
print("\n" + "-" * 70)
print("HIGH FREQUENCY POWER (20-40 Hz) - Muscle Artifact Indicator")
print("-" * 70)
print(f"{'Channel':<10} | {'Before':<15} | {'After':<15} | {'Reduction %':<12}")
print("-" * 70)

hf_reductions = []
for ch_name in test_channels:
    ch_idx = raw_filtered.ch_names.index(ch_name)

    data_before = raw_filtered.get_data(picks=[ch_idx])[0]
    data_after = raw_cleaned.get_data(picks=[ch_idx])[0]

    # Bandpass filter for high frequencies
    data_before_hf = mne.filter.filter_data(data_before, raw_filtered.info['sfreq'],
                                            l_freq=20, h_freq=40, verbose='error')
    data_after_hf = mne.filter.filter_data(data_after, raw_cleaned.info['sfreq'],
                                           l_freq=20, h_freq=40, verbose='error')

    power_before = np.mean(data_before_hf**2)
    power_after = np.mean(data_after_hf**2)
    reduction = ((power_before - power_after) / power_before) * 100

    hf_reductions.append(reduction)

    print(f"{ch_name:<10} | {power_before:>13.2e} | {power_after:>13.2e} | {reduction:>11.1f}%")

print("-" * 70)
print(f"Average HF power reduction: {np.mean(hf_reductions):.1f}%")

print("\n" + "=" * 70)
print("INTERPRETATION:")
print("=" * 70)
print("Negative variance/RMS change = Signal amplitude reduced (artifacts removed)")
print("Positive HF power reduction = Muscle artifacts successfully removed")
print("If changes are small (<5%), artifacts were minimal in this recording")
print("=" * 70)

print("\n\nAll comparison files generated in ica_comparison/:")
print("  1. removed_components.png - Shows what ICA removed")
print("  2. channel_comparison.png - Side-by-side before/after")
print("  3. overlay_comparison.png - Overlaid signals")
print("  4. difference_signals.png - Shows removed artifacts")
print("  5. power_spectrum_comparison.png - Frequency domain comparison")
print(f"\nReview files in {output_dir}/ to see the differences!")
