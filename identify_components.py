"""Interactive ICA component identification and classification"""
import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats

print("=" * 70)
print("ICA COMPONENT IDENTIFICATION")
print("=" * 70)

# Load ICA solution
print("\nLoading ICA solution...")
ica = mne.preprocessing.read_ica("ica_solution.fif")
n_components = ica.n_components_

# Load and preprocess data
print("Loading data...")
data_file = Path("S001/S001R01.edf")
raw = mne.io.read_raw_edf(data_file, preload=True, verbose='error')

# Clean channel names
old_names = raw.ch_names.copy()
new_names = [ch.rstrip('.').strip() for ch in old_names]
raw.rename_channels(dict(zip(old_names, new_names)))

# Apply same preprocessing
raw_filtered = raw.copy().filter(l_freq=1.0, h_freq=40.0, fir_design='firwin', verbose='error')
raw_filtered.set_eeg_reference('average', projection=True, verbose='error')
raw_filtered.apply_proj(verbose='error')

print(f"\nAnalyzing {n_components} components...")

# ============================================================================
# Analyze each component
# ============================================================================

component_features = []

for comp_idx in range(n_components):
    print(f"\nComponent {comp_idx}:")

    # Get component properties
    sources = ica.get_sources(raw_filtered)
    comp_data = sources.get_data()[comp_idx, :]

    # 1. Spatial characteristics
    # Get the mixing matrix (how component projects to channels)
    mixing = ica.get_components()[:, comp_idx]
    max_channel_idx = np.argmax(np.abs(mixing))
    max_channel = raw_filtered.ch_names[max_channel_idx]

    # Check if frontal
    frontal_chs = ['Fp1', 'Fp2', 'Fpz', 'Af7', 'Af3', 'Af4', 'Af8']
    is_frontal = max_channel in frontal_chs

    # Check if lateral
    lateral_chs = ['F7', 'F8', 'T7', 'T8', 'Ft7', 'Ft8']
    is_lateral = max_channel in lateral_chs

    # Check if occipital
    occipital_chs = ['O1', 'O2', 'Oz', 'Po7', 'Po8', 'Poz']
    is_occipital = max_channel in occipital_chs

    # 2. Temporal characteristics
    # Compute variance and kurtosis
    variance = np.var(comp_data)
    kurtosis = scipy_stats.kurtosis(comp_data)

    # 3. Frequency characteristics
    freqs, psd = scipy_signal.welch(comp_data, fs=raw_filtered.info['sfreq'], nperseg=512)

    # Find dominant frequency
    peak_freq_idx = np.argmax(psd[(freqs >= 1) & (freqs <= 40)])
    peak_freq = freqs[(freqs >= 1) & (freqs <= 40)][peak_freq_idx]

    # Compute power in different bands
    alpha_power = np.mean(psd[(freqs >= 8) & (freqs <= 12)])
    beta_power = np.mean(psd[(freqs >= 13) & (freqs <= 30)])
    theta_power = np.mean(psd[(freqs >= 4) & (freqs <= 8)])
    high_freq_power = np.mean(psd[(freqs >= 20) & (freqs <= 40)])
    low_freq_power = np.mean(psd[(freqs >= 1) & (freqs <= 5)])

    # 4. Classify component
    classification = "Unknown"
    confidence = "Low"

    # Eye blink detection
    if is_frontal and low_freq_power > alpha_power and kurtosis > 5:
        classification = "Eye Blink (Vertical EOG)"
        confidence = "High"

    # Eye movement detection
    elif is_lateral and low_freq_power > alpha_power:
        classification = "Eye Movement (Horizontal EOG)"
        confidence = "Medium"

    # Muscle artifact detection
    elif high_freq_power > alpha_power * 2 and kurtosis > 3:
        classification = "Muscle Artifact"
        confidence = "High"

    # Alpha rhythm detection
    elif is_occipital and peak_freq >= 8 and peak_freq <= 12 and alpha_power > beta_power:
        classification = "Alpha Rhythm (8-12 Hz)"
        confidence = "High"

    # Beta rhythm detection
    elif peak_freq >= 13 and peak_freq <= 30 and beta_power > alpha_power:
        classification = "Beta Rhythm (13-30 Hz)"
        confidence = "Medium"

    # Theta rhythm detection
    elif peak_freq >= 4 and peak_freq <= 8 and theta_power > alpha_power:
        classification = "Theta Rhythm (4-8 Hz)"
        confidence = "Medium"

    # Store features
    component_features.append({
        'component': comp_idx,
        'classification': classification,
        'confidence': confidence,
        'max_channel': max_channel,
        'peak_freq': peak_freq,
        'variance': variance,
        'kurtosis': kurtosis,
        'is_frontal': is_frontal,
        'is_lateral': is_lateral,
        'is_occipital': is_occipital
    })

    print(f"  Classification: {classification} ({confidence} confidence)")
    print(f"  Max channel: {max_channel}")
    print(f"  Peak frequency: {peak_freq:.1f} Hz")
    print(f"  Kurtosis: {kurtosis:.2f}")

# ============================================================================
# Create comprehensive visualization
# ============================================================================
print("\n\nGenerating component identification plots...")

# Create output directory
output_dir = Path("component_analysis")
output_dir.mkdir(exist_ok=True)
print(f"Saving plots to: {output_dir}/")

# Plot each component with all diagnostic information
for comp_idx in range(min(n_components, 20)):  # Limit to 20 for visualization
    fig = plt.figure(figsize=(16, 10))

    features = component_features[comp_idx]

    # Add title with classification
    fig.suptitle(f'Component {comp_idx}: {features["classification"]} '
                f'({features["confidence"]} Confidence)',
                fontsize=16, fontweight='bold')

    # 1. Topographic map
    ax1 = plt.subplot(2, 3, 1)
    try:
        ica.plot_components(picks=[comp_idx], axes=ax1, show=False)
        ax1.set_title('Spatial Pattern (Topography)', fontweight='bold')
    except:
        ax1.text(0.5, 0.5, 'Topography not available\n(no valid montage)',
                ha='center', va='center', fontsize=12)
        ax1.set_title('Spatial Pattern (Topography)', fontweight='bold')
        ax1.axis('off')

    # 2. Time series (10 seconds)
    ax2 = plt.subplot(2, 3, 2)
    sources = ica.get_sources(raw_filtered)
    comp_data = sources.get_data()[comp_idx, :]
    times = sources.times

    # Plot 10 seconds
    n_samples = min(int(10 * raw_filtered.info['sfreq']), len(comp_data))
    ax2.plot(times[:n_samples], comp_data[:n_samples], 'b-', linewidth=0.8)
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Amplitude')
    ax2.set_title('Time Series (10 seconds)', fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # 3. Power spectrum
    ax3 = plt.subplot(2, 3, 3)
    freqs, psd = scipy_signal.welch(comp_data, fs=raw_filtered.info['sfreq'], nperseg=512)
    ax3.semilogy(freqs, psd, 'b-', linewidth=1.5)
    ax3.axvline(x=features['peak_freq'], color='r', linestyle='--',
               label=f'Peak: {features["peak_freq"]:.1f} Hz')
    ax3.set_xlim([0, 50])
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Power (V²/Hz)')
    ax3.set_title('Power Spectral Density', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Time series detail (2 seconds)
    ax4 = plt.subplot(2, 3, 4)
    n_samples_detail = min(int(2 * raw_filtered.info['sfreq']), len(comp_data))
    ax4.plot(times[:n_samples_detail], comp_data[:n_samples_detail], 'g-', linewidth=1.2)
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Amplitude')
    ax4.set_title('Time Series Detail (2 seconds)', fontweight='bold')
    ax4.grid(True, alpha=0.3)

    # 5. Frequency band power
    ax5 = plt.subplot(2, 3, 5)
    bands = ['Delta\n(1-4 Hz)', 'Theta\n(4-8 Hz)', 'Alpha\n(8-12 Hz)',
             'Beta\n(13-30 Hz)', 'Gamma\n(30-40 Hz)']

    delta_power = np.mean(psd[(freqs >= 1) & (freqs < 4)])
    theta_power = np.mean(psd[(freqs >= 4) & (freqs < 8)])
    alpha_power = np.mean(psd[(freqs >= 8) & (freqs < 12)])
    beta_power = np.mean(psd[(freqs >= 13) & (freqs < 30)])
    gamma_power = np.mean(psd[(freqs >= 30) & (freqs <= 40)])

    powers = [delta_power, theta_power, alpha_power, beta_power, gamma_power]
    colors = ['purple', 'blue', 'green', 'orange', 'red']

    bars = ax5.bar(bands, powers, color=colors, alpha=0.7)
    ax5.set_ylabel('Power (V²/Hz)')
    ax5.set_title('Power by Frequency Band', fontweight='bold')
    ax5.set_yscale('log')
    ax5.grid(True, alpha=0.3, axis='y')

    # 6. Component properties table
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    properties_text = f"""
    COMPONENT PROPERTIES
    -------------------------

    Classification: {features['classification']}
    Confidence: {features['confidence']}

    Spatial:
      Max Channel: {features['max_channel']}
      Frontal: {'Yes' if features['is_frontal'] else 'No'}
      Lateral: {'Yes' if features['is_lateral'] else 'No'}
      Occipital: {'Yes' if features['is_occipital'] else 'No'}

    Temporal:
      Variance: {features['variance']:.2e}
      Kurtosis: {features['kurtosis']:.2f}
        (>5: spiky, <3: smooth)

    Spectral:
      Peak Frequency: {features['peak_freq']:.1f} Hz
      Alpha Power: {alpha_power:.2e}
      Beta Power: {beta_power:.2e}
      High Freq Power: {np.mean(psd[(freqs >= 20) & (freqs <= 40)]):.2e}

    ARTIFACT? {'YES' if 'Artifact' in features['classification'] or 'EOG' in features['classification'] else 'NO'}
    """

    ax6.text(0.1, 0.9, properties_text, fontsize=10, verticalalignment='top',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    output_file = output_dir / f'component_{comp_idx:02d}_analysis.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_file}")
    plt.close()

# ============================================================================
# Summary table
# ============================================================================
print("\n" + "=" * 90)
print("COMPONENT CLASSIFICATION SUMMARY")
print("=" * 90)
print(f"{'Comp':<6} | {'Classification':<30} | {'Confidence':<10} | {'Max Ch':<8} | {'Peak Hz':<8}")
print("-" * 90)

for features in component_features:
    print(f"{features['component']:<6} | {features['classification']:<30} | "
          f"{features['confidence']:<10} | {features['max_channel']:<8} | "
          f"{features['peak_freq']:>7.1f}")

print("-" * 90)

# Identify artifacts
artifacts = [f['component'] for f in component_features
             if 'Artifact' in f['classification'] or 'EOG' in f['classification']]

print(f"\nRECOMMENDED COMPONENTS TO REMOVE: {artifacts}")
print(f"   Currently marked for removal: {ica.exclude}")

if set(artifacts) != set(ica.exclude):
    print(f"\nUpdate ica.exclude in your analysis script:")
    print(f"   ica.exclude = {artifacts}")

print("\n" + "=" * 90)
print("Review the generated PNG files for detailed component analysis!")
print("=" * 90)