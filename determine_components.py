"""Determine optimal number of ICA components using PCA scree plot"""
import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from kneed import KneeLocator

print("=" * 70)
print("PCA ANALYSIS - Determining Optimal Number of Components")
print("=" * 70)

# Load and preprocess data (same as ICA analysis)
print("\n[1/4] Loading and preprocessing data...")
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

print(f"  Data shape: {raw_filtered.n_times} samples × {len(raw_filtered.ch_names)} channels")

# ============================================================================
# Perform PCA
# ============================================================================
print("\n[2/4] Performing PCA...")

# Get data matrix (channels × time points)
data = raw_filtered.get_data().T  # Transpose to (samples × features)
print(f"  Data matrix: {data.shape[0]} samples × {data.shape[1]} features")

# Fit PCA with all components
pca = PCA(n_components=len(raw_filtered.ch_names))
pca.fit(data)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print(f"  PCA fitted with {len(explained_variance)} components")

# ============================================================================
# Find the elbow point (knee)
# ============================================================================
print("\n[3/4] Finding optimal number of components...")

# Method 1: Using knee detection algorithm
knee_locator = KneeLocator(
    range(1, len(explained_variance) + 1),
    explained_variance,
    curve='convex',
    direction='decreasing'
)
elbow_point = knee_locator.knee

# Method 2: Find where cumulative variance reaches 95% and 99%
n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
n_components_99 = np.argmax(cumulative_variance >= 0.99) + 1

print(f"\n  Elbow point (knee detection): {elbow_point} components")
print(f"  Components for 95% variance: {n_components_95}")
print(f"  Components for 99% variance: {n_components_99}")

# ============================================================================
# Create visualizations
# ============================================================================
print("\n[4/4] Creating visualizations...")

# Create output directory
output_dir = Path("pca_analysis")
output_dir.mkdir(exist_ok=True)
print(f"  Saving plots to: {output_dir}/")

fig = plt.figure(figsize=(16, 10))

# Plot 1: Scree plot (individual explained variance)
ax1 = plt.subplot(2, 2, 1)
ax1.plot(range(1, len(explained_variance) + 1), explained_variance * 100, 'bo-', linewidth=2, markersize=4)
if elbow_point:
    ax1.axvline(x=elbow_point, color='r', linestyle='--', linewidth=2, label=f'Elbow at {elbow_point}')
ax1.axvline(x=n_components_95, color='g', linestyle='--', linewidth=1.5, alpha=0.7, label=f'95% at {n_components_95}')
ax1.set_xlabel('Component Number', fontsize=12)
ax1.set_ylabel('Explained Variance (%)', fontsize=12)
ax1.set_title('Scree Plot - Individual Component Variance', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xlim([0, min(50, len(explained_variance))])

# Plot 2: Scree plot (zoomed in on first 30 components)
ax2 = plt.subplot(2, 2, 2)
n_show = min(30, len(explained_variance))
ax2.plot(range(1, n_show + 1), explained_variance[:n_show] * 100, 'bo-', linewidth=2, markersize=6)
if elbow_point and elbow_point <= n_show:
    ax2.axvline(x=elbow_point, color='r', linestyle='--', linewidth=2, label=f'Elbow at {elbow_point}')
    ax2.plot(elbow_point, explained_variance[elbow_point-1] * 100, 'ro', markersize=12)
ax2.set_xlabel('Component Number', fontsize=12)
ax2.set_ylabel('Explained Variance (%)', fontsize=12)
ax2.set_title('Scree Plot - First 30 Components (Zoomed)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

# Plot 3: Cumulative explained variance
ax3 = plt.subplot(2, 2, 3)
ax3.plot(range(1, len(cumulative_variance) + 1), cumulative_variance * 100, 'go-', linewidth=2, markersize=4)
ax3.axhline(y=95, color='orange', linestyle='--', linewidth=1.5, label='95% threshold')
ax3.axhline(y=99, color='red', linestyle='--', linewidth=1.5, label='99% threshold')
ax3.axvline(x=n_components_95, color='orange', linestyle='--', linewidth=1.5, alpha=0.7)
ax3.axvline(x=n_components_99, color='red', linestyle='--', linewidth=1.5, alpha=0.7)
if elbow_point:
    ax3.axvline(x=elbow_point, color='purple', linestyle='--', linewidth=2, label=f'Elbow at {elbow_point}')
ax3.set_xlabel('Number of Components', fontsize=12)
ax3.set_ylabel('Cumulative Explained Variance (%)', fontsize=12)
ax3.set_title('Cumulative Variance Explained', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend()
ax3.set_xlim([0, min(50, len(cumulative_variance))])

# Plot 4: Bar plot of first 20 components
ax4 = plt.subplot(2, 2, 4)
n_bars = min(20, len(explained_variance))
bars = ax4.bar(range(1, n_bars + 1), explained_variance[:n_bars] * 100, color='steelblue', alpha=0.7)
if elbow_point and elbow_point <= n_bars:
    bars[elbow_point-1].set_color('red')
ax4.set_xlabel('Component Number', fontsize=12)
ax4.set_ylabel('Explained Variance (%)', fontsize=12)
ax4.set_title('First 20 Components - Bar Chart', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
output_file = output_dir / 'pca_scree_plot.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"  Saved: {output_file}")
plt.close()

# ============================================================================
# Create detailed component table
# ============================================================================
print("\n" + "=" * 70)
print("COMPONENT ANALYSIS TABLE")
print("=" * 70)
print(f"{'Comp':<6} | {'Variance %':<12} | {'Cumulative %':<14} | {'Notes':<30}")
print("-" * 70)

for i in range(min(25, len(explained_variance))):
    notes = ""
    if i + 1 == elbow_point:
        notes = "← ELBOW POINT (Recommended)"
    elif i + 1 == n_components_95:
        notes = "← 95% variance threshold"
    elif i + 1 == n_components_99:
        notes = "← 99% variance threshold"
    elif i + 1 == 20:
        notes = "← Currently used in ICA"

    print(f"{i+1:<6} | {explained_variance[i]*100:>11.2f} | {cumulative_variance[i]*100:>13.2f} | {notes}")

if len(explained_variance) > 25:
    print("...")
    print(f"{len(explained_variance):<6} | {explained_variance[-1]*100:>11.2f} | {cumulative_variance[-1]*100:>13.2f} |")

# ============================================================================
# Recommendations
# ============================================================================
print("\n" + "=" * 70)
print("RECOMMENDATIONS")
print("=" * 70)

print("\nSummary:")
print(f"  Total channels: {len(raw_filtered.ch_names)}")
print(f"  Components analyzed: {len(explained_variance)}")
print(f"  Elbow point: {elbow_point} components")
print(f"  Currently using: 20 components (explains {cumulative_variance[19]*100:.2f}%)")

print("\nOptimal Number of Components:")

if elbow_point:
    print(f"\n  RECOMMENDED: {elbow_point} components")
    print(f"    Identified by elbow detection algorithm")
    print(f"    Explains {cumulative_variance[elbow_point-1]*100:.2f}% of variance")
else:
    print("\n  No clear elbow detected. Consider these options:")

print(f"\n  CONSERVATIVE: {n_components_95} components")
print(f"    Explains 95% of variance")

print(f"\n  COMPLETE: {n_components_99} components")
print(f"    Explains 99% of variance")

print(f"\n  MAXIMUM: {len(explained_variance)} components")
print(f"    One component per channel")

print("\nCurrent Status:")
if elbow_point == 20:
    print("  Current choice (20) matches the elbow point.")
elif abs(elbow_point - 20) <= 5:
    print(f"  Current choice (20) is close to optimal ({elbow_point}).")
else:
    print(f"  Consider changing from 20 to {elbow_point} components.")

print("\n" + "=" * 70)
print("To use the recommended number, update ica_analysis.py:")
print(f"  N_COMPONENTS = {elbow_point if elbow_point else n_components_95}")
print("=" * 70)
