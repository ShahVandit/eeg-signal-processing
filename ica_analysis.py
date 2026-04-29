"""ICA Analysis on EEG Motor Movement/Imagery Dataset"""
import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, List, Optional


def load_and_preprocess_data(data_file: Path, verbose: bool = True) -> Tuple[mne.io.Raw, bool]:
    """
    Load EEG data from EDF file and prepare for ICA.

    Args:
        data_file: Path to EDF file
        verbose: Whether to print progress messages

    Returns:
        Tuple of (raw data object, has_montage flag)
    """
    if verbose:
        print("\n[1/6] Loading EEG data...")

    # Load raw data
    raw = mne.io.read_raw_edf(data_file, preload=True, verbose='error')
    if verbose:
        print(f"  Loaded: {raw.n_times} samples, {raw.info['sfreq']} Hz, {len(raw.ch_names)} channels")

    # Clean channel names (remove trailing dots)
    if verbose:
        print("  Cleaning channel names...")
    old_names = raw.ch_names.copy()
    new_names = [ch.rstrip('.').strip() for ch in old_names]
    raw.rename_channels(dict(zip(old_names, new_names)))
    n_renamed = sum(1 for old, new in zip(old_names, new_names) if old != new)
    if verbose:
        print(f"  Renamed {n_renamed} channels")

    # Try to set standard montage for electrode positions (optional for visualization)
    if verbose:
        print("  Attempting to set electrode montage...")
    has_montage = False
    try:
        montage = mne.channels.make_standard_montage('standard_1005')
        raw.set_montage(montage, on_missing='ignore', match_case=False)
        if verbose:
            print("  Montage set successfully")
        has_montage = True
    except Exception as e:
        if verbose:
            print(f"  Could not set montage: {e}")
            print("  Continuing without montage (topographic plots will be skipped)")

    return raw, has_montage


def apply_filtering(raw: mne.io.Raw, l_freq: float = 1.0, h_freq: float = 40.0,
                   verbose: bool = True) -> mne.io.Raw:
    """
    Apply bandpass filter to raw EEG data.

    Args:
        raw: Raw EEG data
        l_freq: Low frequency cutoff (Hz)
        h_freq: High frequency cutoff (Hz)
        verbose: Whether to print progress messages

    Returns:
        Filtered raw data
    """
    if verbose:
        print("\n[2/6] Preprocessing - Filtering...")
        print(f"  Applying bandpass filter: {l_freq}-{h_freq} Hz")

    raw_filtered = raw.copy().filter(l_freq=l_freq, h_freq=h_freq,
                                     fir_design='firwin', verbose='error')
    if verbose:
        print("  Filter applied successfully")

    return raw_filtered


def set_eeg_reference(raw: mne.io.Raw, verbose: bool = True) -> mne.io.Raw:
    """
    Set average EEG reference.

    Args:
        raw: Raw EEG data
        verbose: Whether to print progress messages

    Returns:
        Raw data with reference applied
    """
    if verbose:
        print("\n[3/6] Setting EEG reference...")

    raw.set_eeg_reference('average', projection=True, verbose='error')
    raw.apply_proj(verbose='error')

    if verbose:
        print("  Average reference applied")

    return raw


def fit_ica(raw: mne.io.Raw, n_components: int = 5, random_state: int = 42,
           verbose: bool = True) -> mne.preprocessing.ICA:
    """
    Fit ICA to preprocessed EEG data.

    Args:
        raw: Preprocessed raw EEG data
        n_components: Number of ICA components to extract
        random_state: Random seed for reproducibility
        verbose: Whether to print progress messages

    Returns:
        Fitted ICA object
    """
    if verbose:
        print(f"\n[4/6] Fitting ICA ({n_components} components)...")
        print("  This may take a few moments...")

    ica = mne.preprocessing.ICA(
        n_components=n_components,
        max_iter='auto',
        method='infomax',
        random_state=random_state,
        fit_params=dict(extended=True)
    )
    ica.fit(raw, verbose='error')

    if verbose:
        print(f"  ICA fitted successfully!")
        explained_var = ica.get_explained_variance_ratio(raw)
        if isinstance(explained_var, dict):
            for ch_type, var in explained_var.items():
                print(f"  Explained variance ({ch_type}): {var:.2%}")
        else:
            print(f"  Explained variance: {explained_var:.2%}")

    return ica


def visualize_components(ica: mne.preprocessing.ICA, raw: mne.io.Raw,
                        has_montage: bool, n_components: int = 20,
                        verbose: bool = True) -> dict:
    """
    Create visualizations of ICA components.

    Args:
        ica: Fitted ICA object
        raw: Preprocessed raw EEG data
        has_montage: Whether montage is available for topographic plots
        n_components: Number of components to visualize
        verbose: Whether to print progress messages

    Returns:
        Dictionary of output file paths
    """
    if verbose:
        print("\n[5/6] Generating ICA component visualizations...")

    # Create output directory
    output_dir = Path("ica_results")
    output_dir.mkdir(exist_ok=True)
    if verbose:
        print(f"  Saving plots to: {output_dir}/")

    output_files = {}

    # Plot ICA components (topographic maps) - only if montage is available
    if has_montage:
        try:
            fig = ica.plot_components(picks=range(min(n_components, ica.n_components_)),
                                     show=False)
            plt.suptitle('ICA Component Topographies', y=0.98)
            output_topo = output_dir / "ica_components_topomap.png"
            plt.savefig(output_topo, dpi=150, bbox_inches='tight')
            output_files['topomap'] = output_topo
            if verbose:
                print(f"  Saved: {output_topo}")
            plt.close()
        except Exception as e:
            if verbose:
                print(f"  Could not create topographic plots: {e}")
            has_montage = False

    if not has_montage:
        if verbose:
            print("  Skipping topographic plots (no valid montage)")
        # Create alternative visualization: component properties
        try:
            fig, axes = plt.subplots(4, 5, figsize=(15, 12))
            fig.suptitle('ICA Component Properties (Power Spectrum)', fontsize=16)
            for idx in range(min(n_components, ica.n_components_)):
                ax = axes.flatten()[idx]
                ica.plot_properties(raw, picks=[idx], axes=[ax], show=False)
            output_props = output_dir / "ica_component_properties.png"
            plt.tight_layout()
            plt.savefig(output_props, dpi=150, bbox_inches='tight')
            output_files['properties'] = output_props
            if verbose:
                print(f"  Saved: {output_props}")
            plt.close()
        except Exception as e:
            if verbose:
                print(f"  Could not create property plots: {e}")

    # Plot ICA sources (time series)
    fig = ica.plot_sources(raw, show=False, start=0, stop=10)
    output_sources = output_dir / "ica_component_timeseries.png"
    plt.savefig(output_sources, dpi=150, bbox_inches='tight')
    output_files['timeseries'] = output_sources
    if verbose:
        print(f"  Saved: {output_sources}")
    plt.close()

    return output_files


def identify_artifacts(ica: mne.preprocessing.ICA, raw: mne.io.Raw,
                      verbose: bool = True) -> List[int]:
    """
    Automatically identify artifact components.

    Args:
        ica: Fitted ICA object
        raw: Preprocessed raw EEG data
        verbose: Whether to print progress messages

    Returns:
        List of component indices to exclude
    """
    if verbose:
        print("\n[6/6] Identifying artifacts...")

    exclude_components = []

    # Find EOG artifacts (eye movements/blinks)
    try:
        eog_indices, eog_scores = ica.find_bads_eog(raw, threshold=3.0, verbose='error')
        if eog_indices:
            if verbose:
                print(f"  Found {len(eog_indices)} EOG artifact component(s): {eog_indices}")
            exclude_components.extend(eog_indices)
        else:
            if verbose:
                print("  No significant EOG artifacts detected")
    except:
        if verbose:
            print("  No EOG channels available for automatic detection")

    # Find muscle artifacts
    try:
        muscle_indices, muscle_scores = ica.find_bads_muscle(raw, verbose='error')
        if muscle_indices:
            if verbose:
                print(f"  Found {len(muscle_indices)} muscle artifact component(s): {muscle_indices}")
            exclude_components.extend(muscle_indices)
        else:
            if verbose:
                print("  No significant muscle artifacts detected")
    except:
        if verbose:
            print("  Could not detect muscle artifacts automatically")

    # Remove duplicates
    exclude_components = list(set(exclude_components))

    if exclude_components:
        ica.exclude = exclude_components
        if verbose:
            print(f"\n  Total components marked for removal: {ica.exclude}")
    else:
        if verbose:
            print("\n  No components marked for removal")
            print("  You may want to manually inspect components")

    return exclude_components


def apply_ica_cleaning(ica: mne.preprocessing.ICA, raw: mne.io.Raw,
                      n_chans: int = 5, time_window: Tuple[float, float] = (0, 5),
                      verbose: bool = True) -> Tuple[Optional[mne.io.Raw], Optional[Path]]:
    """
    Apply ICA to remove artifacts and create before/after comparison.

    Args:
        ica: Fitted ICA object with excluded components
        raw: Preprocessed raw EEG data
        n_chans: Number of channels to show in comparison plot
        time_window: Time window (start, stop) in seconds for comparison
        verbose: Whether to print progress messages

    Returns:
        Tuple of (cleaned raw data, comparison plot path)
    """
    if not ica.exclude:
        return None, None

    if verbose:
        print("\n[Cleaning] Applying ICA and removing artifacts...")

    # Create output directory
    output_dir = Path("ica_results")
    output_dir.mkdir(exist_ok=True)

    # Apply ICA
    raw_cleaned = raw.copy()
    ica.apply(raw_cleaned, verbose='error')

    # Create before/after comparison plot
    output_comparison = None
    try:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        # Select channels and time samples
        sfreq = raw.info['sfreq']
        start_sample = int(time_window[0] * sfreq)
        stop_sample = int(time_window[1] * sfreq)
        times = raw.times[start_sample:stop_sample]

        # Before ICA cleaning
        data_before = raw.get_data(picks=range(n_chans), start=start_sample, stop=stop_sample)
        for i in range(n_chans):
            axes[0].plot(times, data_before[i] + i * 5e-5, label=raw.ch_names[i])
        axes[0].set_title('Before ICA Cleaning')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Amplitude (offset for clarity)')
        axes[0].legend(loc='right')
        axes[0].grid(True, alpha=0.3)

        # After ICA cleaning
        data_after = raw_cleaned.get_data(picks=range(n_chans), start=start_sample, stop=stop_sample)
        for i in range(n_chans):
            axes[1].plot(times, data_after[i] + i * 5e-5, label=raw_cleaned.ch_names[i])
        axes[1].set_title(f'After ICA Cleaning ({len(ica.exclude)} components removed)')
        axes[1].set_xlabel('Time (s)')
        axes[1].set_ylabel('Amplitude (offset for clarity)')
        axes[1].legend(loc='right')
        axes[1].grid(True, alpha=0.3)

        output_comparison = output_dir / "ica_before_after_comparison.png"
        plt.tight_layout()
        plt.savefig(output_comparison, dpi=150, bbox_inches='tight')
        if verbose:
            print(f"  Saved comparison: {output_comparison}")
        plt.close()
    except Exception as e:
        if verbose:
            print(f"  Could not create comparison plot: {e}")

    return raw_cleaned, output_comparison


def save_ica_solution(ica: mne.preprocessing.ICA, output_file: Path = Path("ica_solution.fif"),
                     verbose: bool = True) -> Path:
    """
    Save ICA solution to file.

    Args:
        ica: Fitted ICA object
        output_file: Path to save ICA solution
        verbose: Whether to print progress messages

    Returns:
        Path to saved file
    """
    ica.save(output_file, overwrite=True, verbose='error')
    if verbose:
        print(f"\n  Saved ICA solution: {output_file}")
    return output_file


def print_summary(output_files: dict, ica_file: Path, has_montage: bool,
                 has_artifacts: bool):
    """
    Print summary of ICA analysis results.

    Args:
        output_files: Dictionary of generated output files
        ica_file: Path to saved ICA solution
        has_montage: Whether montage was available
        has_artifacts: Whether artifacts were found and removed
    """
    print("\n" + "=" * 60)
    print("ICA Analysis Complete!")
    print("=" * 60)
    print("\nGenerated files:")

    file_num = 1
    if 'topomap' in output_files:
        print(f"  {file_num}. {output_files['topomap']} - Component topographies")
        file_num += 1
    elif 'properties' in output_files:
        print(f"  {file_num}. {output_files['properties']} - Component properties")
        file_num += 1

    if 'timeseries' in output_files:
        print(f"  {file_num}. {output_files['timeseries']} - Component time series")
        file_num += 1

    if 'comparison' in output_files:
        print(f"  {file_num}. {output_files['comparison']} - Before/after comparison")
        file_num += 1

    print(f"  {file_num}. {ica_file} - ICA solution (can be reloaded)")

    print("\nNext steps:")
    print("  - Review component visualizations to identify artifacts")
    print("  - Manually exclude additional components if needed (ica.exclude)")
    print("  - Apply cleaned data to further analysis")


def main(data_file: Path = Path("S001/S001R01.edf"),
         n_components: int = 5,
         l_freq: float = 1.0,
         h_freq: float = 40.0):
    """
    Main ICA analysis pipeline.

    Args:
        data_file: Path to EDF file
        n_components: Number of ICA components to extract
        l_freq: Low frequency cutoff for bandpass filter (Hz)
        h_freq: High frequency cutoff for bandpass filter (Hz)
    """
    print("=" * 60)
    print("ICA Analysis Pipeline")
    print("=" * 60)

    # Step 1: Load and preprocess data
    raw, has_montage = load_and_preprocess_data(data_file)

    # Step 2: Apply filtering
    raw_filtered = apply_filtering(raw, l_freq=l_freq, h_freq=h_freq)

    # Step 3: Set EEG reference
    raw_filtered = set_eeg_reference(raw_filtered)

    # Step 4: Fit ICA
    ica = fit_ica(raw_filtered, n_components=n_components)

    # Step 5: Visualize components
    output_files = visualize_components(ica, raw_filtered, has_montage, n_components)

    # Step 6: Identify artifacts
    exclude_components = identify_artifacts(ica, raw_filtered)

    # Step 7: Apply cleaning if artifacts were found
    if exclude_components:
        raw_cleaned, comparison_plot = apply_ica_cleaning(ica, raw_filtered)
        if comparison_plot:
            output_files['comparison'] = comparison_plot

    # Step 8: Save ICA solution
    ica_file = save_ica_solution(ica)

    # Print summary
    print_summary(output_files, ica_file, has_montage, bool(exclude_components))


if __name__ == "__main__":
    # Configuration
    DATA_FILE = Path("S001/S001R01.edf")
    N_COMPONENTS = 5

    # Run ICA analysis
    main(data_file=DATA_FILE, n_components=N_COMPONENTS)
