"""Download EEG Motor Movement/Imagery Dataset from PhysioNet"""
import os
import urllib.request
from pathlib import Path

# Base URL for the dataset
BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"

# Download subject S001 (first subject as a test)
SUBJECT = "S001"

# Create directory for subject
subject_dir = Path(SUBJECT)
subject_dir.mkdir(exist_ok=True)

# Each subject has 14 runs (R01-R14) plus annotation files
runs = [f"R{i:02d}" for i in range(1, 15)]

print(f"Downloading data for {SUBJECT}...")

# Download each run file
for run in runs:
    edf_file = f"{SUBJECT}{run}.edf"
    # Construct the download URL
    url = f"{BASE_URL}/{SUBJECT}/{edf_file}"
    output_path = subject_dir / edf_file

    print(f"  Downloading {edf_file}...", end=" ", flush=True)

    try:
        urllib.request.urlretrieve(url, output_path)
        # Check if file is valid (not HTML)
        file_size = output_path.stat().st_size
        if file_size < 500000:  # EDF files from this dataset should be ~1-2MB
            print(f"Failed: File too small ({file_size} bytes, likely not actual EDF)")
            output_path.unlink()
        else:
            print(f"Done! ({file_size / 1024 / 1024:.2f} MB)")
    except Exception as e:
        print(f"Failed: {e}")

print(f"\nDownload complete! Files saved to {subject_dir}/")
print(f"Total files: {len(list(subject_dir.glob('*.edf')))}")
