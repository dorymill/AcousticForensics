# UNH ECE 814 Final Project
# Fall 2026
# Doryan Miller
#
# Acoustic Forensics of Handguns vis Principal Component Analysis
#
#
from scipy.io import wavfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import os

def extractWavSamples (wavFile):
    fs, audioData = wavfile.read(wavFile)

    return np.array(audioData) / 32768

def _find_sonic_crack_start(sig, fs, peak_height=None, search_ms=1.0):
    """
    Locate the start of the main impulse when a short precursor crack is present.

    A sonic-crack event contains a high-amplitude precursor peak followed by a
    deep dip and then the main gunshot impulse.  Clean impulses have only the
    monotonic rise to the main peak.
    """
    if sig is None or len(sig) < 3:
        return None

    sig = np.asarray(sig)
    if peak_height is None:
        peak_height = np.max(np.abs(sig))
    if peak_height <= 0:
        return None

    search_samples = min(len(sig), int((search_ms / 1000.0) * fs))
    if search_samples < 3:
        return None

    region = sig[:search_samples]
    positive_region = np.maximum(region, 0.0)
    peak_threshold = max(peak_height * 0.15, np.max(positive_region) * 0.15)
    peaks, peak_props = find_peaks(
        positive_region,
        height=peak_threshold,
        distance=1,
        prominence=peak_threshold * 0.05,
    )

    if len(peaks) < 2:
        return None

    for crack_pos in range(len(peaks) - 1):
        crack_idx = peaks[crack_pos]
        main_idx = peaks[crack_pos + 1]

        if main_idx - crack_idx < 1:
            continue
        if main_idx - crack_idx > int((0.5 / 1000.0) * fs):
            continue

        crack_amp = positive_region[crack_idx]
        main_amp = positive_region[main_idx]
        if crack_amp < peak_height * 0.2 or main_amp < peak_height * 0.2:
            continue
        if crack_amp < 0.5 * main_amp:
            continue
        if main_amp < 0.8 * crack_amp:
            continue

        trough_segment = positive_region[crack_idx + 1:main_idx]
        if len(trough_segment) == 0:
            continue

        trough_idx = crack_idx + 1 + int(np.argmin(trough_segment))
        trough_amp = positive_region[trough_idx]

        if trough_amp >= 0.5 * min(crack_amp, main_amp):
            continue

        rise_threshold = peak_height * 0.10
        for i in range(trough_idx + 1, main_idx + 1):
            if positive_region[i] >= rise_threshold:
                return i

    return None

def extract_gunshot_impulses(
    sig,
    fs,
    pre_trigger_ms=0.5,
    pre_trigger_no_crack_ms=0.5,
    extract_dur_ms=4.0,
    lockout_ms=100.0,
    peak_ratio=0.75,
    sonic_crack_max_duration_ms=0.17,
    sonic_crack_cutoff_ms=0.0
    ):
    
    """
    Extract gunshot impulses from audio signal.
    
    Args:
        sig: Audio signal (normalized)
        fs: Sample rate (Hz)
        pre_trigger_ms: Pre-trigger window before peak (ms)
        pre_trigger_no_crack_ms: Unused (kept for compatibility)
        extract_dur_ms: Total extraction duration (ms)
        lockout_ms: Lockout period to ignore reflections (ms)
        peak_ratio: Fraction of 99.9th percentile for peak detection
        sonic_crack_max_duration_ms: Unused
        sonic_crack_cutoff_ms: Unused
    """
    
    abs_sig = np.abs(sig)
    min_height = np.percentile(abs_sig, 99.9) * peak_ratio
    lockout_samples = int((lockout_ms / 1000.0) * fs)
    
    positive_sig = np.maximum(sig, 0.0)
    peaks, peak_props = find_peaks(
        positive_sig,
        height=min_height,
        distance=lockout_samples,
        width=(1, None)
    )
    
    pre_samples = int((pre_trigger_ms / 1000.0) * fs)
    total_samples = int((extract_dur_ms / 1000.0) * fs)
    
    impulses = []
    onset_indices = []
    peak_indices_used = []
    
    # Simple extraction: no crack handling
    for i, p in enumerate(peaks):
        start_idx = max(0, p - pre_samples)
        end_idx = start_idx + total_samples
        
        if end_idx <= len(sig):
            impulses.append(sig[start_idx:end_idx])
            onset_indices.append(start_idx)
            peak_indices_used.append(p)
            
    return np.array(impulses), np.array(onset_indices), fs, np.array(peak_indices_used)

def compute_shot_spectra(shots, fs, apply_hanning=True, zero_pad_length=None, 
                         trim_sonic_cracks=True):
    """
    Compute frequency spectra for each shot using FFT with RMS normalization,
    peak normalization, windowing, and zero padding.
    
    Args:
        shots: Array of shape (n_shots, n_samples)
        fs: Sample rate
        apply_hanning: If True, apply Hanning window to reduce spectral leakage
        zero_pad_length: Total length after zero padding (must be >= original length).
                        If None, no padding is applied.
        trim_sonic_cracks: If True, remove sonic cracks from start of shots
    
    Returns:
        spectra: Array of shape (n_shots, n_freqs) - magnitude spectra in dB
        freqs: Frequency bins corresponding to spectra columns
        rms_values: RMS value of each shot (before normalization)
    """
    spectra = []
    rms_values = []
    n_samples = shots.shape[1]
    
    # Determine FFT length
    if zero_pad_length is None:
        fft_length = n_samples
    else:
        fft_length = max(zero_pad_length, n_samples)
    
    for shot in shots:
        # Optionally trim sonic crack
        if trim_sonic_cracks:
            shot = trim_sonic_crack_from_shot(shot, fs)

        # Normalize by the peak absolute amplitude before FFT processing.
        peak_amplitude = np.max(np.abs(shot))
        if peak_amplitude > 0:
            shot = shot / peak_amplitude

        # Compute RMS
        rms = np.sqrt(np.mean(shot ** 2))
        rms_values.append(rms)
        
        # Normalize by RMS
        if rms > 0:
            normalized_shot = shot / rms
        else:
            normalized_shot = shot
        
        # Apply Hanning window
        if apply_hanning:
            window = np.hanning(len(normalized_shot))
            windowed_shot = normalized_shot * window
        else:
            windowed_shot = normalized_shot
        
        # Zero pad
        if fft_length > len(windowed_shot):
            padded_shot = np.pad(windowed_shot, (0, fft_length - len(windowed_shot)))
        else:
            padded_shot = windowed_shot[:fft_length]
        
        # Compute FFT
        fft_result = np.fft.fft(padded_shot)
        magnitude = np.abs(fft_result[:fft_length // 2])
        
        # Convert to dB
        magnitude_db = 20 * np.log10(magnitude + 1e-10)
        spectra.append(magnitude_db)
    
    freqs = np.fft.fftfreq(fft_length, 1 / fs)[:fft_length // 2]
    
    return np.array(spectra), freqs, np.array(rms_values)

def perform_pca_on_spectra(spectra, n_components=5):
    """
    Perform PCA on shot frequency spectra.
    
    Args:
        spectra: Array of shape (n_shots, n_freqs)
        n_components: Number of principal components to extract
    
    Returns:
        pca: Fitted PCA object
        transformed_data: Spectra projected onto principal components
        explained_variance: Variance explained by each component
    """
    # Standardize the spectra (important for PCA)
    scaler = StandardScaler()
    spectra_scaled = scaler.fit_transform(spectra)
    
    # Fit PCA
    pca = PCA(n_components=n_components)
    transformed_data = pca.fit_transform(spectra_scaled)
    
    return pca, transformed_data, scaler

def find_all_audio_files(folder_path, extension='.wav', exclude_keyword='Noise'):
    """
    Recursively find all audio files in a folder structure, excluding files with specific keyword.
    
    Args:
        folder_path: Top-level folder path
        extension: Audio file extension (default '.wav')
        exclude_keyword: Keyword to exclude from filenames (default 'Noise')
    
    Returns:
        List of full file paths
    """
    audio_files = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(extension):
                # Skip files containing the exclude keyword
                if exclude_keyword.lower() not in file.lower():
                    audio_files.append(os.path.join(root, file))
    return sorted(audio_files)

def process_platform(platform_name, folder_path, fs=48000, extraction_params=None,
                     zero_pad_length=8192, freq_min=100, freq_max=10000, 
                     n_components=10, display_shots=False, exclude_keyword='Noise'):
    """
    Process all audio files in a platform folder and perform PCA analysis with full visualization.
    
    Args:
        platform_name: Name of the platform (for labels)
        folder_path: Top-level folder containing audio files
        fs: Sample rate
        extraction_params: Dictionary with platform-specific extraction parameters
        zero_pad_length: FFT zero padding length
        freq_min: Minimum frequency (Hz)
        freq_max: Maximum frequency (Hz)
        n_components: Number of principal components to compute
        display_shots: If True, display each detected shot for parameter tuning
        exclude_keyword: Keyword to exclude from filenames (default 'Noise')
    
    Returns:
        Dictionary containing analysis results
    """
    # Set default extraction parameters if not provided
    if extraction_params is None:
        extraction_params = {
            'pre_trigger_ms': 0.0,
            'extract_dur_ms': 4.0,
            'lockout_ms': 100.0,
            'peak_ratio': 0.75,
            'sonic_crack_max_duration_ms': 0.17,
            'sonic_crack_cutoff_ms': 0.5,
        }
    
    print(f"\n{'='*60}")
    print(f"Processing Platform: {platform_name}")
    print(f"{'='*60}")
    print(f"Extraction Parameters:")
    for key, value in extraction_params.items():
        print(f"  {key}: {value}")
    if display_shots:
        print("  [Display Mode: ON - Shots will be visualized]")
    print()
    
    # Find all audio files (excluding those with exclude_keyword)
    audio_files = find_all_audio_files(folder_path, exclude_keyword=exclude_keyword)
    print(f"[+] Found {len(audio_files)} audio files in {folder_path}\n")
    
    if not audio_files:
        print(f"[!] No audio files found in {folder_path}")
        return None
    
    # Extract shots from all files
    all_shots = []
    total_shots_extracted = 0
    
    for audio_file in audio_files:
        print(f"[+] Processing: {os.path.basename(audio_file)}")
        try:
            audio = extractWavSamples(audio_file)
            shots, _, _, _ = extract_gunshot_impulses(
                audio,
                fs,
                pre_trigger_ms=extraction_params.get('pre_trigger_ms', 0.0),
                extract_dur_ms=extraction_params.get('extract_dur_ms', 4.0),
                lockout_ms=extraction_params.get('lockout_ms', 100.0),
                peak_ratio=extraction_params.get('peak_ratio', 0.75),
                sonic_crack_max_duration_ms=extraction_params.get('sonic_crack_max_duration_ms', 0.17),
                sonic_crack_cutoff_ms=extraction_params.get('sonic_crack_cutoff_ms', 0.5),
            )
            
            if len(shots) > 0:
                all_shots.append(shots)
            print(f"    - Extracted {len(shots)} shots\n")

            for shot_idx, shot in enumerate(shots):
                dft_resolution_hz = fs / len(shot) if len(shot) > 0 else 0.0
                print(
                    f"      Shot {shot_idx + 1}: {len(shot)} samples, "
                    f"DFT resolution = {dft_resolution_hz:.3f} Hz "
                    "(before zero-padding)"
                )
            if len(shots) > 0:
                print()
            
            # Display shots if enabled
            if display_shots:
                for shot_idx, shot in enumerate(shots):
                    total_shots_extracted += 1
                    n = np.arange(0, len(shot), 1)
                    t = n / fs
                    
                    fig, ax = plt.subplots(figsize=(12, 4))
                    ax.plot(t, shot, linewidth=1.5, color='steelblue')
                    ax.set_xlabel('Time (s)')
                    ax.set_ylabel('Amplitude')
                    ax.set_title(f'{platform_name} - {os.path.basename(audio_file)} - Shot #{shot_idx + 1} (Total: {total_shots_extracted})')
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.show()
            
        except Exception as e:
            print(f"    - Error: {e}\n")
            continue
    
    if not all_shots:
        print(f"[!] No shots extracted from {platform_name}")
        return None
    
    # Combine all shots
    all_shots_combined = np.vstack(all_shots)
    print(f"[+] Total shots extracted: {len(all_shots_combined)}\n")
    
    # Compute frequency spectra
    print(f"[+] Computing frequency spectra (peak normalized, RMS normalized, Hanning window, zero padding)...\n")
    spectra, freqs, rms_values = compute_shot_spectra(
        all_shots_combined, fs, apply_hanning=True, zero_pad_length=zero_pad_length
    )
    print(f"[+] Computed {len(spectra)} spectra of shape {spectra.shape}\n")
    print(f"[+] RMS: mean={np.mean(rms_values):.4f}, std={np.std(rms_values):.4f}\n")
    
    # Create frequency mask
    freq_mask = (freqs >= freq_min) & (freqs <= freq_max)
    freqs_filtered = freqs[freq_mask]
    spectra_filtered = spectra[:, freq_mask]
    
    # Perform PCA
    print(f"[+] Performing PCA...\n")
    if not isinstance(n_components, (int, np.integer)) or isinstance(n_components, bool) or n_components < 1:
        raise ValueError("n_components must be a positive integer")

    n_components = min(
        int(n_components),
        spectra_filtered.shape[0],
        spectra_filtered.shape[1],
    )
    pca, transformed_data, scaler = perform_pca_on_spectra(
        spectra_filtered,
        n_components=n_components,
    )
    
    print(f"[+] Explained variance ratio: {pca.explained_variance_ratio_}\n")
    print(f"[+] Total variance (first {n_components}): {sum(pca.explained_variance_ratio_):.4f}\n")
    
    # ===== PLOTTING SECTION =====
    print(f"[+] Generating analysis plots for {platform_name}...\n")
    
    mean_spectrum = np.mean(spectra_filtered, axis=0)
    
    # Plot 1: Principal Components with Mean Spectrum
    num_plot_components = n_components
    grid_columns = min(5, num_plot_components)
    grid_rows = int(np.ceil(num_plot_components / grid_columns))
    fig, axes = plt.subplots(
        grid_rows,
        grid_columns,
        figsize=(4 * grid_columns, 4 * grid_rows),
        sharex=True,
    )
    axes_flat = np.asarray(axes).reshape(-1)
    fig.suptitle(f'{platform_name} - Principal Components', fontsize=16, fontweight='bold')
    
    for i in range(num_plot_components):
        pc = pca.components_[i]
        
        ax2 = axes_flat[i].twinx()
        axes_flat[i].plot(freqs_filtered, pc, linewidth=1.8, color='steelblue',
                     label=f'PC{i + 1}')
        ax2.plot(freqs_filtered, mean_spectrum, linewidth=2.5, color='purple', 
                label='Mean Spectrum', linestyle='-', alpha=0.8)
        
        axes_flat[i].set_title(f'PC {i+1} ({pca.explained_variance_ratio_[i]:.2%})')
        axes_flat[i].set_xlabel('Frequency (Hz)')
        axes_flat[i].set_xlim([freq_min, freq_max])
        axes_flat[i].set_ylabel('Coefficient')
        ax2.set_ylabel('Magnitude (dB)', color='purple')
        ax2.tick_params(axis='y', labelcolor='purple')
        axes_flat[i].grid(True, alpha=0.3)
        
        if i == 0:
            ax2.legend(loc='upper right')

    for i in range(num_plot_components, len(axes_flat)):
        axes_flat[i].axis('off')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    
    # Plot 2: Shots in PCA Space (2D)
    if n_components >= 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(transformed_data[:, 0], transformed_data[:, 1], 
                  alpha=0.6, s=50, c='steelblue', edgecolors='black', linewidth=0.5)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax.set_title(f'{platform_name} - Within-Platform PCA (2D)')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    # Plot 3: All Spectra Overlay
    fig, ax = plt.subplots(figsize=(12, 6))
    for spectrum in spectra_filtered:
        ax.plot(freqs_filtered, spectrum, alpha=0.2, color='steelblue', linewidth=1)
    
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title(f'{platform_name} - All Shot Frequency Spectra (100 Hz - 10 kHz)')
    ax.set_xlim([freq_min, freq_max])
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Plot 4: Spectral Density
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.tile(freqs_filtered, len(spectra_filtered))
    y = spectra_filtered.flatten()

    # Exclude the numerical FFT floor near -200 dB from the vertical range.
    visible_y = y[np.isfinite(y) & (y > -199.0)]

    if len(visible_y) > 0:
        y_min = float(np.percentile(visible_y, 1))
        y_max = float(np.percentile(visible_y, 99.5))
    else:
        y_min = float(np.min(y))
        y_max = float(np.max(y))

    h = ax.hist2d(
        x,
        y,
        bins=[100, 100],
        range=[[freq_min, freq_max], [y_min, y_max]],
        cmap='Blues',
    )
    ax.plot(
        freqs_filtered,
        mean_spectrum,
        linewidth=3,
        color='darkblue',
        label='Mean Spectrum',
    )
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.set_title(f'{platform_name} - Spectral Density')
    ax.set_xlim([freq_min, freq_max])
    ax.set_ylim([y_min, y_max])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.colorbar(h[3], ax=ax, label='Count')
    plt.tight_layout()
    plt.show()
    
    # Plot 5: 3D PCA
    if n_components >= 3:
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(transformed_data[:, 0], transformed_data[:, 1], transformed_data[:, 2],
                  alpha=0.6, s=50, c='steelblue', edgecolors='black', linewidth=0.5)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.2%})')
        ax.set_title(f'{platform_name} - Within-Platform PCA (3D)')
        ax.legend(['Shots'], fontsize=12)
        plt.tight_layout()
        plt.show()
    
    # Plot 6: Cumulative Variance Explained
    fig, ax = plt.subplots(figsize=(10, 6))
    cumsum_var = np.cumsum(pca.explained_variance_ratio_)
    component_numbers = np.arange(1, n_components + 1)
    ax.plot(component_numbers, cumsum_var * 100, marker='o', linewidth=2.5, 
           markersize=8, color='steelblue')
    ax.fill_between(component_numbers, cumsum_var * 100, alpha=0.3, color='steelblue')
    ax.set_xlabel('Number of Components')
    ax.set_ylabel('Cumulative Variance Explained (%)')
    ax.set_title(f'{platform_name} - Cumulative Variance Explained')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(component_numbers)
    ax.axhline(y=90, color='r', linestyle='--', alpha=0.5, label='90% threshold')
    ax.legend()
    plt.tight_layout()
    plt.show()
    
    return {
        'platform_name': platform_name,
        'shots': all_shots_combined,
        'spectra': spectra_filtered,
        'freqs': freqs_filtered,
        'spectra_filtered': spectra_filtered,
        'freqs_filtered': freqs_filtered,
        'pca': pca,
        'pca_result': pca,
        'transformed_data': transformed_data,
        'pca_scores': transformed_data,
        'rms_values': rms_values,
        'num_shots': len(all_shots_combined),
        'n_components': n_components,
        'audio_files_processed': audio_files
    }

def debug_peak_detection(sig, fs, peak_ratio=0.75, lockout_ms=100.0):
    """
    Debug function to visualize detected peaks and their characteristics.
    
    Args:
        sig: Audio signal
        fs: Sample rate
        peak_ratio: Peak detection threshold
        lockout_ms: Lockout between peaks
    """
    min_height = np.percentile(np.abs(sig), 99.9) * peak_ratio
    lockout_samples = int((lockout_ms / 1000.0) * fs)
    
    peaks, peak_props = find_peaks(
        np.maximum(sig, 0.0),
        height=min_height,
        distance=lockout_samples,
        width=(1, None)
    )
    
    print(f"\n{'='*80}")
    print(f"Peak Detection Debug Report")
    print(f"{'='*80}")
    print(f"Sample rate: {fs} Hz")
    print(f"Min height threshold: {min_height:.6f}")
    print(f"Lockout distance: {lockout_samples} samples ({lockout_ms}ms)")
    print(f"Total peaks detected: {len(peaks)}")
    print(f"{'='*80}\n")
    
    print(f"{'Peak#':<6} {'Sample':<10} {'Time(ms)':<12} {'Height':<10} {'Width(smp)':<12} {'Width(ms)':<10}")
    print("-" * 80)
    
    for i, (peak_idx, height, width) in enumerate(zip(peaks, peak_props['peak_heights'], peak_props['widths'])):
        time_ms = (peak_idx / fs) * 1000
        width_ms = (width / fs) * 1000
        print(f"{i:<6} {peak_idx:<10} {time_ms:<12.3f} {height:<10.6f} {width:<12.1f} {width_ms:<10.4f}")
    
    return peaks, peak_props

def analyze_labeled_data_pattern(csv_file):
    """
    Analyze the labeled CSV to understand sonic crack characteristics.
    
    Args:
        csv_file: Path to labeled CSV file
    """
    import pandas as pd
    
    df = pd.read_csv(csv_file)
    
    # Group by label
    labels = df['label'].unique()
    
    print(f"\n{'='*80}")
    print(f"Labeled Data Analysis: {csv_file}")
    print(f"{'='*80}\n")
    
    for label in labels:
        subset = df[df['label'] == label]
        samples = subset['amplitude'].values
        indices = subset['sample_index'].values
        
        print(f"Label: {label}")
        print(f"  Count: {len(subset)} samples")
        print(f"  Sample range: {indices[0]} to {indices[-1]}")
        print(f"  Duration: {(indices[-1] - indices[0]) / 48000 * 1000:.3f}ms")
        print(f"  Amplitude min/max: {samples.min():.6f} / {samples.max():.6f}")
        print(f"  Amplitude mean: {samples.mean():.6f}")
        print()

def plot_platform_comparison(
    platforms_data,
    fs,
    freq_min=100,
    freq_max=10000,
    n_components=10,
):
    """
    Generate comparison plots across all platforms.
    
    Args:
        platforms_data: List of dicts from process_platform, each containing:
                       {'platform_name', 'shots', 'spectra', 'freqs', 'pca_result', ...}
        fs: Sample rate (Hz)
        freq_min: Minimum frequency for spectral analysis (Hz)
        freq_max: Maximum frequency for spectral analysis (Hz)
        n_components: Number of pooled PCA components to compute
    """
    if not platforms_data:
        print("No platform data to plot")
        return
    
    num_platforms = len(platforms_data)

    # Align spectra on the same frequency grid, then fit one PCA basis over all
    # platforms. This prevents each platform from contributing its own PC axes.
    common_freqs = np.asarray(platforms_data[0]['freqs'])
    common_mask = (common_freqs >= freq_min) & (common_freqs <= freq_max)
    common_freqs = common_freqs[common_mask]

    pooled_spectra = []
    pooled_platform_labels = []
    for platform_index, platform in enumerate(platforms_data):
        platform_freqs = np.asarray(platform['freqs'])
        platform_spectra = np.asarray(platform['spectra'])

        if not np.array_equal(platform_freqs, common_freqs):
            mask = (platform_freqs >= freq_min) & (platform_freqs <= freq_max)
            if not np.array_equal(platform_freqs[mask], common_freqs):
                raise ValueError(
                    f"Platform {platform['platform_name']} uses incompatible frequency bins"
                )
            platform_spectra = platform_spectra[:, mask]
        else:
            platform_spectra = platform_spectra[:, common_mask]

        pooled_spectra.append(platform_spectra)
        pooled_platform_labels.extend(
            [platform_index] * len(platform_spectra)
        )

    pooled_spectra = np.vstack(pooled_spectra)
    pooled_platform_labels = np.asarray(pooled_platform_labels)

    pooled_scaler = StandardScaler()
    pooled_spectra_scaled = pooled_scaler.fit_transform(pooled_spectra)
    pooled_n_components = min(
        int(n_components),
        pooled_spectra_scaled.shape[0],
        pooled_spectra_scaled.shape[1],
        3,
    )
    pooled_n_components = max(1, pooled_n_components)
    pooled_pca = PCA(n_components=pooled_n_components)
    pooled_scores = pooled_pca.fit_transform(pooled_spectra_scaled)
    shared_3d_rotation = None

    # Create separate 2D and 3D multi-platform comparison figures.
    colors = plt.cm.Set1(np.linspace(0, 1, num_platforms))
    fig_2d, ax_2d = plt.subplots(figsize=(10, 7))
    fig_2d.suptitle(
        'Multi-Platform PCA Comparison (Shared Eigenbasis)',
        fontsize=16,
        fontweight='bold',
    )

    if pooled_n_components >= 2:
        for i, platform in enumerate(platforms_data):
            mask = pooled_platform_labels == i
            ax_2d.scatter(
                pooled_scores[mask, 0],
                pooled_scores[mask, 1],
                label=platform['platform_name'],
                color=colors[i],
                alpha=0.7,
                s=50,
                edgecolors='black',
                linewidth=0.35,
            )

        ax_2d.set_xlabel(
            f'PC1 ({pooled_pca.explained_variance_ratio_[0]:.2%})'
        )
        ax_2d.set_ylabel(
            f'PC2 ({pooled_pca.explained_variance_ratio_[1]:.2%})'
        )
        ax_2d.set_title('Shared 2D PCA Scores')
        ax_2d.legend()
        ax_2d.grid(True, alpha=0.3)
        fig_2d.tight_layout()
    else:
        fig_2d.delaxes(ax_2d)

    if pooled_n_components >= 3:
        fig_3d = plt.figure(figsize=(12, 8))
        ax_3d = fig_3d.add_subplot(111, projection='3d')

        for i, platform in enumerate(platforms_data):
            mask = pooled_platform_labels == i
            ax_3d.scatter(
                pooled_scores[mask, 0],
                pooled_scores[mask, 1],
                pooled_scores[mask, 2],
                label=platform['platform_name'],
                color=colors[i],
                alpha=0.7,
                s=50,
                edgecolors='black',
                linewidth=0.35,
            )

        platform_centroids_3d = np.asarray([
            np.mean(
                pooled_scores[pooled_platform_labels == i, :3],
                axis=0,
            )
            for i in range(num_platforms)
        ])
        ax_3d.scatter(
            platform_centroids_3d[:, 0],
            platform_centroids_3d[:, 1],
            platform_centroids_3d[:, 2],
            c=colors,
            marker='o',
            s=220,
            edgecolors='black',
            linewidth=1.5,
            depthshade=False,
            label='Platform Centroids',
        )

        for i, platform in enumerate(platforms_data):
            centroid = platform_centroids_3d[i]
            ax_3d.plot(
                [0, centroid[0]],
                [0, centroid[1]],
                [0, centroid[2]],
                color=colors[i],
                linewidth=1.5,
                linestyle=':',
                alpha=0.8,
            )

        ax_3d.set_xlabel(
            f'PC1 ({pooled_pca.explained_variance_ratio_[0]:.2%})'
        )
        ax_3d.set_ylabel(
            f'PC2 ({pooled_pca.explained_variance_ratio_[1]:.2%})'
        )
        ax_3d.set_zlabel(
            f'PC3 ({pooled_pca.explained_variance_ratio_[2]:.2%})'
        )
        ax_3d.set_title('Shared 3D PCA Scores')
        ax_3d.legend()
        fig_3d.tight_layout()
        ax_3d.view_init(elev=25, azim=30)

        def rotate_shared_pca(frame):
            ax_3d.view_init(
                elev=25,
                azim=30 + (frame * 0.25),
            )
            return ()

        fig_3d._rotation_animation = FuncAnimation(
            fig_3d,
            rotate_shared_pca,
            frames=1440,
            interval=80,
            blit=False,
            repeat=True,
        )
        shared_3d_rotation = fig_3d._rotation_animation

    if pooled_n_components >= 2:
        plt.show()

    # Create figure with supporting platform comparisons.
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Multi-Platform Comparison', fontsize=16, fontweight='bold')
    
    # Plot 1: Mean Spectra Overlay
    ax = axes[0, 0]
    for i, platform in enumerate(platforms_data):
        if 'spectra' in platform and len(platform['spectra']) > 0:
            freqs = platform['freqs']
            mean_spectrum = np.mean(platform['spectra'], axis=0)
            ax.plot(freqs, mean_spectrum, label=platform['platform_name'], 
                   color=colors[i], linewidth=2)
    
    ax.set_xlabel('Frequency (Hz)', fontsize=11)
    ax.set_ylabel('Magnitude (dB)', fontsize=11)
    ax.set_title('Mean Frequency Spectra', fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim([freq_min, freq_max])
    
    # Plot 2: Pooled PCA explained variance
    ax = axes[0, 1]
    component_numbers = np.arange(1, len(pooled_pca.explained_variance_ratio_) + 1)
    cumulative_variance = np.cumsum(pooled_pca.explained_variance_ratio_)
    ax.plot(
        component_numbers,
        cumulative_variance,
        marker='o',
        linewidth=2.5,
        markersize=8,
        color='steelblue',
    )
    ax.fill_between(component_numbers, cumulative_variance, alpha=0.3, color='steelblue')
    ax.set_xlabel('Number of Components', fontsize=11)
    ax.set_ylabel('Cumulative Variance Explained', fontsize=11)
    ax.set_title('Shared PCA Cumulative Variance', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(component_numbers)
    ax.set_ylim([0, 1.05])
    
    # Plot 3: Shot Count Comparison
    ax = axes[1, 0]
    platform_names = [p['platform_name'] for p in platforms_data]
    shot_counts = [len(p['shots']) for p in platforms_data]
    bars = ax.bar(platform_names, shot_counts, color=colors)
    ax.set_ylabel('Number of Shots', fontsize=11)
    ax.set_title('Shot Count per Platform', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add counts on bars
    for bar, count in zip(bars, shot_counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(count)}', ha='center', va='bottom', fontsize=10)
    
    # Plot 4: Shared PCA platform separation summary
    ax = axes[1, 1]
    platform_centroids = []
    for i, platform in enumerate(platforms_data):
        mask = pooled_platform_labels == i
        platform_centroids.append(np.mean(pooled_scores[mask, :3], axis=0))

    platform_centroids = np.asarray(platform_centroids)
    ax.scatter(
        platform_centroids[:, 0],
        platform_centroids[:, 1],
        s=180,
        c=colors,
        edgecolors='black',
        linewidth=0.8,
    )
    for i, platform in enumerate(platforms_data):
        ax.annotate(
            platform['platform_name'],
            (platform_centroids[i, 0], platform_centroids[i, 1]),
            xytext=(5, 5),
            textcoords='offset points',
            fontsize=10,
        )
    ax.set_xlabel(
        f'PC1 ({pooled_pca.explained_variance_ratio_[0]:.2%})'
    )
    ax.set_ylabel(
        f'PC2 ({pooled_pca.explained_variance_ratio_[1]:.2%})'
    )
    ax.set_title('Platform Centroids in Shared 2D PCA Space')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print summary statistics
    print(f"\n{'='*80}")
    print("MULTI-PLATFORM COMPARISON SUMMARY")
    print(f"{'='*80}")
    for platform in platforms_data:
        print(f"\n{platform['platform_name']}:")
        print(f"  Shots extracted: {len(platform['shots'])}")
        if 'pca_result' in platform:
            print(f"  PCA variance (PC1): {platform['pca_result'].explained_variance_ratio_[0]:.4f}")
    print("\nShared pooled PCA:")
    print(
        "  Explained variance: "
        f"{pooled_pca.explained_variance_ratio_.tolist()}"
    )
    print(
        "  Cumulative variance: "
        f"{np.cumsum(pooled_pca.explained_variance_ratio_).tolist()}"
    )
    print(f"{'='*80}\n")
    
    return {
        'pooled_pca': pooled_pca,
        'pooled_scaler': pooled_scaler,
        'pooled_scores': pooled_scores,
        'pooled_platform_labels': pooled_platform_labels,
        'pooled_freqs': common_freqs,
        'shared_3d_rotation': shared_3d_rotation,
    }

def test_random_shot_platform_likelihood(
    platforms_data,
    n_test_shots=20,
    random_seed=42,
):
    """
    Randomly hold out shots, fit a pooled PCA/logistic classifier on the
    remaining shots, and report platform likelihoods using RMSE loss.

    Each test probability is the classifier's estimated likelihood that the
    shot belongs to a platform. RMSE is computed from the difference between
    those probabilities and the one-hot encoded true platform label.
    """
    if len(platforms_data) < 2:
        print("\nRandom-shot platform test requires at least two platforms.")
        return None

    if not isinstance(n_test_shots, (int, np.integer)) or isinstance(n_test_shots, bool):
        raise ValueError("n_test_shots must be a positive integer")
    if n_test_shots < 1:
        raise ValueError("n_test_shots must be a positive integer")

    rng = np.random.default_rng(random_seed)
    platform_names = [platform['platform_name'] for platform in platforms_data]
    num_platforms = len(platforms_data)

    spectra_by_platform = []
    frequencies_by_platform = []
    for platform in platforms_data:
        if 'spectra' not in platform or 'freqs' not in platform:
            raise ValueError(
                f"Platform {platform['platform_name']} has no spectra or frequency data"
            )

        spectra_by_platform.append(np.asarray(platform['spectra']))
        frequencies_by_platform.append(np.asarray(platform['freqs']))

    common_freqs = np.asarray(frequencies_by_platform[0])
    common_indices = []
    for freqs in frequencies_by_platform:
        indices = np.searchsorted(freqs, common_freqs)
        indices = np.clip(indices, 0, len(freqs) - 1)
        exact = np.isclose(freqs[indices], common_freqs)
        if not np.all(exact):
            raise ValueError("Platform frequency grids do not match")
        common_indices.append(indices)

    test_indices_by_platform = []
    train_indices_by_platform = []
    base_test_count, extra_test_count = divmod(int(n_test_shots), num_platforms)

    for i, spectra in enumerate(spectra_by_platform):
        platform_test_count = base_test_count + (1 if i < extra_test_count else 0)
        if platform_test_count >= len(spectra):
            raise ValueError(
                f"n_test_shots={n_test_shots} leaves too few training samples "
                f"from {platform_names[i]}"
            )
        if platform_test_count == 0:
            selected = np.array([], dtype=int)
        else:
            selected = rng.choice(
                len(spectra),
                size=platform_test_count,
                replace=False,
            )
        test_indices_by_platform.append(selected)
        train_indices_by_platform.append(
            np.setdiff1d(np.arange(len(spectra)), selected)
        )

    train_spectra = []
    train_labels = []
    test_spectra = []
    test_labels = []

    for i, spectra in enumerate(spectra_by_platform):
        spectra_common = spectra[:, common_indices[i]]
        train_indices = train_indices_by_platform[i]
        test_indices = test_indices_by_platform[i]

        if len(train_indices) > 0:
            train_spectra.append(spectra_common[train_indices])
            train_labels.extend([i] * len(train_indices))
        if len(test_indices) > 0:
            test_spectra.append(spectra_common[test_indices])
            test_labels.extend([i] * len(test_indices))

    X_train = np.vstack(train_spectra)
    y_train = np.asarray(train_labels)
    X_test = np.vstack(test_spectra)
    y_test = np.asarray(test_labels)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    max_components = min(
        int(platforms_data[0].get('n_components', 10)),
        X_train_scaled.shape[0],
        X_train_scaled.shape[1],
    )
    max_components = max(1, max_components)

    pca = PCA(n_components=max_components)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    classifier = LogisticRegression(
        solver='lbfgs',
        max_iter=1000,
        random_state=random_seed,
    )
    classifier.fit(X_train_pca, y_train)
    predicted_labels = classifier.predict(X_test_pca)
    probabilities = classifier.predict_proba(X_test_pca)

    class_ids = np.asarray(classifier.classes_, dtype=int)
    ordered_probabilities = np.zeros((len(X_test), num_platforms))
    for column, class_id in enumerate(class_ids):
        ordered_probabilities[:, class_id] = probabilities[:, column]

    one_hot_true = np.zeros((len(y_test), num_platforms))
    one_hot_true[np.arange(len(y_test)), y_test] = 1.0
    rmse = float(np.sqrt(np.mean((ordered_probabilities - one_hot_true) ** 2)))
    accuracy = float(np.mean(predicted_labels == y_test))

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f'Random Shot Platform Test ({len(y_test)} held-out shots)',
        fontsize=16,
        fontweight='bold',
    )

    platform_accuracy = []
    platform_rmse = []
    confusion = np.zeros((num_platforms, num_platforms), dtype=int)

    for i in range(num_platforms):
        mask = y_test == i
        platform_accuracy.append(
            float(np.mean(predicted_labels[mask] == y_test[mask]))
            if np.any(mask)
            else np.nan
        )
        platform_rmse.append(
            float(np.sqrt(np.mean((ordered_probabilities[mask] - one_hot_true[mask]) ** 2)))
            if np.any(mask)
            else np.nan
        )
        for true_label, predicted_label in zip(y_test[mask], predicted_labels[mask]):
            confusion[true_label, predicted_label] += 1

    ax = axes[0, 0]
    metric_names = platform_names + ['Overall']
    metric_values = platform_accuracy + [accuracy]
    colors = plt.cm.Set1(np.linspace(0, 1, len(metric_names)))
    bars = ax.bar(metric_names, metric_values, color=colors)
    ax.set_ylabel('Accuracy')
    ax.set_title('Correct Platform Classification')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3, axis='y')
    for bar, value in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f'{value:.1%}',
            ha='center',
            va='bottom',
        )

    ax = axes[0, 1]
    rmse_values = platform_rmse + [rmse]
    bars = ax.bar(metric_names, rmse_values, color=colors)
    ax.set_ylabel('RMSE')
    ax.set_title('One-Hot Probability RMSE Loss')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, value in zip(bars, rmse_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f'{value:.4f}',
            ha='center',
            va='bottom',
        )

    ax = axes[1, 0]
    image = ax.imshow(ordered_probabilities, aspect='auto', cmap='Blues',
                      vmin=0.0, vmax=1.0)
    ax.set_xlabel('Platform')
    ax.set_ylabel('Random Test Shot')
    ax.set_title('Estimated Platform Likelihood')
    ax.set_xticks(range(num_platforms), platform_names)
    ax.set_yticks(range(len(y_test)))
    for shot_index, true_label in enumerate(y_test):
        ax.scatter(
            true_label,
            shot_index,
            marker='x',
            s=35,
            color='red',
            linewidths=1.5,
        )
    plt.colorbar(image, ax=ax, label='Probability')

    ax = axes[1, 1]
    image = ax.imshow(confusion, cmap='Blues')
    ax.set_xlabel('Predicted Platform')
    ax.set_ylabel('True Platform')
    ax.set_title('Confusion Matrix')
    ax.set_xticks(range(num_platforms), platform_names)
    ax.set_yticks(range(num_platforms), platform_names)
    for true_label in range(num_platforms):
        for predicted_label in range(num_platforms):
            ax.text(
                predicted_label,
                true_label,
                str(confusion[true_label, predicted_label]),
                ha='center',
                va='center',
                color='white' if confusion[true_label, predicted_label] > confusion.max() / 2 else 'black',
            )
    plt.colorbar(image, ax=ax, label='Shot Count')

    plt.tight_layout()
    plt.show()

    print(f"\n{'='*80}")
    print("RANDOM-SHOT PLATFORM CLASSIFICATION TEST")
    print(f"{'='*80}")
    print(f"Test shots: {len(y_test)}")
    print(f"Overall accuracy: {accuracy:.2%}")
    print(f"Overall one-hot RMSE loss: {rmse:.6f}")
    for i, name in enumerate(platform_names):
        print(f"{name}: accuracy={platform_accuracy[i]:.2%}, RMSE={platform_rmse[i]:.6f}")

    print("\nTest-shot likelihoods:")
    for test_index, true_label in enumerate(y_test):
        predicted_label = predicted_labels[test_index]
        likelihood_text = ", ".join(
            f"{platform_names[class_index]}={ordered_probabilities[test_index, class_index]:.2%}"
            for class_index in range(num_platforms)
        )
        print(
            f"  Shot {test_index + 1}: true={platform_names[true_label]}, "
            f"predicted={platform_names[predicted_label]} ({likelihood_text})"
        )
    print(f"{'='*80}\n")

    return {
        'true_labels': y_test,
        'predicted_labels': predicted_labels,
        'probabilities': ordered_probabilities,
        'platform_names': platform_names,
        'accuracy': accuracy,
        'rmse': rmse,
        'platform_accuracy': platform_accuracy,
        'platform_rmse': platform_rmse,
        'confusion': confusion,
    }

def optimize_pca_classifier(
    platforms_data,
    freq_min=0.0,
    freq_max=24000.0,
    freq_bin_size=500.0,
    n_components_values=(2, 3, 5, 7, 10),
    n_test_shots=20,
    n_splits=5,
    random_seed=42,
):
    """
    Grid-search n_components, freq_min, and freq_max for the pooled
    PCA/logistic-regression platform classifier.

    freq_min and freq_max are the analysis bounds from the global config.
    They are always included among the frequency candidates.
    freq_bin_size controls the spacing of frequency endpoints.

    Each split holds out the same class-balanced number of shots and fits the
    scaler, PCA transform, and logistic classifier only on training shots.
    """
    print("[+] Beginning PCA Hyperparameter optimization. . .")

    if len(platforms_data) < 2:
        print("\nPCA classifier optimization requires at least two platforms.")
        return None

    if not isinstance(n_splits, (int, np.integer)) or isinstance(n_splits, bool) or n_splits < 1:
        raise ValueError("n_splits must be a positive integer")
    if not isinstance(n_test_shots, (int, np.integer)) or isinstance(n_test_shots, bool) or n_test_shots < 1:
        raise ValueError("n_test_shots must be a positive integer")

    freq_min = float(freq_min)
    freq_max = float(freq_max)
    freq_bin_size = float(freq_bin_size)
    if not np.isfinite(freq_min) or not np.isfinite(freq_max):
        raise ValueError("Global frequency bounds must be finite")
    if freq_min >= freq_max:
        raise ValueError("Global freq_min must be less than freq_max")
    if not np.isfinite(freq_bin_size) or freq_bin_size <= 0:
        raise ValueError("freq_bin_size must be a positive finite number")

    n_components_values = sorted({
        int(value) for value in n_components_values
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0
    })
    candidate_grid = np.arange(
        freq_min,
        freq_max + (freq_bin_size * 0.5),
        freq_bin_size,
        dtype=float,
    )
    candidate_grid = np.unique(
        np.append(candidate_grid, freq_max)
    )
    freq_min_values = sorted(
        float(value)
        for value in candidate_grid
        if freq_min <= value < freq_max
    )
    freq_max_values = sorted(
        float(value)
        for value in candidate_grid
        if freq_min < value <= freq_max
    )

    if not n_components_values:
        raise ValueError("n_components_values must contain positive integers")
    if not freq_min_values or not freq_max_values:
        raise ValueError("Frequency ranges require non-empty candidate lists")

    platform_names = [platform['platform_name'] for platform in platforms_data]
    num_platforms = len(platforms_data)

    spectra_by_platform = []
    frequencies_by_platform = []
    for platform in platforms_data:
        if 'spectra' not in platform or 'freqs' not in platform:
            raise ValueError(
                f"Platform {platform['platform_name']} has no spectra or frequency data"
            )
        spectra_by_platform.append(np.asarray(platform['spectra']))
        frequencies_by_platform.append(np.asarray(platform['freqs']))

    common_freqs = frequencies_by_platform[0]
    for freqs in frequencies_by_platform[1:]:
        if not np.array_equal(freqs, common_freqs):
            raise ValueError("Platform frequency grids do not match")

    base_test_count, extra_test_count = divmod(int(n_test_shots), num_platforms)
    for i, spectra in enumerate(spectra_by_platform):
        platform_test_count = base_test_count + (1 if i < extra_test_count else 0)
        if platform_test_count < 1:
            raise ValueError(
                "n_test_shots is too small to hold out a shot from every platform"
            )
        if platform_test_count >= len(spectra):
            raise ValueError(
                f"n_test_shots={n_test_shots} leaves too few training samples "
                f"from {platform_names[i]}"
            )

    rng = np.random.default_rng(random_seed)
    split_indices = []
    for _ in range(int(n_splits)):
        train_indices_by_platform = []
        test_indices_by_platform = []
        for i, spectra in enumerate(spectra_by_platform):
            platform_test_count = base_test_count + (1 if i < extra_test_count else 0)
            test_indices = rng.choice(
                len(spectra),
                size=platform_test_count,
                replace=False,
            )
            train_indices = np.setdiff1d(np.arange(len(spectra)), test_indices)
            train_indices_by_platform.append(train_indices)
            test_indices_by_platform.append(test_indices)
        split_indices.append((train_indices_by_platform, test_indices_by_platform))

    def average_spectra_by_frequency_bin(spectra_band, band_freqs, bin_size):
        edges = [float(candidate_freq_min)]
        edge = float(candidate_freq_min)
        while edge + bin_size < candidate_freq_max:
            edge += bin_size
            edges.append(edge)
        if edges[-1] < candidate_freq_max:
            edges.append(float(candidate_freq_max))

        binned_spectra = []
        for bin_index in range(len(edges) - 1):
            bin_low = edges[bin_index]
            bin_high = edges[bin_index + 1]
            if bin_index == len(edges) - 2:
                bin_mask = (
                    (band_freqs >= bin_low)
                    & (band_freqs <= bin_high)
                )
            else:
                bin_mask = (
                    (band_freqs >= bin_low)
                    & (band_freqs < bin_high)
                )
            if np.any(bin_mask):
                binned_spectra.append(
                    np.mean(spectra_band[:, bin_mask], axis=1)
                )

        if not binned_spectra:
            raise ValueError(
                "The frequency band contains no valid FFT frequency bins"
            )
        return np.column_stack(binned_spectra)

    results = []
    for candidate_freq_min in freq_min_values:
        for candidate_freq_max in freq_max_values:
            if candidate_freq_min >= candidate_freq_max:
                continue

            band_mask = (
                (common_freqs >= candidate_freq_min)
                & (common_freqs <= candidate_freq_max)
            )
            if np.count_nonzero(band_mask) < 2:
                continue

            for requested_components in n_components_values:
                split_accuracy = []
                split_rmse = []
                valid_split = True

                for train_indices_by_platform, test_indices_by_platform in split_indices:
                    train_spectra = []
                    train_labels = []
                    test_spectra = []
                    test_labels = []

                    for i, spectra in enumerate(spectra_by_platform):
                        spectra_band = spectra[:, band_mask]
                        band_freqs = common_freqs[band_mask]
                        spectra_binned = average_spectra_by_frequency_bin(
                            spectra_band,
                            band_freqs,
                            freq_bin_size,
                        )
                        train_indices = train_indices_by_platform[i]
                        test_indices = test_indices_by_platform[i]

                        if len(train_indices) == 0:
                            valid_split = False
                            break
                        train_spectra.append(spectra_binned[train_indices])
                        train_labels.extend([i] * len(train_indices))
                        test_spectra.append(spectra_binned[test_indices])
                        test_labels.extend([i] * len(test_indices))

                    if not valid_split:
                        break

                    X_train = np.vstack(train_spectra)
                    y_train = np.asarray(train_labels)
                    X_test = np.vstack(test_spectra)
                    y_test = np.asarray(test_labels)

                    available_components = min(
                        requested_components,
                        X_train.shape[0],
                        X_train.shape[1],
                    )
                    if available_components < 1:
                        valid_split = False
                        break

                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)

                    pca = PCA(n_components=available_components)
                    X_train_pca = pca.fit_transform(X_train_scaled)
                    X_test_pca = pca.transform(X_test_scaled)

                    classifier = LogisticRegression(
                        solver='lbfgs',
                        max_iter=1000,
                        random_state=random_seed,
                    )
                    classifier.fit(X_train_pca, y_train)

                    predicted_labels = classifier.predict(X_test_pca)
                    probabilities = classifier.predict_proba(X_test_pca)
                    class_ids = np.asarray(classifier.classes_, dtype=int)
                    ordered_probabilities = np.zeros((len(X_test), num_platforms))
                    for column, class_id in enumerate(class_ids):
                        ordered_probabilities[:, class_id] = probabilities[:, column]

                    one_hot_true = np.zeros((len(y_test), num_platforms))
                    one_hot_true[np.arange(len(y_test)), y_test] = 1.0

                    split_accuracy.append(
                        float(np.mean(predicted_labels == y_test))
                    )
                    split_rmse.append(
                        float(np.sqrt(np.mean(
                            (ordered_probabilities - one_hot_true) ** 2
                        )))
                    )

                if not valid_split or not split_accuracy:
                    continue

                results.append({
                    'n_components': requested_components,
                    'effective_n_components': available_components,
                    'freq_min': candidate_freq_min,
                    'freq_max': candidate_freq_max,
                    'accuracy_mean': float(np.mean(split_accuracy)),
                    'accuracy_std': float(np.std(split_accuracy)),
                    'rmse_mean': float(np.mean(split_rmse)),
                    'rmse_std': float(np.std(split_rmse)),
                    'n_splits': len(split_accuracy),
                })

    if not results:
        raise ValueError(
            "No valid hyperparameter combinations were found. "
            "Check the frequency candidates and PCA component limits."
        )

    results.sort(
        key=lambda result: (
            -result['accuracy_mean'],
            result['rmse_mean'],
            abs(result['freq_max'] - result['freq_min']),
            result['n_components'],
        )
    )

    print(f"\n{'='*80}")
    print("PCA CLASSIFIER HYPERPARAMETER OPTIMIZATION")
    print(f"{'='*80}")
    print(f"Platforms: {', '.join(platform_names)}")
    print(f"Global frequency bounds: {freq_min:.0f}-{freq_max:.0f} Hz")
    print(f"Frequency bin size: {freq_bin_size:.0f} Hz")
    print(f"Cross-validation splits: {n_splits}")
    print(f"Held-out shots per split: {n_test_shots} total")

    for rank, result in enumerate(results[:10], start=1):
        print(
            f"{rank}. components={result['n_components']}, "
            f"freq={result['freq_min']:.0f}-{result['freq_max']:.0f} Hz, "
            f"accuracy={result['accuracy_mean']:.2%} "
            f"+/- {result['accuracy_std']:.2%}, "
            f"RMSE={result['rmse_mean']:.6f} "
            f"+/- {result['rmse_std']:.6f}"
        )
    print(f"{'='*80}\n")

    # Accuracy and RMSE heatmaps, aggregated over PCA component candidates.
    freq_pairs = sorted({
        (result['freq_min'], result['freq_max'])
        for result in results
    })
    unique_freq_mins = sorted({pair[0] for pair in freq_pairs})
    unique_freq_maxs = sorted({pair[1] for pair in freq_pairs})
    accuracy_points = []
    rmse_points = []
    point_freq_mins = []
    point_freq_maxs = []

    for freq_min_value, freq_max_value in freq_pairs:
        matching = [
            result for result in results
            if result['freq_min'] == freq_min_value
            and result['freq_max'] == freq_max_value
        ]
        if matching:
            point_freq_mins.append(freq_min_value)
            point_freq_maxs.append(freq_max_value)
            accuracy_points.append(
                max(result['accuracy_mean'] for result in matching)
            )
            rmse_points.append(
                min(result['rmse_mean'] for result in matching)
            )

    point_freq_mins = np.asarray(point_freq_mins)
    point_freq_maxs = np.asarray(point_freq_maxs)
    accuracy_points = np.asarray(accuracy_points)
    rmse_points = np.asarray(rmse_points)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        'PCA/Logistic-Regression Hyperparameter Optimization',
        fontsize=16,
        fontweight='bold',
    )

    ax = axes[0, 0]
    if len(accuracy_points) >= 3:
        contour = ax.tricontourf(
            point_freq_maxs,
            point_freq_mins,
            accuracy_points,
            levels=20,
            cmap='Blues',
            vmin=0.0,
            vmax=1.0,
        )
    else:
        contour = ax.scatter(
            point_freq_maxs,
            point_freq_mins,
            c=accuracy_points,
            cmap='Blues',
            s=80,
            vmin=0.0,
            vmax=1.0,
        )
    ax.set_xlim([freq_min, freq_max])
    ax.set_ylim([freq_min, freq_max])
    ax.set_xlabel('Maximum Frequency (Hz)')
    ax.set_ylabel('Minimum Frequency (Hz)')
    ax.set_title('Best Accuracy by Frequency Band')
    ax.grid(True, alpha=0.25)
    plt.colorbar(contour, ax=ax, label='Accuracy')

    ax = axes[0, 1]
    if len(rmse_points) >= 3:
        contour = ax.tricontourf(
            point_freq_maxs,
            point_freq_mins,
            rmse_points,
            levels=20,
            cmap='Reds_r',
        )
    else:
        contour = ax.scatter(
            point_freq_maxs,
            point_freq_mins,
            c=rmse_points,
            cmap='Reds_r',
            s=80,
        )
    ax.set_xlim([freq_min, freq_max])
    ax.set_ylim([freq_min, freq_max])
    ax.set_xlabel('Maximum Frequency (Hz)')
    ax.set_ylabel('Minimum Frequency (Hz)')
    ax.set_title('Lowest RMSE by Frequency Band')
    ax.grid(True, alpha=0.25)
    plt.colorbar(contour, ax=ax, label='RMSE')

    ax = axes[1, 0]
    accuracy_by_components = []
    for components in n_components_values:
        matching = [
            result['accuracy_mean'] for result in results
            if result['n_components'] == components
        ]
        if matching:
            accuracy_by_components.append((components, float(np.mean(matching))))
    if accuracy_by_components:
        ax.plot(
            [item[0] for item in accuracy_by_components],
            [item[1] for item in accuracy_by_components],
            marker='o',
            linewidth=2,
            color='steelblue',
        )
    ax.set_xlabel('PCA Components')
    ax.set_ylabel('Mean Accuracy')
    ax.set_title('Accuracy versus PCA Components')
    ax.set_xticks(n_components_values)
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    rmse_by_components = []
    for components in n_components_values:
        matching = [
            result['rmse_mean'] for result in results
            if result['n_components'] == components
        ]
        if matching:
            rmse_by_components.append((components, float(np.mean(matching))))
    if rmse_by_components:
        ax.plot(
            [item[0] for item in rmse_by_components],
            [item[1] for item in rmse_by_components],
            marker='o',
            linewidth=2,
            color='firebrick',
        )
    ax.set_xlabel('PCA Components')
    ax.set_ylabel('Mean RMSE')
    ax.set_title('RMSE versus PCA Components')
    ax.set_xticks(n_components_values)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return {
        'best': results[0],
        'results': results,
    }

def show_peaks_on_waveform(wav_file, fs, audio_norm, peaks, peak_props):
    """
    Display waveform with detected peaks marked for easy manual labeling.
    """
    fig, ax = plt.subplots(figsize=(16, 6))
    
    time_axis = np.arange(len(audio_norm)) / fs * 1000
    ax.plot(time_axis, audio_norm, linewidth=0.5, color='blue', label='Signal')
    
    # Mark peaks
    for i, (peak_idx, height) in enumerate(zip(peaks, peak_props['peak_heights'])):
        time_ms = peak_idx / fs * 1000
        ax.plot(time_ms, height, 'ro', markersize=8)
        ax.text(time_ms, height + 0.05, f'P{i}', fontsize=9, ha='center')
    
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Amplitude')
    ax.set_title(f'Detected Peaks in {os.path.basename(wav_file)}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def trim_sonic_crack_from_shot(shot, fs, peak_height=None):
    """
    Post-process a single extracted shot to remove sonic crack if present.
    
    Strategy: Look for a high-amplitude precursor peak followed by a deep dip
    and the main impulse rise, then trim off everything before that rise.
    
    Args:
        shot: Single shot waveform (1D array)
        fs: Sample rate (Hz)
        peak_height: Peak height of this shot. If None, uses max(abs(shot))
    
    Returns:
        trimmed_shot: Shot with sonic crack removed
    """
    main_start = _find_sonic_crack_start(
        shot,
        fs,
        peak_height=peak_height,
        search_ms=1.0,
    )
    if main_start is not None:
        return shot[main_start:]

    return shot

if __name__ == "__main__":

    # Global config
    config = {
        'fs': 48000,
        'freq_min': 1500,
        'freq_max': 19000,
        'zero_pad_length': 8192,
        'n_components': 10,
        'n_test_shots': 20,
        'random_seed': 42,
        'n_components_values': np.arange(1, 15),
        'freq_bin_size': 666.667,
        'n_splits': 3,
    }
    
    # Configuration for each platform
    platforms = [
        {
            'name': 'Sig P365',
            'folder': r"C:\Users\Asmod\School\UNH ECE 814\Final Project\Sig 365",
            'label': 'Sig P365 XL',
            'display_shots': False,
            'exclude_keyword': 'Noise',
            'extraction_params': {
                'pre_trigger_ms': 0.1,
                'pre_trigger_no_crack_ms': 0.5,
                'extract_dur_ms': 1.6,
                'lockout_ms': 100.0,
                'peak_ratio': 0.75,
                'sonic_crack_max_duration_ms': 0.17,
                'sonic_crack_cutoff_ms': 0.0,
            }
        },
        {
            'name': 'Canik',
            'folder': r"C:\Users\Asmod\School\UNH ECE 814\Final Project\Canik",
            'label': 'Canik Rival',
            'display_shots': False,
            'exclude_keyword': 'Noise',
            'extraction_params': {
                'pre_trigger_ms': 0.15, 
                'pre_trigger_no_crack_ms': 0.5,
                'extract_dur_ms': 1.5,
                'lockout_ms': 100.0,
                'peak_ratio': 0.75,
                'sonic_crack_max_duration_ms': 0.17,
                'sonic_crack_cutoff_ms': 0.0, 
            }
        },
        {
            'name': 'Beretta 92FS',
            'folder': r"C:\Users\Asmod\School\UNH ECE 814\Final Project\Beretta",
            'label': 'Beretta 92FS',
            'display_shots': False,
            'exclude_keyword': 'Noise',
            'extraction_params': {
                'pre_trigger_ms': 0.15, 
                'pre_trigger_no_crack_ms': 0.5,
                'extract_dur_ms': 1.5,
                'lockout_ms': 100.0,
                'peak_ratio': 0.75,
                'sonic_crack_max_duration_ms': 0.17,
                'sonic_crack_cutoff_ms': 0.0, 
            }
        },
    ]
    
    # Process each platform
    platforms_data = []

    for platform in platforms:
        print(f"\n{'='*80}")
        print(f"Processing: {platform['label']}")
        print(f"{'='*80}")
        
        platform_result = process_platform(
            platform_name=platform['label'],
            folder_path=platform['folder'],
            fs=config['fs'],
            extraction_params=platform['extraction_params'],
            zero_pad_length=config['zero_pad_length'],
            freq_min=config['freq_min'],
            freq_max=config['freq_max'],
            n_components=config['n_components'],
            display_shots=platform['display_shots'],
            exclude_keyword=platform.get('exclude_keyword', 'Noise')
        )
        
        if platform_result is not None:
            platforms_data.append(platform_result)
    
    # Generate comparison plots
    if len(platforms_data) > 1:

        optimize_pca_classifier(
            platforms_data,
            freq_min=config['freq_min'],
            freq_max=config['freq_max'],
            freq_bin_size=config['freq_bin_size'],
            n_components_values=config['n_components_values'],
            n_test_shots=config['n_test_shots'],
            n_splits=config['n_splits'],
            random_seed=config['random_seed'],
        )

        shared_comparison = plot_platform_comparison(
            platforms_data,
            fs=config['fs'],
            freq_min=config['freq_min'],
            freq_max=config['freq_max'],
            n_components=config['n_components'],
        )

        test_random_shot_platform_likelihood(
            platforms_data,
            n_test_shots=config['n_test_shots'],
            random_seed=config['random_seed'],
        )

    elif len(platforms_data) == 1:
        print("\nSingle platform - skipping comparison plots")
        print(f"Extracted {platforms_data[0]['num_shots']} shots")

