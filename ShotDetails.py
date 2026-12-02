import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from matplotlib.widgets import SpanSelector


def export_waveform_for_labeling(wav_file=None):
    """
    Read a WAV file, display interactive plot, select sample range, 
    and export to CSV for manual labeling.
    
    Click and drag on the plot to select a range. Close the plot window
    to proceed with export.
    
    Args:
        wav_file: Path to WAV file. If None, prompts user to select via input.
    """
    import csv
    
    if wav_file is None:
        wav_file = input("Enter path to WAV file: ").strip()
    
    if not os.path.exists(wav_file):
        print(f"Error: File not found: {wav_file}")
        return
    
    # Load the WAV file
    fs, audio_data = wavfile.read(wav_file)
    audio_norm = np.array(audio_data) / 32768.0
    
    total_samples = len(audio_norm)
    duration_ms = total_samples / fs * 1000
    time_axis = np.arange(total_samples) / fs * 1000  # in milliseconds
    
    print(f"\n{'='*60}")
    print(f"File: {os.path.basename(wav_file)}")
    print(f"Sample rate: {fs} Hz")
    print(f"Total samples: {total_samples}")
    print(f"Duration: {duration_ms:.1f} ms")
    print(f"{'='*60}\n")
    
    # Store selected range
    selected_range = {'start': None, 'end': None}
    
    def on_select(xmin, xmax):
        """Callback when user selects a range on the plot"""
        # Convert time (ms) back to samples
        start_sample = int(xmin * fs / 1000)
        end_sample = int(xmax * fs / 1000)
        selected_range['start'] = start_sample
        selected_range['end'] = end_sample
        
        ax.set_title(f'Selection: {start_sample} to {end_sample} ({end_sample - start_sample} samples)', 
                     fontsize=12, fontweight='bold', color='green')
        fig.canvas.draw()
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(time_axis, audio_norm, linewidth=0.5, color='blue')
    ax.set_xlabel('Time (ms)', fontsize=11)
    ax.set_ylabel('Amplitude', fontsize=11)
    ax.set_title('Click and drag to select a range | Close window when done', fontsize=12)
    ax.grid(True, alpha=0.3)
    
    # Add SpanSelector for interactive range selection
    span = SpanSelector(
        ax, on_select,
        direction='horizontal',
        props=dict(alpha=0.5, facecolor='red', edgecolor='red'),
        interactive=True
    )
    
    plt.tight_layout()
    plt.show()
    
    # Check if user made a selection
    if selected_range['start'] is None or selected_range['end'] is None:
        print("\nNo range selected. Exiting.")
        return
    
    start_sample = selected_range['start']
    end_sample = selected_range['end']
    
    print(f"\nSelected range: {start_sample} to {end_sample} ({end_sample - start_sample} samples)")
    print(f"Duration: {(end_sample - start_sample) / fs * 1000:.2f} ms")
    
    # Extract range
    sample_range = audio_norm[start_sample:end_sample]
    sample_indices = np.arange(start_sample, end_sample)
    
    print(f"Exporting {len(sample_range)} samples...")
    
    # Create output filename
    base_name = os.path.splitext(os.path.basename(wav_file))[0]
    csv_filename = f"{base_name}_labels_{start_sample}-{end_sample}.csv"
    
    # Write to CSV
    with open(csv_filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        # Write header
        writer.writerow(['sample_index', 'time_ms', 'amplitude', 'label'])
        
        # Write data rows with blank labels
        for idx, sample in zip(sample_indices, sample_range):
            time_ms = (idx / fs) * 1000
            writer.writerow([idx, f'{time_ms:.3f}', f'{sample:.6f}', ''])
    
    print(f"✓ Exported to: {csv_filename}")
    print(f"\nCSV columns:")
    print("  - sample_index: Sample number in original file")
    print("  - time_ms: Time in milliseconds from file start")
    print("  - amplitude: Normalized amplitude (-1.0 to 1.0)")
    print("  - label: [BLANK] Fill in with event labels")


def _is_sonic_crack(sig, peak_idx, fs, peak_height, all_peaks, peak_props, 
                    max_crack_duration_ms=0.2):
    """
    Detect if a peak contains a sonic crack by finding the characteristic dip
    between crack and main impulse.
    
    Analysis from 6 labeled shots (5 WITH crack, 1 WITHOUT):
    
    WITH CRACK: Minimum dips range from 0.069 to 0.296, ratios 0.78%-42%
    WITHOUT CRACK: Smooth rise from noise (0.013) to peak (0.741), 
                   minimum ~1.8% of peak (just noise floor)
    
    Strategy: Find minimum in pre-peak region. If it's significantly 
    higher than noise floor BUT much lower than peak, it's a dip → crack.
    
    Args:
        sig: Audio signal
        peak_idx: Index of the peak to test
        fs: Sample rate
        peak_height: Height of this peak
        all_peaks: Array of all detected peak indices
        peak_props: Properties of all peaks
        max_crack_duration_ms: Unused, kept for compatibility
    
    Returns:
        bool: True if peak contains a sonic crack
    """
    peak_pos = np.where(all_peaks == peak_idx)[0]
    if len(peak_pos) == 0:
        return False
    
    # Look back 30 samples from the detected peak
    # Covers entire crack pattern at 48kHz
    search_window = 30
    start_idx = max(0, peak_idx - search_window)
    
    if start_idx >= peak_idx:
        return False
    
    region = sig[start_idx:peak_idx + 1]
    abs_region = np.abs(region)
    
    if len(abs_region) < 5:
        return False
    
    # Find minimum in the region
    min_val = np.min(abs_region)
    min_idx = np.argmin(abs_region)
    min_distance_from_peak = len(abs_region) - 1 - min_idx
    
    # Distinguish dip from noise floor:
    # Dips are ALWAYS much lower than peak (0.78%-42%)
    # But ALWAYS higher than noise floor (~0.01-0.03)
    
    min_ratio = min_val / peak_height
    
    # WITHOUT CRACK: min_ratio ~ 0.018 (1.8%)
    # WITH CRACK: min_ratio ~ 0.078-0.418 (7.8%-41.8%)
    # 
    # Threshold: 0.04 (4%) catches the gap:
    # - Noise floor effects: ~1-2%
    # - Sonic crack dips: ~8-42%
    
    if (0.04 <= min_ratio <= 0.5 and              # Dip range (not noise, not peak)
        1 <= min_distance_from_peak <= 6 and      # Dip is 1-6 samples before peak
        min_idx > 1):                              # Not at the very start
        return True
    
    return False


if __name__ == "__main__":
    # Or with a specific file
    export_waveform_for_labeling(r"C:\Users\Asmod\School\UNH ECE 814\FInal Project\Sig 365\Trial 1\Sig365_25shots_45deg.wav")