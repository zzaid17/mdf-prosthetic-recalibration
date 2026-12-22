"""Shared helpers for loading Delsys EMG exports and computing FFT / median frequency (MDF)."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def filter_emg(voltage, Fs, band=(20, 450), notch=60, order=4, notch_q=30):
    """Band-pass and notch filter an EMG signal (zero-phase, so no time shift).

    Band-pass keeps the usable surface-EMG band and removes motion artefact (< 20 Hz)
    and high-frequency noise. The notch removes mains interference at `notch` Hz.
    """
    sos = signal.butter(order, band, btype="bandpass", fs=Fs, output="sos")
    voltage = signal.sosfiltfilt(sos, voltage)
    b, a = signal.iirnotch(notch, notch_q, fs=Fs)
    return signal.filtfilt(b, a, voltage)


def load_delsys_csv(path):
    """Load a Delsys Trigno CSV export.

    Exports alternate "EMG n Time Series (s)" and "EMG n (mV)" columns per channel.
    Columns are renamed to ch_<n>_time / ch_<n>_voltage. Multi-sensor exports are padded
    with blank rows up to the longest stream, so non-numeric rows are dropped.
    """
    df = pd.read_csv(path, header=0, low_memory=False)
    n_channels = df.shape[1] // 2
    df.columns = [f"ch_{i}_{kind}" for i in range(1, n_channels + 1) for kind in ("time", "voltage")]
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    return df


def channel_count(df):
    return df.shape[1] // 2


def compute_fft(channel_time, channel_voltage):
    """Single-sided FFT amplitude spectrum of one channel.

    Inputs: time (s) and voltage (mV) series.
    Outputs: frequency (Hz) array, amplitude (mV) array.
    """
    time = channel_time.to_numpy()
    voltage = channel_voltage.to_numpy()

    dt = np.mean(np.diff(time))         # Mean time between samples (s)
    N = len(voltage)                    # Number of samples

    # Subtract mean to remove DC offset (spike at 0 Hz)
    # Not necessary with Filtered=True
    voltage = voltage - np.mean(voltage)

    fft_amplitude = np.fft.fft(voltage)
    fft_freq = np.fft.fftfreq(N, d=dt)

    # Keep positive frequencies; drop phase and normalise by N since the FFT is a sum over N samples
    freqs = fft_freq[fft_freq >= 0]
    amplitude = np.abs(fft_amplitude[fft_freq >= 0]) / N

    return freqs, amplitude


def compute_mdf(channel_time, channel_voltage, window_time=2, step_time=1, filtered=False):
    """Median frequency over time using a sliding window.

    Inputs: time (s) and voltage (mV) series, window length (s), step size (s),
    filtered (apply a 20-450 Hz band-pass and a 60 Hz notch before computing MDF).
    Outputs: window-midpoint times (s), MDF values (Hz).
    """
    time = channel_time.to_numpy()
    voltage = channel_voltage.to_numpy()

    # Subtract mean to remove DC offset (spike at 0 Hz)
    voltage = voltage - np.mean(voltage)

    dt = np.mean(np.diff(time))             # Mean time between samples (s)
    Fs = 1 / dt                             # Sampling frequency (Hz)

    if filtered:
        voltage = filter_emg(voltage, Fs)
    N = len(voltage)                        # Number of samples
    window_size = int(window_time * Fs)     # Samples per window
    step_size = int(step_time * Fs)         # Samples per step

    window_times = []
    mdf_values = []

    for start in range(0, N - window_size + 1, step_size):
        end = start + window_size
        segment_time = time[start:end]
        segment_voltage = voltage[start:end]

        fft_amplitude = np.fft.fft(segment_voltage)
        fft_freq = np.fft.fftfreq(window_size, d=dt)
        freqs = fft_freq[fft_freq >= 0]

        power = np.abs(fft_amplitude[fft_freq >= 0]) ** 2   # Power is the square of the amplitude
        cumulative_power = np.cumsum(power)
        total_power = np.sum(power)

        # MDF: first frequency where cumulative power reaches 50% of total power
        mdf = freqs[np.where(cumulative_power >= 0.5 * total_power)[0][0]]

        # Use the midpoint of the window as the time for each MDF value
        window_times.append(segment_time[len(segment_time) // 2])
        mdf_values.append(mdf)

    return np.array(window_times), np.array(mdf_values)


def plot_channels(df, kind, title, window_time=2, step_time=1, ncols=None, filtered=False):
    """Plot every channel in a grid.

    kind: "raw" (voltage vs time), "fft" (amplitude spectrum) or "mdf" (MDF over time).
    """
    n = channel_count(df)
    ncols = ncols or math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols if n > 1 else 6.4, 4 * nrows if n > 1 else 4.8),
                             squeeze=False)
    fig.suptitle(title)

    labels = {"raw": ("Time (s)", "Voltage (mV)"),
              "fft": ("Frequency (Hz)", "Amplitude (mV)"),
              "mdf": ("Time (s)", "MDF (Hz)")}

    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.set_visible(False)
            continue
        t, v = df[f"ch_{i + 1}_time"], df[f"ch_{i + 1}_voltage"]
        if kind == "raw":
            x, y = t, v
        elif kind == "fft":
            x, y = compute_fft(t, v)
        elif kind == "mdf":
            x, y = compute_mdf(t, v, window_time=window_time, step_time=step_time, filtered=filtered)
        else:
            raise ValueError(f"unknown kind: {kind}")
        ax.plot(x, y)
        if n > 1:
            ax.set_title(f"Channel {i + 1}")
        ax.set_xlabel(labels[kind][0])
        ax.set_ylabel(labels[kind][1])

    fig.tight_layout()
    return fig
