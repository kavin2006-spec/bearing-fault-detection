"""
Signal Preprocessing
====================
Basic conditioning applied to raw vibration signals before any analysis.

Steps applied (in order):
  1. DC offset removal (subtract mean)
  2. Linear trend removal (detrending)
  3. Optional: amplitude normalisation

These are applied per-segment (window), not to the full raw signal,
to handle non-stationarity across the full recording.

Usage
-----
    from src.signal.preprocessing import preprocess_signal, preprocess_windows
    clean = preprocess_signal(raw_signal)
    clean_windows = preprocess_windows(windows_array)
"""

import numpy as np
from scipy.signal import detrend as scipy_detrend


def preprocess_signal(
    signal: np.ndarray,
    remove_dc: bool = True,
    detrend: bool = True,
    normalise: bool = False,
) -> np.ndarray:
    """
    Preprocess a single 1-D vibration signal.

    Parameters
    ----------
    signal : np.ndarray, shape (N,)
    remove_dc : bool
        Subtract signal mean (removes DC offset / gravity component).
    detrend : bool
        Remove linear trend (handles slow sensor drift).
    normalise : bool
        Divide by RMS after detrending (unit-RMS normalisation).
        Disabled by default — preserves amplitude information useful
        for severity analysis.

    Returns
    -------
    np.ndarray, shape (N,), float64
    """
    x = np.asarray(signal, dtype=np.float64).ravel().copy()

    if remove_dc:
        x -= x.mean()

    if detrend:
        x = scipy_detrend(x, type="linear")

    if normalise:
        rms = np.sqrt(np.mean(x ** 2))
        if rms > 1e-12:
            x /= rms

    return x


def preprocess_windows(
    windows: np.ndarray,
    remove_dc: bool = True,
    detrend: bool = True,
    normalise: bool = False,
) -> np.ndarray:
    """
    Apply preprocessing to a 2-D array of windows.

    Parameters
    ----------
    windows : np.ndarray, shape (n_windows, window_size)

    Returns
    -------
    np.ndarray, shape (n_windows, window_size)
    """
    result = np.empty_like(windows, dtype=np.float64)
    for i, w in enumerate(windows):
        result[i] = preprocess_signal(w, remove_dc, detrend, normalise)
    return result


def compute_rms(signal: np.ndarray) -> float:
    """Root Mean Square amplitude."""
    return float(np.sqrt(np.mean(np.asarray(signal, dtype=np.float64) ** 2)))


def compute_peak(signal: np.ndarray) -> float:
    """Peak (maximum absolute) amplitude."""
    return float(np.max(np.abs(np.asarray(signal, dtype=np.float64))))


def compute_crest_factor(signal: np.ndarray) -> float:
    """
    Crest factor = peak / RMS.
    Sensitive to impulsive content but shares raw kurtosis's weakness
    at high sampling rates.
    """
    rms = compute_rms(signal)
    if rms < 1e-12:
        return 0.0
    return compute_peak(signal) / rms


def standardise_signal(signal: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance standardisation."""
    x = np.asarray(signal, dtype=np.float64)
    mu, sd = x.mean(), x.std()
    if sd < 1e-12:
        return x - mu
    return (x - mu) / sd
