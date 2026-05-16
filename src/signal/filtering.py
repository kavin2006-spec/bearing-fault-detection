"""
Bandpass Filtering
==================
Isolates the structural resonance band of the bearing/housing assembly.

Why bandpass before envelope analysis
--------------------------------------
Rolling element bearings excite high-frequency structural resonances when
a fault impact occurs. These resonances (typically 3–10 kHz for small
bearings like the CWRU SKF 6205) ring briefly after each impact.

By bandpass filtering to isolate this resonance band, we:
  1. Remove low-frequency shaft harmonics and electrical noise
  2. Remove high-frequency noise above the resonance
  3. Isolate the amplitude-modulated carrier signal that the Hilbert
     transform will demodulate

The result is a signal whose amplitude envelope oscillates at the fault
characteristic frequency — which is what envelope kurtosis measures.

Usage
-----
    from src.signal.filtering import BandpassFilter
    bp = BandpassFilter(low_hz=3000, high_hz=8000, fs=12000, order=4)
    filtered = bp.apply(signal)
"""

import logging
from typing import Tuple

import numpy as np
import yaml
from scipy.signal import butter, sosfilt, sosfiltfilt, freqz_sos

logger = logging.getLogger(__name__)


class BandpassFilter:
    """
    Butterworth bandpass filter designed for bearing envelope analysis.

    Parameters
    ----------
    low_hz : float
        Lower cutoff frequency in Hz.
    high_hz : float
        Upper cutoff frequency in Hz.
    fs : int
        Sampling frequency in Hz.
    order : int
        Filter order. 4 is a good default — higher order gives steeper
        roll-off but can cause edge artefacts.
    zero_phase : bool
        If True, uses forward-backward filtering (sosfiltfilt) for zero
        phase distortion. Recommended for offline analysis.
        If False, uses causal filtering (sosfilt) — appropriate for
        real-time simulation.
    """

    def __init__(
        self,
        low_hz: float = 3000,
        high_hz: float = 8000,
        fs: int = 12000,
        order: int = 4,
        zero_phase: bool = True,
    ):
        self.low_hz = low_hz
        self.high_hz = high_hz
        self.fs = fs
        self.order = order
        self.zero_phase = zero_phase

        self._validate_parameters()
        self.sos = self._design_filter()

        logger.info(
            f"BandpassFilter: [{low_hz}–{high_hz}] Hz, "
            f"fs={fs} Hz, order={order}, zero_phase={zero_phase}"
        )

    @classmethod
    def from_config(
        cls, config_path: str = "configs/config.yaml", fs: int = 12000
    ) -> "BandpassFilter":
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        bp = cfg["signal"]["bandpass"]
        return cls(
            low_hz=bp["low_hz"],
            high_hz=bp["high_hz"],
            fs=fs,
            order=bp["order"],
        )

    # ------------------------------------------------------------------

    def apply(self, signal: np.ndarray) -> np.ndarray:
        """
        Apply bandpass filter to a 1-D signal.

        Parameters
        ----------
        signal : np.ndarray, shape (N,)

        Returns
        -------
        np.ndarray, shape (N,), filtered signal
        """
        x = np.asarray(signal, dtype=np.float64)
        if self.zero_phase:
            return sosfiltfilt(self.sos, x)
        else:
            return sosfilt(self.sos, x)

    def apply_windows(self, windows: np.ndarray) -> np.ndarray:
        """
        Apply filter to each row of a 2-D windows array.

        Parameters
        ----------
        windows : np.ndarray, shape (n_windows, window_size)

        Returns
        -------
        np.ndarray, shape (n_windows, window_size)
        """
        return np.apply_along_axis(self.apply, axis=1, arr=windows)

    def frequency_response(self, n_points: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return frequency response of the filter for visualisation.

        Returns
        -------
        freqs : np.ndarray  (Hz)
        gain  : np.ndarray  (linear magnitude, 0-1)
        """
        w, h = freqz_sos(self.sos, worN=n_points, fs=self.fs)
        return w, np.abs(h)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _design_filter(self) -> np.ndarray:
        """Design the Butterworth bandpass filter as second-order sections."""
        nyq = self.fs / 2.0
        low_norm = self.low_hz / nyq
        high_norm = self.high_hz / nyq
        sos = butter(self.order, [low_norm, high_norm], btype="bandpass", output="sos")
        return sos

    def _validate_parameters(self) -> None:
        nyq = self.fs / 2.0
        if self.low_hz <= 0:
            raise ValueError(f"low_hz must be > 0, got {self.low_hz}")
        if self.high_hz >= nyq * 0.99:
            raise ValueError(
                f"high_hz ({self.high_hz} Hz) must be < Nyquist ({nyq} Hz). "
                f"Reduce high_hz or increase fs."
            )
        if self.low_hz >= self.high_hz:
            raise ValueError(
                f"low_hz ({self.low_hz}) must be < high_hz ({self.high_hz})"
            )


def auto_select_resonance_band(
    signal: np.ndarray,
    fs: int,
    n_bands: int = 10,
    window_size: int = 4096,
) -> Tuple[float, float]:
    """
    Automatically select the resonance band by finding the frequency band
    with the highest kurtosis in its filtered signal.

    This is a simplified implementation of the Kurtogram concept.

    Parameters
    ----------
    signal : np.ndarray
    fs : int
    n_bands : int
        Number of frequency bands to evaluate.
    window_size : int
        Window size used for kurtosis computation.

    Returns
    -------
    (low_hz, high_hz) : Tuple[float, float]
        Recommended bandpass filter cutoffs.
    """
    from scipy.stats import kurtosis as scipy_kurtosis

    nyq = fs / 2.0
    band_width = nyq / n_bands
    best_kurt = -np.inf
    best_low, best_high = 0.0, nyq / 2

    for i in range(n_bands - 1):
        low = band_width * i + 1
        high = band_width * (i + 1) - 1

        if high >= nyq or low <= 0:
            continue

        try:
            bp = BandpassFilter(low, high, fs, order=4)
            filtered = bp.apply(signal[:min(len(signal), window_size * 4)])
            kurt = float(scipy_kurtosis(filtered, fisher=True))
        except Exception:
            continue

        if kurt > best_kurt:
            best_kurt = kurt
            best_low, best_high = low, high

    logger.info(
        f"Auto-selected resonance band: [{best_low:.0f}–{best_high:.0f}] Hz "
        f"(kurtosis={best_kurt:.2f})"
    )
    return best_low, best_high
