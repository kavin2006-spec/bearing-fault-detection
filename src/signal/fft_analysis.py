"""
FFT Analysis & Bearing Fault Frequencies
=========================================
Computes power spectra and identifies energy at theoretical bearing fault
frequencies (BPFI, BPFO, BSF, FTF) and their harmonics.

Bearing fault frequency formulas (for a stationary outer race):
  BPFO = (n/2) * shaft_freq * (1 - (d/D)*cos(α))
  BPFI = (n/2) * shaft_freq * (1 + (d/D)*cos(α))
  BSF  = (D/(2d)) * shaft_freq * (1 - ((d/D)*cos(α))²)
  FTF  = (1/2) * shaft_freq * (1 - (d/D)*cos(α))

where:
  n = number of rolling elements
  d = ball diameter
  D = pitch circle diameter
  α = contact angle
  shaft_freq = RPM / 60

For CWRU SKF 6205-2RS bearing these simplify to the multipliers in config.

Usage
-----
    from src.signal.fft_analysis import FFTAnalyser
    fft = FFTAnalyser(fs=12000)
    freqs, psd = fft.compute_spectrum(window)
    fault_energies = fft.fault_frequency_energy(psd, freqs, shaft_rpm=1797)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)


class BearingGeometry:
    """Bearing fault frequency calculator for CWRU SKF 6205-2RS."""

    def __init__(
        self,
        n_balls: int = 9,
        pitch_diameter: float = 1.537,
        ball_diameter: float = 0.331,
        contact_angle_deg: float = 0.0,
    ):
        self.n = n_balls
        self.D = pitch_diameter
        self.d = ball_diameter
        self.alpha = np.radians(contact_angle_deg)

    def fault_frequencies(self, shaft_rpm: float) -> Dict[str, float]:
        """
        Compute theoretical fault frequencies in Hz.

        Parameters
        ----------
        shaft_rpm : float

        Returns
        -------
        dict with keys: BPFO, BPFI, BSF, FTF (all in Hz)
        """
        fr = shaft_rpm / 60.0  # shaft frequency in Hz
        ratio = (self.d / self.D) * np.cos(self.alpha)

        bpfo = (self.n / 2) * fr * (1 - ratio)
        bpfi = (self.n / 2) * fr * (1 + ratio)
        bsf  = (self.D / (2 * self.d)) * fr * (1 - ratio ** 2)
        ftf  = 0.5 * fr * (1 - ratio)

        return {"BPFO": bpfo, "BPFI": bpfi, "BSF": bsf, "FTF": ftf}

    def harmonics(
        self, shaft_rpm: float, n_harmonics: int = 5
    ) -> Dict[str, np.ndarray]:
        """Return arrays of harmonic frequencies for each fault type."""
        ff = self.fault_frequencies(shaft_rpm)
        return {
            name: np.array([f * k for k in range(1, n_harmonics + 1)])
            for name, f in ff.items()
        }


class FFTAnalyser:
    """
    Computes power spectral density and extracts fault-frequency energy.

    Parameters
    ----------
    fs : int
        Sampling frequency in Hz.
    zero_pad_factor : int
        Zero-pad signal by this factor before FFT for finer freq resolution.
        Factor of 2 doubles frequency resolution.
    window_function : str
        Scipy window function applied before FFT ('hann' recommended).
    """

    def __init__(
        self,
        fs: int = 12000,
        zero_pad_factor: int = 2,
        window_function: str = "hann",
    ):
        self.fs = fs
        self.zero_pad_factor = zero_pad_factor
        self.window_function = window_function
        self.bearing = BearingGeometry()

    @classmethod
    def from_config(cls, config_path: str = "configs/config.yaml", fs: int = 12000):
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        s = cfg["signal"]
        return cls(
            fs=fs,
            zero_pad_factor=s.get("fft_zero_pad_factor", 2),
            window_function=s.get("window_function", "hann"),
        )

    # ------------------------------------------------------------------
    # Core spectral methods
    # ------------------------------------------------------------------

    def compute_spectrum(
        self, window: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute one-sided power spectral density of a signal window.

        Parameters
        ----------
        window : np.ndarray, shape (N,)

        Returns
        -------
        freqs : np.ndarray, shape (M,)  — frequency axis in Hz
        psd   : np.ndarray, shape (M,)  — power spectral density (linear)
        """
        from scipy.signal import get_window

        n = len(window)
        win = get_window(self.window_function, n)
        windowed = window * win

        # Zero-pad
        n_fft = n * self.zero_pad_factor
        spectrum = np.fft.rfft(windowed, n=n_fft)

        # One-sided PSD
        psd = (np.abs(spectrum) ** 2) / (np.sum(win ** 2) * self.fs)
        psd[1:-1] *= 2  # double-count positive freqs (except DC and Nyquist)

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.fs)
        return freqs, psd

    def compute_amplitude_spectrum(
        self, window: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute amplitude spectrum (magnitude, not power).
        Useful for direct visualisation of fault frequency peaks.

        Returns
        -------
        freqs : np.ndarray
        amplitude : np.ndarray  (in same units as input signal)
        """
        from scipy.signal import get_window

        n = len(window)
        win = get_window(self.window_function, n)
        n_fft = n * self.zero_pad_factor

        spectrum = np.fft.rfft(window * win, n=n_fft)
        amplitude = (2 / np.sum(win)) * np.abs(spectrum)
        amplitude[0] /= 2  # DC component

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.fs)
        return freqs, amplitude

    def average_spectrum(
        self, windows: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute averaged PSD across multiple windows (reduces variance).
        Equivalent to Welch's method with our custom windowing.

        Parameters
        ----------
        windows : np.ndarray, shape (n_windows, window_size)

        Returns
        -------
        freqs, mean_psd
        """
        psds = []
        for w in windows:
            f, p = self.compute_spectrum(w)
            psds.append(p)
        psds = np.array(psds)
        return f, psds.mean(axis=0)

    # ------------------------------------------------------------------
    # Fault frequency energy extraction
    # ------------------------------------------------------------------

    def fault_frequency_energy(
        self,
        psd: np.ndarray,
        freqs: np.ndarray,
        shaft_rpm: float = 1797,
        n_harmonics: int = 5,
        bandwidth_hz: float = 5.0,
    ) -> Dict[str, float]:
        """
        Compute total energy in narrow bands around each fault frequency
        and its harmonics.

        Parameters
        ----------
        psd : np.ndarray — power spectral density
        freqs : np.ndarray — corresponding frequency axis
        shaft_rpm : float
        n_harmonics : int — number of harmonics to include
        bandwidth_hz : float — ±bandwidth around each harmonic

        Returns
        -------
        dict: {fault_name: total_energy, ...}
            e.g. {'BPFI': 0.0032, 'BPFO': 0.0018, ...}
        """
        harmonics = self.bearing.harmonics(shaft_rpm, n_harmonics)
        energies = {}

        for fault_name, harm_freqs in harmonics.items():
            total = 0.0
            for hf in harm_freqs:
                if hf > self.fs / 2:
                    break  # above Nyquist
                mask = (freqs >= hf - bandwidth_hz) & (freqs <= hf + bandwidth_hz)
                total += float(psd[mask].sum())
            energies[fault_name] = total

        return energies

    def spectral_entropy(self, psd: np.ndarray) -> float:
        """
        Normalised spectral entropy.
        High entropy = broadband noise (healthy or random).
        Low entropy = narrowband tonal content (resonance/fault signature).
        """
        p = psd / (psd.sum() + 1e-12)
        p = p[p > 0]
        entropy = -np.sum(p * np.log2(p))
        max_entropy = np.log2(len(psd))
        return float(entropy / max_entropy) if max_entropy > 0 else 0.0

    def spectral_centroid(self, psd: np.ndarray, freqs: np.ndarray) -> float:
        """Frequency centre of mass of the spectrum."""
        total = psd.sum()
        if total < 1e-12:
            return 0.0
        return float(np.sum(freqs * psd) / total)

    def dominant_frequency(self, freqs: np.ndarray, psd: np.ndarray) -> float:
        """Frequency with maximum power (excluding DC)."""
        idx = np.argmax(psd[1:]) + 1
        return float(freqs[idx])
