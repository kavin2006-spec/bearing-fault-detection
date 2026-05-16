"""
Envelope Analysis via Hilbert Transform
========================================
The core of bearing fault detection signal processing.

Theory
------
A bandpass-filtered bearing signal can be modelled as an amplitude-modulated
signal:
    x(t) = a(t) * cos(2π f_carrier t)

where a(t) is the slowly-varying envelope that encodes fault impacts.

The Hilbert transform gives us the analytic signal:
    z(t) = x(t) + j * H{x(t)}

The instantaneous amplitude (envelope) is:
    a(t) = |z(t)| = sqrt(x(t)² + H{x(t)}²)

For a bearing with inner race fault:
  - The fault causes an impact every 1/BPFI seconds
  - Each impact excites the resonance band (carrier)
  - The envelope a(t) therefore oscillates at BPFI and its harmonics
  - Computing FFT of a(t) → Envelope Spectrum → peaks at BPFI confirm fault

Why envelope kurtosis works better than raw kurtosis at high fs
---------------------------------------------------------------
Raw kurtosis measures impulsiveness of x(t) directly. At 48 kHz, the
signal contains many high-frequency micro-transients (surface roughness,
fluid turbulence) even in healthy bearings — raising kurtosis spuriously.

Envelope kurtosis measures impulsiveness of a(t) — the amplitude envelope.
Healthy bearings have relatively smooth envelopes. Faulty bearings have
periodic bursts in a(t) at the fault frequency → high envelope kurtosis.
The bandpass filter removes the micro-transients before demodulation,
making envelope kurtosis robust to sampling rate.

Usage
-----
    from src.signal.envelope import EnvelopeAnalyser
    ea = EnvelopeAnalyser(fs=12000)
    env = ea.compute_envelope(filtered_signal)
    env_kurt = ea.envelope_kurtosis(filtered_signal)
    env_freqs, env_spectrum = ea.envelope_spectrum(filtered_signal)
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.signal import hilbert

logger = logging.getLogger(__name__)


class EnvelopeAnalyser:
    """
    Computes envelope signals and derived features via the Hilbert transform.

    Parameters
    ----------
    fs : int
        Sampling frequency in Hz.
    """

    def __init__(self, fs: int = 12000):
        self.fs = fs

    # ------------------------------------------------------------------
    # Envelope computation
    # ------------------------------------------------------------------

    def compute_envelope(self, signal: np.ndarray) -> np.ndarray:
        """
        Compute the amplitude envelope of a (bandpass-filtered) signal.

        Parameters
        ----------
        signal : np.ndarray, shape (N,)
            Should be bandpass-filtered before calling this.

        Returns
        -------
        envelope : np.ndarray, shape (N,)
            Instantaneous amplitude (always non-negative).
        """
        x = np.asarray(signal, dtype=np.float64)
        analytic = hilbert(x)
        envelope = np.abs(analytic)
        return envelope

    def compute_analytic_signal(
        self, signal: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the full analytic signal decomposition.

        Returns
        -------
        envelope : np.ndarray  — instantaneous amplitude
        phase    : np.ndarray  — instantaneous phase (radians)
        frequency: np.ndarray  — instantaneous frequency (Hz)
        """
        x = np.asarray(signal, dtype=np.float64)
        analytic = hilbert(x)
        envelope = np.abs(analytic)
        phase = np.unwrap(np.angle(analytic))
        inst_freq = np.diff(phase) / (2.0 * np.pi) * self.fs
        inst_freq = np.append(inst_freq, inst_freq[-1])  # match length
        return envelope, phase, inst_freq

    # ------------------------------------------------------------------
    # Envelope spectrum
    # ------------------------------------------------------------------

    def envelope_spectrum(
        self,
        signal: np.ndarray,
        window_function: str = "hann",
        zero_pad_factor: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the Envelope Spectrum (squared magnitude of FFT of envelope).

        This is the primary diagnostic tool. Peaks in the envelope spectrum
        at BPFI/BPFO/BSF and their harmonics confirm bearing faults.

        Parameters
        ----------
        signal : np.ndarray — bandpass-filtered signal
        window_function : str
        zero_pad_factor : int

        Returns
        -------
        freqs          : np.ndarray  (Hz, one-sided)
        env_spectrum   : np.ndarray  (magnitude, one-sided)
        """
        from scipy.signal import get_window

        envelope = self.compute_envelope(signal)
        # Remove DC (mean) from envelope before FFT
        envelope_ac = envelope - envelope.mean()

        n = len(envelope_ac)
        win = get_window(window_function, n)
        n_fft = n * zero_pad_factor

        spectrum = np.fft.rfft(envelope_ac * win, n=n_fft)
        amplitude = (2 / np.sum(win)) * np.abs(spectrum)
        amplitude[0] /= 2  # DC

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.fs)
        return freqs, amplitude

    def average_envelope_spectrum(
        self, windows: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Average envelope spectrum over multiple windows (reduces variance).

        Parameters
        ----------
        windows : np.ndarray, shape (n_windows, window_size)
            Each row should already be bandpass-filtered.

        Returns
        -------
        freqs, mean_env_spectrum
        """
        spectra = []
        for w in windows:
            f, s = self.envelope_spectrum(w)
            spectra.append(s)
        return f, np.array(spectra).mean(axis=0)

    def envelope_spectrum_peak_at_frequency(
        self,
        env_freqs: np.ndarray,
        env_spectrum: np.ndarray,
        target_hz: float,
        bandwidth_hz: float = 2.0,
        n_harmonics: int = 3,
    ) -> float:
        """
        Extract the total peak amplitude at a target frequency and its
        harmonics in the envelope spectrum.

        Parameters
        ----------
        env_freqs     : frequency axis from envelope_spectrum()
        env_spectrum  : magnitude from envelope_spectrum()
        target_hz     : fault characteristic frequency (e.g. BPFI)
        bandwidth_hz  : search window around each harmonic
        n_harmonics   : number of harmonics to sum

        Returns
        -------
        float — total energy at target frequency harmonics
        """
        total = 0.0
        for k in range(1, n_harmonics + 1):
            hf = target_hz * k
            if hf > self.fs / 2:
                break
            mask = (env_freqs >= hf - bandwidth_hz) & (env_freqs <= hf + bandwidth_hz)
            if mask.any():
                total += float(env_spectrum[mask].max())
        return total

    # ------------------------------------------------------------------
    # Envelope features
    # ------------------------------------------------------------------

    def envelope_kurtosis(self, signal: np.ndarray) -> float:
        """
        Kurtosis of the envelope signal.

        This is the KEY feature that distinguishes faulty from healthy
        bearings more reliably than raw kurtosis at high sampling rates.

        Healthy:  envelope is relatively smooth → kurtosis ≈ 3 (Gaussian)
        Faulty:   envelope has periodic bursts → kurtosis >> 3

        Uses Fisher definition (excess kurtosis): Gaussian = 0.
        """
        from scipy.stats import kurtosis as scipy_kurtosis
        envelope = self.compute_envelope(signal)
        return float(scipy_kurtosis(envelope, fisher=True))

    def envelope_statistics(self, signal: np.ndarray) -> Dict[str, float]:
        """
        Compute all envelope-domain statistical features.

        Returns
        -------
        dict with keys:
            env_mean, env_std, env_rms, env_peak,
            env_kurtosis, env_skewness, env_crest_factor,
            env_shape_factor
        """
        from scipy.stats import kurtosis as scipy_kurtosis, skew

        envelope = self.compute_envelope(signal)

        mean = float(envelope.mean())
        std  = float(envelope.std())
        rms  = float(np.sqrt(np.mean(envelope ** 2)))
        peak = float(envelope.max())

        return {
            "env_mean":         mean,
            "env_std":          std,
            "env_rms":          rms,
            "env_peak":         peak,
            "env_kurtosis":     float(scipy_kurtosis(envelope, fisher=True)),
            "env_skewness":     float(skew(envelope)),
            "env_crest_factor": peak / rms if rms > 1e-12 else 0.0,
            "env_shape_factor": rms / mean if mean > 1e-12 else 0.0,
        }

    def envelope_spectrum_features(
        self,
        signal: np.ndarray,
        shaft_rpm: float = 1797,
        n_harmonics: int = 3,
    ) -> Dict[str, float]:
        """
        Compute fault-frequency peak amplitudes in the envelope spectrum.

        Returns
        -------
        dict with keys: env_bpfi_peak, env_bpfo_peak, env_bsf_peak, env_ftf_peak
        """
        from src.signal.fft_analysis import BearingGeometry

        bg = BearingGeometry()
        ff = bg.fault_frequencies(shaft_rpm)

        env_freqs, env_spectrum = self.envelope_spectrum(signal)

        features = {}
        for fault_name, freq in ff.items():
            key = f"env_{fault_name.lower()}_peak"
            features[key] = self.envelope_spectrum_peak_at_frequency(
                env_freqs, env_spectrum, freq, n_harmonics=n_harmonics
            )
        return features
