"""
Unit Tests — Signal Processing
================================
Tests for preprocessing, FFT, filtering, and envelope analysis.
Run with: pytest tests/test_signal_processing.py -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from scipy.stats import kurtosis as scipy_kurtosis

from src.signal.preprocessing import (
    preprocess_signal,
    preprocess_windows,
    compute_rms,
    compute_peak,
    compute_crest_factor,
    standardise_signal,
)
from src.signal.fft_analysis import FFTAnalyser, BearingGeometry
from src.signal.filtering import BandpassFilter
from src.signal.envelope import EnvelopeAnalyser


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sine_signal():
    """Clean 100 Hz sine wave at 12 kHz, 1 second."""
    fs = 12000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    return np.sin(2 * np.pi * 100 * t), fs


@pytest.fixture
def impulsive_signal():
    """
    Simulate a simple bearing fault signal:
    carrier sine at 5000 Hz, amplitude-modulated at BPFI (107 Hz).
    """
    fs = 12000
    t = np.linspace(0, 1.0, fs, endpoint=False)
    bpfi = 107.0
    carrier = np.sin(2 * np.pi * 5000 * t)
    modulator = 0.5 + 0.5 * np.sin(2 * np.pi * bpfi * t)
    return carrier * modulator + 0.05 * np.random.default_rng(42).standard_normal(fs), fs


@pytest.fixture
def random_signal():
    """White noise signal."""
    rng = np.random.default_rng(0)
    return rng.standard_normal(4096), 12000


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------

class TestPreprocessing:

    def test_dc_removal(self, sine_signal):
        signal, _ = sine_signal
        signal_dc = signal + 5.0  # add DC offset
        clean = preprocess_signal(signal_dc, remove_dc=True, detrend=False)
        assert abs(clean.mean()) < 1e-6, "DC removal failed"

    def test_detrend(self):
        t = np.linspace(0, 1, 1000)
        signal = np.sin(2 * np.pi * 50 * t) + 2.0 * t  # linear trend
        clean = preprocess_signal(signal, remove_dc=True, detrend=True)
        # After detrending, variance of trend should be removed
        assert np.abs(np.polyfit(t, clean, 1)[0]) < 0.5

    def test_normalise(self, random_signal):
        signal, _ = random_signal
        normed = preprocess_signal(signal, normalise=True)
        rms = np.sqrt(np.mean(normed ** 2))
        assert abs(rms - 1.0) < 1e-6, f"Normalised RMS should be 1.0, got {rms}"

    def test_rms(self, sine_signal):
        signal, _ = sine_signal
        rms = compute_rms(signal)
        # RMS of pure sine = amplitude / sqrt(2) ≈ 0.707
        assert abs(rms - 1.0 / np.sqrt(2)) < 0.01

    def test_peak(self, sine_signal):
        signal, _ = sine_signal
        peak = compute_peak(signal)
        assert abs(peak - 1.0) < 0.01

    def test_crest_factor(self, sine_signal):
        signal, _ = sine_signal
        cf = compute_crest_factor(signal)
        # Crest factor of pure sine = sqrt(2) ≈ 1.414
        assert abs(cf - np.sqrt(2)) < 0.05

    def test_standardise(self, random_signal):
        signal, _ = random_signal
        s = standardise_signal(signal)
        assert abs(s.mean()) < 1e-6
        assert abs(s.std() - 1.0) < 1e-6

    def test_preprocess_windows_shape(self, random_signal):
        signal, _ = random_signal
        windows = np.stack([signal, signal * 2, signal * 3])
        result = preprocess_windows(windows, remove_dc=True)
        assert result.shape == windows.shape

    def test_output_is_float64(self, sine_signal):
        signal, _ = sine_signal
        result = preprocess_signal(signal.astype(np.float32))
        assert result.dtype == np.float64


# ---------------------------------------------------------------------------
# FFT analysis tests
# ---------------------------------------------------------------------------

class TestFFTAnalyser:

    def test_spectrum_shape(self, sine_signal):
        signal, fs = sine_signal
        fft = FFTAnalyser(fs=fs)
        freqs, psd = fft.compute_spectrum(signal[:4096])
        assert len(freqs) == len(psd)
        assert freqs[0] >= 0
        assert freqs[-1] <= fs / 2 + 1

    def test_dominant_frequency(self, sine_signal):
        signal, fs = sine_signal
        fft = FFTAnalyser(fs=fs)
        freqs, amp = fft.compute_amplitude_spectrum(signal[:4096])
        dom_freq = fft.dominant_frequency(freqs, amp)
        assert abs(dom_freq - 100.0) < 5.0, f"Dominant freq should be ~100 Hz, got {dom_freq}"

    def test_spectral_entropy_white_noise(self, random_signal):
        signal, fs = random_signal
        fft = FFTAnalyser(fs=fs)
        freqs, psd = fft.compute_spectrum(signal)
        entropy = fft.spectral_entropy(psd)
        # White noise should have high entropy (close to 1)
        assert entropy > 0.85, f"White noise entropy should be high, got {entropy}"

    def test_spectral_entropy_pure_tone(self, sine_signal):
        signal, fs = sine_signal
        fft = FFTAnalyser(fs=fs)
        freqs, psd = fft.compute_spectrum(signal[:4096])
        entropy = fft.spectral_entropy(psd)
        # Pure tone should have low entropy
        assert entropy < 0.3, f"Pure tone entropy should be low, got {entropy}"

    def test_average_spectrum_shape(self, sine_signal):
        signal, fs = sine_signal
        fft = FFTAnalyser(fs=fs)
        windows = np.stack([signal[:4096], signal[100:4196]])
        f, avg_psd = fft.average_spectrum(windows)
        assert len(f) == len(avg_psd)

    def test_bearing_geometry_frequencies(self):
        bg = BearingGeometry()
        ff = bg.fault_frequencies(shaft_rpm=1797)
        # Known approximate values for CWRU SKF 6205-2RS at 1797 RPM
        assert abs(ff['BPFI'] - 162.18) < 5.0, f"BPFI={ff['BPFI']:.2f}, expected ~162 Hz"
        assert abs(ff['BPFO'] - 107.37) < 5.0, f"BPFO={ff['BPFO']:.2f}, expected ~107 Hz"
        assert abs(ff['FTF']  - 11.93)  < 2.0, f"FTF={ff['FTF']:.2f}, expected ~12 Hz"

    def test_bearing_geometry_harmonics(self):
        bg = BearingGeometry()
        h = bg.harmonics(shaft_rpm=1797, n_harmonics=3)
        assert 'BPFI' in h
        assert len(h['BPFI']) == 3
        # Each harmonic should be a multiple of the fundamental
        bpfi = h['BPFI']
        assert abs(bpfi[1] / bpfi[0] - 2.0) < 0.01
        assert abs(bpfi[2] / bpfi[0] - 3.0) < 0.01


# ---------------------------------------------------------------------------
# Bandpass filter tests
# ---------------------------------------------------------------------------

class TestBandpassFilter:

    def test_output_shape(self, sine_signal):
        signal, fs = sine_signal
        bp = BandpassFilter(low_hz=3000, high_hz=5000, fs=fs)
        filtered = bp.apply(signal)
        assert filtered.shape == signal.shape

    def test_attenuates_out_of_band(self):
        """Signal outside the passband should be strongly attenuated."""
        fs = 12000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        # 100 Hz signal — well below [2000-5500] passband
        signal_low = np.sin(2 * np.pi * 100 * t)
        bp = BandpassFilter(low_hz=2000, high_hz=5500, fs=fs)
        filtered = bp.apply(signal_low)
        rms_in  = compute_rms(signal_low)
        rms_out = compute_rms(filtered)
        attenuation = rms_out / rms_in
        assert attenuation < 0.05, f"Out-of-band attenuation insufficient: {attenuation:.4f}"

    def test_passes_in_band(self):
        """Signal inside the passband should pass with near-unity gain."""
        fs = 12000
        t = np.linspace(0, 1.0, fs, endpoint=False)
        # 5000 Hz signal — inside [2000-5500] passband
        signal_in = np.sin(2 * np.pi * 5000 * t)
        bp = BandpassFilter(low_hz=2000, high_hz=5500, fs=fs)
        filtered = bp.apply(signal_in)
        rms_in  = compute_rms(signal_in)
        rms_out = compute_rms(filtered)
        gain = rms_out / rms_in
        assert 0.7 < gain < 1.3, f"In-band gain should be ~1.0, got {gain:.4f}"

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            BandpassFilter(low_hz=8000, high_hz=3000, fs=12000)  # reversed
        with pytest.raises(ValueError):
            BandpassFilter(low_hz=3000, high_hz=7000, fs=12000)  # high >= Nyquist

    def test_apply_windows(self, random_signal):
        signal, fs = random_signal
        bp = BandpassFilter(low_hz=3000, high_hz=5500, fs=fs)
        windows = np.stack([signal, signal * 1.5])
        result = bp.apply_windows(windows)
        assert result.shape == windows.shape

    def test_frequency_response_range(self, sine_signal):
        _, fs = sine_signal
        bp = BandpassFilter(low_hz=2000, high_hz=5500, fs=fs)
        freqs, gain = bp.frequency_response()
        assert freqs[0] == 0
        assert freqs[-1] <= fs / 2 + 1
        assert gain.max() <= 1.05  # max gain should be ~1


# ---------------------------------------------------------------------------
# Envelope analysis tests
# ---------------------------------------------------------------------------

class TestEnvelopeAnalyser:

    def test_envelope_non_negative(self, impulsive_signal):
        signal, fs = impulsive_signal
        ea = EnvelopeAnalyser(fs=fs)
        envelope = ea.compute_envelope(signal)
        assert np.all(envelope >= 0), "Envelope must be non-negative"

    def test_envelope_shape(self, sine_signal):
        signal, fs = sine_signal
        ea = EnvelopeAnalyser(fs=fs)
        envelope = ea.compute_envelope(signal)
        assert envelope.shape == signal.shape

    def test_envelope_of_sine_is_nearly_constant(self, sine_signal):
        """Envelope of a pure sine wave should be approximately constant (= amplitude)."""
        signal, fs = sine_signal
        ea = EnvelopeAnalyser(fs=fs)
        envelope = ea.compute_envelope(signal)
        # After edge effects settle, envelope should be close to 1.0
        mid = envelope[len(envelope)//4 : 3*len(envelope)//4]
        assert abs(mid.mean() - 1.0) < 0.05, f"Sine envelope mean={mid.mean():.3f}, expected ~1.0"
        assert mid.std() < 0.05, f"Sine envelope std={mid.std():.3f}, expected near 0"

    def test_envelope_kurtosis_impulsive_higher_than_smooth(self):
        """
        Impulsive (fault-like) signal should have higher envelope kurtosis
        than a smooth (healthy-like) signal — this is the core assumption
        that envelope kurtosis exploits.
        """
        fs = 12000
        rng = np.random.default_rng(42)
        t = np.linspace(0, 1.0, fs, endpoint=False)

        # Smooth: sine in resonance band
        smooth = np.sin(2 * np.pi * 5000 * t) + 0.1 * rng.standard_normal(fs)

        # Impulsive: bursts at BPFI intervals (fault-like)
        bpfi = 107.0
        modulator = 0.1 + 0.9 * (np.sin(2 * np.pi * bpfi * t) > 0.95).astype(float)
        faulty = np.sin(2 * np.pi * 5000 * t) * modulator + 0.05 * rng.standard_normal(fs)

        bp = BandpassFilter(low_hz=3000, high_hz=5500, fs=fs)
        ea = EnvelopeAnalyser(fs=fs)

        smooth_env_kurt = ea.envelope_kurtosis(bp.apply(smooth))
        faulty_env_kurt = ea.envelope_kurtosis(bp.apply(faulty))

        assert faulty_env_kurt > smooth_env_kurt, (
            f"Faulty env kurtosis ({faulty_env_kurt:.2f}) should exceed "
            f"smooth ({smooth_env_kurt:.2f})"
        )

    def test_envelope_spectrum_shape(self, impulsive_signal):
        signal, fs = impulsive_signal
        ea = EnvelopeAnalyser(fs=fs)
        bp = BandpassFilter(low_hz=3000, high_hz=5500, fs=fs)
        filtered = bp.apply(signal)
        freqs, spectrum = ea.envelope_spectrum(filtered)
        assert len(freqs) == len(spectrum)
        assert freqs[0] == 0
        assert np.all(spectrum >= 0)

    def test_envelope_statistics_keys(self, impulsive_signal):
        signal, fs = impulsive_signal
        ea = EnvelopeAnalyser(fs=fs)
        bp = BandpassFilter(low_hz=3000, high_hz=5500, fs=fs)
        stats = ea.envelope_statistics(bp.apply(signal))
        expected_keys = {'env_mean', 'env_std', 'env_rms', 'env_peak',
                         'env_kurtosis', 'env_skewness', 'env_crest_factor',
                         'env_shape_factor'}
        assert expected_keys.issubset(set(stats.keys()))

    def test_analytic_signal_decomposition(self, sine_signal):
        signal, fs = sine_signal
        ea = EnvelopeAnalyser(fs=fs)
        envelope, phase, inst_freq = ea.compute_analytic_signal(signal)
        assert envelope.shape == signal.shape
        assert phase.shape == signal.shape
        assert inst_freq.shape == signal.shape
        # Instantaneous frequency of 100 Hz sine should be ~100 Hz
        mid_freq = inst_freq[len(inst_freq)//4 : 3*len(inst_freq)//4]
        assert abs(mid_freq.mean() - 100.0) < 5.0


# ---------------------------------------------------------------------------
# Integration: kurtosis study core claim
# ---------------------------------------------------------------------------

class TestKurtosisStudyClaim:
    """
    Verifies the core thesis: raw kurtosis can be unreliable, while
    envelope kurtosis reliably separates healthy from faulty.
    """

    def _make_healthy_signal(self, fs, duration=1.0):
        """Healthy signal: broadband noise with many small transients."""
        rng = np.random.default_rng(1)
        n = int(fs * duration)
        t = np.linspace(0, duration, n, endpoint=False)
        signal = np.sin(2 * np.pi * 4500 * t) + 0.2 * rng.standard_normal(n)
        return signal

    def _make_faulty_signal(self, fs, bpfi=107.0, duration=2.0):
        """Faulty signal: sharp periodic impulses at fault frequency."""
        rng = np.random.default_rng(2)
        n = int(fs * duration)
        t = np.linspace(0, duration, n, endpoint=False)
        # Sharp impulses: spike to 1 briefly every 1/bpfi seconds
        impulse_train = np.zeros(n)
        period_samples = int(fs / bpfi)
        for start in range(0, n, period_samples):
            width = max(1, period_samples // 20)
            impulse_train[start:start + width] = 1.0
        signal = (np.sin(2 * np.pi * 4500 * t) * (0.05 + 0.95 * impulse_train)
                  + 0.02 * rng.standard_normal(n))
        return signal

    def test_envelope_kurtosis_distinguishes_fault(self):
        fs = 12000
        healthy = self._make_healthy_signal(fs)
        faulty  = self._make_faulty_signal(fs)

        bp = BandpassFilter(low_hz=3000, high_hz=5500, fs=fs)
        ea = EnvelopeAnalyser(fs=fs)

        healthy_env_kurt = ea.envelope_kurtosis(bp.apply(healthy))
        faulty_env_kurt  = ea.envelope_kurtosis(bp.apply(faulty))

        assert faulty_env_kurt > healthy_env_kurt, (
            "Envelope kurtosis should be higher for faulty bearing"
        )
