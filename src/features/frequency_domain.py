"""
Frequency-Domain Feature Extraction
=====================================
Features computed from the power spectrum of vibration windows.

These complement time-domain features by capturing where in the frequency
spectrum the energy is concentrated — critical for distinguishing fault types.

Usage
-----
    from src.features.frequency_domain import FrequencyDomainFeatures
    fdf = FrequencyDomainFeatures(fs=12000)
    features = fdf.extract(window, shaft_rpm=1797)
    df = fdf.extract_batch(windows, labels, shaft_rpm=1797)
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.signal.fft_analysis import FFTAnalyser

logger = logging.getLogger(__name__)


class FrequencyDomainFeatures:
    """
    Extracts frequency-domain features from vibration windows.

    Parameters
    ----------
    fs : int
        Sampling frequency in Hz.
    feature_names : list of str, optional
        Subset of features to compute.
    """

    ALL_FEATURES = [
        "spectral_entropy",
        "spectral_centroid",
        "dominant_frequency",
        "bpfi_energy",
        "bpfo_energy",
        "bsf_energy",
        "ftf_energy",
        "high_freq_ratio",
        "low_freq_ratio",
    ]

    def __init__(self, fs: int = 12000, feature_names: List[str] = None):
        self.fs = fs
        self.feature_names = feature_names or self.ALL_FEATURES
        self.fft = FFTAnalyser(fs=fs)

    def extract(
        self,
        window: np.ndarray,
        shaft_rpm: float = 1797,
    ) -> Dict[str, float]:
        """
        Extract frequency-domain features from a single window.

        Parameters
        ----------
        window : np.ndarray, shape (N,)
        shaft_rpm : float

        Returns
        -------
        dict of feature_name → float
        """
        freqs, psd = self.fft.compute_spectrum(window)
        features = {}

        if "spectral_entropy" in self.feature_names:
            features["spectral_entropy"] = self.fft.spectral_entropy(psd)

        if "spectral_centroid" in self.feature_names:
            features["spectral_centroid"] = self.fft.spectral_centroid(psd, freqs)

        if "dominant_frequency" in self.feature_names:
            features["dominant_frequency"] = self.fft.dominant_frequency(freqs, psd)

        # Fault characteristic frequency energies
        fault_energies = self.fft.fault_frequency_energy(
            psd, freqs, shaft_rpm=shaft_rpm
        )
        total_energy = psd.sum() + 1e-12

        for fault_name in ["BPFI", "BPFO", "BSF", "FTF"]:
            key = f"{fault_name.lower()}_energy"
            if key in self.feature_names:
                features[key] = fault_energies.get(fault_name, 0.0) / total_energy

        # Broadband energy ratios
        nyq = self.fs / 2.0
        if "high_freq_ratio" in self.feature_names:
            high_mask = freqs >= nyq * 0.5
            features["high_freq_ratio"] = float(
                psd[high_mask].sum() / total_energy
            )

        if "low_freq_ratio" in self.feature_names:
            low_mask = freqs <= nyq * 0.1
            features["low_freq_ratio"] = float(
                psd[low_mask].sum() / total_energy
            )

        return features

    def extract_batch(
        self,
        windows: np.ndarray,
        labels: np.ndarray = None,
        shaft_rpm: float = 1797,
    ) -> pd.DataFrame:
        """
        Extract features from all windows in a 2-D array.

        Parameters
        ----------
        windows  : np.ndarray, shape (n_windows, window_size)
        labels   : np.ndarray, optional
        shaft_rpm: float

        Returns
        -------
        pd.DataFrame
        """
        rows = []
        for i, w in enumerate(windows):
            row = self.extract(w, shaft_rpm=shaft_rpm)
            if labels is not None:
                row["label"] = int(labels[i])
            rows.append(row)

        df = pd.DataFrame(rows)
        logger.debug(
            f"Extracted {len(self.feature_names)} frequency-domain features "
            f"from {len(windows)} windows."
        )
        return df
