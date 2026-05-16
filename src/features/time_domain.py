"""
Time-Domain Feature Extraction
================================
Statistical features computed directly from raw (or detrended) vibration
windows, without any frequency-domain transformation.

Features included
-----------------
  rms            : Energy content — most basic health indicator
  peak           : Maximum absolute amplitude
  crest_factor   : peak / RMS — sensitive to impulsive events
  kurtosis_raw   : 4th standardised moment — THE feature whose failure
                   at high sampling rates motivates envelope analysis
  skewness       : 3rd standardised moment — asymmetry of distribution
  shape_factor   : RMS / mean absolute — normalised energy measure
  impulse_factor : peak / mean absolute — similar to crest but uses mean
  clearance_factor: peak / (mean of sqrt of absolute values)²
  variance       : spread of amplitudes
  peak_to_peak   : max - min amplitude

Note on raw kurtosis at high sampling rates
-------------------------------------------
At 48 kHz, a healthy bearing signal contains many high-frequency
micro-transients from surface roughness, lubrication dynamics, and
structural damping. These naturally produce high kurtosis even without
any fault. Raw kurtosis therefore becomes an unreliable fault indicator
at high sampling rates — this is the key limitation we demonstrate.

Usage
-----
    from src.features.time_domain import TimeDomainFeatures
    tdf = TimeDomainFeatures()
    features = tdf.extract(window)          # dict
    df = tdf.extract_batch(windows_array)   # DataFrame
"""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as scipy_kurtosis, skew as scipy_skew

logger = logging.getLogger(__name__)


class TimeDomainFeatures:
    """
    Extracts time-domain statistical features from vibration windows.

    Parameters
    ----------
    feature_names : list of str, optional
        Subset of features to compute. Computes all by default.
    """

    ALL_FEATURES = [
        "rms",
        "peak",
        "peak_to_peak",
        "variance",
        "crest_factor",
        "shape_factor",
        "impulse_factor",
        "clearance_factor",
        "kurtosis_raw",
        "skewness",
    ]

    def __init__(self, feature_names: List[str] = None):
        self.feature_names = feature_names or self.ALL_FEATURES

    def extract(self, window: np.ndarray) -> Dict[str, float]:
        """
        Extract all time-domain features from a single window.

        Parameters
        ----------
        window : np.ndarray, shape (N,)

        Returns
        -------
        dict of feature_name → float
        """
        x = np.asarray(window, dtype=np.float64).ravel()
        features = {}

        if "rms" in self.feature_names:
            features["rms"] = float(np.sqrt(np.mean(x ** 2)))

        if "peak" in self.feature_names:
            features["peak"] = float(np.max(np.abs(x)))

        if "peak_to_peak" in self.feature_names:
            features["peak_to_peak"] = float(x.max() - x.min())

        if "variance" in self.feature_names:
            features["variance"] = float(np.var(x))

        rms = features.get("rms", float(np.sqrt(np.mean(x ** 2))))
        peak = features.get("peak", float(np.max(np.abs(x))))
        mean_abs = float(np.mean(np.abs(x)))
        mean_sqrt_abs = float(np.mean(np.sqrt(np.abs(x)))) ** 2

        if "crest_factor" in self.feature_names:
            features["crest_factor"] = peak / rms if rms > 1e-12 else 0.0

        if "shape_factor" in self.feature_names:
            features["shape_factor"] = rms / mean_abs if mean_abs > 1e-12 else 0.0

        if "impulse_factor" in self.feature_names:
            features["impulse_factor"] = (
                peak / mean_abs if mean_abs > 1e-12 else 0.0
            )

        if "clearance_factor" in self.feature_names:
            features["clearance_factor"] = (
                peak / mean_sqrt_abs if mean_sqrt_abs > 1e-12 else 0.0
            )

        if "kurtosis_raw" in self.feature_names:
            # Fisher definition: Gaussian distribution → 0
            # Impulsive signal → positive values
            # NOTE: This is the feature that fails at high sampling rates
            features["kurtosis_raw"] = float(scipy_kurtosis(x, fisher=True))

        if "skewness" in self.feature_names:
            features["skewness"] = float(scipy_skew(x))

        return features

    def extract_batch(
        self, windows: np.ndarray, labels: np.ndarray = None
    ) -> pd.DataFrame:
        """
        Extract features from all windows in a 2-D array.

        Parameters
        ----------
        windows : np.ndarray, shape (n_windows, window_size)
        labels  : np.ndarray, shape (n_windows,), optional

        Returns
        -------
        pd.DataFrame, shape (n_windows, n_features [+ label])
        """
        rows = []
        for i, w in enumerate(windows):
            row = self.extract(w)
            if labels is not None:
                row["label"] = int(labels[i])
            rows.append(row)

        df = pd.DataFrame(rows)
        logger.debug(
            f"Extracted {len(self.feature_names)} time-domain features "
            f"from {len(windows)} windows."
        )
        return df

    @staticmethod
    def kurtosis_vs_sampling_rate_summary(
        signals_by_rate: Dict[int, Dict[str, np.ndarray]]
    ) -> pd.DataFrame:
        """
        Utility for the kurtosis study: compute raw kurtosis for healthy
        and faulty signals at multiple sampling rates.

        Parameters
        ----------
        signals_by_rate : dict
            { sampling_rate: { 'normal': signal, 'inner_race': signal, ... } }

        Returns
        -------
        pd.DataFrame with columns: fs, fault_type, kurtosis_raw
        """
        rows = []
        for fs, class_signals in signals_by_rate.items():
            for fault_type, signal in class_signals.items():
                kurt = float(scipy_kurtosis(
                    np.asarray(signal, dtype=np.float64), fisher=True
                ))
                rows.append({
                    "sampling_rate_hz": fs,
                    "fault_type":       fault_type,
                    "kurtosis_raw":     kurt,
                })
        return pd.DataFrame(rows)
