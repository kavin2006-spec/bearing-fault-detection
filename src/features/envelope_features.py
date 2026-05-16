"""
Envelope Feature Extraction
=============================
Features derived from the amplitude envelope of the bandpass-filtered signal.
These are the most discriminative features for bearing fault detection.

Pipeline for each window:
  1. Bandpass filter (isolate resonance band)
  2. Hilbert transform → analytic signal
  3. |analytic signal| → envelope
  4. Compute statistical features of envelope
  5. FFT of envelope → envelope spectrum
  6. Extract peaks at fault characteristic frequencies

Usage
-----
    from src.features.envelope_features import EnvelopeFeatures
    from src.signal.filtering import BandpassFilter

    bp = BandpassFilter(low_hz=3000, high_hz=8000, fs=12000)
    ef = EnvelopeFeatures(fs=12000, bandpass_filter=bp)
    features = ef.extract(window, shaft_rpm=1797)
    df = ef.extract_batch(windows, labels, shaft_rpm=1797)
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.signal.envelope import EnvelopeAnalyser
from src.signal.filtering import BandpassFilter

logger = logging.getLogger(__name__)


class EnvelopeFeatures:
    """
    Extracts envelope-domain features from vibration windows.

    Applies bandpass filtering internally before envelope analysis,
    so raw (preprocessed) windows can be passed directly.

    Parameters
    ----------
    fs : int
        Sampling frequency in Hz.
    bandpass_filter : BandpassFilter, optional
        If None, constructs one from default config.
    feature_names : list of str, optional
    """

    ALL_FEATURES = [
        "env_mean",
        "env_std",
        "env_rms",
        "env_peak",
        "env_kurtosis",
        "env_skewness",
        "env_crest_factor",
        "env_shape_factor",
        "env_bpfi_peak",
        "env_bpfo_peak",
        "env_bsf_peak",
        "env_ftf_peak",
    ]

    def __init__(
        self,
        fs: int = 12000,
        bandpass_filter: Optional[BandpassFilter] = None,
        feature_names: List[str] = None,
    ):
        self.fs = fs
        self.feature_names = feature_names or self.ALL_FEATURES

        if bandpass_filter is None:
            # Default resonance band — override via from_config()
            try:
                self.bp = BandpassFilter.from_config(fs=fs)
            except Exception:
                self.bp = BandpassFilter(low_hz=2000, high_hz=5500, fs=fs)
        else:
            self.bp = bandpass_filter

        self.ea = EnvelopeAnalyser(fs=fs)

    @classmethod
    def from_config(
        cls, config_path: str = "configs/config.yaml", fs: int = 12000
    ) -> "EnvelopeFeatures":
        bp = BandpassFilter.from_config(config_path=config_path, fs=fs)
        return cls(fs=fs, bandpass_filter=bp)

    # ------------------------------------------------------------------

    def extract(
        self,
        window: np.ndarray,
        shaft_rpm: float = 1797,
    ) -> Dict[str, float]:
        """
        Extract envelope features from a single window.

        Parameters
        ----------
        window    : np.ndarray, shape (N,)  — raw or preprocessed window
        shaft_rpm : float

        Returns
        -------
        dict of feature_name → float
        """
        # Step 1: Bandpass filter
        filtered = self.bp.apply(window)

        # Step 2-4: Envelope statistics
        stat_features = self.ea.envelope_statistics(filtered)

        # Step 5: Envelope spectrum peaks at fault frequencies
        spec_features = self.ea.envelope_spectrum_features(
            filtered, shaft_rpm=shaft_rpm
        )

        # Merge and filter to requested features
        all_features = {**stat_features, **spec_features}
        return {k: v for k, v in all_features.items() if k in self.feature_names}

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
            f"Extracted {len(self.feature_names)} envelope features "
            f"from {len(windows)} windows."
        )
        return df

    def kurtosis_comparison(
        self,
        signal_raw: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute both raw kurtosis and envelope kurtosis for a single signal.
        Used in the kurtosis study notebook.

        Returns
        -------
        dict: {
            'kurtosis_raw': float,
            'kurtosis_envelope': float,
            'ratio': float  (envelope_kurt / raw_kurt)
        }
        """
        from scipy.stats import kurtosis as scipy_kurtosis

        raw_kurt = float(scipy_kurtosis(signal_raw, fisher=True))
        filtered = self.bp.apply(signal_raw)
        env_kurt = self.ea.envelope_kurtosis(filtered)
        ratio = env_kurt / raw_kurt if abs(raw_kurt) > 1e-6 else float("nan")

        return {
            "kurtosis_raw":      raw_kurt,
            "kurtosis_envelope": env_kurt,
            "ratio":             ratio,
        }
