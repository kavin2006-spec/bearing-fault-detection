"""
Unified Feature Extraction Pipeline
=====================================
Combines time-domain, frequency-domain, and envelope features into a
single feature matrix. This is the main entry point used by notebooks
and model training scripts.

Usage
-----
    from src.features.feature_pipeline import FeaturePipeline

    pipeline = FeaturePipeline(fs=12000)
    X, feature_names = pipeline.fit_transform(windows, labels, shaft_rpm=1797)
    pipeline.save("data/features/features.npz")

    # Later:
    X, y, feature_names = FeaturePipeline.load("data/features/features.npz")
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.features.time_domain import TimeDomainFeatures
from src.features.frequency_domain import FrequencyDomainFeatures
from src.features.envelope_features import EnvelopeFeatures
from src.signal.filtering import BandpassFilter
from src.signal.preprocessing import preprocess_windows

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """
    End-to-end feature extraction pipeline.

    Applies preprocessing → time-domain → frequency-domain → envelope
    features to each window, returning a single feature matrix.

    Parameters
    ----------
    fs : int
        Sampling frequency.
    config_path : str
        Path to project config YAML.
    include_time : bool
        Include time-domain features.
    include_freq : bool
        Include frequency-domain features.
    include_envelope : bool
        Include envelope features (recommended — most discriminative).
    """

    def __init__(
        self,
        fs: int = 12000,
        config_path: str = "configs/config.yaml",
        include_time: bool = True,
        include_freq: bool = True,
        include_envelope: bool = True,
    ):
        self.fs = fs
        self.config_path = config_path
        self.include_time = include_time
        self.include_freq = include_freq
        self.include_envelope = include_envelope

        self._tdf = TimeDomainFeatures() if include_time else None
        self._fdf = FrequencyDomainFeatures(fs=fs) if include_freq else None
        self._ef = (
            EnvelopeFeatures.from_config(config_path=config_path, fs=fs)
            if include_envelope
            else None
        )

        self.feature_names_: Optional[List[str]] = None
        logger.info(
            f"FeaturePipeline: fs={fs}, time={include_time}, "
            f"freq={include_freq}, envelope={include_envelope}"
        )

    # ------------------------------------------------------------------

    def extract_single(
        self, window: np.ndarray, shaft_rpm: float = 1797
    ) -> Dict[str, float]:
        """Extract all features from a single window."""
        features = {}
        if self._tdf:
            features.update(self._tdf.extract(window))
        if self._fdf:
            features.update(self._fdf.extract(window, shaft_rpm=shaft_rpm))
        if self._ef:
            features.update(self._ef.extract(window, shaft_rpm=shaft_rpm))
        return features

    def fit_transform(
        self,
        windows: np.ndarray,
        labels: np.ndarray,
        shaft_rpm: float = 1797,
        preprocess: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Extract features from all windows.

        Parameters
        ----------
        windows   : np.ndarray, shape (n_windows, window_size)
        labels    : np.ndarray, shape (n_windows,)
        shaft_rpm : float
        preprocess: bool — apply DC removal and detrending

        Returns
        -------
        X             : np.ndarray, shape (n_windows, n_features)
        y             : np.ndarray, shape (n_windows,)
        feature_names : List[str]
        """
        if preprocess:
            windows = preprocess_windows(windows)

        rows = []
        for w in tqdm(windows, desc="Extracting features", unit="win"):
            rows.append(self.extract_single(w, shaft_rpm=shaft_rpm))

        df = pd.DataFrame(rows)
        self.feature_names_ = list(df.columns)
        X = df.values.astype(np.float32)
        y = labels.astype(np.int32)

        logger.info(
            f"Feature matrix: {X.shape[0]} windows × {X.shape[1]} features. "
            f"Label distribution: {dict(zip(*np.unique(y, return_counts=True)))}"
        )
        return X, y, self.feature_names_

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(
        self,
        path: str,
        X: np.ndarray,
        y: np.ndarray,
        meta_df: Optional[pd.DataFrame] = None,
    ) -> None:
        """Save feature matrix, labels, and feature names to .npz."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {
            "X":             X,
            "y":             y,
            "feature_names": np.array(self.feature_names_ or []),
        }
        if meta_df is not None:
            # Store as structured array
            save_dict["meta_fault_type"] = meta_df["fault_type"].values.astype(str)
            save_dict["meta_load"] = meta_df["load"].values
            save_dict["meta_fs"] = meta_df["fs"].values

        np.savez(str(path), **save_dict)
        logger.info(f"Features saved to {path}")

    @staticmethod
    def load(path: str) -> Tuple[np.ndarray, np.ndarray, List[str], Optional[pd.DataFrame]]:
        """
        Load saved feature matrix.

        Returns
        -------
        X, y, feature_names, meta_df (or None)
        """
        data = np.load(path, allow_pickle=True)
        X = data["X"]
        y = data["y"]
        feature_names = list(data["feature_names"])

        meta_df = None
        if "meta_fault_type" in data:
            meta_df = pd.DataFrame({
                "fault_type": data["meta_fault_type"],
                "load":       data["meta_load"],
                "fs":         data["meta_fs"],
            })

        logger.info(f"Loaded features from {path}: X={X.shape}, y={y.shape}")
        return X, y, feature_names, meta_df

    # ------------------------------------------------------------------
    # Ablation helpers
    # ------------------------------------------------------------------

    def feature_groups(self) -> Dict[str, List[str]]:
        """Return feature names grouped by type, for ablation studies."""
        if self.feature_names_ is None:
            raise RuntimeError("Call fit_transform first.")
        groups = {
            "time_domain": [],
            "frequency_domain": [],
            "envelope": [],
        }
        time_prefixes = ("rms", "peak", "var", "kurt", "skew", "crest", "shape",
                         "impulse", "clear")
        freq_prefixes = ("spectral", "dominant", "bpfi_e", "bpfo_e", "bsf_e",
                         "ftf_e", "high_f", "low_f")
        for name in self.feature_names_:
            if name.startswith("env_"):
                groups["envelope"].append(name)
            elif any(name.startswith(p) for p in freq_prefixes):
                groups["frequency_domain"].append(name)
            else:
                groups["time_domain"].append(name)
        return groups
