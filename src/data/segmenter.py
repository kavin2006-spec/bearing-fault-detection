"""
Signal Segmenter
================
Converts long raw vibration signals into fixed-length overlapping windows
suitable for feature extraction and ML.

Windowing strategy
------------------
We use a Hann window applied before FFT to reduce spectral leakage.
Overlap of 50% is the standard tradeoff between segment count and
independence. For a 12 kHz signal with window_size=4096:
    - each window covers 4096/12000 ≈ 0.34 s
    - 50% overlap gives one new window every 0.17 s

Usage
-----
    from src.data.segmenter import Segmenter
    seg = Segmenter(window_size=4096, overlap=0.5)
    windows, labels = seg.segment_signal(signal, label=1)
    X, y = seg.segment_dataset(signals_dict)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


class Segmenter:
    """
    Segment vibration signals into overlapping windows.

    Parameters
    ----------
    window_size : int
        Number of samples per window. Use powers of 2 (e.g. 4096).
    overlap : float
        Fractional overlap between consecutive windows [0, 1).
    window_function : str
        Scipy window function name ('hann', 'hamming', 'boxcar', etc.).
        Applied to each segment before FFT-based analyses.
    normalise : bool
        If True, subtract mean and divide by std within each window.
    """

    def __init__(
        self,
        window_size: int = 4096,
        overlap: float = 0.5,
        window_function: str = "hann",
        normalise: bool = True,
    ):
        self.window_size = window_size
        self.overlap = overlap
        self.window_function = window_function
        self.normalise = normalise

        self.step = int(window_size * (1 - overlap))
        self._window = self._build_window()

        logger.info(
            f"Segmenter: window={window_size}, overlap={overlap:.0%}, "
            f"step={self.step}, function={window_function}"
        )

    @classmethod
    def from_config(cls, config_path: str = "configs/config.yaml") -> "Segmenter":
        """Construct Segmenter from project config YAML."""
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        s = cfg["signal"]
        return cls(
            window_size=s["window_size"],
            overlap=s["window_overlap"],
            window_function=s["window_function"],
        )

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def segment_signal(
        self,
        signal: np.ndarray,
        label: int = -1,
        metadata: Optional[dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment a single 1-D signal into windows.

        Parameters
        ----------
        signal : np.ndarray, shape (N,)
        label : int
            Class label applied to all windows from this signal.
        metadata : dict, optional
            Ignored here; passed through for book-keeping at higher level.

        Returns
        -------
        windows : np.ndarray, shape (n_windows, window_size)
        labels  : np.ndarray, shape (n_windows,)
        """
        signal = np.asarray(signal, dtype=np.float64).ravel()
        n = len(signal)

        starts = np.arange(0, n - self.window_size + 1, self.step)
        windows = np.stack([signal[s : s + self.window_size] for s in starts])

        if self.normalise:
            mu = windows.mean(axis=1, keepdims=True)
            sd = windows.std(axis=1, keepdims=True)
            sd = np.where(sd < 1e-12, 1.0, sd)
            windows = (windows - mu) / sd

        labels = np.full(len(windows), label, dtype=np.int32)
        logger.debug(f"Segmented signal of {n:,} samples → {len(windows)} windows")
        return windows, labels

    def segment_dataset(
        self,
        signals_dict: Dict[str, dict],
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Segment all signals in a loaded dataset dict.

        Parameters
        ----------
        signals_dict : dict
            As returned by CWRULoader.load_all():
            { stem: { 'signal', 'label', 'fault_type', ... } }

        Returns
        -------
        X : np.ndarray, shape (total_windows, window_size)
        y : np.ndarray, shape (total_windows,)
        meta_df : pd.DataFrame
            One row per window with stem, fault_type, fault_diameter, load.
        """

        all_windows = []
        all_labels = []
        meta_rows = []

        for stem, d in signals_dict.items():
            windows, labels = self.segment_signal(
                d["signal"], label=d.get("label", -1)
            )
            all_windows.append(windows)
            all_labels.append(labels)
            for _ in range(len(windows)):
                meta_rows.append({
                    "stem":           stem,
                    "fault_type":     d.get("fault_type", "unknown"),
                    "fault_diameter": d.get("fault_diameter", 0.0),
                    "load":           d.get("load", -1),
                    "fs":             d.get("fs", 12000),
                })

        X = np.concatenate(all_windows, axis=0)
        y = np.concatenate(all_labels, axis=0)
        meta_df = pd.DataFrame(meta_rows)

        logger.info(
            f"Segmented {len(signals_dict)} signals → "
            f"X shape {X.shape}, label distribution: {dict(zip(*np.unique(y, return_counts=True)))}"
        )
        return X, y, meta_df

    def get_windowed_signal(self, signal: np.ndarray) -> np.ndarray:
        """
        Return raw (un-normalised) windowed segments with the window
        function applied — ready for FFT.

        Returns
        -------
        np.ndarray, shape (n_windows, window_size)
        """
        signal = np.asarray(signal, dtype=np.float64).ravel()
        starts = np.arange(0, len(signal) - self.window_size + 1, self.step)
        windows = np.stack([
            signal[s : s + self.window_size] * self._window for s in starts
        ])
        return windows

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_window(self) -> np.ndarray:
        from scipy.signal import get_window
        try:
            return get_window(self.window_function, self.window_size)
        except Exception:
            logger.warning(
                f"Unknown window function '{self.window_function}', defaulting to Hann."
            )
            return get_window("hann", self.window_size)

    @property
    def windows_per_second(self) -> Dict[int, float]:
        """Return expected windows per second for common sampling rates."""
        return {fs: fs / self.step for fs in [12000, 48000]}