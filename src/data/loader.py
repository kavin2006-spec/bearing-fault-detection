"""
CWRU Bearing Dataset Loader
============================
Loads .mat files from the Case Western Reserve University bearing dataset.

CWRU file naming convention:
  {fault_location}{fault_diameter}_{load}.mat
  e.g. IR007_0.mat  = Inner Race, 0.007" fault, load 0 HP
       OR007_0.mat  = Outer Race, 0.007" fault, load 0 HP
       B007_0.mat   = Ball fault, 0.007" fault, load 0 HP
       Normal_0.mat = Normal (healthy), load 0 HP

Each .mat file contains multiple keys. The vibration signal keys follow
a pattern like:
  X097_DE_time  (drive-end accelerometer, 12 kHz)
  X097_FE_time  (fan-end accelerometer, 12 kHz)
  X097_BA_time  (base accelerometer, 12 kHz)
  X097RPM       (shaft RPM)

Usage
-----
    from src.data.loader import CWRULoader
    loader = CWRULoader(data_dir="data/raw")
    signals = loader.load_all()
    df_meta = loader.get_metadata_table()
"""

import os
import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# File → metadata mapping
# Populated from CWRU documentation. Each entry maps a filename stem to its
# fault type, fault diameter, load, and nominal sampling rate.
# ---------------------------------------------------------------------------

CWRU_FILE_METADATA = {
    # --- Normal (healthy) ---
    "Normal_0": dict(fault_type="normal", fault_diameter=0.0, load=0, fs=12000),
    "Normal_1": dict(fault_type="normal", fault_diameter=0.0, load=1, fs=12000),
    "Normal_2": dict(fault_type="normal", fault_diameter=0.0, load=2, fs=12000),
    "Normal_3": dict(fault_type="normal", fault_diameter=0.0, load=3, fs=12000),

    # --- Inner Race faults, 12 kHz ---
    "IR007_0":  dict(fault_type="inner_race", fault_diameter=0.007, load=0, fs=12000),
    "IR007_1":  dict(fault_type="inner_race", fault_diameter=0.007, load=1, fs=12000),
    "IR007_2":  dict(fault_type="inner_race", fault_diameter=0.007, load=2, fs=12000),
    "IR007_3":  dict(fault_type="inner_race", fault_diameter=0.007, load=3, fs=12000),
    "IR014_0":  dict(fault_type="inner_race", fault_diameter=0.014, load=0, fs=12000),
    "IR014_1":  dict(fault_type="inner_race", fault_diameter=0.014, load=1, fs=12000),
    "IR014_2":  dict(fault_type="inner_race", fault_diameter=0.014, load=2, fs=12000),
    "IR014_3":  dict(fault_type="inner_race", fault_diameter=0.014, load=3, fs=12000),
    "IR021_0":  dict(fault_type="inner_race", fault_diameter=0.021, load=0, fs=12000),
    "IR021_1":  dict(fault_type="inner_race", fault_diameter=0.021, load=1, fs=12000),
    "IR021_2":  dict(fault_type="inner_race", fault_diameter=0.021, load=2, fs=12000),
    "IR021_3":  dict(fault_type="inner_race", fault_diameter=0.021, load=3, fs=12000),
    "IR028_0":  dict(fault_type="inner_race", fault_diameter=0.028, load=0, fs=12000),
    "IR028_1":  dict(fault_type="inner_race", fault_diameter=0.028, load=1, fs=12000),
    "IR028_2":  dict(fault_type="inner_race", fault_diameter=0.028, load=2, fs=12000),
    "IR028_3":  dict(fault_type="inner_race", fault_diameter=0.028, load=3, fs=12000),

    # --- Outer Race faults @ 6 o'clock (centred in load zone) ---
    "OR007@6_0": dict(fault_type="outer_race", fault_diameter=0.007, load=0, fs=12000),
    "OR007@6_1": dict(fault_type="outer_race", fault_diameter=0.007, load=1, fs=12000),
    "OR007@6_2": dict(fault_type="outer_race", fault_diameter=0.007, load=2, fs=12000),
    "OR007@6_3": dict(fault_type="outer_race", fault_diameter=0.007, load=3, fs=12000),
    "OR014@6_0": dict(fault_type="outer_race", fault_diameter=0.014, load=0, fs=12000),
    "OR014@6_1": dict(fault_type="outer_race", fault_diameter=0.014, load=1, fs=12000),
    "OR014@6_2": dict(fault_type="outer_race", fault_diameter=0.014, load=2, fs=12000),
    "OR014@6_3": dict(fault_type="outer_race", fault_diameter=0.014, load=3, fs=12000),
    "OR021@6_0": dict(fault_type="outer_race", fault_diameter=0.021, load=0, fs=12000),
    "OR021@6_1": dict(fault_type="outer_race", fault_diameter=0.021, load=1, fs=12000),
    "OR021@6_2": dict(fault_type="outer_race", fault_diameter=0.021, load=2, fs=12000),
    "OR021@6_3": dict(fault_type="outer_race", fault_diameter=0.021, load=3, fs=12000),

    # --- Outer Race faults @ 3 o'clock (orthogonal to load zone) ---
    "OR007@3_0": dict(fault_type="outer_race", fault_diameter=0.007, load=0, fs=12000),
    "OR007@3_1": dict(fault_type="outer_race", fault_diameter=0.007, load=1, fs=12000),
    "OR007@3_2": dict(fault_type="outer_race", fault_diameter=0.007, load=2, fs=12000),
    "OR007@3_3": dict(fault_type="outer_race", fault_diameter=0.007, load=3, fs=12000),
    "OR021@3_0": dict(fault_type="outer_race", fault_diameter=0.021, load=0, fs=12000),
    "OR021@3_1": dict(fault_type="outer_race", fault_diameter=0.021, load=1, fs=12000),
    "OR021@3_2": dict(fault_type="outer_race", fault_diameter=0.021, load=2, fs=12000),
    "OR021@3_3": dict(fault_type="outer_race", fault_diameter=0.021, load=3, fs=12000),

    # --- Outer Race faults @ 12 o'clock (opposite to load zone) ---
    "OR007@12_0": dict(fault_type="outer_race", fault_diameter=0.007, load=0, fs=12000),
    "OR007@12_1": dict(fault_type="outer_race", fault_diameter=0.007, load=1, fs=12000),
    "OR007@12_2": dict(fault_type="outer_race", fault_diameter=0.007, load=2, fs=12000),
    "OR007@12_3": dict(fault_type="outer_race", fault_diameter=0.007, load=3, fs=12000),
    "OR021@12_0": dict(fault_type="outer_race", fault_diameter=0.021, load=0, fs=12000),
    "OR021@12_1": dict(fault_type="outer_race", fault_diameter=0.021, load=1, fs=12000),
    "OR021@12_2": dict(fault_type="outer_race", fault_diameter=0.021, load=2, fs=12000),
    "OR021@12_3": dict(fault_type="outer_race", fault_diameter=0.021, load=3, fs=12000),

    # --- Ball faults, 12 kHz ---
    "B007_0":   dict(fault_type="ball", fault_diameter=0.007, load=0, fs=12000),
    "B007_1":   dict(fault_type="ball", fault_diameter=0.007, load=1, fs=12000),
    "B007_2":   dict(fault_type="ball", fault_diameter=0.007, load=2, fs=12000),
    "B007_3":   dict(fault_type="ball", fault_diameter=0.007, load=3, fs=12000),
    "B014_0":   dict(fault_type="ball", fault_diameter=0.014, load=0, fs=12000),
    "B014_1":   dict(fault_type="ball", fault_diameter=0.014, load=1, fs=12000),
    "B014_2":   dict(fault_type="ball", fault_diameter=0.014, load=2, fs=12000),
    "B014_3":   dict(fault_type="ball", fault_diameter=0.014, load=3, fs=12000),
    "B021_0":   dict(fault_type="ball", fault_diameter=0.021, load=0, fs=12000),
    "B021_1":   dict(fault_type="ball", fault_diameter=0.021, load=1, fs=12000),
    "B021_2":   dict(fault_type="ball", fault_diameter=0.021, load=2, fs=12000),
    "B021_3":   dict(fault_type="ball", fault_diameter=0.021, load=3, fs=12000),
    "B028_0":   dict(fault_type="ball", fault_diameter=0.028, load=0, fs=12000),
    "B028_1":   dict(fault_type="ball", fault_diameter=0.028, load=1, fs=12000),
    "B028_2":   dict(fault_type="ball", fault_diameter=0.028, load=2, fs=12000),
    "B028_3":   dict(fault_type="ball", fault_diameter=0.028, load=3, fs=12000),

    # --- 48 kHz files (place in data/raw/48k/ subfolder when needed) ---
    "IR007_0_48k":   dict(fault_type="inner_race", fault_diameter=0.007, load=0, fs=48000),
    "IR014_0_48k":   dict(fault_type="inner_race", fault_diameter=0.014, load=0, fs=48000),
    "IR021_0_48k":   dict(fault_type="inner_race", fault_diameter=0.021, load=0, fs=48000),
    "Normal_0_48k":  dict(fault_type="normal",     fault_diameter=0.0,   load=0, fs=48000),
    "OR007@6_0_48k": dict(fault_type="outer_race", fault_diameter=0.007, load=0, fs=48000),
    "B007_0_48k":    dict(fault_type="ball",        fault_diameter=0.007, load=0, fs=48000),
}

LABEL_MAP = {"normal": 0, "inner_race": 1, "outer_race": 2, "ball": 3}


class CWRULoader:
    """
    Loads and parses CWRU bearing dataset .mat files.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing downloaded .mat files.
    config_path : str or Path, optional
        Path to project config.yaml. Defaults to configs/config.yaml.
    sensor : str
        Which accelerometer to use: 'DE' (drive-end), 'FE' (fan-end).
        Drive-end is standard for most analyses.
    """

    def __init__(
        self,
        data_dir: str = "data/raw",
        config_path: str = "configs/config.yaml",
        sensor: str = "DE",
    ):
        self.data_dir = Path(data_dir)
        self.sensor = sensor.upper()
        self._signals: Dict[str, dict] = {}

        # Load project config if present
        config_path = Path(config_path)
        if config_path.exists():
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}

        logger.info(f"CWRULoader initialised. data_dir={self.data_dir}, sensor={self.sensor}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_file(self, filepath: str | Path) -> dict:
        """
        Load a single .mat file and return a structured dict.

        Returns
        -------
        dict with keys:
            signal      : np.ndarray, 1-D vibration time series
            fs          : int, sampling rate (Hz)
            fault_type  : str
            fault_diameter : float (inches)
            load        : int (HP)
            label       : int (0=normal, 1=IR, 2=OR, 3=ball)
            rpm         : float or None
            filename    : str
        """
        filepath = Path(filepath)
        stem = filepath.stem

        # Get metadata from lookup table (fall back to parsing filename)
        meta = CWRU_FILE_METADATA.get(stem, self._parse_filename(stem))

        try:
            mat = sio.loadmat(str(filepath))
        except Exception:
            # Newer CWRU files saved as HDF5 (.mat v7.3)
            import h5py
            mat = self._load_hdf5_mat(filepath)

        signal, rpm = self._extract_signal(mat)

        result = {
            "signal":         signal,
            "fs":             meta.get("fs", 12000),
            "fault_type":     meta.get("fault_type", "unknown"),
            "fault_diameter": meta.get("fault_diameter", 0.0),
            "load":           meta.get("load", -1),
            "label":          LABEL_MAP.get(meta.get("fault_type", "unknown"), -1),
            "rpm":            rpm,
            "filename":       filepath.name,
        }
        logger.info(
            f"Loaded {filepath.name}: fault={result['fault_type']}, "
            f"fs={result['fs']} Hz, n_samples={len(signal):,}"
        )
        return result

    def load_all(self, pattern: str = "*.mat") -> Dict[str, dict]:
        """
        Load all .mat files found in data_dir matching pattern.

        Returns
        -------
        dict mapping filename stem → signal dict (as returned by load_file)
        """
        mat_files = sorted(self.data_dir.glob(pattern))
        if not mat_files:
            raise FileNotFoundError(
                f"No .mat files found in {self.data_dir}. "
                "Have you downloaded the CWRU dataset? See data/raw/DOWNLOAD_INSTRUCTIONS.md"
            )

        self._signals = {}
        for f in mat_files:
            try:
                self._signals[f.stem] = self.load_file(f)
            except Exception as e:
                logger.warning(f"Could not load {f.name}: {e}")

        logger.info(f"Loaded {len(self._signals)} files from {self.data_dir}")
        return self._signals

    def get_metadata_table(self) -> pd.DataFrame:
        """Return a DataFrame summarising all loaded files."""
        if not self._signals:
            raise RuntimeError("No signals loaded yet. Call load_all() first.")
        rows = []
        for stem, d in self._signals.items():
            rows.append({
                "stem":           stem,
                "filename":       d["filename"],
                "fault_type":     d["fault_type"],
                "fault_diameter": d["fault_diameter"],
                "load":           d["load"],
                "label":          d["label"],
                "fs":             d["fs"],
                "n_samples":      len(d["signal"]),
                "duration_s":     len(d["signal"]) / d["fs"],
                "rpm":            d["rpm"],
            })
        return pd.DataFrame(rows).sort_values(["fault_type", "fault_diameter", "load"])

    def get_signals_by_class(self) -> Dict[str, List[np.ndarray]]:
        """Return signals grouped by fault type."""
        groups: Dict[str, List] = {k: [] for k in LABEL_MAP}
        for d in self._signals.values():
            ft = d["fault_type"]
            if ft in groups:
                groups[ft].append(d["signal"])
        return groups

    def get_kurtosis_study_signals(self) -> dict:
        """
        Return the specific signals needed for the kurtosis study:
        normal and inner_race fault at both 12 kHz and 48 kHz.
        """
        result = {}
        for stem, d in self._signals.items():
            if d["fault_type"] in ("normal", "inner_race"):
                key = f"{d['fault_type']}_{d['fs']}Hz"
                if key not in result:
                    result[key] = d
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_signal(self, mat: dict) -> Tuple[np.ndarray, Optional[float]]:
        """Extract the vibration signal array from a loaded .mat dict."""
        signal = None
        rpm = None

        for key in mat:
            if key.startswith("_"):
                continue
            key_upper = key.upper()

            # Look for RPM
            if "RPM" in key_upper:
                try:
                    rpm = float(np.array(mat[key]).ravel()[0])
                except Exception:
                    pass

            # Look for the correct sensor channel
            if f"_{self.sensor}_TIME" in key_upper or f"_{self.sensor}TIME" in key_upper:
                signal = np.array(mat[key]).ravel().astype(np.float64)

        # Fallback: take the largest numeric array
        if signal is None:
            for key in mat:
                if key.startswith("_"):
                    continue
                arr = np.array(mat[key])
                if arr.ndim >= 1 and arr.size > 1000:
                    candidate = arr.ravel().astype(np.float64)
                    if signal is None or len(candidate) > len(signal):
                        signal = candidate
            if signal is not None:
                logger.warning(
                    f"Could not find '{self.sensor}' channel key — "
                    "fell back to largest array in file."
                )

        if signal is None:
            raise ValueError("No usable vibration signal found in .mat file.")

        return signal, rpm

    def _load_hdf5_mat(self, filepath: Path) -> dict:
        """Load a MATLAB v7.3 .mat file (HDF5 format) via h5py."""
        import h5py
        result = {}
        with h5py.File(str(filepath), "r") as f:
            for key in f.keys():
                try:
                    result[key] = np.array(f[key])
                except Exception:
                    pass
        return result

    def _parse_filename(self, stem: str) -> dict:
        """
        Fallback: infer metadata from filename stem when not in lookup table.
        Handles patterns like IR007_0, OR014@6_2, B021_3, Normal_0.
        """
        stem_upper = stem.upper()
        meta = {"fault_diameter": 0.0, "load": -1, "fs": 12000}

        if "NORMAL" in stem_upper:
            meta["fault_type"] = "normal"
        elif stem_upper.startswith("IR"):
            meta["fault_type"] = "inner_race"
        elif stem_upper.startswith("OR"):
            meta["fault_type"] = "outer_race"
        elif stem_upper.startswith("B"):
            meta["fault_type"] = "ball"
        else:
            meta["fault_type"] = "unknown"

        # Extract fault diameter (3-digit number like 007, 014, 021)
        diam_match = re.search(r"(\d{3})", stem)
        if diam_match:
            meta["fault_diameter"] = int(diam_match.group(1)) / 1000.0

        # Extract load (single digit after underscore)
        load_match = re.search(r"_(\d)$", stem)
        if load_match:
            meta["load"] = int(load_match.group(1))

        # 48 kHz flag
        if "48K" in stem_upper or "48000" in stem:
            meta["fs"] = 48000

        return meta