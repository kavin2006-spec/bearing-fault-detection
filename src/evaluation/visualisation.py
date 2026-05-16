"""
Visualisation Module
=====================
All project figures with consistent styling, saved at publication quality.

Every plot function:
  - Accepts an `ax` parameter (draw on existing axis) or creates its own figure
  - Saves to reports/figures/ when save_path is provided
  - Uses project colour palette from config

Usage
-----
    from src.evaluation.visualisation import Visualiser
    viz = Visualiser(save_dir="reports/figures")
    viz.plot_time_domain(signal, fs=12000, title="Normal bearing")
    viz.plot_kurtosis_comparison(results_dict)
    viz.plot_roc_comparison(model_results)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Project colour palette
PALETTE = {
    "normal":     "#2196F3",  # blue
    "inner_race": "#F44336",  # red
    "outer_race": "#FF9800",  # orange
    "ball":       "#4CAF50",  # green
    "highlight":  "#9C27B0",  # purple
    "neutral":    "#607D8B",  # grey
}

MODEL_COLOURS = {
    "Isolation Forest": "#E91E63",
    "Autoencoder":      "#2196F3",
    "Gradient Boosting":"#4CAF50",
}


class Visualiser:
    """
    Centralised visualisation with consistent styling.

    Parameters
    ----------
    save_dir : str or Path
        Directory to save figures.
    dpi : int
        Figure DPI for saved files.
    style : str
        Matplotlib style sheet.
    """

    def __init__(
        self,
        save_dir: str = "reports/figures",
        dpi: int = 150,
        style: str = "seaborn-v0_8-whitegrid",
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

        try:
            plt.style.use(style)
        except Exception:
            plt.style.use("default")

        plt.rcParams.update({
            "font.family":      "sans-serif",
            "font.size":        11,
            "axes.titlesize":   13,
            "axes.labelsize":   11,
            "figure.titlesize": 14,
            "lines.linewidth":  1.5,
            "axes.grid":        True,
            "grid.alpha":       0.4,
        })

    # ------------------------------------------------------------------
    # Time domain
    # ------------------------------------------------------------------

    def plot_time_domain(
        self,
        signals: Dict[str, np.ndarray],
        fs: int = 12000,
        n_samples: int = 4096,
        title: str = "Vibration Signals — Time Domain",
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot multiple vibration signals side-by-side.

        Parameters
        ----------
        signals : dict {label: signal_array}
        fs : int
        n_samples : int — number of samples to display
        """
        n = len(signals)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
        if n == 1:
            axes = [axes]

        for ax, (label, sig) in zip(axes, signals.items()):
            t = np.arange(min(n_samples, len(sig))) / fs * 1000  # ms
            ax.plot(t, sig[:len(t)], color=PALETTE.get(label, PALETTE["neutral"]),
                    linewidth=0.8, alpha=0.9)
            ax.set_title(label.replace("_", " ").title())
            ax.set_xlabel("Time (ms)")
            ax.set_ylabel("Amplitude (g)" if ax == axes[0] else "")

        fig.suptitle(title, fontweight="bold")
        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    # ------------------------------------------------------------------
    # FFT / Frequency domain
    # ------------------------------------------------------------------

    def plot_spectrum(
        self,
        freqs: np.ndarray,
        spectrum: np.ndarray,
        fault_freqs: Optional[Dict[str, float]] = None,
        title: str = "Amplitude Spectrum",
        max_freq_hz: Optional[float] = None,
        ax: Optional[plt.Axes] = None,
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot amplitude spectrum with optional fault frequency markers.

        Parameters
        ----------
        fault_freqs : dict {name: frequency_hz}
            Draws vertical lines at fault frequencies and harmonics.
        """
        standalone = ax is None
        if standalone:
            fig, ax = plt.subplots(figsize=(12, 4))
        else:
            fig = ax.get_figure()

        if max_freq_hz:
            mask = freqs <= max_freq_hz
            freqs, spectrum = freqs[mask], spectrum[mask]

        ax.plot(freqs, spectrum, color=PALETTE["neutral"], linewidth=0.7, alpha=0.9)

        if fault_freqs:
            colours = list(PALETTE.values())
            for i, (name, freq) in enumerate(fault_freqs.items()):
                c = colours[i % len(colours)]
                for h in range(1, 6):  # 5 harmonics
                    ax.axvline(freq * h, color=c, linestyle="--",
                               alpha=0.6, linewidth=0.9,
                               label=f"{name}" if h == 1 else None)
            ax.legend(loc="upper right", fontsize=9)

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Amplitude")
        ax.set_title(title)

        if standalone:
            plt.tight_layout()
            self._save(fig, save_name)
        return fig

    # ------------------------------------------------------------------
    # Envelope analysis
    # ------------------------------------------------------------------

    def plot_envelope_pipeline(
        self,
        raw_signal: np.ndarray,
        filtered_signal: np.ndarray,
        envelope: np.ndarray,
        env_freqs: np.ndarray,
        env_spectrum: np.ndarray,
        fs: int = 12000,
        fault_freqs: Optional[Dict[str, float]] = None,
        title: str = "Envelope Analysis Pipeline",
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        4-panel figure showing the full envelope analysis pipeline:
        raw → filtered → envelope → envelope spectrum.
        """
        fig = plt.figure(figsize=(14, 9))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

        n_show = min(2048, len(raw_signal))
        t = np.arange(n_show) / fs * 1000  # ms

        # Panel 1: Raw signal
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(t, raw_signal[:n_show], color=PALETTE["neutral"], linewidth=0.7)
        ax1.set_title("(1) Raw Signal")
        ax1.set_xlabel("Time (ms)")
        ax1.set_ylabel("Amplitude (g)")

        # Panel 2: Bandpass filtered
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(t, filtered_signal[:n_show], color=PALETTE["inner_race"], linewidth=0.7)
        ax2.set_title("(2) Bandpass Filtered (Resonance Band)")
        ax2.set_xlabel("Time (ms)")
        ax2.set_ylabel("Amplitude (g)")

        # Panel 3: Envelope
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(t, filtered_signal[:n_show], color=PALETTE["inner_race"],
                 linewidth=0.5, alpha=0.5, label="Filtered")
        ax3.plot(t, envelope[:n_show], color=PALETTE["outer_race"],
                 linewidth=1.2, label="Envelope")
        ax3.set_title("(3) Hilbert Envelope")
        ax3.set_xlabel("Time (ms)")
        ax3.set_ylabel("Amplitude")
        ax3.legend(loc="upper right", fontsize=9)

        # Panel 4: Envelope spectrum
        ax4 = fig.add_subplot(gs[1, 1])
        max_env_freq = min(1000, env_freqs.max())  # show up to 1 kHz
        mask = env_freqs <= max_env_freq
        ax4.plot(env_freqs[mask], env_spectrum[mask],
                 color=PALETTE["ball"], linewidth=0.9)

        if fault_freqs:
            for name, freq in fault_freqs.items():
                for h in range(1, 4):
                    ax4.axvline(freq * h, color=PALETTE["highlight"],
                                linestyle="--", alpha=0.7, linewidth=1.0,
                                label=name if h == 1 else None)
            ax4.legend(loc="upper right", fontsize=9)

        ax4.set_title("(4) Envelope Spectrum")
        ax4.set_xlabel("Frequency (Hz)")
        ax4.set_ylabel("Amplitude")

        fig.suptitle(title, fontweight="bold", fontsize=13)
        self._save(fig, save_name)
        return fig

    # ------------------------------------------------------------------
    # THE KEY FIGURE: Kurtosis study
    # ------------------------------------------------------------------

    def plot_kurtosis_study(
        self,
        kurtosis_data: pd.DataFrame,
        save_name: str = "kurtosis_study.png",
    ) -> plt.Figure:
        """
        The flagship figure: 2×2 grid showing raw vs envelope kurtosis
        at 12 kHz and 48 kHz for each fault class.

        Demonstrates that raw kurtosis fails at high sampling rates while
        envelope kurtosis remains reliable.

        Parameters
        ----------
        kurtosis_data : pd.DataFrame with columns:
            fault_type, sampling_rate_hz, kurtosis_raw, kurtosis_envelope
        """
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=False)
        fig.suptitle(
            "Kurtosis Study: Raw vs Envelope Kurtosis at 12 kHz and 48 kHz\n"
            "Key finding: Raw kurtosis fails at high sampling rates; "
            "envelope kurtosis remains reliable.",
            fontweight="bold", fontsize=12
        )

        fault_order = ["normal", "inner_race", "outer_race", "ball"]
        colours = [PALETTE[f] for f in fault_order]
        labels = [f.replace("_", "\n").title() for f in fault_order]

        configs = [
            (0, 0, 12000, "kurtosis_raw",      "Raw Kurtosis @ 12 kHz"),
            (0, 1, 48000, "kurtosis_raw",      "Raw Kurtosis @ 48 kHz ⚠️ (fails here)"),
            (1, 0, 12000, "kurtosis_envelope", "Envelope Kurtosis @ 12 kHz"),
            (1, 1, 48000, "kurtosis_envelope", "Envelope Kurtosis @ 48 kHz ✓"),
        ]

        for row, col, fs, metric, panel_title in configs:
            ax = axes[row, col]
            df_fs = kurtosis_data[kurtosis_data["sampling_rate_hz"] == fs]

            vals = [
                df_fs[df_fs["fault_type"] == ft][metric].values
                for ft in fault_order
            ]
            # Handle missing data
            vals_clean = [v if len(v) > 0 else np.array([0.0]) for v in vals]

            bp = ax.boxplot(
                vals_clean,
                patch_artist=True,
                notch=False,
                widths=0.6,
            )
            for patch, c in zip(bp["boxes"], colours):
                patch.set_facecolor(c)
                patch.set_alpha(0.7)

            ax.set_xticklabels(labels, fontsize=9)
            ax.set_title(panel_title, fontsize=11)
            ax.set_ylabel("Kurtosis (Fisher)")
            ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)

            # Annotate the failure case
            if fs == 48000 and metric == "kurtosis_raw":
                ax.set_facecolor("#fff3e0")  # light orange — warning

        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    # ------------------------------------------------------------------
    # Model evaluation figures
    # ------------------------------------------------------------------

    def plot_roc_comparison(
        self,
        model_results: Dict[str, dict],
        title: str = "ROC Curves — Model Comparison",
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot ROC curves for all models on one axis.

        Parameters
        ----------
        model_results : {model_name: {fpr_curve, tpr_curve, roc_auc}}
        """
        fig, ax = plt.subplots(figsize=(7, 7))

        for name, r in model_results.items():
            colour = MODEL_COLOURS.get(name, PALETTE["neutral"])
            auc = r.get("roc_auc", float("nan"))
            ax.plot(
                r["fpr_curve"], r["tpr_curve"],
                color=colour, linewidth=2.0,
                label=f"{name} (AUC = {auc:.4f})"
            )

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)

        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str],
        model_name: str = "Model",
        normalise: bool = True,
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """Plot a normalised confusion matrix heatmap."""
        if normalise:
            cm_plot = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            fmt = ".2%"
        else:
            cm_plot = cm
            fmt = "d"

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            cm_plot, annot=True, fmt=fmt,
            cmap="Blues", ax=ax,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5, linecolor="white",
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — {model_name}", fontweight="bold")
        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    def plot_feature_importances(
        self,
        importances_df: pd.DataFrame,
        top_n: int = 15,
        title: str = "Feature Importances (Gradient Boosting)",
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        Horizontal bar chart of top feature importances.
        Colour-codes bars by feature group (time / freq / envelope).
        """
        df = importances_df.head(top_n).copy()

        def _group_colour(name):
            if name.startswith("env_"):
                return PALETTE["inner_race"]
            elif any(name.startswith(p) for p in ("spectral", "bpfi_e", "bpfo_e", "bsf_e", "dominant")):
                return PALETTE["normal"]
            return PALETTE["neutral"]

        df["colour"] = df["feature"].apply(_group_colour)

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(
            df["feature"][::-1],
            df["importance"][::-1],
            color=df["colour"][::-1],
            alpha=0.85,
            edgecolor="white",
        )
        ax.set_xlabel("Feature Importance")
        ax.set_title(title, fontweight="bold")

        # Legend for groups
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=PALETTE["inner_race"], label="Envelope features"),
            Patch(facecolor=PALETTE["normal"],     label="Frequency features"),
            Patch(facecolor=PALETTE["neutral"],    label="Time-domain features"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=9)
        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    def plot_bootstrap_violin(
        self,
        bootstrap_results: List[dict],
        metric: str = "roc_auc",
        title: Optional[str] = None,
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        Violin plot of bootstrap metric distributions across models.
        Shows uncertainty in model performance estimates.
        """
        dist_key = f"{metric}_dist"
        models = [r["model"] for r in bootstrap_results if dist_key in r]
        dists  = [r[dist_key][~np.isnan(r[dist_key])] for r in bootstrap_results
                  if dist_key in r]

        if not models:
            logger.warning(f"No bootstrap distributions found for metric '{metric}'")
            return None

        fig, ax = plt.subplots(figsize=(8, 5))
        parts = ax.violinplot(dists, positions=range(len(models)),
                              showmedians=True, showextrema=True)

        for i, (pc, model_name) in enumerate(zip(parts["bodies"], models)):
            colour = MODEL_COLOURS.get(model_name, PALETTE["neutral"])
            pc.set_facecolor(colour)
            pc.set_alpha(0.7)

        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=10)
        ax.set_ylabel(metric.replace("_", " ").upper())
        ax.set_title(
            title or f"Bootstrap Distribution of {metric.upper()} (n={len(dists[0])} iterations)",
            fontweight="bold"
        )

        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    def plot_detection_latency(
        self,
        latency_df: pd.DataFrame,
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        Box plot of detection latency (in milliseconds) per fault type,
        grouped by model.
        """
        fig, ax = plt.subplots(figsize=(10, 5))
        fault_types = latency_df["fault_type"].unique()

        sns.boxplot(
            data=latency_df[latency_df["latency_ms"] >= 0],
            x="fault_type", y="latency_ms",
            hue="model" if "model" in latency_df.columns else None,
            palette=list(MODEL_COLOURS.values()),
            ax=ax,
        )
        ax.set_xlabel("Fault Type")
        ax.set_ylabel("Detection Latency (ms)")
        ax.set_title("Detection Latency by Fault Type and Model", fontweight="bold")
        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    def plot_pca_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        title: str = "PCA Feature Space",
        save_name: Optional[str] = None,
    ) -> plt.Figure:
        """
        2-D PCA projection of feature space, coloured by class.
        Shows class separability before modelling.
        """
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        X_scaled = StandardScaler().fit_transform(X)
        pca = PCA(n_components=2, random_state=42)
        X_2d = pca.fit_transform(X_scaled)

        class_names = ["normal", "inner_race", "outer_race", "ball"]
        fig, ax = plt.subplots(figsize=(8, 7))

        for label, name in enumerate(class_names):
            mask = y == label
            if not mask.any():
                continue
            ax.scatter(
                X_2d[mask, 0], X_2d[mask, 1],
                c=PALETTE.get(name, PALETTE["neutral"]),
                label=name.replace("_", " ").title(),
                alpha=0.6, s=15, edgecolors="none",
            )

        var_explained = pca.explained_variance_ratio_
        ax.set_xlabel(f"PC1 ({var_explained[0]:.1%} variance)")
        ax.set_ylabel(f"PC2 ({var_explained[1]:.1%} variance)")
        ax.set_title(title, fontweight="bold")
        ax.legend(markerscale=2, loc="best")
        plt.tight_layout()
        self._save(fig, save_name)
        return fig

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _save(self, fig: plt.Figure, save_name: Optional[str]) -> None:
        if save_name:
            path = self.save_dir / save_name
            fig.savefig(str(path), dpi=self.dpi, bbox_inches="tight")
            logger.info(f"Figure saved: {path}")
