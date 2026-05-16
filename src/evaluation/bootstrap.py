"""
Monte Carlo Bootstrap Evaluation
==================================
Estimates confidence intervals on all key metrics by repeatedly
resampling the test set with replacement.

Why this matters
----------------
A single train/test split gives a point estimate of performance.
Bootstrapping quantifies uncertainty: "our model's AUC is 0.94 ± 0.02
(95% CI)" is far more informative than "AUC = 0.94".

For a portfolio project this demonstrates statistical rigour that
separates academic-quality work from tutorial notebooks.

Usage
-----
    from src.evaluation.bootstrap import BootstrapEvaluator
    bs = BootstrapEvaluator(n_iterations=1000, ci_level=0.95)
    results = bs.evaluate_binary(y_true, y_scores, model_name="IF")
    bs.summary_table([results_if, results_ae, results_gbm])
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    average_precision_score,
)

logger = logging.getLogger(__name__)


class BootstrapEvaluator:
    """
    Bootstrap confidence interval estimator for classifier metrics.

    Parameters
    ----------
    n_iterations : int
        Number of bootstrap resamples (1000 is standard).
    ci_level : float
        Confidence interval level (0.95 for 95% CI).
    random_state : int
    """

    def __init__(
        self,
        n_iterations: int = 1000,
        ci_level: float = 0.95,
        random_state: int = 42,
    ):
        self.n_iterations = n_iterations
        self.ci_level = ci_level
        self.rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------

    def bootstrap_metric(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        metric_fn: Callable,
        **metric_kwargs,
    ) -> Tuple[float, float, float, np.ndarray]:
        """
        Bootstrap a single scalar metric.

        Parameters
        ----------
        y_true    : np.ndarray
        y_scores  : np.ndarray
        metric_fn : callable — takes (y_true, y_scores, **kwargs) → float
        **metric_kwargs : passed to metric_fn

        Returns
        -------
        (point_estimate, ci_lower, ci_upper, bootstrap_samples)
        """
        n = len(y_true)
        samples = np.empty(self.n_iterations)

        for i in range(self.n_iterations):
            idx = self.rng.integers(0, n, size=n)
            y_t = y_true[idx]
            y_s = y_scores[idx]

            # Skip resamples with only one class (metric undefined)
            if len(np.unique(y_t)) < 2:
                samples[i] = float("nan")
                continue

            try:
                samples[i] = float(metric_fn(y_t, y_s, **metric_kwargs))
            except Exception:
                samples[i] = float("nan")

        valid = samples[~np.isnan(samples)]
        alpha = (1 - self.ci_level) / 2
        ci_lower = float(np.percentile(valid, alpha * 100))
        ci_upper = float(np.percentile(valid, (1 - alpha) * 100))
        point = float(metric_fn(y_true, y_scores, **metric_kwargs))

        return point, ci_lower, ci_upper, samples

    # ------------------------------------------------------------------
    # Binary anomaly detection
    # ------------------------------------------------------------------

    def evaluate_binary(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        threshold: Optional[float] = None,
        model_name: str = "model",
    ) -> dict:
        """
        Bootstrap all binary classification metrics.

        Parameters
        ----------
        y_true    : np.ndarray — binary (0=normal, 1=anomaly)
        y_scores  : np.ndarray — anomaly scores
        threshold : float, optional — for binary predictions
        model_name: str

        Returns
        -------
        dict with point estimates, CI bounds, and bootstrap distributions
        for: roc_auc, avg_precision, f1, accuracy
        """
        logger.info(
            f"Bootstrapping {model_name} ({self.n_iterations} iterations)..."
        )

        # Set threshold for binary metrics
        if threshold is None:
            from sklearn.metrics import roc_curve
            fpr, tpr, thrs = roc_curve(y_true, y_scores)
            j = tpr - fpr
            threshold = float(thrs[np.argmax(j)])

        y_pred = (y_scores >= threshold).astype(int)

        results = {"model": model_name, "threshold": threshold}

        # AUC-ROC
        auc, auc_lo, auc_hi, auc_dist = self.bootstrap_metric(
            y_true, y_scores, roc_auc_score
        )
        results.update({
            "roc_auc":        auc,
            "roc_auc_ci_lo":  auc_lo,
            "roc_auc_ci_hi":  auc_hi,
            "roc_auc_dist":   auc_dist,
        })

        # Average Precision
        ap, ap_lo, ap_hi, ap_dist = self.bootstrap_metric(
            y_true, y_scores, average_precision_score
        )
        results.update({
            "avg_precision":       ap,
            "avg_precision_ci_lo": ap_lo,
            "avg_precision_ci_hi": ap_hi,
            "avg_precision_dist":  ap_dist,
        })

        # F1 (needs binary predictions, not scores)
        def _f1(y_t, y_s):
            y_p = (y_s >= threshold).astype(int)
            return f1_score(y_t, y_p, zero_division=0)

        f1, f1_lo, f1_hi, f1_dist = self.bootstrap_metric(y_true, y_scores, _f1)
        results.update({
            "f1":        f1,
            "f1_ci_lo":  f1_lo,
            "f1_ci_hi":  f1_hi,
            "f1_dist":   f1_dist,
        })

        logger.info(
            f"{model_name} bootstrap complete: "
            f"AUC={auc:.4f} [{auc_lo:.4f}, {auc_hi:.4f}], "
            f"F1={f1:.4f} [{f1_lo:.4f}, {f1_hi:.4f}]"
        )
        return results

    # ------------------------------------------------------------------
    # Multi-class
    # ------------------------------------------------------------------

    def evaluate_multiclass(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        model_name: str = "model",
    ) -> dict:
        """
        Bootstrap multi-class AUC and macro-F1.

        Parameters
        ----------
        y_true  : np.ndarray — integer labels
        y_proba : np.ndarray, shape (n, n_classes)
        model_name : str
        """
        logger.info(f"Bootstrapping multiclass {model_name}...")

        def _auc_ovr(y_t, y_s):
            return roc_auc_score(y_t, y_s, multi_class="ovr", average="macro")

        def _f1_macro(y_t, y_s):
            y_p = np.argmax(y_s, axis=1) if y_s.ndim > 1 else y_s
            return f1_score(y_t, y_p, average="macro", zero_division=0)

        results = {"model": model_name}

        # Bootstrap AUC-OVR
        n = len(y_true)
        auc_samples = np.empty(self.n_iterations)
        f1_samples = np.empty(self.n_iterations)

        for i in range(self.n_iterations):
            idx = self.rng.integers(0, n, size=n)
            y_t = y_true[idx]
            y_s = y_proba[idx]
            if len(np.unique(y_t)) < 2:
                auc_samples[i] = float("nan")
                f1_samples[i] = float("nan")
                continue
            try:
                auc_samples[i] = _auc_ovr(y_t, y_s)
                f1_samples[i] = _f1_macro(y_t, y_s)
            except Exception:
                auc_samples[i] = float("nan")
                f1_samples[i] = float("nan")

        alpha = (1 - self.ci_level) / 2
        for name, samp in [("roc_auc_ovr", auc_samples), ("f1_macro", f1_samples)]:
            valid = samp[~np.isnan(samp)]
            results[name] = float(np.nanmean(samp))
            results[f"{name}_ci_lo"] = float(np.percentile(valid, alpha * 100))
            results[f"{name}_ci_hi"] = float(np.percentile(valid, (1 - alpha) * 100))
            results[f"{name}_dist"] = samp

        return results

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------

    def summary_table(self, results_list: List[dict]) -> pd.DataFrame:
        """
        Format bootstrap results as a publication-ready table.

        Returns
        -------
        pd.DataFrame with mean and 95% CI for each metric, each model.
        """
        rows = []
        for r in results_list:
            row = {"model": r.get("model", "?")}
            for metric in ["roc_auc", "avg_precision", "f1", "roc_auc_ovr", "f1_macro"]:
                if metric in r:
                    lo = r.get(f"{metric}_ci_lo", float("nan"))
                    hi = r.get(f"{metric}_ci_hi", float("nan"))
                    row[metric] = f"{r[metric]:.4f}"
                    row[f"{metric}_95ci"] = f"[{lo:.4f}, {hi:.4f}]"
            rows.append(row)
        return pd.DataFrame(rows).set_index("model")

    def print_summary(self, results_list: List[dict]) -> None:
        df = self.summary_table(results_list)
        print("\n" + "=" * 70)
        print(f"BOOTSTRAP EVALUATION SUMMARY ({self.n_iterations} iterations, "
              f"{self.ci_level*100:.0f}% CI)")
        print("=" * 70)
        print(df.to_string())
        print("=" * 70 + "\n")
