"""
Evaluation Metrics
==================
Centralised metric computation for all three models, supporting both:
  - Binary anomaly detection evaluation (IF, AE)
  - Multi-class fault classification evaluation (GBM)

Also computes detection latency and produces summary DataFrames suitable
for plotting and reporting.

Usage
-----
    from src.evaluation.metrics import ModelEvaluator
    ev = ModelEvaluator()

    # Binary (anomaly detection)
    results = ev.evaluate_binary(y_true_binary, y_scores, model_name="IF")

    # Multi-class
    results = ev.evaluate_multiclass(y_true, y_pred, y_proba, model_name="GBM")

    # Compare all models
    summary_df = ev.comparison_table(all_results)
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

logger = logging.getLogger(__name__)

CLASS_NAMES = ["normal", "inner_race", "outer_race", "ball"]


class ModelEvaluator:
    """Computes and stores evaluation results for all models."""

    def __init__(self):
        self._results: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Binary anomaly detection
    # ------------------------------------------------------------------

    def evaluate_binary(
        self,
        y_true_binary: np.ndarray,
        y_scores: np.ndarray,
        model_name: str = "model",
        threshold: Optional[float] = None,
    ) -> dict:
        """
        Evaluate a binary anomaly detector.

        Parameters
        ----------
        y_true_binary : np.ndarray — 0=normal, 1=anomaly (any fault)
        y_scores      : np.ndarray — anomaly scores (higher = more anomalous)
        model_name    : str
        threshold     : float, optional — if None, uses Youden's J statistic

        Returns
        -------
        dict with: roc_auc, avg_precision, f1, precision, recall,
                   accuracy, threshold, fpr_curve, tpr_curve, roc_data
        """
        # ROC curve
        fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores)
        roc_auc = float(roc_auc_score(y_true_binary, y_scores))
        avg_prec = float(average_precision_score(y_true_binary, y_scores))

        # Optimal threshold via Youden's J (maximises TPR - FPR)
        if threshold is None:
            j_scores = tpr - fpr
            best_idx = int(np.argmax(j_scores))
            threshold = float(thresholds[best_idx])

        y_pred = (y_scores >= threshold).astype(int)
        result = {
            "model":          model_name,
            "roc_auc":        roc_auc,
            "avg_precision":  avg_prec,
            "f1":             float(f1_score(y_true_binary, y_pred, zero_division=0)),
            "precision":      float(precision_score(y_true_binary, y_pred, zero_division=0)),
            "recall":         float(recall_score(y_true_binary, y_pred, zero_division=0)),
            "accuracy":       float(accuracy_score(y_true_binary, y_pred)),
            "threshold":      threshold,
            # Curve data for plotting
            "fpr_curve":      fpr,
            "tpr_curve":      tpr,
            "thresholds":     thresholds,
        }

        self._results[model_name] = result
        logger.info(
            f"{model_name}: AUC={roc_auc:.4f}, F1={result['f1']:.4f}, "
            f"AP={avg_prec:.4f}"
        )
        return result

    # ------------------------------------------------------------------
    # Multi-class fault classification
    # ------------------------------------------------------------------

    def evaluate_multiclass(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None,
        model_name: str = "model",
        class_names: List[str] = None,
    ) -> dict:
        """
        Evaluate a multi-class fault classifier.

        Parameters
        ----------
        y_true     : np.ndarray — integer class labels
        y_pred     : np.ndarray — predicted integer class labels
        y_proba    : np.ndarray, shape (n, n_classes), optional
        model_name : str
        class_names: list of str

        Returns
        -------
        dict with: accuracy, f1_macro, f1_weighted, roc_auc_ovr,
                   confusion_matrix, classification_report, per_class_f1
        """
        names = class_names or CLASS_NAMES

        acc = float(accuracy_score(y_true, y_pred))
        f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        f1_wt  = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true, y_pred,
            target_names=names[:len(np.unique(y_true))],
            output_dict=True,
            zero_division=0,
        )

        result = {
            "model":                  model_name,
            "accuracy":               acc,
            "f1_macro":               f1_mac,
            "f1_weighted":            f1_wt,
            "confusion_matrix":       cm,
            "classification_report":  report,
            "per_class_f1":           {
                names[i]: float(f1_score(y_true, y_pred, labels=[i], average="micro", zero_division=0))
                for i in np.unique(y_true)
            },
        }

        if y_proba is not None:
            try:
                result["roc_auc_ovr"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
                )
            except Exception:
                result["roc_auc_ovr"] = float("nan")

        self._results[model_name] = result
        logger.info(
            f"{model_name}: acc={acc:.4f}, f1_macro={f1_mac:.4f}"
        )
        return result

    # ------------------------------------------------------------------
    # Detection latency
    # ------------------------------------------------------------------

    def compute_latency_distribution(
        self,
        model,
        fault_windows_by_class: Dict[str, List[np.ndarray]],
        window_size: int = 4096,
        fs: int = 12000,
    ) -> pd.DataFrame:
        """
        Compute detection latency for each fault class.

        Slides sequentially through windows from each fault recording and
        records the first window that triggers an alarm.

        Parameters
        ----------
        model : fitted model with .detection_latency() method
        fault_windows_by_class : {fault_type: [windows_array, ...]}
        window_size : int
        fs : int

        Returns
        -------
        pd.DataFrame with columns: fault_type, latency_windows, latency_ms
        """
        rows = []
        samples_per_window = window_size
        ms_per_window = (samples_per_window / fs) * 1000

        for fault_type, windows_list in fault_windows_by_class.items():
            for windows in windows_list:
                latency = model.detection_latency(windows)
                rows.append({
                    "fault_type":     fault_type,
                    "latency_windows": latency,
                    "latency_ms":     latency * ms_per_window if latency >= 0 else -1,
                    "detected":       latency >= 0,
                })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Summary and comparison
    # ------------------------------------------------------------------

    def comparison_table(self, results: List[dict] = None) -> pd.DataFrame:
        """
        Create a side-by-side comparison table of all models.

        Parameters
        ----------
        results : list of result dicts (if None, uses stored results)

        Returns
        -------
        pd.DataFrame
        """
        rows = results or list(self._results.values())
        summary_rows = []
        for r in rows:
            row = {"model": r.get("model", "?")}
            for key in ["roc_auc", "avg_precision", "f1", "f1_macro",
                        "accuracy", "precision", "recall"]:
                if key in r:
                    row[key] = round(r[key], 4)
            summary_rows.append(row)
        return pd.DataFrame(summary_rows).set_index("model")

    def print_summary(self) -> None:
        """Print formatted comparison table to stdout."""
        df = self.comparison_table()
        print("\n" + "=" * 60)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 60)
        print(df.to_string())
        print("=" * 60 + "\n")
