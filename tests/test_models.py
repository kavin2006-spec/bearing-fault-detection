"""
Unit Tests — ML Models
========================
Tests for Isolation Forest, Autoencoder, and Gradient Boosting.
Uses synthetic data so no dataset download is required.

Run with: pytest tests/test_models.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
import tempfile
from pathlib import Path

from src.models.isolation_forest import IsolationForestDetector
from src.models.gradient_boosting import GradientBoostingClassifier


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_data():
    """
    Synthetic feature dataset: 4 classes, 20 features.
    Normal (class 0) clusters at origin; faults cluster further away.
    """
    rng = np.random.default_rng(42)
    n_per_class = 100
    n_features = 20

    # Normal: centred at origin
    X_normal = rng.normal(loc=0.0, scale=1.0, size=(n_per_class, n_features))

    # Inner race: shifted mean
    X_ir = rng.normal(loc=2.0, scale=1.0, size=(n_per_class, n_features))

    # Outer race: different direction
    X_or = rng.normal(loc=-2.0, scale=1.0, size=(n_per_class, n_features))

    # Ball: mixed
    X_ball = rng.normal(loc=1.5, scale=1.5, size=(n_per_class, n_features))

    X = np.vstack([X_normal, X_ir, X_or, X_ball]).astype(np.float32)
    y = np.array([0]*n_per_class + [1]*n_per_class + [2]*n_per_class + [3]*n_per_class,
                 dtype=np.int32)

    return X, y


@pytest.fixture
def normal_only_data(synthetic_data):
    X, y = synthetic_data
    return X[y == 0]


@pytest.fixture
def train_test(synthetic_data):
    from sklearn.model_selection import train_test_split
    X, y = synthetic_data
    return train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


# ---------------------------------------------------------------------------
# Isolation Forest tests
# ---------------------------------------------------------------------------

class TestIsolationForestDetector:

    def test_fit_predict_shape(self, normal_only_data, synthetic_data):
        X, y = synthetic_data
        model = IsolationForestDetector(n_estimators=50, random_state=42)
        model.fit(normal_only_data)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_anomaly_scores_shape(self, normal_only_data, synthetic_data):
        X, _ = synthetic_data
        model = IsolationForestDetector(n_estimators=50)
        model.fit(normal_only_data)
        scores = model.anomaly_scores(X)
        assert scores.shape == (len(X),)

    def test_anomaly_probability_range(self, normal_only_data, synthetic_data):
        X, _ = synthetic_data
        model = IsolationForestDetector(n_estimators=50)
        model.fit(normal_only_data)
        proba = model.anomaly_probability(X)
        assert np.all(proba >= 0) and np.all(proba <= 1)

    def test_normal_scores_lower_than_fault(self, normal_only_data, synthetic_data):
        """Normal samples should have lower anomaly scores than faults on average."""
        X, y = synthetic_data
        model = IsolationForestDetector(n_estimators=100, random_state=42)
        model.fit(normal_only_data)
        scores = model.anomaly_scores(X)
        mean_normal = scores[y == 0].mean()
        mean_fault  = scores[y != 0].mean()
        assert mean_normal < mean_fault, (
            f"Normal mean score ({mean_normal:.4f}) should be < "
            f"fault mean ({mean_fault:.4f})"
        )

    def test_binary_labels(self, synthetic_data):
        _, y = synthetic_data
        model = IsolationForestDetector()
        y_bin = model.binary_labels(y)
        assert set(np.unique(y_bin)) == {0, 1}
        assert (y_bin[y == 0] == 0).all()
        assert (y_bin[y != 0] == 1).all()

    def test_raises_before_fit(self, synthetic_data):
        X, _ = synthetic_data
        model = IsolationForestDetector()
        with pytest.raises(RuntimeError):
            model.predict(X)

    def test_save_load(self, normal_only_data, synthetic_data, tmp_path):
        X, _ = synthetic_data
        model = IsolationForestDetector(n_estimators=50)
        model.fit(normal_only_data)
        scores_before = model.anomaly_scores(X)

        save_path = tmp_path / "if_test.pkl"
        model.save(str(save_path))

        loaded = IsolationForestDetector.load(str(save_path))
        scores_after = loaded.anomaly_scores(X)
        np.testing.assert_allclose(scores_before, scores_after, rtol=1e-5)

    def test_detection_latency_returns_int(self, normal_only_data):
        """Detection latency should return an integer index."""
        rng = np.random.default_rng(0)
        X_fault = rng.normal(loc=3.0, scale=1.0, size=(30, normal_only_data.shape[1]))
        model = IsolationForestDetector(n_estimators=50)
        model.fit(normal_only_data)
        latency = model.detection_latency(
            X_fault,
            threshold_percentile=95,
            X_normal_ref=normal_only_data
        )
        assert isinstance(latency, int)


# ---------------------------------------------------------------------------
# Gradient Boosting tests
# ---------------------------------------------------------------------------

class TestGradientBoostingClassifier:

    def test_fit_predict_shape(self, train_test):
        X_tr, X_te, y_tr, y_te = train_test
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=50)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (len(X_te),)

    def test_predict_classes_valid(self, train_test):
        X_tr, X_te, y_tr, y_te = train_test
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=50)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert set(np.unique(preds)).issubset({0, 1, 2, 3})

    def test_predict_proba_shape(self, train_test):
        X_tr, X_te, y_tr, y_te = train_test
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=50)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (len(X_te), 4)

    def test_predict_proba_sums_to_one(self, train_test):
        X_tr, X_te, y_tr, y_te = train_test
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=50)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(len(X_te)), atol=1e-5)

    def test_anomaly_probability_range(self, train_test):
        X_tr, X_te, y_tr, y_te = train_test
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=50)
        clf.fit(X_tr, y_tr)
        scores = clf.anomaly_probability(X_te)
        assert np.all(scores >= 0) and np.all(scores <= 1)

    def test_feature_importances_shape(self, train_test):
        X_tr, X_te, y_tr, y_te = train_test
        n_features = X_tr.shape[1]
        feature_names = [f"feat_{i}" for i in range(n_features)]
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=50)
        clf.fit(X_tr, y_tr, feature_names=feature_names)
        imp_df = clf.feature_importances(feature_names)
        assert len(imp_df) == n_features
        assert 'feature' in imp_df.columns
        assert 'importance' in imp_df.columns
        assert imp_df['importance'].sum() > 0

    def test_accuracy_above_chance(self, train_test):
        """On well-separated synthetic data, accuracy should be well above 25% (chance)."""
        X_tr, X_te, y_tr, y_te = train_test
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=100, random_state=42)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        accuracy = (preds == y_te).mean()
        assert accuracy > 0.7, f"Accuracy {accuracy:.3f} below expected threshold"

    def test_raises_before_fit(self, train_test):
        _, X_te, _, _ = train_test
        clf = GradientBoostingClassifier(n_classes=4)
        with pytest.raises(RuntimeError):
            clf.predict(X_te)

    def test_save_load(self, train_test, tmp_path):
        X_tr, X_te, y_tr, y_te = train_test
        clf = GradientBoostingClassifier(n_classes=4, n_estimators=50)
        clf.fit(X_tr, y_tr)
        preds_before = clf.predict(X_te)

        save_path = tmp_path / "gbm_test.pkl"
        clf.save(str(save_path))

        loaded = GradientBoostingClassifier.load(str(save_path))
        preds_after = loaded.predict(X_te)
        np.testing.assert_array_equal(preds_before, preds_after)


# ---------------------------------------------------------------------------
# Autoencoder tests (if PyTorch available)
# ---------------------------------------------------------------------------

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not installed")
class TestBearingAutoencoder:

    def _make_data(self, n=100, n_features=20, seed=0):
        rng = np.random.default_rng(seed)
        return rng.normal(size=(n, n_features)).astype(np.float32)

    def test_fit_runs(self):
        from src.models.autoencoder import BearingAutoencoder
        X_normal = self._make_data(n=80)
        model = BearingAutoencoder(
            input_dim=20,
            encoder_dims=[16, 8],
            latent_dim=4,
            epochs=5,
            batch_size=16
        )
        model.fit(X_normal, verbose=False)
        assert model.is_fitted

    def test_reconstruction_error_shape(self):
        from src.models.autoencoder import BearingAutoencoder
        X_normal = self._make_data(n=80)
        X_test   = self._make_data(n=20, seed=1)
        model = BearingAutoencoder(
            input_dim=20, encoder_dims=[16, 8], latent_dim=4,
            epochs=5, batch_size=16
        )
        model.fit(X_normal, verbose=False)
        errors = model.reconstruction_error(X_test)
        assert errors.shape == (len(X_test),)
        assert np.all(errors >= 0)

    def test_anomaly_probability_range(self):
        from src.models.autoencoder import BearingAutoencoder
        X_normal = self._make_data(n=80)
        X_test   = self._make_data(n=20, seed=2)
        model = BearingAutoencoder(
            input_dim=20, encoder_dims=[16, 8], latent_dim=4,
            epochs=5, batch_size=16
        )
        model.fit(X_normal, verbose=False)
        proba = model.anomaly_probability(X_test)
        assert np.all(proba >= 0) and np.all(proba <= 1)

    def test_higher_error_for_ood_data(self):
        from src.models.autoencoder import BearingAutoencoder
        rng = np.random.default_rng(3)
        X_normal = rng.normal(loc=0.0, scale=1.0, size=(200, 20)).astype(np.float32)
        X_ood    = rng.normal(loc=5.0, scale=1.0, size=(50, 20)).astype(np.float32)

        model = BearingAutoencoder(
            input_dim=20, encoder_dims=[32, 16], latent_dim=8,
            epochs=30, batch_size=32
        )
        model.fit(X_normal, verbose=False)

        err_normal = model.reconstruction_error(X_normal).mean()
        err_ood    = model.reconstruction_error(X_ood).mean()
        assert err_ood > err_normal, (
            f"OOD error ({err_ood:.4f}) should exceed normal ({err_normal:.4f})"
        )

    def test_encode_shape(self):
        from src.models.autoencoder import BearingAutoencoder
        X = self._make_data(n=30)
        model = BearingAutoencoder(
            input_dim=20, encoder_dims=[16, 8], latent_dim=4,
            epochs=3, batch_size=16
        )
        model.fit(X, verbose=False)
        z = model.encode(X)
        assert z.shape == (len(X), 4)
