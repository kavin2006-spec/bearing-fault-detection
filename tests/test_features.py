"""
Unit Tests — Feature Extraction
=================================
Tests for time-domain, frequency-domain, and envelope features,
plus the unified FeaturePipeline.

Run with: pytest tests/test_features.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import pytest

from src.features.time_domain import TimeDomainFeatures
from src.features.frequency_domain import FrequencyDomainFeatures
from src.features.envelope_features import EnvelopeFeatures
from src.signal.filtering import BandpassFilter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def window_4096():
    rng = np.random.default_rng(7)
    return rng.standard_normal(4096)


@pytest.fixture
def windows_batch():
    rng = np.random.default_rng(8)
    return rng.standard_normal((20, 4096))


@pytest.fixture
def labels_batch():
    return np.array([0]*5 + [1]*5 + [2]*5 + [3]*5, dtype=np.int32)


# ---------------------------------------------------------------------------
# Time-domain features
# ---------------------------------------------------------------------------

class TestTimeDomainFeatures:

    def test_extract_returns_all_features(self, window_4096):
        tdf = TimeDomainFeatures()
        feats = tdf.extract(window_4096)
        for name in TimeDomainFeatures.ALL_FEATURES:
            assert name in feats, f"Missing feature: {name}"

    def test_all_values_finite(self, window_4096):
        tdf = TimeDomainFeatures()
        feats = tdf.extract(window_4096)
        for name, val in feats.items():
            assert np.isfinite(val), f"Feature {name} is not finite: {val}"

    def test_rms_positive(self, window_4096):
        tdf = TimeDomainFeatures()
        assert tdf.extract(window_4096)['rms'] > 0

    def test_kurtosis_raw_gaussian_near_zero(self):
        """Kurtosis of Gaussian noise should be near 0 (Fisher definition)."""
        rng = np.random.default_rng(42)
        signal = rng.standard_normal(10000)
        tdf = TimeDomainFeatures()
        kurt = tdf.extract(signal)['kurtosis_raw']
        assert abs(kurt) < 0.5, f"Gaussian kurtosis should be ~0, got {kurt:.3f}"

    def test_crest_factor_sine(self):
        """Crest factor of pure sine = sqrt(2)."""
        t = np.linspace(0, 1, 4096, endpoint=False)
        sine = np.sin(2 * np.pi * 100 * t)
        tdf = TimeDomainFeatures()
        cf = tdf.extract(sine)['crest_factor']
        assert abs(cf - np.sqrt(2)) < 0.05

    def test_batch_shape(self, windows_batch, labels_batch):
        tdf = TimeDomainFeatures()
        df = tdf.extract_batch(windows_batch, labels=labels_batch)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(windows_batch)
        assert 'label' in df.columns

    def test_subset_features(self, window_4096):
        tdf = TimeDomainFeatures(feature_names=['rms', 'kurtosis_raw'])
        feats = tdf.extract(window_4096)
        assert set(feats.keys()) == {'rms', 'kurtosis_raw'}

    def test_constant_signal_handled(self):
        """Constant signal should not raise errors (zero division guard)."""
        constant = np.ones(4096)
        tdf = TimeDomainFeatures()
        feats = tdf.extract(constant)
        assert np.isfinite(feats['rms'])


# ---------------------------------------------------------------------------
# Frequency-domain features
# ---------------------------------------------------------------------------

class TestFrequencyDomainFeatures:

    def test_extract_returns_all_features(self, window_4096):
        fdf = FrequencyDomainFeatures(fs=12000)
        feats = fdf.extract(window_4096)
        for name in FrequencyDomainFeatures.ALL_FEATURES:
            assert name in feats, f"Missing feature: {name}"

    def test_all_values_finite(self, window_4096):
        fdf = FrequencyDomainFeatures(fs=12000)
        feats = fdf.extract(window_4096)
        for name, val in feats.items():
            assert np.isfinite(val), f"Feature {name} = {val}"

    def test_spectral_entropy_in_range(self, window_4096):
        fdf = FrequencyDomainFeatures(fs=12000)
        entropy = fdf.extract(window_4096)['spectral_entropy']
        assert 0.0 <= entropy <= 1.0

    def test_energy_ratios_non_negative(self, window_4096):
        fdf = FrequencyDomainFeatures(fs=12000)
        feats = fdf.extract(window_4096)
        for key in ['bpfi_energy', 'bpfo_energy', 'bsf_energy', 'ftf_energy']:
            assert feats[key] >= 0, f"{key} should be non-negative"

    def test_batch_has_correct_columns(self, windows_batch):
        fdf = FrequencyDomainFeatures(fs=12000)
        df = fdf.extract_batch(windows_batch)
        assert len(df) == len(windows_batch)
        for name in FrequencyDomainFeatures.ALL_FEATURES:
            assert name in df.columns


# ---------------------------------------------------------------------------
# Envelope features
# ---------------------------------------------------------------------------

class TestEnvelopeFeatures:

    def test_extract_returns_expected_keys(self, window_4096):
        ef = EnvelopeFeatures(fs=12000)
        feats = ef.extract(window_4096)
        # Check the most important ones
        assert 'env_kurtosis' in feats
        assert 'env_mean' in feats
        assert 'env_rms' in feats

    def test_all_values_finite(self, window_4096):
        ef = EnvelopeFeatures(fs=12000)
        feats = ef.extract(window_4096)
        for name, val in feats.items():
            assert np.isfinite(val), f"Envelope feature {name} = {val}"

    def test_env_rms_non_negative(self, window_4096):
        ef = EnvelopeFeatures(fs=12000)
        assert ef.extract(window_4096)['env_rms'] >= 0

    def test_kurtosis_comparison_keys(self, window_4096):
        ef = EnvelopeFeatures(fs=12000)
        result = ef.kurtosis_comparison(window_4096)
        assert 'kurtosis_raw' in result
        assert 'kurtosis_envelope' in result
        assert 'ratio' in result

    def test_batch_shape(self, windows_batch, labels_batch):
        ef = EnvelopeFeatures(fs=12000)
        df = ef.extract_batch(windows_batch, labels=labels_batch)
        assert len(df) == len(windows_batch)

    def test_custom_bandpass_respected(self, window_4096):
        """EnvelopeFeatures with custom filter should use it."""
        bp = BandpassFilter(low_hz=2000, high_hz=5000, fs=12000)
        ef = EnvelopeFeatures(fs=12000, bandpass_filter=bp)
        feats = ef.extract(window_4096)
        assert 'env_kurtosis' in feats

    def test_faulty_signal_higher_env_kurtosis(self):
        """
        Directly verify the project's core claim using EnvelopeFeatures.
        A periodically modulated signal should have higher envelope kurtosis
        than a smooth signal after bandpass filtering.
        """
        fs = 12000
        rng = np.random.default_rng(99)
        t = np.linspace(0, 1.0, fs, endpoint=False)

        healthy = np.sin(2 * np.pi * 4500 * t) + 0.2 * rng.standard_normal(fs)
        # Sharp periodic impulses at BPFI
        period = int(fs / 107)
        impulse_train = np.zeros(fs)
        for s in range(0, fs, period):
            impulse_train[s:s + max(1, period // 20)] = 1.0
        faulty = (np.sin(2 * np.pi * 4500 * t) * (0.05 + 0.95 * impulse_train)
                  + 0.02 * rng.standard_normal(fs))

        ef = EnvelopeFeatures(fs=fs)
        healthy_feats = ef.extract(healthy)
        faulty_feats  = ef.extract(faulty)

        assert faulty_feats['env_kurtosis'] > healthy_feats['env_kurtosis'], (
            "Envelope kurtosis must be higher for faulty signal"
        )


# ---------------------------------------------------------------------------
# Feature pipeline integration test
# ---------------------------------------------------------------------------

class TestFeaturePipelineIntegration:

    def test_pipeline_produces_correct_shape(self, windows_batch, labels_batch):
        from src.features.feature_pipeline import FeaturePipeline
        pipeline = FeaturePipeline(fs=12000)
        X, y, feature_names = pipeline.fit_transform(windows_batch, labels_batch)

        assert X.shape[0] == len(windows_batch)
        assert X.shape[1] == len(feature_names)
        assert len(y) == len(windows_batch)
        assert np.array_equal(y, labels_batch)

    def test_pipeline_no_nans(self, windows_batch, labels_batch):
        from src.features.feature_pipeline import FeaturePipeline
        pipeline = FeaturePipeline(fs=12000)
        X, y, _ = pipeline.fit_transform(windows_batch, labels_batch)
        assert not np.any(np.isnan(X)), "Feature matrix contains NaN values"
        assert not np.any(np.isinf(X)), "Feature matrix contains Inf values"

    def test_pipeline_feature_groups(self, windows_batch, labels_batch):
        from src.features.feature_pipeline import FeaturePipeline
        pipeline = FeaturePipeline(fs=12000)
        pipeline.fit_transform(windows_batch, labels_batch)
        groups = pipeline.feature_groups()

        assert 'time_domain' in groups
        assert 'frequency_domain' in groups
        assert 'envelope' in groups
        # Envelope group should be non-empty
        assert len(groups['envelope']) > 0, "Envelope group should have features"

    def test_pipeline_envelope_only_mode(self, windows_batch, labels_batch):
        from src.features.feature_pipeline import FeaturePipeline
        pipeline = FeaturePipeline(
            fs=12000,
            include_time=False,
            include_freq=False,
            include_envelope=True
        )
        X, _, feature_names = pipeline.fit_transform(windows_batch, labels_batch)
        assert all(n.startswith('env_') for n in feature_names), \
            "Envelope-only pipeline should only have env_ features"
