from __future__ import annotations

import json

import numpy as np
import pytest

from shelf_detector.training.calibration import (
    CalibrationArtifact,
    CalibrationError,
    apply_temperature,
    bce_loss,
    calibrate_from_arrays,
    expected_calibration_error,
    fit_temperature,
    inverse_sigmoid,
    load_artifact,
    load_calibration_data,
    save_artifact,
    sigmoid,
)


def test_sigmoid_inverse_sigmoid_round_trip():
    p = np.array([0.1, 0.5, 0.9])
    logits = inverse_sigmoid(p)
    p_again = sigmoid(logits)
    assert np.allclose(p_again, p, atol=1e-6)


def test_apply_temperature_unit_is_identity():
    logits = np.array([-2.0, 0.0, 2.0])
    out = apply_temperature(logits, 1.0)
    assert np.allclose(out, sigmoid(logits))


def test_apply_temperature_increases_uncertainty_when_t_greater_than_one():
    """T > 1 softens predictions: high-confidence (logit=4) drops toward 0.5."""
    high_logit = np.array([4.0])
    p_unit = apply_temperature(high_logit, 1.0)
    p_softer = apply_temperature(high_logit, 3.0)
    assert p_softer[0] < p_unit[0]
    assert p_softer[0] > 0.5  # still above chance


def test_apply_temperature_rejects_nonpositive():
    with pytest.raises(CalibrationError):
        apply_temperature(np.array([0.0]), 0.0)
    with pytest.raises(CalibrationError):
        apply_temperature(np.array([0.0]), -1.0)


def test_bce_loss_minimum_when_predictions_match_targets():
    logits = np.array([10.0, 10.0, -10.0, -10.0])
    targets = np.array([1.0, 1.0, 0.0, 0.0])
    near_zero = bce_loss(logits, targets, 1.0)
    higher = bce_loss(logits, targets, 5.0)
    assert near_zero < higher  # softening hurts when already well-calibrated


def test_expected_calibration_error_zero_when_perfect():
    # Probabilities centered exactly on target rates → ECE ~ 0
    probs = np.array([0.05, 0.05, 0.95, 0.95])
    targets = np.array([0.0, 0.0, 1.0, 1.0])
    ece = expected_calibration_error(probs, targets, n_bins=10)
    assert ece < 0.1


def test_expected_calibration_error_nonzero_when_overconfident():
    # Predict 0.95 but actually only 50% are positive → big calibration gap
    probs = np.full(100, 0.95)
    targets = np.concatenate([np.ones(50), np.zeros(50)])
    ece = expected_calibration_error(probs, targets, n_bins=10)
    assert ece > 0.3


def test_fit_temperature_reduces_ece_on_overconfident_data():
    """Synthesize an overconfident detector: large-magnitude logits but only ~70% accuracy."""
    rng = np.random.default_rng(42)
    n = 2000
    # Raw signal of moderate magnitude
    raw_signal = rng.normal(loc=0.0, scale=1.0, size=n)
    predicted_positive = raw_signal > 0
    # Targets agree with prediction only 70% of the time → 30% label noise
    agreement = rng.binomial(1, 0.70, size=n).astype(bool)
    true_targets = np.where(agreement, predicted_positive, ~predicted_positive).astype(float)
    # Inflate logits → confidence ~ sigmoid(5) ≈ 0.99 but accuracy only 70%
    overconfident_logits = raw_signal * 5.0

    T = fit_temperature(overconfident_logits, true_targets)
    assert T > 1.0  # optimizer should soften

    ece_before = expected_calibration_error(sigmoid(overconfident_logits), true_targets)
    ece_after = expected_calibration_error(apply_temperature(overconfident_logits, T), true_targets)
    assert ece_after < ece_before


def test_fit_temperature_handles_well_calibrated_data():
    rng = np.random.default_rng(7)
    n = 1000
    true_targets = rng.binomial(1, 0.5, size=n).astype(float)
    raw = rng.normal(0.0, 1.0, size=n)
    logits = np.where(true_targets == 1, np.abs(raw), -np.abs(raw))
    T = fit_temperature(logits, logits, bounds=(0.1, 10.0))
    assert 0.1 <= T <= 10.0  # whatever it returns must be in bounds


def test_fit_temperature_rejects_shape_mismatch():
    with pytest.raises(CalibrationError, match="shape mismatch"):
        fit_temperature(np.zeros(5), np.zeros(7))


def test_fit_temperature_rejects_empty():
    with pytest.raises(CalibrationError, match="empty"):
        fit_temperature(np.array([]), np.array([]))


def test_calibrate_from_arrays_returns_full_artifact():
    rng = np.random.default_rng(0)
    n = 500
    targets = rng.binomial(1, 0.5, size=n).astype(float)
    raw = rng.normal(0.0, 1.0, size=n)
    logits = np.where(targets == 1, np.abs(raw), -np.abs(raw)) * 4.0

    artifact = calibrate_from_arrays(logits, targets)

    assert artifact.n_samples == n
    assert artifact.temperature > 0
    assert artifact.ece_after <= artifact.ece_before + 1e-6
    assert artifact.fit_method.startswith("scipy.")


def test_save_and_load_artifact_round_trip(tmp_path):
    artifact = CalibrationArtifact(
        temperature=1.7,
        n_samples=1234,
        ece_before=0.25,
        ece_after=0.08,
        fit_method="scipy.minimize_scalar.bounded",
        bounds=(0.1, 10.0),
    )
    out_path = tmp_path / "subdir" / "t.json"
    save_artifact(artifact, out_path)
    loaded = load_artifact(out_path)
    assert loaded == artifact

    raw = json.loads(out_path.read_text())
    assert raw["temperature"] == 1.7


def test_load_calibration_data_round_trip(tmp_path):
    out = tmp_path / "data.npz"
    logits = np.array([0.1, 0.2, -0.3])
    targets = np.array([1.0, 0.0, 1.0])
    np.savez(out, logits=logits, targets=targets)
    a, b = load_calibration_data(out)
    assert np.allclose(a, logits)
    assert np.allclose(b, targets)


def test_load_calibration_data_rejects_malformed(tmp_path):
    out = tmp_path / "bad.npz"
    np.savez(out, foo=np.array([1.0]))
    with pytest.raises(CalibrationError, match="'logits' and 'targets'"):
        load_calibration_data(out)
