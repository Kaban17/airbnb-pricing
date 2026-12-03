"""Unit tests for regression metrics and log1p inverse transforms."""

import numpy as np
import pytest

from airbnb_pricing.metrics import (
    aggregate_cv_metrics,
    compute_duan_smearing,
    evaluate_predictions,
    safe_expm1,
)


def test_safe_expm1_identity_and_smearing():
    y_log = np.log1p(np.array([50.0, 200.0, 1000.0]))
    inv = safe_expm1(y_log, smearing=1.0)
    assert np.allclose(inv, [50.0, 200.0, 1000.0])

    inv_smeared = safe_expm1(y_log, smearing=1.1)
    expected = (np.array([50.0, 200.0, 1000.0]) + 1.0) * 1.1 - 1.0
    assert np.allclose(inv_smeared, expected)


def test_safe_expm1_clips_extremes():
    out = safe_expm1(np.array([-50.0, 1000.0]), max_price=10_000.0)
    assert out[0] == 1.0
    assert out[1] == 10_000.0


def test_compute_duan_smearing_positive_and_clipped():
    y = np.array([5.0, 5.2, 4.8])
    assert np.isclose(compute_duan_smearing(y, y), 1.0)
    assert compute_duan_smearing(np.array([100.0]), np.array([0.0])) == pytest.approx(np.exp(10.0))


def test_evaluate_predictions_and_p99():
    y_true = np.array([100.0, 200.0, 5000.0])
    y_pred = np.array([110.0, 190.0, 3000.0])
    m = evaluate_predictions(y_true, y_pred, p99_threshold=2000.0)
    assert np.isclose(m["mae_p99"], 10.0)
    assert np.isclose(m["rmse_p99"], 10.0)
    assert m["rmse"] > m["rmse_p99"]
    assert m["rmsle"] > 0

    with pytest.raises(ValueError):
        evaluate_predictions(np.array([0.0, 100.0]), np.array([50.0, 100.0]))


def test_aggregate_cv_metrics():
    agg = aggregate_cv_metrics([{"rmse": 10.0, "mae": 4.0}, {"rmse": 20.0, "mae": 6.0}])
    assert agg["rmse"]["mean"] == pytest.approx(15.0)
    assert agg["rmse"]["std"] == pytest.approx(5.0)
    assert agg["mae"]["mean"] == pytest.approx(5.0)

    with pytest.raises(ValueError):
        aggregate_cv_metrics([])
