import numpy as np
import pytest

from urban_flood_stgnn.external_baselines import rain_shape, score


def test_fingerprint_matches_proportional_forcing_not_duration():
    assert rain_shape(np.array([0, 1, 2, 1, 0])) == rain_shape(np.array([3, 6, 3]))
    assert rain_shape(np.array([1, 2, 1])) != rain_shape(np.array([1, 1, 2, 1]))
    with pytest.raises(ValueError):
        rain_shape(np.array([1, np.nan]))


def test_causal_lead_alignment_and_unchanged_inputs():
    depth = (np.arange(36) * 0.01)[:, None].astype("float32")
    original = depth.copy()
    rows, windows = score(depth, 0.2)
    assert windows == 1
    for row in rows:
        if row["model"] == "linear_trend":
            assert row["rmse_m"] < 1e-7
        else:
            assert row["rmse_m"] == pytest.approx(row["horizon_minutes"] / 5 * 0.01)
    assert np.array_equal(depth, original)
    # Mutating an unscored future instant cannot change predictions or metrics.
    changed = depth.copy()
    changed[35] = 1000
    assert score(changed, 0.2) == (rows, windows)


def test_missing_history_uses_frozen_fallback_and_never_future_fill():
    depth = np.full((24, 1), 0.4, dtype="float32")
    depth[:12] = np.nan
    rows, _ = score(depth, 0.1)
    assert all(r["rmse_m"] == pytest.approx(0.3) for r in rows)
    with pytest.raises(ValueError, match="short"):
        score(depth[:23], 0.1)
