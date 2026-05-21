"""Forward-only HMM inference must not depend on observations after the inference time."""

import numpy as np
import pytest

pytest.importorskip("hmmlearn")
from hmmlearn.hmm import GaussianHMM  # noqa: E402

from hmm_engine import VolatilityHmmEngine, predict_regime_filtered  # noqa: E402


@pytest.fixture(scope="module")
def trained_engine_and_xy():
    """Synthetic sequence from a known HMM; fast training with small search grid."""
    rng = np.random.RandomState(42)
    n_feat = 8
    n_sample = 800
    base = GaussianHMM(
        n_components=3,
        covariance_type="full",
        n_iter=400,
        random_state=rng,
        min_covar=1e-4,
        init_params="stmc",
    )
    base.fit(rng.randn(400, n_feat))
    X, hid = base.sample(n_sample, random_state=rng)

    lr = rng.randn(n_sample) * 5e-4 + np.asarray([-8e-4, 1e-5, 6e-4], dtype=float)[hid]
    engine = VolatilityHmmEngine(n_candidates=[3], n_init=4, random_state=7)
    engine.fit(np.asarray(X, dtype=float), np.asarray(lr, dtype=float))
    return engine, np.asarray(X, dtype=float)


def test_no_look_ahead_bias(trained_engine_and_xy):
    """Regime at T must agree when recomputed using a longer observation prefix ending at same T."""
    model, full_data = trained_engine_and_xy
    T_index = 400
    subset = full_data[: T_index + 1]

    preds_short = predict_regime_filtered(model, subset)
    preds_long = predict_regime_filtered(model, full_data[: T_index + 101])

    assert preds_short[T_index] == preds_long[T_index], "Look-ahead bias detected in filtered states"


def test_prefix_consistency_middle_window(trained_engine_and_xy):
    model, full_data = trained_engine_and_xy
    mid = 200
    preds_prefix = predict_regime_filtered(model, full_data[: mid + 1])
    preds_full = predict_regime_filtered(model, full_data)
    assert preds_prefix[-1] == preds_full[mid]
