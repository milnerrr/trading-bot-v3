"""HMM pickle persistence — filter state round-trip (P1-4)."""

from pathlib import Path

import numpy as np

from hmm_engine import VolatilityHmmEngine


def test_filter_state_survives_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X = rng.standard_normal((220, 4))
    lr = rng.standard_normal(220) * 0.01
    eng = VolatilityHmmEngine(n_candidates=[2], n_init=1)
    eng.fit(X, lr, min_train_bars_override=120)
    for _ in range(12):
        eng.update_online(X[-1])
    raw_len = len(eng._raw_history)
    p = tmp_path / "hmm.pkl"
    eng.save(str(p))
    eng2 = VolatilityHmmEngine.load(str(p))
    assert eng2._confirmed_semantic == eng._confirmed_semantic
    assert len(eng2._raw_history) == raw_len
