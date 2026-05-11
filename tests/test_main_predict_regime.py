"""HMM predict path rejects bad rows (P0-7)."""

import numpy as np
import pandas as pd
from unittest.mock import MagicMock

from main import TradingSystem


def test_predict_regime_returns_none_on_nan_features():
    ts = TradingSystem.__new__(TradingSystem)
    ts.hmm = MagicMock()
    ts.monitoring_logger = MagicMock()
    ts._hmm_consecutive_failures = 0
    df = pd.DataFrame([[np.nan, np.nan]], columns=["a", "b"])
    out = TradingSystem._predict_regime(ts, df)
    assert out is None
    ts.monitoring_logger.log_alert.assert_called()
