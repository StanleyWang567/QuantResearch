"""纯本地信号逻辑校验，不依赖全市场数据或网络。

运行: .venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import unittest

import numpy as np
import pandas as pd

from src.signals import calculate_indicators, generate_signals


def _base_frame(n=80):
    """构造满足 generate_signals 输入要求的空信号帧。"""
    return pd.DataFrame(
        {
            "close": np.full(n, 100.0),
            "MA60": np.full(n, 95.0),
            "BIAS60": np.zeros(n),
            "MA60_Up_3Days": np.ones(n, dtype=bool),
            "MA60_Down_3Days": np.zeros(n, dtype=bool),
            "MA5": np.full(n, 98.0),
            "turnover": np.full(n, 5.0),
            "market_cap_100m": np.full(n, 500.0),
            "MaxGain_120": np.full(n, 50.0),
        }
    )


def _brute_max_gain(df):
    """重构原实现，用于验证向量化版本是否等价。"""
    lows, highs = df["low"].to_numpy(), df["high"].to_numpy()
    out = []
    for i in range(len(df)):
        if i < 119:
            out.append(np.nan)
            continue
        min_low = float("inf")
        best = 0.0
        for j in range(i - 119, i + 1):
            min_low = min(min_low, lows[j])
            best = max(best, (highs[j] / min_low - 1) * 100)
        out.append(best)
    return np.asarray(out, dtype=float)


class TestSignals(unittest.TestCase):
    def test_max_gain_vectorized_matches_original_loop(self):
        rng = np.random.default_rng(7)
        n = 160
        close = 100 + np.cumsum(rng.normal(0, 1, n))
        df = pd.DataFrame(
            {
                "close": close,
                "low": close - rng.uniform(0.5, 2.0, n),
                "high": close + rng.uniform(0.5, 2.0, n),
            }
        )
        actual = calculate_indicators(df)["MaxGain_120"].to_numpy()
        expected = _brute_max_gain(df)
        np.testing.assert_allclose(actual[119:], expected[119:], rtol=1e-10, atol=1e-10)
        self.assertTrue(np.isnan(actual[:119]).all())

    def test_first_signals_are_rising_edges(self):
        df = _base_frame()
        df.loc[[10, 11, 20], "BIAS60"] = 10.0
        out = generate_signals(df)
        first_buy = out.index[out["first_buy"]].tolist()
        self.assertEqual(first_buy, [10, 20])
        self.assertEqual(out.loc[[11], "buy"].tolist(), [True])
        self.assertEqual(out.loc[[11], "first_buy"].tolist(), [False])

    def test_priority_overrides_oscillation(self):
        df = _base_frame(1)
        df.loc[0, ["close", "MA60", "BIAS60"]] = [96.0, 100.0, -4.0]
        df.loc[0, ["MA60_Up_3Days", "MA60_Down_3Days"]] = [False, True]
        out = generate_signals(df)
        self.assertTrue(out.loc[0, "sell1"])
        self.assertTrue(out.loc[0, "oscillation"])
        self.assertEqual(out.loc[0, "signal"], "Sell")

    def test_overbought_market_cap_thresholds(self):
        rows = [
            (25.0, 1000.0, True),
            (24.9, 1000.0, False),
            (40.0, 500.0, True),
            (39.9, 500.0, False),
            (50.0, 100.0, True),
            (49.9, 100.0, False),
        ]
        df = _base_frame(len(rows))
        df["BIAS60"] = [r[0] for r in rows]
        df["market_cap_100m"] = [r[1] for r in rows]
        out = generate_signals(df)
        self.assertEqual(out["overbought"].tolist(), [r[2] for r in rows])

    def test_buy_and_add_bias_ranges(self):
        df = _base_frame(3)
        df["BIAS60"] = [4.9, 10.0, 15.0]
        out = generate_signals(df)
        self.assertEqual(out["buy"].tolist(), [False, True, False])
        self.assertEqual(out["add"].tolist(), [False, False, True])


if __name__ == "__main__":
    unittest.main()
