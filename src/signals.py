"""趋势交易信号计算（个股 / 指数两套规则，日线版）。

信号优先级: 超卖2 > 超卖1 > 卖出 > 超买 > 增持 > 买入 > 震荡 > 其他
"首次"信号定义为信号由 False -> True 的上升沿（进入新一轮触发的第一天）。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# 单信号测试清单中实际使用的信号列（首次信号为对应基础信号的上升沿）
BASE_SIGNALS = [
    "buy",
    "add",
    "overbought",
    "sell1",
    "sell2",
    "oversold1",
    "oversold2",
]
FIRST_SIGNALS = [f"first_{name}" for name in BASE_SIGNALS]
ALL_SIGNALS = BASE_SIGNALS + FIRST_SIGNALS + ["oscillation", "other", "sell"]

BUY_CLASS_SIGNALS = [
    "buy",
    "add",
    "overbought",
    "first_buy",
    "first_add",
    "first_overbought",
]
SELL_CLASS_SIGNALS = [
    "sell1",
    "sell2",
    "sell",
    "first_sell1",
    "first_sell2",
]
OVERSOLD_SIGNALS = [
    "oversold1",
    "oversold2",
    "first_oversold1",
    "first_oversold2",
]

# 与 QuantResearch_Task.txt 中 2.1 节 26 项一一对应的展示名
SIGNAL_LABELS = {
    "buy": "买入",
    "add": "增持",
    "overbought": "超买",
    "first_buy": "首次买入",
    "first_add": "首次增持",
    "first_overbought": "首次超买",
    "sell1": "卖出一：60日均线趋势向下且股价<60日均线",
    "sell2": "卖出二：60日乖离率超阈值且股价<=5日均线",
    "oversold1": "超卖一",
    "oversold2": "超卖2",
    "first_sell1": "首次卖出一",
    "first_sell2": "首次卖出二",
    "first_oversold1": "首次超卖一",
    "first_oversold2": "首次超卖二",
    "oscillation": "震荡",
    "other": "其他",
}

PRIORITY = [
    "oversold2",
    "oversold1",
    "sell",
    "overbought",
    "add",
    "buy",
    "oscillation",
    "other",
]

PRIORITY_LABELS = [
    "Oversold2",
    "Oversold1",
    "Sell",
    "Overbought",
    "Add",
    "Buy",
    "Oscillation",
    "Other",
]

# 
def normalize_code(code: str) -> str:
    """个股：sz000001 / 000001.SZ -> 000001；行业指数：BK0475 等保留字母代码。"""
    text = str(code).strip()
    if re.search(r"[A-Za-z]", text):
        return re.sub(r"[^A-Za-z0-9]", "", text).upper()
    digits = re.sub(r"\D", "", text)
    return digits[-6:].zfill(6) if digits else text

# loading the stock data from data/raw, convert turnover to percentage, calculate market_cap_100m
def load_stock_data(code, data_dir="data/raw", mode="stock"):
    """读取前复权/不复权日线并合并流通市值。

    实际落盘格式: data/raw/qfq/{code}_daily.csv 与 data/raw/raw/{code}_daily.csv
    """
    code = normalize_code(code)
    root = Path(data_dir)
    qfq_dir = root / "qfq"
    raw_dir = root / "raw"
    qfq_path = qfq_dir / f"{code}_daily.csv"
    raw_path = raw_dir / f"{code}_daily.csv"

    if not qfq_path.exists():
        raise FileNotFoundError(f"QFQ file not found: {qfq_path}")
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw file not found: {raw_path}")

    df = pd.read_csv(qfq_path)
    df_raw = pd.read_csv(raw_path)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df_raw["date"] = pd.to_datetime(df_raw["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df_raw = df_raw.dropna(subset=["date"])

    df = (
        df.sort_values("date")
        .drop_duplicates(subset="date", keep="first")
        .reset_index(drop=True)
    )
    df_raw = (
        df_raw.sort_values("date")
        .drop_duplicates(subset="date", keep="first")
        .reset_index(drop=True)
    )

    # Sina 返回的 turnover 是小数比例（0.0044 = 0.44%）
    if "turnover" in df.columns:
        if df["turnover"].abs().max() <= 1.5:
            df["turnover"] = df["turnover"] * 100

    # 历史流通市值：不复权收盘价 * 流通股本 / 1e8（单位：亿元）
    if "outstanding_share" in df_raw.columns:
        df_raw["market_cap_100m"] = (
            df_raw["close"] * df_raw["outstanding_share"] / 1e8
        )
        df = df.merge(
            df_raw[["date", "market_cap_100m"]],
            on="date",
            how="left",
            validate="one_to_one",
        )
    else:
        df["market_cap_100m"] = np.nan

    df["code"] = code
    return df


def calculate_indicators(df):
    """MA5/MA60、BIAS60、均线连续方向、120 日区间最大涨幅。"""
    df = df.copy()
    close = df["close"].astype(float)

    df["MA60"] = close.rolling(60, min_periods=60).mean()
    df["BIAS60"] = 100 * (close - df["MA60"]) / df["MA60"]

    change = df["MA60"].diff()
    df["MA60_Up_3Days"] = (change >= 0).rolling(3, min_periods=3).sum() == 3
    df["MA60_Down_3Days"] = (change <= 0).rolling(3, min_periods=3).sum() == 3

    df["MA5"] = close.rolling(5, min_periods=5).mean()

    # 120 日区间最大涨幅：max(high[j] / min(low[s..j]) - 1)，其中 j ∈ [s, t],
    # s = t-119。等价于"窗口内任意低点 -> 其后任意高点"的最大涨幅。
    # 每个窗口内用 numpy 反向累积最大值向量化，结果与原 Python 循环严格一致。
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    max_gain = np.full(len(df), np.nan)
    for t in range(119, len(df)):
        s = t - 119
        forward_max = np.maximum.accumulate(high[s:t + 1][::-1])[::-1]
        max_gain[t] = 100 * np.nanmax(forward_max / low[s:t + 1] - 1)
    df["MaxGain_120"] = max_gain

    return df


def generate_signals(df, mode="stock"):
    """生成各独立信号、首次信号与最终优先级信号。"""
    df = df.copy()
    up3 = df["MA60_Up_3Days"]
    down3 = df["MA60_Down_3Days"]
    bias = df["BIAS60"]
    close = df["close"]
    ma60 = df["MA60"]
    ma5 = df["MA5"]
    cap = df["market_cap_100m"]

    if "turnover" in df.columns:
        turnover = df["turnover"]
    else:  # 指数数据可能没有换手率：用 0 使"换手率<=10"条件成立
        turnover = pd.Series(0.0, index=df.index)

    if mode == "stock":
        gain_limit = 100
        overbought_thresholds = (25, 40, 50)
        oversold_thresholds = (-25, -40, -50)
        sell2_threshold = 60
        oversold2_threshold = -60
        osc_band = 5
    elif mode == "industry":
        gain_limit = 50
        overbought_thresholds = (25, 25, 25)  # 指数：BIAS>=25，与市值无关
        oversold_thresholds = (-25, -25, -25)
        sell2_threshold = 35
        oversold2_threshold = -35
        osc_band = 3
    else:
        raise ValueError(f"Unknown mode: {mode}")

    big_th, mid_th, small_th = overbought_thresholds
    big_os, mid_os, small_os = oversold_thresholds

    # 市值分档买入/增持/超买（指数模式不分档）
    if mode == "stock":
        overbought_cap = (
            ((bias >= big_th) & (cap >= 1000))
            | ((bias >= mid_th) & (cap > 100) & (cap < 1000))
            | ((bias >= small_th) & (cap <= 100))
        )
        oversold_cap = (
            ((bias <= big_os) & (cap >= 1000))
            | ((bias <= mid_os) & (cap > 100) & (cap < 1000))
            | ((bias <= small_os) & (cap <= 100))
        )
    else:
        overbought_cap = bias >= big_th
        oversold_cap = bias <= big_os

    df["buy"] = (
        up3
        & (close >= ma60)
        & (bias >= (5 if mode == "stock" else 3))
        & (bias < (15 if mode == "stock" else 8))
        & (turnover <= 10)
        & (df["MaxGain_120"] <= gain_limit)
    )
    df["add"] = (
        up3
        & (close >= ma60)
        & (bias >= (15 if mode == "stock" else 8))
        & (turnover <= 10)
        & (df["MaxGain_120"] <= gain_limit)
    )
    df["overbought"] = up3 & overbought_cap

    df["oscillation"] = (
        ((bias > -osc_band) & (bias < osc_band))
        | ((close > ma60) & ~up3)
        | ((close < ma60) & ~down3)
    )

    # 卖出拆成两类，便于"首次卖出一 / 首次卖出二"独立测试
    df["sell1"] = down3 & (close < ma60)
    df["sell2"] = (bias >= sell2_threshold) & (close <= ma5)
    df["sell"] = df["sell1"] | df["sell2"]

    df["oversold1"] = down3 & oversold_cap
    # 指数规则原文为"股价≥当日收盘价"（恒真），按个股规则对称解释为 close>=MA5
    df["oversold2"] = down3 & (bias <= oversold2_threshold) & (close >= ma5)

    if mode == "stock":
        df["other"] = (
            (
                up3
                & (close >= ma60)
                & (bias >= 5)
                & (bias < 15)
                & (turnover <= 10)
                & (df["MaxGain_120"] > 100)
            )
            | (
                up3
                & (close >= ma60)
                & (bias >= 15)
                & (turnover <= 10)
                & (df["MaxGain_120"] > 100)
            )
            | (
                (close > ma60)
                & up3
                & (bias >= 5)
                & (turnover > 10)
                & (turnover < 20)
            )
            | (
                up3
                & (
                    ((cap >= 1000) & (bias < 25))
                    | ((cap > 100) & (cap < 1000) & (bias < 40))
                    | ((cap <= 100) & (bias < 50))
                )
                & (turnover >= 20)
            )
        )
    else:
        df["other"] = (
            (
                up3
                & (close >= ma60)
                & (bias >= 3)
                & (bias < 8)
                & (turnover <= 10)
                & (df["MaxGain_120"] > 50)
            )
            | (
                up3
                & (close >= ma60)
                & (bias >= 8)
                & (turnover <= 10)
                & (df["MaxGain_120"] > 50)
            )
        )

    # 首次信号 = 上升沿
    for name in BASE_SIGNALS:
        prev = df[name].shift(1).fillna(False).astype(bool)
        df[f"first_{name}"] = df[name].astype(bool) & ~prev

    df["signal"] = np.select(
        [df[name] for name in PRIORITY], PRIORITY_LABELS, default="No Signal"
    )

    # 数值比较遇到 NaN 会得到 False，显式转成 bool 便于下游按位运算
    for name in BASE_SIGNALS + FIRST_SIGNALS + ["oscillation", "other", "sell"]:
        df[name] = df[name].fillna(False).astype(bool)

    return df


def process_stock(code, data_dir="data/raw", mode="stock"):
    df = load_stock_data(code, data_dir, mode=mode)
    df = calculate_indicators(df)
    df = generate_signals(df, mode=mode)
    return df
