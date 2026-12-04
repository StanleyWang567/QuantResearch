import pandas as pd
import numpy as np
from pathlib import Path


# helper function for calculating max gain
def calculate_max_gain(window):
    lows = window["low"].to_numpy()  # list containing all the df["low"] values
    highs = window["high"].to_numpy()  # list containing all the df["high"] values

    max_gain = 0
    min_low = float("inf")

    for i in range(len(window)):
        # Update the lowest price seen so far
        min_low = min(min_low, lows[i])

        # Calculate gain using today's high, notice it's using min_low, this allows us to get the max possible gain.
        gain = (highs[i] / min_low - 1) * 100

        max_gain = max(max_gain, gain)

    return max_gain


# Load existing csv
file_path = Path("data/raw/000001_daily_qfq.csv")
file_path_raw = Path("data/raw/000001_daily_raw.csv")

df = pd.read_csv(file_path)
df_raw = pd.read_csv(file_path_raw)

# Basic info
print("\nData shapes: ", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

# Check for empty fields
print("\nMissing values per column:")
print(df.isna().sum())

# Check duplicate dates
print("\nDuplicate dates:")
print(df["date"].duplicated().sum())

# Check date range
print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())

# Display statistical summary
print("\nStatistical summary:")
print(df.describe())


# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])
df_raw["date"] = pd.to_datetime(df_raw["date"])

# Sort the values by date
df = df.sort_values(by="date")
df_raw = df_raw.sort_values(by="date")

# Drop the duplicate date fields
df = df.drop_duplicates(subset="date", keep="first")
df_raw = df_raw.drop_duplicates(subset="date", keep="first")

# Resets the row index, as we may have dropped some rows, and the remaining rows will preserve the old index
df = df.reset_index(drop=True)
df_raw = df_raw.reset_index(drop=True)

# convert turnover to percentage
df["turnover"] = df["turnover"] * 100


print("\nAfter cleaning:")
print("Data types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head())

print("\nLast 5 rows:")
print(df.tail())

# 计算60日均线 MA60
df["MA60"] = df["close"].rolling(window=60).mean()

# 计算60乖离率 BIAS60
df["BIAS60"] = 100 * (df["close"] - df["MA60"]) / df["MA60"]

# Display results
print("\nMA60 and BIAS60:")
print(df[["date", "close", "MA60", "BIAS60"]].tail(10))


# 60日均线趋势向上（连续3天60日均线≥前一日）
df["MA60_Change"] = df["MA60"].diff()
df["MA60_Up"] = df["MA60_Change"] >= 0

df["MA60_Up_3Days"] = df["MA60_Up"].rolling(window=3).sum() == 3

# 60日均线趋势向下（连续3天60日均线≤前一日）
df["MA60_Down"] = df["MA60_Change"] <= 0

df["MA60_Down_3Days"] = df["MA60_Down"].rolling(window=3).sum() == 3

# 5日均线 MA5
df["MA5"] = (
    df["close"].rolling(window=5).mean()
)  # 取最近的5个交易日，计算这5天的收盘价的平均值

# 6个月(120个交易日??)区间最大涨幅计算 MaxGain_6
df["MaxGain_120"] = [
    (
        np.nan
        if i < 119  # the first 119 df entires will have max gain of NaA.
        else calculate_max_gain(df.iloc[i - 119 : i + 1])
    )  # the max gain of entries after 120 can be calculated using the helper.
    for i in range(len(df))
]


# 流通市值计算 - 用raw计算 market_cap
df_raw["market_cap"] = df_raw["close"] * df_raw["outstanding_share"]

# 转换为亿元
df_raw["market_cap_100m"] = df_raw["market_cap"] / 1e8

# 把流通市值合并到qfq DataFrame
df = df.merge(
    df_raw[["date", "market_cap", "market_cap_100m"]],
    on="date",
    how="left",
    validate="one_to_one",  # each trading date matches exactly once
)


# 单信号植入（日线版）, 股价=close，60日均线=MA60，乖离率=BIAS60，换手率=turnover，6个月区间最大涨幅=MaxGain_120，流通市值=market_cap_100m

# 买入信号 buy
df["buy"] = (
    (df["MA60_Up_3Days"])
    & (df["close"] >= df["MA60"])
    & (df["BIAS60"] >= 5)
    & (df["BIAS60"] < 15)
    & (df["turnover"] <= 10)
    & (df["MaxGain_120"] <= 100)
)

# 增值信号 add
df["add"] = (
    (df["MA60_Up_3Days"])
    & (df["close"] >= df["MA60"])
    & (df["BIAS60"] >= 15)
    & (df["turnover"] <= 10)
    & (df["MaxGain_120"] <= 100)
)

# 超买信号 overbought
df["overbought"] = (df["MA60_Up_3Days"]) & (
    ((df["BIAS60"] >= 25) & (df["market_cap_100m"] >= 1000))
    | (
        (df["BIAS60"] >= 40)
        & (df["market_cap_100m"] < 1000)
        & (df["market_cap_100m"] > 100)
    )
    | ((df["BIAS60"] >= 50) & (df["market_cap_100m"] <= 100))
)

# 震荡信号 oscillation
df["oscillation"] = (
    ((df["BIAS60"] > -5) & (df["BIAS60"] < 5))
    | ((df["close"] > df["MA60"]) & (~df["MA60_Up_3Days"]))
    | ((df["close"] < df["MA60"]) & (~df["MA60_Down_3Days"]))
)

# 卖出信号 sell
df["sell"] = (df["MA60_Down_3Days"]) & (df["close"] < df["MA60"]) | (
    df["BIAS60"] >= 60
) & (df["close"] <= df["MA5"])

# 超卖1信号 oversold1
df["oversold1"] = (df["MA60_Down_3Days"]) & (
    (df["BIAS60"] <= -25) & (df["market_cap_100m"] >= 1000)
    | (df["BIAS60"] <= -40)
    & (df["market_cap_100m"] > 100)
    & (df["market_cap_100m"] < 1000)
    | (df["BIAS60"] <= -50) & (df["market_cap_100m"] <= 100)
)

# 超卖2信号 oversold2
df["oversold2"] = (
    (df["MA60_Down_3Days"]) & (df["BIAS60"] <= -60) & (df["close"] >= df["MA5"])
)

# 其他信号 other
df["other"] = (
    # Condition 1: Buy conditions, but MaxGain > 100%
    (
        (df["MA60_Up_3Days"])
        & (df["close"] >= df["MA60"])
        & (df["BIAS60"] >= 5)
        & (df["BIAS60"] < 15)
        & (df["turnover"] <= 10)
        & (df["MaxGain_120"] > 100)
    )
    |
    # Condition 2: Add conditions, but MaxGain > 100%
    (
        (df["MA60_Up_3Days"])
        & (df["close"] >= df["MA60"])
        & (df["BIAS60"] >= 15)
        & (df["turnover"] <= 10)
        & (df["MaxGain_120"] > 100)
    )
    |
    # Condition 3: Turnover between 10% and 20%
    (
        (df["close"] > df["MA60"])
        & (df["MA60_Up_3Days"])
        & (df["BIAS60"] >= 5)
        & (df["turnover"] > 10)
        & (df["turnover"] < 20)
    )
    |
    # Condition 4: Turnover >= 20%, BIAS below market-cap threshold
    (
        (df["MA60_Up_3Days"])
        & (
            ((df["market_cap_100m"] >= 1000) & (df["BIAS60"] < 25))
            | (
                (df["market_cap_100m"] > 100)
                & (df["market_cap_100m"] < 1000)
                & (df["BIAS60"] < 40)
            )
            | ((df["market_cap_100m"] <= 100) & (df["BIAS60"] < 50))
        )
        & (df["turnover"] >= 20)
    )
)


# applying priority calculation for signal
conditions = [
    df["oversold2"],
    df["oversold1"],
    df["sell"],
    df["overbought"],
    df["add"],
    df["buy"],
    df["oscillation"],
    df["other"],
]

choices = [
    "Oversold2",
    "Oversold1",
    "Sell",
    "Overbought",
    "Add",
    "Buy",
    "Oscillation",
    "Other",
]

df["signal"] = np.select(conditions, choices, default="No Signal")


# final output check
signal_columns = [
    "buy",
    "add",
    "overbought",
    "oscillation",
    "sell",
    "oversold1",
    "oversold2",
    "other",
]


print(df[["signal"]].tail(10))


print("Empty market cap fields: ", df["market_cap_100m"].isna().sum())

# Count how many independent signals are triggered on each day
df["signal_count"] = df[signal_columns].sum(axis=1)

# Check overlapping signals
print("\nDays with multiple signals:")
print((df["signal_count"] > 1).sum())

# Check days with no signals
print("\nDays with no signals:")
print((df["signal_count"] == 0).sum())

# Count final classified signals
print("\nFinal signal distribution:")
print(df["signal"].value_counts())

# Verify total number of rows
print("\nTotal rows:", len(df))
print("Total classified rows:", df["signal"].value_counts().sum())


# Count independent signals
print("\nIndependent signal counts:")

for col in signal_columns:
    print(f"{col}: {df[col].sum()}")

# Display rows with multiple triggered signals
print("\nExamples of overlapping signals:")

overlap_df = df[df["signal_count"] > 1]

print(
    overlap_df[
        ["date"] + signal_columns + ["signal"]
    ].head(10)
)

# Analyse why Sell and Oscillation overlap

sell_oscillation = df[
    df["sell"] & df["oscillation"]
]

print("\nSell and Oscillation overlap:", len(sell_oscillation))

print(
    sell_oscillation[
        [
            "date",
            "close",
            "MA60",
            "BIAS60",
            "MA60_Down_3Days",
            "MA5",
            "sell",
            "oscillation"
        ]
    ].head(20).to_string(index=False)
)


print("\nAdd signals overridden by higher priority:")

print(
    df[
        df["add"] & (df["signal"] != "Add")
    ][
        ["date", "add", "overbought", "sell",
         "oversold1", "oversold2", "signal"]
    ]
)