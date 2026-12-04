"""把多只股票的日线/信号对齐成回测用的矩阵。

核心概念（看这个文件前先记住这三句话）：
1. 每只股票的 CSV 上市时间不同、停牌日也不同，日期轴天然不对齐。
   回测引擎需要"所有股票在同一天都有值"的矩形数据，所以必须先统一日期轴。
2. 统一后得到 (T, S) 矩阵：T = 交易日数量（行），S = 股票数量（列）。
   close[t, j] = 第 t 天 第 j 只股票的价格；returns[t, j] = 当天收益率。
3. Universe 只是一个装这些矩阵的容器（dataclass）。回测引擎直接对 numpy
   矩阵做向量运算，比逐股票 DataFrame 快得多。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .signals import (
    PRIORITY,
    PRIORITY_LABELS,
    SIGNAL_LABELS,
    process_stock,
)


def price_limit(code):
    """按板块返回日涨跌幅限制（比例）。

    主板(60/00) 10%；创业板(30)/科创板(688) 20%；北交所(8/4/92) 30%。
    ST 股为 5%，但数据源无 ST 标记，无法区分，按正常板块处理。
    """
    c = str(code)[-6:]
    if c.startswith(("30", "688")):
        return 0.20
    if c.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


@dataclass
class Universe:
    """回测引擎唯一需要的数据包。除 names/detail_frames 外全是 numpy 矩阵。"""

    dates: pd.DatetimeIndex  # 长度 T 的统一起易日索引（行坐标）
    codes: list[str]  # 长度 S 的股票代码列表（列坐标，codes[j] 对应第 j 列）
    names: dict[str, str]  # code -> 股票名，仅 Excel 明细表用
    # 前复权收盘价 (T, S)；停牌日没有价格，用前一天的值填充（见下方 reindex/ffill）
    close: np.ndarray
    # 日收益率 (T, S)；未上市和停牌日记 0（不是 NaN），因为组合在那几天没变化
    returns: np.ndarray
    # (T, S) bool；True = 该股票当天已上市且有行情。用来把"填充出来的假数据"屏蔽掉
    listed: np.ndarray
    # 每个信号名 -> (T, S) bool 矩阵；signals['buy'][t, j] = 第 t 天第 j 只是否触发买入
    signals: dict[str, np.ndarray] = field(default_factory=dict)
    # (T, S) int8；当天优先级最高的信号编号 1..8（1=超卖2 ... 8=其他），0=无信号。
    # 用途：调出股票后按"它建仓时的信号类别"找同类股票补仓
    class_id: np.ndarray | None = None
    # code -> 该股票最后 detail_days 天的原始 DataFrame，仅给 Excel 明细表用
    detail_frames: dict[str, pd.DataFrame] = field(default_factory=dict)
    # 长度 T 的基准日收益率，benchmark_returns[t] = 市场第 t 天涨跌
    benchmark_returns: np.ndarray | None = None
    # 基准来源说明，写进每行结果，提醒"超额收益"是相对谁算的
    benchmark_source: str = ""
    # 长度 T：每天的目标仓位（1.0=买入类占优满仓，0.5=卖出/震荡占优半仓）。
    # 由全市场信号分布算出，供仓位控制测试（第四节）动态切换用。
    market_exposure: np.ndarray | None = None
    # (T, S) bool；True = 第 t 日收盘可以买入该股票。
    # False 的情况：未上市/停牌、封涨停（买不进）、数据异常（涨幅超涨跌停限制）。
    # 注意：已持有的涨停股不受此限制（涨停是好事，继续持有），只用于新买入过滤。
    tradable: np.ndarray | None = None


def _load_benchmark(path, dates: pd.DatetimeIndex):
    """从 CSV 读基准收盘价，转成与 dates 对齐的"日收益率"数组。

    输入文件只需两列：date（日期）、close（收盘价）。
    因为我们只关心涨跌比例，不需要指数的点位绝对值。
    """
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Benchmark file not found: {p}")
    df = pd.read_csv(p)
    # 逐个清理列名前后的空格（不用列表推导式）
    cleaned_columns = []
    for c in df.columns:
        cleaned_columns.append(str(c).strip())
    df.columns = cleaned_columns

    # 列名容错：不同数据源可能叫 date/Date/日期，close/收盘价/万得全A 等
    # 默认值先取第一列，万一后面找不到"date"就退回它
    date_col = df.columns[0]
    for c in df.columns:
        if c.lower() == "date":
            date_col = c
            break

    # 找价格列：先按常见名字找，找不到再退而取第一个数值列
    price_names = ["close", "close price", "收盘价", "wind_all_a", "万得全a"]
    col = None
    for c in df.columns:
        if c.lower() in price_names:
            col = c
            break
    if col is None:
        for c in df.columns:
            if c != date_col and pd.api.types.is_numeric_dtype(df[c]):
                col = c
                break
    if col is None:
        raise ValueError(f"Benchmark file has no price column: {p}")

    # 把日期设为索引，方便按回测的交易日历对齐
    s = pd.Series(
        df[col].to_numpy(dtype=float),
        index=pd.to_datetime(df[date_col], errors="coerce"),
    ).dropna()
    # 去掉重复日期（留最后一条）并排序，否则 reindex 会报错
    s = s[~s.index.duplicated(keep="last")].sort_index()
    # 对齐到回测日历：基准没有交易的日期用前一天的收盘价填充
    s = s.reindex(dates).ffill()
    # pct_change = (今天收盘 / 昨天收盘) - 1，即日收益率；第一天没有"昨天"所以填 0
    return s.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)


def load_universe(
    data_dir="data/raw",
    mode="stock",
    codes=None,
    benchmark_path=None,
    start=None,
    end=None,
    detail_days=260,
    stock_list_path="stock_list.csv",
    name_col="name",
):
    """读取全部标的，返回对齐后的回测矩阵（Universe）。

    流程总览：
    1. 找出 qfq/ 和 raw/ 里成对存在的 CSV
    2. 逐只调用 process_stock() -> 算出指标和信号的 DataFrame
    3. 取所有股票日期的并集作为统一交易日历
    4. 把每只股票 reindex 到这个日历，填成 (T, S) 矩阵
    5. 构造基准收益；打包成 Universe 返回

    benchmark_path 为空时用"全样本等权组合"作为万得全A的替代基准，
    并在 benchmark_source 中明确标注，避免把替代值误当成真实指数。
    """
    root = Path(data_dir)
    qfq_dir = root / "qfq"
    raw_dir = root / "raw"
    if not qfq_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {qfq_dir}")

    # 找出所有 qfq 文件，从文件名里提取股票代码
    available = []
    for path in qfq_dir.glob("*_daily.csv"):
        code = path.stem.replace("_daily", "")
        available.append(code)
    available.sort()

    # 跳过那些没有对应不复权文件的股票
    missing_raw = []
    for c in available:
        if not (raw_dir / f"{c}_daily.csv").exists():
            missing_raw.append(c)
    if missing_raw:
        print(f"[WARN] 缺少不复权文件，已跳过: {missing_raw}")
    # 只保留那些两个文件都齐全的股票
    complete = []
    for c in available:
        if c not in missing_raw:
            complete.append(c)
    available = complete

    # 如果只想要部分股票（快速验证用），在这里过滤
    if codes is not None:
        wanted = set()
        for c in codes:
            wanted.add(str(c)[-6:])
        filtered = []
        for c in available:
            if c in wanted:
                filtered.append(c)
        available = filtered

    names: dict[str, str] = {} # 所有股票名字, {股票代码, 股票名称}
    list_path = Path(stock_list_path)
    if list_path.exists():
        info = pd.read_csv(list_path, dtype={"code": str})
        for _, row in info.iterrows():
            names[str(row["code"])[-6:]] = str(row.get(name_col, ""))

    frames: dict[str, pd.DataFrame] = {} # 每只股票的dataframe，{股票代码，dataframe}
    for code in available:
        try:
            frames[code] = process_stock(code, data_dir=data_dir, mode=mode)
        except Exception as exc:  # 单个文件损坏不应中断全市场回测
            print(f"[WARN] 跳过 {code}: {exc}")

    if not frames:
        raise ValueError("没有可用的股票数据")

    # 所有股票日期的并集：用 pandas 一次性拼接、去重、排序，
    # 比逐行 Python 循环快很多（5000+ 只股票时差别明显）。
    date_parts = []
    for df in frames.values():
        date_parts.append(df["date"])
    all_dates = pd.concat(date_parts, ignore_index=True)
    dates = pd.DatetimeIndex(sorted(all_dates.unique()))
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)] # 只保留start之后的日期
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)] # 只保留end之前的日期
    if len(dates) < 130:
        raise ValueError(f"有效交易日不足: {len(dates)}")

    T, S = len(dates), len(frames)
    codes_out = list(frames)
    close = np.zeros((T, S), dtype=float)
    high = np.zeros((T, S), dtype=float)  # 当日最高价，用于判断是否封涨停
    returns = np.zeros((T, S), dtype=float)
    listed = np.zeros((T, S), dtype=bool)
    tradable = np.zeros((T, S), dtype=bool)  # 当日收盘是否可以买入
    class_id = np.zeros((T, S), dtype=np.int8)
    signals: dict[str, np.ndarray] = {}
    detail_frames: dict[str, pd.DataFrame] = {}

    # 优先级文字 -> 数字：Oversold2=1, Oversold1=2, ... Other=8
    priority_map = {}
    for i, label in enumerate(PRIORITY_LABELS):
        priority_map[label] = i + 1 # 数字越小priority越高

    # 信号名清单 + 为每种信号建一个全 False 的 (T, S) 矩阵。
    # 放在主循环之前初始化，这样每只股票只需 reindex 一次（见下方）。
    signal_names = [
        "buy", "add", "overbought",
        "sell1", "sell2", "sell",
        "oversold1", "oversold2",
        "oscillation", "other",
        "first_buy", "first_add", "first_overbought",
        "first_sell1", "first_sell2",
        "first_oversold1", "first_oversold2",
    ]
    signals = {}
    for name in signal_names:
        signals[name] = np.zeros((T, S), dtype=bool)

    # ---------- 核心：把每只股票"铺"到统一日历上 ----------
    for j, code in enumerate(codes_out):
        df = frames[code]

        # reindex(dates)：原来 df 的日期只有这只股票自己交易的日子，
        # 现在强行按全市场日历重排。它没交易的日子会出现 NaN（空缺）。
        s = df.set_index("date").reindex(dates)

        # 记录哪些日子是"真的有行情"。这个掩码非常关键：
        # 后面的 ffill 会制造出假价格，必须用 listed 把它们屏蔽掉。
        is_listed = s["close"].notna().to_numpy()
        listed[:, j] = is_listed

        # 前向填充（ffill）：停牌日 price 用上一个交易日的价格替代。
        # 目的只是让矩阵"满格"，这样后面算组合净值时形状统一。
        px = s["close"].astype(float).ffill().to_numpy()
        close[:, j] = px
        # 最高价也前向填充（停牌日沿用前值）；如果数据里没有 high 列，用收盘价代替
        if "high" in s.columns:
            high[:, j] = s["high"].astype(float).ffill().to_numpy()
        else:
            high[:, j] = px

        # 收益率 = 今日价格 / 昨日价格 - 1。
        # 因为 px 已经 ffill 过，停牌日会算出 0%，这正好符合"没交易就没盈亏"。
        r = pd.Series(px).pct_change(fill_method=None).to_numpy()
        # 防御：把 NaN/无穷大换成 0，免得污染净值和指标
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        # 但"上市第一天"和"停牌后的第一天"不能算收益率：
        #   上市第一天没有昨天 -> 没有真实收益
        #   停牌期间用 ffill 顶着，复牌那天的跳空应该算在复牌日，而不是平摊到停牌期
        # np.r_[False, is_listed[:-1]] = "昨天是否有行情"，与今天有行情取交集。
        valid = is_listed & np.r_[False, is_listed[:-1]]
        returns[valid, j] = r[valid]  # 无效的日子保持初始化时的 0

        # ---- 可买入标记（涨停买不进 + 数据异常剔除）----
        # 默认：已上市且有行情 = 可买入
        can_buy = is_listed.copy()
        limit = price_limit(code)
        ret = returns[:, j]  # 已清理过 NaN/inf，且无效日为 0

        # 1) 封涨停：涨幅接近涨跌停上限 且 收盘价≈当日最高价（封板，买不进）
        #    用 99.5% 作为"收在最高价附近"的容差，避免盘中触及涨停但收盘打开的误判
        near_limit = ret >= (limit - 0.01)
        sealed = high[:, j] > 0
        sealed = sealed & (px / np.where(high[:, j] > 0, high[:, j], 1.0) >= 0.995)
        limit_up = near_limit & sealed & valid

        # 2) 数据异常：涨幅超过涨跌停上限 + 2%（新股前5日无涨跌幅限制 或 数据源错误）。
        #    这类价格跳变不是策略能赚到的真实收益，必须剔除，且把该日收益率记 0，
        #    避免已经持有的仓位吃到假收益（用户明确要求不能只记0，所以同时禁止买入）。
        bad_data = (ret > limit + 0.02) & valid
        returns[bad_data, j] = 0.0  # 消除已持仓的假收益污染

        can_buy = can_buy & ~limit_up & ~bad_data
        tradable[:, j] = can_buy

        # 优先级信号原本是文字（如 "Buy"），映射成 1..8 的数字，
        # 存进 class_id 供后面"按同类信号随机补仓"使用；0 = 当天无信号。
        cls = s["signal"].ffill().map(priority_map).fillna(0).to_numpy(dtype=np.int8)
        class_id[:, j] = cls

        # 信号也用同一个 s（已 reindex），不再重复 reindex 一遍。
        # 信号和价格一样，停牌日沿用前一天的状态；但未上市的日子必须用
        # listed 掩码强制为 False，否则还没上市的股票会拿到信号、被选入池。
        for name in signal_names:
            if name in s.columns:
                values = s[name].ffill().fillna(False).astype(bool).to_numpy()
                signals[name][:, j] = values & is_listed

        # 只保留最后 detail_days 天的原始 DataFrame 给 Excel 用，
        # 不再把 2400 天的完整数据留在内存里（5000+ 只股票时省很多内存）。
        detail_frames[code] = df.tail(detail_days).copy()

    # ---------- 市场状态仓位序列（仓位控制用）----------
    # 每个交易日统计：买入类信号数 vs 卖出+震荡类信号数。
    # 买入类占优 -> 满仓 1.0；否则 -> 半仓 0.5。
    # 这样仓位随市场状态动态切换，而不是固定不变。
    buy_names = ["buy", "add", "overbought", "first_buy", "first_add", "first_overbought",
                 "ind_buy", "ind_add", "ind_overbought",
                 "ind_first_buy", "ind_first_add", "ind_first_overbought"]
    sell_names = ["sell1", "sell2", "first_sell1", "first_sell2",
                  "ind_sell1", "ind_sell2", "ind_first_sell1", "ind_first_sell2"]
    osc_names = ["oscillation", "ind_oscillation"]
    buy_count = np.zeros(T, dtype=np.int64)
    def_count = np.zeros(T, dtype=np.int64)
    for name in buy_names:
        if name in signals:
            buy_count += signals[name].sum(axis=1)
    for name in sell_names + osc_names:
        if name in signals:
            def_count += signals[name].sum(axis=1)
    market_exposure = np.where(buy_count > def_count, 1.0, 0.5)

    # ---------- 基准 ----------
    bench = _load_benchmark(benchmark_path, dates)
    if bench is not None:
        # 用户提供了真实指数 CSV（如万得全A），直接用它的日收益
        # 读取文件里的 source 列（若有），明确写出实际数据源，避免误以为是万得全A
        source_detail = ""
        if "source" in df.columns:
            first = df["source"].dropna()
            if len(first):
                source_detail = str(first.iloc[0])
        source = f"基准文件 {benchmark_path}" + (f"（{source_detail}）" if source_detail else "")
    else:
        # 没有基准文件时，用"全样本等权组合"代理市场：
        #   np.where(listed, returns, nan) -> 未上市/停牌的股票当天不参与平均
        #   nanmean(axis=1) -> 沿股票维度求平均，得到"第 t 天所有股票的平均涨跌"
        # 这等价于每天把所有股票等权持有一次（日度再平衡）。
        # 注意：只有当前还活着的股票，存在幸存者偏差，所以下面要写明来源。
        with np.errstate(invalid="ignore"):
            bench = np.nanmean(np.where(listed, returns, np.nan), axis=1)
        bench = np.nan_to_num(bench, nan=0.0, posinf=0.0, neginf=0.0)
        source = "样本内全部股票等权日度再平衡组合（万得全A 缺失时的代理，含幸存者偏差）"

    return Universe(
        dates=dates,
        codes=codes_out,
        names=names,
        close=close,
        returns=returns,
        listed=listed,
        signals=signals,
        class_id=class_id,
        detail_frames=detail_frames,
        benchmark_returns=bench,
        benchmark_source=source,
        market_exposure=market_exposure,
        tradable=tradable,
    )
