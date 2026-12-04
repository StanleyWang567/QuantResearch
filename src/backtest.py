"""量化信号回测引擎与结果输出。

先看懂这三句话，再看代码：
1. 回测引擎只认 (交易日, 股票) 的 numpy 矩阵，不认 DataFrame。
   weights 是长度 S 的向量（每只股票的权重）；每天用 权重·当日收益 得组合收益。
2. 时序：第 t 日收盘看到信号 -> 收盘调仓 -> 第 t+1 日起生效。
   所以循环里"先算今天的收益，再判断今天是否调仓"，不会用到未来数据。
3. 满仓规则：目标池 = 买入/增持/超买类；被调出的股票空出的仓位，
   从"该股票建仓时所属信号类别"的当期股票池里随机补（种子固定可复现）。

设计要点
--------
* 向量化：组合净值按日点积累加，一次回测只遍历 T 天，不是 T×S 重循环。
* 持仓上限 300，不足 300 只时等权全仓。
* 三种测试共用 run_backtest()，只是传的信号/参数不同：
  单信号普查、组合遍历、仓位控制。
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

from .data import Universe
from .signals import (
    BUY_CLASS_SIGNALS,
    OVERSOLD_SIGNALS,
    PRIORITY,
    SIGNAL_LABELS,
)

PERIODS = [1, 2, 3, 4, 5, 10, 20, 30, 60]

# 需求中的 14 项个股单信号（含 7 项首次信号）
SINGLE_SIGNALS = [
    "buy", "add", "overbought",
    "first_buy", "first_add", "first_overbought",
    "sell1", "sell2",
    "oversold1", "oversold2",
    "first_sell1", "first_sell2",
    "first_oversold1", "first_oversold2",
]

# 仓位控制额外需要"震荡"类信号（不在 14 项单信号清单中，但 50% 仓位规则要求覆盖）
POSITION_SIGNALS = SINGLE_SIGNALS + ["oscillation"]

METRIC_COLUMNS = [
    "累计收益", "年化收益", "累计超额收益率", "年化超额收益率",
    "最大回撤", "夏普", "胜率", "年化换手率", "信息比率",
]

TRADING_DAYS = 252

# 交易成本（按用户要求默认开启）
COMMISSION = 0.0001   # 佣金：双边万1
STAMP_DUTY = 0.0005   # 印花税：卖出单边 0.05%
SLIPPAGE = 0.001      # 滑点：单边 0.1%

def slice_universe(u: Universe, start, end) -> Universe:
    """按日期截取回测区间（比如"过去五年"），返回一个新的 Universe。

    因为所有矩阵的第 0 维都是日期，所以只要构造一个布尔掩码 mask，
    对每个矩阵做 array[mask] 就完成了区间截取，不需要重新计算任何东西。
    detail_frames 留空：截取后的 Universe 只用于回测，不用于写 Excel。
    """
    # 一个长度 T 的布尔数组：日期落在 [start, end] 内的为 True
    mask = (u.dates >= pd.Timestamp(start)) & (u.dates <= pd.Timestamp(end))
    sliced_signals = {}
    for k, v in u.signals.items():
        sliced_signals[k] = v[mask]

    sliced_benchmark = None
    if u.benchmark_returns is not None:
        sliced_benchmark = u.benchmark_returns[mask]

    return Universe(
        dates=u.dates[mask],
        codes=u.codes,
        names=u.names,
        close=u.close[mask],
        returns=u.returns[mask],
        listed=u.listed[mask],
        signals=sliced_signals,
        class_id=None if u.class_id is None else u.class_id[mask],
        detail_frames={},
        benchmark_returns=sliced_benchmark,
        benchmark_source=u.benchmark_source,
        market_exposure=None if u.market_exposure is None else u.market_exposure[mask],
        tradable=None if u.tradable is None else u.tradable[mask],
    )


def _pool_mask(u: Universe, names, t: int, buy_class_only: bool, combo_mode="union") -> np.ndarray:
    """算出第 t 天哪些股票在"股票池"里，返回长度 S 的布尔数组（mask）。

    names = 被测信号（单信号时只有 1 个，组合时有 2~3 个）。
    combo_mode:
        union        = 触发其中任意一个信号就入池（默认）OR operation
        intersection = 必须同时触发所有信号才入池 AND operation
    buy_class_only:
        True  = 再叠加一条"只保留买入/增持/超买类"的过滤（第一~三节规则）
        False = 不过滤，卖出/震荡类也能入池（仓位控制测试用）
    """
    if combo_mode == "intersection":
        # 从"全 True"开始，逐个信号取交集（&=）
        mask = np.ones(u.returns.shape[1], dtype=bool)
        for name in names:
            mask &= u.signals[name][t]
    else:
        # 从"全 False"开始，逐个信号取并集（|=）
        mask = np.zeros(u.returns.shape[1], dtype=bool)
        for name in names:
            mask |= u.signals[name][t]

    # 叠加买入类过滤：先算出当天所有买入类信号的并集 buy，再和 mask 取交集，用以剔除所有卖出，震荡类
    if buy_class_only:
        buy = np.zeros_like(mask)
        # 个股买入类 + 行业买入类（ind_ 前缀）都算买入类
        for name in BUY_CLASS_SIGNALS:
            if name in u.signals:
                buy |= u.signals[name][t]
        for name in INDUSTRY_BUY_CLASSES:
            if name in u.signals:
                buy |= u.signals[name][t]
        mask &= buy
    return mask


def run_backtest(
    u: Universe,
    strategy_signals,
    period: int,
    max_holdings: int = 300,
    seed: int = 42,
    warmup: int = 120,
    position_rule: bool = False,
    combo_mode: str = "union",
):
    """单次回测的核心引擎。返回一个 dict：日收益序列、换手率累加、调仓次数等。

    参数重点：
      strategy_signals = 被测信号列表（单信号 1 个，组合 2~3 个）
      period           = 调仓周期（每 N 个交易日调一次仓）
      warmup           = 跳过前 120 天（MA60/MaxGain 等指标需要预热）
      position_rule    = True 时启用仓位控制（买入类满仓、其他半仓）

    返回给 compute_metrics() 算指标。
    """
    rets = u.returns  # (T, S) 的收益率矩阵
    T, S = rets.shape
    # 起点：跳过预热期，避免用还没算稳的指标
    start = min(warmup, max(0, T - 2))
    if start >= T - 1:
        raise ValueError("回测区间过短")

    # 哪些日子是调仓日：start, start+period, start+2*period ...
    rebalance_days = set(range(start, T, period))

    # ===== 稀疏持仓表示（性能优化的关键）=====
    # 原写法维护长度 S=5580 的权重数组，每天做全数组点乘/乘法；
    # 实际持仓最多 300 只，改成只维护"持仓索引 + 对应权重"两个短数组，
    # 每日计算量从 5580 降到 ≤300，1395 次回测累计快几十倍。
    hold_idx = np.empty(0, dtype=np.int64)   # 股票在Universe codes里的对应坐标（升序）
    hold_w = np.empty(0, dtype=float)        # 对应股票占用的资金比例（权重）
    entry_class = np.zeros(S, dtype=np.int8) # 每只股票建仓时的信号类别
    taken = np.zeros(S, dtype=bool)          # 复用：标记哪些候选已被选中
    daily = np.zeros(T - start, dtype=float)
    turnover_total = 0.0
    n_rebalance = 0
    rng = np.random.default_rng(seed)

    # 目标仓位比例：
    #   普通回测 = 1.0 满仓
    #   仓位控制 = 每天读 u.market_exposure[t]（买入类信号占优满仓，否则半仓），
    #              由全市场信号状态动态决定，而不是按被测信号固定。
    if position_rule and u.market_exposure is not None:
        exposure_series = u.market_exposure
    else:
        exposure_series = None

    # ============ 按天推进主循环 ============
    for t in range(start, T):
        # 第一步：先让"昨天的持仓"吃今天的涨跌，计算收益
        # 只对持仓股做点乘（≤300 项），而不是对全市场 5580 只。
        if t > start and len(hold_idx) > 0:
            hr = rets[t, hold_idx]           # 持仓股当日收益
            rp = float(hold_w @ hr)          # 组合当日收益率
            daily[t - start] = rp
            # 权重随价格漂移：涨的权重变大、跌的变小，再按组合收益归一化
            denom = 1.0 + rp
            if abs(denom) < 1e-12:
                denom = 1e-12
            hold_w = hold_w * (1.0 + hr) / denom

        # 第二步：今天不是调仓日就跳过
        if t not in rebalance_days:
            continue

        # 第三步：调仓日 —— 算出今天哪些股票进池。
        # 解读 A：持仓始终是买入类股票（不是卖出信号股）；仓位高低由市场状态调节。
        if position_rule:
            # 全部买入类股票的并集 = 基础组合
            buy_pool = np.zeros(S, dtype=bool)
            for name in BUY_CLASS_SIGNALS + INDUSTRY_BUY_CLASSES:
                if name in u.signals:
                    buy_pool |= u.signals[name][t]
            # 被测信号的原始池
            signal_pool = _pool_mask(
                u, strategy_signals, t,
                buy_class_only=False, combo_mode=combo_mode,
            )
            # 被测信号含买入类 -> 限制在该信号 ∩ 买入类；否则（卖出/震荡类）用全部买入类
            has_buy_sig = False
            for name in strategy_signals:
                if name in BUY_CLASS_SIGNALS or name in INDUSTRY_BUY_CLASSES:
                    has_buy_sig = True
                    break
            pool = signal_pool & buy_pool if has_buy_sig else buy_pool
        else:
            pool = _pool_mask(
                u, strategy_signals, t,
                buy_class_only=True, combo_mode=combo_mode,
            )
        if not pool.any():
            # 池子为空时保留原持仓，避免违背"全程满仓"
            continue

        # 持仓中仍在池里的留下，不在池里的调出
        if len(hold_idx) > 0:
            in_pool = pool[hold_idx] #in_pool 是一个boolean array
            kept_idx = hold_idx[in_pool]
            kept_w = hold_w[in_pool]
            removed_idx = hold_idx[~in_pool] # ~是Not
        else:
            kept_idx = np.empty(0, dtype=np.int64)
            kept_w = np.empty(0, dtype=float)
            removed_idx = np.empty(0, dtype=np.int64)

        # 候选池 = 今天所有可买股票；标记已选中的（先标记保留的）
        # 涨停封板 / 数据异常 的股票不可买入（用户要求：不能把钱分配给买不进的股票）。
        # 已持有的涨停股不受影响（kept_idx 不在这里过滤）。
        if u.tradable is not None:
            buyable_pool = pool & u.tradable[t]
        else:
            buyable_pool = pool
        candidates = np.flatnonzero(buyable_pool)
        taken[:] = False
        taken[kept_idx] = True
        n_kept = len(kept_idx)
        # 目标持仓数 = min(300, 可买池大小)；减去已保留的，就是要新补的槽位
        slots = min(max_holdings, int(buyable_pool.sum())) - n_kept

        # 核心规则：每调出一只，从"它建仓时的信号类别"对应的当期池里随机补一只。
        # 用 numpy 布尔索引一次筛出同类候选，替代原来对 5580 个元素的 Python 遍历。
        cand_cls = u.class_id[t, candidates]  # 候选股当天的信号类别（只算一次）
        new_picks = []
        for old in removed_idx:
            if slots <= 0:
                break
            cls = entry_class[old]
            same = candidates[(cand_cls == cls) & ~taken[candidates]]
            if same.size == 0:               # 同类候选为空 -> 退回整个候选池
                same = candidates[~taken[candidates]]
            if same.size == 0:
                break
            pick = int(rng.choice(same))
            taken[pick] = True
            new_picks.append(pick)
            slots -= 1

        # 还有空槽就从池子里随便挑补足
        if slots > 0:
            rest = candidates[~taken[candidates]]
            if rest.size > 0:
                k = min(slots, rest.size)
                for pick in rng.choice(rest, size=k, replace=False):
                    taken[int(pick)] = True
                    new_picks.append(int(pick))

        # 组装最终持仓：保留的 + 新补的，按索引升序（与原实现一致）
        if new_picks:
            chosen = np.concatenate([kept_idx, np.asarray(new_picks, dtype=np.int64)])
        else:
            chosen = kept_idx
        chosen.sort()
        n = len(chosen)
        # 动态仓位：每个调仓日读取当天市场状态决定的仓位比例
        exposure = exposure_series[t] if exposure_series is not None else 1.0
        w_new = exposure / n if n > 0 else 0.0

        # 单边换手 = 0.5 × Σ|新权重 - 旧权重|，用拆分公式避免构造全长大数组：
        #   保留股: |w_new - 旧权重|；调出股: 旧权重；新买入: w_new
        if n > 0:
            turnover = float(np.abs(w_new - kept_w).sum())
            turnover += float(hold_w[~pool[hold_idx]].sum()) if len(hold_idx) else 0.0
            turnover += w_new * len(new_picks)
            one_way = 0.5 * turnover
            turnover_total += one_way

            # ---- 交易成本（用户要求默认开启）----
            # 权重守恒：买入总额 = 卖出总额 = one_way。
            # 买入成本 = one_way × (佣金 + 滑点)
            # 卖出成本 = one_way × (佣金 + 滑点 + 印花税)
            cost = one_way * (2 * COMMISSION + 2 * SLIPPAGE + STAMP_DUTY)
            daily[t - start] -= cost  # 从当日净值扣除摩擦成本

            hold_idx = chosen
            hold_w = np.full(n, w_new, dtype=float)
            entry_class[chosen] = u.class_id[t, chosen]
        n_rebalance += 1

    # daily[0] 是起点当天（还没持仓，收益为 0），返回时去掉它
    return {
        "daily": daily[1:],
        "turnover_total": turnover_total,
        "n_rebalance": n_rebalance,
        "start": start,
    }


def compute_metrics(run: dict, u: Universe) -> dict:
    """把一次回测的日收益序列算成需求要求的 9 个绩效指标。"""
    d = np.asarray(run["daily"], dtype=float)  # 策略每日收益
    n = len(d)
    # 基准收益要和策略收益"同一天"对齐：run["start"]+1 对应 d[0]
    bench = np.asarray(u.benchmark_returns[run["start"] + 1:], dtype=float)
    if n == 0 or len(bench) != n:
        return {col: np.nan for col in METRIC_COLUMNS}

    # 净值曲线：把每日收益累乘起来，起点是 1
    nav = np.cumprod(1.0 + d)
    bench_nav = np.cumprod(1.0 + bench)

    # 累计收益 = 期末净值 - 1
    cum_ret = float(nav[-1] - 1.0)
    bench_cum = float(bench_nav[-1] - 1.0)
    # 年化收益 = 期末净值^(252/交易日数) - 1
    years = n / TRADING_DAYS
    ann_ret = float(nav[-1] ** (1.0 / years) - 1.0) if nav[-1] > 0 else -1.0
    bench_ann = float(bench_nav[-1] ** (1.0 / years) - 1.0) if bench_nav[-1] > 0 else -1.0

    # 最大回撤 = 净值 / 历史最高净值 - 1 的最小值（最惨的那次回撤）
    drawdown = nav / np.maximum.accumulate(nav) - 1.0
    mdd = float(drawdown.min())

    # 夏普 = 日均收益 / 日收益标准差 × √252（无风险利率取 0）
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    sharpe = float(d.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else 0.0

    # 超额收益 = 策略收益 - 基准收益（逐日），后面 IR 和胜率都基于它
    active = d - bench
    # 信息比率 = 日均超额 / 超额标准差 × √252（衡量超额收益的稳定性）
    asd = float(active.std(ddof=1)) if n > 1 else 0.0
    ir = float(active.mean() / asd * math.sqrt(TRADING_DAYS)) if asd > 0 else 0.0
    # 胜率 = 跑赢基准的交易日占比（注意：是日度超额>0，不是逐笔交易）
    win_rate = float((active > 0).mean())

    # 年化换手率 = 累计单边换手 × 252 / 交易日数
    ann_turnover = float(run["turnover_total"] * TRADING_DAYS / n)

    return {
        "累计收益": cum_ret,
        "年化收益": ann_ret,
        "累计超额收益率": cum_ret - bench_cum,
        "年化超额收益率": ann_ret - bench_ann,
        "最大回撤": mdd,
        "夏普": sharpe,
        "胜率": win_rate,
        "年化换手率": ann_turnover,
        "信息比率": ir,
    }


def signal_display(name):
    """信号显示名：行业信号加前缀 ind_，显示成"行业-XX"。"""
    if name.startswith("ind_"):
        base = name[4:]
        return "行业-" + SIGNAL_LABELS.get(base, base)
    return SIGNAL_LABELS.get(name, name)


def _result_row(section, label, signals, period, window, metrics, u, extra=None):
    signal_labels = []
    for s in signals:
        signal_labels.append(signal_display(s))
    row = {
        "类别": section,
        "策略": label,
        "信号": " + ".join(signal_labels),
        "调仓周期(日)": period,
        "回测区间": window,
        "样本数": len(u.codes),
        "基准来源": u.benchmark_source,
    }
    row.update(metrics)
    if extra:
        row.update(extra)
    return row

# 每个信号
def run_single_tests(u: Universe, seed=42, periods=PERIODS):
    """第二节：单信号独立普查。14 个信号 × 9 个周期 = 126 行结果。"""
    # 测试区间 = 过去五年（需求规定）
    end = u.dates.max()
    start = end - pd.DateOffset(years=5)
    window = slice_universe(u, start, end)
    rows = []
    # 每个信号单独跑一遍，不叠加其他信号；seed 里带上 i 和 period 保证可复现
    for i, name in enumerate(SINGLE_SIGNALS):
        for period in periods:
            run = run_backtest(window, [name], period, seed=seed + i * 101 + period)
            rows.append(
                _result_row(
                    "单信号", SIGNAL_LABELS[name], [name], period,
                    f"{window.dates.min():%Y-%m-%d}~{window.dates.max():%Y-%m-%d}",
                    compute_metrics(run, window), window,
                )
            )
    return rows


def merge_universes(stock_u: Universe, ind_u: Universe) -> Universe:
    """把个股和行业指数合并成一个 Universe，行业信号加 ind_ 前缀区分。

    合并后股票池 = 个股 + 行业指数，行业信号名变成 ind_buy / ind_add 等。
    基准沿用个股的基准（行业指数是被交易标的，不是基准）。
    """
    import numpy as np

    codes = list(stock_u.codes) + list(ind_u.codes)
    signals = {}
    # 先给个股信号补齐行业列（行业没有个股信号 -> False）
    for name, matrix in stock_u.signals.items():
        pad = np.zeros((ind_u.returns.shape[0], ind_u.returns.shape[1]), dtype=bool)
        signals[name] = np.concatenate([matrix, pad], axis=1)
    # 行业信号加前缀，补齐个股列（个股没有行业信号 -> False）
    for name, matrix in ind_u.signals.items():
        pad = np.zeros((stock_u.returns.shape[0], stock_u.returns.shape[1]), dtype=bool)
        signals["ind_" + name] = np.concatenate([pad, matrix], axis=1)

    class_id = np.concatenate([stock_u.class_id, ind_u.class_id], axis=1)
    return Universe(
        dates=stock_u.dates,
        codes=codes,
        names=dict(stock_u.names, **ind_u.names),
        close=np.concatenate([stock_u.close, ind_u.close], axis=1),
        returns=np.concatenate([stock_u.returns, ind_u.returns], axis=1),
        listed=np.concatenate([stock_u.listed, ind_u.listed], axis=1),
        signals=signals,
        class_id=class_id,
        detail_frames=stock_u.detail_frames,
        benchmark_returns=stock_u.benchmark_returns,
        benchmark_source=stock_u.benchmark_source,
        market_exposure=stock_u.market_exposure,
        tradable=np.concatenate([stock_u.tradable, ind_u.tradable], axis=1),
    )


# 行业信号清单：指数规则不含超卖类（需求："行业不含超卖类信号"）
INDUSTRY_SIGNALS = [
    "ind_buy", "ind_add", "ind_overbought",
    "ind_first_buy", "ind_first_add", "ind_first_overbought",
    "ind_sell1", "ind_sell2",
    "ind_first_sell1", "ind_first_sell2",
]
INDUSTRY_BUY_CLASSES = ["ind_buy", "ind_add", "ind_overbought",
                        "ind_first_buy", "ind_first_add", "ind_first_overbought"]


def _combo_signals():
    """两两/三三组合，排除超卖类，且至少含一个买入类信号。"""
    base = []
    for s in SINGLE_SIGNALS:
        if s not in OVERSOLD_SIGNALS:
            base.append(s)
    combos = []
    for size in (2, 3):
        for combo in itertools.combinations(base, size):
            # 至少含一个买入类信号才保留
            has_buy = False
            for s in combo:
                if s in BUY_CLASS_SIGNALS:
                    has_buy = True
                    break
            if has_buy:
                combos.append(combo)
    return combos


def run_combo_tests(u: Universe, seed=42, periods=PERIODS, combo_mode="union"):
    """第三节：多信号组合遍历。

    _combo_signals() 生成所有两两/三三组合（排除超卖类），每组 × 9 个周期。
    combo_mode 决定"组合"的语义：并集（触发任一）或交集（同时触发）。
    """
    end = u.dates.max()
    start = end - pd.DateOffset(years=5)
    window = slice_universe(u, start, end)
    rows = []
    for i, combo in enumerate(_combo_signals()):
        combo_labels = []
        for s in combo:
            combo_labels.append(SIGNAL_LABELS.get(s, s))
        for period in periods:
            run = run_backtest(
                window, list(combo), period,
                seed=seed + 10000 + i * 37 + period, combo_mode=combo_mode,
            )
            rows.append(
                _result_row(
                    "组合信号",
                    " × ".join(combo_labels),
                    list(combo), period,
                    f"{window.dates.min():%Y-%m-%d}~{window.dates.max():%Y-%m-%d}",
                    compute_metrics(run, window), window,
                    {"组合方式": combo_mode},
                )
            )
    return rows


def run_position_control(u: Universe, single_rows, combo_rows, seed=42, top_n=5, periods=PERIODS):
    """第四节：仓位控制测试（回测区间 = 过去十年）。

    分两部分：
      4.1 基础规则 —— 全部单信号（含震荡）都叠加"买入类满仓/震荡卖出类半仓"
      4.2 进阶规则 —— 只取五年普查中年化超额最高的信号/组合（top_n 个）来复测
    """
    start, end = u.dates.min(), u.dates.max()  # 十年 = 数据全区间
    window = slice_universe(u, start, end)
    rows = []

    # 4.1 基础规则：全部单信号（含震荡）在十年区间叠加仓位调节
    for i, name in enumerate(POSITION_SIGNALS):
        for period in periods:
            run = run_backtest(
                window, [name], period, seed=seed + 50000 + i * 101 + period,
                position_rule=True,
            )
            rows.append(
                _result_row(
                    "仓位控制-基础规则", SIGNAL_LABELS[name], [name], period,
                    f"{window.dates.min():%Y-%m-%d}~{window.dates.max():%Y-%m-%d}",
                    compute_metrics(run, window), window,
                    {"仓位规则": "市场状态择时：买入类信号占优满仓 / 卖出震荡占优半仓"},
                )
            )

    # 4.2 进阶规则：取五年测试中年化超额最高的若干信号/组合，在十年区间复测
    def ranking(rows_):
        """每个策略取它 9 个周期里最好的年化超额，再按这个指标排出前 top_n。"""
        best = {}
        for r in rows_:
            key = r["策略"]
            val = r["年化超额收益率"]
            if key not in best or val > best[key]:
                best[key] = val
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:top_n]

    selected = []
    for s, _ in ranking(single_rows):
        selected.append(("单信号", s))
    for s, _ in ranking(combo_rows):
        selected.append(("组合信号", s))

    lookup = {}
    for r in single_rows + combo_rows:
        lookup.setdefault(r["策略"], r)
    for section, label in selected:
        source = lookup[label]
        signal_names = []
        for s, text in SIGNAL_LABELS.items():
            if text == label:
                signal_names.append(s)
        if not signal_names:
            parts = source["信号"].split(" + ")
            for t in parts:
                signal_names.append(t.strip())
            # 展示名 -> 内部名
            reverse = {}
            for k, v in SIGNAL_LABELS.items():
                reverse[v] = k
            mapped = []
            for t in signal_names:
                mapped.append(reverse.get(t, t))
            signal_names = mapped
        for period in periods:
            run = run_backtest(
                window, signal_names, period, seed=seed + 70000 + period,
                position_rule=True,
            )
            rows.append(
                _result_row(
                    "仓位控制-优选", label, signal_names, period,
                    f"{window.dates.min():%Y-%m-%d}~{window.dates.max():%Y-%m-%d}",
                    compute_metrics(run, window), window,
                    {"仓位规则": "市场状态择时：买入类信号占优满仓 / 卖出震荡占优半仓", "来源": section},
                )
            )
    return rows


def run_industry_single_tests(u: Universe, seed=42, periods=PERIODS):
    """行业单信号普查：10 项行业信号 × 9 周期（行业不含超卖类）。"""
    end = u.dates.max()
    start = end - pd.DateOffset(years=5)
    window = slice_universe(u, start, end)
    rows = []
    for i, name in enumerate(INDUSTRY_SIGNALS):
        for period in periods:
            run = run_backtest(window, [name], period, seed=seed + 30000 + i * 101 + period)
            rows.append(
                _result_row(
                    "行业单信号", signal_display(name), [name], period,
                    f"{window.dates.min():%Y-%m-%d}~{window.dates.max():%Y-%m-%d}",
                    compute_metrics(run, window), window,
                )
            )
    return rows


def _industry_combos():
    """行业内部两两/三三组合：至少含一个买入类行业信号。"""
    combos = []
    for size in (2, 3):
        for combo in itertools.combinations(INDUSTRY_SIGNALS, size):
            has_buy = False
            for s in combo:
                if s in INDUSTRY_BUY_CLASSES:
                    has_buy = True
                    break
            if has_buy:
                combos.append(combo)
    return combos


def run_industry_combo_tests(u: Universe, seed=42, periods=PERIODS, combo_mode="union"):
    """行业内部组合遍历。"""
    end = u.dates.max()
    start = end - pd.DateOffset(years=5)
    window = slice_universe(u, start, end)
    rows = []
    for i, combo in enumerate(_industry_combos()):
        labels = []
        for s in combo:
            labels.append(signal_display(s))
        for period in periods:
            run = run_backtest(
                window, list(combo), period,
                seed=seed + 40000 + i * 37 + period, combo_mode=combo_mode,
            )
            rows.append(
                _result_row(
                    "行业组合", " × ".join(labels), list(combo), period,
                    f"{window.dates.min():%Y-%m-%d}~{window.dates.max():%Y-%m-%d}",
                    compute_metrics(run, window), window,
                    {"组合方式": combo_mode},
                )
            )
    return rows


def run_cross_combo_tests(u: Universe, seed=42, periods=PERIODS, combo_mode="union"):
    """个股×行业交叉组合：一个个股信号 + 一个行业信号，覆盖"个股、行业信号之间各类组合"。

    组合池 = 个股触发该信号 或 行业触发该信号（union 模式），
    买入类过滤同时覆盖个股和行业的买入类信号。
    """
    end = u.dates.max()
    start = end - pd.DateOffset(years=5)
    window = slice_universe(u, start, end)
    rows = []
    for i, stock_sig in enumerate(SINGLE_SIGNALS):
        if stock_sig in OVERSOLD_SIGNALS:
            continue
        for j, ind_sig in enumerate(INDUSTRY_SIGNALS):
            for period in periods:
                run = run_backtest(
                    window, [stock_sig, ind_sig], period,
                    seed=seed + 60000 + i * 1000 + j * 37 + period,
                    combo_mode=combo_mode,
                )
                rows.append(
                    _result_row(
                        "个股×行业组合",
                        signal_display(stock_sig) + " × " + signal_display(ind_sig),
                        [stock_sig, ind_sig], period,
                        f"{window.dates.min():%Y-%m-%d}~{window.dates.max():%Y-%m-%d}",
                        compute_metrics(run, window), window,
                        {"组合方式": combo_mode},
                    )
                )
    return rows


# ---------------------------------------------------------------- 输出 Excel

def _cell_value(value):
    """Excel 写入前的类型转换：numpy 数字 -> python 数字，NaN/Inf -> 空格。"""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def _write_sheet(ws, frame: pd.DataFrame, percent_cols=()):
    """把一个 DataFrame 写进 openpyxl 的 write_only 工作表。

    write_only 模式很省内存（适合几十万行明细），但不能回头修改单元格，
    所以百分比格式要在写入那一刻就设好（用 WriteOnlyCell）。
    """
    columns = list(frame.columns)
    ws.append(columns)
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for col, value in zip(columns, row):
            cell = WriteOnlyCell(ws, value=_cell_value(value))
            if col in percent_cols:
                cell.number_format = "0.00%"
            cells.append(cell)
        ws.append(cells)


def write_signal_detail_excel(u: Universe, path, max_rows=250):
    """交付物一：全市场个股近一年（约 250 个交易日）的数据和触发条件。

    数据来源是 data.py 里为每个股票保留的 detail_frames（最后 260 天），
    这里再取最后 250 天。每行一只股票一天，列出所有指标、信号标记和最终信号。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("个股信号明细")
    signal_cols = PRIORITY + [
        "sell1", "sell2", "first_buy", "first_add", "first_overbought",
        "first_sell1", "first_sell2", "first_oversold1", "first_oversold2",
    ]
    base_cols = [
        "date", "open", "high", "low", "close", "volume", "amount",
        "turnover", "market_cap_100m", "MA5", "MA60", "BIAS60",
        "MaxGain_120", "MA60_Up_3Days", "MA60_Down_3Days",
    ]
    header = ["code", "name"]
    for c in base_cols:
        header.append(c)
    for c in signal_cols:
        header.append(c)
    header.append("signal")
    ws.append(header)
    for code in u.codes:
        df = u.detail_frames[code].tail(max_rows)
        if df.empty:
            continue
        name = u.names.get(code, "")
        for row in df.itertuples(index=False, name=None):
            r = dict(zip(df.columns, row))
            values = [code, name]
            for c in base_cols:
                values.append(r.get(c))
            for c in signal_cols:
                values.append(r.get(c))
            values.append(r.get("signal"))
            converted = []
            for v in values:
                converted.append(_cell_value(v))
            ws.append(converted)
    wb.save(path)
    return path


def write_results_excel(rows, path, notes=None):
    """交付物二：把所有回测结果写进一个多页 Excel。

    分页：单信号 / 组合信号 / 仓位控制_基础 / 仓位控制_优选 / 候选策略池 / 说明。
    notes 是 main.py 传进来的口径说明，写进"说明"页。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook(write_only=True)

    sections = [
        ("单信号", "单信号"),
        ("组合信号", "组合信号"),
        ("行业单信号", "行业单信号"),
        ("行业组合", "行业组合"),
        ("个股×行业组合", "个股行业组合"),
        ("仓位控制-基础规则", "仓位控制_基础"),
        ("仓位控制-优选", "仓位控制_优选"),
    ]
    percent_cols = set(METRIC_COLUMNS) - {"夏普", "年化换手率", "信息比率"}
    for key, sheet_name in sections:
        section_rows = []
        for r in rows:
            if r["类别"] == key:
                section_rows.append(r)
        frame = pd.DataFrame(section_rows)
        if frame.empty:
            continue
        ws = wb.create_sheet(sheet_name)
        _write_sheet(ws, frame, percent_cols)

    # 需求：遍历后形成候选策略池。按年化超额收益排序，单信号与组合共同参与。
    pool_source = []
    for r in rows:
        if r["类别"] in ("单信号", "组合信号"):
            pool_source.append(r)
    if pool_source:
        pool = pd.DataFrame(pool_source)
        pool = pool.sort_values("年化超额收益率", ascending=False).head(30)
        pool_cols = [
            "策略", "类别", "信号", "调仓周期(日)", "年化超额收益率",
            "累计超额收益率", "夏普", "最大回撤", "信息比率", "样本数",
        ]
        ws = wb.create_sheet("候选策略池")
        _write_sheet(ws, pool[pool_cols], percent_cols)

    ws = wb.create_sheet("说明")
    ws.append(["项目", "说明"])
    for k, v in (notes or {}).items():
        ws.append([k, v])
    wb.save(path)
    return path
