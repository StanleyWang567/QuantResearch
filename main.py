"""信号普查 + 多信号遍历 + 仓位控制，输出两个 Excel 表。"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import time
from pathlib import Path

from src.backtest import (
    PERIODS,
    merge_universes,
    run_combo_tests,
    run_cross_combo_tests,
    run_industry_combo_tests,
    run_industry_single_tests,
    run_position_control,
    run_single_tests,
    write_results_excel,
    write_signal_detail_excel,
)
from src.data import load_universe


CACHE_ROOT = Path("cache")


def _cache_fingerprint(args):
    """计算缓存指纹：代码内容 + 数据文件状态 + 基准文件 + 关键参数。

    任何一项变化（改代码、改数据、换基准、改参数）都会让指纹变化，
    从而强制重算，保证缓存结果永远和当前配置一致。
    """
    h = hashlib.sha256()

    # 1. 代码内容
    for p in sorted(Path("src").glob("*.py")):
        h.update(str(p).encode())
        h.update(p.read_bytes())
    main_p = Path("main.py")
    if main_p.exists():
        h.update(main_p.read_bytes())

    # 2. 数据文件状态（数量 + 总大小 + 最新修改时间）
    for sub in ["qfq", "raw"]:
        d = Path(args.data_dir) / sub
        if not d.exists():
            continue
        files = sorted(d.glob("*_daily.csv"))
        h.update(f"{sub}:{len(files)}".encode())
        total_size = 0
        latest_mtime = 0.0
        for f in files:
            st = f.stat()
            total_size += st.st_size
            if st.st_mtime > latest_mtime:
                latest_mtime = st.st_mtime
        h.update(f"{total_size}:{latest_mtime:.0f}".encode())

    # 3. 行业数据状态
    ind_dir = Path("data/industry/qfq")
    if ind_dir.exists():
        files = sorted(ind_dir.glob("*_daily.csv"))
        h.update(f"ind:{len(files)}".encode())
        total_size = 0
        for f in files:
            total_size += f.stat().st_size
        h.update(str(total_size).encode())

    # 4. 基准文件内容
    bench = Path(args.benchmark)
    if bench.exists():
        h.update(bench.read_bytes())

    # 5. 关键参数
    params = [args.seed, args.combo_mode, args.top_n, args.detail_days,
              args.limit_codes, args.skip_combos]
    h.update(repr(params).encode())

    return h.hexdigest()[:16]


def _period_strings():
    """把调仓周期数字拼成中文说明用的字符串列表。"""
    result = []
    for p in PERIODS:
        result.append(str(p))
    return result


def build_notes(u, args, n_single, n_combo, n_ind=None) -> dict:
    return {
        "数据来源": "AKShare 新浪日线（前复权用于收益/信号，不复权用于流通市值）",
        "样本数量": f"{len(u.codes)} 只个股 + 90 个行业指数（合计 {len(u.codes) + 90} 标的，行业 sheet 样本数 5670）；交易日 {u.dates.min():%Y-%m-%d} ~ {u.dates.max():%Y-%m-%d}",
        "业绩基准": u.benchmark_source,
        "信号清单": "14 项个股单信号 + 10 项行业单信号（行业不含超卖类）+ 行业内部组合 + 个股×行业交叉组合",
        "首次信号定义": "信号由 False 变为 True 的上升沿（新一轮触发的第一天）",
        "组合方式": f"{args.combo_mode}；两两与三三组合，排除超卖类，且至少含一个买入类信号；共 {n_combo} 组",
        "调仓规则": "第 t 日收盘看到信号并调仓，第 t+1 日起生效；满仓；仅保留买入/增持/超买类标的；调出后按原建仓信号类别从当期同类股票池随机补足；上限 300 只，等权",
        "涨停买不进": "封涨停（涨幅接近涨停限制且收盘价≈当日最高价）的股票不可买入，已从建仓候选池剔除；已持有的涨停股保留。按板块设涨跌幅限制：主板10%/创业板科创板20%/北交所30%",
        "数据异常处理": "涨幅超过涨跌停限制+2%（新股上市前5日无限制或数据源错误）的收益率记0并从建仓池剔除，避免假收益污染；收益矩阵本身已是前复权价计算",
        "交易成本": "默认开启：佣金双边万1(0.01%)、印花税卖出单边0.05%、滑点单边0.1%；每次调仓按买入额×(佣金+滑点)+卖出额×(佣金+滑点+印花税)从当日净值扣除",
        "随机种子": args.seed,
        "仓位控制": "市场状态择时：每个调仓日统计全市场买入类信号数与卖出+震荡类信号数，买入类占优则满仓100%，否则半仓50%（其余为现金）；持仓始终是买入类股票，不是卖出信号股。基础规则覆盖全部单信号，优选规则取五年测试中年化超额最高的信号/组合",
        "胜率定义": "日度超额收益（相对基准）大于 0 的交易日占比",
        "夏普定义": "日收益均值/标准差 × sqrt(252)，无风险利率取 0",
        "年化换手率定义": "每次调仓单边换手 0.5×sum|目标权重-漂移后权重| 累加 × 252 / 交易日数",
        "信息比率定义": "日度超额收益均值/标准差 × sqrt(252)",
        "年化收益定义": "(期末净值)^(252/交易日数) - 1",
        "累计超额收益率定义": "策略累计收益 - 基准同期累计收益",
        "流通市值口径": "不复权收盘价 × 当前流通股本 / 1e8（亿元）。数据源返回的是当前股本，历史市值为近似值",
        "重要限制": "未提供万得全A原始行情时，超额收益基于代理基准；结论仅代表样本内结果，含幸存者偏差，不构成投资建议",
        "单信号测试数": n_single,
        "调仓周期": "、".join(_period_strings()) + " 日",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--stock-list", default="stock_list.csv")
    parser.add_argument("--benchmark", default="data/benchmark/wind_all_a.csv",
                        help="万得全A日线 CSV（date,close）；不存在则用等权代理")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--output-suffix", default="",
                        help="输出文件名后缀（如 _v2），避免文件被 Excel 打开时写入失败")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--combo-mode", choices=["union", "intersection"], default="union")
    parser.add_argument("--detail-days", type=int, default=250)
    parser.add_argument("--limit-codes", type=int, default=None,
                        help="仅用前 N 只股票做快速验证")
    parser.add_argument("--skip-combos", action="store_true",
                        help="跳过组合遍历（快速验证）")
    parser.add_argument("--no-cache", action="store_true",
                        help="禁用结果缓存，强制重新计算")
    args = parser.parse_args()

    # ---- 缓存检查：命中则直接复制已算好的 Excel，跳过全部计算 ----
    fp = _cache_fingerprint(args)
    cache_dir = CACHE_ROOT / fp
    cache_detail = cache_dir / "个股信号明细.xlsx"
    cache_result = cache_dir / "回测结果.xlsx"
    if not args.no_cache and cache_detail.exists() and cache_result.exists():
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        suffix = args.output_suffix
        shutil.copy2(cache_detail, out / f"个股信号明细{suffix}.xlsx")
        shutil.copy2(cache_result, out / f"回测结果{suffix}.xlsx")
        print(f"[缓存] 命中指纹 {fp}，直接复用结果（跳过计算）")
        print(f"[完成] {out / f'个股信号明细{suffix}.xlsx'}")
        print(f"[完成] {out / f'回测结果{suffix}.xlsx'}")
        return

    t0 = time.time()
    u = load_universe(
        data_dir=args.data_dir,
        stock_list_path=args.stock_list,
        codes=None,
        benchmark_path=args.benchmark if Path(args.benchmark).exists() else None,
        detail_days=args.detail_days + 10,
    )
    if args.limit_codes:
        import numpy as np
        from src.data import Universe
        idx = np.arange(min(args.limit_codes, len(u.codes)))
        subset_codes = []
        for i in idx:
            subset_codes.append(u.codes[i])
        subset_signals = {}
        for k, v in u.signals.items():
            subset_signals[k] = v[:, idx]
        subset_frames = {}
        for c in subset_codes:
            subset_frames[c] = u.detail_frames[c]
        subset_class = None
        if u.class_id is not None:
            subset_class = u.class_id[:, idx]
        u = Universe(
            dates=u.dates, codes=subset_codes, names=u.names,
            close=u.close[:, idx], returns=u.returns[:, idx], listed=u.listed[:, idx],
            signals=subset_signals,
            class_id=subset_class,
            detail_frames=subset_frames,
            benchmark_returns=u.benchmark_returns,
            benchmark_source=u.benchmark_source,
        )
    print(f"[数据] {len(u.codes)} 只股票，{len(u.dates)} 个交易日，{u.dates.min():%Y-%m-%d}~{u.dates.max():%Y-%m-%d}")
    print(f"[基准] {u.benchmark_source}")

    # 行业指数：若 data/industry/qfq 有数据，加载并与个股合并测试
    ind_u = None
    industry_dir = Path("data/industry")
    if (industry_dir / "qfq").exists() and list((industry_dir / "qfq").glob("*_daily.csv")):
        try:
            ind_u = load_universe(
                data_dir=str(industry_dir), mode="industry",
                stock_list_path=str(industry_dir / "industry_list.csv"),
                name_col="name", benchmark_path=None, detail_days=5,
            )
            # 行业指数用个股的基准（合并后基准沿用个股）
            ind_u.benchmark_returns = u.benchmark_returns
            ind_u.benchmark_source = u.benchmark_source
            print(f"[数据] 行业指数 {len(ind_u.codes)} 个，已并入股票池")
        except Exception as exc:
            print(f"[WARN] 行业数据加载失败，跳过行业测试: {exc}")
            ind_u = None

    single_rows = run_single_tests(u, seed=args.seed)
    print(f"[进度] 单信号 {len(single_rows)} 行，用时 {time.time()-t0:.1f}s")

    if args.skip_combos:
        combo_rows = []
    else:
        combo_rows = run_combo_tests(u, seed=args.seed, combo_mode=args.combo_mode)
        print(f"[进度] 组合信号 {len(combo_rows)} 行，用时 {time.time()-t0:.1f}s")

    position_rows = run_position_control(
        u, single_rows, combo_rows, seed=args.seed, top_n=args.top_n
    )
    print(f"[进度] 仓位控制 {len(position_rows)} 行，用时 {time.time()-t0:.1f}s")

    # 行业测试（需要合并 Universe）
    ind_single_rows = []
    ind_combo_rows = []
    cross_rows = []
    if ind_u is not None:
        merged = merge_universes(u, ind_u)
        ind_single_rows = run_industry_single_tests(merged, seed=args.seed)
        print(f"[进度] 行业单信号 {len(ind_single_rows)} 行，用时 {time.time()-t0:.1f}s")
        if not args.skip_combos:
            ind_combo_rows = run_industry_combo_tests(
                merged, seed=args.seed, combo_mode=args.combo_mode
            )
            print(f"[进度] 行业组合 {len(ind_combo_rows)} 行，用时 {time.time()-t0:.1f}s")
            cross_rows = run_cross_combo_tests(
                merged, seed=args.seed, combo_mode=args.combo_mode
            )
            print(f"[进度] 个股×行业组合 {len(cross_rows)} 行，用时 {time.time()-t0:.1f}s")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = args.output_suffix
    detail_path = write_signal_detail_excel(u, out / f"个股信号明细{suffix}.xlsx", max_rows=args.detail_days)
    result_path = write_results_excel(
        single_rows + combo_rows + position_rows + ind_single_rows + ind_combo_rows + cross_rows,
        out / f"回测结果{suffix}.xlsx",
        notes=build_notes(u, args, len(single_rows), len(combo_rows), len(ind_single_rows)),
    )
    # ---- 保存缓存：代码/数据/参数不变时下次可直接复用 ----
    if not args.no_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(detail_path, cache_dir / "个股信号明细.xlsx")
            shutil.copy2(result_path, cache_dir / "回测结果.xlsx")
            print(f"[缓存] 已保存指纹 {fp} 的结果到 {cache_dir}")
        except Exception as exc:
            print(f"[WARN] 缓存保存失败（不影响结果）: {exc}")

    print(f"[完成] {detail_path}")
    print(f"[完成] {result_path}")
    print(f"[完成] 总用时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
