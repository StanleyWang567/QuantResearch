"""下载基准日线到 data/benchmark/wind_all_a.csv（供 main.py --benchmark 使用）。

注意：万得全A（881001.WI）没有公开免费接口。本脚本默认抓取"中证全指 000985"
作为最接近的代理，并在输出文件中用 source 列写明真实来源，避免被误认为万得全A。
如果你有万得全A原始数据，直接覆盖该文件即可（至少包含 date,close 两列）。

请在个股下载脚本结束后再运行，以免触发行情接口限流。
"""

import argparse
import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "benchmark" / "wind_all_a.csv"


def _pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def fetch_em(symbol, start, end):
    df = ak.index_zh_hist_em(
        symbol=symbol, period="daily", start_date=start, end_date=end
    )
    return df, f"{symbol}@东方财富(中证全指代理)"


def fetch_csindex(symbol, start, end):
    df = ak.index_hist_csindex(symbol=symbol, start_date=start, end_date=end)
    return df, f"{symbol}@中证指数(中证全指代理)"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", default="H00985",
                   help="默认 H00985=中证全指全收益（与万得全A同为全收益口径）；000985=价格指数")
    p.add_argument("--start", default="20161201")
    p.add_argument("--end", default="20261201")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--retry-wait", type=int, default=60, help="限流后等待秒数")
    args = p.parse_args()

    for name, fn in [("em", fetch_em), ("csindex", fetch_csindex)]:
        for attempt in range(1, args.retries + 1):
            try:
                df, source = fn(args.symbol, args.start, args.end)
                date_col = _pick(df, ["日期", "date", "Date"])
                close_col = _pick(df, ["收盘", "收盘价", "close", "Close"])
                if date_col is None or close_col is None:
                    raise ValueError(f"缺少日期/收盘列: {list(df.columns)}")
                out = pd.DataFrame(
                    {
                        "date": pd.to_datetime(df[date_col], errors="coerce"),
                        "close": pd.to_numeric(df[close_col], errors="coerce"),
                        "source": source,
                    }
                ).dropna()
                out["date"] = out["date"].dt.strftime("%Y-%m-%d")
                out = out.drop_duplicates("date").sort_values("date")
                OUT.parent.mkdir(parents=True, exist_ok=True)
                out.to_csv(OUT, index=False, encoding="utf-8-sig")
                print(f"[OK] {source}: {len(out)} 行 -> {OUT}")
                print("[提示] 这是代理基准，不是万得全A；如需真实数据请覆盖该文件。")
                return
            except Exception as exc:
                print(f"[WARN] {name} 第 {attempt}/{args.retries} 次失败: {type(exc).__name__}: {exc}")
                if attempt < args.retries:
                    time.sleep(args.retry_wait)

    raise SystemExit("所有基准数据源均失败，请稍后重试或手动提供 wind_all_a.csv")


if __name__ == "__main__":
    main()
