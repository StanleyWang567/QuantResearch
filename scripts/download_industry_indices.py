"""下载行业指数日线，供 mode="industry" 的行业信号测试使用。

输出：
  data/industry/qfq/{code}_daily.csv
  data/industry/raw/{code}_daily.csv
  data/industry/industry_list.csv   （code,name,symbol）

默认使用东方财富行业板块（一级）作为行业指数代理；若有申万二级代码清单，
可用 --sw-codes codes.csv（列名 code 或 代码）抓取申万二级指数。
行业指数没有流通股本，outstanding_share 填 1，turnover 填 0；行业规则不依赖这两项。

请在个股下载脚本结束后再运行，以免触发行情接口限流。
"""

import argparse
import re
import time
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "industry"


def _pick(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _normalize(df, code, name):
    date_col = _pick(df, ["日期", "date", "Date"])
    # 兼容东财(收盘/开盘/最高/最低) 与 同花顺(收盘价/开盘价/最高价/最低价) 两套列名
    close_col = _pick(df, ["收盘", "收盘价", "close", "Close"])
    open_col = _pick(df, ["开盘", "开盘价", "open", "Open"])
    high_col = _pick(df, ["最高", "最高价", "high", "High"])
    low_col = _pick(df, ["最低", "最低价", "low", "Low"])
    vol_col = _pick(df, ["成交量", "volume", "Volume"])
    amount_col = _pick(df, ["成交额", "amount", "Amount"])
    if date_col is None or close_col is None:
        raise ValueError(f"缺少日期/收盘列: {list(df.columns)}")

    # 缺列时用 NaN 占位（不要用 pd.NA，否则整列变成 object 类型，fillna 会出问题）
    def numeric_or_nan(col):
        if col:
            return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return np.full(len(df), np.nan)

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "open": numeric_or_nan(open_col),
            "high": numeric_or_nan(high_col),
            "low": numeric_or_nan(low_col),
            "close": pd.to_numeric(df[close_col], errors="coerce").to_numpy(dtype=float),
            "volume": numeric_or_nan(vol_col),
            "amount": numeric_or_nan(amount_col),
            "outstanding_share": 1.0,
            "turnover": 0.0,
            "name": name,
        }
    )
    out = out.dropna(subset=["date", "close"])
    out["high"] = out["high"].fillna(out["close"])
    out["low"] = out["low"].fillna(out["close"])
    out["open"] = out["open"].fillna(out["close"])
    out["code"] = code
    return out.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def _ths_boards():
    """同花顺行业板块列表（接口可用，东财限流时的替代）。"""
    df = ak.stock_board_industry_name_ths()
    boards = []
    for _, row in df.iterrows():
        code = str(row["code"]).strip()
        name = str(row["name"]).strip()
        boards.append((code, name))
    return boards


def _em_boards():
    df = ak.stock_board_industry_name_em()
    name_col = _pick(df, ["板块名称", "名称", "name"])
    code_col = _pick(df, ["板块代码", "代码", "code"])
    if name_col is None:
        raise ValueError(f"行业板块列表缺少名称列: {list(df.columns)}")
    boards = []
    for i, row in df.iterrows():
        name = str(row[name_col])
        code = str(row[code_col]) if code_col else f"IND{i + 1:04d}"
        code = re.sub(r"[^A-Za-z0-9]", "", code).upper()
        boards.append((code, name))
    return boards


def _sw_boards(path):
    df = pd.read_csv(path, dtype=str)
    code_col = _pick(df, ["code", "代码", "symbol"])
    name_col = _pick(df, ["name", "名称", "简称"])
    if code_col is None:
        raise ValueError(f"申万代码清单需含 code 或 代码 列: {list(df.columns)}")
    return [
        (str(r[code_col]).strip(), str(r[name_col]).strip() if name_col else str(r[code_col]).strip())
        for _, r in df.iterrows()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", default="20161201")
    p.add_argument("--end", default="20261201")
    p.add_argument("--source", choices=["em", "ths", "sw"], default="em",
                   help="em=东财, ths=同花顺(东财限流时用), sw=申万(需 --sw-codes)")
    p.add_argument("--sw-codes", default=None, help="申万二级代码清单 CSV（--source sw 时必填）")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--delay", type=float, default=1.5)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--retry-wait", type=int, default=60)
    args = p.parse_args()

    if args.source == "sw" and not args.sw_codes:
        raise SystemExit("--source sw 需要 --sw-codes 指定代码清单")

    if args.source == "sw":
        boards = _sw_boards(args.sw_codes)
    elif args.source == "ths":
        boards = _ths_boards()
    else:
        boards = _em_boards()
    if args.limit:
        boards = boards[: args.limit]

    (OUT / "qfq").mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (code, name) in enumerate(boards, start=1):
        for attempt in range(1, args.retries + 1):
            try:
                if args.source == "sw":
                    raw = ak.index_hist_sw(symbol=code)
                elif args.source == "ths":
                    raw = ak.stock_board_industry_index_ths(
                        symbol=name, start_date=args.start, end_date=args.end,
                    )
                else:
                    raw = ak.stock_board_industry_hist_em(
                        symbol=name, start_date=args.start, end_date=args.end,
                        period="日k", adjust="",
                    )
                df = _normalize(raw, code, name)
                if df.empty:
                    raise ValueError("空数据")
                df.to_csv(OUT / "qfq" / f"{code}_daily.csv", index=False, encoding="utf-8-sig")
                df.to_csv(OUT / "raw" / f"{code}_daily.csv", index=False, encoding="utf-8-sig")
                rows.append({"code": code, "name": name, "symbol": code})
                print(f"[{i}/{len(boards)}] {code} {name}: {len(df)} 行")
                break
            except Exception as exc:
                print(f"[{i}/{len(boards)}] {code} {name} 第 {attempt} 次失败: {type(exc).__name__}: {exc}")
                if attempt == args.retries:
                    break
                time.sleep(args.retry_wait)
        time.sleep(args.delay)

    if rows:
        pd.DataFrame(rows).to_csv(
            OUT / "industry_list.csv", index=False, encoding="utf-8-sig"
        )
        print(f"[OK] 已下载 {len(rows)}/{len(boards)} 个行业指数 -> {OUT}")
    else:
        raise SystemExit("未下载到任何行业指数")


if __name__ == "__main__":
    main()
