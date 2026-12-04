
import argparse
import time
from pathlib import Path
from datetime import datetime

import akshare as ak
import pandas as pd


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STOCK_LIST_PATH = PROJECT_ROOT / "stock_list.csv"

DATA_DIR = PROJECT_ROOT / "data"
QFQ_DIR = DATA_DIR / "raw" / "qfq"
RAW_DIR = DATA_DIR / "raw" / "raw"
LOG_DIR = DATA_DIR / "download_logs"

START_DATE = "20161201"
END_DATE = "20261201"

REQUEST_DELAY = 0.8
RETRY_DELAY = 5
MAX_RETRIES = 3

REQUIRED_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "outstanding_share",
    "turnover",
]


# ============================================================
# Stock list
# ============================================================

def load_stock_list():

    if STOCK_LIST_PATH.exists():

        stocks = pd.read_csv(
            STOCK_LIST_PATH,
            dtype={"code": str, "symbol": str},
        )

    else:

        print("Fetching A-share stock list from AKShare...")

        stocks = ak.stock_info_a_code_name()

        stocks.columns = ["code", "name"]

        stocks["code"] = (
            stocks["code"]
            .astype(str)
            .str.zfill(6)
        )

        def get_symbol(code):

            if code.startswith(("4", "8", "92")):
                market = "bj"

            elif code.startswith(("5", "6")):
                market = "sh"

            else:
                market = "sz"

            return market + code

        stocks["symbol"] = stocks["code"].apply(get_symbol)

        stocks.to_csv(
            STOCK_LIST_PATH,
            index=False,
            encoding="utf-8-sig",
        )

    stocks["code"] = (
        stocks["code"]
        .astype(str)
        .str.zfill(6)
    )

    stocks["symbol"] = (
        stocks["symbol"]
        .astype(str)
        .str.lower()
    )

    stocks = stocks.dropna(subset=["symbol"])

    stocks = stocks.drop_duplicates(subset=["code"])

    stocks = stocks[
        stocks["symbol"].str.match(r"^(sh|sz|bj)\d{6}$")
    ]

    return stocks.reset_index(drop=True)


# ============================================================
# Existing file validation
# ============================================================

def existing_file_is_complete(output_path):

    if not output_path.exists():
        return False

    if output_path.stat().st_size <= 100:
        return False

    try:

        existing = pd.read_csv(output_path)

        if not all(
            col in existing.columns
            for col in REQUIRED_COLUMNS
        ):
            return False

        if existing.empty:
            return False

        dates = pd.to_datetime(
            existing["date"],
            errors="coerce",
        ).dropna()

        if dates.empty:
            return False

        first_date = dates.min()
        last_date = dates.max()

        requested_start = pd.Timestamp(START_DATE)
        requested_end = pd.Timestamp(END_DATE)

        # Require coverage of the requested interval where
        # the stock was actually listed.
        #
        # A newer stock does not need to have data from 2016.
        if (
            first_date <= requested_start
            and last_date >= requested_end
        ):
            return True

        # If the file begins after 2016, it may be a newer
        # listing. Check whether it reaches the requested end.
        if (
            first_date > requested_start
            and last_date >= requested_end
        ):
            return True

        return False

    except Exception:
        return False


# ============================================================
# Download one stock
# ============================================================

def download_one_stock(symbol, code, adjust):

    output_dir = QFQ_DIR if adjust == "qfq" else RAW_DIR

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_dir / f"{code}_daily.csv"

    # Skip complete existing files.
    if existing_file_is_complete(output_path):
        return "skipped"

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            df = ak.stock_zh_a_hist_sina(
                symbol=symbol,
                period="daily",
                start_date=START_DATE,
                end_date=END_DATE,
                adjust=adjust,
            )

            if df is None or df.empty:
                raise ValueError("Empty response")

            missing = [
                col
                for col in REQUIRED_COLUMNS
                if col not in df.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing columns: {missing}"
                )

            df = df[REQUIRED_COLUMNS].copy()

            df["date"] = pd.to_datetime(
                df["date"],
                errors="coerce",
            )

            df = df.dropna(subset=["date"])

            df = df.sort_values("date")

            df = df.drop_duplicates(
                subset=["date"]
            )

            df = df.reset_index(drop=True)

            if df.empty:
                raise ValueError(
                    "No valid rows after cleaning"
                )

            # Ensure returned data is within requested range.
            df = df[
                (df["date"] >= pd.Timestamp(START_DATE))
                & (df["date"] <= pd.Timestamp(END_DATE))
            ]

            if df.empty:
                raise ValueError(
                    "No rows within requested date range"
                )

            # Save to temporary file first.
            temp_path = output_path.with_suffix(".tmp")

            df.to_csv(
                temp_path,
                index=False,
                encoding="utf-8-sig",
            )

            # Replace destination only after successful save.
            temp_path.replace(output_path)

            return f"success:{len(df)}"

        except Exception as e:

            if attempt == MAX_RETRIES:

                return (
                    f"failed:{type(e).__name__}: {e}"
                )

            wait_time = RETRY_DELAY * attempt

            print(
                f"  Retry {attempt}/{MAX_RETRIES} "
                f"for {symbol}: {e}. "
                f"Waiting {wait_time}s..."
            )

            time.sleep(wait_time)

    return "failed:unknown"


# ============================================================
# Main downloader
# ============================================================

def download_stocks(stocks, limit=None):

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QFQ_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if limit is not None:
        stocks = stocks.head(limit)

    stocks = stocks.reset_index(drop=True)

    total = len(stocks)

    print("=" * 65)
    print("AKShare A-share historical data downloader")
    print(f"Stocks: {total}")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print("Adjustments: qfq + raw")
    print(f"Request delay: {REQUEST_DELAY}s")
    print(f"QFQ output: {QFQ_DIR}")
    print(f"RAW output: {RAW_DIR}")
    print("=" * 65)

    results = []

    for index, row in stocks.iterrows():

        code = row["code"]
        symbol = row["symbol"]
        name = row.get("name", "")

        print(
            f"\n[{index + 1}/{total}] "
            f"{code} {name} ({symbol})"
        )

        stock_result = {
            "code": code,
            "name": name,
            "symbol": symbol,
        }

        for adjust in ["qfq", ""]:

            label = "qfq" if adjust == "qfq" else "raw"

            result = download_one_stock(
                symbol=symbol,
                code=code,
                adjust=adjust,
            )

            stock_result[label] = result

            print(f"  {label}: {result}")

            if not result.startswith("skipped"):
                time.sleep(REQUEST_DELAY)

        results.append(stock_result)

        # Save progress every 10 stocks.
        if (index + 1) % 10 == 0:

            progress_path = (
                LOG_DIR / "download_progress.csv"
            )

            pd.DataFrame(results).to_csv(
                progress_path,
                index=False,
                encoding="utf-8-sig",
            )

            ready_count = sum(
                str(r.get("qfq", "")).startswith(
                    ("success", "skipped")
                )
                and str(r.get("raw", "")).startswith(
                    ("success", "skipped")
                )
                for r in results
            )

            print(
                f"\nProgress: {index + 1}/{total} | "
                f"Both files ready: {ready_count}"
            )

    # Save final report.
    report = pd.DataFrame(results)

    report_path = LOG_DIR / (
        f"download_report_"
        f"{datetime.now():%Y%m%d_%H%M%S}.csv"
    )

    report.to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Save failed stocks separately.
    failed = report[
        report["qfq"].astype(str).str.startswith("failed")
        | report["raw"].astype(str).str.startswith("failed")
    ]

    failed_path = LOG_DIR / "failed_stocks.csv"

    failed.to_csv(
        failed_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Summary.
    both_ready = sum(
        str(r.get("qfq", "")).startswith(
            ("success", "skipped")
        )
        and str(r.get("raw", "")).startswith(
            ("success", "skipped")
        )
        for r in results
    )

    print("\n" + "=" * 65)
    print("DOWNLOAD FINISHED")
    print(f"Total stocks processed: {len(report)}")
    print(f"Both files ready: {both_ready}")
    print(f"Stocks with failures: {len(failed)}")
    print(f"Full report: {report_path}")
    print(f"Failed stocks: {failed_path}")
    print("=" * 65)


# ============================================================
# Entry point
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Download only the first N stocks",
    )

    args = parser.parse_args()

    stocks = load_stock_list()

    print(
        f"Loaded {len(stocks)} A-share stocks."
    )

    download_stocks(
        stocks,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
