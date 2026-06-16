"""
Standalone data download script — run once to cache price data as CSV.
The notebook loads from this CSV, avoiding yfinance calls at runtime
(which are slow and rate-limited when run inside nbconvert).
"""
import time
import warnings
warnings.filterwarnings("ignore")

import yfinance as yf
import pandas as pd
from datetime import datetime

START_DATE = "2023-06-01"
END_DATE   = datetime.today().strftime("%Y-%m-%d")
OUTPUT_CSV = "/Users/rishikeshmadhavan/ Python Projects/Risk Project/price_data.csv"

EQUITY_TICKERS   = ["SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "RIO.L"]
BOND_TICKERS     = ["IGLT.L", "SLXX.L"]
COMMODITY_TICKER = ["GLD"]
FX_TICKER        = ["GBPUSD=X"]
BENCHMARK        = ["^FTSE"]
ALL_TICKERS = EQUITY_TICKERS + BOND_TICKERS + COMMODITY_TICKER + FX_TICKER + BENCHMARK

def fetch_one(ticker, start, end, max_retries=3, base_sleep=3):
    delay = base_sleep
    for attempt in range(1, max_retries + 1):
        try:
            df = yf.download(ticker, start=start, end=end,
                             auto_adjust=True, progress=False, actions=False)
            if not df.empty:
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close.name = ticker
                print(f"  {ticker}: {len(close)} rows OK")
                return close
            else:
                print(f"  {ticker}: empty (attempt {attempt})")
        except Exception as e:
            print(f"  {ticker}: {e} (attempt {attempt})")
        if attempt < max_retries:
            print(f"  Waiting {delay}s …")
            time.sleep(delay)
            delay *= 2
    print(f"  {ticker}: FAILED")
    return None

print(f"Downloading {len(ALL_TICKERS)} tickers: {START_DATE} → {END_DATE}")
print()

series_dict = {}
for ticker in ALL_TICKERS:
    s = fetch_one(ticker, START_DATE, END_DATE)
    if s is not None:
        series_dict[ticker] = s
    time.sleep(1.5)   # polite gap between requests

prices = pd.DataFrame(series_dict)
prices.index = pd.to_datetime(prices.index)
prices.index.name = "Date"

print(f"\nSaving {prices.shape} frame to {OUTPUT_CSV}")
prices.to_csv(OUTPUT_CSV)
print("Done.")

# Quick sanity check
loaded = pd.read_csv(OUTPUT_CSV, index_col="Date", parse_dates=True)
print(f"Verified: {loaded.shape[0]} rows, {loaded.shape[1]} cols")
print(f"Columns : {list(loaded.columns)}")
print(f"Range   : {loaded.index[0].date()} → {loaded.index[-1].date()}")
