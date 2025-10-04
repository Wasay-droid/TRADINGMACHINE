# test_mt5.py — quick MT5 connectivity + XAU symbol finder + last 5x M5 bars
import MetaTrader5 as mt5
import pandas as pd

# OPTIONAL: if initialize() fails, set the exact path to your terminal64.exe:
MT5_PATH = None  # e.g., r"C:\Program Files\MetaTrader 5\terminal64.exe"

CANDIDATES = [
    "XAUUSD","XAUUSD.m","XAUUSD.r","XAUUSD.a","XAUUSD.i","XAUUSD.pro",
    "XAUUSDx","GOLD","GOLD.m","XAUUSD."
]

def init():
    ok = mt5.initialize(path=MT5_PATH) if MT5_PATH else mt5.initialize()
    if not ok:
        raise SystemExit(f"MT5 init failed: {mt5.last_error()}")

def find_symbol():
    # If a chart is open, MT5 usually knows the exact symbol already.
    symbols = mt5.symbols_get()
    names = {s.name for s in symbols}
    for s in CANDIDATES:
        if s in names:
            return s
    # Fallback: try to detect any symbol containing 'XAU' and 'USD'
    for s in names:
        n = s.upper()
        if "XAU" in n and "USD" in n:
            return s
    return None

def fetch_last_bars(sym, tf=mt5.TIMEFRAME_M5, n=5):
    if not mt5.symbol_select(sym, True):
        raise SystemExit(f"Symbol select failed for {sym}")
    rates = mt5.copy_rates_from_pos(sym, tf, 0, n)
    if rates is None or len(rates)==0:
        raise SystemExit(f"No rates returned for {sym}")
    df = pd.DataFrame(rates)
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Karachi")
    return df[["timestamp","open","high","low","close","tick_volume"]]

if __name__ == "__main__":
    init()
    acc = mt5.account_info()
    print(f"[OK] Connected. Account: {acc.login}, Broker: {acc.company}")
    sym = find_symbol()
    if not sym:
        mt5.shutdown()
        raise SystemExit("Could not auto-detect XAU symbol. Open the XAUUSD chart in MT5 and re-run.")
    print(f"[OK] Detected symbol: {sym}")
    df = fetch_last_bars(sym, mt5.TIMEFRAME_M5, 5)
    print(df.to_string(index=False))
    mt5.shutdown()
    print("[DONE] MT5 shutdown.")
