import time
from getpass import getpass
from binance.client import Client
import pandas as pd
import numpy as np
from datetime import datetime, timezone

# ==== Parametreler ====
SYMBOL = "ETHUSDT"
INTERVAL = "15m"
EMA_SHORT = 9
EMA_LONG = 50
RSI_PERIOD = 14
TP_PCT = 0.02      # %2
SL_PCT = 0.005     # %0.5
KLINE_LIMIT = 1500  # max tek seferde çekilecek mum sayısı

# ==== Göstergeler ====
def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def rsi(series, period=14):
    delta = series.diff()
    gain = (delta.clip(lower=0)).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

# ==== Sinyal Hesaplama ====
def compute_signal(closes: pd.Series):
    e_short = ema(closes, EMA_SHORT)
    e_long = ema(closes, EMA_LONG)
    r = rsi(closes, RSI_PERIOD)

    latest = closes.index[-1]
    prev = closes.index[-2]

    side = None
    rsi_val = r.loc[latest]

    was_below = e_short.loc[prev] <= e_long.loc[prev]
    now_above = e_short.loc[latest] > e_long.loc[latest]

    was_above = e_short.loc[prev] >= e_long.loc[prev]
    now_below = e_short.loc[latest] < e_long.loc[latest]

    if was_below and now_above and (30 < rsi_val < 70):
        side = "LONG"
    elif was_above and now_below and (30 < rsi_val < 70):
        side = "SHORT"

    return side, rsi_val

# ==== ETH Sinyal Tarayıcı ====
def find_eth_signal(client):
    try:
        klines = client.futures_klines(symbol=SYMBOL, interval=INTERVAL, limit=KLINE_LIMIT)
        df = pd.DataFrame(klines, columns=['open_time','open','high','low','close','volume',
                                           'close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
        df['close'] = df['close'].astype(float)

        closes = df['close']
        side, rsi_val = compute_signal(closes)
        if not side:
            return None

        entry = closes.iloc[-1]
        if side == "LONG":
            sl = entry * (1 - SL_PCT)
            tp = entry * (1 + TP_PCT)
        else:
            sl = entry * (1 + SL_PCT)
            tp = entry * (1 - TP_PCT)

        return {
            'symbol': SYMBOL,
            'side': side,
            'entry': round(entry, 2),
            'stop_loss': round(sl, 2),
            'take_profit': round(tp, 2),
            'RSI': round(rsi_val,2)
        }

    except Exception as e:
        print("Hata:", e)
        return None

# ==== Ana Döngü ====
def main():
    print("ETHUSDT 15m Sinyal Tarayıcı (son 1500 mum)")

    api_key = input("API Key (boş bırakılabilir): ").strip()
    api_secret = getpass("API Secret (boş bırakılabilir): ").strip() if api_key else ''

    client = Client(api_key, api_secret)

    print("\nBaşlatıldı… Sinyal aranıyor...\n")
    while True:
        cand = find_eth_signal(client)
        if cand:
            print("\n=== Sinyal Bulundu ===")
            print("Side =", cand['side'])
            print("Entry =", cand['entry'])
            print("Stop Loss =", cand['stop_loss'])
            print("Take Profit =", cand['take_profit'])
            print("RSI =", cand['RSI'])
            break
        else:
            print(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "- Henüz sinyal yok...")
        time.sleep(30)

if __name__ == "__main__":
    main()
