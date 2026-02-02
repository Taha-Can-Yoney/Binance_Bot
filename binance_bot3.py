"""
Binance Futures Yüksek Olasılıklı Coin Tarayıcı (Esnek ve Sade)
Sadece öneri verir, işlem açmaz.

Özellikler:
- 1 dakikalık mum verisi kullanır
- EMA 9 / EMA 50 kesişimi
- RSI 14 filtresi (genişletilmiş)
- Hacim filtresi (esnek)
- BTC ve ETH trendi opsiyonel
- Formasyon kontrolü opsiyonel
- Bulduğu ilk sinyalde durur
- Stop loss: %0.8, Kar al: %2
"""

import time
from getpass import getpass
from binance.client import Client
import pandas as pd
import numpy as np

# === Ayarlar ===
RSI_PERIOD = 14
EMA_SHORT = 9
EMA_LONG = 50
MIN_VOLUME_MULTIPLIER = 1.2  # gevşetildi
KLINE_LIMIT = 10000
SLEEP_SECONDS = 20
SL_PERCENT = 0.008
TP_PERCENT = 0.02
BB_PERIOD = 20
BB_STD = 2

# === Teknik indikatörler ===
def compute_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def compute_rsi(series, period=14):
    delta = series.diff().dropna()
    up = delta.where(delta > 0, 0.0)
    down = -delta.where(delta < 0, 0.0)
    ma_up = up.ewm(com=period - 1, adjust=False).mean()
    ma_down = down.ewm(com=period - 1, adjust=False).mean()
    rs = ma_up / ma_down
    return 100 - (100 / (1 + rs))

def compute_bollinger(series, period=BB_PERIOD, std=BB_STD):
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std()
    upper = ma + std * sd
    lower = ma - std * sd
    return upper, lower

# === Formasyon tespiti (opsiyonel) ===
def detect_patterns(df):
    patterns = []
    closes = df['close'].values
    if len(closes) < 20:
        return patterns

    upper, lower = compute_bollinger(df['close'])
    if df['close'].iloc[-1] <= lower.iloc[-1]:
        patterns.append("BB Lower Dip")
    elif df['close'].iloc[-1] >= upper.iloc[-1]:
        patterns.append("BB Upper Peak")

    recent = df['close'].iloc[-15:]
    min_idx = recent.idxmin()
    max_idx = recent.idxmax()
    if min_idx > 2 and min_idx < len(recent) - 2:
        left = recent.iloc[:min_idx]
        right = recent.iloc[min_idx+1:]
        if left.max() > recent.iloc[min_idx] and right.max() > recent.iloc[min_idx]:
            patterns.append("Cup")
    if max_idx > 2 and max_idx < len(recent) - 2:
        left = recent.iloc[:max_idx]
        right = recent.iloc[max_idx+1:]
        if left.min() < recent.iloc[max_idx] and right.min() < recent.iloc[max_idx]:
            patterns.append("Inverted Cup")
    return patterns

# === Coin tarayıcı ===
def find_candidate(client):
    # Tüm USDT perpetual coinleri al
    info = client.futures_exchange_info()
    symbols = [s['symbol'] for s in info['symbols']
               if s['status']=='TRADING' and s['contractType']=='PERPETUAL' and s['quoteAsset']=='USDT']

    candidates = []

    for sym in symbols:
        try:
            klines = client.futures_klines(symbol=sym, interval='1m', limit=KLINE_LIMIT)
            df = pd.DataFrame(klines, columns=['open_time','open','high','low','close','volume','close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
            df['close'] = df['close'].astype(float)
            df['volume'] = df['volume'].astype(float)

            df['ema_short'] = compute_ema(df['close'], EMA_SHORT)
            df['ema_long'] = compute_ema(df['close'], EMA_LONG)
            df['rsi'] = compute_rsi(df['close'], RSI_PERIOD)

            vol_mean = df['volume'].rolling(20).mean().iloc[-1]
            current_vol = df['volume'].iloc[-1]
            if current_vol < vol_mean * MIN_VOLUME_MULTIPLIER:
                continue

            latest = df.iloc[-1]
            prev = df.iloc[-2]

            is_long = prev['ema_short'] <= prev['ema_long'] and latest['ema_short'] > latest['ema_long']
            is_short = prev['ema_short'] >= prev['ema_long'] and latest['ema_short'] < latest['ema_long']
            rsi_val = latest['rsi']

            patterns = detect_patterns(df)

            # Daha esnek filtre: formasyon varsa ekstra güven
            if is_long and (25 < rsi_val < 85):
                candidates.append((sym, 'LONG', latest, patterns))
            elif is_short and (15 < rsi_val < 75):
                candidates.append((sym, 'SHORT', latest, patterns))

        except Exception:
            continue

    if not candidates:
        return None

    # En yüksek hacimli coin seç
    best = max(candidates, key=lambda c: c[2]['volume'])
    sym, side, latest, patterns = best
    entry = float(latest['close'])
    sl = entry * (1 - SL_PERCENT) if side == 'LONG' else entry * (1 + SL_PERCENT)
    tp = entry * (1 + TP_PERCENT) if side == 'LONG' else entry * (1 - TP_PERCENT)

    return {
        'symbol': sym,
        'side': side,
        'entry': round(entry, 8),
        'stop_loss': round(sl, 8),
        'take_profit': round(tp, 8),
        'patterns': patterns
    }

# === Ana döngü ===
def main():
    print("Binance Futures Yüksek Olasılıklı Coin Tarayıcı (Esnek)")
    api_key = input("API Key (boş bırakılabilir): ").strip()
    api_secret = getpass("API Secret (boş bırakılabilir): ").strip() if api_key else ''

    try:
        client = Client(api_key, api_secret)
    except Exception as e:
        print("Binance client hatası:", e)
        return

    print("\nBaşlatıldı... 1 dakikalık mumlara göre tarama yapılıyor.\n")
    while True:
        try:
            cand = find_candidate(client)
            if cand:
                print("\n=== Sinyal Bulundu ===")
                print("Coin adı =", cand['symbol'])
                print("Side =", cand['side'])
                print("Entry =", cand['entry'])
                print("Stop Loss =", cand['stop_loss'])
                print("Kar Al =", cand['take_profit'])
                print("Tespit edilen formasyonlar:", cand['patterns'])
                break
            else:
                print(time.strftime('%Y-%m-%d %H:%M:%S'), "- Uygun coin bulunamadı, tekrar deneniyor...")
        except KeyboardInterrupt:
            print("\nDurduruldu.")
            break
        except Exception as e:
            print("Hata:", e)

        time.sleep(SLEEP_SECONDS)

if __name__ == "__main__":
    main()
