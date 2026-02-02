"""
Binance Futures Yüksek Olasılıklı Coin Tarayıcı
Sadece öneri verir, işlem açmaz.

Özellikler:
- 1 dakikalık mum verisi kullanır
- EMA 9 / EMA 50 kesişimi
- RSI 14 filtresi
- Hacim filtresi (son 20 mum ortalamasının 1.5 katı)
- BTC ve ETH trendine göre sinyal üretir
- Çanak, kulp, double top/bottom ve Bollinger bantları kontrolü
- Bulduğu ilk sinyalde durur
- Stop loss: %0.8, Kar al: %2
"""

import time
from getpass import getpass
from binance.client import Client
import pandas as pd
import numpy as np
from datetime import datetime, timezone

# === Ayarlar ===
RSI_PERIOD = 14
EMA_SHORT = 9
EMA_LONG = 50
MIN_VOLUME_MULTIPLIER = 1.5
KLINE_LIMIT = 500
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
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_bollinger(series, period=BB_PERIOD, std=BB_STD):
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std()
    upper = ma + std * sd
    lower = ma - std * sd
    return upper, lower

# === BTC ve ETH trend kontrolü ===
def get_market_trend(client):
    trend = {}
    for sym in ['BTCUSDT', 'ETHUSDT']:
        klines = client.futures_klines(symbol=sym, interval='1m', limit=50)
        df = pd.DataFrame(klines, columns=['open_time','open','high','low','close','volume','close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
        df['close'] = df['close'].astype(float)
        df['ema_short'] = compute_ema(df['close'], EMA_SHORT)
        df['ema_long'] = compute_ema(df['close'], EMA_LONG)

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        if prev['ema_short'] <= prev['ema_long'] and latest['ema_short'] < latest['ema_long']:
            trend[sym] = 'DOWN'
        elif prev['ema_short'] >= prev['ema_long'] and latest['ema_short'] > latest['ema_long']:
            trend[sym] = 'UP'
        else:
            trend[sym] = 'SIDE'

    if trend['BTCUSDT'] == trend['ETHUSDT']:
        return trend['BTCUSDT']
    else:
        return 'NEUTRAL'

# === Formasyon tespiti ===
def detect_patterns(df):
    patterns = []

    closes = df['close'].values
    if len(closes) < 20:
        return patterns

    # Bollinger bantları
    upper, lower = compute_bollinger(df['close'])
    if df['close'].iloc[-1] <= lower.iloc[-1]:
        patterns.append("BB Lower Dip")
    elif df['close'].iloc[-1] >= upper.iloc[-1]:
        patterns.append("BB Upper Peak")

    # Basit çanak / ters çanak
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

    # Kulp (Cup & Handle) basit tespiti: son 20 mum içinde cup + küçük düşüş
    if len(recent) >= 20:
        cup = recent[:15]
        handle = recent[15:]
        if cup.min() < cup.iloc[0] and cup.min() < cup.iloc[-1] and handle.max() < cup.max():
            patterns.append("Cup & Handle")

    # Double Top / Double Bottom
    if len(recent) >= 5:
        if recent.iloc[-5] < recent.iloc[-3] > recent.iloc[-1]:
            patterns.append("Double Top")
        if recent.iloc[-5] > recent.iloc[-3] < recent.iloc[-1]:
            patterns.append("Double Bottom")

    return patterns

# === Coin tarayıcı ===
def find_candidate(client):
    market_trend = get_market_trend(client)
    if market_trend == 'NEUTRAL':
        return None  # Belirsiz piyasa, sinyal yok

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
            rsi = compute_rsi(df['close'], RSI_PERIOD)
            df = df.iloc[len(df)-len(rsi):].copy()
            df['rsi'] = rsi.values

            vol_mean = df['volume'].rolling(20).mean().iloc[-1]
            current_vol = df['volume'].iloc[-1]
            if current_vol < vol_mean * MIN_VOLUME_MULTIPLIER:
                continue

            latest = df.iloc[-1]
            prev = df.iloc[-2]

            is_long = (prev['ema_short'] <= prev['ema_long']) and (latest['ema_short'] > latest['ema_long'])
            is_short = (prev['ema_short'] >= prev['ema_long']) and (latest['ema_short'] < latest['ema_long'])
            rsi_val = latest['rsi']

            # Formasyon kontrolü
            patterns = detect_patterns(df)
            if not patterns:
                continue

            # BTC/ETH trendine göre filtrele
            if is_long and market_trend == 'UP' and (30 < rsi_val < 80):
                candidates.append((sym, 'LONG', latest, patterns))
            elif is_short and market_trend == 'DOWN' and (20 < rsi_val < 70):
                candidates.append((sym, 'SHORT', latest, patterns))

        except Exception:
            continue

    if not candidates:
        return None

    best = max(candidates, key=lambda c: c[2]['volume'])
    sym, side, latest, patterns = best
    entry = float(latest['close'])

    if side == 'LONG':
        sl = entry * (1 - SL_PERCENT)
        tp = entry * (1 + TP_PERCENT)
    else:
        sl = entry * (1 + SL_PERCENT)
        tp = entry * (1 - TP_PERCENT)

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
    print("Binance Futures Yüksek Olasılıklı Coin Tarayıcı")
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
                print(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "- Uygun coin bulunamadı, tekrar deneniyor...")
        except KeyboardInterrupt:
            print("\nDurduruldu.")
            break
        except Exception as e:
            print("Hata:", e)

        time.sleep(SLEEP_SECONDS)

if __name__ == "__main__":
    main()
