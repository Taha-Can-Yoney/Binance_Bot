"""
Binance Futures — Hızlı, Optimize, İşlem AÇMAZ (Sinyal Tarayıcı)
- 1m veride çalışır
- EMA(9/50) kesişimi + RSI(14) + MACD + Hacim filtresi + Formasyon doğrulaması
- BTC & ETH trend onayı (EMA + MACD + RSI)
- Hızlandırmalar: çok işlem gören sembolleri tarama, çoklu iş parçacığı, tekrar kullanım, daha az kopya hesap
- Sinyal geldiğinde ilk eşleşmede durma (ayar ile değiştirilebilir)

Notlar:
- Bu script **hiçbir şekilde emir göndermez**, sadece sinyal ve seviyeleri yazdırır.
- %100 kazanç garantisi yoktur. Strateji risk azaltma ve yanlış sinyal filtrelemeye odaklıdır.
- Kullanımınızdan doğan riskler size aittir. Eğitim amaçlı paylaşılmıştır.
"""

import time
import math
import traceback
from getpass import getpass
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np
from binance.client import Client
from binance.exceptions import BinanceAPIException

# ===========================
# Ayarlar
# ===========================
RSI_PERIOD = 14
EMA_SHORT = 9
EMA_LONG = 50
BB_PERIOD = 20
BB_STD = 2
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

KLINE_LIMIT = 500           # 500 mumu çek
SLEEP_SECONDS = 5           # Döngü bekleme
MIN_VOLUME_MULTIPLIER = 2.0 # Hacim filtresi (son 20 ortalamanın katı)
TOP_SYMBOLS = 60            # En likit 60 sembolü tara
STOP_AT_FIRST = True        # İlk sinyalde dur

SL_PERCENT = 0.008          # %0.8
TP_PERCENT = 0.02           # %2

MAX_WORKERS = 12            # Paralel istek sayısı
REQUEST_RETRIES = 2         # Kline istekleri için tekrar deneme

# ===========================
# Yardımcı Fonksiyonlar — İndikatörler
# ===========================

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(alpha=1/period, adjust=False).mean()
    ma_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = ma_up / ma_down.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out


def macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger(series: pd.Series, period=20, std=2):
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std(ddof=0)
    upper = ma + std * sd
    lower = ma - std * sd
    return upper, lower

# ===========================
# Trend Analizi (BTC & ETH)
# ===========================

def get_symbol_trend(client: Client, symbol: str) -> str:
    kl = client.futures_klines(symbol=symbol, interval='1m', limit=200)
    df = pd.DataFrame(kl, columns=['open_time','open','high','low','close','volume','close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
    df['close'] = df['close'].astype(float)
    c = df['close']
    e9 = ema(c, EMA_SHORT)
    e50 = ema(c, EMA_LONG)
    m_line, s_line, _ = macd(c, MACD_FAST, MACD_SLOW, MACD_SIGNAL)
    r = rsi(c, RSI_PERIOD)

    # Son iki mum ile teyit
    cond_up = (e9.iloc[-2] <= e50.iloc[-2]) and (e9.iloc[-1] > e50.iloc[-1])
    cond_up |= (e9.iloc[-1] > e50.iloc[-1]) and (m_line.iloc[-1] > s_line.iloc[-1]) and (r.iloc[-1] > 50)

    cond_dn = (e9.iloc[-2] >= e50.iloc[-2]) and (e9.iloc[-1] < e50.iloc[-1])
    cond_dn |= (e9.iloc[-1] < e50.iloc[-1]) and (m_line.iloc[-1] < s_line.iloc[-1]) and (r.iloc[-1] < 50)

    if cond_up and not cond_dn:
        return 'UP'
    if cond_dn and not cond_up:
        return 'DOWN'
    return 'SIDE'


def market_trend(client: Client) -> str:
    try:
        t_btc = get_symbol_trend(client, 'BTCUSDT')
        t_eth = get_symbol_trend(client, 'ETHUSDT')
    except Exception:
        return 'SIDE'
    if t_btc == t_eth:
        return t_btc
    return 'NEUTRAL'

# ===========================
# Formasyon Tespiti (Hafif & Hızlı)
# ===========================

def detect_patterns(df: pd.DataFrame):
    patterns = []
    c = df['close']
    if len(c) < 40:
        return patterns

    # Bollinger
    up, low = bollinger(c, BB_PERIOD, BB_STD)
    if pd.notna(low.iloc[-1]) and c.iloc[-1] <= low.iloc[-1]:
        patterns.append('BB Lower Dip')
    if pd.notna(up.iloc[-1]) and c.iloc[-1] >= up.iloc[-1]:
        patterns.append('BB Upper Peak')

    # Double Top / Bottom basit yerel tepe/çukur kontrolü
    w = c.iloc[-15:]
    if len(w) >= 6:
        # toleranslı yakınlık: %0.3
        tol = 0.003
        # tepe
        m1 = w.iloc[-6:-3].max()
        m2 = w.iloc[-3:].max()
        if abs(m1 - m2) / ((m1 + m2)/2) < tol and w.iloc[-2] < w.iloc[-3]:
            patterns.append('Double Top')
        # dip
        n1 = w.iloc[-6:-3].min()
        n2 = w.iloc[-3:].min()
        if abs(n1 - n2) / ((n1 + n2)/2) < tol and w.iloc[-2] > w.iloc[-3]:
            patterns.append('Double Bottom')

    # Cup & Handle kaba kontrol (son 30 mum)
    w2 = c.iloc[-30:]
    if len(w2) >= 20:
        i_min = w2.idxmin()
        if w2.index.get_loc(i_min) > 3 and w2.index.get_loc(i_min) < len(w2) - 6:
            left = w2.loc[:i_min]
            right = w2.loc[i_min:]
            # kulp: dipten toparlanma sonrası sığ bir geri çekilme
            if right.iloc[-1] < right.max() and right.iloc[-1] > left.min():
                patterns.append('Cup & Handle')

    return list(set(patterns))

# ===========================
# Sembol Seçimi — En Likitler
# ===========================

def get_top_usdt_perp_symbols(client: Client, top_n: int = TOP_SYMBOLS):
    info = client.futures_exchange_info()
    base = [s['symbol'] for s in info['symbols'] if s['status'] == 'TRADING' and s['contractType'] == 'PERPETUAL' and s['quoteAsset'] == 'USDT']
    # 24h ticker ile sıralama
    tickers = client.futures_ticker()
    vol_map = {}
    for t in tickers:
        sym = t.get('symbol')
        if sym in base:
            try:
                vol_map[sym] = float(t.get('quoteVolume', 0.0))
            except Exception:
                vol_map[sym] = 0.0
    top = sorted(base, key=lambda s: vol_map.get(s, 0.0), reverse=True)[:top_n]
    return top

# ===========================
# Kline Çekme (Retry + Paralel)
# ===========================

def fetch_klines(client: Client, symbol: str, interval: str = '1m', limit: int = KLINE_LIMIT):
    last_err = None
    for _ in range(REQUEST_RETRIES + 1):
        try:
            kl = client.futures_klines(symbol=symbol, interval=interval, limit=limit)
            df = pd.DataFrame(kl, columns=['open_time','open','high','low','close','volume','close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
            df['close'] = df['close'].astype(float)
            df['volume'] = df['volume'].astype(float)
            return df
        except BinanceAPIException as e:
            last_err = e
            time.sleep(0.25)
        except Exception as e:
            last_err = e
            time.sleep(0.25)
    raise last_err

# ===========================
# Sinyal Mantığı
# ===========================

def evaluate_symbol(df: pd.DataFrame, mkt_trend: str, symbol: str):
    # İndikatörler
    c = df['close']
    v = df['volume']
    e9 = ema(c, EMA_SHORT)
    e50 = ema(c, EMA_LONG)
    r = rsi(c, RSI_PERIOD)
    m_line, s_line, h = macd(c, MACD_FAST, MACD_SLOW, MACD_SIGNAL)

    # Hacim filtresi
    if len(v) < 21:
        return None
    vol_mean = v.rolling(20).mean().iloc[-1]
    if pd.isna(vol_mean) or v.iloc[-1] < vol_mean * MIN_VOLUME_MULTIPLIER:
        return None

    # EMA kesişim teyidi (son 2 mum)
    prev_up = e9.iloc[-2] <= e50.iloc[-2]
    now_up = e9.iloc[-1] > e50.iloc[-1]
    prev_dn = e9.iloc[-2] >= e50.iloc[-2]
    now_dn = e9.iloc[-1] < e50.iloc[-1]

    is_long_cross = prev_up and now_up
    is_short_cross = prev_dn and now_dn

    # RSI bantları
    r_now = r.iloc[-1]

    # MACD teyidi
    macd_up = m_line.iloc[-1] > s_line.iloc[-1] and h.iloc[-1] > 0
    macd_dn = m_line.iloc[-1] < s_line.iloc[-1] and h.iloc[-1] < 0

    # Formasyonlar
    patterns = detect_patterns(df)

    # Trend filtresi
    if mkt_trend == 'UP' and is_long_cross and macd_up and (40 < r_now < 70):
        pass
    elif mkt_trend == 'DOWN' and is_short_cross and macd_dn and (30 < r_now < 60):
        pass
    else:
        return None

    if not patterns:
        return None

    # Güven skoru (0–100)
    score = 50
    score += 15 if ('Double Bottom' in patterns or 'Cup & Handle' in patterns or 'BB Lower Dip' in patterns) else 0
    score += 15 if ('Double Top' in patterns or 'Inverted Cup' in patterns or 'BB Upper Peak' in patterns) else 0
    score += 10 if (abs(h.iloc[-1]) > abs(h.iloc[-3:-1]).mean()) else 0  # MACD momentum artışı
    score += 10 if (v.iloc[-1] > vol_mean * (MIN_VOLUME_MULTIPLIER + 0.5)) else 0
    score = min(score, 100)

    side = 'LONG' if (mkt_trend == 'UP') else 'SHORT'
    entry = float(c.iloc[-1])
    if side == 'LONG':
        sl = entry * (1 - SL_PERCENT)
        tp = entry * (1 + TP_PERCENT)
    else:
        sl = entry * (1 + SL_PERCENT)
        tp = entry * (1 - TP_PERCENT)

    return {
        'symbol': symbol,
        'side': side,
        'entry': round(entry, 8),
        'stop_loss': round(sl, 8),
        'take_profit': round(tp, 8),
        'patterns': patterns,
        'rsi': round(float(r_now), 2),
        'score': int(score)
    }

# ===========================
# Ana Tarayıcı
# ===========================

def scan_once(client: Client):
    mkt = market_trend(client)
    if mkt == 'NEUTRAL':
        return None, 'Piyasa NEUTRAL, işlem atlanıyor.'

    symbols = get_top_usdt_perp_symbols(client, TOP_SYMBOLS)

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fetch_klines, client, s, '1m', KLINE_LIMIT): s for s in symbols}
        for fut in as_completed(futs):
            sym = futs[fut]
            try:
                df = fut.result()
                res = evaluate_symbol(df, mkt, sym)
                if res:
                    results.append(res)
                    if STOP_AT_FIRST:
                        break
            except Exception:
                # Sessiz geç, hız için
                continue

    if not results:
        return None, f"Uygun coin bulunamadı. Trend={mkt}"

    # En yüksek güven skorunu seç
    best = max(results, key=lambda x: (x['score'], x['rsi']))
    return best, f"Trend={mkt}, aday sayısı={len(results)}"


def main():
    print('Binance Futures Sinyal Tarayıcı (İŞLEM AÇMAZ)')
    api_key = input('API Key (boş bırakılabilir): ').strip()
    api_secret = getpass('API Secret (boş bırakılabilir): ').strip() if api_key else ''

    try:
        client = Client(api_key, api_secret)
        # Basit ping
        _ = client.futures_exchange_info()
    except Exception as e:
        print('Binance client hatası:', e)
        return

    print('\nBaşlatıldı... 1 dakikalık mumlara göre tarama yapılıyor.\n')
    while True:
        try:
            cand, info = scan_once(client)
            ts = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            if cand:
                print('\n=== SİNYAL BULUNDU ===')
                print('Zaman (UTC):', ts)
                print('Coin     =', cand['symbol'])
                print('Yön      =', cand['side'])
                print('Entry    =', cand['entry'])
                print('StopLoss =', cand['stop_loss'])
                print('TakeProf =', cand['take_profit'])
                print('RSI      =', cand['rsi'])
                print('Score    =', cand['score'])
                print('Formasyonlar:', ', '.join(cand['patterns']))
                print('Bilgi    =', info)
                if STOP_AT_FIRST:
                    break
            else:
                print(ts, '-', info)
        except KeyboardInterrupt:
            print('\nDurduruldu.')
            break
        except Exception as e:
            print('Hata:', e)
            traceback.print_exc()

        time.sleep(SLEEP_SECONDS)


if __name__ == '__main__':
    main()
