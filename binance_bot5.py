"""
GELİŞMİŞ ANALİZER (EMİR ATMAZ — MANUEL KULLANIM İÇİN)
- API anahtarı opsiyonel (Enter ile atla)
- Çok sayıda pattern: EMA/RSI/Bollinger/MACD/ATR/Cup/Double/HS + Triangle/Flag/Wedge/RSI divergence/Support-Resistance
- Uygun LONG veya SHORT oluştuğunda entry/SL/TP verir ve CSV loglar
"""

import time, math, csv, os
from getpass import getpass
from datetime import datetime
from binance.client import Client
import pandas as pd
import numpy as np

# =========== AYARLAR ===========
KLINE_LIMIT = 2000
TOP_N = 200
SLEEP_SECONDS = 20
MIN_VOLUME_MULTIPLIER = 1.2

EMA_SHORT = 9
EMA_MID = 50
EMA_LONG = 200
RSI_PERIOD = 14
BB_PERIOD = 20
BB_STD = 2
MACD_FAST = 12; MACD_SLOW = 26; MACD_SIGNAL = 9
ATR_PERIOD = 14

POSITION_USD = 250
LEVERAGE = 5
SL_PCT_FALLBACK = 0.008
TP_PCT_FALLBACK = 0.02

LOG_CSV = "signals_log.csv"
# ================================

# ---------- indicator helpers ----------
def compute_ema(s, period):
    return s.ewm(span=period, adjust=False).mean()

def compute_rsi(s, period=14):
    delta = s.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(com=period-1, adjust=False).mean()
    ma_down = down.ewm(com=period-1, adjust=False).mean()
    rs = ma_up / ma_down
    return 100 - (100 / (1 + rs))

def bollinger(series, period=20, std=2):
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std()
    return ma + std * sd, ma - std * sd

def macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def atr(df, period=14):
    high, low, close = df['high'], df['low'], df['close']
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()

# ---------- pattern detectors (heuristics) ----------
def detect_cup_and_handle(arr_close, windows=[60,120,240]):
    patterns=[]
    n=len(arr_close)
    for w in windows:
        if n < w: continue
        seg = np.array(arr_close[-w:])
        mid = int(np.argmin(seg))
        if mid < w*0.12 or mid > w*0.88: continue
        left_max = np.max(seg[:mid]) if mid>0 else seg[0]
        right_max = np.max(seg[mid+1:]) if mid+1<w else seg[-1]
        cup_min = np.min(seg)
        if max(left_max,right_max)==0: continue
        depth = (max(left_max,right_max)-cup_min)/max(left_max,right_max)
        edge_diff = abs(left_max-right_max)/max(left_max,right_max)
        if depth >= 0.03 and edge_diff <= 0.12:
            patterns.append({'type':'Cup','window':w,'depth':depth})
            handle = seg[mid+1:]
            if len(handle) >= int(w*0.08):
                peak = max(left_max,right_max)
                handle_max = handle.max()
                handle_drop = (peak - handle.min())/peak if peak>0 else 0
                if handle_max < peak and handle_drop <= 0.08:
                    patterns.append({'type':'Cup&Handle','window':w,'depth':depth})
    return patterns

def detect_double(arr_close):
    patterns=[]
    if len(arr_close) < 8: return patterns
    a = np.array(arr_close[-7:])
    if a[0] < a[2] > a[4] and a[2] > a[6]:
        patterns.append('Double Top')
    if a[0] > a[2] < a[4] and a[2] < a[6]:
        patterns.append('Double Bottom')
    return patterns

def detect_head_shoulders(arr_close):
    patterns=[]
    if len(arr_close) < 20: return patterns
    seg = np.array(arr_close[-20:])
    head_idx = int(np.argmax(seg))
    if head_idx >=6 and head_idx <=13:
        left_sh = np.max(seg[:head_idx])
        right_sh = np.max(seg[head_idx+1:]) if head_idx+1 < len(seg) else 0
        head_val = seg[head_idx]
        if left_sh < head_val and right_sh < head_val:
            if abs(left_sh-right_sh)/max(left_sh,right_sh) < 0.18:
                patterns.append('Head&Shoulder')
    return patterns

def detect_triangles(close_arr, tolerance=0.003, min_len=20, max_len=400):
    """
    Symmetric / ascending / descending triangle detection (very simple heuristic):
    Fit lines to highs and lows in a window and check for convergence.
    """
    patterns=[]
    n=len(close_arr)
    for w in [min_len, 40, 80, 160]:
        if n < w: continue
        seg = np.array(close_arr[-w:])
        highs = seg * 0.0
        lows = seg * 0.0
        # crude: use rolling maxima/minima as vertices
        idxs = np.arange(len(seg))
        # fit linear to peaks and troughs
        # peaks: local maxima (simple)
        peaks = []
        troughs = []
        for i in range(2, w-2):
            if seg[i] > seg[i-1] and seg[i] > seg[i+1]:
                peaks.append((i, seg[i]))
            if seg[i] < seg[i-1] and seg[i] < seg[i+1]:
                troughs.append((i, seg[i]))
        if len(peaks) < 2 or len(troughs) < 2: continue
        # fit lines x->price
        px = np.array([p[0] for p in peaks]); py = np.array([p[1] for p in peaks])
        tx = np.array([t[0] for t in troughs]); ty = np.array([t[1] for t in troughs])
        # linear fits
        try:
            m_high, b_high = np.polyfit(px, py, 1)
            m_low, b_low = np.polyfit(tx, ty, 1)
        except Exception:
            continue
        # slopes of high and low lines should be opposite signs (converging)
        if m_high < 0 and m_low > 0:
            # check distance between lines at start and end decreased
            start_gap = (m_high*0 + b_high) - (m_low*0 + b_low)
            end_gap = (m_high*(w-1)+b_high) - (m_low*(w-1)+b_low)
            if abs(end_gap) < abs(start_gap) and abs(end_gap) / abs(start_gap) < 0.5:
                patterns.append('SymmetricTriangle')
        # ascending / descending
        if m_high < 0 and m_low < 0:
            patterns.append('DescendingTriangle')
        if m_high > 0 and m_low > 0:
            patterns.append('AscendingTriangle')
    return list(set(patterns))

def detect_flag_pennant(close_arr, lookback=60):
    """
    Simple flag/pennant: sharp move prior (flagpole) + short tight consolidation
    """
    patterns=[]
    if len(close_arr) < lookback+10: return patterns
    seg = np.array(close_arr[-(lookback+10):])
    pole = seg[:10]  # earlier 10 bars
    cons = seg[10:]
    # if pole range > cons range * factor, consider flag
    if (pole.max()-pole.min()) > (cons.max()-cons.min()) * 2.5:
        patterns.append('Flag/Pennant')
    return patterns

def detect_wedge(close_arr, window=60):
    patterns=[]
    if len(close_arr) < window: return patterns
    seg = np.array(close_arr[-window:])
    # fit trendlines to highs and lows similar to triangle
    peaks=[]; troughs=[]
    for i in range(2, window-2):
        if seg[i] > seg[i-1] and seg[i] > seg[i+1]:
            peaks.append((i, seg[i]))
        if seg[i] < seg[i-1] and seg[i] < seg[i+1]:
            troughs.append((i, seg[i]))
    if len(peaks) <2 or len(troughs) <2: return patterns
    px = np.array([p[0] for p in peaks]); py = np.array([p[1] for p in peaks])
    tx = np.array([t[0] for t in troughs]); ty = np.array([t[1] for t in troughs])
    try:
        mh,bh = np.polyfit(px,py,1); ml,bl = np.polyfit(tx,ty,1)
    except Exception:
        return patterns
    # both lines slope same direction and converge for wedge
    start_gap = (mh*0+bh)-(ml*0+bl)
    end_gap = (mh*(window-1)+bh)-(ml*(window-1)+bl)
    if abs(end_gap) < abs(start_gap):
        if mh > 0 and ml > 0:
            patterns.append('RisingWedge')
        if mh < 0 and ml < 0:
            patterns.append('FallingWedge')
    return patterns

def detect_rsi_divergence(close_arr, rsi_arr):
    """
    Simple divergence: look for last two price highs vs rsi highs mismatch
    """
    patterns=[]
    if len(close_arr) < 30 or len(rsi_arr) < 30: return patterns
    prices = np.array(close_arr)
    rsi = np.array(rsi_arr)
    # find two recent peaks in price
    peaks = []
    for i in range(len(prices)-30, len(prices)-1):
        if i>1 and i < len(prices)-1 and prices[i] > prices[i-1] and prices[i] > prices[i+1]:
            peaks.append(i)
    if len(peaks) >= 2:
        i1, i2 = peaks[-2], peaks[-1]
        p1, p2 = prices[i1], prices[i2]
        r1, r2 = rsi[i1], rsi[i2]
        # price makes higher high but rsi lower high -> bearish divergence
        if p2 > p1 and r2 < r1:
            patterns.append('Bearish RSI Divergence')
        # price lower low but rsi higher low -> bullish divergence
    troughs=[]
    for i in range(len(prices)-30, len(prices)-1):
        if i>1 and i < len(prices)-1 and prices[i] < prices[i-1] and prices[i] < prices[i+1]:
            troughs.append(i)
    if len(troughs) >= 2:
        j1,j2 = troughs[-2], troughs[-1]
        p1,p2 = prices[j1], prices[j2]
        r1,r2 = rsi[j1], rsi[j2]
        if p2 < p1 and r2 > r1:
            patterns.append('Bullish RSI Divergence')
    return patterns

def support_resistance_levels(close_arr, window=100, n_levels=3):
    """
    Simple SR: find most frequent local minima/maxima in sliding windows
    """
    arr = np.array(close_arr[-window:])
    peaks=[]; troughs=[]
    for i in range(2, len(arr)-2):
        if arr[i] > arr[i-1] and arr[i] > arr[i+1]:
            peaks.append(arr[i])
        if arr[i] < arr[i-1] and arr[i] < arr[i+1]:
            troughs.append(arr[i])
    levels = {'res': sorted(peaks, reverse=True)[:n_levels], 'sup': sorted(troughs)[:n_levels]}
    return levels

# ---------- logging ----------
def append_log(row):
    header = ['timestamp','symbol','side','entry','stop_loss','take_profit','score','reasons','patterns','sr','hist_response']
    exists = os.path.exists(LOG_CSV)
    with open(LOG_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(header)
        writer.writerow(row)

# ---------- main scanner (no trade) ----------
def scan_and_signal(client):
    try:
        info = client.futures_exchange_info()
    except Exception as e:
        print("Exchange info hatası:", e); return None
    all_symbols = [s['symbol'] for s in info['symbols'] if s['status']=='TRADING' and s['contractType']=='PERPETUAL' and s['quoteAsset']=='USDT']

    symbols = all_symbols
    if TOP_N:
        try:
            tickers = client.futures_ticker()
            vol_map = {t['symbol']: float(t.get('volume',0)) for t in tickers if t['symbol'] in all_symbols}
            sorted_syms = sorted(vol_map.items(), key=lambda x: x[1], reverse=True)
            symbols = [s for s,_ in sorted_syms[:TOP_N]]
        except Exception:
            symbols = all_symbols

    candidates=[]
    for sym in symbols:
        try:
            kl = client.futures_klines(symbol=sym, interval='1m', limit=KLINE_LIMIT)
            df = pd.DataFrame(kl, columns=['open_time','open','high','low','close','volume','close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
            df[['open','high','low','close','volume']] = df[['open','high','low','close','volume']].astype(float)
            if len(df) < 80: continue

            df['ema_s'] = compute_ema(df['close'], EMA_SHORT)
            df['ema_m'] = compute_ema(df['close'], EMA_MID)
            df['ema_l'] = compute_ema(df['close'], EMA_LONG)
            df['rsi'] = compute_rsi(df['close'], RSI_PERIOD)
            df['bb_up'], df['bb_low'] = bollinger(df['close'], BB_PERIOD, BB_STD)
            _,_,df['macd_hist'] = macd(df['close'], MACD_FAST, MACD_SLOW, MACD_SIGNAL)
            df['atr'] = atr(df, ATR_PERIOD)

            vol_mean = df['volume'].rolling(20).mean().iloc[-1]
            if np.isnan(vol_mean): continue
            current_vol = df['volume'].iloc[-1]

            latest = df.iloc[-1]; prev = df.iloc[-2]
            score = 0.0; reasons=[]; patterns=[]

            # BB+RSI
            rsi_cross_up = (df['rsi'].iloc[-2] < 30) and (df['rsi'].iloc[-1] >= 30)
            rsi_cross_down = (df['rsi'].iloc[-2] > 70) and (df['rsi'].iloc[-1] <= 70)
            touch_lower = df['close'].iloc[-1] <= df['bb_low'].iloc[-1] or df['close'].iloc[-2] <= df['bb_low'].iloc[-2]
            touch_upper = df['close'].iloc[-1] >= df['bb_up'].iloc[-1] or df['close'].iloc[-2] >= df['bb_up'].iloc[-2]
            if rsi_cross_up and touch_lower:
                score += 2.0; reasons.append('BB+RSI_LONG')
            if rsi_cross_down and touch_upper:
                score += 2.0; reasons.append('BB+RSI_SHORT')

            # EMA cross
            ema_long_cross = (prev['ema_s'] <= prev['ema_m']) and (latest['ema_s'] > latest['ema_m'])
            ema_short_cross = (prev['ema_s'] >= prev['ema_m']) and (latest['ema_s'] < latest['ema_m'])
            if ema_long_cross:
                score += 1.2; reasons.append('EMA9>50')
            if ema_short_cross:
                score += 1.2; reasons.append('EMA9<50')

            # EMA mid-long (trend filter)
            if latest['ema_m'] > latest['ema_l']:
                reasons.append('Trend UP (50>200)')
                score += 0.4
            else:
                reasons.append('Trend not UP (50<=200)')

            # MACD hist momentum
            macdh = df['macd_hist'].iloc[-1] if not np.isnan(df['macd_hist'].iloc[-1]) else 0.0
            if macdh > 0:
                score += 0.6
            else:
                score -= 0.2

            # patterns
            cupp = detect_cup_and_handle(df['close'].values)
            if cupp:
                score += 2.0; patterns.extend([p['type'] for p in cupp]); reasons.append('CupFamily')
            doubl = detect_double(df['close'].values)
            if doubl:
                score += 1.2; patterns.extend(doubl); reasons.append('Double')
            hs = detect_head_shoulders(df['close'].values)
            if hs:
                score += 1.2; patterns.extend(hs); reasons.append('HeadShoulder')

            tri = detect_triangles(df['close'].values)
            if tri:
                score += 1.0; patterns.extend(tri); reasons.append('Triangle')

            flag = detect_flag_pennant(df['close'].values)
            if flag:
                score += 0.8; patterns.extend(flag); reasons.append('Flag/Pennant')

            wedge = detect_wedge(df['close'].values)
            if wedge:
                score += 1.0; patterns.extend(wedge); reasons.append('Wedge')

            # RSI divergence
            rd = detect_rsi_divergence(df['close'].values, df['rsi'].values)
            if rd:
                score += 1.2; patterns.extend(rd); reasons.append('RSI Divergence')

            # Support / Resistance
            sr = support_resistance_levels(df['close'].values)
            # small SR boost if price near support/resistance
            price = latest['close']
            for sup in sr['sup']:
                if abs(price - sup)/sup < 0.005:
                    score += 0.5; reasons.append('NearSupport')
            for res in sr['res']:
                if abs(price - res)/res < 0.005:
                    score += 0.5; reasons.append('NearResistance')

            # volume
            if current_vol >= vol_mean * MIN_VOLUME_MULTIPLIER:
                score += 0.8; reasons.append('VolSpike')
            else:
                score -= 0.1

            # Trigger logic: ANY major trigger (BB+RSI OR EMA crossover OR CupFamily OR Triangle OR RSI Divergence)
            trigger_long = (rsi_cross_up and touch_lower) or ema_long_cross or any(p in ('Cup','Cup&Handle') for p in patterns) or ('Bullish RSI Divergence' in patterns)
            trigger_short = (rsi_cross_down and touch_upper) or ema_short_cross or ('Double Top' in patterns) or ('Bearish RSI Divergence' in patterns) or ('Head&Shoulder' in patterns)

            if not (trigger_long or trigger_short):
                continue

            # If both triggers true, skip
            if trigger_long and trigger_short:
                continue

            side = 'LONG' if trigger_long else 'SHORT'
            entry = float(latest['close'])
            atr_val = float(df['atr'].iloc[-1]) if not np.isnan(df['atr'].iloc[-1]) else None

            # SL calculation (ATR-based fallback)
            if atr_val and atr_val > 0:
                sl_price = entry - atr_val if side=='LONG' else entry + atr_val
                sl_pct = abs(sl_price - entry) / entry
                if sl_pct < SL_PCT_FALLBACK:
                    sl_price = entry*(1 - SL_PCT_FALLBACK) if side=='LONG' else entry*(1 + SL_PCT_FALLBACK)
            else:
                sl_price = entry*(1 - SL_PCT_FALLBACK) if side=='LONG' else entry*(1 + SL_PCT_FALLBACK)

            # TP: try historical response if cup found
            hist_resp = None; tp_price = None
            if cupp:
                try:
                    look_w = cupp[0]['window']
                    hr = historical_response(df['close'].values, lambda s: len(detect_cup_and_handle(s, np.zeros(len(s))))>0, lookback_window=look_w, lookahead=30)
                    hist_resp = hr
                except Exception:
                    hist_resp = None
            if hist_resp and side=='LONG' and hist_resp[0] and hist_resp[0] > 0:
                tp_price = entry * (1 + hist_resp[0])
            elif hist_resp and side=='SHORT' and hist_resp[1] is not None:
                tp_price = entry * (1 + hist_resp[1])
            else:
                if atr_val and atr_val > 0:
                    tp_price = entry + 2.0*atr_val if side=='LONG' else entry - 2.0*atr_val
                    # ensure at least fallback pct
                    tp_pct = abs(tp_price - entry)/entry
                    if tp_pct < TP_PCT_FALLBACK:
                        tp_price = entry*(1+TP_PCT_FALLBACK) if side=='LONG' else entry*(1-TP_PCT_FALLBACK)
                else:
                    tp_price = entry*(1+TP_PCT_FALLBACK) if side=='LONG' else entry*(1-TP_PCT_FALLBACK)

            # qty ref
            try:
                qty_ref = round((POSITION_USD * LEVERAGE) / entry, 6)
            except:
                qty_ref = None

            candidates.append({
                'symbol': sym,
                'side': side,
                'score': score,
                'entry': round(entry,8),
                'stop_loss': round(sl_price,8),
                'take_profit': round(tp_price,8),
                'qty_ref': qty_ref,
                'reasons': reasons,
                'patterns': patterns,
                'sr': sr,
                'hist_response': hist_resp
            })

        except Exception:
            continue

    if not candidates:
        return None
    # choose best by score (tie-breaker: currently highest 24h volume)
    best = max(candidates, key=lambda c: c['score'])
    return best

# ---------- run ----------
def main():
    print("Gelişmiş Analyzer — EMİR ATMAZ. API opsiyonel (Enter ile atla).")
    api_key = input("API Key (Enter ile atla): ").strip()
    api_secret = ""
    if api_key:
        api_secret = getpass("API Secret: ").strip()
    try:
        client = Client(api_key, api_secret)  # empty keys ok for public endpoints
    except Exception as e:
        print("Client hata:", e)
        return

    print("Tarama başlıyor (her döngüde top-N taranır).")
    while True:
        try:
            cand = scan_and_signal(client)
            if cand:
                ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                print("\n=== SİNYAL ===", ts)
                print("Symbol:", cand['symbol'])
                print("Side:", cand['side'])
                print("Entry:", cand['entry'])
                print("Ref Qty (usd*lev/price):", cand['qty_ref'])
                print("SL:", cand['stop_loss'], "TP:", cand['take_profit'])
                print("Score:", cand['score'])
                print("Nedenler:", cand['reasons'])
                print("Formasyonlar:", cand['patterns'])
                print("S/R:", cand['sr'])
                if cand['hist_response']:
                    print("Geçmiş medyan tepki (up_pct,down_pct):", cand['hist_response'])
                append_log([ts, cand['symbol'], cand['side'], cand['entry'], cand['stop_loss'], cand['take_profit'], cand['score'], "|".join(cand['reasons']), "|".join(cand['patterns']), str(cand['sr']), str(cand['hist_response'])])
            else:
                print(datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"), "- Uygun coin bulunamadı, tekrar deneniyor...")
        except KeyboardInterrupt:
            print("Durduruldu.")
            break
        except Exception as e:
            print("Hata:", e)
        time.sleep(SLEEP_SECONDS)

if __name__ == "__main__":
    main()
