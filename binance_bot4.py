"""
Tam otomatik: Gelişmiş Esnek Scanner + Binance Futures Emir Açma
- TARAYICI: EMA/RSI/Bollinger/Cup&Handle/Double/MACD/ATR/Hacim
- TETİK: herhangi ana tetikçi uyar -> candidate olur, en yüksek score seçilir
- EMİR: pozisyon açılır (market) -> ardından STOP_MARKET (SL) ve TAKE_PROFIT_MARKET (TP) ile kapatılır
NOT: Önce testnet ile dene (TESTNET=True). DRY_RUN=True ise emir atılmaz, sadece gösterir.
"""

import time, math
from getpass import getpass
from binance.client import Client
import pandas as pd
import numpy as np

# ================== AYARLAR ==================
TESTNET = True         # önce TESTNET=True ile dene, gerçek hesaba geçmeden önce değiştir
DRY_RUN = False        # True ise emir atılmaz, sadece konsola yazılır
POSITION_USD = 250     # her işlem için kullanılacak USD miktarı
LEVERAGE = 10          # kullanılacak kaldıraç
KLINE_LIMIT = 2000
SLEEP_SECONDS = 20
TOP_N = 200
MIN_VOLUME_MULTIPLIER = 1.2

EMA_SHORT = 9
EMA_LONG = 50
RSI_PERIOD = 14
BB_PERIOD = 20
BB_STD = 2

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

ATR_PERIOD = 14
SL_PERCENT_DEFAULT = 0.008
TP_PERCENT_DEFAULT = 0.02

# Skorlama ağırlıkları (isteğe göre ayarla)
WEIGHT_BB_RSI = 2.0
WEIGHT_FORMATION = 2.0
WEIGHT_EMA = 1.5
WEIGHT_MACD = 1.0
WEIGHT_VOLUME = 0.8
MARKET_TREND_BOOST = 0.4
USE_MARKET_TREND_BOOST = True
# ==============================================

# ---------------- yardımcı indikatörler ----------------
def compute_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def compute_rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(com=period-1, adjust=False).mean()
    ma_down = down.ewm(com=period-1, adjust=False).mean()
    rs = ma_up / ma_down
    return 100 - (100 / (1 + rs))

def compute_bollinger(series, period=20, std=2):
    ma = series.rolling(period).mean()
    sd = series.rolling(period).std()
    return ma + std*sd, ma - std*sd

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return macd, signal_line, hist

def compute_atr(df, period=14):
    high, low, close = df['high'], df['low'], df['close']
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()

# -------------- formasyon tespit (basit) ----------------
def detect_cup_and_handle(close_series, vol_series, windows=[60,120,240]):
    patterns=[]
    n=len(close_series)
    for w in windows:
        if n < w: continue
        seg = close_series[-w:]
        mid = int(np.argmin(seg))
        if mid < w*0.15 or mid > w*0.85: continue
        left_max = np.max(seg[:mid]) if mid>0 else seg[0]
        right_max = np.max(seg[mid+1:]) if mid+1<w else seg[-1]
        cup_min = np.min(seg)
        edge_diff = abs(left_max-right_max)/max(left_max,right_max) if max(left_max,right_max)>0 else 1
        depth_pct = (max(left_max,right_max)-cup_min)/max(left_max,right_max) if max(left_max,right_max)>0 else 0
        if edge_diff <= 0.12 and depth_pct >= 0.03:
            patterns.append({'type':'Cup','window':w,'depth_pct':depth_pct})
            # handle basitiği
            handle_seg = seg[mid+1:]
            if len(handle_seg) >= int(w*0.1):
                peak = max(left_max,right_max)
                handle_max = np.max(handle_seg)
                handle_drop = (peak - np.min(handle_seg))/peak if peak>0 else 0
                if handle_max < peak and handle_drop <= 0.08:
                    patterns.append({'type':'Cup&Handle','window':w,'depth_pct':depth_pct})
    return patterns

def detect_double_top_bottom(close_arr):
    patterns=[]
    if len(close_arr) < 7: return patterns
    a = close_arr[-7:]
    if a[0] < a[2] > a[4] and a[2] > a[6]:
        patterns.append('Double Top')
    if a[0] > a[2] < a[4] and a[2] < a[6]:
        patterns.append('Double Bottom')
    return patterns

# --------------- geçmiş formasyon sonrası tepki (basit) ---------------
def historical_pattern_response(close_series, detect_func, lookback_window, lookahead=30):
    n=len(close_series)
    responses=[]
    for start in range(0, n - lookback_window - lookahead):
        seg = close_series[start:start+lookback_window]
        # detect_func expects a pandas Series
        detected = detect_func(pd.Series(seg)) 
        if detected:
            breakout = seg[-1]
            fut = close_series[start+lookback_window:start+lookback_window+lookahead]
            if len(fut)==0: continue
            up_pct = (np.max(fut)-breakout)/breakout
            down_pct = (np.min(fut)-breakout)/breakout
            responses.append((up_pct, down_pct))
    if not responses: return None
    ups=[r[0] for r in responses]; downs=[r[1] for r in responses]
    return np.median(ups), np.median(downs)

# --------------- piyasa trend (BTC/ETH) ---------------
def get_market_trend(client):
    trend={}
    for sym in ['BTCUSDT','ETHUSDT']:
        try:
            kl = client.futures_klines(symbol=sym, interval='1m', limit=120)
            df = pd.DataFrame(kl, columns=['open_time','open','high','low','close','volume','close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
            df['close']=df['close'].astype(float)
            df['ema_s']=compute_ema(df['close'], EMA_SHORT)
            df['ema_l']=compute_ema(df['close'], EMA_LONG)
            prev=df.iloc[-2]; last=df.iloc[-1]
            if prev['ema_s']<=prev['ema_l'] and last['ema_s']<last['ema_l']:
                trend[sym]='DOWN'
            elif prev['ema_s']>=prev['ema_l'] and last['ema_s']>last['ema_l']:
                trend[sym]='UP'
            else:
                trend[sym]='SIDE'
        except Exception:
            trend[sym]='SIDE'
    return trend.get('BTCUSDT') if trend.get('BTCUSDT')==trend.get('ETHUSDT') else 'NEUTRAL'

# --------------- emir yardımcıları ---------------
def get_symbol_filters(client, symbol):
    info = client.futures_exchange_info()
    for s in info['symbols']:
        if s['symbol'] == symbol:
            for f in s['filters']:
                if f['filterType'] == 'LOT_SIZE':
                    stepSize = float(f['stepSize'])
                    minQty = float(f['minQty'])
                    return {'stepSize': stepSize, 'minQty': minQty}
    return None

def round_step_size(quantity, step):
    # round down to step
    return math.floor(quantity/step) * step

def compute_qty_for_usd(client, symbol, usd_amount, price, leverage):
    # quantity in base asset = (usd_amount * leverage) / price
    raw_qty = (usd_amount * leverage) / price
    fr = get_symbol_filters(client, symbol)
    if fr:
        step = fr['stepSize']
        qty = round_step_size(raw_qty, step)
        if qty <= 0:
            return None
        return float(round(qty, 8))
    else:
        return round(raw_qty, 8)

def place_orders_futures(client, symbol, side, qty, sl_price, tp_price, testnet=True, dry_run=False):
    """
    side: 'LONG' or 'SHORT' for intent.
    For LONG: open BUY market; SL/TP are SELL orders to close.
    For SHORT: open SELL market; SL/TP are BUY orders to close.
    """
    if dry_run:
        print("[DRY_RUN] Would place market order:", symbol, side, "qty=", qty)
        print("[DRY_RUN] Would place SL:", sl_price, "TP:", tp_price)
        return {'status':'dry_run'}

    try:
        # Open market order
        order_side = 'BUY' if side == 'LONG' else 'SELL'
        print("Placing market order:", order_side, symbol, "qty=", qty)
        open_order = client.futures_create_order(symbol=symbol, side=order_side, type='MARKET', quantity=qty)
        print("Open order result:", open_order)
        # Place SL as STOP_MARKET with closePosition=True
        sl_side = 'SELL' if side == 'LONG' else 'BUY'
        tp_side = 'SELL' if side == 'LONG' else 'BUY'
        # STOP_MARKET order
        sl_order = client.futures_create_order(
            symbol=symbol,
            side=sl_side,
            type='STOP_MARKET',
            stopPrice=str(round(sl_price, 8)),
            closePosition=True
        )
        print("SL order placed:", sl_order)
        # TAKE_PROFIT_MARKET order
        tp_order = client.futures_create_order(
            symbol=symbol,
            side=tp_side,
            type='TAKE_PROFIT_MARKET',
            stopPrice=str(round(tp_price, 8)),
            closePosition=True
        )
        print("TP order placed:", tp_order)
        return {'status':'ok', 'open': open_order, 'sl': sl_order, 'tp': tp_order}
    except Exception as e:
        print("Emir hatası:", e)
        return {'status':'error', 'error': str(e)}

# --------------- ana tarama ve seçim ---------------
def find_and_maybe_trade(client):
    # symbol list
    info = client.futures_exchange_info()
    all_symbols = [s['symbol'] for s in info['symbols'] if s['status']=='TRADING' and s['contractType']=='PERPETUAL' and s['quoteAsset']=='USDT']

    # top-N performance filter
    symbols = all_symbols
    if TOP_N:
        try:
            tickers = client.futures_ticker()
            vol_map = {}
            for t in tickers:
                sym = t['symbol']
                if sym in all_symbols:
                    vol_map[sym] = float(t.get('volume', 0))
            sorted_syms = sorted(vol_map.items(), key=lambda x: x[1], reverse=True)
            symbols = [s for s,_ in sorted_syms[:TOP_N]]
        except Exception:
            symbols = all_symbols

    market_trend = get_market_trend(client) if USE_MARKET_TREND_BOOST else None
    candidates=[]

    for sym in symbols:
        try:
            klines = client.futures_klines(symbol=sym, interval='1m', limit=KLINE_LIMIT)
            df = pd.DataFrame(klines, columns=['open_time','open','high','low','close','volume','close_time','qav','num_trades','taker_base_vol','taker_quote_vol','ignore'])
            df[['close','high','low','volume']] = df[['close','high','low','volume']].astype(float)
            if len(df) < 80:
                continue

            df['ema_s'] = compute_ema(df['close'], EMA_SHORT)
            df['ema_l'] = compute_ema(df['close'], EMA_LONG)
            df['rsi'] = compute_rsi(df['close'], RSI_PERIOD)
            bb_up, bb_low = compute_bollinger(df['close'], BB_PERIOD, BB_STD)
            df['bb_up'] = bb_up; df['bb_low'] = bb_low
            macd, macd_signal, macd_hist = compute_macd(df['close'], MACD_FAST, MACD_SLOW, MACD_SIGNAL)
            df['macd_hist'] = macd_hist
            df['atr'] = compute_atr(df, ATR_PERIOD)

            vol_mean = df['volume'].rolling(20).mean().iloc[-1]
            if np.isnan(vol_mean):
                continue
            current_vol = df['volume'].iloc[-1]

            latest = df.iloc[-1]; prev = df.iloc[-2]

            score = 0.0; reasons=[]
            # BB+RSI
            rsi_cross_up = (df['rsi'].iloc[-2] < 30) and (df['rsi'].iloc[-1] >= 30)
            rsi_cross_down = (df['rsi'].iloc[-2] > 70) and (df['rsi'].iloc[-1] <= 70)
            price_touch_lower = df['close'].iloc[-1] <= df['bb_low'].iloc[-1] or df['close'].iloc[-2] <= df['bb_low'].iloc[-2]
            price_touch_upper = df['close'].iloc[-1] >= df['bb_up'].iloc[-1] or df['close'].iloc[-2] >= df['bb_up'].iloc[-2]
            bb_rsi_long = rsi_cross_up and price_touch_lower
            bb_rsi_short = rsi_cross_down and price_touch_upper
            if bb_rsi_long:
                score += WEIGHT_BB_RSI; reasons.append('BB+RSI LONG')
            if bb_rsi_short:
                score += WEIGHT_BB_RSI; reasons.append('BB+RSI SHORT')

            # EMA crossover
            ema_long_cross = (prev['ema_s'] <= prev['ema_l']) and (latest['ema_s'] > latest['ema_l'])
            ema_short_cross = (prev['ema_s'] >= prev['ema_l']) and (latest['ema_s'] < latest['ema_l'])
            if ema_long_cross:
                score += WEIGHT_EMA; reasons.append('EMA LONG')
            if ema_short_cross:
                score += WEIGHT_EMA; reasons.append('EMA SHORT')

            # MACD hist
            macd_val = df['macd_hist'].iloc[-1] if not np.isnan(df['macd_hist'].iloc[-1]) else 0.0
            if macd_val > 0: score += WEIGHT_MACD*0.5
            else: score += WEIGHT_MACD*(-0.2)

            # formasyon
            cupp = detect_cup_and_handle(df['close'].values, df['volume'].values, windows=[60,120,240])
            if cupp:
                score += WEIGHT_FORMATION; reasons.append('Cup/Handle')
            double = detect_double_top_bottom(df['close'].values)
            if double:
                score += WEIGHT_FORMATION*0.7; reasons.append('Double')

            # hacim
            if current_vol >= vol_mean * MIN_VOLUME_MULTIPLIER:
                score += WEIGHT_VOLUME; reasons.append('VolSpike')
            else:
                score -= WEIGHT_VOLUME*0.2

            # market trend boost
            if USE_MARKET_TREND_BOOST and market_trend in ['UP','DOWN']:
                if market_trend == 'UP' and ema_long_cross: score += MARKET_TREND_BOOST; reasons.append('TrendBoost')
                if market_trend == 'DOWN' and ema_short_cross: score += MARKET_TREND_BOOST; reasons.append('TrendBoost')

            # triggers (any major)
            trigger_long = bb_rsi_long or ema_long_cross or any(p['type'] in ('Cup','Cup&Handle') for p in cupp)
            trigger_short = bb_rsi_short or ema_short_cross or ('Double Top' in double)
            if trigger_long or trigger_short:
                side = 'LONG' if trigger_long and not trigger_short else ('SHORT' if trigger_short and not trigger_long else None)
                if side is None: continue

                entry = float(latest['close'])
                atr_val = float(df['atr'].iloc[-1]) if not np.isnan(df['atr'].iloc[-1]) else None

                # SL
                if atr_val and atr_val>0:
                    sl_price = entry - atr_val if side=='LONG' else entry + atr_val
                    sl_pct = abs(sl_price-entry)/entry
                    if sl_pct < SL_PERCENT_DEFAULT:
                        sl_pct = SL_PERCENT_DEFAULT
                        sl_price = entry*(1-sl_pct) if side=='LONG' else entry*(1+sl_pct)
                else:
                    sl_pct = SL_PERCENT_DEFAULT
                    sl_price = entry*(1-sl_pct) if side=='LONG' else entry*(1+sl_pct)

                # TP: try historical response
                hist_resp=None
                if cupp:
                    try:
                        def detect_local(s):
                            return len(detect_cup_and_handle(s.values, np.zeros(len(s)), windows=[len(s)]))>0
                        resp = historical_pattern_response(df['close'].values, detect_local, lookback_window=cupp[0]['window'], lookahead=30)
                        hist_resp = resp
                    except Exception:
                        hist_resp=None

                tp_price=None
                if hist_resp and hist_resp[0] is not None and side=='LONG' and hist_resp[0]>0:
                    tp_price = entry*(1+hist_resp[0])
                elif hist_resp and hist_resp[1] is not None and side=='SHORT':
                    tp_price = entry*(1+hist_resp[1])
                if tp_price is None:
                    if atr_val and atr_val>0:
                        tp_price = entry + 2*atr_val if side=='LONG' else entry - 2*atr_val
                        tp_pct = abs(tp_price-entry)/entry
                        if tp_pct < TP_PERCENT_DEFAULT:
                            tp_price = entry*(1+TP_PERCENT_DEFAULT) if side=='LONG' else entry*(1-TP_PERCENT_DEFAULT)
                    else:
                        tp_price = entry*(1+TP_PERCENT_DEFAULT) if side=='LONG' else entry*(1-TP_PERCENT_DEFAULT)

                # compute qty
                qty = compute_qty_for_usd(client, sym, POSITION_USD, entry, LEVERAGE)
                if qty is None or qty <= 0:
                    continue

                candidates.append({
                    'symbol': sym,
                    'side': side,
                    'score': score,
                    'entry': round(entry,8),
                    'qty': qty,
                    'stop_loss': round(sl_price,8),
                    'take_profit': round(tp_price,8),
                    'reasons': reasons,
                    'patterns': [p['type'] for p in cupp] + double,
                    'hist_response': hist_resp
                })
        except Exception:
            continue

    if not candidates: return None
    best = max(candidates, key=lambda x: x['score'])
    return best

# --------------- MAIN ---------------
def main():
    print("Otomatik Scanner + Trader Başlıyor")
    api_key = input("API Key: ").strip()
    api_secret = getpass("API Secret: ").strip()
    try:
        client = Client(api_key, api_secret, testnet=TESTNET)
    except Exception as e:
        print("Client hatası:", e)
        return

    # Eğer gerçek hesap ise leverage ayarı yapılmalı sembol bazında (burada örnek global)
    print("Tarama başlayacak (her döngü top-N ve filtreleme). TESTNET=", TESTNET, "DRY_RUN=", DRY_RUN)
    while True:
        try:
            cand = find_and_maybe_trade(client)
            if cand:
                print("\n=== SİNYAL ===")
                print("Symbol:", cand['symbol'], "Side:", cand['side'], "Entry:", cand['entry'])
                print("Qty:", cand['qty'], "SL:", cand['stop_loss'], "TP:", cand['take_profit'])
                print("Score:", cand['score'], "Reasons:", cand['reasons'], "Patterns:", cand['patterns'])
                # set leverage
                try:
                    if not DRY_RUN:
                        client.futures_change_leverage(symbol=cand['symbol'], leverage=LEVERAGE)
                        print("Leverage set:", LEVERAGE)
                except Exception as e:
                    print("Leverage ayarlama hatası (devam edilebilir):", e)

                # place orders
                result = None
                if DRY_RUN:
                    print("[DRY_RUN] Emir atılmayacak.")
                else:
                    result = place_orders_futures(client,
                                                  cand['symbol'],
                                                  cand['side'],
                                                  cand['qty'],
                                                  cand['stop_loss'],
                                                  cand['take_profit'],
                                                  testnet=TESTNET,
                                                  dry_run=DRY_RUN)
                print("Place result:", result)
                break
            else:
                print(time.strftime('%Y-%m-%d %H:%M:%S'), "- Uygun coin bulunamadı, tekrar deneniyor...")
        except KeyboardInterrupt:
            print("Durduruldu.")
            break
        except Exception as e:
            print("Hata:", e)
        time.sleep(SLEEP_SECONDS)

if __name__ == "__main__":
    main()
