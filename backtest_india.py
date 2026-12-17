"""
backtest_india.py — Walk-forward backtest for the India swing trading agent.

Runs the same signals through four variants and prints them side by side:
old vs new score bar, and the old fixed-3R exit vs the scale-out + trailing exit (exits.py).

Usage:
    python backtest_india.py                              # full default list, 2 years
    python backtest_india.py --symbols TCS INFY HDFCBANK  # specific symbols (no .NS needed)
    python backtest_india.py --days 365                   # 1-year lookback
    python backtest_india.py --partial-r 2 --trail-atr 3  # try other exit parameters
    python backtest_india.py --min-atr-stop 0             # stop at the 5-day low only (the old rule)

Note: score_bar() is a simplified copy of the live scorer (no candle-quality, overextension
or hot-sector terms), so its scores run a little lower than live ones. Treat the score-bar
comparison as directional; the exit comparison uses the identical exits.py code as live.
"""

import argparse
import yfinance as yf
import pandas as pd
import ta
import time
from datetime import datetime, timedelta

import exits

# =========================================
# CONFIG
# =========================================

# Keep in step with india_swing_agent.py
SCORE_THRESHOLD     = 28
SETUP_THRESHOLD_ADJ = {"EMA20 Pullback": 2, "Trend Continuation": 2, "Volume Breakout": 2}
MAX_ATR_STOP        = 2.0
MIN_ATR_STOP        = 1.0
MAX_HOLD_BARS       = 21     # ~30 calendar days, the live MAX_HOLD_DAYS
MIN_BARS            = 250
PARTIAL_R           = exits.PARTIAL_R
TRAIL_ATR_MULT      = exits.TRAIL_ATR_MULT

# =========================================
# INDICATOR COMPUTATION
# =========================================

def compute_indicators(df):
    df = df.copy()
    df['EMA10']  = ta.trend.ema_indicator(df['Close'], window=10)
    df['EMA20']  = ta.trend.ema_indicator(df['Close'], window=20)
    df['EMA50']  = ta.trend.ema_indicator(df['Close'], window=50)
    df['EMA200'] = ta.trend.ema_indicator(df['Close'], window=200)
    df['RSI']    = ta.momentum.rsi(df['Close'], window=14)
    df['AvgVol'] = df['Volume'].rolling(20).mean()
    df['HH20']   = df['High'].rolling(20).max()
    df['High52'] = df['High'].rolling(252).max()

    df['TR'] = (
        df['High'] - df['Low']
    ).combine(abs(df['High'] - df['Close'].shift(1)), max
    ).combine(abs(df['Low']  - df['Close'].shift(1)), max)
    df['ATR'] = df['TR'].rolling(14).mean()

    df['ADX']    = ta.trend.adx(df['High'], df['Low'], df['Close'], window=14)

    df['BB_upper'] = ta.volatility.bollinger_hband(df['Close'], window=20, window_dev=2)
    df['BB_lower'] = ta.volatility.bollinger_lband(df['Close'], window=20, window_dev=2)
    df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['Close']

    df['OBV']       = ta.volume.on_balance_volume(df['Close'], df['Volume'])
    df['OBV_EMA20'] = ta.trend.ema_indicator(df['OBV'], window=20)

    df['MACD']   = ta.trend.macd(df['Close'], window_slow=26, window_fast=12)
    df['MACD_S'] = ta.trend.macd_signal(df['Close'], window_slow=26, window_fast=12, window_sign=9)
    df['MACD_H'] = ta.trend.macd_diff(df['Close'], window_slow=26, window_fast=12, window_sign=9)

    df['ROC21']  = df['Close'].pct_change(21)

    return df

# =========================================
# SCORING (mirrors main agent)
# =========================================

def score_bar(df, idx, nifty_slice):
    if idx < MIN_BARS:
        return None, None

    latest = df.iloc[idx]
    prev   = df.iloc[idx - 1]

    for col in ['EMA10','EMA20','EMA50','EMA200','RSI','ATR','ADX','MACD','MACD_S']:
        if pd.isna(latest.get(col, float('nan'))):
            return None, None

    price = float(latest['Close'])
    if price < 20.0:
        return None, None

    avg_dv = float(df['Close'].iloc[idx-20:idx].mean() * df['Volume'].iloc[idx-20:idx].mean())
    if avg_dv < 20_000_000:
        return None, None

    score = 0

    # RS vs Nifty
    if len(nifty_slice) >= 63:
        s3  = float(df['Close'].iloc[idx] / df['Close'].iloc[max(idx-63, 0)] - 1)
        s6  = float(df['Close'].iloc[idx] / df['Close'].iloc[max(idx-126,0)] - 1)
        s12 = float(df['Close'].iloc[idx] / df['Close'].iloc[max(idx-252,0)] - 1)
        n3  = float(nifty_slice['Close'].iloc[-1] / nifty_slice['Close'].iloc[max(-63,-len(nifty_slice))] - 1)
        n6  = float(nifty_slice['Close'].iloc[-1] / nifty_slice['Close'].iloc[max(-126,-len(nifty_slice))] - 1)
        n12 = float(nifty_slice['Close'].iloc[-1] / nifty_slice['Close'].iloc[max(-252,-len(nifty_slice))] - 1)
        rs  = sum([s3 > n3, s6 > n6, s12 > n12])
        if rs >= 2: score += 2
        if rs == 3: score += 1

    # EMA stack
    if latest['EMA10']  > latest['EMA20']:  score += 2
    if latest['EMA20']  > latest['EMA50']:  score += 2
    if latest['EMA50']  > latest['EMA200']: score += 2
    if latest['Close']  > latest['EMA50']:  score += 1
    if latest['Close']  > latest['EMA200']: score += 2

    # RSI
    rsi      = float(latest['RSI'])
    rsi_prev = float(prev['RSI']) if not pd.isna(prev['RSI']) else rsi
    if rsi < 40:                                 score -= 2
    if rsi_prev < 50 and rsi > 50:               score += 2
    elif 55 < rsi < 75:                          score += 2
    elif rsi > 50 and rsi > rsi_prev:            score += 1
    if rsi > 80:                                 score -= 2
    elif rsi > 75:                               score -= 1

    # Breakout
    hh20     = float(df['HH20'].iloc[idx-1]) if not pd.isna(df['HH20'].iloc[idx-1]) else 0
    broke_20d = latest['Close'] > hh20
    if broke_20d: score += 2
    h52 = float(df['High52'].iloc[idx]) if not pd.isna(df['High52'].iloc[idx]) else latest['Close']
    ath_dist = latest['Close'] / h52 if h52 > 0 else 1.0
    if ath_dist > 0.90:  score += 2
    elif ath_dist > 0.80: score += 1

    # Volume
    avg_vol = float(df['AvgVol'].iloc[idx]) if not pd.isna(df['AvgVol'].iloc[idx]) else 1
    rvol = float(latest['Volume']) / avg_vol if avg_vol > 0 else 1.0
    if rvol > 2.0:   score += 2
    elif rvol > 1.5: score += 1
    if broke_20d and rvol > 1.5: score += 1

    # ATR
    atr_5ago = float(df['ATR'].iloc[idx-5]) if idx >= 5 and not pd.isna(df['ATR'].iloc[idx-5]) else float(latest['ATR'])
    if float(latest['ATR']) > atr_5ago: score += 1

    # Entry quality
    dist = (latest['Close'] - latest['EMA20']) / latest['EMA20'] if latest['EMA20'] > 0 else 0
    if dist < 0.05:   score += 2
    elif dist < 0.08: score += 1
    elif dist > 0.15: score -= 1

    # 60-day outperformance
    if idx >= 60 and len(nifty_slice) >= 60:
        sr = float(df['Close'].iloc[idx] / df['Close'].iloc[idx-60] - 1)
        nr = float(nifty_slice['Close'].iloc[-1] / nifty_slice['Close'].iloc[-60] - 1)
        if sr > nr * 1.5:  score += 2
        elif sr > nr:      score += 1

    # Distribution penalty
    rh10 = float(df['High'].iloc[idx-10:idx].max())
    if latest['Close'] < rh10 * 0.85: score -= 2

    # OBV
    obv_rising  = float(df['OBV'].iloc[idx]) > float(df['OBV_EMA20'].iloc[idx])
    obv_slope   = float(df['OBV'].iloc[idx]) - float(df['OBV'].iloc[max(idx-10,0)])
    obv_trend_p = obv_slope > 0
    if obv_rising and obv_trend_p:          score += 2
    elif obv_rising:                         score += 1
    elif not obv_trend_p and not obv_rising: score -= 2

    # MACD
    macd_now  = float(latest['MACD'])
    macd_sig  = float(latest['MACD_S'])
    macd_prev_v = float(prev['MACD']) if not pd.isna(prev['MACD']) else macd_now
    macd_sig_p  = float(prev['MACD_S']) if not pd.isna(prev['MACD_S']) else macd_sig
    macd_hist_n = float(latest['MACD_H'])
    macd_hist_p = float(prev['MACD_H']) if not pd.isna(prev['MACD_H']) else macd_hist_n

    crossed_up  = macd_prev_v < macd_sig_p and macd_now > macd_sig
    above_sig   = macd_now > macd_sig
    hist_rising = macd_hist_n > macd_hist_p and macd_hist_n > 0

    if crossed_up:                          score += 2
    elif above_sig and hist_rising:         score += 2
    elif above_sig:                         score += 1
    elif not above_sig and macd_hist_n < 0: score -= 1
    if macd_now > 0:                        score += 1

    # ADX
    adx = float(latest['ADX']) if not pd.isna(latest['ADX']) else 20.0
    if adx > 30:   score += 2
    elif adx > 20: score += 1
    elif adx < 15: score -= 2

    # ROC-21
    roc21 = float(latest['ROC21']) if not pd.isna(latest.get('ROC21', float('nan'))) else 0
    if roc21 > 0.15: score += 1
    if roc21 < 0:    score -= 1

    # BB Squeeze
    bb_squeeze = False
    if idx >= 60:
        pct20 = float(df['BB_width'].iloc[idx-60:idx].quantile(0.20))
        bb_squeeze = float(df['BB_width'].iloc[idx]) < pct20
    if bb_squeeze: score += 3

    # Setup type
    if bb_squeeze and broke_20d:
        setup = "Squeeze Breakout"
    elif broke_20d and rvol > 2.0:
        setup = "Volume Breakout"
    elif dist < 0.05 and rsi > 50:
        setup = "EMA20 Pullback"
    elif ath_dist > 0.95:
        setup = "ATH Breakout"
    elif bb_squeeze:
        setup = "Squeeze Setup"
    else:
        setup = "Trend Continuation"

    return score, setup

# =========================================
# TRADE SIMULATION
# =========================================

# Score-bar variants compared by the backtest
OLD_BAR = {"name": "old bar (20, breakouts -4)", "threshold": 20,
           "adj": {"Volume Breakout": -4, "ATH Breakout": -4, "Squeeze Breakout": -4}}
NEW_BAR = {"name": "new bar (28, pullback/trend +2)", "threshold": SCORE_THRESHOLD,
           "adj": SETUP_THRESHOLD_ADJ}


def simulate_trade(df, signal_idx, rule):
    """Enter at the next bar's open, stop = max(5-bar low, 2xATR), exit per `rule` (exits.py)."""
    entry_idx = signal_idx + 1
    if entry_idx >= len(df):
        return None

    entry = float(df['Open'].iloc[entry_idx])
    atr   = float(df['ATR'].iloc[signal_idx])
    if pd.isna(atr) or atr <= 0:
        return None

    five_bar_low = float(df['Low'].iloc[max(signal_idx-5, 0):signal_idx+1].min())
    atr_stop     = entry - (MAX_ATR_STOP * atr)
    stop         = min(max(five_bar_low, atr_stop), entry - MIN_ATR_STOP * atr)
    risk         = entry - stop
    if risk <= 0 or risk > entry * 0.10:
        return None

    # The entry bar itself can stop the trade out, so walk from it
    res = exits.simulate_exit(df.iloc[entry_idx:], entry, stop, rule=rule, max_bars=MAX_HOLD_BARS,
                              partial_r=PARTIAL_R, trail_atr_mult=TRAIL_ATR_MULT)
    if res is None:
        return None
    if res['status'] == 'OPEN':          # ran out of data before the time stop
        return None
    exit_idx = df.index.get_loc(res['exit_date'])
    return {
        "entry":      round(entry, 2),
        "stop":       round(stop, 2),
        "exit_price": round(res['exit_price'], 2),
        "outcome":    res['status'],
        "partial":    res['partial_date'] is not None,
        "r_multiple": round(res['r_multiple'], 2),
        "hold_bars":  exit_idx - entry_idx + 1,
        "exit_idx":   exit_idx,
        "risk_pct":   round(risk / entry * 100, 2),
    }

# =========================================
# BACKTEST ONE SYMBOL
# =========================================

def load_symbol(symbol, lookback_days):
    sym_ns = symbol if symbol.endswith('.NS') else f"{symbol}.NS"
    start  = (datetime.now() - timedelta(days=lookback_days + 400)).strftime('%Y-%m-%d')
    df = yf.download(sym_ns, start=start, interval='1d', progress=False)
    if df is None or df.empty:
        return None
    df = df.dropna()
    df.columns = df.columns.get_level_values(0)
    if len(df) < MIN_BARS:
        return None
    return compute_indicators(df)


def _naive_dates(index):
    """Daily index as tz-naive midnight dates, so stock and NIFTY bars line up by date."""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def backtest_symbol(symbol, nifty_df, lookback_days, variants):
    """
    Score every bar once, then for each (score bar, exit rule) variant take signals that
    clear the bar, one trade at a time per symbol (the next signal must come after the
    previous trade's exit). Returns {variant_name: [trades]}.
    """
    try:
        df = load_symbol(symbol, lookback_days)
    except Exception as e:
        print(f"  ⚠️ {symbol}: {e}")
        return {}
    if df is None:
        return {}

    # Date-only cutoff: pandas 3 won't compare a microsecond timestamp with a coarser index
    cutoff    = pd.Timestamp((datetime.now() - timedelta(days=lookback_days)).date())
    idx_naive = _naive_dates(df.index)
    start_idx = int(idx_naive.searchsorted(cutoff))
    nifty_idx = _naive_dates(nifty_df.index)

    scores = {}
    for i in range(max(start_idx, MIN_BARS), len(df) - 1):
        n_end = int(nifty_idx.searchsorted(idx_naive[i], side='right'))
        score, setup = score_bar(df, i, nifty_df.iloc[:n_end])
        if score is not None:
            scores[i] = (score, setup)

    out = {}
    for bar, rule in variants:
        name   = f"{bar['name']} + {rule}"
        trades = []
        next_ok = 0
        for i in sorted(scores):
            if i < next_ok:
                continue
            score, setup = scores[i]
            if score < bar['threshold'] + bar['adj'].get(setup, 0):
                continue
            res = simulate_trade(df, i, rule)
            if res is None:
                continue
            res.update({"symbol": symbol.replace('.NS', ''),
                        "date": idx_naive[i].strftime('%Y-%m-%d'),
                        "score": score, "setup": setup, "variant": name})
            trades.append(res)
            next_ok = res['exit_idx'] + 1
        out[name] = trades
    return out

# =========================================
# AGGREGATE STATS
# =========================================

def summarize(df):
    if df.empty:
        return None
    r      = df['r_multiple']
    gains  = r[r > 0].sum()
    losses = -r[r < 0].sum()
    return {
        "trades":   len(df),
        "win%":     round((r > 0).mean() * 100, 0),
        "avg R":    round(r.mean(), 2),
        "total R":  round(r.sum(), 1),
        "PF":       round(gains / losses, 2) if losses > 0 else float('inf'),
        "stopped%": round((df['outcome'] == 'STOPPED').mean() * 100, 0),
        "hold":     round(df['hold_bars'].mean(), 1),
    }


def print_stats(all_trades):
    if not all_trades:
        print("No trades found.")
        return
    df = pd.DataFrame(all_trades)

    print(f"\n{'='*78}")
    print("INDIA BACKTEST: score bar x exit rule (same signals, R = profit / initial risk)")
    print(f"{'='*78}")
    rows = {v: summarize(g) for v, g in df.groupby('variant', sort=False)}
    print(pd.DataFrame(rows).T.to_string())

    for v, g in df.groupby('variant', sort=False):
        print(f"\n--- {v}: by setup ---")
        for setup, gs in g.groupby('setup'):
            s = summarize(gs)
            print(f"  {setup:20} {s['trades']:4} trades | win {s['win%']:3.0f}% | avg {s['avg R']:+.2f}R")
        print(f"--- {v}: by score ---")
        g = g.copy()
        g['bucket'] = pd.cut(g['score'], bins=[0, 24, 27, 30, 99], labels=['<=24', '25-27', '28-30', '31+'])
        for b, gs in g.groupby('bucket', observed=True):
            s = summarize(gs)
            print(f"  score {b:6} {s['trades']:4} trades | win {s['win%']:3.0f}% | avg {s['avg R']:+.2f}R")

    out_file = f"backtest_india_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    df.to_csv(out_file, index=False)
    print(f"\n📊 Full results saved to {out_file}")

# =========================================
# MAIN
# =========================================

DEFAULT_SYMBOLS = [
    "HDFCBANK","ICICIBANK","AXISBANK","SBIN","KOTAKBANK",
    "TCS","INFY","HCLTECH","WIPRO","PERSISTENT","COFORGE",
    "SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","MANKIND",
    "TMPV","M&M","EICHERMOT","TVSMOTOR","BAJAJ-AUTO",
    "ADANIGREEN","TATAPOWER","NTPC","SUZLON","WAAREEENER",
    "TITAN","DMART","TRENT","ETERNAL",
    "BAJFINANCE","CHOLAFIN","MUTHOOTFIN",
    "DIXON","POLYCAB","HAVELLS","KAYNES",
    "HAL","BEL","IRFC","RVNL",
    "PIDILITIND","DEEPAKNTR","TATACHEM",
    "TATASTEEL","HINDALCO","JSWSTEEL",
    "BSE","CDSL","ANGELONE",
    "DLF","GODREJPROP",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="India Swing Trading Backtest")
    parser.add_argument('--symbols', nargs='+', default=None,
                        help='Symbols to backtest — no .NS needed (default: built-in list of ~50)')
    parser.add_argument('--days', type=int, default=730,
                        help='Lookback in calendar days (default: 730)')
    parser.add_argument('--partial-r', type=float, default=exits.PARTIAL_R,
                        help=f'scale_trail: partial-profit level in R (default: {exits.PARTIAL_R})')
    parser.add_argument('--trail-atr', type=float, default=exits.TRAIL_ATR_MULT,
                        help=f'scale_trail: chandelier distance in ATR (default: {exits.TRAIL_ATR_MULT})')
    parser.add_argument('--min-atr-stop', type=float, default=MIN_ATR_STOP,
                        help=f'stop at least this many ATR below entry; 0 = 5-day low only (default: {MIN_ATR_STOP})')
    args = parser.parse_args()

    PARTIAL_R      = args.partial_r      # module globals read by simulate_trade
    TRAIL_ATR_MULT = args.trail_atr
    MIN_ATR_STOP   = args.min_atr_stop

    symbols  = list(dict.fromkeys(args.symbols or DEFAULT_SYMBOLS))
    lookback = args.days
    variants = [(OLD_BAR, "3R"), (OLD_BAR, "scale_trail"), (NEW_BAR, "3R"), (NEW_BAR, "scale_trail")]

    print(f"🔬 India Backtest: {len(symbols)} symbols | {lookback}d lookback | "
          f"partial {args.partial_r}R, trail {args.trail_atr}xATR, min stop {args.min_atr_stop}xATR, hold {MAX_HOLD_BARS} bars")
    print(f"Started at {datetime.now().strftime('%H:%M:%S')}\n")

    print("Downloading NIFTY reference data...")
    nifty_start = (datetime.now() - timedelta(days=lookback + 700)).strftime('%Y-%m-%d')
    nifty_df    = yf.download("^NSEI", start=nifty_start, interval='1d', progress=False)
    nifty_df    = nifty_df.dropna()
    nifty_df.columns = nifty_df.columns.get_level_values(0)

    all_trades = []
    for i, sym in enumerate(symbols, 1):
        print(f"[{i}/{len(symbols)}] {sym}", end='', flush=True)
        per_variant = backtest_symbol(sym, nifty_df, lookback, variants)
        counts = ", ".join(str(len(t)) for t in per_variant.values()) or "no data"
        print(f" → {counts}")
        for t in per_variant.values():
            all_trades.extend(t)
        time.sleep(0.5)

    print_stats(all_trades)
