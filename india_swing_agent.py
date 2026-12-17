import yfinance as yf
import pandas as pd
import ta
import time
import os
import requests
import json
import csv
from datetime import datetime, date, timezone, timedelta
from pathlib import Path
from io import StringIO

import exits
from exits import EXIT_RULE, PARTIAL_R, PARTIAL_FRACTION, TRAIL_ATR_MULT, MAX_HOLD_DAYS

# =========================================
# SETTINGS
# =========================================

ACCOUNT_SIZE     = 3_000_000     # ₹30 lakh swing-trading capital — change when it changes
RISK_PER_TRADE   = 0.005         # 0.5% = ₹15,000 lost if the stop is hit (full size, bull market)
MAX_ATR_STOP     = 2.0           # Max 2x ATR stop loss
# Min stop distance. The 5-day low alone put stops as close as 0.5x ATR when the live
# price had slipped back toward it (MPHASIS 16-Dec: 0.47x), inside one day's normal range;
# all 4 logged signals with a stop under 2.5% lost a full R. Backtest (52 stocks, 2y, old bar,
# scale-out exit): total -63.2R -> -40.2R, PF 0.88 -> 0.92; no change at the current bar.
MIN_ATR_STOP     = 1.0
MAX_STOP_PCT     = 0.10          # Max 10% stop from entry
# Never more than this share of capital in one stock (₹3L), however tight the stop:
# a tight stop on its own would otherwise size a position at many lakhs.
MAX_POSITION_PCT = 0.10
# Trade log (Sep-Dec 2026, 120 closed signals): score <28 averaged -0.21R, 28-30 +0.05R,
# 31+ +0.98R. Every logged signal scored 25+, so the old bar of 20 never filtered anything.
SCORE_THRESHOLD  = 28
# Per-setup adjustment to the bar. EMA20 Pullback (5 targets / 31 stops) and Trend
# Continuation (2 / 20) were the weakest setups, so they must clear a higher bar.
SETUP_THRESHOLD_ADJ = {
    "EMA20 Pullback":     2,
    "Trend Continuation": 2,
    # Of the signals that cleared the bar of 28 (to 16-Dec-26), Volume Breakout was the
    # only setup still losing: -0.28R over 14 closed, against +0.40R for ATH Breakout.
    "Volume Breakout":    2,
}
TOP_PICKS        = 6
MAX_PER_SECTOR   = 2             # Max picks per theme in one scan
# Max open signals per theme that still carry risk (stop below entry). Trade log to 17-Dec-26:
# a signal fired into a theme that already had 3+ such signals averaged -0.52R (60 closed,
# 22% won) against +0.22R (87, 41%) with 0-2, and same-theme signals stop out together
# (16-Dec: 5 bank stops in one day). Total exposure is a holdings question: positions.csv
# drives MAX_PORTFOLIO_HEAT / MAX_SECTOR_HEAT; the open-signal count showed no such effect.
MAX_OPEN_PER_THEME = 3
# Themes that move together count as one for MAX_OPEN_PER_THEME
THEME_GROUP      = {"PSU BANK": "BANK"}

# Entry is the live price, scored on completed daily bars. Skip a signal whose live price
# has already run this far above the signal close, or fallen this far below it.
MAX_CHASE_PCT    = 0.03
MAX_FADE_PCT     = 0.04
# A breakout that has already given back this much of its signal close is failing, not a
# better price (16-Dec: MOTILALOFS and KFINTECH were alerted 3.5% under the breakout bar).
# Pullback setups keep MAX_FADE_PCT, since buying the dip is their point.
MAX_FADE_PCT_BREAKOUT = 0.02
BREAKOUT_SETUPS  = {"ATH Breakout", "Squeeze Breakout", "Volume Breakout"}
NSE_CLOSE_IST    = (15, 30)      # a daily bar is complete after this time

# Feature flags
EXPAND_UNIVERSE  = True          # Fetch Nifty 500 dynamically (adds ~320 extra stocks)
NEWS_SENTIMENT   = True
CHECK_15MIN      = True
PORTFOLIO_FILE   = "positions.csv"
TRADE_LOG_FILE   = "trade_log.csv"
MIN_PERF_SAMPLE  = 8            # min unique closed signals before a setup/theme win rate is shown to Claude

# Portfolio risk limits
MAX_PORTFOLIO_HEAT = 0.60        # max 60% of capital deployed
MAX_SECTOR_HEAT    = 0.20        # max 20% in any one theme

# India VIX thresholds (different scale from US VIX)
VIX_EXTREME      = 25.0          # skip scan
VIX_ELEVATED     = 20.0          # half position size

IST = timezone(timedelta(hours=5, minutes=30))

TELEGRAM_TOKEN    = os.environ.get("TELEGRAM_TOKEN", "")
CHAT_ID           = os.environ.get("CHAT_ID", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL      = "claude-opus-5-5"
CLAUDE_EFFORT     = "high"

CACHE_FILE       = "/tmp/india_agent_cache.json"

# =========================================
# COMPLETED DAILY BARS
# =========================================

def completed_bars(df):
    """
    Return (bars, live_bar). During market hours yfinance's last daily row is today's
    unfinished bar: its volume covers only part of the session, so relative volume,
    candle shape and breakouts measured on it are wrong. Score on completed bars only;
    live_bar (or None) still gives the current price and today's low.
    """
    if df is None or df.empty:
        return df, None
    now  = datetime.now(IST)
    last = pd.Timestamp(df.index[-1])
    last_date = (last.tz_convert(IST) if last.tzinfo else last).date()
    session_over = (now.hour, now.minute) >= NSE_CLOSE_IST
    if last_date == now.date() and not session_over:
        return df.iloc[:-1], df.iloc[-1]
    return df, None

# =========================================
# CACHE (avoid re-fetching fundamentals intraday)
# =========================================

def load_cache():
    try:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r") as f:
                cache = json.load(f)
            if cache.get("date") == str(date.today()):
                return cache
    except Exception:
        pass
    return {}

def save_cache(data):
    try:
        data["date"] = str(date.today())
        with open(CACHE_FILE, "w") as f:
            json.dump(data, f)
    except Exception:
        pass

# =========================================
# TELEGRAM
# =========================================

def send_telegram(msg):
    try:
        url  = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        resp = requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10)
        if not resp.ok:
            print(f"⚠️ Telegram error: {resp.status_code}")
    except Exception as e:
        print(f"⚠️ Telegram failed: {e}")

# =========================================
# INDIA VIX
# =========================================

def get_india_vix():
    try:
        df = yf.download("^INDIAVIX", period="5d", interval="1d", progress=False)
        df = df.dropna()
        df.columns = df.columns.get_level_values(0)
        vix = float(df['Close'].iloc[-1])
        print(f"India VIX: {vix:.1f}")
        return vix
    except Exception:
        return 15.0   # fail-open with neutral value

# =========================================
# MARKET BREADTH (Nifty 500 sample)
# =========================================

def get_market_breadth():
    nifty500_sample = [
        # Large caps
        "RELIANCE.NS","TCS.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS",
        "HINDUNILVR.NS","SBIN.NS","BHARTIARTL.NS","KOTAKBANK.NS","BAJFINANCE.NS",
        "LT.NS","HCLTECH.NS","AXISBANK.NS","ASIANPAINT.NS","MARUTI.NS",
        "TITAN.NS","SUNPHARMA.NS","ULTRACEMCO.NS","WIPRO.NS","NTPC.NS",
        # Mid caps
        "PERSISTENT.NS","COFORGE.NS","POLYCAB.NS","DIXON.NS","TRENT.NS",
        "ETERNAL.NS","DMART.NS","ADANIGREEN.NS","HAVELLS.NS","MUTHOOTFIN.NS",
        "CDSL.NS","BSE.NS","ANGELONE.NS","TMPV.NS","M&M.NS",
        "DRREDDY.NS","CIPLA.NS","DIVISLAB.NS","PIDILITIND.NS","DEEPAKNTR.NS",
        "IRFC.NS","RVNL.NS","HAL.NS","BEL.NS","TATAPOWER.NS",
        "SUZLON.NS","WAAREEENER.NS","CHOLAFIN.NS","IDFCFIRSTB.NS","MANKIND.NS"
    ]
    above_50 = 0
    total    = 0
    for sym in nifty500_sample:
        try:
            df = yf.download(sym, period="6mo", interval="1d", progress=False)
            df = df.dropna()
            df.columns = df.columns.get_level_values(0)
            df, _ = completed_bars(df)
            if df.empty or len(df) < 50:
                continue
            df['EMA50'] = ta.trend.ema_indicator(df['Close'], window=50)
            if float(df['Close'].iloc[-1]) > float(df['EMA50'].iloc[-1]):
                above_50 += 1
            total += 1
            time.sleep(0.3)
        except Exception:
            continue
    if total == 0:
        return 50
    pct = round((above_50 / total) * 100, 1)
    print(f"Market Breadth: {above_50}/{total} above EMA50 = {pct}%")
    return pct

# =========================================
# SECTOR ROTATION (NSE sectoral ETFs)
# =========================================

# Sectoral ETFs available on NSE via yfinance
SECTOR_ETFS_INDIA = {
    "BANKBEES.NS":   "Banking",
    "PSUBNKBEES.NS": "PSU Banks",
    "ITBEES.NS":     "IT",
    "PHARMABEES.NS": "Pharma",
    "MOM100.NS":     "Momentum/Auto",
    "JUNIORBEES.NS": "Midcap",
    "NIFTYBEES.NS":  "Nifty 50",
    "CPSE.NS":       "PSU/Defence",
}

# Map each theme to its nearest sector ETF for hot-sector bonus
THEME_TO_ETF = {
    "BANK":       "BANKBEES.NS",
    "PSU BANK":   "PSUBNKBEES.NS",
    "FINTECH":    "BANKBEES.NS",
    "INSURANCE":  "BANKBEES.NS",
    "CAP MKT":    "BANKBEES.NS",
    "IT":         "ITBEES.NS",
    "PHARMA":     "PHARMABEES.NS",
    "AUTO":       "MOM100.NS",
    "EV":         "MOM100.NS",
    "DEFENCE":    "CPSE.NS",
    "RAILWAYS":   "CPSE.NS",
    "CONSUMP":    "JUNIORBEES.NS",
    "FMCG":       "NIFTYBEES.NS",
    "REALTY":     "JUNIORBEES.NS",
    "CEMENT":     "JUNIORBEES.NS",
    "METAL":      "JUNIORBEES.NS",
    "ELECTRONICS":"JUNIORBEES.NS",
    "ELECTRICAL": "JUNIORBEES.NS",
    "CHEM":       "JUNIORBEES.NS",
    "AGROCHEM":   "JUNIORBEES.NS",
    "RENEW":      "NIFTYBEES.NS",
    "INFRA":      "NIFTYBEES.NS",
    "LOGISTICS":  "JUNIORBEES.NS",
    "TELECOM":    "NIFTYBEES.NS",
}

def get_sector_rotation():
    hot_sectors = set()
    sector_perf = {}

    for etf, name in SECTOR_ETFS_INDIA.items():
        try:
            df = yf.download(etf, period="3mo", interval="1d", progress=False)
            df = df.dropna()
            df.columns = df.columns.get_level_values(0)
            df, _ = completed_bars(df)   # partial-day volume would skew vol_trend
            if df.empty or len(df) < 21:
                continue
            ret_1w = float(df['Close'].pct_change(5).iloc[-1])
            ret_1m = float(df['Close'].pct_change(21).iloc[-1])
            avg_r  = float(df['Volume'].iloc[-5:].mean())
            avg_o  = float(df['Volume'].iloc[-21:-5].mean())
            vol_tr = avg_r / avg_o if avg_o > 0 else 1
            sector_perf[etf] = {
                "name": name, "ret_1w": ret_1w,
                "ret_1m": ret_1m, "vol_trend": vol_tr
            }
            time.sleep(0.3)
        except Exception:
            continue

    if not sector_perf:
        return hot_sectors

    all_1w = [v['ret_1w'] for v in sector_perf.values()]
    all_1m = [v['ret_1m'] for v in sector_perf.values()]
    med_1w = sorted(all_1w)[len(all_1w) // 2]
    med_1m = sorted(all_1m)[len(all_1m) // 2]

    print("\nSector Rotation (India):")
    for etf, d in sorted(sector_perf.items(), key=lambda x: x[1]['ret_1w'], reverse=True):
        is_hot = d['ret_1w'] > med_1w and d['ret_1m'] > med_1m and d['vol_trend'] > 0.9
        if is_hot:
            hot_sectors.add(etf)
        flag = "🔥" if is_hot else "  "
        print(f"  {flag} {etf:18} {d['name']:20} 1W:{d['ret_1w']:+.1%} 1M:{d['ret_1m']:+.1%}")

    return hot_sectors

# =========================================
# CANDLE QUALITY
# =========================================

def candle_quality_score(df):
    score = 0
    try:
        c1 = df.iloc[-1]
        c2 = df.iloc[-2]
        c3 = df.iloc[-3]
        atr         = float(df['ATR'].iloc[-1]) if 'ATR' in df.columns else float(c1['High'] - c1['Low'])
        today_range = float(c1['High'] - c1['Low'])
        today_body  = abs(float(c1['Close'] - c1['Open']))
        today_upper = float(c1['High']) - max(float(c1['Close']), float(c1['Open']))
        close_pos   = ((float(c1['Close']) - float(c1['Low'])) / today_range) if today_range > 0 else 0.5

        if close_pos > 0.70:                                        score += 2
        elif close_pos > 0.50:                                      score += 1
        elif close_pos < 0.30:                                      score -= 2

        if today_range > 0 and today_upper / today_range > 0.40:    score -= 1
        if today_body > atr * 0.5:                                  score += 1
        if float(c1['Open']) > float(c2['Close']) * 1.005:          score += 1
        if float(c1['Close']) > float(c2['High']):                  score += 1

        bull = sum([
            float(c1['Close']) > float(c1['Open']),
            float(c2['Close']) > float(c2['Open']),
            float(c3['Close']) > float(c3['Open']),
        ])
        if bull == 3:    score += 1
        elif bull <= 1:  score -= 1

        if today_range > 0 and today_body / today_range < 0.10:     score -= 1  # doji
    except Exception:
        pass
    return score

# =========================================
# FUNDAMENTAL FILTER
# (Stricter: EPS > -20, D/E < 200, ROE > 8%)
# =========================================

SKIP_FUNDAMENTAL = {
    "PSU BANK", "RAILWAYS", "DEFENCE", "RENEW", "METAL",
    "LOGISTICS", "CEMENT",
}

def passes_fundamental_filter(symbol, theme):
    if theme in SKIP_FUNDAMENTAL:
        return True
    cache      = load_cache()
    fund_cache = cache.get("fundamentals", {})
    if symbol in fund_cache:
        return fund_cache[symbol]
    result = True
    try:
        info = yf.Ticker(symbol).info
        if info:
            eps    = info.get("trailingEps", None)
            de     = info.get("debtToEquity", None)
            mktcap = info.get("marketCap", None)
            rev    = info.get("totalRevenue", None)
            roe    = info.get("returnOnEquity", None)
            sector = info.get("sector", "")
            if eps    is not None and eps    < -20:             result = False
            if de     is not None and de     > 200:             result = False
            if mktcap is not None and mktcap < 5_000_000_000:  result = False
            if rev    is not None and rev    <= 0:              result = False
            if roe    is not None and roe    < 0.08:
                if "Industrials" not in sector and "Utilities" not in sector and "Financial" not in sector:
                    result = False
    except Exception:
        result = True
    cache = load_cache()
    fund_cache = cache.get("fundamentals", {})
    fund_cache[symbol] = result
    cache["fundamentals"] = fund_cache
    save_cache(cache)
    return result

# =========================================
# MARKET TREND — NIFTY 50
# =========================================

def get_market_regime():
    """
    Returns (regime, label, risk_multiplier):
      'bull'    — above EMA50 + EMA200 → full size
      'caution' — above EMA200 only    → half size, raise score threshold
      'bear'    — below EMA200         → tiny size (0.25%), very high threshold,
                                         only sectors showing own strength scanned.
                                         Previously this was "cash only / no scans"
                                         but that caused missing pharma/defensive
                                         rallies when the broad market was weak.
    """
    df = yf.download("^NSEI", period="1y", interval="1d", progress=False)
    df = df.dropna()
    df.columns = df.columns.get_level_values(0)
    df, _ = completed_bars(df)
    if df.empty:
        return 'bear', 'Data error', 0
    df['EMA50']  = ta.trend.ema_indicator(df['Close'], window=50)
    df['EMA200'] = ta.trend.ema_indicator(df['Close'], window=200)
    latest = df.iloc[-1]
    close  = float(latest['Close'])
    ema50  = float(latest['EMA50'])
    ema200 = float(latest['EMA200'])
    print(f"NIFTY: {close:.0f} | EMA50: {ema50:.0f} | EMA200: {ema200:.0f}")
    if close > ema50 and close > ema200:
        return 'bull',    "Bullish (above EMA50 + EMA200)", 1.0
    elif close > ema200:
        return 'caution', "Caution (below EMA50, above EMA200) — half size", 0.5
    else:
        return 'bear',    "Bear market (below EMA200) — sector leaders only, ¼ size", 0.25

# =========================================
# SECTOR STRENGTH
# =========================================

# Expanded ETF map — more themes covered
SECTOR_ETF_STRENGTH_MAP = {
    "BANK":       "BANKBEES.NS",
    "PSU BANK":   "PSUBNKBEES.NS",
    "FINTECH":    "BANKBEES.NS",
    "INSURANCE":  "BANKBEES.NS",
    "CAP MKT":    "BANKBEES.NS",
    "IT":         "ITBEES.NS",
    "PHARMA":     "PHARMABEES.NS",
    "AUTO":       "MOM100.NS",
    "EV":         "MOM100.NS",
    "DEFENCE":    "CPSE.NS",
    "RAILWAYS":   "CPSE.NS",
    "CONSUMP":    "JUNIORBEES.NS",
    "REALTY":     "JUNIORBEES.NS",
    "CEMENT":     "JUNIORBEES.NS",
    "METAL":      "JUNIORBEES.NS",
    "ELECTRONICS":"JUNIORBEES.NS",
    "ELECTRICAL": "JUNIORBEES.NS",
    "CHEM":       "JUNIORBEES.NS",
    "AGROCHEM":   "JUNIORBEES.NS",
    "LOGISTICS":  "JUNIORBEES.NS",
}

def sector_is_strong(theme):
    etf = SECTOR_ETF_STRENGTH_MAP.get(theme)
    if not etf:
        return True   # no ETF proxy — pass through
    try:
        df = yf.download(etf, period="1y", interval="1d", progress=False)
        df = df.dropna()
        df.columns = df.columns.get_level_values(0)
        df, _ = completed_bars(df)
        if df.empty or len(df) < 50:
            return True
        df['EMA50']  = ta.trend.ema_indicator(df['Close'], window=50)
        df['EMA200'] = ta.trend.ema_indicator(df['Close'], window=200)
        close = float(df['Close'].iloc[-1])
        ema50 = float(df['EMA50'].iloc[-1])
        if len(df) >= 200:
            ema200 = float(df['EMA200'].iloc[-1])
            return close > ema50 and close > ema200
        return close > ema50
    except Exception:
        return True

# =========================================
# EARNINGS FILTER
# =========================================

def is_near_earnings(symbol, theme, days=10):
    if theme in SKIP_FUNDAMENTAL:
        return False
    try:
        cal = yf.Ticker(symbol).calendar
        if not cal:
            return False
        if isinstance(cal, dict):
            earn_dates = cal.get('Earnings Date', [])
            if not earn_dates:
                return False
            earn_date = pd.Timestamp(earn_dates[0]).date()
        else:
            if 'Earnings Date' not in cal.index:
                return False
            earn_date = pd.Timestamp(cal.loc['Earnings Date'].iloc[0]).date()
        # Look ahead only. A result already out is a known event, and post-earnings
        # moves are some of the best swing setups; the old abs() skipped them for 10 days.
        days_until = (earn_date - datetime.now(IST).date()).days
        if 0 <= days_until <= days:
            print(f"⚠️ {symbol} earnings in {days_until} days — skip")
            return True
    except Exception:
        pass
    return False

# =========================================
# NEWS SENTIMENT
# =========================================

BULLISH_WORDS = [
    "upgrade", "beat", "beats", "record", "breakout", "surge", "surges",
    "growth", "strong", "buy", "bullish", "outperform", "raises", "raised",
    "contract", "wins", "order", "profit", "revenue beat", "guidance raised",
    "buyback", "dividend", "partnership", "expansion", "acquisition"
]
BEARISH_WORDS = [
    "downgrade", "miss", "misses", "cut", "cuts", "warning", "weak",
    "loss", "losses", "sell", "probe", "fine", "recall", "investigation",
    "layoff", "guidance cut", "revenue miss", "bankruptcy", "lawsuit",
    "fraud", "halt", "suspended", "sebi", "default", "npa"
]

def get_news_sentiment(symbol):
    try:
        ticker = yf.Ticker(symbol)
        news   = ticker.news
        if not news:
            return 0, "Neutral", []
        score     = 0
        headlines = []
        for article in news[:6]:
            # yfinance changed its news schema to nest fields under
            # article["content"]["title"] instead of a flat article["title"].
            # Handle both shapes so this doesn't silently go blank again if
            # the schema shifts back/forward.
            title = article.get("title") or article.get("content", {}).get("title", "")
            if not title:
                continue
            low = title.lower()
            for w in BULLISH_WORDS:
                if w in low: score += 1
            for w in BEARISH_WORDS:
                if w in low: score -= 1
            headlines.append(title)
        if score >= 2:       label = "Positive"
        elif score <= -2:    label = "Negative"
        elif score == 1:     label = "Slightly Positive"
        elif score == -1:    label = "Slightly Negative"
        else:                label = "Neutral"
        return score, label, headlines[:3]
    except Exception:
        return 0, "Neutral", []

# =========================================
# 15-MIN CONFIRMATION (NSE intraday)
# =========================================

def completed_15m_bars(df):
    """Drop the last 15-min bar if it is still forming (its volume is only partial)."""
    last = pd.Timestamp(df.index[-1])
    now  = pd.Timestamp.now(tz=last.tz) if last.tzinfo else pd.Timestamp.now(tz=IST).tz_localize(None)
    return df.iloc[:-1] if last + pd.Timedelta(minutes=15) > now else df


def time_of_day_volume_ratio(df, n_bars=3):
    """
    Volume of the last n completed 15-min bars against the same clock times on earlier
    days. Intraday volume is U-shaped (heavy at the open and close, light at midday), so
    comparing late-morning bars with the last 20 bars, which include the opening rush,
    made almost every stock look "thin" around 11:30. Returns None when there are fewer
    than 2 earlier days to compare with.
    """
    recent = df.iloc[-n_bars:]
    days   = df.index.normalize()
    today  = days[-1]
    cur, ref = 0.0, 0.0
    for ts, vol in recent['Volume'].items():
        same_slot = df[(df.index.time == ts.time()) & (days < today)]['Volume']
        if len(same_slot) < 2:
            return None
        cur += float(vol)
        ref += float(same_slot.mean())
    return cur / ref if ref > 0 else None


def passes_15min_check(symbol, signal_close):
    """15-min confirmation. Drift is measured from the signal (last completed) close."""
    daily_entry = signal_close
    try:
        df = yf.download(symbol, period="5d", interval="15m", progress=False)
        if df is None or df.empty or len(df) < 30:
            return True, "Data unavailable"
        df = df.dropna()
        df.columns = df.columns.get_level_values(0)
        if len(df) < 30:
            return True, "Insufficient bars"

        current_price = float(df['Close'].iloc[-1])   # live price, from the forming bar
        drift = (current_price - daily_entry) / daily_entry
        df = completed_15m_bars(df)                    # indicators on finished bars only

        if drift > 0.03:
            return False, f"Price ran +{drift:.1%} above entry — chasing risk"
        if drift < -0.04:
            return False, f"Price dropped {drift:.1%} — setup breaking"

        macd_line   = ta.trend.macd(df['Close'], window_slow=26, window_fast=12)
        macd_signal = ta.trend.macd_signal(df['Close'], window_slow=26, window_fast=12, window_sign=9)
        macd_ok     = float(macd_line.iloc[-1]) > float(macd_signal.iloc[-1])

        rsi   = ta.momentum.rsi(df['Close'], window=14)
        rsi_v = float(rsi.iloc[-1])
        rsi_ok = 45 < rsi_v < 78

        vol_ratio = time_of_day_volume_ratio(df)
        if vol_ratio is None:   # not enough history: fall back to the last 20 bars
            avg_vol   = float(df['Volume'].iloc[-20:].mean())
            vol_ratio = float(df['Volume'].iloc[-3:].mean()) / avg_vol if avg_vol > 0 else 1.0
        vol_ok = vol_ratio >= 0.8

        fails = []
        if not macd_ok: fails.append("15m MACD bearish")
        if not rsi_ok:  fails.append(f"15m RSI={rsi_v:.0f}")
        if not vol_ok:  fails.append(f"15m vol thin ({vol_ratio:.0%} of usual for this time)")

        if len(fails) >= 2:
            return False, " | ".join(fails)
        elif fails:
            return True, f"⚠️ Minor: {fails[0]}"
        else:
            return True, f"✅ RSI={rsi_v:.0f}, MACD bullish, vol OK"

    except Exception as e:
        return True, f"Check skipped ({e})"

# =========================================
# PORTFOLIO RISK
# =========================================

def get_portfolio_positions():
    pos_file = Path(PORTFOLIO_FILE)
    if not pos_file.exists():
        return {}
    positions = {}
    try:
        with open(pos_file, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                sym = row.get('symbol', '').strip().upper()
                if not sym:
                    continue
                try:
                    positions[sym] = {
                        'shares': int(float(row.get('shares', 0))),
                        'entry':  float(row.get('entry_price', 0)),
                        'theme':  row.get('sector', 'OTHER').strip(),
                    }
                except (ValueError, KeyError):
                    continue
    except Exception as e:
        print(f"⚠️ Could not read {PORTFOLIO_FILE}: {e}")
    return positions

def get_portfolio_heat(positions):
    if not positions:
        return 0.0, {}, "No open positions"
    total_invested = 0.0
    theme_invested = {}
    for sym, pos in positions.items():
        value = pos['shares'] * pos['entry']
        total_invested += value
        th = pos['theme']
        theme_invested[th] = theme_invested.get(th, 0.0) + value
    total_pct  = total_invested / ACCOUNT_SIZE
    theme_pct  = {th: v / ACCOUNT_SIZE for th, v in theme_invested.items()}
    lines = [f"Portfolio heat: {total_pct:.0%} deployed (₹{total_invested:,.0f})"]
    for th, pct in sorted(theme_pct.items(), key=lambda x: -x[1]):
        bar = "🔴" if pct > MAX_SECTOR_HEAT else "🟡" if pct > MAX_SECTOR_HEAT * 0.7 else "🟢"
        lines.append(f"  {bar} {th}: {pct:.0%}")
    return total_pct, theme_pct, "\n".join(lines)

def pick_blocked_by_portfolio(pick, positions, theme_pct):
    sym    = pick['Symbol']
    theme  = pick['Theme']
    invest = pick['Invested']

    # Check using .NS suffix too
    if sym in positions or f"{sym}.NS" in positions:
        return True, f"{sym} already in portfolio"

    new_theme_pct = theme_pct.get(theme, 0.0) + (invest / ACCOUNT_SIZE)
    if new_theme_pct > MAX_SECTOR_HEAT:
        return True, f"{theme} theme would be {new_theme_pct:.0%} > {MAX_SECTOR_HEAT:.0%} limit"

    return False, ""

# =========================================
# TRADE LOGGING
# =========================================

TRADE_LOG_FIELDS = [
    'date', 'symbol', 'theme', 'setup', 'score',
    'entry', 'stop', 'target', 'qty', 'invested',
    'risk_inr', 'reward_inr', 'rr',
    'news_sentiment', 'confirmed_15m',
    'outcome', 'outcome_date', 'exit_price', 'pnl_inr', 'pnl_pct',
    # Added with the scale-out/trailing exit. 'target' holds the partial-profit price for
    # "scale_trail" rows and the fixed 3R target for older "3R" rows.
    'exit_rule', 'partial_date', 'trail_stop', 'r_multiple',
]


def _read_log_rows():
    with open(TRADE_LOG_FILE, newline='') as f:
        reader = csv.DictReader(f)
        return list(reader), (reader.fieldnames or [])


def _write_log_rows(rows):
    with open(TRADE_LOG_FILE, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_LOG_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _r_of(row):
    """R multiple of a closed row: from the column, else from its prices (older rows)."""
    try:
        if str(row.get('r_multiple', '')).strip():
            return float(row['r_multiple'])
        entry, stop = float(row['entry']), float(row['stop'])
        return (float(row['exit_price']) - entry) / (entry - stop)
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        return None


def ensure_log_schema():
    """
    Bring trade_log.csv up to TRADE_LOG_FIELDS. Rows logged before the exit change are
    marked exit_rule=3R, so they keep closing under the rule they were alerted with, and
    closed ones get their R multiple filled in.
    """
    if not Path(TRADE_LOG_FILE).exists():
        return
    try:
        rows, fields = _read_log_rows()
    except Exception as e:
        print(f"⚠️ Could not read trade log: {e}")
        return
    if fields == TRADE_LOG_FIELDS:
        return
    for row in rows:
        if not (row.get('exit_rule') or '').strip():
            row['exit_rule'] = '3R'
        if (row.get('outcome') or '').strip() and not (row.get('r_multiple') or '').strip():
            r = _r_of(row)
            row['r_multiple'] = round(r, 2) if r is not None else ''
    _write_log_rows(rows)
    print(f"📋 {TRADE_LOG_FILE}: upgraded to the current columns ({len(rows)} rows)")


def get_open_signal_symbols():
    """Symbols with a logged signal that has not closed yet.

    The scan leaves these out: they were already alerted, the log tracks them at the
    original entry and stop, and "Signal updates" reports their partials, trail moves and
    exits. Re-alerting them as a fresh BUY at the live price (16-Dec: 5 of 7 India alerts)
    showed an entry, stop and size that nothing was tracking.
    """
    return {r['symbol'] for r in _open_signal_rows()}


def _open_signal_rows():
    if not Path(TRADE_LOG_FILE).exists():
        return []
    try:
        rows, _ = _read_log_rows()
    except Exception as e:
        print(f"⚠️ Could not read trade log: {e}")
        return []
    return [r for r in rows if r.get('symbol') and not (r.get('outcome') or '').strip()]


def theme_group(theme):
    return THEME_GROUP.get(theme, theme)


def get_open_risk_by_theme():
    """Open signals per theme group that still carry risk. A signal whose stop has been
    trailed to entry or above can no longer lose, so it does not count."""
    counts = {}
    for r in _open_signal_rows():
        try:
            entry = float(r.get('entry') or 0)
            stop  = float(r.get('trail_stop') or r.get('stop') or 0)
        except ValueError:
            continue
        if entry > 0 and stop >= entry:
            continue
        g = theme_group((r.get('theme') or 'OTHER').strip())
        if g == "OTHER":
            continue   # unrelated stocks with no theme: nothing in common to limit
        counts[g] = counts.get(g, 0) + 1
    return counts


def log_picks(picks, confirmed_map, sentiment_map):
    """Append picks to trade_log.csv.

    Skips a symbol that already has an open signal (no outcome yet) — re-logging it
    every run made one stop-out count as many losses in the win-rate stats.
    """
    log_file    = Path(TRADE_LOG_FILE)
    today_str   = datetime.now(IST).strftime('%Y-%m-%d')
    file_exists = log_file.exists()
    existing    = set()
    open_syms   = set()
    if file_exists:
        try:
            rows, _ = _read_log_rows()
            for row in rows:
                existing.add((row.get('date',''), row.get('symbol','')))
                if not (row.get('outcome') or '').strip():
                    open_syms.add(row.get('symbol',''))
        except Exception:
            pass
    logged = 0
    with open(log_file, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=TRADE_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        for pick in picks:
            sym = pick['Symbol']
            if (today_str, sym) in existing or sym in open_syms:
                continue  # already logged today, or an earlier signal is still open
            writer.writerow({
                'date':           today_str,
                'symbol':         sym,
                'theme':          pick['Theme'],
                'setup':          pick.get('Setup', ''),
                'score':          pick['Score'],
                'entry':          pick['Entry'],
                'stop':           pick['Stop'],
                'target':         pick['Target'],
                'qty':            pick['Qty'],
                'invested':       int(pick['Invested']),
                'risk_inr':       int(pick['Risk₹']),
                'reward_inr':     int(pick['Reward₹']),
                'rr':             PARTIAL_R,
                'news_sentiment': sentiment_map.get(sym, ('', 'N/A', []))[1],
                'confirmed_15m':  'Yes' if confirmed_map.get(sym, (True,''))[0] else 'No',
                'outcome':        '',
                'outcome_date':   '',
                'exit_price':     '',
                'pnl_inr':        '',
                'pnl_pct':        '',
                'exit_rule':      EXIT_RULE,
                'partial_date':   '',
                'trail_stop':     pick['Stop'],
                'r_multiple':     '',
            })
            logged += 1
    print(f"📋 Logged {logged} new picks to {TRADE_LOG_FILE} ({len(picks) - logged} already open/logged)")


def update_trade_outcomes():
    """
    Replay every open signal in trade_log.csv through its exit rule (exits.py), using the
    daily bars after the signal day. Closes signals that exited, records partial-profit
    dates and the current trailing stop on open ones, and returns a list of one-line
    events (partial taken, stop moved, closed) for the Telegram summary.
    """
    if not Path(TRADE_LOG_FILE).exists():
        return []
    try:
        rows, _ = _read_log_rows()
    except Exception as e:
        print(f"⚠️ Could not read trade log: {e}")
        return []

    today     = pd.Timestamp(datetime.now(IST).date())
    open_rows = [r for r in rows if not (r.get('outcome') or '').strip() and r.get('symbol')]

    # One download per symbol, starting early enough to have ATR(14) on the first bar
    earliest = {}
    for r in open_rows:
        d = r.get('date', '')
        if d and (r['symbol'] not in earliest or d < earliest[r['symbol']]):
            earliest[r['symbol']] = d
    bars = {}
    for sym, d in earliest.items():
        fetch_sym = sym if sym.endswith('.NS') else f"{sym}.NS"
        start = (pd.Timestamp(d) - timedelta(days=45)).strftime('%Y-%m-%d')
        try:
            df = yf.download(fetch_sym, start=start, interval="1d", progress=False)
            if df is None or df.empty:
                continue
            df = df.dropna()
            df.columns = df.columns.get_level_values(0)
            df, _ = completed_bars(df)   # never exit on an unfinished bar
            bars[sym] = exits.add_atr(df)
        except Exception as e:
            print(f"  ⚠️ {sym} outcome check failed: {e}")

    events  = []
    changed = False
    for row in open_rows:
        sym = row['symbol']
        df  = bars.get(sym)
        try:
            entry = float(row.get('entry') or 0)
            stop  = float(row.get('stop') or 0)
            qty   = int(float(row.get('qty') or 0))
        except ValueError:
            continue
        if entry <= 0 or df is None:
            continue
        rule     = (row.get('exit_rule') or '3R').strip()
        sig_date = pd.Timestamp(row['date'])
        # Bars after the signal day only — the signal-day bar includes prices from before the alert
        after = df[df.index.normalize() > sig_date]
        try:
            res = exits.simulate_exit(after, entry, stop, rule=rule,
                                      start_date=sig_date, today=today)
        except Exception as e:
            print(f"  ⚠️ {sym} outcome check failed: {e}")
            continue
        if res is None:
            continue

        if res['partial_date'] is not None and not (row.get('partial_date') or '').strip():
            row['partial_date'] = pd.Timestamp(res['partial_date']).strftime('%Y-%m-%d')
            changed = True
            if res['status'] == 'OPEN':
                events.append(f"💰 {sym}: partial hit ₹{res['partial_price']:.2f} — "
                              f"book {int(PARTIAL_FRACTION*100)}%, stop → ₹{entry:.2f} (breakeven)")

        if res['status'] != 'OPEN':
            exit_price = round(res['exit_price'], 2)
            r_mult     = round(res['r_multiple'], 2)
            row['outcome']      = res['status']
            row['outcome_date'] = pd.Timestamp(res['exit_date']).strftime('%Y-%m-%d')
            row['exit_price']   = exit_price
            row['pnl_inr']      = round((exit_price - entry) * qty, 2)
            row['pnl_pct']      = round((exit_price - entry) / entry * 100, 2)
            row['r_multiple']   = r_mult
            row['trail_stop']   = ''
            changed = True
            emoji = {"TARGET HIT": "✅", "TRAILED": "✅", "STOPPED": "❌"}.get(res['status'], "⌛")
            line  = f"{emoji} {sym}: {res['status']} at ₹{exit_price:.2f} avg | {r_mult:+.2f}R"
            print(f"  {line} | P&L ₹{row['pnl_inr']:+.0f}")
            events.append(line)
        else:
            close = res['last_close'] if res['last_close'] is not None else entry
            new_stop = round(res['stop'], 2)
            try:
                old_stop = float(row.get('trail_stop') or stop)
            except ValueError:
                old_stop = stop
            if rule != '3R' and new_stop > old_stop + 0.005:
                row['trail_stop'] = new_stop
                changed = True
                if res['partial_date'] is not None and new_stop > entry:
                    events.append(f"🔼 {sym}: trail stop ₹{old_stop:.2f} → ₹{new_stop:.2f}")
            unreal_r = (close - entry) / (entry - stop)
            print(f"  🔄 {sym}: open | ₹{close:.2f} ({unreal_r:+.2f}R) | stop ₹{new_stop:.2f}"
                  + (" | partial taken" if res['partial_date'] is not None else ""))

    if changed:
        try:
            _write_log_rows(rows)
            print(f"📋 Updated {TRADE_LOG_FILE}")
        except Exception as e:
            print(f"⚠️ Could not write trade log: {e}")
    return events


def _closed_unique(df):
    """Closed signals, each exit counted once (older logs re-logged the same open signal
    every run; those copies all close on the same day with the same result)."""
    closed = df[df["outcome"].fillna("").astype(str).str.strip() != ""].copy()
    closed = closed.sort_values("date").drop_duplicates(["symbol", "outcome", "outcome_date"])
    closed["R"] = [_r_of(r) for r in closed.to_dict("records")]
    return closed.dropna(subset=["R"])


def print_trade_stats():
    if not Path(TRADE_LOG_FILE).exists():
        return
    try:
        closed = _closed_unique(pd.read_csv(TRADE_LOG_FILE, dtype=str))
    except Exception:
        return
    if closed.empty:
        return
    n   = len(closed)
    win = (closed["R"] > 0).mean() * 100
    print(f"\n📈 Trade History: {n} closed | Win rate: {win:.0f}% | "
          f"Avg: {closed['R'].mean():+.2f}R | Total: {closed['R'].sum():+.1f}R")
    for rule, g in closed.groupby(closed["exit_rule"].fillna("3R")):
        print(f"   {rule:12} {len(g):3} closed | win {(g['R'] > 0).mean()*100:.0f}% | avg {g['R'].mean():+.2f}R")

# =========================================
# MAIN TECHNICAL SCANNER
# =========================================

def check_stock(symbol, nifty_df, hot_sectors, threshold=SCORE_THRESHOLD, risk_pct=RISK_PER_TRADE):
    try:
        df = yf.download(symbol, period="2y", interval="1d", progress=False)
        if df is None or df.empty or len(df) < 200:
            return None
        df = df.dropna()
        df.columns = df.columns.get_level_values(0)
        df, live_bar = completed_bars(df)
        if df.empty or len(df) < 200:
            return None

        signal_close = float(df['Close'].iloc[-1])
        live_price   = float(live_bar['Close']) if live_bar is not None else signal_close
        price = live_price
        if price < 20.0:
            return None

        # The setup is judged on the last completed bar; skip it if the live price has
        # already run away from that close (chasing) or broken down from it.
        drift = (live_price - signal_close) / signal_close
        if drift > MAX_CHASE_PCT or drift < -MAX_FADE_PCT:
            return None

        avg_turnover = float(df['Close'].iloc[-20:].mean() * df['Volume'].iloc[-20:].mean())
        if avg_turnover < 20_000_000:   # ₹2 crore daily
            return None

        # ---- INDICATORS ----
        df['EMA10']  = ta.trend.ema_indicator(df['Close'], window=10)
        df['EMA20']  = ta.trend.ema_indicator(df['Close'], window=20)
        df['EMA50']  = ta.trend.ema_indicator(df['Close'], window=50)
        df['EMA200'] = ta.trend.ema_indicator(df['Close'], window=200)
        df['RSI']    = ta.momentum.rsi(df['Close'], window=14)
        df['AvgVol'] = df['Volume'].rolling(20).mean()
        df['HH20']   = df['High'].rolling(20).max()
        df['High52'] = df['High'].rolling(252).max()
        df['Low52']  = df['Low'].rolling(252).min()

        df['TR'] = (
            df['High'] - df['Low']
        ).combine(abs(df['High'] - df['Close'].shift(1)), max
        ).combine(abs(df['Low']  - df['Close'].shift(1)), max)
        df['ATR'] = df['TR'].rolling(14).mean()

        # ADX — trend strength
        df['ADX'] = ta.trend.adx(df['High'], df['Low'], df['Close'], window=14)
        adx_val   = float(df['ADX'].iloc[-1]) if not pd.isna(df['ADX'].iloc[-1]) else 20.0

        # Bollinger Band Squeeze
        df['BB_upper'] = ta.volatility.bollinger_hband(df['Close'], window=20, window_dev=2)
        df['BB_lower'] = ta.volatility.bollinger_lband(df['Close'], window=20, window_dev=2)
        df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / df['Close']
        bb_squeeze = False
        if len(df) >= 60:
            pct20      = float(df['BB_width'].iloc[-60:].quantile(0.20))
            bb_squeeze = float(df['BB_width'].iloc[-1]) < pct20

        # OBV
        df['OBV']       = ta.volume.on_balance_volume(df['Close'], df['Volume'])
        df['OBV_EMA20'] = ta.trend.ema_indicator(df['OBV'], window=20)
        obv_rising      = float(df['OBV'].iloc[-1]) > float(df['OBV_EMA20'].iloc[-1])
        obv_slope       = float(df['OBV'].iloc[-1]) - float(df['OBV'].iloc[-10])
        obv_trend_pos   = obv_slope > 0

        # MACD
        df['MACD']   = ta.trend.macd(df['Close'], window_slow=26, window_fast=12)
        df['MACD_S'] = ta.trend.macd_signal(df['Close'], window_slow=26, window_fast=12, window_sign=9)
        df['MACD_H'] = ta.trend.macd_diff(df['Close'], window_slow=26, window_fast=12, window_sign=9)

        macd_now     = float(df['MACD'].iloc[-1])
        macd_sig_now = float(df['MACD_S'].iloc[-1])
        macd_prev    = float(df['MACD'].iloc[-2])
        macd_sig_prv = float(df['MACD_S'].iloc[-2])
        macd_hist_n  = float(df['MACD_H'].iloc[-1])
        macd_hist_p  = float(df['MACD_H'].iloc[-2])

        macd_crossed_up  = macd_prev < macd_sig_prv and macd_now > macd_sig_now
        macd_above_sig   = macd_now > macd_sig_now
        macd_hist_rising = macd_hist_n > macd_hist_p and macd_hist_n > 0
        macd_above_zero  = macd_now > 0

        # ROC-21
        df['ROC21'] = df['Close'].pct_change(21)
        roc21 = float(df['ROC21'].iloc[-1])

        # Relative strength vs Nifty
        s3  = df['Close'].pct_change(63).iloc[-1]
        s6  = df['Close'].pct_change(126).iloc[-1]
        s12 = df['Close'].pct_change(252).iloc[-1] if len(df) >= 252 else s6
        n3  = nifty_df['Close'].pct_change(63).iloc[-1]
        n6  = nifty_df['Close'].pct_change(126).iloc[-1]
        n12 = nifty_df['Close'].pct_change(252).iloc[-1]
        rs  = sum([s3 > n3, s6 > n6, s12 > n12])

        latest = df.iloc[-1]
        prev   = df.iloc[-2]
        score  = 0

        # ---- RELATIVE STRENGTH ----
        if rs >= 2: score += 2
        if rs == 3: score += 1

        # ---- EMA TREND STACK ----
        if latest['EMA10']  > latest['EMA20']:  score += 2
        if latest['EMA20']  > latest['EMA50']:  score += 2
        if latest['EMA50']  > latest['EMA200']: score += 2
        if latest['Close']  > latest['EMA50']:  score += 1
        if latest['Close']  > latest['EMA200']: score += 2

        # ---- RSI ----
        rsi      = float(latest['RSI'])
        rsi_prev = float(prev['RSI'])
        if rsi < 40:                                    score -= 2
        if rsi_prev < 50 and rsi > 50:                  score += 2   # fresh cross above midline
        elif 55 < rsi < 75:                             score += 2   # healthy momentum zone
        elif rsi > 50 and rsi > rsi_prev:               score += 1   # above 50 and rising
        if rsi > 80:                                    score -= 2
        elif rsi > 75:                                  score -= 1

        # ---- BREAKOUT ----
        broke_20d = latest['Close'] > prev['HH20']
        if broke_20d:                                   score += 2
        ath_dist = latest['Close'] / latest['High52']
        if ath_dist > 0.90:                             score += 2
        elif ath_dist > 0.80:                           score += 1

        # ---- VOLUME ----
        rvol = 0.0
        if latest['AvgVol'] > 0:
            rvol = latest['Volume'] / latest['AvgVol']
            if rvol > 2.0:   score += 2
            elif rvol > 1.5: score += 1

        # ---- BREAKOUT + VOLUME CONFIRMATION ----
        if broke_20d and rvol > 1.5: score += 1

        # ---- ATR EXPANDING ----
        if latest['ATR'] > df['ATR'].iloc[-5]: score += 1

        # ---- ENTRY QUALITY ----
        dist_ema20 = (latest['Close'] - latest['EMA20']) / latest['EMA20']
        if dist_ema20 < 0.05:   score += 2
        elif dist_ema20 < 0.08: score += 1
        elif dist_ema20 > 0.15: score -= 1

        # ---- 60-DAY OUTPERFORMANCE ----
        if len(df) >= 60 and len(nifty_df) >= 60:
            sr = float(df['Close'].squeeze().pct_change(60).iloc[-1])
            nr = float(nifty_df['Close'].squeeze().pct_change(60).iloc[-1])
            if sr > nr * 1.5:  score += 2
            elif sr > nr:      score += 1

        # ---- DISTRIBUTION PENALTY ----
        recent_high = df['High'].iloc[-10:].max()
        if latest['Close'] < recent_high * 0.85: score -= 2

        # ---- OVEREXTENSION / "STRAIGHT UP, NEEDS COOL-OFF" ----
        # Catches the case a human reviewer flags on sight (e.g. NETWEB 10-Aug-26:
        # "looks nice but straight up here, would be better with 1-2 days cool off")
        # but that the rest of the scorer actually rewards — fresh RSI cross,
        # rising MACD hist, rising OBV, and a volume breakout all fire on exactly
        # this kind of sharp, un-rested move. This looks at the last 3 sessions
        # directly instead of relying on those proxies.
        last3 = df.iloc[-3:]
        up_days_3 = int((last3['Close'] > last3['Open']).sum())
        move_3d = float((latest['Close'] - df['Close'].iloc[-4]) / df['Close'].iloc[-4]) if len(df) >= 4 else 0.0
        no_pullback_1d = float(latest['Close']) > float(prev['Close']) and float(prev['Close']) > float(df['Close'].iloc[-3])

        overextended = False
        if move_3d > 0.08 and up_days_3 >= 2:
            overextended = True
        if up_days_3 == 3 and move_3d > 0.06:
            overextended = True

        # Institutional breakout exception: skip overextension penalty when
        # volume is 3x+ normal AND stock is near its 52-week high — that's
        # real institutional buying, not retail chasing. This is what caused
        # pharma leaders to be missed on their breakout days.
        is_institutional_breakout = rvol > 3.0 and ath_dist > 0.92

        if not is_institutional_breakout:
            if overextended:
                score -= 3
            elif no_pullback_1d and move_3d > 0.05:
                score -= 1

        # ---- OBV ----
        if obv_rising and obv_trend_pos:               score += 2
        elif obv_rising:                                score += 1
        elif not obv_trend_pos and not obv_rising:      score -= 2

        # ---- MACD ----
        if macd_crossed_up:                             score += 2
        elif macd_above_sig and macd_hist_rising:       score += 2
        elif macd_above_sig:                            score += 1
        elif not macd_above_sig and macd_hist_n < 0:   score -= 1
        if macd_above_zero:                             score += 1   # India-specific: above zero line bonus

        # ---- ADX ----
        if adx_val > 30:   score += 2
        elif adx_val > 20: score += 1
        elif adx_val < 15: score -= 2

        # ---- ROC-21 (India-specific momentum) ----
        if roc21 > 0.15:   score += 1
        if roc21 < 0:      score -= 1

        # ---- BB SQUEEZE ----
        if bb_squeeze: score += 3

        # ---- CANDLE QUALITY ----
        candle_score = candle_quality_score(df)
        score += candle_score

        # ---- HOT SECTOR BONUS ----
        theme     = sector_map.get(symbol, "OTHER")
        theme_etf = THEME_TO_ETF.get(theme)
        if theme_etf and theme_etf in hot_sectors:
            score += 2

        # ---- SETUP TYPE (before threshold so we can adjust it) ----
        if bb_squeeze and broke_20d:
            setup = "Squeeze Breakout"
        elif broke_20d and rvol > 2.0:
            setup = "Volume Breakout"
        elif dist_ema20 < 0.05 and rsi > 50:
            setup = "EMA20 Pullback"
        elif ath_dist > 0.95:
            setup = "ATH Breakout"
        elif bb_squeeze:
            setup = "Squeeze Setup"
        else:
            setup = "Trend Continuation"

        # Breakouts no longer get a lower bar (it was 4 pts below, set when scores ran
        # lower); the weakest setups in the trade log must clear a higher one.
        effective_threshold = threshold + SETUP_THRESHOLD_ADJ.get(setup, 0)

        if setup in BREAKOUT_SETUPS and drift < -MAX_FADE_PCT_BREAKOUT:
            return None   # the breakout is failing intraday

        # Momentum alert: strong volume breakout near 52w high, even below threshold
        is_momentum_alert = (
            rvol > 2.5 and
            float(latest['Close']) > float(prev['HH20']) and
            ath_dist > 0.90 and
            float(latest['Close']) > float(latest['EMA50']) and
            score >= 10
        )

        if score < effective_threshold and not is_momentum_alert:
            return None

        # ---- POSITION SIZING ----
        # Entry at the live price; the stop also respects today's low so far.
        entry        = live_price
        atr          = float(latest['ATR'])
        five_bar_low = float(df['Low'].iloc[-5:].min())
        if live_bar is not None:
            five_bar_low = min(five_bar_low, float(live_bar['Low']))
        atr_stop     = entry - (MAX_ATR_STOP * atr)
        # Below the 5-day low, but never more than MAX_ATR_STOP nor less than MIN_ATR_STOP ATRs away
        stop         = min(max(five_bar_low, atr_stop), entry - MIN_ATR_STOP * atr)
        risk         = entry - stop

        if risk <= 0 or risk > entry * MAX_STOP_PCT:
            return None

        # Size so a stop-out loses risk_amt, capped at MAX_POSITION_PCT of capital
        risk_amt = ACCOUNT_SIZE * risk_pct
        max_qty  = int(ACCOUNT_SIZE * MAX_POSITION_PCT / entry)
        qty      = min(int(risk_amt / risk), max_qty)
        if qty <= 0:
            return None

        # "Target" is now the partial-profit level; the rest of the position is trailed
        target   = entry + (risk * PARTIAL_R)
        invested = round(entry * qty, 0)
        acct_pct = round((invested / ACCOUNT_SIZE) * 100, 1)

        # ---- LABELS ----
        if candle_score >= 3:    candle_label = "Strong"
        elif candle_score >= 1:  candle_label = "Good"
        elif candle_score == 0:  candle_label = "Neutral"
        else:                    candle_label = "Weak"

        if macd_crossed_up:   macd_label = "Fresh cross"
        elif macd_above_sig:  macd_label = "Bullish"
        else:                 macd_label = "Bearish"

        obv_label = "Confirming" if obv_rising and obv_trend_pos else \
                    "Rising"     if obv_rising else "Diverging"

        adx_label = f"{adx_val:.0f} ({'Strong' if adx_val > 30 else 'Moderate' if adx_val > 20 else 'Weak'})"

        if overextended:
            extension_label = f"⚠️ Extended ({move_3d:+.1%}/3d, {up_days_3}/3 up) — consider 1-2 day cool-off"
        elif no_pullback_1d and move_3d > 0.05:
            extension_label = f"Slightly stretched ({move_3d:+.1%}/3d)"
        else:
            extension_label = "OK"

        return {
            "Symbol":    symbol.replace(".NS", ""),
            "Theme":     theme,
            "Score":     score,
            "Setup":     setup,
            "Candle":    candle_label,
            "MACD":      macd_label,
            "OBV":       obv_label,
            "ADX":       adx_label,
            "Squeeze":   "Yes" if bb_squeeze else "No",
            "Extension": extension_label,
            "RVOL":      round(rvol, 1),
            "RSI":       round(rsi, 1),
            "Move3d":    f"{move_3d:+.1%}",
            "MomentumAlert": is_momentum_alert and score < effective_threshold,
            "Entry":     round(entry, 2),
            "SignalClose": round(signal_close, 2),
            "ATR":       round(atr, 2),
            "Stop":      round(float(stop), 2),
            "Target":    round(float(target), 2),
            "StopPct":   round((entry - float(stop)) / entry * 100, 1),
            "TargetPct": round((float(target) - entry) / entry * 100, 1),
            "Qty":       qty,
            "Invested":  invested,
            "AcctPct":   acct_pct,
            "Risk₹":     round(risk * qty, 0),
            "Reward₹":   round((float(target) - entry) * qty, 0),
        }

    except Exception as e:
        print(f"  ⚠️ {symbol}: {e}")
        return None

# =========================================
# SIGNAL PERFORMANCE (reads trade_log.csv)
# =========================================

def get_recent_performance(n_days: int = 60) -> dict:
    """
    Signal quality for the last n_days, in R. Every closed outcome counts (the old version
    left EXPIRED out, which hid a third of the results); a win is any exit above 0R.
    """
    path = Path(TRADE_LOG_FILE)
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, dtype=str)
        if df.empty or "outcome" not in df.columns:
            return {}
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        cutoff     = datetime.now(IST).replace(tzinfo=None) - timedelta(days=n_days)
        recent     = df[df["date"] >= cutoff].copy()
        closed     = _closed_unique(recent)

        def stats(rows):
            total = len(rows)
            wins  = int((rows["R"] > 0).sum())
            return {"trades": total, "wins": wins,
                    "win_rate": round(wins / total, 2) if total else None,
                    "avg_r":    round(float(rows["R"].mean()), 2) if total else None}

        by_setup = {g: stats(gdf) for g, gdf in closed.groupby("setup") if len(gdf) >= MIN_PERF_SAMPLE}
        by_theme = {g: stats(gdf) for g, gdf in closed.groupby("theme") if len(gdf) >= MIN_PERF_SAMPLE}

        last5  = closed.sort_values("outcome_date").tail(5)
        streak = " → ".join(f"{r:+.1f}R" for r in last5["R"]) if not last5.empty else "No closed trades yet"

        return {
            "window_days":   n_days,
            "total_signals": len(recent),
            "overall":       stats(closed),
            "by_setup":      by_setup,
            "by_theme":      by_theme,
            "recent_streak": streak,
        }
    except Exception as e:
        print(f"  ⚠️ Performance read failed: {e}")
        return {}


# =========================================
# CLAUDE REASONING LAYER
# =========================================

CLAUDE_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "market_read": {"type": "string"},
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "symbol":     {"type": "string"},
                    "conviction": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason":     {"type": "string"},
                },
                "required": ["symbol", "conviction", "reason"],
                "additionalProperties": False,
            },
        },
        "skip": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["symbol", "reason"],
                "additionalProperties": False,
            },
        },
        "overall_confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "confidence_reason":  {"type": "string"},
    },
    "required": ["market_read", "picks", "skip", "overall_confidence", "confidence_reason"],
    "additionalProperties": False,
}


def claude_reason_india(candidates: list, market_ctx: dict, perf: dict) -> dict:
    """
    Send India scan candidates + market context + recent performance to Claude.
    Returns ranked picks with conviction reasoning; empty dict on failure.
    """
    if not ANTHROPIC_API_KEY:
        print("  ⚠️ ANTHROPIC_API_KEY not set — skipping Claude reasoning")
        return {}
    try:
        import anthropic
    except ImportError:
        print("  ⚠️ anthropic package not installed — pip install anthropic")
        return {}

    perf_lines = []
    if perf:
        overall = perf.get("overall", {})
        n       = overall.get("trades", 0)
        if overall.get("win_rate") is not None:
            perf_lines.append(
                f"Overall (last {perf.get('window_days', 60)}d): {n} closed signals, "
                f"{int(overall['win_rate']*100)}% closed above 0R, average {overall['avg_r']:+.2f}R"
            )
        else:
            perf_lines.append("Overall: not enough data yet")
        for grp_name, grp_data in [("setup", perf.get("by_setup", {})),
                                    ("theme", perf.get("by_theme",  {}))]:
            if grp_data:
                perf_lines.append(f"By {grp_name} (average R, win rate):")
                for s, v in sorted(grp_data.items(), key=lambda x: -(x[1].get("avg_r") or 0)):
                    perf_lines.append(f"  {s}: {v['avg_r']:+.2f}R, {int(v['win_rate']*100)}% ({v['wins']}/{v['trades']})")
        perf_lines.append(f"Last 5 closed: {perf.get('recent_streak', 'N/A')}")

    cand_lines = []
    for i, c in enumerate(candidates, 1):
        cand_lines.append(
            f"{i}. {c['Symbol']} [{c['Theme']}] | {c['Setup']} | "
            f"Score:{c['Score']} RVOL:{c['RVOL']}x RSI:{c['RSI']} "
            f"MACD:{c['MACD']} OBV:{c['OBV']} ADX:{c['ADX']} "
            f"Entry:₹{c['Entry']} Stop:₹{c['Stop']} Partial:₹{c['Target']} "
            f"Extension:{c['Extension']}"
        )

    prompt = f"""You are a professional Indian stock market swing trading analyst (NSE/BSE).
The user reviews these alerts and decides which trades to actually take, not every signal.
Your job is to prioritise them and explain why, using the performance data below.

EXIT PLAN FOR EVERY SIGNAL: sell {int(PARTIAL_FRACTION*100)}% at {PARTIAL_R}R ("Partial"), then move
the stop to entry and trail the rest {TRAIL_ATR_MULT}x ATR below the highest high, closing after
{MAX_HOLD_DAYS} days. So favour candidates likely to trend for weeks, not just pop for a day.

MARKET CONDITIONS:
- NIFTY: {market_ctx.get('regime', 'N/A')}
- India VIX: {market_ctx.get('vix_label', 'N/A')}
- Breadth: {market_ctx.get('breadth_label', 'N/A')} ({market_ctx.get('breadth', 'N/A')}% above EMA50)
- Hot themes: {market_ctx.get('hot_str', 'None')}

RECENT SIGNAL PERFORMANCE (last 60 days; screener results, not the user's P&L; unique signals;
R = profit divided by the initial risk; setups/themes with fewer than {MIN_PERF_SAMPLE} closed
signals are left out as too small to judge):
{chr(10).join(perf_lines) if perf_lines else 'No performance data yet.'}

TODAY'S CANDIDATES ({len(candidates)} stocks; scored on completed daily bars, entry at the live price):
{chr(10).join(cand_lines)}

How to answer:
- picks: your top 3-5 by conviction, each with a 1-2 sentence reason that cites actual indicator
  values and, where it applies, the performance data.
- skip: candidates you would avoid (sector weakness, poor setup history, overextension), one sentence each.
  Skip on setup/theme history only when that group is clearly worse than the overall average R. If every
  group is weak, history doesn't separate the candidates, so judge on the indicators instead.
  Skipped stocks are moved to the back of the list and shown with your reason as a caution.
- market_read: 2 sentences on the NIFTY/sector tone and what it means for swing trades today.
- overall_confidence with a one-sentence confidence_reason.
- India context: weigh sector tailwinds (e.g. defence, pharma, IT rotation).
"""
    try:
        client   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        # Structured output guarantees valid JSON in the schema. Server-side fallback re-runs
        # the request on another model if this one declines it, instead of returning nothing.
        response = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={
                "effort": CLAUDE_EFFORT,
                "format": {"type": "json_schema", "schema": CLAUDE_OUTPUT_SCHEMA},
            },
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            print("  ⚠️ Claude declined the request — continuing without Claude ranking")
            return {}
        if response.stop_reason == "max_tokens":
            print("  ⚠️ Claude hit max_tokens — continuing without Claude ranking")
            return {}
        text = next((b.text for b in response.content if b.type == "text"), "")
        return json.loads(text)
    except json.JSONDecodeError as e:
        print(f"  ⚠️ Claude JSON parse error: {e}")
        return {}
    except anthropic.APIConnectionError as e:
        print(f"  ⚠️ Claude API unreachable: {e}")
        return {}
    except anthropic.APIStatusError as e:
        print(f"  ⚠️ Claude API error {e.status_code}: {e.message}")
        return {}
    except Exception as e:
        print(f"  ⚠️ Claude call failed: {e}")
        return {}


# =========================================
# STOCK UNIVERSE — NSE stocks
# =========================================

sector_map = {

    # ---- DEFENCE PSU ----
    "HAL.NS":        "DEFENCE",
    "BEL.NS":        "DEFENCE",
    "MTAR.NS":       "DEFENCE",
    "GRSE.NS":       "DEFENCE",
    "COCHINSHIP.NS": "DEFENCE",
    "MAZDOCK.NS":    "DEFENCE",
    "PARAS.NS":      "DEFENCE",
    "DATAPATTNS.NS": "DEFENCE",
    "MIDHANI.NS":    "DEFENCE",
    "BEML.NS":       "DEFENCE",

    # ---- RAILWAYS & INFRA ----
    "IRFC.NS":       "RAILWAYS",
    "RVNL.NS":       "RAILWAYS",
    "IRCON.NS":      "RAILWAYS",
    "RAILTEL.NS":    "RAILWAYS",
    "IRCTC.NS":      "RAILWAYS",
    "TITAGARH.NS":   "RAILWAYS",
    "TEXRAIL.NS":    "RAILWAYS",
    "KNRCON.NS":     "INFRA",
    "LT.NS":         "INFRA",
    "LTTS.NS":       "INFRA",
    "SIEMENS.NS":    "INFRA",
    "ABB.NS":        "INFRA",
    "CUMMINSIND.NS": "INFRA",
    "APLAPOLLO.NS":  "INFRA",

    # ---- PSU BANKS ----
    "SBIN.NS":       "PSU BANK",
    "PNB.NS":        "PSU BANK",
    "BANKBARODA.NS": "PSU BANK",
    "CANBK.NS":      "PSU BANK",
    "UNIONBANK.NS":  "PSU BANK",
    "INDIANB.NS":    "PSU BANK",

    # ---- PRIVATE BANKS & NBFC ----
    "HDFCBANK.NS":    "BANK",
    "ICICIBANK.NS":   "BANK",
    "AXISBANK.NS":    "BANK",
    "KOTAKBANK.NS":   "BANK",
    "INDUSINDBK.NS":  "BANK",
    "FEDERALBNK.NS":  "BANK",
    "IDFCFIRSTB.NS":  "BANK",
    "BAJFINANCE.NS":  "FINTECH",
    "BAJAJFINSV.NS":  "FINTECH",
    "CHOLAFIN.NS":    "FINTECH",
    "MUTHOOTFIN.NS":  "FINTECH",

    # ---- IT & AI ----
    "TCS.NS":         "IT",
    "INFY.NS":        "IT",
    "WIPRO.NS":       "IT",
    "HCLTECH.NS":     "IT",
    "TECHM.NS":       "IT",
    "PERSISTENT.NS":  "IT",
    "COFORGE.NS":     "IT",
    "MPHASIS.NS":     "IT",
    "LTIM.NS":        "IT",
    "KPITTECH.NS":    "IT",
    "TATAELXSI.NS":   "IT",
    "CYIENT.NS":      "IT",

    # ---- RENEWABLES / GREEN ENERGY ----
    "ADANIGREEN.NS":  "RENEW",
    "TATAPOWER.NS":   "RENEW",
    "NTPC.NS":        "RENEW",
    "SJVN.NS":        "RENEW",
    "NHPC.NS":        "RENEW",
    "SUZLON.NS":      "RENEW",
    "INOXWIND.NS":    "RENEW",
    "WAAREEENER.NS":  "RENEW",
    "JSWENERGY.NS":   "RENEW",
    "TORNTPOWER.NS":  "RENEW",

    # ---- EV & AUTO ----
    "TMPV.NS":        "EV",           # Tata Motors passenger vehicles (post-demerger)
    "M&M.NS":         "EV",
    "OLECTRA.NS":     "EV",
    "TVSMOTOR.NS":    "AUTO",
    "BAJAJ-AUTO.NS":  "AUTO",
    "HEROMOTOCO.NS":  "AUTO",
    "EICHERMOT.NS":   "AUTO",
    "MOTHERSON.NS":   "AUTO",
    "AMARAJABAT.NS":  "AUTO",
    "ESCORTS.NS":     "AUTO",

    # ---- CAPITAL MARKETS ----
    "BSE.NS":         "CAP MKT",
    "CDSL.NS":        "CAP MKT",
    "ANGELONE.NS":    "CAP MKT",
    "MCX.NS":         "CAP MKT",
    "MOFSL.NS":       "CAP MKT",
    "360ONE.NS":      "CAP MKT",
    "NUVAMA.NS":      "CAP MKT",

    # ---- CONSUMPTION & RETAIL ----
    "TITAN.NS":       "CONSUMP",
    "DMART.NS":       "CONSUMP",
    "TRENT.NS":       "CONSUMP",
    "NYKAA.NS":       "CONSUMP",
    "ETERNAL.NS":     "CONSUMP",      # formerly Zomato
    "DEVYANI.NS":     "CONSUMP",
    "SAPPHIRE.NS":    "CONSUMP",

    # ---- FMCG ----
    "HINDUNILVR.NS":  "FMCG",
    "BRITANNIA.NS":   "FMCG",
    "NESTLEIND.NS":   "FMCG",
    "MARICO.NS":      "FMCG",
    "DABUR.NS":       "FMCG",
    "GODREJCP.NS":    "FMCG",

    # ---- PHARMA & HEALTHCARE ----
    "SUNPHARMA.NS":   "PHARMA",
    "DRREDDY.NS":     "PHARMA",
    "CIPLA.NS":       "PHARMA",
    "DIVISLAB.NS":    "PHARMA",
    "MANKIND.NS":     "PHARMA",
    "APOLLOHOSP.NS":  "PHARMA",
    "FORTIS.NS":      "PHARMA",
    "MAXHEALTH.NS":   "PHARMA",
    "ZYDUSLIFE.NS":   "PHARMA",
    "TORNTPHARM.NS":  "PHARMA",
    "ALKEM.NS":       "PHARMA",

    # ---- CHEMICALS & SPECIALTY ----
    "PIDILITIND.NS":  "CHEM",
    "ATUL.NS":        "CHEM",
    "NAVINFLUOR.NS":  "CHEM",
    "CLEAN.NS":       "CHEM",
    "ROSSARI.NS":     "CHEM",
    "TATACHEM.NS":    "CHEM",
    "DEEPAKNTR.NS":   "CHEM",
    "FINEORG.NS":     "CHEM",

    # ---- AGROCHEM ----
    "PIIND.NS":       "AGROCHEM",
    "COROMANDEL.NS":  "AGROCHEM",
    "RALLIS.NS":      "AGROCHEM",

    # ---- METALS & MINING ----
    "TATASTEEL.NS":   "METAL",
    "JSWSTEEL.NS":    "METAL",
    "HINDALCO.NS":    "METAL",
    "COALINDIA.NS":   "METAL",
    "NMDC.NS":        "METAL",
    "SAIL.NS":        "METAL",

    # ---- ELECTRONICS MFG (PLI) ----
    "DIXON.NS":       "ELECTRONICS",
    "AMBER.NS":       "ELECTRONICS",
    "KAYNES.NS":      "ELECTRONICS",
    "SYRMA.NS":       "ELECTRONICS",
    "PGEL.NS":        "ELECTRONICS",
    "AVALON.NS":      "ELECTRONICS",

    # ---- ELECTRICAL & CONSUMER DURABLE ----
    "HAVELLS.NS":     "ELECTRICAL",
    "POLYCAB.NS":     "ELECTRICAL",
    "VOLTAS.NS":      "ELECTRICAL",
    "CROMPTON.NS":    "ELECTRICAL",
    "BLUESTARCO.NS":  "ELECTRICAL",

    # ---- CEMENT ----
    "ULTRACEMCO.NS":  "CEMENT",
    "SHREECEM.NS":    "CEMENT",
    "AMBUJACEM.NS":   "CEMENT",
    "JKCEMENT.NS":    "CEMENT",

    # ---- INSURANCE ----
    "HDFCLIFE.NS":    "INSURANCE",
    "ICICIPRULI.NS":  "INSURANCE",
    "SBILIFE.NS":     "INSURANCE",
    "STARHEALTH.NS":  "INSURANCE",

    # ---- REAL ESTATE ----
    "DLF.NS":         "REALTY",
    "GODREJPROP.NS":  "REALTY",
    "OBEROIRLTY.NS":  "REALTY",
    "PRESTIGE.NS":    "REALTY",
    "BRIGADE.NS":     "REALTY",
    "PHOENIXLTD.NS":  "REALTY",

    # ---- LOGISTICS ----
    "CONCOR.NS":      "LOGISTICS",
    "BLUEDART.NS":    "LOGISTICS",
    "MAHLOG.NS":      "LOGISTICS",

    # ---- TELECOM & DIGITAL ----
    "BHARTIARTL.NS":  "TELECOM",
    "HFCL.NS":        "TELECOM",
    "INDUSTOWER.NS":  "TELECOM",
}

# =========================================
# DYNAMIC UNIVERSE
# =========================================

# NSE "Industry" (from the Nifty 500 constituents CSV) -> our theme labels.
# Our themes are finer-grained than NSE's industry buckets (e.g. BANK vs
# PSU BANK vs FINTECH all fall under "Financial Services"), so this is a
# best-effort mapping; stocks that don't fit an existing theme land in OTHER
# and simply skip the hot-sector/sector-strength bonuses tied to THEME_TO_ETF.
NSE_INDUSTRY_TO_THEME = {
    "Financial Services":              "BANK",
    "Information Technology":          "IT",
    "Healthcare":                      "PHARMA",
    "Fast Moving Consumer Goods":      "FMCG",
    "Automobile and Auto Components":  "AUTO",
    "Capital Goods":                   "INFRA",
    "Power":                           "RENEW",
    "Metals & Mining":                 "METAL",
    "Chemicals":                       "CHEM",
    "Construction Materials":          "CEMENT",
    "Construction":                    "INFRA",
    "Realty":                          "REALTY",
    "Oil Gas & Consumable Fuels":      "OTHER",
    "Telecommunication":               "TELECOM",
    "Consumer Durables":               "ELECTRICAL",
    "Consumer Services":               "CONSUMP",
    "Services":                        "LOGISTICS",
    "Textiles":                        "OTHER",
    "Media Entertainment & Publication": "OTHER",
    "Diversified":                     "OTHER",
}

NSE_NIFTY500_URL   = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
# Broader (unfiltered, all-series) NSE equity list — used as a fallback if the
# curated Nifty 500 CSV fetch/parse fails. No industry column, so everything
# added this way lands in theme "OTHER" (still scanned, just no sector bonus).
NSE_EQUITY_FALLBACK_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"

def _nse_get(url):
    """
    GET an NSE archives CSV with a real browser User-Agent and a primed
    session (NSE's WAF frequently 403s bare requests/pandas default UA with
    no cookies — hitting the homepage first to pick up session cookies is
    the standard workaround).
    """
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0.0.0 Safari/537.36"),
        "Accept": "text/csv,application/csv,*/*",
    }
    session = requests.Session()
    session.headers.update(headers)
    session.get("https://www.nseindia.com", timeout=10)  # prime cookies
    resp = session.get(url, timeout=15)
    resp.raise_for_status()
    return resp.text

def get_dynamic_universe(base_sector_map):
    """
    Fetch the Nifty 500 constituent list from NSE and return an extended
    sector_map that combines the curated base_sector_map with it.

    Tries the NSE Nifty 500 CSV first (has an Industry column we can map to
    our themes), then falls back to NSE's full equity list CSV (no sector
    data — added stocks land in "OTHER") if that fails for any reason. Any
    failure here should never crash the scan — worst case we fall back to
    the curated list — but we print loudly so a silent ~180-only universe
    doesn't go unnoticed.
    """
    print("\nFetching Nifty 500 universe...")
    extended = dict(base_sector_map)   # start with curated list
    before   = len(extended)

    # ---- Attempt 1: NSE Nifty 500 constituents CSV ----
    try:
        text = _nse_get(NSE_NIFTY500_URL)
        df = pd.read_csv(StringIO(text))
        df.columns = [c.strip() for c in df.columns]
        added = 0
        for _, row in df.iterrows():
            sym = str(row.get("Symbol", "")).strip()
            if not sym or sym.lower() == "nan":
                continue
            sym_ns = f"{sym}.NS"
            if sym_ns in extended:
                continue
            industry = str(row.get("Industry", "")).strip()
            theme = NSE_INDUSTRY_TO_THEME.get(industry, "OTHER")
            extended[sym_ns] = theme
            added += 1
        print(f"  NSE Nifty500 OK — Curated: {before} | Added: {added} | Total: {len(extended)}")
        return extended
    except Exception as e:
        print(f"  ⚠️ NSE Nifty500 fetch/parse failed ({type(e).__name__}: {e}) — trying fallback source...")

    # ---- Attempt 2: NSE full equity list CSV (EQ series only, no sector data) ----
    try:
        text = _nse_get(NSE_EQUITY_FALLBACK_URL)
        df = pd.read_csv(StringIO(text))
        df.columns = [c.strip() for c in df.columns]
        added = 0
        for _, row in df.iterrows():
            sym    = str(row.get("SYMBOL", "")).strip()
            series = str(row.get(" SERIES", row.get("SERIES", ""))).strip()
            if not sym or sym.lower() == "nan" or series != "EQ":
                continue
            sym_ns = f"{sym}.NS"
            if sym_ns in extended:
                continue
            extended[sym_ns] = "OTHER"
            added += 1
        print(f"  NSE full equity list OK — Curated: {before} | Added: {added} | Total: {len(extended)}")
        return extended
    except Exception as e:
        print(f"  ⚠️ NSE fallback list also failed ({type(e).__name__}: {e}) — using curated list only ({before} stocks)")

    return extended

CURATED_SECTOR_MAP = dict(sector_map)   # pristine snapshot — see run_agent()
stocks = list(sector_map.keys())

# =========================================
# MAIN
# =========================================

def run_agent():
    global sector_map, stocks

    print(f"\n{'='*55}")
    now_ist = datetime.now(IST)
    print(f"🇮🇳 India Pro Scan — {now_ist.strftime('%d %b %Y %H:%M:%S')} IST")
    print(f"{'='*55}")

    # ---- Step -1: Build universe (curated + optional Nifty 500 expansion) ----
    # check_stock() and the fundamental/sector filters below read the module-level
    # sector_map global directly, so we rebuild it here (and `stocks` alongside it)
    # rather than threading a local dict through every function signature.
    # Always expand from the pristine CURATED_SECTOR_MAP (not the current
    # sector_map) since this loops every 30min in one process — expanding
    # from an already-expanded map would just re-fetch NSE for no new data.
    if EXPAND_UNIVERSE:
        sector_map = get_dynamic_universe(CURATED_SECTOR_MAP)
    stocks = list(sector_map.keys())

    # ---- Step 0: Check open trade outcomes ----
    print("\nChecking open trade outcomes...")
    ensure_log_schema()
    exit_events = update_trade_outcomes()
    print_trade_stats()
    # Partial hits, stop moves and exits since the last run, so the alerts can be managed
    # with the scale-out/trailing plan. Only changes are listed, so nothing repeats.
    if exit_events:
        send_telegram(
            f"📒 Signal updates — {now_ist.strftime('%d %b %H:%M')} IST\n"
            + "\n".join(exit_events)
        )

    # ---- Step 1: Market regime ----
    regime, regime_label, regime_multiplier = get_market_regime()

    # Bear mode: don't exit — scan at very high threshold with tiny position size.
    # The sector strength check inside the scan loop already ensures only sectors
    # with their ETF above EMA200 (e.g. PHARMABEES) get through — so this
    # naturally filters to defensive/outperforming sectors even in a bear market.
    if regime == 'bear':
        send_telegram(
            f"⚠️ NIFTY below EMA200 — bear market scan\n"
            f"Scanning only sector leaders (ETF above EMA200)\n"
            f"Position size: ¼ normal | High conviction bar only\n"
            f"{now_ist.strftime('%d %b %Y %H:%M')} IST"
        )

    # Caution mode: +3 threshold. Bear mode: +5 threshold (very high bar).
    threshold_bump  = 5 if regime == 'bear' else (3 if regime == 'caution' else 0)
    active_threshold = SCORE_THRESHOLD + threshold_bump
    if threshold_bump:
        print(f"⚠️ {regime.capitalize()} mode — threshold raised to {active_threshold}, size ×{regime_multiplier}")

    vix = get_india_vix()
    if vix > VIX_EXTREME:
        send_telegram(
            f"⚠️ India VIX={vix:.1f} — extreme fear\n"
            f"Swing setups fail at high rates when VIX >{VIX_EXTREME}.\n"
            f"Skipping scan — stay in cash.\n"
            f"{now_ist.strftime('%d %b %Y %H:%M')} IST"
        )
        return

    # Combine regime + VIX multipliers for final position size
    effective_risk = RISK_PER_TRADE * regime_multiplier * (0.5 if vix > VIX_ELEVATED else 1.0)
    vix_label      = f"Elevated ({vix:.1f}) — half size" if vix > VIX_ELEVATED else f"Normal ({vix:.1f})"

    print("\nChecking market breadth...")
    breadth = get_market_breadth()
    # In bear mode, low breadth is expected — use a much lower bar (15%) so we
    # still catch sector-specific rallies (pharma, IT, FMCG) even when the broad
    # market is weak. In bull/caution mode keep the standard 40% bar.
    breadth_floor = 15 if regime == 'bear' else 40
    if breadth < breadth_floor:
        send_telegram(
            f"⚠️ Market breadth WEAK ({breadth}%)\n"
            f"Only {breadth}% of Nifty 500 stocks above EMA50.\n"
            f"Skipping — too risky.\n"
            f"{now_ist.strftime('%d %b %Y %H:%M')} IST"
        )
        return

    breadth_label = "Strong" if breadth >= 60 else "Mixed" if breadth >= 40 else "Weak"

    print("\nChecking sector rotation...")
    hot_sectors = get_sector_rotation()

    # ---- Step 2: Portfolio snapshot ----
    positions             = get_portfolio_positions()
    total_heat, theme_pct, heat_summary = get_portfolio_heat(positions)
    print(f"\n{heat_summary}")

    if total_heat >= MAX_PORTFOLIO_HEAT:
        send_telegram(
            f"🔴 Portfolio fully deployed ({total_heat:.0%}) — no new entries\n"
            f"{now_ist.strftime('%d %b %Y %H:%M')} IST"
        )
        return

    # ---- Step 3: Nifty reference ----
    nifty_df = yf.download("^NSEI", period="1y", interval="1d", progress=False)
    if nifty_df is None or nifty_df.empty:
        print("⚠️ Failed to download NIFTY data")
        return
    nifty_df = nifty_df.dropna()
    nifty_df.columns = nifty_df.columns.get_level_values(0)
    nifty_df, _ = completed_bars(nifty_df)   # same bars as the stocks, for relative strength

    # ---- Step 4: Scan ----
    picks          = []
    sector_counts  = {}
    skipped_fund   = 0
    skipped_sec    = 0
    skipped_earn   = 0
    skipped_port   = 0
    skipped_corr   = 0
    open_signals   = get_open_signal_symbols()
    skipped_open   = 0
    open_by_theme  = get_open_risk_by_theme()
    full_themes    = sorted(g for g, n in open_by_theme.items() if n >= MAX_OPEN_PER_THEME)
    skipped_full   = 0

    print(f"\nScanning {len(stocks)} stocks ({len(open_signals)} with an open signal are left out)...")
    if full_themes:
        print(f"Themes at {MAX_OPEN_PER_THEME}+ open signals with risk, left out: {', '.join(full_themes)}")

    for symbol in stocks:
        if symbol.replace(".NS", "") in open_signals:
            skipped_open += 1
            continue
        theme = sector_map.get(symbol, "OTHER")
        if open_by_theme.get(theme_group(theme), 0) >= MAX_OPEN_PER_THEME:
            skipped_full += 1
            continue
        time.sleep(0.8)

        if not passes_fundamental_filter(symbol, theme):
            skipped_fund += 1
            continue

        if not sector_is_strong(theme):
            print(f"  {symbol}: sector {theme} weak — skip")
            skipped_sec += 1
            continue

        if is_near_earnings(symbol, theme):
            skipped_earn += 1
            continue

        result = check_stock(symbol, nifty_df, hot_sectors, threshold=active_threshold, risk_pct=effective_risk)

        if result:
            blocked, block_reason = pick_blocked_by_portfolio(result, positions, theme_pct)
            if blocked:
                print(f"  {symbol}: portfolio block — {block_reason}")
                skipped_port += 1
                continue

            th = result['Theme']
            if sector_counts.get(th, 0) >= MAX_PER_SECTOR:
                print(f"  {symbol}: theme {th} full ({MAX_PER_SECTOR}) — skip")
                skipped_corr += 1
                continue
            g = theme_group(th)
            if open_by_theme.get(g, 0) >= MAX_OPEN_PER_THEME:
                print(f"  {symbol}: theme {g} has {MAX_OPEN_PER_THEME} open signals with risk — skip")
                skipped_full += 1
                continue
            sector_counts[th] = sector_counts.get(th, 0) + 1
            open_by_theme[g]  = open_by_theme.get(g, 0) + 1   # this scan's picks count too

            print(
                f"  ✅ {result['Symbol']:15} [{result['Theme']:10}]"
                f" score:{result['Score']:3}"
                f" setup:{result['Setup']:20}"
                f" ADX:{result['ADX']}"
            )
            picks.append(result)

    print(f"\n{'='*55}")
    print(f"Scanned:{len(stocks)} Fund❌:{skipped_fund} Sector❌:{skipped_sec} "
          f"Earn❌:{skipped_earn} Port❌:{skipped_port} Corr❌:{skipped_corr} "
          f"Open:{skipped_open} ThemeFull:{skipped_full} ✅:{len(picks)}")
    print(f"{'='*55}")

    full_note = (f"\nThemes full ({MAX_OPEN_PER_THEME} open with risk): {', '.join(full_themes)}"
                 if full_themes else "")

    if not picks:
        send_telegram(
            f"🔍 India Scan — {now_ist.strftime('%d %b %Y %H:%M')} IST\n"
            f"NIFTY: {regime_label} | Breadth: {breadth_label} ({breadth}%)\n"
            f"No setups cleared the score bar ({active_threshold}+) — wait for next scan."
            f"{full_note}"
        )
        return

    # ---- Step 5: Separate quality picks from momentum-only alerts ----
    regular_picks = sorted(
        [p for p in picks if not p.get('MomentumAlert')],
        key=lambda x: (x['Score'], x['Reward₹']), reverse=True
    )
    momentum_only = sorted(
        [p for p in picks if p.get('MomentumAlert')],
        key=lambda x: x['RVOL'], reverse=True
    )
    candidates = regular_picks[:10]

    hot_str = ", ".join(sorted(hot_sectors)) if hot_sectors else "None"
    pos_str = f"{len(positions)} open" if positions else "None"

    # ---- Step 5b: Recent signal performance for Claude ----
    print("\nReading recent signal performance...")
    perf = get_recent_performance(60)
    if perf and perf.get("overall", {}).get("trades", 0) > 0:
        ov = perf["overall"]
        wr = ov.get("win_rate")
        print(f"  Last 60d: {int(wr*100) if wr else 0}% win rate over {ov['trades']} closed signals")

    # ---- Step 5c: Claude reasoning ----
    market_ctx = {
        "regime":        regime_label,
        "vix_label":     vix_label,
        "breadth_label": breadth_label,
        "breadth":       breadth,
        "hot_str":       hot_str,
    }
    claude_output = {}
    if candidates:
        print(f"\nAsking Claude to reason over {len(candidates)} candidates...")
        claude_output = claude_reason_india(candidates, market_ctx, perf)
        if claude_output:
            print(f"  🧠 Market read: {claude_output.get('market_read','')[:80]}...")
            print(f"  🧠 Picks : {[p['symbol'] for p in claude_output.get('picks',[])]}")
            print(f"  🧠 Skip  : {[s['symbol'] for s in claude_output.get('skip',[])]}")

    # ---- Step 5d: Re-rank by Claude conviction ----
    # Claude's skips used to be deleted outright, which cut alerts to 2-3 on days when
    # it leaned on thin win-rate samples. Now skipped stocks only move to the back of
    # the queue and carry Claude's reason as a caution, so open slots still get filled.
    claude_picks_map = {}
    skip_map         = {}
    if claude_output and claude_output.get("picks"):
        claude_order     = [p["symbol"] for p in claude_output["picks"]]
        claude_picks_map = {p["symbol"]: p for p in claude_output["picks"]}
        skip_map         = {s["symbol"]: s["reason"] for s in claude_output.get("skip", [])}
        ordered   = [c for sym in claude_order for c in candidates if c['Symbol'] == sym]
        rest      = [c for c in candidates if c['Symbol'] not in set(claude_order)]
        rest.sort(key=lambda c: c['Symbol'] in skip_map)   # stable: unflagged first, score order kept
        top_picks = (ordered + rest)[:TOP_PICKS]
    else:
        top_picks = candidates[:TOP_PICKS]

    # ---- Step 5e: News + 15-min on final picks ----
    sentiment_map = {}
    confirmed_map = {}
    all_checked   = top_picks + momentum_only[:3]
    print(f"\nRunning post-scan checks on {len(all_checked)} picks...")
    for pick in all_checked:
        sym    = pick['Symbol']
        sym_ns = f"{sym}.NS"
        if NEWS_SENTIMENT:
            ns, nl, nh = get_news_sentiment(sym_ns)
            sentiment_map[sym] = (ns, nl, nh)
            print(f"  📰 {sym} news: {nl} (score {ns:+d})")
            time.sleep(0.3)
        if CHECK_15MIN and not pick.get('MomentumAlert'):
            ok, reason = passes_15min_check(sym_ns, pick['SignalClose'])
            confirmed_map[sym] = (ok, reason)
            print(f"  {'✅' if ok else '❌'} {sym} 15m: {reason}")
            time.sleep(0.5)

    # ---- Step 6: Log picks ----
    log_picks(top_picks, confirmed_map, sentiment_map)

    # ---- Step 7: Telegram alerts ----
    market_read = claude_output.get("market_read", "") if claude_output else ""
    conf_label  = (
        f"{claude_output.get('overall_confidence','').upper()} — {claude_output.get('confidence_reason','')}"
        if claude_output else "N/A (Claude disabled)"
    )
    bear_warn      = "\n⚠️ BEAR MARKET SCAN — sector leaders only, ¼ size" if regime == 'bear' else ""
    claude_summary = f"\n🧠 {market_read}\n🎯 Confidence: {conf_label}" if market_read else ""

    send_telegram(
        f"📊 INDIA PRO SCAN — {now_ist.strftime('%d %b %Y %H:%M')} IST\n"
        f"{'='*34}\n"
        f"NIFTY  : {regime_label}\n"
        f"VIX    : {vix_label}\n"
        f"Breadth: {breadth_label} ({breadth}%)\n"
        f"Hot    : {hot_str}\n"
        f"Portfolio: {pos_str} | Heat: {total_heat:.0%}\n"
        f"Open signals: {len(open_signals)} (not re-sent){full_note}\n"
        f"Quality: {len(regular_picks)} new setups | Momentum: {len(momentum_only)} alerts"
        f"{bear_warn}"
        f"{claude_summary}"
    )

    # --- Quality picks (Claude-ranked) ---
    for pick in top_picks:
        sym = pick['Symbol']

        ns, nl, headlines = sentiment_map.get(sym, (0, "N/A", []))
        news_emoji = "📰✅" if ns >= 2 else "📰⚠️" if ns <= -2 else "📰"
        news_block = f"{news_emoji} News   : {nl}"
        if headlines:
            news_block += f"\n  → {headlines[0][:60]}"

        ok15, reason15 = confirmed_map.get(sym, (True, "Not checked"))
        conf_block = f"{'✅' if ok15 else '⚠️'} 15m    : {reason15}"

        c_pick = claude_picks_map.get(sym, {})
        if c_pick:
            icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(c_pick.get("conviction",""), "⚪")
            claude_block = f"\n🧠 {icon} {c_pick.get('conviction','').upper()}: {c_pick.get('reason','')}"
        else:
            claude_block = ""

        # The quantity above already includes the regime/VIX size cut — say so, so it
        # isn't reduced a second time by hand
        size_mult      = effective_risk / RISK_PER_TRADE
        bear_size_warn = (f"\nℹ️ Size already cut to ×{size_mult:g} ({regime} market"
                          f"{', high VIX' if vix > VIX_ELEVATED else ''}) — buy the quantity shown"
                          if size_mult < 1 else "")
        news_warn = "\n⚠️ NEGATIVE NEWS — review before entering" if ns <= -2 else ""
        ext_warn  = f"\n{pick['Extension']}" if pick['Extension'].startswith("⚠️") else ""   # already has its ⚠️
        caution   = f"\n⚠️ Claude caution: {skip_map[sym]}" if sym in skip_map else ""

        msg = (
            f"{'='*34}\n"
            f"🚀 {sym}  [{pick['Theme']}]\n"
            f"Setup   : {pick['Setup']}\n"
            f"Score   : {pick['Score']}"
            f"{claude_block}\n"
            f"RVOL    : {pick['RVOL']}x | RSI: {pick['RSI']} | Move: {pick['Move3d']}\n"
            f"Candle  : {pick['Candle']}\n"
            f"MACD    : {pick['MACD']}\n"
            f"OBV     : {pick['OBV']}\n"
            f"ADX     : {pick['ADX']}\n"
            f"Squeeze : {pick['Squeeze']}\n"
            f"Extension: {pick['Extension']}\n"
            f"{news_block}\n"
            f"{conf_block}\n"
            f"Entry   : ₹{pick['Entry']} (signal close ₹{pick['SignalClose']})\n"
            f"Stop    : ₹{pick['Stop']} (-{pick['StopPct']}%)\n"
            f"Partial : ₹{pick['Target']} (+{pick['TargetPct']}%, {PARTIAL_R}R) — "
            f"sell {int(PARTIAL_FRACTION*100)}%, stop → entry\n"
            f"Trail   : rest at highest high − {TRAIL_ATR_MULT}×ATR "
            f"(ATR ₹{pick['ATR']}) | exit by day {MAX_HOLD_DAYS}\n"
            f"👉 BUY  : {pick['Qty']} shares ≈ ₹{int(pick['Invested']):,} ({pick['AcctPct']}% of capital)\n"
            f"Max loss: ₹{int(pick['Risk₹']):,} if the stop is hit"
            f"{bear_size_warn}"
            f"{caution}"
            f"{news_warn}"
            f"{ext_warn}\n"
            f"{'='*34}"
        )
        send_telegram(msg)
        time.sleep(0.5)

    # --- Claude-flagged candidates that didn't make the cut ---
    sent      = {p['Symbol'] for p in top_picks}
    left_out  = [(sym, why) for sym, why in skip_map.items() if sym not in sent]
    if left_out:
        skip_lines = "\n".join(f"  • {sym}: {why}" for sym, why in left_out)
        send_telegram(f"⚠️ Claude flagged — not sent (lower priority):\n{skip_lines}")
        time.sleep(0.3)

    # --- Momentum-only alerts ---
    for pick in momentum_only[:3]:
        sym = pick['Symbol']
        ns, nl, headlines = sentiment_map.get(sym, (0, "N/A", []))
        news_emoji = "📰✅" if ns >= 2 else "📰⚠️" if ns <= -2 else "📰"
        news_block = f"{news_emoji} News: {nl}"
        if headlines:
            news_block += f"\n  → {headlines[0][:60]}"
        news_warn = "\n⚠️ NEGATIVE NEWS — review before entering" if ns <= -2 else ""

        msg = (
            f"{'='*34}\n"
            f"⚡ MOMENTUM ALERT — {sym}  [{pick['Theme']}]\n"
            f"⚠️ Below quality threshold — HIGHER RISK / SMALLER SIZE\n"
            f"{'='*34}\n"
            f"Setup    : {pick['Setup']}\n"
            f"Score    : {pick['Score']} (quality bar: {active_threshold})\n"
            f"RVOL     : {pick['RVOL']}x | RSI: {pick['RSI']} | Move: {pick['Move3d']}\n"
            f"Extension: {pick['Extension']}\n"
            f"{news_block}\n"
            f"Entry   : ₹{pick['Entry']}\n"
            f"Stop    : ₹{pick['Stop']} (-{pick['StopPct']}%)\n"
            f"Partial : ₹{pick['Target']} (+{pick['TargetPct']}%, {PARTIAL_R}R), then trail\n"
            f"Qty     : {pick['Qty']} shares (consider ½)\n"
            f"Risk    : ₹{int(pick['Risk₹']):,}"
            f"{news_warn}\n"
            f"{'='*34}"
        )
        send_telegram(msg)
        time.sleep(0.5)

# =========================================
# RUN
# =========================================

def is_market_hours():
    now_utc  = datetime.utcnow()
    if now_utc.weekday() > 4:
        return False
    # NSE: 9:15 AM to 3:30 PM IST = 3:45 to 10:00 UTC
    # Start 1hr early, end 30min after close
    time_val = now_utc.hour * 60 + now_utc.minute
    return (2 * 60 + 45) <= time_val <= (10 * 60 + 30)

if __name__ == "__main__":
    print("🚀 India Professional Swing Trading Agent")
    print(f"Started at {datetime.utcnow().strftime('%H:%M UTC')}")

    if is_market_hours():
        run_agent()
    else:
        print("Outside market hours — skipping this run.")

    print("✅ Done.")
