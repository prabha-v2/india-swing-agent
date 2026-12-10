"""
exits.py: exit rules shared by the live agent (outcome tracking) and the backtest.

Two rules:

  "3R"           the original rule: full position, fixed target at 3R, initial stop.
                 Kept so signals logged under it are still closed under it.

  "scale_trail"  the current rule:
                   1. sell PARTIAL_FRACTION of the position at entry + PARTIAL_R x risk
                   2. from the next bar, move the stop to breakeven (entry)
                   3. trail the rest with a chandelier stop:
                      highest high since entry - TRAIL_ATR_MULT x ATR(14)
                   4. close whatever is left at the close once MAX_HOLD_DAYS pass

Both walk daily bars conservatively: a gap through the stop fills at the open, and when
the stop and a profit level fall inside the same bar, the stop is assumed hit first.
Results are reported in R (profit / initial risk), so trades of different size compare.
"""

import pandas as pd

RR_RATIO         = 3.0    # "3R" rule target
PARTIAL_R        = 1.5    # "scale_trail": take the partial at this many R
PARTIAL_FRACTION = 0.5    # share of the position sold at the partial
TRAIL_ATR_MULT   = 2.5    # chandelier distance below the highest high
MAX_HOLD_DAYS    = 30     # calendar days before an open signal is closed at the close

EXIT_RULE = "scale_trail"


def add_atr(df, window=14):
    """ATR as the 14-bar mean of true range, the same definition the scanner uses."""
    prev_close = df['Close'].shift(1)
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - prev_close).abs(),
        (df['Low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df = df.copy()
    df['ATR'] = tr.rolling(window).mean()
    return df


def _result(status, entry, risk, *, exit_price=None, exit_date=None,
            partial_price=None, partial_date=None, partial_fraction=0.0,
            stop=None, last_close=None):
    """Blend the partial and the remainder into one R figure and one average exit price."""
    if exit_price is not None:
        if partial_date is not None:
            avg_exit = partial_fraction * partial_price + (1 - partial_fraction) * exit_price
        else:
            avg_exit = exit_price
        r_multiple = (avg_exit - entry) / risk
    else:
        avg_exit, r_multiple = None, None
    return {
        "status":        status,          # OPEN | STOPPED | TRAILED | TARGET HIT | EXPIRED
        "exit_price":    avg_exit,        # average over the whole position
        "exit_date":     exit_date,
        "r_multiple":    r_multiple,
        "partial_price": partial_price,
        "partial_date":  partial_date,
        "stop":          stop,            # stop in force for the next bar (OPEN signals)
        "last_close":    last_close,
    }


def simulate_exit(bars, entry, stop, *, rule=EXIT_RULE, start_date=None, today=None,
                  max_hold_days=MAX_HOLD_DAYS, max_bars=None,
                  partial_r=PARTIAL_R, partial_fraction=PARTIAL_FRACTION,
                  trail_atr_mult=TRAIL_ATR_MULT, rr_ratio=RR_RATIO):
    """
    Walk `bars` (bars after entry, oldest first, with an 'ATR' column for "scale_trail")
    and return the exit, or the open state if no exit has happened yet.

    Time stop: `max_hold_days` calendar days from `start_date` (live tracking, `today`
    is the run date) or `max_bars` bars (backtest). Whichever is given applies.
    """
    risk = entry - stop
    if risk <= 0 or bars is None:
        return None
    start_date = pd.Timestamp(start_date) if start_date is not None else None
    today      = pd.Timestamp(today) if today is not None else None

    cur_stop     = stop
    target       = entry + rr_ratio * risk
    partial_lvl  = entry + partial_r * risk
    partial_px   = None
    partial_dt   = None
    highest_high = entry
    last_close   = None
    last_ts      = None
    n            = 0

    for ts, bar in bars.iterrows():
        n += 1
        o, hi, lo, cl = (float(bar['Open']), float(bar['High']),
                         float(bar['Low']), float(bar['Close']))
        last_close, last_ts = cl, ts

        # 1. Stop first (conservative). A gap below the stop fills at the open.
        if lo <= cur_stop:
            fill = min(o, cur_stop)
            status = "STOPPED" if partial_dt is None else "TRAILED"
            return _result(status, entry, risk, exit_price=fill, exit_date=ts,
                           partial_price=partial_px, partial_date=partial_dt,
                           partial_fraction=partial_fraction, last_close=cl)

        if rule == "3R":
            if hi >= target:
                return _result("TARGET HIT", entry, risk, exit_price=max(o, target),
                               exit_date=ts, last_close=cl)
        else:
            # 2. Partial profit, then breakeven from the next bar.
            if partial_dt is None and hi >= partial_lvl:
                partial_px = max(o, partial_lvl)
                partial_dt = ts
                cur_stop   = max(cur_stop, entry)

            # 3. Chandelier trail on the remainder, effective from the next bar.
            highest_high = max(highest_high, hi)
            atr = bar.get('ATR')
            if partial_dt is not None and atr is not None and not pd.isna(atr):
                cur_stop = max(cur_stop, highest_high - trail_atr_mult * float(atr))

        # 4. Time stop: close what is left at this bar's close.
        expired = False
        if max_bars is not None and n >= max_bars:
            expired = True
        if start_date is not None and max_hold_days is not None:
            if (pd.Timestamp(ts).normalize() - start_date.normalize()).days >= max_hold_days:
                expired = True
        if expired:
            return _result("EXPIRED", entry, risk, exit_price=cl, exit_date=ts,
                           partial_price=partial_px, partial_date=partial_dt,
                           partial_fraction=partial_fraction, last_close=cl)

    # Live tracking: the hold period can run out on a day with no new bar yet.
    if (today is not None and start_date is not None and last_ts is not None
            and (today.normalize() - start_date.normalize()).days >= max_hold_days):
        return _result("EXPIRED", entry, risk, exit_price=last_close, exit_date=last_ts,
                       partial_price=partial_px, partial_date=partial_dt,
                       partial_fraction=partial_fraction, last_close=last_close)

    return _result("OPEN", entry, risk, partial_price=partial_px, partial_date=partial_dt,
                   partial_fraction=partial_fraction, stop=cur_stop, last_close=last_close)
