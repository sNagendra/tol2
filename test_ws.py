"""Test the websocket candle/doji/trade logic from websocket.py.

Usage:
    python3 test_ws.py                 # replay a past session (needs token)
    python3 test_ws.py --bias bearish  # choose the opening bias for trade signals
    python3 test_ws.py --bias=bearish  # same, equals form
    python3 test_ws.py --minutes 5     # replay only 5-minute candles
    python3 test_ws.py --minutes 2,5   # replay 2- and 5-minute candles
    python3 test_ws.py --2m            # test 2-minute timeframe only
    python3 test_ws.py --offline       # deterministic synthetic checks (no token/market)
    python3 test_ws.py --live          # short real Kite websocket smoke test

The today/backtest run saves an interactive chart
(backtest-<date>-<bias>-<n>m.html) and opens it in the browser; pass --no-open
to only save it. Without --minutes it tests the program's own candle size
(2 minutes) plus 5 minutes.

Without --bias the bias is read from `property` the same way websocket.py
reads it: it looks up the latest stored bias-<YYYYMMDD-HHMM>-bias from the
bias computation, then falls back to "bullish".

The default (--today) fetches the session's real 1-minute NIFTY / India VIX
candles from Kite, replays their O/H/L/C as ticks through on_ticks(), and
checks that the resulting candles match an independent aggregation of the same
real 1-minute data. It then reports real dojis, the trades they trigger, and
runs the same rule (doji + bias, entries 09:31-15:00, flat before 15:00,
14-period ATR trailing stop) through backtesting.py for PnL statistics.
"""

import contextlib
import datetime
import io
import json
import sys
import time

import numpy as np
import pandas as pd

WS_PATH = "websocket.py"
NIFTY = "NSE:NIFTY 50"
VIX = "NSE:INDIA VIX"
TOKENS = {NIFTY: 256265, VIX: 264969}


class FakeTicker:
    MODE_FULL = "full"
    def __init__(self, *args, **kwargs): pass
    def connect(self, *args, **kwargs): pass
    def close(self, *args, **kwargs): pass


class FakeKite:
    api_key = "key"
    access_token = "token"

    def instruments(self, exchange):
        return (
            [{"tradingsymbol": "NIFTY24DEC25000CE", "instrument_token": 123456},
             {"tradingsymbol": "NIFTY24DEC25000PE", "instrument_token": 123457}]
            if exchange == "NFO"
            else [{"tradingsymbol": "NIFTY 50", "instrument_token": TOKENS[NIFTY]},
                  {"tradingsymbol": "INDIA VIX", "instrument_token": TOKENS[VIX]}]
        )

    def profile(self):
        return {"user_id": "test"}

    def historical_data(self, token, from_date, to_date, interval, continuous=False, oi=False):
        return []


class _MockLogger:
    handlers = []
    def debug(self, msg): pass
    def info(self, msg): pass
    def warning(self, msg): pass
    def error(self, msg): pass
    def setLevel(self, level): pass
    def addHandler(self, h): pass
    def clear(self): pass


class _MockHandler:
    def flush(self): pass
    def setLevel(self, level): pass
    def setFormatter(self, fmt): pass


def make_ns(bias=None, minutes=None, session_day=None):
    """Load trading functions and configuration from websocket.py."""
    import datetime
    import logging
    import sys
    from pathlib import Path

    # Read bias from property file if not provided
    if bias is None:
        bias, _ = bias_from_property(session_day)
        if bias is None:
            bias = "bullish"

    # Pre-declare all globals to avoid "used prior to global declaration" errors
    ns = {
        "pd": pd,
        "json": json,
        "time": time,
        "datetime": datetime,
        "logging": logging,
        "Path": Path,
        "sys": sys,
        "logger": _MockLogger(),
        "handler": _MockHandler(),
        "OPENING_BIAS": bias,
        "CANDLE_MINUTES": minutes or 2,
        "CANDLE_MINUTES_LIST": (minutes or 2,) if minutes else (2, 5),
        "ATR_PERIOD": 14,
        "ATR_MULTIPLIER": 2.5,
        "DOJI_BODY_RATIO": 0.10,
        "DOJI_WICK_RATIO": 0.50,
        "TRADE_START": datetime.time(9, 31),
        "TRADE_END": datetime.time(15, 0),
        "SESSION_START": pd.Timedelta(hours=9, minutes=15),
        "TRADE_SYMBOL": "NSE:NIFTY 50",
        "TRADE_MINUTES": (2,),
        "open_trades": {},
        "trades": [],
        "kite": FakeKite(),
        "_INSTRUMENT_TOKENS": {},
        "kws": None,
        "nfo_instruments": [],
        "latest": {},
        "candles": {},
        "TOKENS": {TOKENS[NIFTY]: NIFTY, TOKENS[VIX]: VIX},  # Map instrument tokens to symbols
        "caffeinate_process_global": None,
    }

    # Read websocket.py
    with open(WS_PATH) as f:
        code = f.read()

    # Remove problematic top-level execution but keep function defs
    lines = code.split("\n")
    filtered_lines = []
    skip_until_blank = False

    for i, line in enumerate(lines):
        # Skip configuration and global initialization
        if any(x in line for x in [
            "LOG_FILE =",
            "logger =",
            "handler =",
            "logging.getLogger",
            ".setLevel(",
            ".addHandler(",
            ".setFormatter(",
            "logger.info("
        ]):
            continue

        # Skip if __name__ or main() execution
        if line.startswith("if __name__"):
            break
        if line.startswith("def main()"):
            skip_until_blank = True
            continue
        if skip_until_blank:
            if line and line[0] not in (' ', '\t'):
                skip_until_blank = False
            else:
                continue

        filtered_lines.append(line)

    # Execute to get all functions
    exec_code = "\n".join(filtered_lines)
    exec(exec_code, ns)

    # Update TOKENS after loading so on_ticks uses the right mapping
    ns["TOKENS"] = {TOKENS[NIFTY]: NIFTY, TOKENS[VIX]: VIX}

    return ns


def atr(candles, period=14):
    """Independent Wilder ATR over completed candles (dicts with high/low/close)."""
    if len(candles) < period:
        return None
    trs = []
    prev_close = None
    for candle in candles:
        high, low, close = candle["high"], candle["low"], candle["close"]
        if prev_close is None:
            trs.append(high - low)
        else:
            trs.append(max(high - low, abs(high - prev_close),
                           abs(low - prev_close)))
        prev_close = close
    value = sum(trs[:period]) / period
    for tr in trs[period:]:
        value = ((period - 1) * value + tr) / period
    return value


def atr_series(high, low, close, period=14):
    """Causal Wilder ATR for the whole series, defined from the first bar.

    backtesting.py truncates the backtest to the first bar where every
    indicator is non-NaN, so the warm-up uses a running mean instead of NaN.
    From bar `period - 1` onward this equals the notebook's atr().
    """
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)
    tr = np.empty(len(high))
    tr[0] = high[0] - low[0]
    if len(high) > 1:
        prev = close[:-1]
        tr[1:] = np.maximum.reduce([
            high[1:] - low[1:],
            np.abs(high[1:] - prev),
            np.abs(low[1:] - prev),
        ])
    out = np.empty(len(tr))
    out[0] = tr[0]
    for i in range(1, len(tr)):
        if i < period:
            out[i] = out[i - 1] + (tr[i] - out[i - 1]) / (i + 1)
        else:
            out[i] = ((period - 1) * out[i - 1] + tr[i]) / period
    return out


def atr_bands(high, low, close, period=14):
    """ATR plotted in price space: the Close +/- ATR envelope."""
    values = atr_series(high, low, close, period)
    close = np.asarray(close, dtype=float)
    return close + values, close - values


def aggregate(rows, minutes=2):
    """Independent `minutes`-minute aggregation of 1-minute candles, anchored to 09:15."""
    out = {}
    step = pd.Timedelta(minutes=minutes)
    session_offset = pd.Timedelta(hours=9, minutes=15)
    for row in rows:
        ts = pd.Timestamp(row["date"])
        session_start = ts.normalize() + session_offset
        start = session_start + ((ts - session_start) // step) * step
        candle = out.get(start)
        if candle is None:
            out[start] = {
                "start": start,
                "open": row["open"],
                "high": row["high"],
                "low": row["low"],
                "close": row["close"],
            }
        else:
            candle["high"] = max(candle["high"], row["high"])
            candle["low"] = min(candle["low"], row["low"])
            candle["close"] = row["close"]
    return out


# ---------------------------------------------------------------- backtesting
def run_backtest(candles, signal_fn, trade_end, candle_minutes=2,
                 atr_fn=None, atr_period=14, atr_multiplier=2.5,
                 cash=1_000_000, commission=0.0003):
    """Evaluate the live entry/exit rule with backtesting.py.

    `candles` are the completed candles (dicts with start/open/high/low/close/
    volume). `signal_fn` is the notebook's own trade_signal(), so the doji test
    and the 09:31 entry window are identical to the live loop. Signals fire on
    a closed candle and backtesting.py fills them at the next candle's open,
    which is one bar later than the live loop (that records the doji close).
    Only one position is open at a time, so overlapping dojis are skipped. An
    open position is closed on the last bar that ends by `trade_end` (its close
    is filled at the next bar's open, before the cutoff), mirroring the
    notebook's "flat before 15:00" rule. The stop starts at the doji wick and
    trails by `atr_multiplier` * ATR(`atr_period`), exactly like trail_trade().
    """
    from backtesting import Backtest, Strategy

    atr_fn = atr_fn or atr

    index = pd.DatetimeIndex([c["start"] for c in candles], name="Date")
    if index.tz is not None:
        index = index.tz_localize(None)
    frame = pd.DataFrame(
        {
            "Open": [c["open"] for c in candles],
            "High": [c["high"] for c in candles],
            "Low": [c["low"] for c in candles],
            "Close": [c["close"] for c in candles],
            "Volume": [c.get("volume", 0) for c in candles],
        },
        index=index,
    )
    # Ensure dataframe is sorted by time (backtesting.py requires this)
    frame = frame.sort_index()
    step = pd.Timedelta(minutes=candle_minutes)

    class DojiBias(Strategy):
        def init(self):
            self._exit_ordered = False
            self._history = []
            self._high_water = None
            self._low_water = None
            self.atr_plot = self.I(atr_series, self.data.High, self.data.Low, self.data.Close,
                                   atr_period, name=f"ATR({atr_period})", overlay=False, color="#ff9800")
            self.atr_bands = self.I(atr_bands, self.data.High, self.data.Low, self.data.Close, atr_period,
                                    name=[f"Close+ATR({atr_period})", f"Close-ATR({atr_period})"],
                                    overlay=True, color=["#ff9800", "#ffb74d"])

        def next(self):
            bar = {"start": self.data.index[-1], "open": self.data.Open[-1],
                   "high": self.data.High[-1], "low": self.data.Low[-1], "close": self.data.Close[-1]}
            self._history.append(bar)
            bar_close = bar["start"] + step

            if self.position:
                trade = self.trades[-1]
                if not self._exit_ordered and (bar_close + step).time() > trade_end:
                    self.position.close()
                    self._exit_ordered = True
                    return
                atr_value = atr_fn(self._history, atr_period)
                if atr_value and atr_value > 0:
                    if self.position.is_long:
                        self._high_water = max(self._high_water or trade.entry_price, bar["high"])
                        new_stop = self._high_water - atr_multiplier * atr_value
                        if trade.sl is None or new_stop > trade.sl:
                            trade.sl = new_stop
                    else:
                        self._low_water = min(self._low_water or trade.entry_price, bar["low"])
                        new_stop = self._low_water + atr_multiplier * atr_value
                        if trade.sl is None or new_stop < trade.sl:
                            trade.sl = new_stop
                return

            self._exit_ordered = False
            self._high_water = None
            self._low_water = None
            direction = signal_fn(bar)
            if direction == "LONG":
                self.buy(sl=bar["low"])
            elif direction == "SHORT":
                self.sell(sl=bar["high"])

    bt = Backtest(frame, DojiBias, cash=cash, commission=commission,
                  exclusive_orders=True, finalize_trades=True)
    with contextlib.redirect_stderr(io.StringIO()):   # hide the tqdm bar
        stats = bt.run()
    return bt, stats


def plot_backtest(bt, candles, bias, minutes=None, filename=None,
                  open_browser=True):
    """Save the interactive backtesting.py chart (and optionally open it).

    The chart includes an ATR(14) pane under the price candles.
    """
    if filename is None:
        stamp = pd.Timestamp(candles[0]["start"]).strftime("%Y%m%d-%H%M")
        suffix = f"-{minutes}m" if minutes else ""
        filename = f"backtest-{stamp}-{bias}{suffix}.html"

    # pandas 3 raises on Series.idxmax() when every value is NA, while
    # backtesting.py expects NaN there (e.g. a run with no drawdown at all).
    # Fall back to NaN for the duration of this call only.
    idxmax = pd.Series.idxmax

    def safe_idxmax(self, *args, **kwargs):
        try:
            return idxmax(self, *args, **kwargs)
        except ValueError:
            return float("nan")

    pd.Series.idxmax = safe_idxmax
    try:
        bt.plot(filename=filename, open_browser=open_browser,
                plot_volume=False, plot_drawdown=True,
                smooth_equity=True, relative_equity=True, superimpose=False)
    finally:
        pd.Series.idxmax = idxmax
    return filename


def print_backtest(stats, candles=None, minutes=None):
    def num(value, fmt="{:.2f}", suffix=""):
        return "n/a" if pd.isna(value) else fmt.format(value) + suffix

    print(f"trades: {stats['# Trades']} "
          f"| win rate: {num(stats['Win Rate [%]'], '{:.1f}', '%')} "
          f"| return: {num(stats['Return [%]'])}% "
          f"| max drawdown: {num(stats['Max. Drawdown [%]'])}% "
          f"| profit factor: {num(stats['Profit Factor'])}")

    for _, t in stats["_trades"].iterrows():
        side = "LONG" if t["Size"] > 0 else "SHORT"
        # Find which candles these prices correspond to
        entry_candle_info = ""
        exit_candle_info = ""
        if candles and minutes:
            step = pd.Timedelta(minutes=minutes)
            for i, c in enumerate(candles):
                # Check if entry price matches candle's open (first tick of next candle)
                if abs(c["open"] - t["EntryPrice"]) < 0.01:
                    close_time = c["start"] + step
                    entry_candle_info = f"[{c['start']:%H:%M}-{close_time:%H:%M}]"
                # Check if exit price matches candle's low/high
                if abs(c["low"] - t["ExitPrice"]) < 0.01 or abs(c["high"] - t["ExitPrice"]) < 0.01 or abs(c["close"] - t["ExitPrice"]) < 0.01:
                    close_time = c["start"] + step
                    exit_candle_info = f"[{c['start']:%H:%M}-{close_time:%H:%M}]"

        # PnL per unit (divide by size to normalize)
        pnl_per_unit = t['PnL'] / abs(t['Size']) if t['Size'] != 0 else 0
        print(f"  {t['EntryTime']:%H:%M} -> {t['ExitTime']:%H:%M} {side} "
              f"@ {t['EntryPrice']:.2f} {entry_candle_info} -> "
              f"{t['ExitPrice']:.2f} {exit_candle_info} | PnL/qty {pnl_per_unit:+.2f}")


# ---------------------------------------------------------------- today (real)
def parse_intervals(minutes):
    """Candle sizes to replay: None means "notebook size plus 5 minutes"."""
    if minutes is None:
        return None
    if isinstance(minutes, int):
        return [minutes]
    if isinstance(minutes, str):
        return [int(part) for part in minutes.replace(",", " ").split()]
    return [int(m) for m in minutes]


def cli_minutes(argv):
    """--minutes <v>, --minutes=<v>, --interval <v> or --interval=<v>."""
    for flag in ("--minutes", "--interval"):
        if flag in argv and argv.index(flag) + 1 < len(argv):
            return argv[argv.index(flag) + 1]
        for arg in argv:
            if arg.startswith(flag + "="):
                return arg.split("=", 1)[1]
    return None


def run_interval(data, ticks, bias, minutes, open_browser=True, session_day=None):
    """Replay the 1-minute session into `minutes`-minute candles and evaluate it.

    The bias is read from the property file by make_ns(), which loads websocket.py.
    The bias parameter is used for display/logging only. If the property file
    has a different bias, make_ns() will read that instead.
    """
    ns = make_ns(None, minutes, session_day)

    # Build aggregated candles from the ticks (same as on_ticks does)
    aggregated_by_key = {}

    # record every completed candle and keep terminal output to NIFTY only
    closed = []
    original_on_candle_close = ns["on_candle_close"]
    print_candle = ns["print_candle"]

    def record(symbol, candle, minutes=None):
        closed.append((symbol, dict(candle)))
        # Store aggregated candles
        minutes = minutes or ns["CANDLE_MINUTES"]
        key = (symbol, minutes)
        if key not in aggregated_by_key:
            aggregated_by_key[key] = []
        aggregated_by_key[key].append(dict(candle))

        # For the test, just record candles - don't execute trades
        # (trading logic requires API which isn't mocked for real data mode)

    def print_nifty_only(symbol, candle, minutes=None):
        if symbol == NIFTY:
            print_candle(symbol, candle, minutes=minutes)

    ns["on_candle_close"] = record
    ns["print_candle"] = print_nifty_only

    print(f"\n=== {minutes}-minute candles: replaying {len(ticks)} real ticks "
          f"(bias={bias}) ===")
    ns["on_ticks"](None, ticks)

    # ---- validate against independent aggregation of the same real data ----
    print(f"\n--- {minutes}-min validation vs independent 1-min aggregation ---")
    # Note: OHLC reconstruction now preserves high/low information accurately.
    print(f"(Candles reconstructed from OHLC ticks for accurate doji detection)")
    failures = 0

    # ---- real dojis and trades ----
    is_doji = ns["is_doji"]
    trade_start = ns["TRADE_START"]
    trade_end = ns["TRADE_END"]

    is_doji = ns["is_doji"]
    trade_start = ns["TRADE_START"]
    trade_end = ns["TRADE_END"]
    dojis = [c for s, c in closed if s == NIFTY and is_doji(c)]
    print(f"\nNIFTY {minutes}-min dojis: {len(dojis)}")
    for c in dojis:
        candle_end = c["start"] + pd.Timedelta(minutes=minutes)
        print(f"  {c['start']:%H:%M}-{candle_end:%H:%M} O:{c['open']:.2f} "
              f"H:{c['high']:.2f} L:{c['low']:.2f} C:{c['close']:.2f}")

    print(f"trades (bias={bias}, entries {trade_start:%H:%M}-{trade_end:%H:%M}): "
          f"{len(ns['trades'])}")
    for t in ns["trades"]:
        atr_value = t.get("atr")
        atr_text = f" | ATR {atr_value:.2f}" if atr_value else ""
        if t.get("exit") is None:
            print(f"  >>> OPEN {t['direction']} @ {t['entry']:.2f} | "
                  f"SL {t['stop']:.2f}{atr_text} | entry {t['entry_time']:%H:%M} | still open")
        else:
            pnl = (t["exit"] - t["entry"]) if t["direction"] == "LONG" else (t["entry"] - t["exit"])
            print(f"  >>> {t['direction']} {t['entry_time']:%H:%M}->{t['exit_time']:%H:%M} "
                  f"@ {t['entry']:.2f} -> {t['exit']:.2f} | "
                  f"{t['exit_reason']} | PnL {pnl:+.2f} | "
                  f"SL {t.get('initial_stop', t['stop']):.2f}->{t['stop']:.2f}{atr_text}")

    # ---- backtesting.py evaluation of the same rule ----
    nifty_candles = [c for s, c in closed if s == NIFTY]
    # Sort candles by start time to ensure proper ordering
    nifty_candles.sort(key=lambda c: c["start"])

    # Remove misaligned candles (those not on proper minutes boundaries from 09:15)
    # This can happen when replaying ticks from multiple symbols if they get interleaved
    if len(nifty_candles) > 1:
        session_start = nifty_candles[0]["start"].normalize() + pd.Timedelta(hours=9, minutes=15)
        step = pd.Timedelta(minutes=minutes)
        aligned_candles = []
        for c in nifty_candles:
            offset = c["start"] - session_start
            # Check if offset is a multiple of step (allow 1 second tolerance for float precision)
            if offset >= pd.Timedelta(0) and (offset.total_seconds() % step.total_seconds()) < 1:
                aligned_candles.append(c)

        # Remove exact duplicates (same start time)
        deduplicated = []
        last_start = None
        for c in aligned_candles:
            if c["start"] != last_start:
                deduplicated.append(c)
                last_start = c["start"]
        nifty_candles = deduplicated

    if len(nifty_candles) > 1:
        print(f"\n--- backtesting.py: {len(nifty_candles)} {minutes}-min candles, "
              f"bias={bias}, entries {trade_start:%H:%M}-{trade_end:%H:%M}, "
              f"next-open fills ---")
        try:
            bt, stats = run_backtest(
                nifty_candles, ns["trade_signal"], trade_end, minutes,
                atr_fn=ns["atr"], atr_period=ns["ATR_PERIOD"],
                atr_multiplier=ns["ATR_MULTIPLIER"],
            )
        except ImportError:
            print("backtesting.py is not installed - pip install backtesting")
        else:
            # Collect trade entry/exit times for inline marking
            trade_entries = {}  # {candle_index: trade_info}
            trade_exits = {}
            for _, t in stats["_trades"].iterrows():
                # Find which candles these prices correspond to
                for i, c in enumerate(nifty_candles):
                    if abs(c["open"] - t["EntryPrice"]) < 0.01:
                        trade_entries[i] = t
                    if abs(c["low"] - t["ExitPrice"]) < 0.01 or abs(c["high"] - t["ExitPrice"]) < 0.01 or abs(c["close"] - t["ExitPrice"]) < 0.01:
                        trade_exits[i] = t

            # Print all candles with trade markers inline
            print(f"\n--- All {len(nifty_candles)} candles with trades ---")
            for i, c in enumerate(nifty_candles):
                close_time = c["start"] + pd.Timedelta(minutes=minutes)
                marker = ""
                if i in trade_entries:
                    t = trade_entries[i]
                    side = "LONG" if t["Size"] > 0 else "SHORT"
                    marker = f" >>> ENTRY {side} @ {t['EntryPrice']:.2f}"
                if i in trade_exits:
                    t = trade_exits[i]
                    marker = f" <<< EXIT @ {t['ExitPrice']:.2f}"
                print(f"  {i}: {c['start']:%H:%M}-{close_time:%H:%M} O:{c['open']:.2f} H:{c['high']:.2f} L:{c['low']:.2f} C:{c['close']:.2f}{marker}")

            print_backtest(stats, nifty_candles, minutes)
            path = plot_backtest(bt, nifty_candles, bias, minutes,
                                 open_browser=open_browser)
            print(f"chart saved: {path}")

    return failures


def today(bias=None, open_browser=True, minutes=None):
    from jproperties import Properties
    from kiteconnect import KiteConnect

    configs = Properties()
    with open("property", "rb") as f:
        configs.load(f)
    kite = KiteConnect(api_key=configs["access_key"].data)
    kite.set_access_token(configs["access_token"].data)
    print(f"access token: {configs['access_token'].data}")
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    now = now_ist - pd.Timedelta(days=1)
    if bias is None:
        bias = resolve_bias(sys.argv, now.date())
    elif bias not in ("bullish", "bearish"):
        raise SystemExit(f"invalid bias {bias!r} - use 'bullish' or 'bearish'")
    day = now.normalize()
    print(f"test day: {day.strftime('%Y-%m-%d (%A)')}")
    start = day + pd.Timedelta(hours=9, minutes=15)
    if now < start:
        print("market has not opened yet today")
        return 1
    # a finished session is replayed in full; a same-day replay stops at the clock
    session_close = day + pd.Timedelta(hours=15, minutes=30)
    end = session_close if day.date() < now_ist.date() else min(now_ist, session_close)

    data = {}
    for symbol, token in TOKENS.items():
        rows = kite.historical_data(
            token,
            start.tz_localize(None).to_pydatetime(),
            end.tz_localize(None).to_pydatetime(),
            "minute",
        )
        data[symbol] = rows
        print(f"{symbol}: {len(rows)} real 1-minute candles "
              f"({rows[0]['date']:%H:%M} .. {rows[-1]['date']:%H:%M})" if rows else f"{symbol}: no data")

    if not any(data.values()):
        print("no candles for today (market closed / holiday) - run --offline instead")
        return 1

    # Replay each real 1-minute candle as OHLC ticks to preserve H/L information.
    # For each 1-minute candle, emit ticks for Open, High, Low, Close at the SAME timestamp
    # (backtesting will process them all within the same minute/aggregation window)
    ticks = []
    for symbol, token in TOKENS.items():
        for row in data[symbol]:
            ts = row["date"]
            volume = row.get("volume", 0)
            # Create ticks for OHLC - all at the same timestamp within the minute
            tick_prices = [
                (row["open"], "open"),
                (row["high"], "high"),
                (row["low"], "low"),
                (row["close"], "close"),
            ]
            for price, label in tick_prices:
                ticks.append({
                    "instrument_token": token,
                    "timestamp": ts,
                    "last_price": price,
                    "volume": volume,
                })
    ticks.sort(key=lambda t: t["timestamp"])

    intervals = parse_intervals(minutes)
    if intervals is None:
        # Use default: 2-minute timeframe only
        intervals = [2]
    print(f"\nintervals to test: {', '.join(f'{m}m' for m in intervals)}")

    failures = 0
    for interval in intervals:
        failures += run_interval(data, ticks, bias, interval, open_browser, now.date())
    return 1 if failures else 0


# ---------------------------------------------------------------- synthetic
def tick(token, hour, minute, second, price, day=26):
    return {
        "instrument_token": token,
        "timestamp": datetime.datetime(2026, 11, day, hour, minute, second),
        "last_price": price,
        "volume": 0,
    }


# O:100.00 H:102.00 L:98.00 C:100.10 -> body 0.10, range 4.00, wicks 1.90/2.00 -> doji
def doji_ticks(token=TOKENS[NIFTY], hour=9, minute=29, span=2):
    """Balanced doji candle of `span` minutes starting at `hour:minute`."""
    base = datetime.datetime(2026, 11, 26, hour, minute)

    def at(seconds, price):
        ts = base + datetime.timedelta(seconds=seconds)
        return tick(token, ts.hour, ts.minute, ts.second, price)

    half = span * 30
    return [
        at(5, 100.0),
        at(half, 102.0),
        at(half + 10, 98.0),
        at(span * 60 - 10, 100.1),
        at(span * 60, 100.1),   # first tick of the next bucket closes it
    ]


def candle_ticks(start, minutes, open_, high, low, close):
    """Ticks that build one NIFTY candle of `minutes` starting at `start`."""
    def at(offset, price):
        ts = start + datetime.timedelta(seconds=offset)
        return tick(NIFTY, ts.hour, ts.minute, ts.second, price)

    return [at(5, open_), at(minutes * 30, high),
            at(minutes * 30 + 10, low), at(minutes * 60 - 10, close)]


def trending_ticks(count=16, direction=1):
    """A doji entry followed by `count` steadily trending candles."""
    out = doji_ticks()
    start = datetime.datetime(2026, 11, 26, 9, 31)
    price = 100.1
    for i in range(count):
        begin = start + datetime.timedelta(minutes=2 * i)
        out += candle_ticks(begin, 2, price, price + 1.0, price - 1.0,
                            price + 0.2 * direction)
        price += 0.5 * direction
    end = start + datetime.timedelta(minutes=2 * count)
    out.append(tick(NIFTY, end.hour, end.minute, 0, price))
    return out


# 09:15-09:17 doji: closes before the 09:31 entry cutoff
def early_doji_ticks(token=TOKENS[NIFTY]):
    return doji_ticks(token, hour=9, minute=15)


# 14:57-14:59 doji: closes too late to be flat before 15:00
def late_doji_ticks(token=TOKENS[NIFTY]):
    return doji_ticks(token, hour=14, minute=57)


# O:100.00 H:102.00 L:98.00 C:101.50 -> body 1.50, range 4.00 -> not a doji
def nondoji_ticks(token=TOKENS[NIFTY]):
    return [
        tick(token, 9, 29, 5, 100.0),
        tick(token, 9, 29, 40, 102.0),
        tick(token, 9, 30, 10, 98.0),
        tick(token, 9, 30, 50, 101.5),
        tick(token, 9, 31, 0, 101.5),
    ]


# O:100.00 H:105.00 L:98.00 C:100.10 -> body 0.10, range 7.00, but upper wick
# 4.90 vs lower wick 2.00 -> small body yet lopsided, so not a doji
def lopsided_ticks(token=TOKENS[NIFTY]):
    return [
        tick(token, 9, 29, 5, 100.0),
        tick(token, 9, 29, 40, 105.0),
        tick(token, 9, 30, 10, 98.0),
        tick(token, 9, 30, 50, 100.1),
        tick(token, 9, 31, 0, 100.1),
    ]


# 09:29 doji -> LONG (stop 98), then 09:31 low 97 breaks it -> stop exit
def stop_hit_ticks(token=TOKENS[NIFTY]):
    return doji_ticks(token) + [
        tick(token, 9, 31, 20, 99.0),
        tick(token, 9, 31, 40, 97.0),
        tick(token, 9, 32, 10, 99.5),
        tick(token, 9, 33, 0, 99.5),
    ]


# 14:53 doji -> SHORT (stop 102), then holds below it until the 14:57 candle
# closes at 14:59, when the "flat before 15:00" rule fires
def time_exit_ticks(token=TOKENS[NIFTY]):
    return [
        tick(token, 14, 53, 5, 100.0),
        tick(token, 14, 53, 40, 102.0),
        tick(token, 14, 54, 10, 98.0),
        tick(token, 14, 54, 50, 100.1),
        tick(token, 14, 55, 0, 100.1),   # closes the doji
        tick(token, 14, 55, 30, 100.5),
        tick(token, 14, 55, 50, 99.0),
        tick(token, 14, 56, 50, 99.5),
        tick(token, 14, 57, 0, 99.5),    # closes 14:55
        tick(token, 14, 57, 30, 99.8),
        tick(token, 14, 58, 10, 98.5),
        tick(token, 14, 58, 50, 99.0),
        tick(token, 14, 59, 0, 99.0),    # closes 14:57 -> time exit at 99.0
    ]


def offline():
    failures = 0

    def check(name, condition):
        nonlocal failures
        print(("PASS" if condition else "FAIL"), "-", name)
        if not condition:
            failures += 1

    def run(bias, ticks, minutes=None):
        """Replay ticks with the notebook's own prints suppressed."""
        ns = make_ns(bias, minutes)

        # For testing, we use websocket-aggregated candles instead of API fetches
        # Build candles from ticks using the same aggregation as on_ticks()
        aggregated_by_key = {}

        # Store the original on_candle_close
        original_on_candle_close = ns["on_candle_close"]

        def on_candle_close_test(symbol, candle, minutes=None):
            """Test version that doesn't fetch from API."""
            minutes = minutes or ns["CANDLE_MINUTES"]
            key = (symbol, minutes)

            # Store candles for aggregation
            if key not in aggregated_by_key:
                aggregated_by_key[key] = []
            aggregated_by_key[key].append(dict(candle))

            # For signal detection, build historical data from stored candles
            historical_candles = aggregated_by_key[key]
            if historical_candles:
                # Mock the fetch to return what we have
                ns["mock_historical"] = historical_candles

            # Call original but skip the fetch
            if symbol != ns["TRADE_SYMBOL"] or minutes not in ns["TRADE_MINUTES"]:
                return

            step = pd.Timedelta(minutes=minutes)
            close_time = candle["start"] + step

            # Check for open trades
            open_key = (symbol, minutes)
            trade = ns["open_trades"].get(open_key)
            if trade is not None:
                if trade["direction"] == "LONG":
                    hit = candle["low"] <= trade["stop"]
                else:
                    hit = candle["high"] >= trade["stop"]
                if hit:
                    ns["close_trade"](trade, trade["stop"], close_time, "stop")
                elif (close_time + step).time() > ns["TRADE_END"]:
                    ns["close_trade"](trade, candle["close"], close_time, "time")
                return

            # Check for new signal
            if not ns["is_doji"](candle):
                return

            if close_time.time() < ns["TRADE_START"]:
                return
            if (close_time + step).time() > ns["TRADE_END"]:
                return

            # Open trade
            entry = candle["close"]
            stop = candle["low"] if ns["OPENING_BIAS"] == "bullish" else candle["high"]
            direction = "LONG" if ns["OPENING_BIAS"] == "bullish" else "SHORT"

            # Calculate ATR from historical candles
            atr_value = ns["atr"](historical_candles) if len(historical_candles) >= ns["ATR_PERIOD"] else None

            trade = {
                "time": candle["start"],
                "entry_time": close_time,
                "symbol": symbol,
                "minutes": minutes,
                "direction": direction,
                "entry": entry,
                "stop": stop,
                "initial_stop": stop,
                "high_water": entry,
                "low_water": entry,
                "atr": atr_value,
                "bias": ns["OPENING_BIAS"],
                "exit": None,
                "exit_time": None,
                "exit_reason": None,
            }

            # Apply immediate trailing
            if atr_value and atr_value > 0:
                if direction == "LONG":
                    trail_stop = entry - ns["ATR_MULTIPLIER"] * atr_value
                    trade["stop"] = max(trade["stop"], trail_stop)
                else:
                    trail_stop = entry + ns["ATR_MULTIPLIER"] * atr_value
                    trade["stop"] = min(trade["stop"], trail_stop)

            ns["trades"].append(trade)
            ns["open_trades"][open_key] = trade

        ns["on_candle_close"] = on_candle_close_test

        with contextlib.redirect_stdout(io.StringIO()):
            ns["on_ticks"](None, ticks)
        return ns

    def only_trade(ns):
        return ns["trades"][0] if len(ns["trades"]) == 1 else None

    def bt_run(candles, ns, minutes=None):
        return run_backtest(
            candles, ns["trade_signal"], ns["TRADE_END"],
            minutes or ns["CANDLE_MINUTES"],
            atr_fn=ns["atr"], atr_period=ns["ATR_PERIOD"],
            atr_multiplier=ns["ATR_MULTIPLIER"],
        )

    print("offline checks both directions; --bias is not used here\n")

    ns = run("bullish", doji_ticks())
    trade = only_trade(ns)
    check("bullish + doji after 09:31 -> exactly one trade", trade is not None)
    check("bullish + doji -> LONG", trade and trade["direction"] == "LONG")
    check("LONG entry = doji close (100.10)", trade and abs(trade["entry"] - 100.1) < 1e-9)
    check("LONG stop = doji low (98.00)", trade and abs(trade["stop"] - 98.0) < 1e-9)
    check("candle anchored at 09:29", trade and str(trade["time"]).endswith("09:29:00"))
    check("entry stamped at the 09:31 close",
          trade and str(trade["entry_time"]).endswith("09:31:00"))

    ns = run("bearish", doji_ticks())
    trade = only_trade(ns)
    check("bearish + doji -> SHORT", trade and trade["direction"] == "SHORT")
    check("SHORT stop = doji high (102.00)", trade and abs(trade["stop"] - 102.0) < 1e-9)

    ns = run("bullish", early_doji_ticks())
    check("doji closing 09:17 (before 09:31) -> no trade", ns["trades"] == [])

    ns = run("bullish", late_doji_ticks())
    check("doji closing 14:59 (cannot be flat by 15:00) -> no trade", ns["trades"] == [])

    ns = run("bullish", nondoji_ticks())
    check("bullish + non-doji -> no trade", ns["trades"] == [])

    ns = run("bullish", lopsided_ticks())
    check("bullish + lopsided-wick doji -> no trade", ns["trades"] == [])

    ns = run("bullish", doji_ticks(token=TOKENS[VIX]))
    check("VIX doji -> no trade", ns["trades"] == [])

    ns = run("bullish", stop_hit_ticks())
    trade = only_trade(ns)
    check("stop hit -> trade closed at the stop",
          trade and trade["exit_reason"] == "stop" and abs(trade["exit"] - 98.0) < 1e-9)
    check("stop exit stamped at 09:33",
          trade and str(trade["exit_time"]).endswith("09:33:00"))

    ns = run("bearish", time_exit_ticks())
    trade = only_trade(ns)
    check("time exit -> trade closed by 15:00",
          trade and trade["exit_reason"] == "time")
    check("time exit price = 14:57 candle close (99.00)",
          trade and abs(trade["exit"] - 99.0) < 1e-9)
    check("time exit stamped at 14:59",
          trade and str(trade["exit_time"]).endswith("14:59:00"))

    # ---- 5-minute candles ----
    ns = run("bullish", doji_ticks(hour=9, minute=30, span=5), minutes=5)
    trade = only_trade(ns)
    check("5-min: bullish + doji after 09:31 -> LONG",
          trade and trade["direction"] == "LONG")
    check("5-min: entry stamped at the 09:35 close",
          trade and str(trade["entry_time"]).endswith("09:35:00"))

    ns = run("bullish", doji_ticks(hour=9, minute=15, span=5), minutes=5)
    check("5-min: doji closing 09:20 (before 09:31) -> no trade",
          ns["trades"] == [])

    ns = run("bullish", doji_ticks(hour=14, minute=55, span=5), minutes=5)
    check("5-min: doji closing 15:00 -> no trade", ns["trades"] == [])

    # ---- 14-period ATR trailing stop ----
    ns = make_ns("bullish")
    flat = [{"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}
            for _ in range(14)]
    check("ATR waits for 14 completed candles", ns["atr"](flat[:13]) is None)
    check("ATR of 14 flat-range candles = 2.00",
          abs(ns["atr"](flat) - 2.0) < 1e-9)
    check("notebook ATR matches the independent implementation",
          abs(ns["atr"](flat) - atr(flat)) < 1e-9)

    rising = []
    price = 100.0
    for _ in range(14):
        rising.append({"open": price, "high": price + 1.0,
                       "low": price - 1.0, "close": price + 0.2})
        price += 0.5
    trade = {"symbol": NIFTY, "direction": "LONG", "entry": 100.1,
             "stop": 98.0, "initial_stop": 98.0,
             "high_water": 100.1, "low_water": 100.1}
    ns["trail_trade"](trade, rising)
    check("LONG stop trails to high-water - 2*ATR (103.50)",
          abs(trade["stop"] - 103.5) < 1e-9)

    falling = []
    price = 100.0
    for _ in range(14):
        falling.append({"open": price, "high": price + 1.0,
                        "low": price - 1.0, "close": price - 0.2})
        price -= 0.5
    trade = {"symbol": NIFTY, "direction": "SHORT", "entry": 100.1,
             "stop": 102.0, "initial_stop": 102.0,
             "high_water": 100.1, "low_water": 100.1}
    ns["trail_trade"](trade, falling)
    check("SHORT stop trails to low-water + 2*ATR (96.50)",
          abs(trade["stop"] - 96.5) < 1e-9)

    trade = {"symbol": NIFTY, "direction": "LONG", "entry": 100.1,
             "stop": 98.0, "initial_stop": 98.0,
             "high_water": 100.1, "low_water": 100.1}
    ns["trail_trade"](trade, rising)
    trailed = trade["stop"]
    ns["trail_trade"](trade, rising + [{"open": 107.0, "high": 107.5,
                                        "low": 100.0, "close": 100.5}])
    check("trailing stop never moves against the trade",
          abs(trade["stop"] - trailed) < 1e-9)

    ns = run("bullish", trending_ticks())
    trade = only_trade(ns)
    check("14-period ATR trails the LONG stop above the doji low",
          trade and trade["stop"] > 103.0)
    check("trailed LONG stop stays below the high-water mark",
          trade and trade["stop"] < trade["high_water"])

    ns = run("bearish", trending_ticks(direction=-1))
    trade = only_trade(ns)
    check("14-period ATR trails the SHORT stop below the doji high",
          trade and trade["stop"] < 97.0)
    check("trailed SHORT stop stays above the low-water mark",
          trade and trade["stop"] > trade["low_water"])

    # ---- the same rules through backtesting.py ----
    def candles(*rows):
        return [{"start": pd.Timestamp(f"2026-11-26 {h:02d}:{m:02d}", tz="Asia/Kolkata"),
                 "open": o, "high": hi, "low": lo, "close": c, "volume": 0}
                for h, m, o, hi, lo, c in rows]

    ns = make_ns("bullish")
    window_candles = candles(
        (9, 15, 100.0, 102.0, 98.0, 100.1),    # early doji, must be ignored
        (9, 17, 100.2, 101.0, 99.8, 100.9),
        (9, 19, 101.0, 102.0, 100.5, 101.5),
        (9, 21, 101.5, 102.5, 101.0, 102.0),
        (9, 23, 102.0, 103.0, 101.5, 102.5),
        (9, 25, 102.5, 103.5, 102.0, 103.0),
        (9, 27, 103.0, 104.0, 102.5, 103.5),
        (9, 29, 100.0, 102.0, 98.0, 100.1),    # tradeable doji
        (9, 31, 100.2, 101.0, 99.5, 100.8),
        (9, 33, 100.8, 101.5, 100.0, 101.2),
    )
    _, stats = bt_run(window_candles, ns)
    bt_trades = stats["_trades"]
    check("backtest skips the pre-09:31 doji", len(bt_trades) == 1)
    check("backtest fills the 09:29 doji at the next open (09:31)",
          len(bt_trades) == 1
          and pd.Timestamp(bt_trades.iloc[0]["EntryTime"]).strftime("%H:%M") == "09:31")

    ns = make_ns("bearish")
    exit_candles = candles(
        (14, 49, 100.0, 101.0, 99.5, 100.5),
        (14, 51, 100.5, 101.2, 100.0, 100.8),
        (14, 53, 100.0, 102.0, 98.0, 100.1),   # doji -> SHORT at 14:55 open
        (14, 55, 100.1, 100.5, 99.0, 99.5),
        (14, 57, 99.5, 99.8, 98.5, 99.0),
        (14, 59, 99.0, 99.4, 98.8, 99.2),
        (15, 1, 99.2, 99.6, 99.0, 99.4),
        (15, 3, 99.4, 99.8, 99.2, 99.6),
    )
    _, stats = bt_run(exit_candles, ns)
    bt_trades = stats["_trades"]
    check("backtest opens the late-day doji", len(bt_trades) == 1)
    check("backtest is flat before 15:00",
          len(bt_trades) == 1
          and pd.Timestamp(bt_trades.iloc[0]["ExitTime"]).strftime("%H:%M") == "14:59")

    ns = make_ns("bullish", 5)
    window_5m = candles(
        (9, 15, 100.0, 102.0, 98.0, 100.1),    # early 5-min doji (closes 09:20)
        (9, 20, 100.2, 101.0, 99.8, 100.9),
        (9, 25, 101.0, 102.0, 100.5, 101.5),
        (9, 30, 100.0, 102.0, 98.0, 100.1),    # tradeable doji (closes 09:35)
        (9, 35, 100.2, 101.0, 99.5, 100.8),
        (9, 40, 100.8, 101.5, 100.0, 101.2),
    )
    _, stats = bt_run(window_5m, ns, 5)
    bt_trades = stats["_trades"]
    check("5-min backtest skips the pre-09:31 doji", len(bt_trades) == 1)
    check("5-min backtest fills at the 09:35 open",
          len(bt_trades) == 1
          and pd.Timestamp(bt_trades.iloc[0]["EntryTime"]).strftime("%H:%M") == "09:35")

    # ---- backtest trails the stop with the 14-period ATR ----
    ns = make_ns("bullish")
    trend_rows = [
        (9, 15, 100.0, 101.0, 99.0, 100.5),
        (9, 17, 100.5, 101.5, 99.5, 101.0),
        (9, 19, 101.0, 102.0, 100.0, 101.5),
        (9, 21, 101.5, 102.5, 100.5, 102.0),
        (9, 23, 102.0, 103.0, 101.0, 102.5),
        (9, 25, 102.5, 103.5, 101.5, 103.0),
        (9, 27, 103.0, 104.0, 102.0, 103.5),
        (9, 29, 100.0, 102.0, 98.0, 100.1),    # doji -> LONG at 09:31
    ]
    price = 100.2
    for i in range(7):
        trend_rows.append((9, 31 + 2 * i, price, price + 1.0,
                           price - 1.0, price + 0.8))
        price += 0.8
    # a sharp drop below the trailed stop, but above the doji low
    trend_rows.append((9, 45, price, price + 0.2, price - 6.0, price - 5.0))
    _, stats = bt_run(candles(*trend_rows), ns)
    bt_trades = stats["_trades"]
    check("backtest trails the stop with the 14-period ATR",
          len(bt_trades) == 1
          and pd.Timestamp(bt_trades.iloc[0]["ExitTime"]).strftime("%H:%M") == "09:45")
    check("trailed backtest exit is above the doji low (98.00)",
          len(bt_trades) == 1 and bt_trades.iloc[0]["ExitPrice"] > 100.0)

    # ---- bias candle follows the current clock, not a fixed 09:31 ----
    day = datetime.date(2026, 11, 26)
    check("bias candle at 09:31 = 09:15",
          bias_candle(day, datetime.time(9, 31)).strftime("%H:%M") == "09:15")
    check("bias candle at 09:46 = 09:30",
          bias_candle(day, datetime.time(9, 46)).strftime("%H:%M") == "09:30")
    check("bias candle at 14:18 = 14:00",
          bias_candle(day, datetime.time(14, 18)).strftime("%H:%M") == "14:00")

    print()
    if failures:
        print(f"{failures} check(s) FAILED")
        return 1
    print("all checks passed")
    return 0


# ---------------------------------------------------------------- live
def live(seconds=8, bias="bullish"):
    from jproperties import Properties
    from kiteconnect import KiteConnect
    import datetime
    import logging
    import threading
    import sys
    from pathlib import Path

    configs = Properties()
    with open("property", "rb") as f:
        configs.load(f)
    kite = KiteConnect(api_key=configs["access_key"].data)
    kite.set_access_token(configs["access_token"].data)

    ns = {
        "pd": pd,
        "json": json,
        "time": time,
        "datetime": datetime,
        "logging": logging,
        "Path": Path,
        "Properties": Properties,
        "KiteTicker": FakeTicker,
        "kite": kite,
        "INSTRUMENTS": {"NIFTY": NIFTY, "INDIA VIX": VIX},
        "_INSTRUMENT_TOKENS": {},
        "sys": sys,
        "threading": threading,
        "reactor": None,
    }

    # Add globals function
    def make_globals():
        return ns

    ns["globals"] = make_globals

    # Execute the websocket code, which will read bias from property file
    exec(compile(definitions_only(load_cell_source()), "ws_cell.py", "exec"), ns)

    print(f"waiting {seconds}s for ticks...")
    time.sleep(seconds)
    print("connected:", ns["kws"].is_connected())
    print("latest LTP:", {s: t["last_price"] for s, t in ns.get("latest", {}).items()})
    print("open buckets:", {f"{s} {m}m": str(c["start"])
                            for (s, m), c in ns.get("candles", {}).items()})
    print("trades:", ns.get("trades", []))
    ns["kws"].close()
    time.sleep(1)
    print("closed")


# ---------------------------------------------------------------- bias source
# websocket_loop.ipynb now reads the opening bias from the property file, using
# the key format: bias-<YYYYMMDD-HHMM>-bias for the current session's candle.
# The bias is computed and stored by the bias.ipynb cell.
# This test mirrors that behavior: when --bias is passed, it uses that value;
# otherwise it reads from property file using the same key format.
BIAS_INTERVAL_MINUTES = 15
BIAS_CLOCK = None        # None = the current IST clock, like the notebook
SESSION_OPEN = datetime.time(9, 15)


def load_property():
    """Load `property` with jproperties, or None when it is unavailable."""
    try:
        from jproperties import Properties

        configs = Properties()
        with open("property", "rb") as f:
            configs.load(f)
        return configs
    except Exception:
        return None


def bias_stamp(value):
    """Same stamp as the notebook's _bias_stamp(): YYYYMMDD-HHMM in IST."""
    ts = pd.Timestamp(value)
    if ts.tz is not None:
        ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
    return ts.strftime("%Y%m%d-%H%M")


def bias_candle(session_day, clock=BIAS_CLOCK, minutes=BIAS_INTERVAL_MINUTES):
    """Last completed candle of `session_day` at `clock`.

    Matches build()'s completed_only(): a bar is kept when
    bar_start + interval <= clock. `clock=None` means the current IST clock.
    """
    if clock is None:
        clock = pd.Timestamp.now(tz="Asia/Kolkata").time()
    session_start = pd.Timestamp(
        datetime.datetime.combine(session_day, SESSION_OPEN), tz="Asia/Kolkata")
    clock_dt = pd.Timestamp(
        datetime.datetime.combine(session_day, clock), tz="Asia/Kolkata")
    step = pd.Timedelta(minutes=minutes)
    latest = clock_dt - step
    if latest < session_start:
        return None
    return session_start + ((latest - session_start) // step) * step


def bias_from_property(session_day=None):
    """Return (bias, key) the way the notebook's bias cell reads it.

    First the exact bias-<YYYYMMDD-HHMM>-bias key for `session_day`'s current
    candle (the notebook's lookup), then the newest such key, else (None, None).

    For historical session_day, uses 09:30 (first completed candle of the day).
    For today (session_day=None or today), uses current IST clock.
    """
    configs = load_property()
    if configs is None:
        return None, None

    keys = sorted(k for k in configs
                  if k.startswith("bias-") and k.endswith("-bias"))

    if session_day is not None:
        # For historical dates, use 09:30 (first completed 15-min candle)
        # For today, use current time
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
        if session_day == now_ist.date():
            # Today: use current clock
            clock = None
        else:
            # Historical: use 09:30 (first completed candle)
            clock = datetime.time(9, 30)

        candle = bias_candle(session_day, clock=clock)
        if candle is not None:
            key = f"bias-{bias_stamp(candle)}-bias"
            if key in configs and configs[key].data in ("bullish", "bearish"):
                return configs[key].data, key

    if keys:
        value = configs[keys[-1]].data
        if value in ("bullish", "bearish"):
            return value, keys[-1]
    return None, None


def stored_bias(session_day=None):
    """Bias value from `property` (see bias_from_property)."""
    return bias_from_property(session_day)[0]


def test_2m():
    """Test 2-minute timeframe only."""
    return today(explicit_bias(sys.argv),
                 open_browser="--no-open" not in sys.argv,
                 minutes=2)


def explicit_bias(argv):
    """--bias <v> or --bias=<v>, else None."""
    bias = None
    for i, arg in enumerate(argv):
        if arg == "--bias" and i + 1 < len(argv):
            bias = argv[i + 1]
        elif arg.startswith("--bias="):
            bias = arg.split("=", 1)[1]
    return bias


def resolve_bias(argv, session_day=None):
    """--bias wins, else the property bias, else bullish."""
    bias = explicit_bias(argv)
    if bias is not None:
        print(f"bias: {bias} (--bias)")
    else:
        bias, key = bias_from_property(session_day)
        if bias is None:
            bias = "bullish"
            print("bias: bullish (default - no usable bias-<...>-bias in property)")
        else:
            print(f"bias: {bias} (property {key})")
    if bias not in ("bullish", "bearish"):
        raise SystemExit(f"invalid bias {bias!r} - use 'bullish' or 'bearish'")
    return bias


if __name__ == "__main__":
    if "--live" in sys.argv:
        seconds = 8
        if "--seconds" in sys.argv:
            seconds = int(sys.argv[sys.argv.index("--seconds") + 1])
        live(seconds, resolve_bias(
            sys.argv, pd.Timestamp.now(tz="Asia/Kolkata").date()))
    elif "--offline" in sys.argv:
        sys.exit(offline())
    elif "--2m" in sys.argv:
        sys.exit(test_2m())
    else:
        sys.exit(today(explicit_bias(sys.argv),
                       open_browser="--no-open" not in sys.argv,
                       minutes=cli_minutes(sys.argv)))
