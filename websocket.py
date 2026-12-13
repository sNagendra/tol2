#!/usr/bin/env python3
"""
Websocket Loop: Real-time Trading
Live streaming of NIFTY 50 futures with 2-minute candles and doji-based trade signals.
Runs websocket in the main thread using twisted reactor.
"""

import datetime
import json
import logging
import sys
import time
import threading
from pathlib import Path
import subprocess
import signal

import pandas as pd
from jproperties import Properties
from kiteconnect import KiteConnect, KiteTicker
from twisted.internet import reactor

# === Set up logging to file with explicit flushing ===
LOG_FILE = Path('websocket.log')
logger = logging.getLogger('websocket_logger')
logger.setLevel(logging.INFO)
logger.handlers.clear()

handler = logging.FileHandler(str(LOG_FILE), mode='a')
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(threadName)s] - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
handler.setFormatter(formatter)
logger.addHandler(handler)

# Suppress twisted and urllib3 debug noise
logging.getLogger('twisted').setLevel(logging.WARNING)
logging.getLogger('urllib3').setLevel(logging.WARNING)

logger.info("=" * 80)
logger.info("websocket loop started")

# === Configuration ===
CANDLE_MINUTES = 2
CANDLE_MINUTES_LIST = (2, 5)
TRADE_MINUTES = (2,)
SESSION_START = pd.Timedelta(hours=9, minutes=15)
TRADE_START = datetime.time(9, 31)
TRADE_END = datetime.time(15, 0)

TRADE_SYMBOL = "NSE:NIFTY 50"
OPTION_UNDERLYING = "NIFTY"
OPTION_EXCHANGE = "NFO"  # NFO for NSE derivatives; MCX for commodity options
DOJI_BODY_RATIO = 0.10
DOJI_WICK_RATIO = 0.50
ATR_PERIOD = 14
ATR_MULTIPLIER = 3.0
NIFTY_LOT_SIZE = 75  # NIFTY futures lot size (adjust if contract size changes)

# === Global state ===
_INSTRUMENT_TOKENS = {}
TOKENS = {}
latest = {}
candles = {}
trades = []
open_trades = {}
kws = None
nfo_instruments = []
caffeinate_process_global = None
OPENING_CONFIDENCE = None


def log_and_print(msg, level='info'):
    """Log to file and print to console."""
    print(msg)
    sys.stdout.flush()
    getattr(logger, level)(msg)
    handler.flush()


def prevent_sleep():
    """Prevent Mac from sleeping using caffeinate command (works even when locked)."""
    try:
        # caffeinate -i prevents idle sleep
        # Run in background so it doesn't block the program
        caffeinate_process = subprocess.Popen(
            ['caffeinate', '-i'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        log_and_print(f"Sleep prevention enabled (caffeinate PID: {caffeinate_process.pid})")
        return caffeinate_process
    except Exception as e:
        logger.warning(f"Could not enable sleep prevention: {e}")
        return None
    """Simple method: periodically move mouse to prevent sleep."""
    import time
    import threading

    def keep_awake():
        try:
            from pynput.mouse import Controller
            mouse = Controller()
            while True:
                time.sleep(300)  # Every 5 minutes
                current_pos = mouse.position
                mouse.position = (current_pos[0] + 1, current_pos[1])
                mouse.position = current_pos
        except Exception as e:
            logger.debug(f"Keep-awake thread error: {e}")

    thread = threading.Thread(target=keep_awake, daemon=True)
    thread.start()
    log_and_print("Sleep prevention enabled (mouse movement)")


def print_candle(symbol, candle, minutes=None):
    minutes = minutes or CANDLE_MINUTES
    end = candle['start'] + pd.Timedelta(minutes=minutes)
    msg = (f"{candle['start']:%H:%M}-{end:%H:%M} | {symbol} | {minutes}m "
           f"O:{candle['open']:.2f} H:{candle['high']:.2f} "
           f"L:{candle['low']:.2f} C:{candle['close']:.2f} "
           f"V:{candle['volume']}")
    log_and_print(msg, 'info')


def is_doji(candle):
    rng = candle["high"] - candle["low"]
    if rng <= 0:
        return False
    body = abs(candle["close"] - candle["open"])
    if body > DOJI_BODY_RATIO * rng:
        return False
    upper = candle["high"] - max(candle["open"], candle["close"])
    lower = min(candle["open"], candle["close"]) - candle["low"]
    longer = max(upper, lower)
    if longer <= 0:
        return False
    return min(upper, lower) >= DOJI_WICK_RATIO * longer


def true_range(candle, prev_close):
    if prev_close is None:
        return candle["high"] - candle["low"]
    return max(
        candle["high"] - candle["low"],
        abs(candle["high"] - prev_close),
        abs(candle["low"] - prev_close),
    )


def atr(candles_list, period=ATR_PERIOD):
    """Wilder's ATR over completed candles; None until `period` are available."""
    if len(candles_list) < period:
        return None
    trs = []
    prev_close = None
    for candle in candles_list:
        trs.append(true_range(candle, prev_close))
        prev_close = candle["close"]
    value = sum(trs[:period]) / period
    for tr in trs[period:]:
        value = ((period - 1) * value + tr) / period
    return value


def bollinger_bands(candles_list, period=20, std_mult=2.0):
    """Return (upper, lower) BB for the last candle; None until `period` candles available."""
    if len(candles_list) < period:
        return None, None
    closes = [c["close"] for c in candles_list[-period:]]
    mean = sum(closes) / period
    variance = sum((c - mean) ** 2 for c in closes) / period
    std = variance ** 0.5
    return mean + std_mult * std, mean - std_mult * std


def near_bb(price, band, tolerance_pct=0.003):
    """True when price is within tolerance_pct of the band (default 0.3%)."""
    if band is None or band <= 0:
        return False
    return abs(price - band) / band <= tolerance_pct



def trade_signal(candle, minutes=None, _bias=None):
    """Direction for a closed candle, or None outside the trade window."""
    minutes = minutes or CANDLE_MINUTES
    if _bias is None:
        _bias = OPENING_BIAS
    if not is_doji(candle):
        return None
    step = pd.Timedelta(minutes=minutes)
    close_time = candle["start"] + step
    if close_time.time() < TRADE_START:
        return None
    if (close_time + step).time() > TRADE_END:
        return None
    return "LONG" if _bias == "bullish" else "SHORT"


def close_trade(trade, price, when, reason, _open_trades=None, _kite=None):
    if _open_trades is None:
        _open_trades = open_trades
    trade["exit"] = price
    trade["exit_time"] = when
    trade["exit_reason"] = reason
    key = (trade["symbol"], trade["minutes"])
    if _open_trades.get(key) is trade:
        del _open_trades[key]
    pnl = (price - trade["entry"]) if trade["direction"] == "LONG" else (trade["entry"] - price)
    msg = (f">>> CLOSE {trade['direction']} {trade['symbol']} {trade['minutes']}m @ {price:.2f} | "
           f"{reason} | PnL {pnl:+.2f} | {when:%H:%M}")
    log_and_print(msg, 'info')

    _kite = _kite or globals().get("kite")
    if _kite is None:
        return

    direction = trade["direction"]
    # Exit futures leg (reverse the position)
    fut_txn = _kite.TRANSACTION_TYPE_SELL if direction == "LONG" else _kite.TRANSACTION_TYPE_BUY
    fut_exchange, fut_symbol = TRADE_SYMBOL.split(":", 1)

    # Fetch latest prices via LTP before placing orders
    try:
        ltp_data = _kite.ltp([TRADE_SYMBOL])
        fut_price = ltp_data[TRADE_SYMBOL]["last_price"]
    except Exception as e:
        log_and_print(f"  LTP fetch failed, using candle price: {e}", 'warning')
        fut_price = price

    try:
        order_id = _kite.place_order(
            variety=_kite.VARIETY_REGULAR,
            exchange=fut_exchange,
            tradingsymbol=fut_symbol,
            transaction_type=fut_txn,
            quantity=NIFTY_LOT_SIZE,
            order_type=_kite.ORDER_TYPE_LIMIT,
            price=fut_price,
            product=_kite.PRODUCT_MIS,
        )
        log_and_print(f"  FUT exit order placed @ {fut_price}: {order_id}", 'info')
    except Exception as e:
        log_and_print(f"  FUT exit order FAILED: {e}", 'error')

    # Exit option leg if present
    option = trade.get("option")
    if option:
        # option is CE for LONG, PE for SHORT — bought to accompany the fut, so exit is SELL
        opt_txn = _kite.TRANSACTION_TYPE_SELL
        opt_tradingsymbol = option["tradingsymbol"]
        opt_key = f"{OPTION_EXCHANGE}:{opt_tradingsymbol}"
        try:
            opt_ltp_data = _kite.ltp([opt_key])
            opt_price = opt_ltp_data[opt_key]["last_price"]
        except Exception as e:
            log_and_print(f"  OPT LTP fetch failed, using stored price: {e}", 'warning')
            opt_price = option.get("last_price", price)
        try:
            opt_qty = abs(option.get("quantity", NIFTY_LOT_SIZE))
            order_id = _kite.place_order(
                variety=_kite.VARIETY_REGULAR,
                exchange=OPTION_EXCHANGE,
                tradingsymbol=opt_tradingsymbol,
                transaction_type=opt_txn,
                quantity=opt_qty,
                order_type=_kite.ORDER_TYPE_LIMIT,
                price=opt_price,
                product=_kite.PRODUCT_MIS,
            )
            log_and_print(f"  OPT exit order placed ({opt_tradingsymbol} @ {opt_price}): {order_id}", 'info')
        except Exception as e:
            log_and_print(f"  OPT exit order FAILED ({opt_tradingsymbol}): {e}", 'error')


def trail_trade(kite, trade, instrument_token, minutes, _historical_candles=None):
    """Trail the spot stop by ATR_MULTIPLIER * ATR. Also logs the nearest option at the new stop."""
    historical_candles = _historical_candles if _historical_candles is not None else fetch_and_aggregate_historical(kite, instrument_token, minutes)
    if historical_candles is None or len(historical_candles) < ATR_PERIOD:
        logger.debug(f"  insufficient historical data for trailing")
        return

    atr_value = atr(historical_candles)
    if atr_value is None or atr_value <= 0:
        return

    latest_candle = historical_candles[-1]

    if trade["direction"] == "LONG":
        trade["high_water"] = max(trade["high_water"], latest_candle["high"])
        new_stop = trade["high_water"] - ATR_MULTIPLIER * atr_value
        if new_stop > trade["stop"]:
            trade["stop"] = new_stop
            option = get_nearest_option(new_stop, "CE")
            opt_str = (f" | CE exit at {option['strike']:.0f} ({option['tradingsymbol']})"
                       if option else "")
            msg = (f">>> TRAIL LONG {trade['symbol']} SL -> {new_stop:.2f} "
                   f"| ATR {atr_value:.2f}{opt_str}")
            log_and_print(msg, 'info')
    else:
        trade["low_water"] = min(trade["low_water"], latest_candle["low"])
        new_stop = trade["low_water"] + ATR_MULTIPLIER * atr_value
        if new_stop < trade["stop"]:
            trade["stop"] = new_stop
            option = get_nearest_option(new_stop, "PE")
            opt_str = (f" | PE exit at {option['strike']:.0f} ({option['tradingsymbol']})"
                       if option else "")
            msg = (f">>> TRAIL SHORT {trade['symbol']} SL -> {new_stop:.2f} "
                   f"| ATR {atr_value:.2f}{opt_str}")
            log_and_print(msg, 'info')


def get_nearest_option(underlying_price, option_type="CE", _instruments=None):
    """Find nearest ATM strike and nearest expiry using cached NFO instruments."""
    if _instruments is None:
        _instruments = nfo_instruments
    try:
        # Find nearest expiry (closest to today, but not expired)
        expiries = set()
        for inst in _instruments:
            if OPTION_UNDERLYING in inst['tradingsymbol'] and option_type in inst['tradingsymbol']:
                # Extract expiry from tradingsymbol, e.g., "NIFTY24DEC50CE" -> "24DEC"
                parts = inst['tradingsymbol'].split(OPTION_UNDERLYING)
                if len(parts) > 1:
                    remaining = parts[1]
                    # Extract expiry (first 5 chars after NIFTY, e.g., "24DEC")
                    expiry_str = remaining[:5]
                    expiries.add(expiry_str)

        if not expiries:
            logger.debug(f"No {option_type} expiries found for {OPTION_UNDERLYING}")
            return None

        nearest_expiry = sorted(expiries)[0]

        # Find nearest strike for this expiry
        candidates = []
        for inst in _instruments:
            symbol = inst['tradingsymbol']
            if OPTION_UNDERLYING in symbol and nearest_expiry in symbol and option_type in symbol:
                # Extract strike price
                # e.g., "NIFTY24DEC50CE" -> strike is 50
                try:
                    strike_str = symbol.replace(OPTION_UNDERLYING, '').replace(nearest_expiry, '').replace(option_type, '')
                    strike = float(strike_str)
                    candidates.append({
                        'strike': strike,
                        'tradingsymbol': symbol,
                        'distance': abs(strike - underlying_price)
                    })
                except (ValueError, IndexError):
                    continue

        if not candidates:
            logger.debug(f"No {option_type} strikes found for {nearest_expiry}")
            return None

        # Sort by distance from underlying price
        nearest_strike = min(candidates, key=lambda x: x['distance'])

        return nearest_strike
    except Exception as e:
        logger.error(f"Error calculating nearest option: {e}")
        handler.flush()
        return None


def fetch_and_aggregate_historical(kite, instrument_token, target_minutes):
    """Fetch 1-min OHLC from API and aggregate to target timeframe. Returns aggregated candles list."""
    try:
        now = pd.Timestamp.now(tz='Asia/Kolkata')
        from_date = (now - pd.Timedelta(days=10)).date()
        to_date = now.date()

        # Fetch 1-minute candles
        logger.debug(f"Fetching 1-min candles from {from_date} to {to_date}")
        handler.flush()
        candles_data = kite.historical_data(
            instrument_token,
            from_date,
            to_date,
            "minute",
            continuous=False,
            oi=False
        )

        if not candles_data:
            logger.warning(f"No historical data returned from API")
            return None

        logger.debug(f"Fetched {len(candles_data)} 1-min candles")
        handler.flush()

        # Convert to DataFrame for easy aggregation
        df = pd.DataFrame(candles_data)
        # Kite API returns 'date' field, not 'timestamp'
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)

        # Aggregate 1-min to target timeframe
        target_freq = f"{target_minutes}min"
        agg_dict = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
        }
        df_agg = df.resample(target_freq).agg(agg_dict).dropna()

        logger.debug(f"Aggregated to {target_freq}: {len(df_agg)} candles")
        handler.flush()

        # Convert back to list of dicts
        candles_list = []
        for idx, row in df_agg.iterrows():
            candles_list.append({
                "start": idx,
                "open": row['open'],
                "high": row['high'],
                "low": row['low'],
                "close": row['close'],
            })

        return candles_list
    except Exception as e:
        logger.error(f"Error fetching/aggregating historical data: {e}")
        handler.flush()
        return None


def fetch_historical_atr(kite, instrument_token, target_minutes, period=ATR_PERIOD):
    """Fetch 1-min OHLC, aggregate to target timeframe, and calculate ATR."""
    candles_list = fetch_and_aggregate_historical(kite, instrument_token, target_minutes)
    if candles_list is None or len(candles_list) < period:
        logger.warning(f"Insufficient aggregated candles for ATR: got {len(candles_list) if candles_list else 0}, need {period}")
        return None

    atr_value = atr(candles_list, period)
    logger.info(f"Calculated ATR({period}) from {len(candles_list)} {target_minutes}min candles: {atr_value:.2f}")
    handler.flush()
    return atr_value


def sync_external_positions(_kite=None, _open_trades=None, _trades=None,
                             _instrument_tokens=None):
    """Adopt any open NIFTY position (futures or options) not already tracked in open_trades.

    Priority: futures position determines direction and entry; any matching option
    (CE for LONG, PE for SHORT) is attached to the trade for trailing.
    If only an option position exists (no futures), direction is inferred from
    the option type (CE = LONG bias, PE = SHORT bias) and trailing uses spot price.
    Safe to call repeatedly; does nothing if the position is already tracked.
    """
    if _kite is None:
        _kite = kite
    if _open_trades is None:
        _open_trades = open_trades
    if _trades is None:
        _trades = trades
    if _instrument_tokens is None:
        _instrument_tokens = _INSTRUMENT_TOKENS

    minutes = TRADE_MINUTES[0]
    key = (TRADE_SYMBOL, minutes)

    if _open_trades.get(key) is not None:
        logger.info("sync_external_positions: trade already tracked, skipping")
        return

    try:
        positions = _kite.positions()
    except Exception as e:
        logger.warning(f"sync_external_positions: could not fetch positions: {e}")
        return

    net_positions = [p for p in positions.get("net", [])
                     if OPTION_UNDERLYING in p.get("tradingsymbol", "")
                     and p.get("quantity", 0) != 0]

    if not net_positions:
        logger.info("sync_external_positions: no open NIFTY positions found")
        return

    # Separate futures from options
    fut_pos     = next((p for p in net_positions if "FUT" in p["tradingsymbol"]), None)
    option_pos  = next((p for p in net_positions
                        if "CE" in p["tradingsymbol"] or "PE" in p["tradingsymbol"]), None)

    if fut_pos is None and option_pos is None:
        logger.info("sync_external_positions: no NIFTY futures or options found")
        return

    # Determine direction and entry from futures if available, else from option type
    if fut_pos is not None:
        qty       = fut_pos["quantity"]
        direction = "LONG" if qty > 0 else "SHORT"
        entry     = fut_pos.get("average_price") or fut_pos.get("last_price") or 0.0
        source_ts = fut_pos["tradingsymbol"]
    else:
        # infer from option: holding CE = bullish (LONG), holding PE = bearish (SHORT)
        qty       = option_pos["quantity"]
        direction = "LONG" if ("CE" in option_pos["tradingsymbol"] and qty > 0) or \
                               ("PE" in option_pos["tradingsymbol"] and qty < 0) else "SHORT"
        entry     = option_pos.get("average_price") or option_pos.get("last_price") or 0.0
        source_ts = option_pos["tradingsymbol"]

    if entry <= 0:
        logger.warning(f"sync_external_positions: could not determine entry price for {source_ts}")
        return

    # Attach option: CE for LONG, PE for SHORT — prefer matching held position, else look up ATM
    if option_pos is not None:
        adopted_option = {
            "tradingsymbol": option_pos["tradingsymbol"],
            "strike":        option_pos.get("strike", 0),
            "distance":      0,
        }
    else:
        option_type   = "CE" if direction == "LONG" else "PE"
        adopted_option = get_nearest_option(entry, option_type)

    # Fetch historical candles to compute ATR and initial stop
    instrument_token = _instrument_tokens.get(TRADE_SYMBOL)
    historical_candles = fetch_and_aggregate_historical(_kite, instrument_token, minutes)
    atr_value = atr(historical_candles) if historical_candles and len(historical_candles) >= ATR_PERIOD else None

    if atr_value and atr_value > 0:
        stop = entry - ATR_MULTIPLIER * atr_value if direction == "LONG" else entry + ATR_MULTIPLIER * atr_value
    else:
        if historical_candles:
            last = historical_candles[-1]
            stop = last["low"] if direction == "LONG" else last["high"]
        else:
            stop = entry * (0.99 if direction == "LONG" else 1.01)

    now = pd.Timestamp.now(tz='Asia/Kolkata')
    trade = {
        "time":          now,
        "entry_time":    now,
        "symbol":        TRADE_SYMBOL,
        "minutes":       minutes,
        "direction":     direction,
        "entry":         entry,
        "stop":          stop,
        "initial_stop":  stop,
        "high_water":    entry,
        "low_water":     entry,
        "atr":           atr_value,
        "bias":          "external",
        "option":        adopted_option,
        "exit":          None,
        "exit_time":     None,
        "exit_reason":   None,
    }

    _trades.append(trade)
    _open_trades[key] = trade

    atr_text = f" | ATR {atr_value:.2f}" if atr_value else ""
    opt_text = (f" | option {adopted_option['tradingsymbol']}"
                if adopted_option else "")
    msg = (f">>> ADOPTED external {direction} {source_ts} "
           f"entry={entry:.2f} SL={stop:.2f}{atr_text}{opt_text} | trailing active")
    log_and_print(msg, 'info')


_position_watcher_stop = threading.Event()


def start_position_watcher(interval_seconds=5):
    """Start a background thread that calls sync_external_positions every `interval_seconds`.

    Stops automatically once a position is adopted, or when the session ends
    (after TRADE_END), or when _position_watcher_stop is set (on shutdown).
    Returns the thread so the caller can join it if needed.
    """
    _position_watcher_stop.clear()

    def _run():
        logger.info(f"Position watcher started (interval={interval_seconds}s)")
        while not _position_watcher_stop.is_set():
            key = (TRADE_SYMBOL, TRADE_MINUTES[0])
            if open_trades.get(key) is not None:
                logger.info("Position watcher: trade now tracked, stopping watcher")
                break
            now = pd.Timestamp.now(tz='Asia/Kolkata').time()
            if now > TRADE_END:
                logger.info("Position watcher: past TRADE_END, stopping watcher")
                break
            sync_external_positions()
            _position_watcher_stop.wait(interval_seconds)
        logger.info("Position watcher stopped")

    t = threading.Thread(target=_run, name="position-watcher", daemon=True)
    t.start()
    return t


def stop_position_watcher():
    """Signal the position watcher thread to stop."""
    _position_watcher_stop.set()


def on_candle_close(symbol, candle, minutes=None,
                    _open_trades=None, _kite=None, _bias=None,
                    _instrument_tokens=None, _trades=None, _confidence=None):
    if _open_trades is None:
        _open_trades = open_trades
    if _kite is None:
        _kite = kite
    if _bias is None:
        _bias = OPENING_BIAS
    if _confidence is None:
        _confidence = OPENING_CONFIDENCE
    if _instrument_tokens is None:
        _instrument_tokens = _INSTRUMENT_TOKENS
    if _trades is None:
        _trades = trades
    minutes = minutes or CANDLE_MINUTES
    logger.debug(f"on_candle_close: {symbol} {minutes}m")
    handler.flush()
    print_candle(symbol, candle, minutes=minutes)
    key = (symbol, minutes)
    if symbol != TRADE_SYMBOL or minutes not in TRADE_MINUTES:
        logger.debug(f"  skipped: not trading symbol/minutes")
        handler.flush()
        return
    step = pd.Timedelta(minutes=minutes)
    close_time = candle["start"] + step

    trade = _open_trades.get(key)
    if trade is not None:
        logger.debug(f"  managing open trade: {trade['direction']} @ {trade['entry']:.2f} SL {trade['stop']:.2f}")
        handler.flush()
        if trade["direction"] == "LONG":
            hit = candle["low"] <= trade["stop"]
        else:
            hit = candle["high"] >= trade["stop"]
        if hit:
            close_trade(trade, trade["stop"], close_time, "stop", _open_trades=_open_trades, _kite=_kite)
        elif (close_time + step).time() > TRADE_END:
            close_trade(trade, candle["close"], close_time, "time", _open_trades=_open_trades, _kite=_kite)
        else:
            instrument_token = _instrument_tokens.get(symbol)
            trail_trade(_kite, trade, instrument_token, minutes)

    if _open_trades.get(key) is not None:
        logger.debug(f"  trade still open, not opening new one")
        handler.flush()
        return

    # Fetch historical data for signal generation
    instrument_token = _instrument_tokens.get(symbol)
    historical_candles = fetch_and_aggregate_historical(_kite, instrument_token, minutes)

    if historical_candles is None or len(historical_candles) == 0:
        logger.debug(f"  could not fetch historical candles for signal")
        handler.flush()
        return

    # Check if the most recent historical candle is a doji
    last_historical = historical_candles[-1]
    if not is_doji(last_historical):
        logger.debug(f"  no trade signal (not doji or outside trading hours)")
        handler.flush()
        return

    # Verify the doji timing is within trading hours
    close_time_check = last_historical["start"] + step
    if close_time_check.time() < TRADE_START:
        logger.debug(f"  doji too early, before TRADE_START")
        handler.flush()
        return
    if (close_time_check + step).time() > TRADE_END:
        logger.debug(f"  doji too late, after TRADE_END")
        handler.flush()
        return

    logger.info(f"  SIGNAL: doji found in historical data")
    handler.flush()

    # Skip only if confidence is explicitly low or unknown
    if _confidence not in ('high', 'medium'):
        msg = (f"  SKIPPED: doji signal found but confidence={_confidence!r} (need high/medium) | "
               f"{last_historical['start']:%H:%M}")
        log_and_print(msg, 'info')
        return

    # BB proximity filter: long only near lower band, short only near upper band
    bb_upper, bb_lower = bollinger_bands(historical_candles)
    if bb_upper is not None and bb_lower is not None:
        doji_low  = last_historical["low"]
        doji_high = last_historical["high"]
        if _bias == "bullish" and not near_bb(doji_low, bb_lower):
            msg = (f"  SKIPPED: bullish doji but low {doji_low:.2f} not near BB lower {bb_lower:.2f} | "
                   f"{last_historical['start']:%H:%M}")
            log_and_print(msg, 'info')
            return
        if _bias == "bearish" and not near_bb(doji_high, bb_upper):
            msg = (f"  SKIPPED: bearish doji but high {doji_high:.2f} not near BB upper {bb_upper:.2f} | "
                   f"{last_historical['start']:%H:%M}")
            log_and_print(msg, 'info')
            return

    entry = last_historical["close"]
    stop = last_historical["low"] if _bias == "bullish" else last_historical["high"]
    direction = "LONG" if _bias == "bullish" else "SHORT"

    # Calculate ATR from same historical data
    atr_value = atr(historical_candles, ATR_PERIOD)

    trade = {
        "time": last_historical["start"],
        "entry_time": close_time_check,
        "symbol": symbol,
        "minutes": minutes,
        "direction": direction,
        "entry": entry,
        "stop": stop,
        "initial_stop": stop,
        "high_water": entry,
        "low_water": entry,
        "atr": atr_value,
        "bias": _bias,
        "option": None,
        "exit": None,
        "exit_time": None,
        "exit_reason": None,
    }

    # Apply immediate trailing using ATR if available
    if atr_value and atr_value > 0:
        if direction == "LONG":
            trail_stop = entry - ATR_MULTIPLIER * atr_value
            trade["stop"] = max(trade["stop"], trail_stop)
            msg_trail = f" | Initial trail SL {trade['stop']:.2f}"
        else:
            trail_stop = entry + ATR_MULTIPLIER * atr_value
            trade["stop"] = min(trade["stop"], trail_stop)
            msg_trail = f" | Initial trail SL {trade['stop']:.2f}"
    else:
        msg_trail = ""

    _trades.append(trade)
    _open_trades[key] = trade

    # Find nearest ATM options when trade is opened
    nearest_ce = get_nearest_option(entry, "CE")
    nearest_pe = get_nearest_option(entry, "PE")

    # Store the relevant option on the trade for trailing reference
    trade["option"] = nearest_ce if direction == "LONG" else nearest_pe

    ce_str = f" | Nearest CE: {nearest_ce['strike']:.0f} ({nearest_ce['distance']:.2f} away, {nearest_ce['tradingsymbol']})" if nearest_ce else ""
    pe_str = f" | Nearest PE: {nearest_pe['strike']:.0f} ({nearest_pe['distance']:.2f} away, {nearest_pe['tradingsymbol']})" if nearest_pe else ""

    atr_text = f" | ATR {trade['atr']:.2f}" if trade["atr"] else ""
    msg = (f">>> OPEN {direction} {symbol} @ {entry:.2f} | SL {stop:.2f}{atr_text}{msg_trail} | "
           f"{minutes}m doji {last_historical['start']:%H:%M}-{close_time_check:%H:%M} | bias {_bias}{ce_str}{pe_str}")
    log_and_print(msg, 'info')


def on_ticks(ws, ticks):
    timeframes = CANDLE_MINUTES_LIST
    logger.debug(f"on_ticks: received {len(ticks)} ticks")
    handler.flush()
    for tick in ticks:
        symbol = TOKENS.get(tick["instrument_token"], tick["instrument_token"])
        latest[symbol] = tick

        ts = tick.get("exchange_timestamp") or tick.get("timestamp")
        if ts is None:
            logger.warning(f"  tick has no timestamp")
            handler.flush()
            continue
        ts = pd.Timestamp(ts)
        session_start = ts.normalize() + SESSION_START
        price = tick["last_price"]
        volume = tick.get("volume", 0)

        logger.debug(f"  {symbol} @ {price:.2f} at {ts:%H:%M:%S}")
        handler.flush()

        for minutes in timeframes:
            step = pd.Timedelta(minutes=minutes)
            start = session_start + ((ts - session_start) // step) * step
            key = (symbol, minutes)

            candle = candles.get(key)
            if candle is None or start > candle["start"]:
                if candle is not None:
                    logger.debug(f"  {symbol} {minutes}m candle complete at {candle['start']}")
                    handler.flush()
                    on_candle_close(symbol, candle, minutes=minutes)
                candles[key] = {
                    "start": start,
                    "open": price,
                    "high": price,
                    "low": price,
                    "close": price,
                    "volume0": volume,
                    "volume": 0,
                }
                logger.debug(f"  {symbol} {minutes}m candle started at {start}")
                handler.flush()
            else:
                candle["high"] = max(candle["high"], price)
                candle["low"] = min(candle["low"], price)
                candle["close"] = price
                candle["volume"] = volume - candle["volume0"]


def on_connect(ws, response):
    tokens = list(TOKENS)
    ws.subscribe(tokens)
    ws.set_mode(ws.MODE_FULL, tokens)
    msg = (f"connected; subscribed {[TOKENS[t] for t in tokens]} | opening bias {OPENING_BIAS} "
           f"| confidence {OPENING_CONFIDENCE} "
           f"| candles {CANDLE_MINUTES_LIST} | trades {TRADE_MINUTES}")
    log_and_print(msg, 'info')


def on_close(ws, code, reason):
    msg = f"closed: {code} {reason}"
    log_and_print(msg, 'info')


def on_error(ws, code, reason):
    msg = f"error: {code} {reason}"
    log_and_print(msg, 'error')


def on_reconnect(ws, attempts_count):
    msg = f"reconnecting (attempt {attempts_count})"
    log_and_print(msg, 'warning')


def load_instruments():
    """Load instrument tokens from instruments.csv"""
    global _INSTRUMENT_TOKENS
    instruments_df = pd.read_csv('instruments.csv')
    for _, row in instruments_df.iterrows():
        exchange = row['exchange']
        tradingsymbol = row['tradingsymbol']
        instrument_token = row['instrument_token']
        key = f"{exchange}:{tradingsymbol}"
        _INSTRUMENT_TOKENS[key] = instrument_token
    print(f"Loaded {len(_INSTRUMENT_TOKENS)} instruments from instruments.csv")


def load_credentials_and_bias():
    """Load API credentials, opening bias and confidence from property file"""
    global kite, OPENING_BIAS, OPENING_CONFIDENCE

    props = Properties()
    with open('property', 'rb') as f:
        props.load(f)

    # Check access token creation date
    today_stamp = datetime.date.today().strftime("%d-%m-%Y")
    token_creation_date = props.get('access_token_creation_date').data
    if token_creation_date != today_stamp:
        raise RuntimeError(
            f"access token creation date {token_creation_date} is not today {today_stamp}. "
            f"Generate a new token and update the property file."
        )

    # Load credentials
    API_KEY = props.get('access_key').data
    ACCESS_TOKEN = props.get('access_token').data

    kite = KiteConnect(api_key=API_KEY)
    kite.set_access_token(ACCESS_TOKEN)

    logger.info(f"Authenticated with Kite API")
    logger.info(f"Profile: {kite.profile()}")

    # Load opening bias
    now_ist = pd.Timestamp.now(tz='Asia/Kolkata')
    today_stamp = now_ist.strftime("%d-%m-%Y")
    today_stamp_ymd = now_ist.strftime('%Y%m%d')

    opening_bias_key = f'bias-{today_stamp_ymd}-0915-bias'
    OPENING_BIAS = None

    if opening_bias_key in props:
        OPENING_BIAS = props[opening_bias_key].data
    else:
        for key in sorted(props.keys(), reverse=True):
            if key.startswith('bias-') and today_stamp_ymd in key and key.endswith('-bias'):
                OPENING_BIAS = props[key].data
                opening_bias_key = key
                break

    if OPENING_BIAS not in ('bullish', 'bearish'):
        raise RuntimeError(
            f"opening bias not found in property file - run the bias cell first to generate it. "
            f"Expected key like 'bias-{today_stamp_ymd}-0915-bias' in property file."
        )

    # Load confidence from the matching -confidence key (same prefix as bias key)
    confidence_key = opening_bias_key.replace('-bias', '-confidence')
    OPENING_CONFIDENCE = None
    if confidence_key in props:
        OPENING_CONFIDENCE = props[confidence_key].data.strip().lower()

    if OPENING_CONFIDENCE not in ('high', 'medium', 'low'):
        logger.warning(
            f"opening confidence not found or unrecognised (key: {confidence_key}, "
            f"value: {OPENING_CONFIDENCE!r}) — defaulting to 'medium'. "
            f"Trades will be taken (requires high or medium)."
        )
        OPENING_CONFIDENCE = 'medium'

    logger.info(f"Loaded opening bias from property file: {opening_bias_key} = {OPENING_BIAS}")
    logger.info(f"Loaded opening confidence: {confidence_key} = {OPENING_CONFIDENCE}")
    logger.info(f"Loaded access token created on {token_creation_date}")

    return kite, OPENING_BIAS, OPENING_CONFIDENCE


def setup_websocket(kite):
    """Setup KiteTicker websocket"""
    global TOKENS, kws, nfo_instruments

    # Load instruments for options lookup
    logger.info(f"Loading {OPTION_EXCHANGE} instruments...")
    nfo_instruments = kite.instruments(OPTION_EXCHANGE)
    logger.info(f"Loaded {len(nfo_instruments)} {OPTION_EXCHANGE} instruments")

    # Get token for NIFTY futures
    logger.info(f"Looking for token for {TRADE_SYMBOL}")

    if TRADE_SYMBOL not in _INSTRUMENT_TOKENS:
        exchange, tradingsymbol = TRADE_SYMBOL.split(":", 1)
        for inst in kite.instruments(exchange):
            if inst["tradingsymbol"] == tradingsymbol:
                _INSTRUMENT_TOKENS[TRADE_SYMBOL] = inst["instrument_token"]
                logger.info(f"Found {TRADE_SYMBOL}: token {inst['instrument_token']}")
                break
        else:
            raise ValueError(f"{TRADE_SYMBOL} not found on {exchange}")

    TOKENS = {_INSTRUMENT_TOKENS[TRADE_SYMBOL]: TRADE_SYMBOL}
    logger.info(f"TOKENS: {TOKENS}")

    # Create KiteTicker
    logger.info(f"Creating KiteTicker for {TRADE_SYMBOL}")
    kws = KiteTicker(kite.api_key, kite.access_token)
    kws.on_ticks = on_ticks
    kws.on_connect = on_connect
    kws.on_close = on_close
    kws.on_error = on_error
    kws.on_reconnect = on_reconnect

    return kws


def signal_handler(signum, frame):
    """Handle Ctrl+C signal - gracefully stop the reactor."""
    global kws, caffeinate_process_global
    log_and_print("\nShutting down...")
    stop_position_watcher()
    if kws:
        try:
            kws.close()
            time.sleep(0.5)
        except:
            pass
    if caffeinate_process_global:
        caffeinate_process_global.terminate()
        log_and_print("Sleep prevention disabled")
    logger.info("Websocket closed by user")
    print("Exited cleanly.")

    # Stop the Twisted reactor gracefully instead of sys.exit()
    if reactor.running:
        reactor.callFromThread(reactor.stop)


def main():
    """Main entry point"""
    global kite, OPENING_BIAS, OPENING_CONFIDENCE, kws, caffeinate_process_global

    caffeinate_process_global = None
    try:
        # Install signal handler for Ctrl+C
        signal.signal(signal.SIGINT, signal_handler)

        print("Loading instruments...")
        load_instruments()

        print("Loading credentials and bias...")
        kite, OPENING_BIAS, OPENING_CONFIDENCE = load_credentials_and_bias()

        print("Setting up websocket...")
        kws = setup_websocket(kite)

        # Prevent Mac from sleeping (works even when locked)
        caffeinate_process_global = prevent_sleep()

        msg = (f"streaming {TRADE_SYMBOL} in the main thread | opening bias {OPENING_BIAS} "
               f"| confidence {OPENING_CONFIDENCE} "
               f"| candles {CANDLE_MINUTES_LIST} | trades {TRADE_MINUTES}"
               + (" | *** TRADES DISABLED (confidence low/unknown) ***" if OPENING_CONFIDENCE not in ('high', 'medium') else ""))
        log_and_print(msg, 'info')
        print(f"\nLog file: {LOG_FILE.absolute()}")
        print(f"Current time (IST): {pd.Timestamp.now(tz='Asia/Kolkata')}")
        print(f"Market hours: 09:15 - 15:30 IST")
        print(f"Websocket connection may take 5-10 seconds to establish.")
        print(f"Press Ctrl+C to stop.\n")

        print("Starting position watcher (checks every 5s for external positions)...")
        start_position_watcher(interval_seconds=5)

        logger.info("Calling kws.connect() - websocket in main thread")
        kws.connect()

    except KeyboardInterrupt:
        log_and_print("\nShutting down...")
        stop_position_watcher()
        if kws:
            try:
                kws.close()
            except:
                pass
        if caffeinate_process_global:
            caffeinate_process_global.terminate()
            log_and_print("Sleep prevention disabled")
        logger.info("Websocket closed by user")
        print("Exited cleanly.")
    except Exception as e:
        logger.error(f"Error: {type(e).__name__}: {e}")
        if caffeinate_process_global:
            caffeinate_process_global.terminate()
        raise


if __name__ == "__main__":
    main()
