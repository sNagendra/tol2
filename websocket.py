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
from pathlib import Path
import subprocess
import signal

import pandas as pd
from jproperties import Properties
from kiteconnect import KiteConnect, KiteTicker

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
DOJI_BODY_RATIO = 0.10
DOJI_WICK_RATIO = 0.50
ATR_PERIOD = 14
ATR_MULTIPLIER = 2.5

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


def trade_signal(candle, minutes=None):
    """Direction for a closed candle, or None outside the trade window."""
    minutes = minutes or CANDLE_MINUTES
    if not is_doji(candle):
        return None
    step = pd.Timedelta(minutes=minutes)
    close_time = candle["start"] + step
    if close_time.time() < TRADE_START:
        return None
    if (close_time + step).time() > TRADE_END:
        return None
    return "LONG" if OPENING_BIAS == "bullish" else "SHORT"


def close_trade(trade, price, when, reason):
    trade["exit"] = price
    trade["exit_time"] = when
    trade["exit_reason"] = reason
    key = (trade["symbol"], trade["minutes"])
    if open_trades.get(key) is trade:
        del open_trades[key]
    pnl = (price - trade["entry"]) if trade["direction"] == "LONG" else (trade["entry"] - price)
    msg = (f">>> CLOSE {trade['direction']} {trade['symbol']} {trade['minutes']}m @ {price:.2f} | "
           f"{reason} | PnL {pnl:+.2f} | {when:%H:%M}")
    log_and_print(msg, 'info')


def trail_trade(kite, trade, instrument_token, minutes):
    """Trail the stop behind the best price by ATR_MULTIPLIER * ATR using latest historical data."""
    # Fetch latest historical data to get current high/low and recalculate ATR
    historical_candles = fetch_and_aggregate_historical(kite, instrument_token, minutes)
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
            msg = (f">>> TRAIL LONG {trade['symbol']} SL -> {new_stop:.2f} "
                   f"| ATR {atr_value:.2f}")
            log_and_print(msg, 'info')
    else:
        trade["low_water"] = min(trade["low_water"], latest_candle["low"])
        new_stop = trade["low_water"] + ATR_MULTIPLIER * atr_value
        if new_stop < trade["stop"]:
            trade["stop"] = new_stop
            msg = (f">>> TRAIL SHORT {trade['symbol']} SL -> {new_stop:.2f} "
                   f"| ATR {atr_value:.2f}")
            log_and_print(msg, 'info')


def get_nearest_option(underlying_price, option_type="CE"):
    """Find nearest ATM strike and nearest expiry using cached NFO instruments."""
    try:
        # Find nearest expiry (closest to today, but not expired)
        expiries = set()
        for inst in nfo_instruments:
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
        for inst in nfo_instruments:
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



def on_candle_close(symbol, candle, minutes=None):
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

    trade = open_trades.get(key)
    if trade is not None:
        logger.debug(f"  managing open trade: {trade['direction']} @ {trade['entry']:.2f} SL {trade['stop']:.2f}")
        handler.flush()
        if trade["direction"] == "LONG":
            hit = candle["low"] <= trade["stop"]
        else:
            hit = candle["high"] >= trade["stop"]
        if hit:
            close_trade(trade, trade["stop"], close_time, "stop")
        elif (close_time + step).time() > TRADE_END:
            close_trade(trade, candle["close"], close_time, "time")
        else:
            instrument_token = _INSTRUMENT_TOKENS.get(symbol)
            trail_trade(kite, trade, instrument_token, minutes)

    if open_trades.get(key) is not None:
        logger.debug(f"  trade still open, not opening new one")
        handler.flush()
        return

    # Fetch historical data for signal generation
    instrument_token = _INSTRUMENT_TOKENS.get(symbol)
    historical_candles = fetch_and_aggregate_historical(kite, instrument_token, minutes)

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
    entry = last_historical["close"]
    stop = last_historical["low"] if OPENING_BIAS == "bullish" else last_historical["high"]
    direction = "LONG" if OPENING_BIAS == "bullish" else "SHORT"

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
        "bias": OPENING_BIAS,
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

    trades.append(trade)
    open_trades[key] = trade

    # Find nearest ATM options when trade is opened
    nearest_ce = get_nearest_option(entry, "CE")
    nearest_pe = get_nearest_option(entry, "PE")

    ce_str = f" | Nearest CE: {nearest_ce['strike']:.0f} ({nearest_ce['distance']:.2f} away, {nearest_ce['tradingsymbol']})" if nearest_ce else ""
    pe_str = f" | Nearest PE: {nearest_pe['strike']:.0f} ({nearest_pe['distance']:.2f} away, {nearest_pe['tradingsymbol']})" if nearest_pe else ""

    atr_text = f" | ATR {trade['atr']:.2f}" if trade["atr"] else ""
    msg = (f">>> OPEN {direction} {symbol} @ {entry:.2f} | SL {stop:.2f}{atr_text}{msg_trail} | "
           f"{minutes}m doji {last_historical['start']:%H:%M}-{close_time_check:%H:%M} | bias {OPENING_BIAS}{ce_str}{pe_str}")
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
    """Load API credentials and opening bias from property file"""
    global kite, OPENING_BIAS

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

    logger.info(f"Loaded opening bias from property file: {opening_bias_key} = {OPENING_BIAS}")
    logger.info(f"Loaded access token created on {token_creation_date}")

    return kite, OPENING_BIAS


def setup_websocket(kite):
    """Setup KiteTicker websocket"""
    global TOKENS, kws, nfo_instruments

    # Load NFO instruments for options lookup
    logger.info(f"Loading NFO instruments...")
    nfo_instruments = kite.instruments("NFO")
    logger.info(f"Loaded {len(nfo_instruments)} NFO instruments")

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
    """Handle Ctrl+C signal."""
    global kws, caffeinate_process_global
    log_and_print("\nShutting down...")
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
    sys.exit(0)


def main():
    """Main entry point"""
    global kite, OPENING_BIAS, kws, caffeinate_process_global

    caffeinate_process_global = None
    try:
        # Install signal handler for Ctrl+C
        signal.signal(signal.SIGINT, signal_handler)

        print("Loading instruments...")
        load_instruments()

        print("Loading credentials and bias...")
        kite, OPENING_BIAS = load_credentials_and_bias()

        print("Setting up websocket...")
        kws = setup_websocket(kite)

        # Prevent Mac from sleeping (works even when locked)
        caffeinate_process_global = prevent_sleep()

        msg = (f"streaming {TRADE_SYMBOL} in the main thread | opening bias {OPENING_BIAS} "
               f"| candles {CANDLE_MINUTES_LIST} | trades {TRADE_MINUTES}")
        log_and_print(msg, 'info')
        print(f"\nLog file: {LOG_FILE.absolute()}")
        print(f"Current time (IST): {pd.Timestamp.now(tz='Asia/Kolkata')}")
        print(f"Market hours: 09:15 - 15:30 IST")
        print(f"Websocket connection may take 5-10 seconds to establish.")
        print(f"Press Ctrl+C to stop.\n")

        logger.info("Calling kws.connect() - websocket in main thread")
        kws.connect()

    except KeyboardInterrupt:
        log_and_print("\nShutting down...")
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
