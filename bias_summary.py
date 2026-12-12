"""Candle summaries (NIFTY + India VIX, CPR, MA200) for the bias notebook, and the
LLM prompt built from them.

Use from a notebook or script:
    import bias_summary
    bias_summary.configure(kite)          # authenticated KiteConnect
    prev, cur, legend = bias_summary.build(date, interval='15minute', current_time=t)
    msg = bias_summary.build_bias_message(prev, cur, legend, candle_dt, '15minute')
"""

# === NIFTY + India VIX: previous candle / current candle, CPR and VIX summaries ===
import datetime
import json
import re
import threading

import pandas as pd
from jproperties import Properties

INSTRUMENTS = {
    "NIFTY":     "NSE:NIFTY 50",
    "INDIA VIX": "NSE:INDIA VIX",
}

INTERVAL_MINUTES = {
    "minute":    1,
    "3minute":   3,
    "5minute":   5,
    "10minute":  10,
    "15minute":  15,
    "30minute":  30,
    "60minute":  60,
}

# moving-average period shown in the candle summary (close-based SMA)
MA_PERIOD = 200

# Kite historical-data lookback limits (calendar days) per interval
KITE_MAX_LOOKBACK = {
    "minute":   60,
    "3minute":  100,
    "5minute":  100,
    "10minute": 100,
    "15minute": 200,
    "30minute": 200,
    "60minute": 400,
    "day":      2000,
}

# caches so one session can be reused across many build() calls
_INSTRUMENT_TOKENS = {}
_CANDLE_CACHE = {}

kite = None   # set by configure()


def configure(kite_client):
    """Give build() the authenticated KiteConnect client."""
    global kite
    kite = kite_client


def build(current_session, instrument: str = INSTRUMENTS["NIFTY"],
          vix: str = INSTRUMENTS["INDIA VIX"], interval: str = "5minute",
          current_time=None, verbose: bool = True):
    """Build OHLC + CPR + VIX summaries for `current_session`.

    `instrument` is the Kite symbol to summarise (default NIFTY, "NSE:NIFTY 50");
    `vix` is the volatility index shown alongside it (default "NSE:INDIA VIX").

    `interval` is a Kite interval (default "5minute"). `current_time` is the
    clock used to pick the latest completed candle; it defaults to the current
    IST clock.
    `verbose=False` silences the debug print and the per-symbol candle dumps.

    Returns (previous_summary, current_summary, legend); the previous candle
    is the completed candle immediately before the current one. The fetched
    frames and the resolved session are left on `build.frames` and
    `build.session_day` for callers that need to iterate the candles.
    """
    if not kite.access_token:
        raise RuntimeError("Kite is not authenticated - run the login/session cells first")

    def as_date(value):
        return None if value is None else pd.Timestamp(value).date()

    def resolve_token(symbol: str) -> int:
        if symbol not in _INSTRUMENT_TOKENS:
            exchange, tradingsymbol = symbol.split(":", 1)
            for inst in kite.instruments(exchange):
                if inst["tradingsymbol"] == tradingsymbol:
                    _INSTRUMENT_TOKENS[symbol] = inst["instrument_token"]
                    break
            else:
                raise ValueError(f"{symbol} not found on {exchange}")
        return _INSTRUMENT_TOKENS[symbol]

    current_day = as_date(current_session)

    # clock used for "latest completed candle"; defaults to the current IST clock
    if current_time is None:
        clock = pd.Timestamp.now(tz="Asia/Kolkata").time()
    elif isinstance(current_time, datetime.time):
        clock = current_time
    else:
        clock = pd.Timestamp(current_time).time()
    now_ist = pd.Timestamp(datetime.datetime.combine(current_day, clock), tz="Asia/Kolkata")
    today = now_ist.date()

    # fetch enough history for the 200-period MA (plus a buffer), widened
    # if current_session is older; capped to what Kite serves per interval
    minutes = INTERVAL_MINUTES.get(interval)
    if minutes:
        bars_per_day = max(1, 375 // minutes)      # 09:15-15:30 = 375 min
        trading_days = (MA_PERIOD + bars_per_day - 1) // bars_per_day
    else:
        trading_days = MA_PERIOD
    lookback_days = (trading_days * 7 + 4) // 5 + 10
    window_start = today - datetime.timedelta(days=max(10, lookback_days))
    if current_day < window_start:
        window_start = current_day
    window_start = max(
        window_start,
        today - datetime.timedelta(days=KITE_MAX_LOOKBACK.get(interval, 100)),
    )

    is_past_session = today < pd.Timestamp.now(tz="Asia/Kolkata").date()

    def fetch_candles(symbol: str) -> pd.DataFrame:
        # a finished session is fetched once and reused for every clock;
        # a live session is refetched when the minute changes
        stamp = "final" if is_past_session else now_ist.strftime("%Y%m%d%H%M")
        key = (symbol, interval, window_start, today, stamp)
        if key in _CANDLE_CACHE:
            return _CANDLE_CACHE[key]

        # pull a finished session to its close so any clock sees the whole day
        if is_past_session:
            to_dt = datetime.datetime.combine(today, datetime.time(23, 59, 59))
        else:
            to_dt = now_ist.tz_localize(None).to_pydatetime()

        # NOTE: pass datetimes, not dates - a bare date is read as 00:00:00
        # and Kite then returns nothing from the current day.
        candles = kite.historical_data(
            resolve_token(symbol),
            datetime.datetime.combine(window_start, datetime.time.min),
            to_dt,
            interval,
        )
        if candles:
            frame = pd.DataFrame(candles)
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame.set_index("date").sort_index()
        else:
            frame = pd.DataFrame()
        _CANDLE_CACHE[key] = frame
        return frame

    # keep only completed candles: a bar is kept when it has fully closed
    # (bar start + interval <= clock), so a still-forming bar is dropped
    def completed_only(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        boundary = now_ist
        if frame.index.tz is None:      # naive Kite frames: IST wall clock
            boundary = boundary.tz_localize(None)
        else:
            boundary = boundary.tz_convert(frame.index.tz)
        bar = pd.Timedelta(minutes=minutes) if minutes else pd.Timedelta(days=1)
        return frame[frame.index + bar <= boundary]

    frames = {}
    for symbol in (instrument, vix):
        frame = completed_only(fetch_candles(symbol)).copy()
        frame["ma200"] = frame["close"].rolling(MA_PERIOD, min_periods=MA_PERIOD).mean()
        frames[symbol] = frame
    session_dates = sorted({ts.date() for frame in frames.values() for ts in frame.index})

    # holiday / pre-market: requested session may have no candles yet, so use
    # the most recent session with data at or before it
    if current_day not in session_dates:
        available = [d for d in session_dates if d <= current_day]
        if available:
            current_day = available[-1]

    if verbose:
        _main = frames[instrument]
        print(f"[debug] instrument={instrument} interval={interval} as_of={now_ist} session={current_day} "
              f"last_bar={_main.index[-1] if not _main.empty else None}")

    def daily_cpr(session_df: pd.DataFrame) -> dict:
        """Central Pivot Range from a session's H/L/C."""
        high = session_df["high"].max()
        low = session_df["low"].min()
        close = session_df["close"].iloc[-1]
        pivot = (high + low + close) / 3
        bc = (high + low) / 2
        tc = 2 * pivot - bc
        if tc < bc:
            tc, bc = bc, tc
        return {"high": high, "low": low, "close": close, "pivot": pivot, "tc": tc, "bc": bc}

    def cpr_for(symbol: str, day):
        if day is None or frames[symbol].empty:
            return None
        session_df = frames[symbol][frames[symbol].index.date == day]
        return daily_cpr(session_df) if not session_df.empty else None

    def cpr_text(cpr) -> str:
        return "n/a" if cpr is None else f"P:{cpr['pivot']:.2f} TC:{cpr['tc']:.2f} BC:{cpr['bc']:.2f}"

    def current_candle_for(symbol: str):
        """Latest completed candle of `current_session`."""
        frame = frames[symbol]
        if frame.empty:
            return None
        session_df = frame[frame.index.date == current_day]
        return session_df.iloc[-1] if not session_df.empty else None

    def previous_candle_for(symbol: str):
        """The completed candle immediately before the current candle."""
        frame = frames[symbol]
        if frame.empty:
            return None
        current_row = current_candle_for(symbol)
        rows = frame[frame.index < current_row.name] if current_row is not None else frame
        return rows.iloc[-1] if not rows.empty else None

    def show_row(symbol: str, label: str, row) -> None:
        if row is None:
            print(f"{symbol} | {label}: n/a")
            return
        print(f"{symbol} | {label}: {row.name}")
        print(f"  Open  : {row['open']:.2f}")
        print(f"  High  : {row['high']:.2f}")
        print(f"  Low   : {row['low']:.2f}")
        print(f"  Close : {row['close']:.2f}")
        print(f"  Volume: {row['volume']}")
        ma200 = row.get("ma200")
        ma200_text = "n/a" if pd.isna(ma200) else f"{ma200:.2f}"
        print(f"  MA200 : {ma200_text}")

    main_symbol, vix_symbol = instrument, vix

    main_previous = previous_candle_for(main_symbol)
    vix_previous = previous_candle_for(vix_symbol)
    main_current = current_candle_for(main_symbol)
    vix_current = current_candle_for(vix_symbol)

    if verbose:
        show_row(main_symbol, "previous candle", main_previous)
        show_row(vix_symbol, "previous candle", vix_previous)

        print()

        show_row(main_symbol, "current candle", main_current)
        show_row(vix_symbol, "current candle", vix_current)

        print()

    # CPR active for a session comes from the session's daily OHLC before it.
    def session_before(day):
        earlier = [d for d in session_dates if d < day]
        return earlier[-1] if earlier else day - datetime.timedelta(days=1)

    previous_cpr = cpr_for(
        main_symbol,
        session_before(main_previous.name.date()) if main_previous is not None else None,
    )
    current_cpr = cpr_for(main_symbol, session_before(current_day))

    def candle_summary(label: str, row, vix_row, cpr) -> str:
        stamp = "n/a" if row is None else row.name
        ohlc = ("O:n/a H:n/a L:n/a C:n/a" if row is None else
                f"O:{row['open']:.2f} H:{row['high']:.2f} L:{row['low']:.2f} C:{row['close']:.2f}")
        vix_close = "n/a" if vix_row is None else f"{vix_row['close']:.2f}"
        ma200 = "n/a" if row is None or pd.isna(row.get("ma200")) else f"{row['ma200']:.2f}"
        return f"{label} {stamp} | {ohlc} | CPR {cpr_text(cpr)} | VIX:{vix_close} | MA200:{ma200}"

    previous_summary = candle_summary("previous candle", main_previous, vix_previous, previous_cpr)
    current_summary = candle_summary("current candle", main_current, vix_current, current_cpr)

    legend = ("O/H/L/C = Open/High/Low/Close | "
              "CPR: P = pivot, TC = top central, BC = bottom central | "
              "VIX = India VIX close at the same candle | "
              f"MA200 = {MA_PERIOD}-period moving average of close")

    build.session_day = current_day
    build.frames = frames

    return previous_summary, current_summary, legend


# previous_summary, current_summary, legend = build(datetime.date.today()  - datetime.timedelta(days=4),interval=interval,current_time=datetime.time(9, 35))

# print(previous_summary)
# print(current_summary)
# print(legend)


# === LLM message: form the bias prompt string from the candle summaries ===

def build_bias_message(previous_summary: str, current_summary: str, legend: str,
                       candle_dt, interval: str = "15minute") -> str:
    """Return the user-message string asking the LLM for the bias of one candle.

    previous_summary, current_summary and legend are the first two and third
    outputs of build(); candle_dt is the completed candle the bias refers to.
    """
    return (
        'give bias in JSON format with following attributes '
        '{datetime:current candle datetime, bias(bullish/bearish), confidence(high/medium/low),options_trading=(suitable/not suitable), reason} '
        f'for the last completed candle at {candle_dt} with interval {interval}, '
        f'data: previous candle, CPR, vix: {previous_summary} , '
        f'current candle, CPR, vix: {current_summary} , {legend}'
        f' .consider also width of cpr'
    )


# ── opening bias: property-file store and Ollama call ───────────────────────────────────────
# Keys: bias-<YYYYMMDD-HHMM>-<NAME>-{bias,confidence,response}, e.g. bias-20261211-0915-NIFTY50-bias

PROPERTY_FILE = 'property'          # relative to the process working directory (same file as Kite keys)
SYSTEM_PROMPT = 'You are a concise intraday trading assistant.'
_property_lock = threading.Lock()


def bias_key(name):
    """Instrument part of the property keys: 'NIFTY 50' -> 'NIFTY50', 'BANK NIFTY' -> 'BANKNIFTY'."""
    return re.sub(r'[^A-Za-z0-9]', '', name).upper()


def parse_bias(text):
    """Return (bias, confidence) from a model reply; bias is '' unless bullish/bearish."""
    cleaned = re.sub(r'^```(?:json)?\s*\n?', '', text.strip())
    cleaned = re.sub(r'\n?```\s*$', '', cleaned).strip()
    try:
        data = json.loads(cleaned)
    except ValueError:
        return '', ''
    bias = str(data.get('bias', '')).strip().lower()
    confidence = str(data.get('confidence', '')).strip().lower() or 'unknown'
    return (bias if bias in ('bullish', 'bearish') else ''), confidence


def load_stored_bias(stamp, key):
    """Stored bias for this candle and name, or None if the property file has none."""
    with _property_lock:
        cfg = Properties()
        with open(PROPERTY_FILE, 'rb') as f:
            cfg.load(f)
    prefix = f'bias-{stamp}-{key}'
    bias = cfg.get(f'{prefix}-bias')
    if bias is None or bias.data not in ('bullish', 'bearish'):
        return None
    conf = cfg.get(f'{prefix}-confidence')
    resp = cfg.get(f'{prefix}-response')
    return {'bias': bias.data,
            'confidence': conf.data if conf is not None else 'unknown',
            'response': resp.data if resp is not None else ''}


def store_bias(stamp, key, bias, confidence, response):
    """Write bias-<stamp>-<key>-{bias,confidence,response} into the property file."""
    with _property_lock:
        cfg = Properties()
        with open(PROPERTY_FILE, 'rb') as f:
            cfg.load(f)
        prefix = f'bias-{stamp}-{key}'
        cfg[f'{prefix}-bias'] = bias
        cfg[f'{prefix}-confidence'] = confidence
        cfg[f'{prefix}-response'] = response
        with open(PROPERTY_FILE, 'wb') as f:
            cfg.store(f, encoding='utf-8')


def make_ollama_client(host):
    """Ollama client for `host`. A separate function so tests can mock the LLM call.
    The `ollama` package is imported here, not at module load, so this module imports
    without it (only the Ollama call needs it)."""
    from ollama import Client
    return Client(host=host)


def opening_bias(name, instrument, day, clock, interval, ollama_host, ollama_model):
    """Opening bias for one instrument at `clock` on `day`.

    Reuses the property-file value for the same candle and name if there is one; otherwise
    asks Ollama and stores a bullish/bearish reply. Never raises for Ollama or property
    problems: those are reported in the result, so callers can always send something.

    Returns a dict with: error (str or None, e.g. no completed candle), candle_dt, prompt,
    reply, source ('loaded from property' | 'called Ollama'), bias, confidence, key, stamp,
    stored (bool), warnings (list of str).
    Raises only if the candle summary itself fails (build()).
    """
    warnings = []
    prev, cur, legend = build(day, instrument=instrument, interval=interval,
                              current_time=clock, verbose=False)
    frame = build.frames[instrument]
    session = frame[frame.index.date == build.session_day]
    if session.empty:
        return {'error': 'no completed candle yet', 'candle_dt': None, 'prompt': None, 'reply': None,
                'source': None, 'bias': '', 'confidence': '', 'key': None, 'stamp': None,
                'stored': False, 'warnings': warnings}

    candle_dt = session.index[-1]
    prompt = build_bias_message(prev, cur, legend, candle_dt, interval)
    key = bias_key(name)
    stamp = candle_dt.strftime('%Y%m%d-%H%M')
    result = {'error': None, 'candle_dt': candle_dt, 'prompt': prompt, 'key': key, 'stamp': stamp,
              'stored': False, 'warnings': warnings}

    try:
        stored = load_stored_bias(stamp, key)
    except Exception as e:
        stored = None
        warnings.append(f"reading property failed: {type(e).__name__}: {e}")

    if stored:
        result.update(source='loaded from property', reply=stored['response'],
                      bias=stored['bias'], confidence=stored['confidence'])
        return result

    result.update(source='called Ollama', bias='', confidence='')
    try:
        response = make_ollama_client(ollama_host).chat(
            model=ollama_model,
            messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                      {'role': 'user', 'content': prompt}],
            options={'num_ctx': 8192})
        reply = response.message.content
    except Exception as e:
        result.update(reply=f"Ollama call failed: {type(e).__name__}: {e}")
        warnings.append(result['reply'])
        return result

    bias, confidence = parse_bias(reply)
    result.update(reply=reply, bias=bias, confidence=confidence)
    if bias:
        try:
            store_bias(stamp, key, bias, confidence, reply)
            result['stored'] = True
        except Exception as e:
            warnings.append(f"storing in property failed: {type(e).__name__}: {e}")
    return result
