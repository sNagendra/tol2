#!/usr/bin/env python3
"""
NFO (NSE F&O) and BFO (BSE F&O) Options Trade Tracker
Polls kite.positions() every 5 seconds to auto-detect open option positions on NFO
(index and stock options: NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, and stock options)
and BFO (SENSEX, BANKEX), and trails the stop loss using ATR on the option's own OHLC candles.

Trail logic:
  Phase 1 - candle stop: SL = low of last closed candle (long) / high (short)
  Phase 2 - ATR trail: SL = best_LTP - (ATR_MULTIPLIER * ATR) for long
                       SL = best_LTP + (ATR_MULTIPLIER * ATR) for short
             ATR is recalculated from option candles on each poll.
             SL only ever moves in the trade's favour.

Usage:
  python nfo_tracker.py                        # 5m candles, ATR multiplier 2.5
  python nfo_tracker.py --tf 3 --atr-mult 2.0

Run from the directory containing `property` and `instruments.csv`.
Runtime input (stdin, while running):
  '<tf>'        sets timeframe for all positions   (e.g. 3)
  'p<N> <tf>'   sets timeframe for one position    (e.g. p2 10)
"""

import argparse
import datetime
import logging
import logging.handlers
import os
import queue
import shutil
from collections import deque
import signal
import subprocess
import sys
import threading
import time

import pandas as pd
import requests
from jproperties import Properties
from kiteconnect import KiteConnect

import bias_summary


POLL_INTERVAL = 5       # seconds between position polls
POLL_START    = datetime.time(9, 15)    # NSE F&O session (IST): 09:15 - 15:30
POLL_END      = datetime.time(15, 30)
NFO_EXCHANGE  = 'NFO'   # NSE F&O options (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, stock options)
BFO_EXCHANGE  = 'BFO'   # BSE F&O options (SENSEX, BANKEX)
BIAS_INTERVAL = '15minute'   # candle interval for the bias summary (as in bias.ipynb)
OPENING_BIAS_TIME = datetime.time(9, 30, 35)   # the 09:15 candle has closed by now
OPENING_BIAS_DEADLINE = datetime.time(23, 59, 59)   # no opening call after this time
# instruments the opening bias is computed for: (label used in messages, Kite symbol)
OPENING_BIAS_INSTRUMENTS = [
    ('NIFTY 50', 'NSE:NIFTY 50'),
    ('BANK NIFTY', 'NSE:NIFTY BANK'),
    ('SENSEX', 'BSE:SENSEX'),
]
OLLAMA_HOST  = 'http://localhost:11434'   # local Ollama server
OLLAMA_MODEL = 'qwen3.5:latest'
# Telegram token and chat id are read from the `property` file (telegram_token, telegram_chat_id)
TELEGRAM_TOKEN   = ''
TELEGRAM_CHAT_ID = ''
TRACKED_EXCHANGES = (NFO_EXCHANGE, BFO_EXCHANGE)
ATR_PERIOD    = 14
ATR_LOOKBACK_DAYS = 5   # pre-entry option history used to seed ATR immediately

# Kite native historical intervals keyed by minutes
KITE_INTERVALS = {1: 'minute', 3: '3minute', 5: '5minute', 10: '10minute',
                  15: '15minute', 30: '30minute', 60: '60minute'}


# ── helpers ───────────────────────────────────────────────────────────────────

def ts():
    return datetime.datetime.now().strftime('%H:%M:%S')


# every log line is also written to nfo_tracker.log (in the directory the tracker runs from).
# The file rotates at midnight and keeps 7 old days, so logs are kept for about one week.
LOG_FILE = 'nfo_tracker.log'
_file_logger = logging.getLogger('nfo_tracker.file')
_file_logger.setLevel(logging.INFO)
_file_logger.propagate = False
_file_handler = logging.handlers.TimedRotatingFileHandler(
    LOG_FILE, when='midnight', backupCount=7, encoding='utf-8', delay=True)
_file_handler.setFormatter(logging.Formatter('%(asctime)s %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
_file_logger.addHandler(_file_handler)


def p(msg):
    line = f"[{ts()}] {msg}"
    print(line, flush=True)
    _file_logger.info(msg)
    if 'ERR' in msg:
        _recent_errors.append(line)


# ── status shared with the Telegram poller (written by main loop, read by poller) ──────────

_status_lock = threading.Lock()
_status = {'started': None, 'in_window': None, 'last_loop': None,
           'trades': [], 'bias_days': []}
_recent_errors = deque(maxlen=10)


def update_status(trades, in_window, bias_days):
    """Called from the main loop each iteration to publish a snapshot for 'status' replies."""
    lines = []
    for t in trades.values():
        ltp = f"{t.last_ltp:.2f}" if getattr(t, 'last_ltp', None) is not None else 'n/a'
        sl = f"{t.sl:.2f}" if t.sl is not None else 'n/a'
        best = f"{t.best:.2f}" if t.best is not None else 'n/a'
        atr = f"{t.atr:.2f}" if t.atr is not None else 'n/a'
        lines.append(f"{t.label}  qty {t.qty}  entry {t.entry:.2f}  LTP {ltp}  "
                     f"SL {sl}  best {best}  ATR {atr}  tf {t.tf_minutes}m")
    with _status_lock:
        _status['in_window'] = in_window
        _status['last_loop'] = pd.Timestamp.now(tz='Asia/Kolkata')
        _status['trades'] = lines
        _status['bias_days'] = sorted(str(d) for d in bias_days)


def build_status_text():
    with _status_lock:
        snap = dict(_status)
        snap['trades'] = list(_status['trades'])
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    started = snap['started'].strftime('%Y-%m-%d %H:%M:%S') if snap['started'] else 'n/a'
    last = snap['last_loop'].strftime('%H:%M:%S') if snap['last_loop'] else 'n/a'
    window = 'n/a' if snap['in_window'] is None else (
        f"open ({POLL_START:%H:%M}-{POLL_END:%H:%M})" if snap['in_window'] else 'paused (outside window)')
    lines = [f"Status at {now:%Y-%m-%d %H:%M:%S} IST",
             f"Started: {started}",
             f"Polling: {window}  |  last loop {last}",
             "Open trades:"]
    lines += [f"  {t}" for t in snap['trades']] or ["  (none)"]
    lines.append(f"Opening bias done: {', '.join(snap['bias_days']) or 'not yet'}")
    errors = list(_recent_errors)[-5:]
    lines.append("Recent errors:")
    lines += [f"  {e}" for e in errors] or ["  (none)"]
    return '\n'.join(lines)


# dates on which the opening bias call has run (shared by the worker thread and main)
opening_bias_days = set()


def run_scheduled_bias():
    """Fire the opening bias once per day, at the first check at or after OPENING_BIAS_TIME."""
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    if (OPENING_BIAS_TIME <= now.time() < OPENING_BIAS_DEADLINE
            and now.date() not in opening_bias_days):
        opening_bias_days.add(now.date())
        opening_bias_call(now.date())


def telegram_worker():
    """Single background thread for everything Telegram-related: fires the opening bias
    at OPENING_BIAS_TIME, and answers 'status' from the configured chat (long polling).
    Runs even when Telegram is not configured, so the opening bias still happens."""
    base = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates"
    offset = None
    p("TELEGRAM    worker thread started")
    while True:
        try:
            run_scheduled_bias()
        except Exception as e:
            p(f"BIAS ERR   scheduled bias {type(e).__name__}: {e}")

        if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
            time.sleep(10)
            continue
        try:
            params = {'timeout': 10}   # short long-poll so the bias schedule is checked often
            if offset is not None:
                params['offset'] = offset
            r = requests.get(base, params=params, timeout=20)
            r.raise_for_status()
            for upd in r.json().get('result', []):
                offset = upd['update_id'] + 1
                msg = upd.get('message') or {}
                if str(msg.get('chat', {}).get('id')) != str(TELEGRAM_CHAT_ID):
                    continue   # only answer the configured chat
                text = (msg.get('text') or '').strip().lower()
                if 'status' in text:
                    send_telegram(build_status_text())
        except requests.RequestException as e:
            p(f"TELEGRAM ERR  status poll {type(e).__name__} (token not shown)")
            time.sleep(5)
        except Exception as e:
            p(f"TELEGRAM ERR  status poll {type(e).__name__}: {e}")
            time.sleep(5)


def load_credentials():
    global TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
    props = Properties()
    with open('property', 'rb') as f:
        props.load(f)

    today_stamp = datetime.date.today().strftime("%d-%m-%Y")
    token_creation_date = props.get('access_token_creation_date').data
    if token_creation_date != today_stamp:
        raise RuntimeError(
            f"Access token created on {token_creation_date}, not today {today_stamp}. "
            f"Generate a fresh token."
        )

    kite = KiteConnect(api_key=props.get('access_key').data)
    kite.set_access_token(props.get('access_token').data)
    # optional: Telegram is off when either value is missing
    TELEGRAM_TOKEN = props.get('telegram_token').data if props.get('telegram_token') else ''
    TELEGRAM_CHAT_ID = props.get('telegram_chat_id').data if props.get('telegram_chat_id') else ''
    return kite


def resolve_token(kite, tradingsymbol, exchange):
    """Return instrument_token for a symbol on NFO or BFO via instruments.csv, or live API fallback."""
    try:
        df = pd.read_csv('instruments.csv', dtype=str)
        row = df[(df['exchange'] == exchange) & (df['tradingsymbol'] == tradingsymbol)]
        if not row.empty:
            return int(row.iloc[0]['instrument_token'])
    except Exception:
        pass
    # fallback: search live instruments on that exchange
    for inst in kite.instruments(exchange):
        if inst['tradingsymbol'] == tradingsymbol:
            return inst['instrument_token']
    raise ValueError(f"Cannot resolve token for {tradingsymbol} on {exchange}")


# ── ATR calculation ───────────────────────────────────────────────────────────

def _true_range(high, low, prev_close):
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def wilder_atr(candles, period=ATR_PERIOD):
    """Wilder's smoothed ATR. candles is a list of dicts with high/low/close."""
    if len(candles) < period:
        return None
    trs, prev_close = [], None
    for c in candles:
        trs.append(_true_range(c['high'], c['low'], prev_close))
        prev_close = c['close']
    value = sum(trs[:period]) / period
    for tr in trs[period:]:
        value = ((period - 1) * value + tr) / period
    return value


def fetch_option_candles(kite, instrument_token, tf_minutes, from_time):
    """Fetch OHLC candles at the ATR timeframe directly from Kite, starting at from_time.

    Uses Kite's native interval matching tf_minutes so the lookback and the ATR
    use the same bars. Falls back to 1-min bars resampled to tf_minutes when Kite
    has no native interval for that timeframe.
    """
    now = pd.Timestamp.now(tz='Asia/Kolkata')
    from_date = from_time.date()
    to_date = now.date()

    interval = KITE_INTERVALS.get(tf_minutes)
    raw = kite.historical_data(instrument_token, from_date, to_date,
                               interval or 'minute', continuous=False, oi=False)
    if not raw:
        return []

    df = pd.DataFrame(raw)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)

    if interval is None:
        df = df.resample(f'{tf_minutes}min').agg(
            {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}
        ).dropna()

    return [
        {'date': when, 'open': r['open'], 'high': r['high'], 'low': r['low'], 'close': r['close']}
        for when, r in df.iterrows()
    ]


def last_closed_candle(candles, tf_minutes, now):
    """Most recent candle whose bar has fully closed by `now`, or None."""
    closed = []
    for c in candles:
        start = c['date']
        if start.tzinfo is None:
            start = start.tz_localize('Asia/Kolkata')
        if start + pd.Timedelta(minutes=tf_minutes) <= now:
            closed.append(c)
    return closed[-1] if closed else None


# ── per-trade state ───────────────────────────────────────────────────────────

class Trade:
    def __init__(self, alias, symbol, token, entry, qty, tf_minutes, atr_mult, exchange, product):
        self.alias      = alias          # short name p1, p2, ... used for per-position input
        self.label      = f"{alias} {symbol}"
        self.symbol     = symbol
        self.token      = token
        self.entry      = entry
        self.qty        = qty
        self.tf_minutes = tf_minutes
        self.atr_mult   = atr_mult
        self.exchange   = exchange
        self.product    = product
        self.entry_time = pd.Timestamp.now(tz='Asia/Kolkata')
        self.is_long    = qty > 0
        self.sl         = None          # set by the first candle-stop or ATR-trail calculation
        self.best       = None          # best LTP seen (high for long, low for short); set on first tick
        self.atr        = None
        self.candle_level = None        # low (long) / high (short) of last closed candle
        self.calc_tf      = None        # timeframe the ATR was last calculated on
        self.next_calc    = None        # time the forming candle closes; next ATR calc then
        self.last_ltp   = entry
        self.stopped    = False
        p(f"TRACKING   {self.label}  entry {entry:.2f}  qty {qty}  "
          f"tf {tf_minutes}m  ATR×{atr_mult}")

    def refresh_atr(self, kite):
        # Recalculate only when the timeframe changed, on the first call, or once the
        # candle that was forming at the last calculation has closed. Between closes the
        # stored ATR and candle level are reused.
        now = pd.Timestamp.now(tz='Asia/Kolkata')
        if self.calc_tf == self.tf_minutes and self.next_calc is not None and now < self.next_calc:
            return

        # Use all available option history (up to ATR_LOOKBACK_DAYS before entry), not just post-entry bars
        lookback_start = self.entry_time - pd.Timedelta(days=ATR_LOOKBACK_DAYS)
        candles = fetch_option_candles(kite, self.token, self.tf_minutes, lookback_start)
        self.calc_tf = self.tf_minutes
        if candles:
            last_start = candles[-1]['date']
            if last_start.tzinfo is None:
                last_start = last_start.tz_localize('Asia/Kolkata')
            # the last bar returned is the forming one; it closes at this time
            self.next_calc = last_start + pd.Timedelta(minutes=self.tf_minutes)

        if len(candles) < ATR_PERIOD:
            p(f"ATR        {self.label}  only {len(candles)} candles available, need {ATR_PERIOD} — waiting")
            return
        self.atr = wilder_atr(candles)

    def _tighter(self, new_sl):
        """True if new_sl is a stop the trade may move to (only ever in its favour)."""
        if self.sl is None:
            return True
        return new_sl > self.sl if self.is_long else new_sl < self.sl

    def update(self, ltp, kite):
        if self.stopped:
            return
        self.last_ltp = ltp

        self.refresh_atr(kite)

        have_atr = self.atr is not None and self.atr > 0
        if not have_atr and self.sl is None:
            # nothing to trail or stop against yet
            p(f"status     {self.label}  LTP {ltp:.2f}  ATR unavailable")
            return

        changed = False

        # Phase 1: initial stop at ATR distance from entry — entry - ATR_MULTIPLIER * ATR (long)
        # or entry + ATR_MULTIPLIER * ATR (short). Only ever moves in the trade's favour.
        if have_atr:
            entry_dist = round(self.atr_mult * self.atr, 2)
            entry_sl = round(self.entry - entry_dist, 2) if self.is_long else round(self.entry + entry_dist, 2)
            if self._tighter(entry_sl):
                self.sl = entry_sl
                changed = True
                p(f"ENTRY SL   {self.label}  LTP {ltp:.2f}  entry {self.entry:.2f}  "
                  f"ATR {self.atr:.2f}  SL -> {self.sl:.2f}")

        # Phase 2: ATR trail from best price seen. The best price and the existing SL
        # always carry over, so a tf change or a temporarily short candle history never
        # resets the trail; if ATR is unavailable this poll, only the trail step is skipped.
        # The first price seen by the tracker is the starting best price, so the ATR trail
        # is anchored to the first tracked price rather than the entry price.
        if self.best is None:
            self.best = ltp
        if self.is_long:
            self.best = max(self.best, ltp)
        else:
            self.best = min(self.best, ltp)

        trail_dist = None
        if have_atr:
            trail_dist = round(self.atr_mult * self.atr, 2)
            atr_sl = round(self.best - trail_dist, 2) if self.is_long else round(self.best + trail_dist, 2)
            if self._tighter(atr_sl):
                self.sl = atr_sl
                changed = True
                p(f"TRAIL      {self.label}  LTP {ltp:.2f}  best {self.best:.2f}  "
                  f"ATR {self.atr:.2f}  SL -> {self.sl:.2f}")

        # Stopped out?
        hit = ltp <= self.sl if self.is_long else ltp >= self.sl
        if hit:
            self.stopped = True
            pnl = (ltp - self.entry) * self.qty
            p(f"STOPPED    {self.label}  LTP {ltp:.2f}  SL {self.sl:.2f}  PnL {pnl:+.2f}  "
              f"placing exit order...")
            place_exit_order(kite, self)
            return

        if not changed:
            atr_txt = f"{self.atr:.2f}" if have_atr else "n/a"
            trail_txt = f"{trail_dist:.2f}" if have_atr else "n/a"
            p(f"status     {self.label}  LTP {ltp:.2f}  entry {self.entry:.2f}  SL {self.sl:.2f}  "
              f"best {self.best:.2f}  ATR {atr_txt}  "
              f"tf {self.tf_minutes}m  trail {trail_txt}  qty {self.qty}")


# ── order placement ───────────────────────────────────────────────────────────

def place_exit_order(kite, trade):
    """Place a limit order at last LTP to exit an option position.

    qty > 0 means long  -> exit is SELL
    qty < 0 means short -> exit is BUY
    """
    try:
        txn = kite.TRANSACTION_TYPE_SELL if trade.qty > 0 else kite.TRANSACTION_TYPE_BUY
        order_id = kite.place_order(
            variety=kite.VARIETY_REGULAR,
            exchange=trade.exchange,
            tradingsymbol=trade.symbol,
            transaction_type=txn,
            quantity=abs(trade.qty),
            product=trade.product,
            order_type=kite.ORDER_TYPE_LIMIT,
            price=trade.last_ltp,
        )
        p(f"ORDER      {trade.label}  {txn} {abs(trade.qty)} @ {trade.last_ltp:.2f}  "
          f"order_id {order_id}")
        if txn == kite.TRANSACTION_TYPE_SELL:
            with _exit_lock:
                _exit_orders[order_id] = {'label': trade.label, 'symbol': trade.symbol,
                                          'exchange': trade.exchange, 'price': trade.last_ltp}
    except Exception as e:
        p(f"ORDER ERR  {trade.label}  {type(e).__name__}: {e}  — exit manually")


# ── exit order watcher ────────────────────────────────────────────────────────
# Runs in its own thread, every EXIT_WATCH_INTERVAL seconds, for as long as an exit
# order is open. If the LTP is below the order's limit price, the limit price is
# modified down to LTP so the SELL fills sooner. Orders are removed once terminal.
# Only SELL exits (closing longs) are registered; shorts are not tracked, so no BUY exits.

EXIT_WATCH_INTERVAL = 1   # seconds between LTP checks for open exit orders
TERMINAL_ORDER_STATUSES = ('COMPLETE', 'CANCELLED', 'REJECTED')

_exit_orders = {}         # order_id -> {'label', 'symbol', 'exchange', 'price'} while open
_exit_lock = threading.Lock()


def watch_exit_orders(kite):
    while _running:
        time.sleep(EXIT_WATCH_INTERVAL)
        with _exit_lock:
            pending = {oid: dict(info) for oid, info in _exit_orders.items()}
        if not pending:
            continue

        # 1. drop orders that have reached a terminal state; keep the rest
        open_orders = {}
        for order_id, info in pending.items():
            try:
                history = kite.order_history(order_id)
                status = history[-1]['status'] if history else None
            except Exception as e:
                p(f"EXIT ERR   {info['label']}  order_id {order_id} status {type(e).__name__}: {e}")
                continue
            if status in TERMINAL_ORDER_STATUSES:
                with _exit_lock:
                    _exit_orders.pop(order_id, None)
                p(f"EXIT ORDER  {info['label']}  order_id {order_id} {status}  "
                  f"@ {info['price']:.2f}")
                continue
            open_orders[order_id] = info
        if not open_orders:
            continue

        # 2. one batched LTP call for all open exit symbols (one quote request per second)
        keys = {f"{info['exchange']}:{info['symbol']}": oid for oid, info in open_orders.items()}
        try:
            quotes = kite.ltp(list(keys))
        except Exception as e:
            p(f"LTP ERR    {type(e).__name__}: {e}  — exit orders unchanged this second")
            continue

        # 3. modify any open exit order whose limit is above the current LTP
        for key, order_id in keys.items():
            info = open_orders[order_id]
            q = quotes.get(key)
            ltp = q['last_price'] if q else 0
            if ltp <= 0 or ltp >= info['price']:
                continue
            try:
                kite.modify_order(variety=kite.VARIETY_REGULAR, order_id=order_id, price=ltp)
                old = info['price']
                with _exit_lock:
                    if order_id in _exit_orders:
                        _exit_orders[order_id]['price'] = ltp
                p(f"MODIFY     {info['label']}  order_id {order_id}  LTP {ltp:.2f}  "
                  f"price {old:.2f} -> {ltp:.2f}")
            except Exception as e:
                p(f"MODIFY ERR {info['label']}  order_id {order_id}  {type(e).__name__}: {e}")


# ── main loop ─────────────────────────────────────────────────────────────────

_running = True


def prevent_sleep():
    """Keep the machine awake while tracking. Uses macOS `caffeinate` when available;
    on other systems (e.g. Ubuntu) it is skipped and the tracker runs normally."""
    if shutil.which('caffeinate') is None:
        p("Sleep prevention skipped (caffeinate not found on this system)")
        return None
    proc = subprocess.Popen(['caffeinate', '-i'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p(f"Sleep prevention enabled (caffeinate PID {proc.pid})")
    return proc


def signal_handler(signum, frame):
    global _running
    p("Shutting down...")
    _running = False


def parse_args():
    parser = argparse.ArgumentParser(description='Track NFO option positions from Kite')
    parser.add_argument('--tf', type=int, default=None,
                        help='Candle timeframe in minutes for ATR (default 5)')
    parser.add_argument('--atr-mult', type=float, default=2.5,
                        help='ATR multiplier for trail distance (default 2.5)')
    return parser.parse_args()


def input_thread(tf_queue):
    """Always-on background thread: reads TF values from stdin as they arrive."""
    while True:
        try:
            raw = input()
            tf_queue.put(raw.strip())
        except EOFError:
            break


def fetch_nfo_option_positions(kite):
    """Open option positions (CE/PE) on NFO and BFO (index and stock options, SENSEX/BANKEX)."""
    data = kite.positions()
    positions = data.get('net', [])
    if not positions:
        positions = data.get('day', [])
    open_options = []
    for pos in positions:
        sym = pos.get('tradingsymbol', '')
        qty = pos.get('quantity', 0)
        exchange = pos.get('exchange', '')
        is_option = sym.endswith('CE') or sym.endswith('PE')
        if exchange in TRACKED_EXCHANGES and is_option and qty != 0:
            open_options.append(pos)
    return open_options


def fetch_ltps(kite, positions):
    """Current LTP per tradingsymbol from kite.ltp() in one call.

    Falls back to each position's last_price (from the positions snapshot) for any
    symbol kite.ltp() does not return or if the call fails.
    """
    if not positions:
        return {}
    keys = [f"{pos.get('exchange', NFO_EXCHANGE)}:{pos['tradingsymbol']}" for pos in positions]
    try:
        quotes = kite.ltp(keys)
    except Exception as e:
        p(f"LTP ERR    {type(e).__name__}: {e}  — using position last_price")
        quotes = {}
    out = {}
    for pos, key in zip(positions, keys):
        q = quotes.get(key)
        out[pos['tradingsymbol']] = q['last_price'] if q else pos.get('last_price', 0)
    return out


def send_telegram(text):
    """Send text to the configured Telegram chat. Returns True if it was delivered."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        p("TELEGRAM    not configured (set telegram_token and telegram_chat_id in property)")
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                          data={'chat_id': TELEGRAM_CHAT_ID, 'text': text[:4000]}, timeout=15)
        r.raise_for_status()
        return True
    except requests.RequestException as e:
        # the exception text can contain the request URL, which holds the token: do not print it
        p(f"TELEGRAM ERR  {type(e).__name__} (token not shown)")
        return False


def opening_bias_call(today):
    """At OPENING_BIAS_TIME: for each instrument in OPENING_BIAS_INSTRUMENTS, get the opening
    bias (bias_summary.opening_bias: property file first, else Ollama) and send it to Telegram,
    followed by the prompt, labelled with the instrument name."""
    # runs first thing in the bias thread, so this marks the thread starting
    p(f"BIAS       thread started for {today} (OPENING_BIAS_TIME {OPENING_BIAS_TIME:%H:%M:%S})")
    names = ', '.join(name for name, _ in OPENING_BIAS_INSTRUMENTS)
    send_telegram(f"bias calc started for {names}... ({today} {OPENING_BIAS_TIME:%H:%M:%S})")

    for name, symbol in OPENING_BIAS_INSTRUMENTS:
        try:
            r = bias_summary.opening_bias(name, symbol, today, OPENING_BIAS_TIME, BIAS_INTERVAL,
                                          OLLAMA_HOST, OLLAMA_MODEL)
        except Exception as e:
            text = f"{name} bias {OPENING_BIAS_TIME:%H:%M:%S}: summary failed ({type(e).__name__}: {e})"
            p(f"BIAS ERR   {text}")
            send_telegram(text)
            continue

        for w in r['warnings']:
            p(f"BIAS ERR   {name}: {w}")
        if r['error']:
            text = f"{name} bias {OPENING_BIAS_TIME:%H:%M:%S}: {r['error']}"
            p(f"BIAS       {text}")
            send_telegram(text)
            continue

        if r['source'] == 'loaded from property':
            p(f"BIAS       {name}: bias already in property (bias-{r['stamp']}-{r['key']}-bias = "
              f"{r['bias']}), Ollama not called")
        elif r['stored']:
            p(f"BIAS       {name}: stored in property as bias-{r['stamp']}-{r['key']}-bias = {r['bias']}")
        else:
            p(f"BIAS       {name}: reply had no bullish/bearish bias, not stored")

        text = (f"{name} bias for {r['candle_dt']:%Y-%m-%d %H:%M} "
                f"({r['source']}, called {OPENING_BIAS_TIME:%H:%M:%S})\n{r['reply']}")
        p(f"BIAS       {text}")
        send_telegram(text)
        send_telegram(f"{name} prompt:\n{r['prompt']}")


def sleep_poll():
    """Sleep one poll interval, waking early if Ctrl+C was pressed."""
    for _ in range(POLL_INTERVAL * 10):
        if not _running:
            break
        time.sleep(0.1)


def main():
    global _running

    args = parse_args()
    signal.signal(signal.SIGINT, signal_handler)

    outside_window_announced = False

    p("Loading credentials...")
    kite = load_credentials()
    bias_summary.configure(kite)
    with _status_lock:
        _status['started'] = pd.Timestamp.now(tz='Asia/Kolkata')
    threading.Thread(target=telegram_worker, name='telegram-worker', daemon=True).start()
    threading.Thread(target=watch_exit_orders, args=(kite,), name='exit-watcher', daemon=True).start()
    p(f"Connected. Polling every {POLL_INTERVAL}s | ATR×{args.atr_mult}")
    p("Waiting for open NFO option positions...")
    p("Input: '<tf>' + Enter sets timeframe for all positions (e.g. 3); "
      "'p<N> <tf>' sets it for one position (e.g. p2 10).")

    caffeinate = prevent_sleep()

    trades = {}
    skipped_shorts = set()   # short positions already announced as skipped
    alias_counter = 0
    tf_minutes = args.tf if args.tf is not None else 5   # default 5m; no prompt, trail immediately

    tf_queue = queue.Queue()
    threading.Thread(target=input_thread, args=(tf_queue,), daemon=True).start()

    def apply_tf_input(trades):
        """Process every queued command: '<tf>' (all positions) or 'p<N> <tf>' (one position)."""
        nonlocal tf_minutes
        while True:
            try:
                raw = tf_queue.get_nowait()
            except queue.Empty:
                break
            parts = raw.split()
            if not parts:
                continue
            if len(parts) == 1 and parts[0].isdigit():
                target, tf_raw = None, parts[0]
            elif len(parts) == 2:
                target, tf_raw = parts[0].lower(), parts[1]
            else:
                p(f"TF         invalid input '{raw}' — use '<tf>' or 'p<N> <tf>'")
                continue

            try:
                new_tf = int(tf_raw)
            except ValueError:
                p(f"TF         invalid timeframe '{tf_raw}' — ignored")
                continue

            if target is None:
                if new_tf == tf_minutes:
                    p(f"TF         all positions {tf_minutes}m unchanged")
                    continue
                p(f"TF         all positions {tf_minutes}m -> {new_tf}m  recalculating ATR next poll")
                tf_minutes = new_tf
                for trade in trades.values():
                    if not trade.stopped:
                        trade.tf_minutes = new_tf   # SL and best are kept; trail continues
            else:
                matches = [t for t in trades.values() if t.alias == target]
                if not matches:
                    p(f"TF         no open position '{target}' — known: "
                      f"{', '.join(t.alias for t in trades.values()) or '(none)'}")
                    continue
                trade = matches[0]
                if trade.stopped:
                    p(f"TF         {trade.label} already stopped — ignored")
                    continue
                if new_tf == trade.tf_minutes:
                    p(f"TF         {trade.label} {trade.tf_minutes}m unchanged")
                    continue
                p(f"TF         {trade.label} {trade.tf_minutes}m -> {new_tf}m  recalculating ATR next poll")
                trade.tf_minutes = new_tf   # SL and best are kept; trail continues

    while _running:
        apply_tf_input(trades)
        _in_window_now = POLL_START <= pd.Timestamp.now(tz='Asia/Kolkata').time() < POLL_END
        update_status(trades, _in_window_now, opening_bias_days)


        now_ist = pd.Timestamp.now(tz='Asia/Kolkata').time()
        if not (POLL_START <= now_ist < POLL_END):
            if not outside_window_announced:
                p(f"Outside polling window ({POLL_START:%H:%M}-{POLL_END:%H:%M} IST) — paused")
                outside_window_announced = True
            sleep_poll()
            continue
        if outside_window_announced:
            p(f"Polling window open ({POLL_START:%H:%M}-{POLL_END:%H:%M} IST) — resumed")
            outside_window_announced = False

        try:
            positions = fetch_nfo_option_positions(kite)
            ltps = fetch_ltps(kite, positions)

            active_symbols = set()
            for pos in positions:
                sym = pos['tradingsymbol']
                active_symbols.add(sym)
                ltp = ltps.get(sym, pos.get('last_price', 0))
                avg = pos.get('average_price', 0)
                qty = pos.get('quantity', 0)

                try:
                    if qty < 0:
                        if sym not in trades and sym not in skipped_shorts:
                            p(f"SKIP       {sym}  short position (qty {qty}), not tracked")
                            skipped_shorts.add(sym)
                        continue
                    if sym not in trades:
                        if avg <= 0:
                            p(f"SKIP       {sym}  avg_price=0, skipping")
                            continue
                        token = resolve_token(kite, sym, pos.get('exchange', NFO_EXCHANGE))
                        exchange = pos.get('exchange', NFO_EXCHANGE)
                        product  = pos.get('product', kite.PRODUCT_NRML)
                        alias_counter += 1
                        trades[sym] = Trade(f"p{alias_counter}", sym, token, avg, qty, tf_minutes,
                                            args.atr_mult, exchange, product)

                    trade = trades[sym]
                    if not trade.stopped and ltp > 0:
                        trade.update(ltp, kite)
                except Exception as e:
                    p(f"ERROR      {sym}  {type(e).__name__}: {e}")

            # drop trades whose position is gone so a later re-entry on the same symbol is tracked
            for sym in list(trades):
                if sym not in active_symbols:
                    p(f"CLOSED     {trades[sym].label}  position no longer open in Kite")
                    del trades[sym]

            if not positions and not trades:
                # closed positions (qty 0) are left out; only open ones are listed
                raw_pos = kite.positions()
                rows = raw_pos.get('net') or raw_pos.get('day', [])
                open_syms = [f"{pos.get('tradingsymbol')} ({pos.get('exchange')}, qty {pos.get('quantity')})"
                             for pos in rows if pos.get('quantity', 0) != 0]
                p(f"No open NFO option positions found. Open positions: {', '.join(open_syms) or '(none)'}")

        except Exception as e:
            p(f"ERROR      {type(e).__name__}: {e}")

        sleep_poll()

    p("Done.")
    if caffeinate is not None:
        caffeinate.terminate()
    p("Sleep prevention disabled.")


if __name__ == '__main__':
    main()
