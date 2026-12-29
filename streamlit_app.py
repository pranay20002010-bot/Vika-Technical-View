"""
Watchlist charts for NSE stocks.

  All prices come from NSE.
  Live prices   NSE's public data server (mcp.nseindia.in), 1-3 minutes behind the market
  Past candles  NSE's official daily files (bhavcopy), adjusted here for splits and bonuses
                using NSE's corporate-actions data. Kept in the "history" folder of the "app-data"
                branch, so the big download happens only once.
  All downloading runs in background workers, so the pages open without waiting for NSE.
  Watchlist     watchlist.csv in this GitHub repo. The app reads it and writes it.
  Drawings      drawings.json in the "app-data" branch of the same repo, one entry per stock
"""
import base64
import gzip
import io
import json
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ───────────────────────────── SETTINGS YOU CAN CHANGE ─────────────────────────────
SMA_FAST, SMA_MID, SMA_SLOW = 14, 50, 200
STOCH_LEN, STOCH_K_SMOOTH, STOCH_D_SMOOTH = 14, 1, 3          # "Stoch 14 1 3"

COMBO = dict(ema_fast=21, ema_slow=55,                         # your Combo Oscillator inputs
             macd_fast=12, macd_slow=26, macd_signal=12,
             rsi_len=14, stoch_len=14, stoch_k=3, stoch_d=6,
             atr_len=14, smooth=3)

REFRESH_SECONDS = 60       # NSE updates its feed once a minute, so faster gains nothing
HISTORY_YEARS = 10         # years of past candles
FRESH = 3                  # a signal counts if it fired in the last 3 sessions
PROFILE_BARS = 120         # sessions used for the volume-profile signal

# Fib levels. Add or remove numbers as you like.
FIB_LEVELS = dict(retracement=[0, 0.236, 0.382, 0.5, 0.618, 0.786, 1],
                  extension=[0, 0.382, 0.618, 1, 1.272, 1.618, 2, 2.618],
                  time=[0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89])

# How many points each signal adds. Raise what you care about, set to 0 to ignore.
BULL = {
    "52-week high": 4,
    "50-day high breakout": 3,
    "Volume surge up": 2,
    "Combo turned up": 2,
    "14 crossed above 50 DMA": 2,
    "Golden cross (50 over 200)": 2,
    "Pullback to 50 DMA": 2,
    "Stochastic turning up": 1,
    "Crossed above volume POC": 1,
}
BEAR = {
    "Broke below 200 DMA": 4,
    "Broke below 50 DMA": 3,
    "50-day low": 3,
    "Volume surge down": 2,
    "Combo turned down": 2,
    "14 crossed below 50 DMA": 2,
    "Stochastic turning down": 1,
}
# ────────────────────────────────────────────────────────────────────────────────────

APP_VERSION = 4
IST = timezone(timedelta(hours=5, minutes=30))
COLS = ["company_name", "nse_symbol", "bse_code", "list"]
OHLCV = ["Open", "High", "Low", "Close", "Volume"]

st.set_page_config(page_title="Watchlist charts", page_icon="📈", layout="wide")


def now():
    return datetime.now(IST)


def market_open(t=None):
    t = t or now()
    return t.weekday() < 5 and (9, 0) <= (t.hour, t.minute) <= (15, 45)


def secret(name, default=""):
    try:
        return str(st.secrets.get(name, default)).strip()
    except Exception:
        return default


# ═════════════════════════════ WATCHLIST (saved in GitHub) ═════════════════════════════
GH_TOKEN, GH_REPO = secret("GITHUB_TOKEN"), secret("GITHUB_REPO")
GH_BRANCH, GH_PATH = secret("GITHUB_BRANCH", "main"), secret("WATCHLIST_PATH", "watchlist.csv")
GH_ON = bool(GH_TOKEN and GH_REPO)
LOCAL = "watchlist.csv"


def clean_symbol(s):
    s = str(s or "").strip().upper()
    for tail in (".NS", ".BO"):
        s = s.removesuffix(tail)
    return s.removeprefix("NSE:")


def parse_watchlist(text):
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    for c in COLS:
        if c not in df:
            df[c] = ""
    df["nse_symbol"] = df["nse_symbol"].map(clean_symbol)
    return df[df["nse_symbol"] != ""].drop_duplicates("nse_symbol").reset_index(drop=True)


def _gh(method, path=None, timeout=15, accept="application/vnd.github+json", **kw):
    r = requests.request(
        method, f"https://api.github.com/repos/{GH_REPO}/{path or 'contents/' + GH_PATH}", timeout=timeout,
        headers={"Authorization": f"Bearer {GH_TOKEN}", "Accept": accept}, **kw)
    return r


def gh_read():
    r = _gh("GET", params={"ref": GH_BRANCH})
    r.raise_for_status()
    j = r.json()
    return base64.b64decode(j["content"]).decode("utf-8-sig"), j["sha"]


def read_local():
    with open(LOCAL, encoding="utf-8-sig") as f:
        return parse_watchlist(f.read())


def change_watchlist(edit, message):
    """Apply `edit(table) -> table` to the newest copy and save it. Returns an error or ''."""
    err = ""
    if GH_ON:
        for _ in range(3):                       # retry if someone else saved in between
            try:
                text, sha = gh_read()
                table = edit(parse_watchlist(text))
                body = table.to_csv(index=False)
                r = _gh("PUT", json={"message": message, "sha": sha, "branch": GH_BRANCH,
                                     "content": base64.b64encode(body.encode()).decode()})
                if r.status_code in (409, 422):
                    continue
                if r.status_code in (401, 403, 404):
                    return "GitHub refused the save. Check that the token has Contents: Read and write on this repo."
                r.raise_for_status()
                err = ""
                break
            except Exception as e:
                err = f"Not saved: {type(e).__name__}"
        else:
            err = err or "Not saved: the file kept changing. Try again."
    else:
        table = edit(read_local())
        table.to_csv(LOCAL, index=False)
    if not err:
        S.watch, S.watch_at = table.reset_index(drop=True), time.time()
        S.wake.set()
    return err


def add_stock(symbol, name, which):
    def edit(t):
        if symbol in set(t["nse_symbol"]):
            return t
        row = {c: "" for c in t.columns} | {"company_name": name or symbol, "nse_symbol": symbol, "list": which}
        return pd.concat([t, pd.DataFrame([row])], ignore_index=True)
    return change_watchlist(edit, f"Add {symbol} to watchlist")


def remove_stocks(symbols):
    return change_watchlist(lambda t: t[~t["nse_symbol"].isin(symbols)],
                            f"Remove {', '.join(symbols)} from watchlist")


# ═════════════════════════════ DRAWINGS (saved in GitHub, on their own branch) ═════════════════════════════
DRAW_BRANCH, DRAW_FILE = "app-data", "drawings.json"


def make_data_branch():
    head = _gh("GET", f"git/ref/heads/{GH_BRANCH}")
    head.raise_for_status()
    r = _gh("POST", "git/refs", json={"ref": f"refs/heads/{DRAW_BRANCH}", "sha": head.json()["object"]["sha"]})
    if r.status_code != 422:                     # 422 means the branch already exists
        r.raise_for_status()


class Drawings:
    """Everyone's drawings, one list per stock. Saves a few seconds after the last change, in the background."""
    def __init__(self):
        self.lock, self.save_lock = threading.RLock(), threading.Lock()
        self.data, self.dirty, self.timer, self.error = {}, set(), None, ""
        self.loaded, self.tried = False, 0.0

    def _read(self):
        """(drawings, sha) as saved right now."""
        if not GH_ON:
            try:
                with open(DRAW_FILE, encoding="utf-8") as f:
                    return json.load(f), None
            except FileNotFoundError:
                return {}, None
        r = _gh("GET", f"contents/{DRAW_FILE}", params={"ref": DRAW_BRANCH})
        if r.status_code == 404:
            return {}, None
        r.raise_for_status()
        j = r.json()
        return json.loads(base64.b64decode(j["content"]).decode()), j["sha"]

    def get(self, sym):
        """This stock's drawings, or None while the saved ones are still loading."""
        if not self.loaded and time.time() - self.tried > 30:
            threading.Thread(target=self.preload, daemon=True).start()
        return self.data.get(sym, []) if self.loaded or sym in self.data else None

    def preload(self):
        with self.lock:
            if not self.loaded:
                self.tried = time.time()
                try:
                    self.data = self._read()[0] | {s: self.data[s] for s in self.dirty}
                    self.loaded, self.error = True, ""
                except Exception as e:
                    self.error = f"Saved drawings could not be loaded ({type(e).__name__}). Retrying."

    def put(self, sym, items):
        with self.lock:
            self.data[sym] = items
            self.dirty.add(sym)
            self._later(4)

    def _later(self, seconds):
        if self.timer is None:
            self.timer = threading.Timer(seconds, self._save)
            self.timer.daemon = True
            self.timer.start()

    def _save(self):
        with self.save_lock:
            with self.lock:
                self.timer = None
                todo = {s: self.data[s] for s in self.dirty}
                self.dirty.clear()
            if not todo:
                return
            problem = "Drawings not saved: the file kept changing. Retrying."
            try:
                for _ in range(3):
                    saved, sha = self._read()
                    merged = {s: d for s, d in (saved | todo).items() if d}
                    text = json.dumps(merged, separators=(",", ":"), ensure_ascii=False)
                    if not GH_ON:
                        with open(DRAW_FILE, "w", encoding="utf-8") as f:
                            f.write(text)
                        problem = ""
                        break
                    body = {"message": f"Drawings: {', '.join(todo)}", "branch": DRAW_BRANCH,
                            "content": base64.b64encode(text.encode()).decode()}
                    r = _gh("PUT", f"contents/{DRAW_FILE}", json=body | ({"sha": sha} if sha else {}))
                    if r.status_code == 404 and sha is None:             # first ever save: make the branch
                        make_data_branch()
                        continue
                    if r.status_code in (409, 422):
                        continue
                    r.raise_for_status()
                    problem = ""
                    break
            except Exception as e:
                problem = f"Drawings not saved to GitHub yet ({type(e).__name__}). Retrying every minute."
            with self.lock:
                self.error = problem
                if problem:
                    self.dirty |= set(todo)
                    self._later(60)


@st.cache_resource(show_spinner=False)
def drawings():
    return Drawings()


D = drawings()


def clean_drawings(items):
    """Keep only well-formed drawings, so a bad one can never break a chart."""
    out = []
    for d in items[:300] if isinstance(items, list) else []:
        try:
            pts = [{"t": str(q["t"])[:10], "o": round(float(q.get("o") or 0), 2), "p": round(float(q["p"]), 2)} for q in d["pts"][:300]]
            if pts and all(np.isfinite([q["o"], q["p"]]).all() for q in pts):
                row = {"id": str(d["id"])[:24], "type": str(d["type"])[:12], "pane": min(2, max(0, int(d["pane"]))),
                       "color": str(d["color"])[:9], "w": min(5, max(1, int(d.get("w") or 2))), "pts": pts}
                out.append(row | ({"text": str(d["text"])[:120]} if d.get("text") else {}))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def drew():
    """The chart sends its unsaved changes; note them and tell the chart they arrived."""
    v = st.session_state.chart.get("draw")
    if v and st.session_state.get("draw_ack") != [v["cid"], v["seq"]]:
        for sym, items in v["changes"].items():
            D.put(clean_symbol(sym), clean_drawings(items))
        st.session_state.draw_ack = [v["cid"], v["seq"]]


# ═════════════════════════════ NSE'S OWN SERVER ═════════════════════════════
class NSE:
    """Minimal client for NSE's public MCP servers. No login or key is needed."""
    URL = {"live": "https://mcp.nseindia.in/cmmkt/mcp", "eod": "https://mcp.nseindia.in/bhavcopy/cm/mcp"}

    def __init__(self, server):
        self.url, self.sid, self.n = self.URL[server], None, 0
        self.lock = threading.Lock()
        self.http = requests.Session()

    def _post(self, method, params, notify=False):
        with self.lock:
            self.n += 1
            rid = self.n
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            msg["id"] = rid
        head = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
                "MCP-Protocol-Version": "2025-06-18", "User-Agent": "watchlist-charts/1.0"}
        if self.sid:
            head["Mcp-Session-Id"] = self.sid
        r = self.http.post(self.url, data=json.dumps(msg), headers=head, timeout=12)
        if r.status_code == 404 and self.sid:
            self.sid = None
            raise ConnectionError("session expired")
        r.raise_for_status()
        self.sid = r.headers.get("Mcp-Session-Id") or self.sid
        if notify:
            return None
        text = r.content.decode("utf-8", "replace")
        if "event-stream" in r.headers.get("Content-Type", ""):
            events = [json.loads(x[5:]) for x in text.splitlines() if x.startswith("data:") and x[5:].strip()]
            reply = next((e for e in events if e.get("id") == rid), None)
        else:
            reply = json.loads(text)
        if not reply or "error" in reply:
            raise ConnectionError(str((reply or {}).get("error", "empty reply"))[:200])
        return reply["result"]

    def start(self):
        if not self.sid:
            self._post("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                      "clientInfo": {"name": "watchlist-charts", "version": "1.0"}})
            self._post("notifications/initialized", {}, notify=True)

    def call(self, tool, **args):
        for attempt in range(2):
            try:
                self.start()
                res = self._post("tools/call", {"name": tool, "arguments": args})
                out = json.loads("".join(c.get("text", "") for c in res.get("content", [])))
                if res.get("isError") or (isinstance(out, dict) and out.get("error")):
                    raise LookupError(str(out)[:200])
                return out
            except LookupError:
                raise
            except Exception:
                if attempt:
                    raise
                time.sleep(1.5)


# ═════════════════════════════ MARKET DATA (all downloading happens in the background) ═════════════════════════════
SERIES = ["EQ", "BE", "BZ", "SM", "ST", "SZ", "RR", "IV"]        # main board, trade-to-trade, SME, REIT, InvIT
WEEKEND_SESSIONS = {date(2020, 2, 1), date(2025, 2, 1), date(2026, 2, 1), date(2016, 10, 30), date(2019, 10, 27),
                    date(2020, 11, 14), date(2023, 11, 12), date(2024, 1, 20), date(2024, 3, 2), date(2024, 5, 18),
                    date(2026, 11, 8)}                            # Budget days, Diwali trading, special sessions
UNITS = ["Open", "High", "Low", "Close"]
ROUND_SPLITS = np.array([1 / 20, 1 / 15, 1 / 10, 1 / 8, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 2 / 5, 1 / 2, 3 / 5, 2 / 3, 3 / 4])


class Blocked(Exception):
    """One of NSE's servers is not answering."""


def tidy(df):
    df = df[OHLCV].apply(pd.to_numeric, errors="coerce")
    df = df[df["Close"] > 0]
    for c in ("Open", "High", "Low"):
        df[c] = df[c].where(df[c] > 0, df["Close"])
    df["Volume"] = df["Volume"].fillna(0)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize().as_unit("s")
    return df[~df.index.duplicated(keep="last")].sort_index().astype(float)


NEW_COLS = {"ISIN": "isin", "TckrSymb": "symbol", "SctySrs": "series", "OpnPric": "Open", "HghPric": "High",
            "LwPric": "Low", "ClsPric": "Close", "TtlTradgVol": "Volume"}
OLD_COLS = {"ISIN": "isin", "SYMBOL": "symbol", "SERIES": "series", "OPEN": "Open", "HIGH": "High", "LOW": "Low",
            "CLOSE": "Close", "TOTTRDQTY": "Volume"}


def read_day(d):
    """NSE's official end-of-day file for one date. None on a holiday."""
    base = "https://nsearchives.nseindia.com/content"
    if d >= date(2024, 7, 8):                    # NSE changed the file format on this date
        url, cols = f"{base}/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip", NEW_COLS
    else:
        mon = d.strftime("%b").upper()
        url, cols = f"{base}/historical/EQUITIES/{d.year}/{mon}/cm{d:%d}{mon}{d.year}bhav.csv.zip", OLD_COLS
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*",
                                                       "Referer": "https://www.nseindia.com/all-reports"})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            t = pd.read_csv(z.open(z.namelist()[0]), skipinitialspace=True, usecols=lambda c: c.strip() in cols)
            t = t.rename(columns=lambda c: cols[c.strip()])
            for c in ("isin", "symbol", "series"):
                t[c] = t[c].astype(str).str.strip()
            t = t[t["series"].isin(SERIES)]
            # the first nine characters of an ISIN stay the same when a company splits its shares or changes symbol
            t["key"] = t["isin"].str[:9]
            t["rank"] = t["series"].map(SERIES.index)
            return t.sort_values("rank").drop_duplicates("key").assign(date=pd.Timestamp(d))
        except Exception as e:
            err = e
            time.sleep(1 + 2 * attempt)
    raise Blocked(f"{d}: {type(err).__name__}")


def trading_days(first, last):
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    return [d for d in days if d.weekday() < 5 or d in WEEKEND_SESSIONS]


def nse_row(x):
    return dict(o=x.get("openPrice"), h=x.get("highPrice"), l=x.get("lowPrice"), c=x.get("lastTradedPrice"),
                v=x.get("volume"), prev=x.get("preClosePrice"), date=str(x.get("latestTimestamp", ""))[:10],
                time=str(x.get("latestTimestamp", ""))[11:16])


class Market:
    """One shared copy of all market data. Two background workers fill it; pages only ever read from it."""

    def __init__(self):
        self.lock = threading.RLock()
        self.live, self.eod = NSE("live"), NSE("eod")
        self.raw, self.hist, self.acts, self.keys = {}, {}, {}, {}
        self.oldest = self.through = self.day = None
        self.added, self.ex_today, self.failed, self.wanted = set(), set(), {}, []
        self.quotes, self.quotes_at, self.feed_time = {}, 0.0, ""
        self.watch, self.watch_note, self.watch_at, self.names = read_local(), "", 0.0, {}
        self.scan, self.scan_key, self.version = None, None, 0
        self.progress, self.note, self.hist_note, self.ready = (0.0, "Starting"), "", "", False
        self.dirty, self.saved_through, self.shas = set(), None, None
        self.seen, self.wake = time.time(), threading.Event()
        self.urgent = self.started = False

    def start(self):
        with self.lock:
            if self.started:
                return
            self.started = True
        sys._watchlist_market = self              # a newer copy of the app retires the older workers
        for job in (self._history_worker, self._live_worker):
            threading.Thread(target=job, daemon=True).start()

    def alive(self):
        return getattr(sys, "_watchlist_market", None) is self

    # ── what pages call: none of these touch the network ──
    def want(self, sym):
        """Ask for a stock that is not loaded yet."""
        if sym and sym not in self.raw and sym not in self.wanted and time.time() - self.failed.get(sym, 0) > 600:
            self.wanted.append(sym)
            self.wake.set()

    def symbols(self):
        return self.watch["nse_symbol"].tolist()

    # ── worker 1: past candles ──
    def _history_worker(self):
        try:
            self._load_saved()
        except Exception as e:
            self.hist_note = f"The saved price history could not be opened ({type(e).__name__}); downloading it again."
        threading.Thread(target=self._load_names, daemon=True).start()
        while self.alive():
            try:
                busy = self._history_step()
                self.hist_note = ""
            except Blocked:
                busy = False
                self.hist_note = "NSE's servers stopped sending past prices. Trying again every few minutes."
            except Exception as e:
                busy = False
                self.hist_note = f"Problem while updating past prices ({type(e).__name__}). Trying again every few minutes."
            if not busy:
                self.progress = None
                for _ in range(60 if not self.hist_note else 180):
                    if not self.alive():
                        return
                    time.sleep(1)

    def _history_step(self):
        """Does the most useful missing piece of work. Returns False when everything is complete."""
        today = now().date()
        yesterday, target = today - timedelta(days=1), date(today.year - HISTORY_YEARS, 1, 1)
        if self.day != today:
            self.day, self.failed, self.ex_today = today, {}, set()
            self._adjust(list(self.raw))
        if not self.raw:                                             # first start ever
            first = today - timedelta(days=400)
            self._download(self.symbols(), first, yesterday, "Getting the last year from NSE")
            self.oldest, self.through = first, yesterday
            self.dirty.add(yesterday.year)
            return True
        self.ready = True
        if self.through < yesterday:                                 # sessions since the last visit
            start = self.through + timedelta(days=1)
            self._download(list(self.raw), start, yesterday, "Adding the latest sessions")
            self.through = yesterday
            self.dirty |= {start.year, yesterday.year} | ({"added"} if self.added else set())
            return True
        ask = [s for s in self.raw if self._needs_actions(s)]
        if ask:
            self._fetch_actions(ask)
            return True
        for s in self.symbols():
            self.want(s)
        if self.oldest > target:                                     # go further back, one calendar year at a time
            last = self.oldest - timedelta(days=1)
            first = date(last.year, 1, 1)
            bulk = [s for s in self.raw if s not in self.added]
            self._download(bulk, first, last, f"Charts are ready. Adding older history: {last.year}")
            self.oldest = first
            self.dirty.add(first.year)
            self._save()
            return True
        if self.dirty and (self.urgent or not self.saved_through or (self.through - self.saved_through).days >= 7):
            self._save()                                             # weekly, to keep the repo small
        return False

    def _download(self, symbols, first, last, label):
        """Official candles for many stocks between two dates."""
        try:
            got = self._from_files(symbols, first, last, label)
        except Blocked:                                              # file server down: use NSE's data server
            got, errors = {}, 0
            for i, s in enumerate(symbols):
                self.progress = (i / len(symbols), f"{label}: {i} of {len(symbols)} stocks")
                try:
                    d = self._from_server(s, first, last)
                except Exception:
                    errors += 1
                    if errors >= 3:
                        raise Blocked("both servers")
                    continue
                if d is not None:
                    got[s] = d
            if not got and last - first > timedelta(days=30):
                raise
        self._merge(got)

    def _from_files(self, symbols, first, last, label):
        days, parts, found = trading_days(first, last)[::-1], [], 0
        if not days:
            return {}
        missing = [s for s in symbols if s not in self.keys.values()]
        if missing:                                                  # learn each company's ISIN from the newest file
            d = self.through or last
            for _ in range(8):
                t = read_day(d) if d.weekday() < 5 else None
                if t is not None:
                    self.keys |= {k: s for k, s in zip(t["key"], t["symbol"]) if s in set(missing)}
                    break
                d -= timedelta(days=1)
            for s in missing:
                if s not in self.keys.values():
                    self.failed[s] = time.time()
        names, keys = set(symbols), self.keys
        with ThreadPoolExecutor(6) as ex:
            for i, t in enumerate(ex.map(read_day, days), 1):
                if t is not None:
                    found += 1
                    t = t[t["key"].isin(keys)]
                    parts.append(t.assign(sym=t["key"].map(keys)))
                self.progress = (i / len(days), f"{label}: {i} of {len(days)} days")
                if not self.alive():
                    raise Blocked("retired")
        if len(days) > 10 and found < 0.6 * len(days):               # "not found" for nearly everything is a refusal
            raise Blocked("files missing")
        if not parts:
            return {}
        a = pd.concat(parts)
        a = a[a["sym"].isin(names)]
        return {s: tidy(g.set_index("date")) for s, g in a.groupby("sym")}

    def _from_server(self, sym, first, last):
        """Candles for one stock from NSE's data server, three months per request (five years at most)."""
        rows, end = [], last.isoformat()
        while end and end >= first.isoformat():
            try:
                d = self.eod.call("get_stock_history", symbol=sym, months=3, endDate=end)
            except LookupError:                                      # not on NSE, or before it was listed
                break
            rows += d.get("data") or []
            end = d.get("next_end_date") if d.get("data") else None
        if not rows:
            return None
        df = pd.DataFrame(rows).rename(columns=str.capitalize)
        if "Series" in df:
            df = df[df["Series"].fillna("EQ").isin(SERIES)]
        df = tidy(df.set_index("Date"))
        return df[(df.index >= pd.Timestamp(first)) & (df.index <= pd.Timestamp(last))]

    def _merge(self, got):
        with self.lock:
            for s, d in got.items():
                if len(d):
                    self.raw[s] = tidy(pd.concat([self.raw[s], d])) if s in self.raw else d
            self._adjust(list(got))
            self.version += 1
        self.wake.set()

    # ── splits and bonuses ──
    def _needs_actions(self, s):
        a = self.acts.get(s)
        if not a or "from" not in a:
            return True
        if a["checked"] >= now().strftime("%Y-%m-%d"):
            return False
        df = self.raw[s].tail(30)
        gap = df["Open"] / df["Close"].shift()
        return bool(((df.index >= pd.Timestamp(a["checked"])) & ((gap < 0.955) | (gap > 1.5))).any())

    def _fetch_actions(self, symbols):
        errors, today, start = [], now().strftime("%Y-%m-%d"), f"{now().year - HISTORY_YEARS}-01-01"

        def one(s):
            if len(errors) >= 3:
                return s, None
            try:
                j = self.eod.call("get_corporate_actions", symbol=s, fromDate=start, toDate=today)
            except LookupError:
                j = {}
            except Exception as e:
                errors.append(e)
                return s, None
            rows = [[a["exDate"], float(a["adjustmentFactor"])] for a in j.get("actions") or []
                    if a.get("exDate") and 0 < float(a.get("adjustmentFactor") or 1) != 1]
            return s, {"checked": today, "from": str(j.get("from") or today)[:10], "list": rows}

        with ThreadPoolExecutor(3) as ex:
            for i, (s, a) in enumerate(ex.map(one, symbols), 1):
                if a:
                    self.acts[s] = a
                if len(symbols) > 20:
                    self.progress = (i / len(symbols), f"Checking splits and bonuses: {i} of {len(symbols)}")
        with self.lock:
            self._adjust(symbols)
            self.version += 1
        self.wake.set()
        if errors:
            raise Blocked("actions")

    def _adjust(self, symbols):
        today = pd.Timestamp(now().date())
        for s in symbols:
            df = self.raw.get(s)
            if df is None or df.empty:
                continue
            a = self.acts.get(s) or {}
            events = [(pd.Timestamp(d), f) for d, f in a.get("list", []) if pd.Timestamp(d) <= today]
            # Before the period NSE's list covers, an overnight fall past the 20% circuit limit that
            # matches a common split or bonus ratio is treated as one.
            covered = pd.Timestamp(a.get("from") or today)
            gap = (df["Open"] / df["Close"].shift())[df.index < covered]
            for d, g in gap[gap < 0.77].items():
                near = ROUND_SPLITS[np.abs(np.log(g / ROUND_SPLITS)).argmin()]
                if abs(g / near - 1) < 0.07 and not any(abs((d - e).days) < 5 for e, _ in events):
                    events.append((d, float(near)))
            if events:
                df = df.copy()
                for d, f in events:
                    old = df.index < d
                    df.loc[old, UNITS] *= f
                    df.loc[old, "Volume"] /= f
                    if d == today:
                        self.ex_today.add(s)
            self.hist[s] = df

    # ── saved copy in GitHub: one file per year, so old years are written only once ──
    FOLDER = "history"

    def _get(self, name):
        if not GH_ON:
            with open(f"{self.FOLDER}/{name}", "rb") as f:
                return f.read()
        r = _gh("GET", f"contents/{self.FOLDER}/{name}", params={"ref": DRAW_BRANCH}, accept="application/vnd.github.raw+json", timeout=40)
        if r.status_code == 404:
            raise FileNotFoundError(name)
        r.raise_for_status()
        return r.content

    def _put(self, name, blob):
        if not GH_ON:
            os.makedirs(self.FOLDER, exist_ok=True)
            with open(f"{self.FOLDER}/{name}", "wb") as f:
                f.write(blob)
            return
        for _ in range(4):
            if self.shas is None:
                r = _gh("GET", f"contents/{self.FOLDER}", params={"ref": DRAW_BRANCH})
                self.shas = {x["name"]: x["sha"] for x in r.json()} if r.status_code == 200 else {}
            sha = self.shas.get(name)
            r = _gh("PUT", f"contents/{self.FOLDER}/{name}", timeout=90, json={
                "message": f"Price history: {name}", "branch": DRAW_BRANCH,
                "content": base64.b64encode(blob).decode()} | ({"sha": sha} if sha else {}))
            if r.status_code == 404:
                make_data_branch()
            elif r.status_code in (409, 422):
                self.shas = None
                time.sleep(1)
            else:
                r.raise_for_status()
                self.shas[name] = r.json()["content"]["sha"]
                return
        raise ConnectionError(name)

    @staticmethod
    def _pack(frames):
        a = pd.concat([d.assign(sym=s) for s, d in frames.items() if len(d)])
        names = sorted(frames)
        out = io.BytesIO()
        np.savez_compressed(out, names=np.array(names), sym=a["sym"].map({s: i for i, s in enumerate(names)}).to_numpy("int16"),
                            date=a.index.strftime("%Y%m%d").to_numpy().astype("int32"), volume=a["Volume"].to_numpy("int64"),
                            **{c.lower(): (a[c] * 100).round().to_numpy("int64").astype("int32") for c in UNITS})
        return out.getvalue()

    @staticmethod
    def _unpack(blob):
        z = np.load(io.BytesIO(blob), allow_pickle=False)
        a = pd.DataFrame({c: z[c.lower()] / 100 for c in UNITS} | {"Volume": z["volume"].astype(float), "sym": z["names"][z["sym"]]},
                         index=pd.DatetimeIndex(pd.to_datetime(z["date"].astype(str), format="%Y%m%d")).as_unit("s"))
        return a

    def _save(self):
        with self.lock:
            raw, added = dict(self.raw), set(self.added)
        done = max(self.oldest.year, self.through.year - HISTORY_YEARS) + (self.oldest != date(self.oldest.year, 1, 1))
        try:
            for y in sorted(self.dirty):
                if y == "added":
                    self._put("added.npz", self._pack({s: raw[s] for s in added if s in raw}))
                elif y >= done or y == self.through.year:
                    self._put(f"{y}.npz", self._pack({s: d[d.index.year == y] for s, d in raw.items() if s not in added}))
            first = date(done, 1, 1)
            if first <= self.through:
                self._put("meta.json", json.dumps({
                    "through": str(self.through), "oldest": str(first), "keys": self.keys, "acts": self.acts, "added": sorted(added),
                    "files": [f"{y}.npz" for y in range(done, self.through.year + 1)] + (["added.npz"] if added else [])},
                    separators=(",", ":")).encode())
                self.saved_through, self.dirty, self.urgent = self.through, set(), False
        except Exception as e:
            self.note = f"Price history could not be saved to GitHub ({type(e).__name__}), so a restart will download it again."

    def _load_saved(self):
        self.progress = (0.02, "Opening saved prices")
        D.preload()
        try:
            m = json.loads(self._get("meta.json"))
        except FileNotFoundError:
            return self._load_first_version()
        with ThreadPoolExecutor(6) as ex:
            a = pd.concat([self._unpack(b) for b in ex.map(self._get, m["files"])])
        self.keys, self.acts, self.added = m["keys"], m["acts"], set(m["added"])
        self._publish({s: tidy(g) for s, g in a.groupby("sym")}, m["oldest"], m["through"])
        self.saved_through = self.through

    def _load_first_version(self):
        """Reuse the two years that the previous version of this app already downloaded."""
        try:
            if GH_ON:
                r = _gh("GET", "contents/history.json.gz", params={"ref": DRAW_BRANCH}, accept="application/vnd.github.raw+json", timeout=40)
                if r.status_code != 200:
                    return
                blob = r.content
            else:
                with open("history.json.gz", "rb") as f:
                    blob = f.read()
        except OSError:
            return
        j = json.loads(gzip.decompress(blob))
        raw = {s: tidy(pd.DataFrame({"Open": x["o"], "High": x["h"], "Low": x["l"], "Close": x["c"], "Volume": x["v"]},
                                    index=pd.to_datetime([str(d) for d in x["d"]], format="%Y%m%d"))) for s, x in j["raw"].items() if x["d"]}
        if raw:
            self.acts = {s: {"checked": a["checked"], "list": a["list"]} for s, a in j["acts"].items()}
            oldest = min(d.index[0] for d in raw.values()).date()
            self._publish(raw, str(oldest), j["through"])
            self.dirty, self.urgent = set(range(oldest.year, self.through.year + 1)), True

    def _publish(self, raw, oldest, through):
        with self.lock:
            self.raw = raw
            self.oldest, self.through = date.fromisoformat(oldest), date.fromisoformat(through)
            self.day = now().date()
            self._adjust(list(raw))
            self.version += 1
            self.ready = True
        self.wake.set()

    def _load_names(self):
        """Every company on NSE, for the search box."""
        while self.alive() and not self.names:
            try:
                r = requests.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", timeout=15, headers={"User-Agent": "Mozilla/5.0"})
                r.raise_for_status()
                t = pd.read_csv(io.StringIO(r.text))
                self.names = dict(zip(t["SYMBOL"].str.strip(), t["NAME OF COMPANY"].str.strip()))
            except Exception:
                time.sleep(600)

    # ── worker 2: live prices, the signal scan, and stocks opened from the search box ──
    def _live_worker(self):
        while self.alive():
            try:
                self._live_step()
            except Exception as e:
                self.note = f"Problem while updating live prices ({type(e).__name__}). Retrying."
                time.sleep(5)
            self.wake.wait(2)
            self.wake.clear()

    def _live_step(self):
        if GH_ON and time.time() - self.watch_at > 60 and time.time() - self.seen < 600:
            self.watch_at = time.time()
            try:
                t = parse_watchlist(gh_read()[0])
                if not t.equals(self.watch):
                    self.watch = t
                    self.version += 1
                self.watch_note = ""
            except Exception as e:
                self.watch_note = f"Could not read the watchlist from GitHub ({type(e).__name__}). Showing the last copy."
        self._scan()
        while self.wanted and self.ready:
            self._load_one(self.wanted[0])
            self.wanted.pop(0)
        idle = time.time() - self.seen > 600                         # nobody has the app open
        wait = REFRESH_SECONDS if market_open() else 900
        if self.hist and not idle and time.time() - self.quotes_at > wait:
            self._quotes()
        self._scan()

    def _load_one(self, s):
        last, got = now().date() - timedelta(days=1), None
        try:
            a = last - timedelta(days=360)
            got = self._from_server(s, a, last)
            if got is None or got.empty:
                self.failed[s] = time.time() + 6 * 3600              # NSE does not know it
                return
            self.added.add(s)
            self._merge({s: got})
            self._quotes([s])
            self._fetch_actions([s])
            older = self._from_server(s, last - timedelta(days=5 * 365), a - timedelta(days=1))
            if older is not None:
                self._merge({s: older})
            if s in self.symbols():
                self.dirty.add("added")
                self.urgent = True
        except Exception:
            if got is None:
                self.failed[s] = time.time()

    def _quotes(self, only=None):
        want = set(only or [s for s in self.symbols() if s in self.hist] + [s for s in self.added if s in self.hist])
        out, errors = {}, []

        def letter(p):
            """NSE returns up to 500 stocks per call, filtered by first letter: about 25 calls for the lot."""
            if len(errors) >= 2:
                return []
            try:
                return self.live.call("cm_get_equity_stocks", limit=500, symbolFilter=p).get("stocks") or []
            except Exception as e:
                errors.append(e)
                return []

        if not only:
            with ThreadPoolExecutor(5) as ex:
                for rows in ex.map(letter, sorted({s[0] for s in want})):
                    out |= {x["symbol"]: nse_row(x) for x in rows if x["symbol"] in want and x.get("lastTradedPrice")}
        for s in sorted(want - set(out))[:25] if not errors else []:   # REITs, SME stocks, single lookups
            try:
                x = self.live.call("cm_get_stock_quote", symbol=s).get("stock") or {}
                if x.get("lastTradedPrice"):
                    out[s] = nse_row(x)
            except LookupError:
                pass
            except Exception as e:
                errors.append(e)
                break
        if out:
            self.quotes = self.quotes | out
            self.feed_time = max(f'{q["date"]} {q["time"]}' for q in self.quotes.values())
            self.version += 1
        if only:
            return
        self.note = "NSE's live server is not answering. Showing the last prices received and retrying." if errors else ""
        self.quotes_at = time.time() if not errors else time.time() - REFRESH_SECONDS / 2
        # a sudden drop at today's open can be a split or bonus: ask NSE before calling it a breakdown
        today = now().strftime("%Y-%m-%d")
        odd = [s for s, q in out.items() if q["o"] and q["date"] == today and s not in self.ex_today
               and float(q["o"]) / self.hist[s]["Close"].iloc[-1] < 0.955 and (self.acts.get(s) or {}).get("live") != today][:20]
        if odd:
            try:
                self._fetch_actions(odd)
            finally:
                for s in odd:
                    if s in self.acts:
                        self.acts[s]["live"] = today

    def _scan(self):
        key = (self.version, tuple(self.symbols()))
        if self.hist and key != self.scan_key:
            self.scan, self.scan_key = scan(self.symbols()), key


@st.cache_resource(show_spinner=False)
def market(version):
    return Market()


S = market(APP_VERSION)
S.seen = time.time()
S.start()


def with_live(sym):
    """Past candles plus today's forming candle. Returns (candles, last price, % change)."""
    df, q = S.hist.get(sym), S.quotes.get(sym)
    if df is None or df.empty:
        return None, None, None
    if not q or not q["c"]:
        last = float(df["Close"].iloc[-1])
        prev = float(df["Close"].iloc[-2]) if len(df) > 1 else last
        return df, last, (last / prev - 1) * 100
    c, d = float(q["c"]), pd.Timestamp(q["date"])
    base = q.get("prev")
    if sym in S.ex_today:                        # split or bonus today: compare with the adjusted close
        base = df["Close"][df.index < d].iloc[-1]
    pct = (c / float(base) - 1) * 100 if base else 0.0
    if q["o"] and q["h"] and q["l"] and q["v"] and d >= df.index[-1] and d.weekday() < 5:
        bar = [float(q["o"]), max(float(q["h"]), c), min(float(q["l"]), c), c, float(q["v"])]
        tail = df.iloc[-1]
        # before the open and on holidays the feed repeats the previous session
        repeat = d > df.index[-1] and np.allclose(tail[["Open", "High", "Low"]].astype(float), bar[:3], rtol=1e-4)
        if not repeat:
            df = df.copy()
            df.loc[d, OHLCV] = bar
    return df, c, pct


def scale_problem(sym):
    """True when the past candles and NSE's previous close disagree (a split NSE has not listed yet)."""
    df, q = S.hist.get(sym), S.quotes.get(sym)
    if df is None or not q or not q.get("prev") or not q["v"] or sym in S.ex_today:
        return False
    past = df[df.index < pd.Timestamp(q["date"])]["Close"].tail(3)
    return len(past) > 0 and bool((abs(past / float(q["prev"]) - 1) > 0.12).all())


# ═════════════════════════════ INDICATORS ═════════════════════════════
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False).mean()


def raw_stoch(df, n):
    lo, hi = df["Low"].rolling(n).min(), df["High"].rolling(n).max()
    return (100 * (df["Close"] - lo) / (hi - lo).where(hi > lo)).where(hi.isna() | (hi > lo), 50.0)


def indicators(df):
    o = df.copy()
    c = o["Close"]
    o["s1"], o["s2"], o["s3"] = (c.rolling(n).mean() for n in (SMA_FAST, SMA_MID, SMA_SLOW))
    o["vma"] = o["Volume"].rolling(20).mean()
    o["k"] = raw_stoch(o, STOCH_LEN).rolling(STOCH_K_SMOOTH).mean()
    o["d"] = o["k"].rolling(STOCH_D_SMOOTH).mean()

    # Combo Oscillator: four parts, each on a -100..+100 scale, averaged and smoothed.
    # MACD and EMA are measured in ATRs so a Rs 50 stock and a Rs 5,000 stock compare fairly.
    p = COMBO
    tr = pd.concat([o["High"] - o["Low"], (o["High"] - c.shift()).abs(), (o["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    atr = rma(tr, p["atr_len"]).replace(0, np.nan)
    macd = ema(c, p["macd_fast"]) - ema(c, p["macd_slow"])
    macd_part = 100 * np.tanh(2 * (macd - ema(macd, p["macd_signal"])) / atr)
    ema_part = 100 * np.tanh((ema(c, p["ema_fast"]) - ema(c, p["ema_slow"])) / atr / 2)
    move = c.diff()
    up, down = rma(move.clip(lower=0), p["rsi_len"]), rma(-move.clip(upper=0), p["rsi_len"])
    rsi = 100 * up / (up + down).replace(0, np.nan)
    st_d = raw_stoch(o, p["stoch_len"]).rolling(p["stoch_k"]).mean().rolling(p["stoch_d"]).mean()
    combo = (macd_part + ema_part + 2 * (rsi - 50) + 2 * (st_d - 50)) / 4
    o["combo"] = ema(combo, p["smooth"])
    if len(o) < p["ema_slow"]:
        o["combo"] = np.nan
    else:
        o.loc[o.index[: p["macd_slow"]], "combo"] = np.nan
    return o


def volume_poc(df, bins=40):
    """Price level with the most traded volume (each day's volume spread over its high-low range)."""
    lo, hi = df["Low"].min(), df["High"].max()
    if not hi > lo:
        return np.nan
    edges = np.linspace(lo, hi, bins + 1)
    l, h = df["Low"].to_numpy()[:, None], df["High"].to_numpy()[:, None]
    h = np.maximum(h, l + (hi - lo) / bins / 100)
    share = np.clip(np.minimum(h, edges[1:]) - np.maximum(l, edges[:-1]), 0, None) / (h - l)
    vol = (share * df["Volume"].to_numpy()[:, None]).sum(axis=0)
    i = int(vol.argmax())
    return float((edges[i] + edges[i + 1]) / 2)


# ═════════════════════════════ WHICH ONES TO LOOK AT ═════════════════════════════
def crossed(a, b, n=FRESH):
    """True if a crossed above b within the last n sessions and is still above."""
    above = a > b
    fresh = (above & (a.shift() <= b.shift())).tail(n).any()
    return bool(fresh and above.iloc[-1])


def session_share():
    t = now()
    mins = (t.hour * 60 + t.minute) - (9 * 60 + 15)
    return min(1.0, max(0.1, mins / 375))


def signals(o):
    """Bullish hits, bearish hits and volume pace for one stock."""
    if len(o) < 60:
        return [], [], np.nan
    c, last = o["Close"], o.iloc[-1]
    zero = pd.Series(0.0, index=o.index)
    pace = 1.0
    if o.index[-1].date() == now().date() and market_open():
        pace = session_share()                       # compare a half-finished day fairly
    base = o["Volume"].iloc[-21:-1].mean()
    volx = float(last["Volume"] / base / pace) if base else np.nan
    up_day = last["Close"] > c.iloc[-2]
    uptrend = bool(last["Close"] > last["s3"] and last["s2"] > last["s3"])
    before = o.iloc[:-1]
    bull, bear = [], []

    if len(o) >= 200 and last["Close"] >= before["High"].tail(251).max():
        bull.append("52-week high")
    elif last["Close"] > before["High"].tail(50).max():
        bull.append("50-day high breakout")
    if last["Close"] < before["Low"].tail(50).min():
        bear.append("50-day low")
    if volx >= 2:
        (bull if up_day else bear).append("Volume surge up" if up_day else "Volume surge down")
    if crossed(o["combo"], zero):
        bull.append("Combo turned up")
    if crossed(zero, o["combo"]):
        bear.append("Combo turned down")
    if crossed(o["s1"], o["s2"]):
        bull.append("14 crossed above 50 DMA")
    if crossed(o["s2"], o["s1"]):
        bear.append("14 crossed below 50 DMA")
    if crossed(o["s2"], o["s3"]):
        bull.append("Golden cross (50 over 200)")
    if crossed(o["s2"], c):
        bear.append("Broke below 50 DMA")
    if crossed(o["s3"], c):
        bear.append("Broke below 200 DMA")
    touched = (o["Low"].tail(FRESH) <= o["s2"].tail(FRESH) * 1.01).any()
    if uptrend and touched and last["s2"] <= last["Close"] <= last["s2"] * 1.05 and up_day:
        bull.append("Pullback to 50 DMA")
    if crossed(o["k"], o["d"]) and o["k"].tail(FRESH + 2).min() < 25:
        bull.append("Stochastic turning up")
    if crossed(o["d"], o["k"]) and o["k"].tail(FRESH + 2).max() > 80:
        bear.append("Stochastic turning down")
    poc = volume_poc(before.tail(PROFILE_BARS))
    if np.isfinite(poc) and crossed(c, pd.Series(poc, index=o.index)):
        bull.append("Crossed above volume POC")
    return [b for b in bull if BULL.get(b)], [b for b in bear if BEAR.get(b)], volx


def scan(symbols):
    rows = []
    for s in symbols:
        df, last, pct = with_live(s)
        if df is None:
            continue
        bad = scale_problem(s)
        o = indicators(df.tail(420))
        bull, bear, volx = ([], [], np.nan) if bad else signals(o)
        s50 = o["s2"].iloc[-1]
        rows.append(dict(symbol=s, last=last, pct=pct, bull=bull, bear=bear, volx=volx,
                         bull_score=sum(BULL[b] for b in bull), bear_score=sum(BEAR[b] for b in bear),
                         vs50=(last / s50 - 1) * 100 if s50 and np.isfinite(s50) else np.nan,
                         trend=[round(float(x), 2) for x in o["Close"].tail(60)], bad=bad))
    out = pd.DataFrame(rows, columns=["symbol", "last", "pct", "bull", "bear", "volx", "bull_score",
                                      "bear_score", "vs50", "trend", "bad"])
    return out


# ═════════════════════════════ CHART (TradingView's open-source chart library) ═════════════════════════════
CHART_HTML = """
<div class="wrap" tabindex="-1">
  <div class="tools"></div>
  <div class="main">
    <div class="prop"></div>
    <div class="chart"></div>
    <div class="leg l0"></div><div class="leg l1"></div><div class="leg l2"></div>
    <div class="foot"></div>
  </div>
  <div class="rail"><div class="rh"><span>Symbol</span><span>Last</span><span>Chg%</span></div><div class="rows"></div></div>
</div>"""

CHART_CSS = """
.wrap{display:flex;gap:8px;height:max(620px,calc(100vh - 118px));outline:none;color:#131722;background:#fff;
  font:12px -apple-system,BlinkMacSystemFont,"Trebuchet MS",Roboto,Ubuntu,sans-serif}
.main{position:relative;flex:1;min-width:0;border:1px solid #e0e3eb;border-radius:6px;display:flex;flex-direction:column;overflow:hidden}
.chart{flex:1;min-height:0}
.tools{width:38px;border:1px solid #e0e3eb;border-radius:6px;padding:3px 0;display:flex;flex-direction:column;align-items:center;gap:1px;flex:none}
.tools button{width:32px;height:30px;border:0;background:none;border-radius:5px;cursor:pointer;padding:5px;position:relative;color:#131722;flex:0 1 30px;min-height:20px}
.tools svg,.del svg{width:100%;height:100%;fill:none;stroke:currentColor;stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round;display:block}
.tools button:hover{background:#f0f3fa}.tools button.on{background:#e3ebff;color:#2962ff}.tools button:disabled{opacity:.3;cursor:default}
.tools button:focus-visible,.prop button:focus-visible{outline:2px solid #2962ff}
.tools hr{width:22px;border:0;border-top:1px solid #e0e3eb;margin:3px 0;flex:none}
.tools button:hover::after{content:attr(data-tip);position:absolute;left:38px;top:3px;background:#131722;color:#fff;padding:4px 8px;border-radius:4px;white-space:nowrap;z-index:20;pointer-events:none;font:12px sans-serif}
.prop{position:absolute;display:none;left:50%;transform:translateX(-50%);top:8px;z-index:8;gap:4px;align-items:center;background:#fff;border:1px solid #d1d4dc;border-radius:6px;padding:4px 6px;box-shadow:0 2px 6px rgba(0,0,0,.12)}
.prop button{border:0;cursor:pointer;padding:0;background:none;border-radius:4px}.prop .sw{width:18px;height:18px;border:2px solid #fff}.prop .sw.on{outline:2px solid #2962ff}
.prop .wd{width:24px;height:22px;display:flex;align-items:center;justify-content:center}.prop .wd i{width:15px;background:#131722}.prop .wd.on{background:#e3ebff}.prop .del{width:22px;height:22px;padding:2px;color:#d92b3a}
.ask{position:absolute;z-index:9;width:180px;border:1px solid #2962ff;border-radius:4px;padding:4px 6px;font:14px sans-serif;outline:none;background:#fff;color:#131722}
.leg{position:absolute;left:10px;z-index:5;pointer-events:none;line-height:18px;max-width:96%}
.leg b{font-size:14px;font-weight:500;margin-right:10px}.leg .t{white-space:nowrap}.leg span{margin-right:9px;white-space:nowrap}
.leg div{background:rgba(255,255,255,.6);width:fit-content;padding:0 3px;border-radius:3px}
.foot{display:flex;gap:2px;align-items:center;border-top:1px solid #e0e3eb;padding:3px 8px}
.foot button{border:0;background:none;padding:4px 9px;border-radius:4px;cursor:pointer;font:inherit;color:#131722}
.foot button:hover{background:#f0f3fa}.foot button.on{background:#e3ebff;color:#2962ff}.foot i{margin-left:auto;font-style:normal;color:#6a6d78}
.rail{width:272px;border:1px solid #e0e3eb;border-radius:6px;display:flex;flex-direction:column;overflow:hidden}
.rh,.r{display:grid;grid-template-columns:1fr 70px 54px;gap:4px;padding:5px 9px;align-items:center}
.rh{color:#6a6d78;border-bottom:1px solid #e0e3eb}.rh span:nth-child(n+2),.r span:nth-child(n+2){text-align:right;font-variant-numeric:tabular-nums}
.rows{overflow-y:auto;flex:1}.r{cursor:pointer;border-bottom:1px solid #f4f5f8}.r:hover{background:#f0f3fa}
.r.on{background:#e3ebff;box-shadow:inset 3px 0 #2962ff}.r span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:500}
.dot{display:inline-block;width:6px;height:6px;border-radius:50%;margin-right:6px;background:transparent}
.dot.u{background:#089981}.dot.d{background:#f23645}
.up{color:#07806c}.dn{color:#d92b3a}
@media(max-width:800px){.wrap{flex-direction:column;height:auto}.tools{width:auto;flex-direction:row;flex-wrap:wrap;padding:3px}.tools hr{display:none}.tools button{flex:none}.main{height:560px;flex:none}.rail{width:auto;height:320px}}
"""

CHART_JS = r"""
const dt=n=>{n=String(n);return n.slice(0,4)+"-"+n.slice(4,6)+"-"+n.slice(6)};
const URLS=["https://cdn.jsdelivr.net/npm/lightweight-charts@5.4.0/dist/lightweight-charts.standalone.production.mjs",
            "https://unpkg.com/lightweight-charts@5.4.0/dist/lightweight-charts.standalone.production.mjs"];
let libP;
function lib(){ return libP ||= import(URLS[0]).catch(()=>import(URLS[1])).catch(e=>{libP=null;throw e;}); }
const C={up:"#089981",dn:"#f23645",s1:"#131722",s2:"#22b8cf",s3:"#5e35b1",k:"#2962ff",d:"#f57c00",cu:"#22ab4b",cd:"#e53935"};
const nf=(x,d=1)=>x==null?"–":x.toLocaleString("en-IN",{minimumFractionDigits:d,maximumFractionDigits:d});
const vol=v=>v==null?"–":v>=1e7?(v/1e7).toFixed(2)+" Cr":v>=1e5?(v/1e5).toFixed(2)+" L":v>=1e3?(v/1e3).toFixed(1)+" K":String(Math.round(v));

// Volume profile of whatever is visible on screen: bars, value area (70%) and the busiest price (POC)
class Profile{
  constructor(app){this.app=app;const self=this;
    this.v=[{zOrder:()=>"bottom",renderer:()=>({draw:t=>t.useMediaCoordinateSpace(s=>self.draw(s.context,s.mediaSize))})}];}
  paneViews(){return this.v} updateAllViews(){}
  calc(a,b){
    const B=this.app.bars; let lo=1/0,hi=-1/0;
    for(let i=a;i<=b;i++){lo=Math.min(lo,B[i][3]);hi=Math.max(hi,B[i][2]);}
    if(!(hi>lo))return null;
    const n=48,w=(hi-lo)/n,up=Array(n).fill(0),dn=Array(n).fill(0);
    for(let i=a;i<=b;i++){const [,o,h,l,c,v]=B[i],r=Math.max(h-l,w/100),T=c>=o?up:dn;
      const x0=Math.max(0,Math.floor((l-lo)/w)),x1=Math.min(n-1,Math.floor((h-lo)/w));
      for(let x=x0;x<=x1;x++){const f=Math.min(l+r,lo+(x+1)*w)-Math.max(l,lo+x*w);if(f>0)T[x]+=v*f/r;}}
    const tot=up.map((u,i)=>u+dn[i]),max=Math.max(...tot),sum=tot.reduce((p,q)=>p+q,0);
    if(!(max>0))return null;
    const poc=tot.indexOf(max);let i0=poc,i1=poc,acc=max;
    while(acc<.7*sum&&(i0>0||i1<n-1)){const L=i0>0?tot[i0-1]:-1,H=i1<n-1?tot[i1+1]:-1;if(H>=L)acc+=tot[++i1];else acc+=tot[--i0];}
    return{lo,w,n,up,dn,max,poc,i0,i1};
  }
  draw(ctx,size){
    const app=this.app;if(!app.showVP||!app.bars.length)return;
    const r=app.chart.timeScale().getVisibleLogicalRange();if(!r)return;
    const a=Math.max(0,Math.ceil(r.from)),b=Math.min(app.bars.length-1,Math.floor(r.to));if(b-a<2)return;
    const key=a+"_"+b+"_"+app.rev;if(this.key!==key){this.key=key;this.p=this.calc(a,b);}
    const p=this.p;if(!p)return;const full=size.width*.24,Y=x=>app.candle.priceToCoordinate(x);
    for(let i=0;i<p.n;i++){const y1=Y(p.lo+i*p.w),y0=Y(p.lo+(i+1)*p.w);if(y0==null||y1==null)continue;
      const h=Math.max(1,y1-y0-1),inVA=i>=p.i0&&i<=p.i1,u=p.up[i]/p.max*full,d=p.dn[i]/p.max*full;
      ctx.fillStyle=inVA?"rgba(41,98,255,.26)":"rgba(41,98,255,.12)";ctx.fillRect(size.width-u,y0,u,h);
      ctx.fillStyle=inVA?"rgba(245,166,35,.36)":"rgba(245,166,35,.17)";ctx.fillRect(size.width-u-d,y0,d,h);}
    const price=p.lo+(p.poc+.5)*p.w,y=Y(price);
    if(y!=null){ctx.strokeStyle="#d32f2f";ctx.lineWidth=1;ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(size.width-full*1.15,y);ctx.lineTo(size.width,y);ctx.stroke();ctx.setLineDash([]);
      ctx.fillStyle="#d32f2f";ctx.font="11px sans-serif";ctx.textAlign="right";ctx.fillText("POC "+nf(price),size.width-full*1.17,y+4);}
  }
}
class Band{ // shaded 20-80 zone in the stochastic pane
  constructor(app){const self=this;this.app=app;this.v=[{zOrder:()=>"bottom",renderer:()=>({draw:t=>t.useMediaCoordinateSpace(s=>{
    const a=app.k.priceToCoordinate(80),b=app.k.priceToCoordinate(20);if(a==null||b==null)return;
    s.context.fillStyle="rgba(33,150,243,.10)";s.context.fillRect(0,a,s.mediaSize.width,b-a);})})}];}
  paneViews(){return this.v} updateAllViews(){}
}

// ───────────── Drawing tools ─────────────
const ICON={
  cursor:'<path d="M5 3l12 8-5.5 1L9 17z"/>',trend:'<path d="M4 16L16 4"/><circle cx="4" cy="16" r="1.8"/><circle cx="16" cy="4" r="1.8"/>',
  ray:'<path d="M4 15L19 5"/><circle cx="4" cy="15" r="1.8"/><circle cx="11" cy="10.3" r="1.8"/>',hline:'<path d="M1 10h18"/><circle cx="10" cy="10" r="1.8"/>',
  vline:'<path d="M10 1v18"/><circle cx="10" cy="10" r="1.8"/>',channel:'<path d="M2 12L14 3M6 17L18 8"/>',rect:'<rect x="3" y="5" width="14" height="10"/>',
  fibret:'<path d="M2 4h16M2 8h16M2 12h16M2 16h16" /><path d="M4 16L16 4" stroke-dasharray="2 2"/>',
  fibext:'<path d="M9 3h9M9 7h9M9 11h9"/><path d="M2 17l4-7 3 4 5-6" stroke-dasharray="2 1.5"/>',fibtime:'<path d="M2 3v14M5 3v14M9 3v14M17 3v14"/>',
  range:'<path d="M10 3v14M7 6l3-3 3 3M7 14l3 3 3-3M3 2h14M3 18h14"/>',brush:'<path d="M3 15c3-8 5 3 8-3s3-6 6-8"/>',text:'<path d="M4 5V4h12v1M10 4v12M8 16h4"/>',
  magnet:'<path d="M4 3v7a6 6 0 0012 0V3h-4v7a2 2 0 01-4 0V3zM4 6h4M12 6h4"/>',undo:'<path d="M7 4L3 8l4 4M3 8h9a4 4 0 010 8H8"/>',redo:'<path d="M13 4l4 4-4 4M17 8H8a4 4 0 000 8h4"/>',
  hide:'<path d="M1 10s3.5-6 9-6 9 6 9 6-3.5 6-9 6-9-6-9-6z"/><circle cx="10" cy="10" r="2.6"/>',trash:'<path d="M3 5h14M8 5V3h4v2M5 5l1 12h8l1-12M8.5 8v6M11.5 8v6"/>'};
const TOOLS=[["cursor","Select / move (Esc)"],["trend","Trend line (Alt+T)"],["ray","Ray"],["hline","Horizontal line (Alt+H)"],["vline","Vertical line (Alt+V)"],["channel","Parallel channel: 3 clicks"],["rect","Rectangle"],0,
  ["fibret","Fib retracement (Alt+F): swing start, swing end"],["fibext","Fib extension: swing start, swing end, pullback"],["fibtime","Fib time zones: 2 clicks"],0,
  ["range","Measure price and % move"],["brush","Brush"],["text","Text"],0,
  ["magnet","Magnet: snap to open, high, low, close"],["undo","Undo (Ctrl/⌘ Z)"],["redo","Redo (Ctrl/⌘ Shift Z)"],["hide","Hide / show drawings"],["trash","Delete all drawings on this stock"]];
const NEED={trend:2,ray:2,hline:1,vline:1,channel:3,rect:2,fibret:2,fibext:3,fibtime:2,range:2,brush:1e9,text:1};
const FIB=["#787b86","#e53935","#ef8e00","#43a047","#00897b","#0097a7","#2962ff","#8e24aa","#d81b60"];
const SW=["#2962ff","#131722","#e53935","#ef8e00","#089981","#8e24aa"];
const LS={get(k,d){try{return localStorage.getItem(k)??d}catch{return d}},set(k,v){try{localStorage.setItem(k,v)}catch{}}};

class Draw{
  constructor(app){
    this.app=app;this.tool="cursor";this.all={};this.hist={};this.dirty={};this.seq=0;this.cid=Math.random().toString(36).slice(2);
    this.color=LS.get("wc_color",SW[0]);this.width=2;this.magnet=LS.get("wc_magnet","1")==="1";this.hidden=false;this.prims=[];this.sel=null;this.draft=null;
    const box=app.$(".tools");
    for(const t of TOOLS){if(!t){box.append(document.createElement("hr"));continue;}
      const b=document.createElement("button");b.dataset.t=t[0];b.dataset.tip=t[1];b.setAttribute("aria-label",t[1]);b.innerHTML=`<svg viewBox="0 0 20 20">${ICON[t[0]]}</svg>`;
      b.onclick=()=>this.press(t[0]);box.append(b);}
    const p=app.$(".prop");
    for(const c of SW){const b=document.createElement("button");b.className="sw";b.dataset.c=c;b.style.background=c;b.setAttribute("aria-label","Colour "+c);b.onclick=()=>{this.color=c;LS.set("wc_color",c);this.edit(d=>d.color=c);};p.append(b);}
    for(const w of[1,2,3]){const b=document.createElement("button");b.className="wd";b.dataset.w=w;b.setAttribute("aria-label","Thickness "+w);b.innerHTML=`<i style="height:${w}px"></i>`;b.onclick=()=>{this.width=w;this.edit(d=>d.w=w);};p.append(b);}
    const del=document.createElement("button");del.className="del";del.setAttribute("aria-label","Delete this drawing");del.innerHTML=`<svg viewBox="0 0 20 20">${ICON.trash}</svg>`;del.onclick=()=>this.remove();p.append(del);
    this.ui();
  }
  // -- setup --
  attach(){
    const self=this,a=this.app;this.series=[a.candle,a.k,a.combo];
    this.series.forEach((s,i)=>{let req;const view={zOrder:()=>"top",renderer:()=>({draw:t=>t.useMediaCoordinateSpace(x=>self.paint(x.context,i))})};
      s.attachPrimitive({attached(p){req=p.requestUpdate;self.prims[i]=()=>req();},detached(){},updateAllViews(){},paneViews:()=>[view]});});
    const el=this.el=a.$(".chart");
    el.addEventListener("pointerdown",e=>this.down(e),true);
    for(const n of["mousedown","touchstart"])el.addEventListener(n,e=>{if(this.block){e.stopPropagation();if(n==="touchstart")e.preventDefault();}},{capture:true,passive:false});
    el.addEventListener("dblclick",e=>{const h=this.hit(this.at(e));if(h&&h.d.type==="text"){e.stopPropagation();this.ask(h.d,e);}},true);
    this.mv=e=>this.move(e);this.up=e=>this.release(e);
    addEventListener("pointermove",this.mv);addEventListener("pointerup",this.up);addEventListener("pointercancel",this.up);
  }
  destroy(){if(!this.mv)return;removeEventListener("pointermove",this.mv);removeEventListener("pointerup",this.up);removeEventListener("pointercancel",this.up);}
  get sym(){return this.app.shown} get list(){return this.all[this.sym]||=[]}
  late(x){if(x.drawings&&this.wait===x.symbol){this.wait=null;const mine=this.all[x.symbol]||[],ids=new Set(mine.map(d=>d.id));this.all[x.symbol]=[...x.drawings.filter(d=>!ids.has(d.id)),...mine];if(mine.length)this.save();this.ui();this.redraw();}}
  load(sym,items){this.wait=items?null:sym;if(!(sym in this.all))this.all[sym]=items||[];this.sel=null;this.cancel();this.ui();this.redraw();}
  redraw(){for(const r of this.prims)r?.();}
  // -- positions: a point is {t: date of a candle, o: candles to the right of it, p: price} --
  idx(t){
    if(this.mapRev!==this.app.rev){this.mapRev=this.app.rev;this.map=new Map(this.app.bars.map((b,i)=>[b[0],i]));}
    const m=this.map.get(t);if(m!=null)return m;const B=this.app.bars;if(!B.length)return 0;
    if(t<B[0][0])return-Math.round((new Date(B[0][0])-new Date(t))/864e5*5/7);
    const i=B.findIndex(b=>b[0]>=t);return i<0?B.length-1:i;
  }
  lg(q){return this.idx(q.t)+(q.o||0)}
  X(l){const s=this.app.chart.timeScale(),a=s.logicalToCoordinate(0),b=s.logicalToCoordinate(1);return a+(b-a)*l;}
  L(x){const s=this.app.chart.timeScale(),a=s.logicalToCoordinate(0),b=s.logicalToCoordinate(1);return(x-a)/(b-a);}
  at(e){const r=this.el.getBoundingClientRect(),x=e.clientX-r.left;let y=e.clientY-r.top,pane=-1,top=0;
    this.app.chart.panes().forEach((p,i)=>{const h=p.getHeight();if(y>=top&&y<=top+h&&pane<0){pane=i;this.tops=top;}top+=h+1;});
    if(x<0||x>this.app.chart.timeScale().width())pane=-1;return{x,y:pane<0?y:y-this.tops,rawY:y,pane};}
  inPane(e,pane){const r=this.el.getBoundingClientRect();let top=0;this.app.chart.panes().slice(0,pane).forEach(p=>top+=p.getHeight()+1);return{x:e.clientX-r.left,y:e.clientY-r.top-top,pane};}
  point(m,free){
    const B=this.app.bars,l=this.L(m.x),li=free?Math.round(l*100)/100:Math.round(l),i=Math.max(0,Math.min(B.length-1,Math.floor(li)));
    let p=this.series[m.pane].coordinateToPrice(m.y);
    if(this.magnet&&!free&&m.pane===0&&li>=0&&li<B.length){let best=13;for(const v of B[li].slice(1,5)){const d=Math.abs(this.candleY(v)-m.y);if(d<best){best=d;p=v;}}}
    return{t:B[i][0],o:Math.round((li-i)*100)/100,p:Math.round(p*100)/100};
  }
  candleY(p){return this.app.candle.priceToCoordinate(p)}
  // -- shapes: every drawing becomes simple lines, fills and labels; the same list is used to paint and to click --
  shapes(d,pane){
    const W=this.app.chart.timeScale().width(),H=this.app.chart.panes()[pane].getHeight(),S=this.series[d.pane],out=[];
    const P=d.pts.map(q=>({l:this.lg(q),p:q.p,y:S.priceToCoordinate(q.p)}));for(const q of P)q.x=this.X(q.l);
    const c=d.color,w=d.w||2,seg=(x1,y1,x2,y2,o={})=>out.push({k:"seg",x1,y1,x2,y2,c,w,...o}),txt=(x,y,s,o={})=>out.push({k:"txt",x,y,s,c,...o}),fill=(pts,f)=>out.push({k:"fill",pts,f});
    const box=(x1,y1,x2,y2,f)=>fill([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],f),[A,B,D]=P,dp=d.pane?2:1;
    if(d.type==="vline"){seg(A.x,0,A.x,H);if(pane===0)txt(A.x+5,H-8,d.pts[0].o?"":d.pts[0].t);return{out,P:pane===d.pane?P:[]};}
    if(d.type==="fibtime"){
      const u=B?Math.max(1,Math.abs(B.l-A.l))*(B.l<A.l?-1:1):1;
      this.app.data.fib.time.forEach((n,i)=>{const x=this.X(A.l+u*n),k=FIB[i%FIB.length];if(x<-1||x>W+1)return;seg(x,0,x,H,{c:k,w:1});if(pane===0)txt(x+4,H-8,String(n),{c:k});});
      if(B&&pane===d.pane)seg(A.x,A.y,B.x,B.y,{w:1,dash:[4,4],c:"#787b86"});return{out,P:pane===d.pane?P:[]};}
    if(pane!==d.pane)return{out,P:[]};
    if(d.type==="hline"){seg(0,A.y,W,A.y);txt(W-6,A.y-5,nf(A.p,dp),{a:"right"});}
    else if(d.type==="text")txt(A.x+9,A.y+5,d.text||"",{size:14,body:1});
    else if(d.type==="brush"){for(let i=1;i<P.length;i++)seg(P[i-1].x,P[i-1].y,P[i].x,P[i].y);}
    else if(!B){}
    else if(d.type==="trend")seg(A.x,A.y,B.x,B.y);
    else if(d.type==="ray"){let x=B.x,y=B.y;const dx=B.x-A.x,dy=B.y-A.y,n=Math.hypot(dx,dy);if(n>0){x=A.x+dx/n*6000;y=A.y+dy/n*6000;}seg(A.x,A.y,x,y);}
    else if(d.type==="rect"){box(A.x,A.y,B.x,B.y,c+"26");seg(A.x,A.y,B.x,A.y);seg(B.x,A.y,B.x,B.y);seg(B.x,B.y,A.x,B.y);seg(A.x,B.y,A.x,A.y);}
    else if(d.type==="channel"){
      seg(A.x,A.y,B.x,B.y);if(D){const base=B.l===A.l?A.p:A.p+(B.p-A.p)*(D.l-A.l)/(B.l-A.l),k=D.p-base,ya=S.priceToCoordinate(A.p+k),yb=S.priceToCoordinate(B.p+k),
        ma=S.priceToCoordinate(A.p+k/2),mb=S.priceToCoordinate(B.p+k/2);
        fill([[A.x,A.y],[B.x,B.y],[B.x,yb],[A.x,ya]],c+"1f");seg(A.x,ya,B.x,yb);seg(A.x,ma,B.x,mb,{w:1,dash:[5,4]});}}
    else if(d.type==="range"){
      const up=B.p>=A.p,k=up?C.up:C.dn,m=(A.x+B.x)/2,h=Math.max(28,Math.abs(A.x-B.x)/2),x1=m-h,x2=m+h,v=B.p-A.p;box(x1,A.y,x2,B.y,k+"26");seg(x1,A.y,x2,A.y,{c:k,w:1});seg(x1,B.y,x2,B.y,{c:k,w:1});seg(m,A.y,m,B.y,{c:k,w:1});
      const q=up?6:-6;seg(m,B.y,m-5,B.y+q,{c:k,w:1});seg(m,B.y,m+5,B.y+q,{c:k,w:1});
      txt(m,B.y+(up?-9:17),`${v>=0?"+":""}${nf(v,dp)}${d.pane||!A.p?"":` (${(v/A.p*100).toFixed(2)}%)`}  ${Math.round(B.l-A.l)} bars`,{a:"center",c:k});}
    else if(d.type==="fibret"||d.type==="fibext"){
      const ext=d.type==="fibext";seg(A.x,A.y,B.x,B.y,{w:1,dash:[4,4],c:"#787b86"});if(ext&&D)seg(B.x,B.y,D.x,D.y,{w:1,dash:[4,4],c:"#787b86"});
      if(!ext||D){const Q=ext?[B,D]:[A,B],x1=Math.min(Q[0].x,Q[1].x),x2=Math.max(Q[0].x,Q[1].x,x1+130);let prev=null;
        (ext?this.app.data.fib.extension:this.app.data.fib.retracement).forEach((v,i)=>{
          const p=ext?D.p+(B.p-A.p)*v:B.p+(A.p-B.p)*v,y=S.priceToCoordinate(p),k=FIB[i%FIB.length];if(y==null)return;
          if(prev!=null)box(x1,prev,x2,y,k+"1c");prev=y;seg(x1,y,x2,y,{c:k,w:1});const s=`${v} (${nf(p,dp)})`,inside=x1<105;txt(inside?x1+4:x1-5,inside?y-4:y+4,s,{c:k,a:inside?"left":"right"});});}}
    return{out,P};
  }
  paint(ctx,pane){
    if(this.app.shown==null)return;const L=this.hidden?[]:this.list.slice();if(this.draft)L.push(this.draft);
    for(const d of L){let g;try{g=this.shapes(d,pane);}catch{continue;}
      ctx.save();ctx.lineCap="round";
      for(const s of g.out)if(s.k==="fill"){ctx.fillStyle=s.f;ctx.beginPath();s.pts.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));ctx.fill();}
      for(const s of g.out){
        if(s.k==="seg"){ctx.strokeStyle=s.c;ctx.lineWidth=s.w;ctx.setLineDash(s.dash||[]);ctx.beginPath();ctx.moveTo(s.x1,s.y1);ctx.lineTo(s.x2,s.y2);ctx.stroke();}
        else if(s.k==="txt"&&s.s){ctx.font=`${s.size?"600 ":""}${s.size||11}px -apple-system,"Trebuchet MS",Roboto,sans-serif`;ctx.textAlign=s.a||"left";ctx.setLineDash([]);ctx.lineWidth=3;ctx.strokeStyle="rgba(255,255,255,.85)";ctx.strokeText(s.s,s.x,s.y);ctx.fillStyle=s.c;ctx.fillText(s.s,s.x,s.y);}}
      if((d===this.draft||d.id===this.sel)&&d.type!=="brush"){ctx.setLineDash([]);for(const p of g.P){ctx.beginPath();ctx.arc(p.x,p.y,5,0,7);ctx.fillStyle="#fff";ctx.fill();ctx.lineWidth=2;ctx.strokeStyle="#2962ff";ctx.stroke();}}
      ctx.restore();}
  }
  hit(m){
    if(m.pane<0||this.hidden||this.app.shown==null)return null;
    for(const d of this.list.slice().reverse()){
      const g=this.shapes(d,m.pane);
      if(d.type!=="brush"){const h=g.P.findIndex(p=>Math.hypot(p.x-m.x,p.y-m.y)<9);if(h>=0&&(d.id===this.sel||d.type!=="text"))return{d,h};}
      for(const s of g.out){
        if(s.k==="seg"){const dx=s.x2-s.x1,dy=s.y2-s.y1,n=dx*dx+dy*dy,t=n?Math.max(0,Math.min(1,((m.x-s.x1)*dx+(m.y-s.y1)*dy)/n)):0;if(Math.hypot(s.x1+t*dx-m.x,s.y1+t*dy-m.y)<6)return{d,h:-1};}
        else if(s.body&&m.x>s.x-4&&m.x<s.x+s.s.length*8+4&&m.y>s.y-16&&m.y<s.y+6)return{d,h:-1};}}
    return null;
  }
  // -- mouse and touch --
  down(e){
    this.block=false;if(e.button||this.app.shown==null)return;const m=this.at(e);if(m.pane<0)return;
    const take=()=>{this.block=true;this.app.$(".wrap").focus({preventScroll:true});};
    if(this.tool!=="cursor"){
      take();if(!this.app.bars.length)return;
      if(this.draft){this.fix(this.inPane(e,this.draft.pane));}
      else{const q=this.point(m,this.tool==="brush");this.draft={id:Date.now().toString(36)+Math.random().toString(36).slice(2,6),type:this.tool,pane:m.pane,color:this.color,w:this.width,pts:[q]};this.placed=1;
        if(this.tool==="text"){const d=this.draft;this.draft=null;this.ask(d,e,true);return;}
        if(NEED[this.tool]===1)return this.finish();if(this.tool!=="brush")this.draft.pts.push({...q});}
      this.press0={x:e.clientX,y:e.clientY};this.redraw();return;}
    const h=this.hit(m);
    if(h){take();this.sel=h.d.id;this.drag={d:h.d,h:h.h,pane:h.d.pane,from:this.inPane(e,h.d.pane),pts:JSON.parse(JSON.stringify(h.d.pts)),before:JSON.stringify(this.list),moved:false};this.drag.l0=this.L(this.drag.from.x);this.drag.p0=this.series[h.d.pane].coordinateToPrice(this.drag.from.y);}
    else this.sel=null;this.ui();this.redraw();
  }
  move(e){
    if(!this.el||this.app.shown==null)return;
    if(this.draft){const m=this.inPane(e,this.draft.pane);
      if(this.draft.type==="brush"){if(this.press0&&Math.hypot(e.clientX-this.press0.x,e.clientY-this.press0.y)>4&&this.draft.pts.length<300){this.press0={x:e.clientX,y:e.clientY};this.draft.pts.push(this.point(m,true));}}
      else this.draft.pts[this.draft.pts.length-1]=this.point(m);this.redraw();return;}
    if(this.drag){const g=this.drag,m=this.inPane(e,g.pane);if(!g.moved&&Math.hypot(m.x-g.from.x,m.y-g.from.y)<3)return;g.moved=true;
      if(g.h>=0)g.d.pts[g.h]=this.point(m);
      else{const dl=Math.round(this.L(m.x)-g.l0),dp=this.series[g.pane].coordinateToPrice(m.y)-g.p0,n=this.app.bars.length;
        g.d.pts=g.pts.map(q=>{const l=this.lg(q)+dl,i=Math.max(0,Math.min(n-1,Math.floor(l)));return{t:this.app.bars[i][0],o:Math.round((l-i)*100)/100,p:Math.round((q.p+dp)*100)/100};});}
      this.redraw();return;}
    if(e.composedPath().includes(this.el)){const m=this.at(e);this.el.style.cursor=this.tool!=="cursor"?"crosshair":m.pane>=0&&this.hit(m)?"pointer":"";}
  }
  release(e){
    if(this.draft&&this.press0){
      if(this.draft.type==="brush"){if(this.draft.pts.length>2)this.finish();else this.cancel();}
      else if(Math.hypot(e.clientX-this.press0.x,e.clientY-this.press0.y)>8)this.fix(this.inPane(e,this.draft.pane));   // press-drag-release also works
      this.press0=null;}
    if(this.drag){const g=this.drag;this.drag=null;if(g.moved)this.commit(g.before);}
  }
  fix(m){const d=this.draft,q=this.point(m);d.pts[d.pts.length-1]=q;const a=d.pts[d.pts.length-2];if(a&&a.t===q.t&&a.o===q.o&&a.p===q.p)return;
    if(d.pts.length>=NEED[d.type])this.finish();else{d.pts.push({...q});this.redraw();}}
  finish(){const d=this.draft,b=JSON.stringify(this.list);this.draft=null;this.press0=null;this.list.push(d);this.sel=d.id;this.tool="cursor";this.hidden=false;this.commit(b);}
  cancel(){this.draft=null;this.press0=null;this.drag=null;this.tool="cursor";this.app.$(".ask")?.remove();this.ui();this.redraw();}
  ask(d,e,isNew){
    e.preventDefault();this.app.$(".ask")?.remove();const r=this.app.$(".main").getBoundingClientRect(),i=document.createElement("input");i.className="ask";i.placeholder="Type, then Enter";i.maxLength=120;i.value=d.text||"";
    i.style.left=Math.min(r.width-190,e.clientX-r.left)+"px";i.style.top=(e.clientY-r.top-14)+"px";let done=false;
    const end=ok=>{if(done)return;done=true;const v=i.value.trim();i.remove();if(ok&&v){const b=JSON.stringify(this.list);d.text=v;if(isNew)this.list.push(d);this.sel=d.id;this.tool="cursor";this.commit(b);}else if(isNew)this.cancel();};
    i.onkeydown=x=>{x.stopPropagation();if(x.key==="Enter")end(true);if(x.key==="Escape")end(false);};i.onblur=()=>end(true);this.app.$(".main").append(i);setTimeout(()=>i.focus(),30);
  }
  // -- changes, undo, saving --
  get h(){return this.hist[this.sym]||={u:[],r:[]}}
  commit(before){this.h.u.push(before);if(this.h.u.length>60)this.h.u.shift();this.h.r=[];this.save();}
  save(){if(this.wait!==this.sym)this.dirty[this.sym]=this.list;this.ui();this.redraw();clearTimeout(this.t);this.t=setTimeout(()=>this.push(),300);}
  push(){clearTimeout(this.t);if(!Object.keys(this.dirty).length)return;this.seq++;this.app.sendState("draw",{cid:this.cid,seq:this.seq,changes:JSON.parse(JSON.stringify(this.dirty))});}
  ack(a){if(a&&a[0]===this.cid&&a[1]===this.seq)this.dirty={};}
  step(from,to){if(!from.length)return;to.push(JSON.stringify(this.list));this.all[this.sym]=JSON.parse(from.pop());this.sel=null;this.save();}
  edit(f){const d=this.list.find(x=>x.id===this.sel);if(!d)return;const b=JSON.stringify(this.list);f(d);this.commit(b);}
  remove(){const i=this.list.findIndex(x=>x.id===this.sel);if(i<0)return;const b=JSON.stringify(this.list);this.list.splice(i,1);this.sel=null;this.commit(b);}
  press(t){
    if(t==="magnet"){this.magnet=!this.magnet;LS.set("wc_magnet",this.magnet?"1":"0");}
    else if(this.app.shown==null)return;
    else if(t==="undo")this.step(this.h.u,this.h.r);else if(t==="redo")this.step(this.h.r,this.h.u);
    else if(t==="hide"){this.hidden=!this.hidden;this.sel=null;}
    else if(t==="trash"){if(this.list.length){const b=JSON.stringify(this.list);this.all[this.sym]=[];this.sel=null;this.commit(b);}}
    else{this.cancel();this.tool=t;this.sel=null;}
    this.ui();this.redraw();
  }
  key(e){ // returns true when the key was used
    if(e.key==="Escape"){this.sel=null;this.cancel();return true;}
    if((e.key==="Delete"||e.key==="Backspace")&&this.sel){this.remove();return true;}
    if((e.ctrlKey||e.metaKey)&&e.code==="KeyZ"){this.press(e.shiftKey?"redo":"undo");return true;}
    const t=e.altKey&&!e.ctrlKey&&!e.metaKey&&{KeyT:"trend",KeyH:"hline",KeyV:"vline",KeyF:"fibret"}[e.code];if(t){this.press(t);return true;}
  }
  ui(){
    const S=this.sym!=null,L=S?this.list:[],H=S?this.h:{u:[],r:[]},d=L.find(x=>x.id===this.sel);
    for(const b of this.app.$(".tools").querySelectorAll("button")){const t=b.dataset.t;b.classList.toggle("on",t===this.tool||(t==="magnet"&&this.magnet)||(t==="hide"&&this.hidden));
      b.disabled=(t==="undo"&&!H.u.length)||(t==="redo"&&!H.r.length)||(t==="trash"&&!L.length);}
    const p=this.app.$(".prop"),fib=d&&(d.type.startsWith("fib")||d.type==="range");p.style.display=d?"flex":"none";
    for(const b of p.querySelectorAll(".sw,.wd")){b.style.display=fib||(b.className.startsWith("wd")&&d?.type==="text")?"none":"";if(d)b.classList.toggle("on",b.dataset.c===d.color||+b.dataset.w===(d.w||2));}
    if(this.el){this.el.style.touchAction=this.tool!=="cursor"?"none":"";this.el.style.cursor=this.tool!=="cursor"?"crosshair":"";}
  }
}

class App{
  constructor(root){
    this.$=q=>root.querySelector(q);this.bars=[];this.rev=0;this.range=126;this.showVP=true;
    this.onKey=e=>{
      const t=e.composedPath()[0];if(t.closest&&t.closest("input,textarea,select,[role=combobox],[role=listbox],[role=grid],[contenteditable=true],canvas[data-testid]"))return;
      if(!this.$(".wrap")?.offsetParent)return;
      if(this.draw?.key(e)){e.preventDefault();return;}
      if(e.key!=="ArrowDown"&&e.key!=="ArrowUp")return;
      const L=this.data.rail.map(r=>r[0]);if(!L.length)return;let i=L.indexOf(this.sel);
      i=e.key==="ArrowDown"?Math.min(L.length-1,i+1):Math.max(0,i-1);e.preventDefault();this.pick(L[i],180);
    };
    document.addEventListener("keydown",this.onKey);
    const f=this.$(".foot");
    for(const[n,b]of[["1M",21],["3M",63],["6M",126],["1Y",250],["5Y",1240],["All",1e5]]){const x=document.createElement("button");x.textContent=n;
      x.onclick=()=>{this.range=b;this.zoom();};x.dataset.b=b;f.append(x);}
    const vp=document.createElement("button");vp.textContent="Volume profile";vp.className="on";
    vp.onclick=()=>{this.showVP=!this.showVP;vp.classList.toggle("on",this.showVP);this.rev++;this.candle?.applyOptions({});};f.append(vp);
    this.info=document.createElement("i");f.append(this.info);this.draw=new Draw(this);
  }
  async build(){
    const L=this.L=await lib();const el=this.$(".chart");
    const ch=this.chart=L.createChart(el,{autoSize:true,layout:{attributionLogo:false,background:{color:"#fff"},textColor:"#131722",fontSize:11,panes:{separatorColor:"#e0e3eb"}},
      grid:{vertLines:{color:"#f0f3fa"},horzLines:{color:"#f0f3fa"}},crosshair:{mode:0},rightPriceScale:{borderColor:"#e0e3eb",minimumWidth:74},
      timeScale:{borderColor:"#e0e3eb",rightOffset:6,minBarSpacing:.15},localization:{locale:"en-IN"}});
    const line=(color,pane,o={})=>ch.addSeries(L.LineSeries,{color,priceFormat:{type:"price",precision:1,minMove:.1},lineWidth:2,priceLineVisible:false,crosshairMarkerVisible:false,...o},pane);
    this.vol=ch.addSeries(L.HistogramSeries,{priceScaleId:"v",priceLineVisible:false,lastValueVisible:false,priceFormat:{type:"volume"}},0);
    this.vma=line("#131722",0,{priceScaleId:"v",lineWidth:1,lastValueVisible:false});
    ch.priceScale("v",0).applyOptions({scaleMargins:{top:.86,bottom:0}});
    this.s3=line(C.s3,0);this.s2=line(C.s2,0);this.s1=line(C.s1,0);
    this.candle=ch.addSeries(L.CandlestickSeries,{upColor:C.up,downColor:C.dn,wickUpColor:C.up,wickDownColor:C.dn,borderVisible:false,priceFormat:{type:"price",precision:1,minMove:.1}},0);
    this.candle.priceScale().applyOptions({scaleMargins:{top:.12,bottom:.16}});
    this.candle.attachPrimitive(new Profile(this));
    const osc={priceFormat:{type:"price",precision:2,minMove:.01}};
    this.k=line(C.k,1,{...osc,autoscaleInfoProvider:()=>({priceRange:{minValue:0,maxValue:100}})});this.d=line(C.d,1,osc);
    for(const p of[80,50,20])this.k.createPriceLine({price:p,color:"#9598a1",lineWidth:1,lineStyle:2,axisLabelVisible:false});
    this.k.attachPrimitive(new Band(this));
    this.combo=line(C.cu,2,osc);this.combo.createPriceLine({price:0,color:"#9598a1",lineWidth:1,lineStyle:2,axisLabelVisible:false});
    this.combo.priceScale().applyOptions({scaleMargins:{top:.24,bottom:.08}});
    this.draw.attach();
    this.marks=L.createSeriesMarkers(this.combo,[],{autoScale:false});
    const p=ch.panes();p[0].setStretchFactor(62);p[1].setStretchFactor(22);p[2].setStretchFactor(22);
    ch.subscribeCrosshairMove(e=>{const i=e.logical;this.legend(i!=null&&i>=0&&i<this.bars.length&&e.point?Math.round(i):this.bars.length-1);});
    this.ro=new ResizeObserver(()=>requestAnimationFrame(()=>this.place()));this.ro.observe(el);
  }
  // Prices arrive as plain columns; the averages and stochastic are worked out here
  expand(x,D){
    const n=x.d.length,mean=(a,w)=>{const r=Array(n).fill(null);let t=0,k=0;for(let i=0;i<n;i++){const v=a[i];if(v==null){t=0;k=0;continue;}t+=v;k++;if(k>w){t-=a[i-w];k=w;}if(k===w)r[i]=t/w;}return r;};
    const[L,ks,ds]=D.stoch,raw=Array(n).fill(null);
    for(let i=L-1;i<n;i++){let h=-1/0,l=1/0;for(let j=i-L+1;j<=i;j++){if(x.h[j]>h)h=x.h[j];if(x.l[j]<l)l=x.l[j];}raw[i]=h>l?100*(x.c[i]-l)/(h-l):50;}
    const k=mean(raw,ks),d=mean(k,ds),[s1,s2,s3]=D.sma.map(w=>mean(x.c,w)),vm=mean(x.v,20);
    return x.d.map((t,i)=>[dt(t),x.o[i],x.h[i],x.l[i],x.c[i],x.v[i],vm[i],s1[i],s2[i],s3[i],k[i],d[i],x.x[i]]);
  }
  async update(data){
    this.data=data;this.draw.ack(data.ack);this.store||=new Map();
    for(const x of[data.stock,...data.next]){const old=this.store.get(x.symbol);if(!old||old.rev!==x.rev)this.store.set(x.symbol,x);else{old.drawings=x.drawings;old.name=x.name;}}
    if(this.store.size>40)for(const k of this.store.keys()){if(this.store.size<=30)break;if(k!==data.stock.symbol&&k!==this.want)this.store.delete(k);}
    this.info.textContent=data.status;
    if(this.want&&data.stock.symbol!==this.want&&Date.now()-this.wantAt<15000){this.rail();return;}  // an older reply arrived late
    this.want=null;this.sel=data.stock.symbol;this.rail();await this.show(this.store.get(this.sel));
  }
  async show(x){
    this.target=x;
    try{await(this.ready||=this.build());}catch(e){this.ready=null;this.$(".l0").textContent="The chart library could not load. Check that cdn.jsdelivr.net is not blocked on your network.";return;}
    if(this.dead||this.target!==x)return;
    const fresh=this.shown!==x.symbol;this.name=x.name;
    if(!fresh&&this.rev0===x.rev){this.draw.late(x);return;}                     // nothing new
    this.rev0=x.rev;const n0=this.bars.length,B=this.bars=(x.bars||=this.expand(x,this.data));this.rev++;
    const S=j=>B.map(b=>b[j]==null?{time:b[0]}:{time:b[0],value:b[j]}),ts=this.chart.timeScale(),view=fresh?null:ts.getVisibleLogicalRange();
    this.candle.setData(B.map(b=>({time:b[0],open:b[1],high:b[2],low:b[3],close:b[4]})));
    this.vol.setData(B.map(b=>({time:b[0],value:b[5],color:b[4]>=b[1]?"rgba(8,153,129,.45)":"rgba(242,54,69,.42)"})));
    this.vma.setData(S(6));this.s1.setData(S(7));this.s2.setData(S(8));this.s3.setData(S(9));this.k.setData(S(10));this.d.setData(S(11));
    this.combo.setData(B.map(b=>b[12]==null?{time:b[0]}:{time:b[0],value:b[12],color:b[12]>=0?C.cu:C.cd}));
    const m=[];for(let i=1;i<B.length;i++){const a=B[i-1][12],b=B[i][12];if(a==null||b==null)continue;
      if(a<=0&&b>0)m.push({time:B[i][0],position:"belowBar",shape:"arrowUp",color:C.cu});
      if(a>=0&&b<0)m.push({time:B[i][0],position:"aboveBar",shape:"arrowDown",color:C.cd});}
    this.marks.setMarkers(m);
    if(fresh){this.shown=x.symbol;this.draw.load(x.symbol,x.drawings);this.zoom();}
    else{this.draw.late(x);if(view&&B.length-n0>1)ts.setVisibleLogicalRange({from:view.from+B.length-n0,to:view.to+B.length-n0});}  // older years were added: stay on the same dates
    this.legend(B.length-1);this.place();
  }
  zoom(){const n=this.bars.length;if(!n)return;this.chart.timeScale().setVisibleLogicalRange({from:Math.max(-1,n-this.range),to:n+5});
    this.candle.priceScale().applyOptions({autoScale:true});
    this.$(".foot").querySelectorAll("[data-b]").forEach(x=>x.classList.toggle("on",+x.dataset.b===this.range));}
  place(){if(!this.chart)return;let y=6;this.chart.panes().forEach((p,i)=>{const e=this.$(".l"+i);if(e)e.style.top=y+"px";y+=p.getHeight()+1;});}
  legend(i){
    const b=this.bars[i];if(!b)return;const pr=i?this.bars[i-1][4]:b[1],ch=b[4]-pr,cl=ch>=0?"up":"dn",col=(c,t)=>`<span style="color:${c}">${t}</span>`;
    const l=this.$(".l0"),[a1,a2,a3]=this.data.sma,last=i===this.bars.length-1;
    l.innerHTML=`<div class="t"><b></b>${["O","H","L","C"].map((n,j)=>`<span>${n}<span class="${cl}" style="margin:0">${nf(b[j+1])}</span></span>`).join("")}<span class="${cl}">${ch>=0?"+":""}${nf(ch)} (${ch>=0?"+":""}${(ch/pr*100).toFixed(2)}%)</span>${last?"":`<span style="color:#6a6d78">${b[0]}</span>`}</div>`+
      `<div>SMA ${a1} close &nbsp;${col(C.s1,nf(b[7]))}</div><div>SMA ${a2} close &nbsp;${col("#0b8fa3",nf(b[8]))}</div><div>Vol 20 &nbsp;${col(b[4]>=b[1]?"#07806c":"#d92b3a",vol(b[5]))}${col(C.s1,vol(b[6]))}</div><div>SMA ${a3} close &nbsp;${col(C.s3,nf(b[9]))}</div>`;
    l.querySelector("b").textContent=this.name;
    this.$(".l1").innerHTML=`<div>Stoch ${this.data.stoch.join(" ")} &nbsp;${col(C.k,nf(b[10],2))}${col("#c66300",nf(b[11],2))}</div>`;
    this.$(".l2").innerHTML=`<div><span>Combo Oscillator</span>${col(b[12]>=0?"#16873a":C.cd,nf(b[12],2))}</div>`;
  }
  rail(){
    const box=this.$(".rows"),R=this.data.rail,ids=R.map(r=>r[0]).join();
    if(ids!==this.ids){this.ids=ids;box.replaceChildren(...R.map(r=>{const d=document.createElement("div");d.className="r";d.dataset.s=r[0];
      const a=document.createElement("span"),dot=document.createElement("i");dot.className="dot";a.append(dot,r[0]);d.append(a,document.createElement("span"),document.createElement("span"));
      d.onclick=()=>this.pick(r[0],0);return d;}));this.mark(true);}
    R.forEach((r,i)=>{const d=box.children[i];d.title=r[4];d.querySelector(".dot").className="dot "+r[3];d.children[1].textContent=nf(r[1]);
      d.children[2].textContent=r[2]==null?"–":r[2].toFixed(2)+"%";d.children[2].className=r[2]>=0?"up":"dn";});
    this.mark();
  }
  mark(scroll){for(const d of this.$(".rows").children){const on=d.dataset.s===(this.want||this.sel);if(on&&(scroll||!d.classList.contains("on"))){
      const b=this.$(".rows"),t=d.offsetTop-b.offsetTop;if(t<b.scrollTop||t>b.scrollTop+b.clientHeight-30)b.scrollTop=t-b.clientHeight/2;}
      d.classList.toggle("on",on);}}
  pick(s,wait){this.draw.cancel();this.draw.push();const ready=this.store?.get(s);this.want=this.sel=s;this.wantAt=Date.now();this.mark();clearTimeout(this.t);this.t=setTimeout(()=>{this.wantAt=Date.now();this.send("pick",s);},wait);if(ready)this.show(ready);}
  destroy(){this.dead=true;this.draw.destroy();document.removeEventListener("keydown",this.onKey);clearTimeout(this.t);this.ro?.disconnect();this.chart?.remove();}
}
const apps=new WeakMap();
export default function(component){
  const{data,parentElement,setTriggerValue,setStateValue}=component;
  let app=apps.get(parentElement);if(!app){app=new App(parentElement);apps.set(parentElement,app);}
  app.send=setTriggerValue;app.sendState=setStateValue;app.update(data);
  return()=>{app.destroy();apps.delete(parentElement);};
}
"""

chart = st.components.v2.component("watchlist_chart", html=CHART_HTML, css=CHART_CSS, js=CHART_JS)


def stock_data(sym, name):
    """Everything the chart needs for one stock. Kept until its prices change."""
    df, q = S.hist.get(sym), S.quotes.get(sym) or {}
    rev = f"{id(df)}-{q.get('c')}-{q.get('v')}-{q.get('date')}"
    kept = CHART_CACHE.get(sym)
    if kept is None or kept["rev"] != rev:
        o = indicators(with_live(sym)[0])
        kept = dict(symbol=sym, rev=rev, d=[int(x) for x in o.index.strftime("%Y%m%d")], v=[int(x) for x in o["Volume"]],
                    x=[None if x != x else round(x, 2) for x in o["combo"].tolist()],
                    **{c[0].lower(): o[c].round(2).tolist() for c in UNITS})
        if len(CHART_CACHE) > 60:
            CHART_CACHE.clear()
        CHART_CACHE[sym] = kept
    return kept | {"name": name, "drawings": D.get(sym)}


@st.cache_resource(show_spinner=False)
def chart_cache(version):
    return {}


CHART_CACHE = chart_cache(APP_VERSION)


# ═════════════════════════════ PAGES ═════════════════════════════
def go(page, sym=None):
    st.session_state.page = page
    if sym:
        st.session_state.sym = sym


def status_line():
    if not S.quotes:
        return "Live prices are on their way" if S.hist else "Loading"
    t = S.feed_time[11:16] if S.feed_time[:10] == now().strftime("%Y-%m-%d") else S.feed_time
    return f"NSE prices as of {t}"


NO_SCAN = pd.DataFrame({c: pd.Series(dtype=float) for c in ["symbol", "last", "pct", "bull", "bear", "volx", "bull_score", "bear_score",
                                                             "vs50", "trend", "bad"]})


def loading_bar():
    """Progress of the background download, only while there is something to wait for."""
    if S.progress and (not S.hist or S.progress[1].startswith(("Charts are ready", "Adding"))):
        st.progress(min(1.0, S.progress[0]), S.progress[1])


def look_list(sc, side, min_score=3):
    col = f"{side}_score"
    return sc[sc[col] >= min_score].sort_values([col, "volx"], ascending=False)


def page_charts(wl, names):
    symbols = wl["nse_symbol"].tolist()
    if st.session_state.get("sym") is None and symbols:
        st.session_state.sym = symbols[0]

    def searched():
        v = st.session_state.find
        if v:
            st.session_state.sym = clean_symbol(v.split(" · ")[0])
        st.session_state.find = None

    c1, c2, c3 = st.columns([3, 3, 4], vertical_alignment="center")
    st.session_state.setdefault("show", "All")
    show = c1.segmented_control("Show", ["Look at", "Warnings", "All"], key="show",
                                label_visibility="collapsed", required=True)
    opts = [f"{s} · {n}" for s, n in (names | dict(zip(symbols, wl["company_name"]))).items()]
    c2.selectbox("Find", opts, index=None, key="find", on_change=searched, accept_new_options=True,
                 placeholder="Open any NSE stock", label_visibility="collapsed")

    sc = S.scan if S.scan is not None else NO_SCAN
    view = {"Look at": lambda: look_list(sc, "bull"), "Warnings": lambda: look_list(sc, "bear")}.get(show, lambda: sc)()
    rail = [[r.symbol, round(r.last, 2), round(r.pct, 2),
             "u" if r.bull_score >= 3 and r.bull_score >= r.bear_score else "d" if r.bear_score >= 3 else "",
             ", ".join(r.bull + r.bear)] for r in view.itertuples()]
    if show != st.session_state.get("last_show"):          # jump to the first stock of the new list
        if st.session_state.get("last_show") and rail and st.session_state.sym not in [r[0] for r in rail]:
            st.session_state.sym = rail[0][0]
        st.session_state.last_show = show
    sym = st.session_state.sym

    name = dict(zip(symbols, wl["company_name"])).get(sym) or names.get(sym, sym)
    with c3:
        if sym not in symbols:
            a, b = st.columns([1, 1], vertical_alignment="center")
            which = a.selectbox("List", ["List 1", "List 2"], index=1, label_visibility="collapsed")
            if b.button(f"Add {sym}", type="primary", width="stretch", disabled=sym not in S.hist):
                err = add_stock(sym, name, which)
                st.toast(err or f"{sym} added to your watchlist")
                if not err:
                    st.rerun()
        else:
            hit = sc[sc["symbol"] == sym]
            if len(hit):
                h = hit.iloc[0]
                bits = [f":green-badge[{x}]" for x in h["bull"]] + [f":red-badge[{x}]" for x in h["bear"]]
                if h["bad"]:
                    bits = [":orange-badge[Past prices do not match NSE. Possible split today]"]
                st.markdown(" ".join(bits) or ":gray[No fresh signals]")

    if sym not in S.hist:
        S.want(sym)
        if S.failed.get(sym, 0) > time.time():
            st.warning(f"NSE has no price data for {sym}. Check the symbol, or it may trade only on BSE.")
        elif S.hist:
            st.info(f"Loading {sym} from NSE")
        return
    if not rail:
        st.caption("Nothing in this list right now. Switch to All.")
    label = dict(zip(symbols, wl["company_name"]))
    order = [r[0] for r in rail]
    after = order[order.index(sym) + 1:][:1] if sym in order else order[:1]
    data = dict(stock=stock_data(sym, f"{name} · 1D · NSE"), rail=rail, status=status_line(), sma=[SMA_FAST, SMA_MID, SMA_SLOW],
                stoch=[STOCH_LEN, STOCH_K_SMOOTH, STOCH_D_SMOOTH], fib=FIB_LEVELS, ack=st.session_state.get("draw_ack"),
                next=[stock_data(s, f"{label.get(s, s)} · 1D · NSE") for s in after if s in S.hist])
    picked = chart(key="chart", data=data,
                   on_pick_change=lambda: None, on_draw_change=drew)
    if picked.pick and picked.pick != sym:
        st.session_state.sym = picked.pick
        st.rerun(scope="fragment")


def page_look(wl):
    if S.scan is None:
        return
    sc = S.scan.merge(wl[["nse_symbol", "company_name", "list"]], left_on="symbol", right_on="nse_symbol")
    c1, c2, c3 = st.columns([3, 5, 2], vertical_alignment="bottom")
    side = c1.segmented_control("Side", ["Bullish", "Warnings"], default="Bullish", required=True,
                                label_visibility="collapsed", key="side")
    side, rules = ("bull", BULL) if side == "Bullish" else ("bear", BEAR)
    only = c2.multiselect("Signals", [k for k, v in rules.items() if v], placeholder="Any signal", label_visibility="collapsed",
                          key=f"only_{side}")
    lists = c3.selectbox("List", ["Both lists", "List 1", "List 2"], label_visibility="collapsed")
    t = look_list(sc, side, 1 if only else 3)
    if only:
        t = t[t[side].map(lambda x: any(o in x for o in only))]
    if lists != "Both lists":
        t = t[t["list"].isin([lists, "Both"])]
    t = t.reset_index(drop=True)
    st.caption(f"{len(t)} of {len(sc)} stocks. Click a row to open its chart. {status_line()}.")
    if t.empty:
        st.info("Nothing matches right now.")
        return
    table = pd.DataFrame({"Symbol": t["symbol"], "Company": t["company_name"], "Score": t[f"{side}_score"],
                          "Why": t[side], "Price": t["last"], "Chg %": t["pct"], "Volume vs avg": t["volx"],
                          "vs 50 DMA %": t["vs50"], "Last 60 days": t["trend"]})
    ev = st.dataframe(
        table, hide_index=True, height=min(760, 38 + 35 * len(t)), on_select="rerun", selection_mode="single-row",
        key=f"look_{side}_{st.session_state.get('look_n', 0)}",
        column_config={
            "Symbol": st.column_config.TextColumn(width=125, pinned=True),
            "Company": st.column_config.TextColumn(width="medium"),
            "Score": st.column_config.NumberColumn(width=60, help="Sum of the points for each signal that fired. Points are set at the top of streamlit_app.py."),
            "Why": st.column_config.ListColumn(width="large"),
            "Price": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Chg %": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Volume vs avg": st.column_config.NumberColumn(format="%.1fx", width="small", help="Today's volume against the 20-day average, scaled for the time of day."),
            "vs 50 DMA %": st.column_config.NumberColumn(format="%.1f", width="small"),
            "Last 60 days": st.column_config.LineChartColumn(width="small")})
    if ev.selection.rows and ev.selection.rows[0] < len(t):
        st.session_state.look_n = st.session_state.get("look_n", 0) + 1      # clears the tick for next time
        st.session_state.want_show = "Look at" if side == "bull" else "Warnings"
        st.session_state.jump = t["symbol"][ev.selection.rows[0]]
        st.rerun(scope="app")


def page_watchlist(wl, names, problem):
    symbols = wl["nse_symbol"].tolist()
    if problem:
        st.warning(problem)
    if not GH_ON:
        st.warning("Changes are not permanent yet. Add GITHUB_TOKEN and GITHUB_REPO in the app's Secrets so the "
                   "watchlist and drawings save themselves. Until then, changes are lost when the app restarts.")
    left, right = st.columns(2, gap="large")
    with left.form("add", clear_on_submit=True):
        st.markdown("**Add a stock**")
        pick = st.selectbox("Stock", [f"{s} · {n}" for s, n in names.items() if s not in symbols], index=None,
                            accept_new_options=True, placeholder="Type a name or NSE symbol")
        which = st.selectbox("List", ["List 1", "List 2"], index=1)
        if st.form_submit_button("Add to watchlist", type="primary") and pick:
            sym = clean_symbol(pick.split(" · ")[0])
            if sym in symbols:
                st.info(f"{sym} is already in your watchlist.")
            else:
                known = sym in S.hist or sym in names
                if not known:
                    with st.spinner(f"Checking {sym} with NSE"):
                        try:
                            known = bool(NSE("live").call("cm_get_stock_quote", symbol=sym).get("stock"))
                        except LookupError:
                            pass
                        except Exception:
                            known = True                 # NSE is busy: add it, it will load later
                if not known:
                    st.error(f"NSE does not have a stock with the symbol {sym}.")
                else:
                    err = add_stock(sym, names.get(sym, sym), which)
                    if err:
                        st.error(err)
                    else:
                        st.toast(f"{sym} added to your watchlist")
                        st.rerun()
    with right.form("remove", clear_on_submit=True):
        st.markdown("**Remove stocks**")
        gone = st.multiselect("Stocks", symbols, placeholder="Pick one or more")
        if st.form_submit_button("Remove") and gone:
            err = remove_stocks(gone)
            if err:
                st.error(err)
            else:
                st.toast(f"Removed {', '.join(gone)}")
                st.rerun()
    a, b = st.columns([4, 1], vertical_alignment="center")
    a.markdown(f"**{len(wl)} stocks**")
    b.download_button("Download CSV", wl.to_csv(index=False).encode(), f"watchlist_{now():%Y-%m-%d}.csv", "text/csv",
                      width="stretch")
    st.dataframe(wl, hide_index=True, height=420)
    missing = [s for s in symbols if s not in S.hist] if S.ready and not S.wanted else []
    bad = [s for s in symbols if scale_problem(s)]
    if missing:
        st.caption(f"Not found on NSE (check the symbol, or it may trade only on BSE): {', '.join(missing)}")
    if bad:
        st.caption(f"Past prices do not match NSE's previous close (often a split today), left out of signals: {', '.join(bad)}")
    st.caption("Charts are drawn with [Lightweight Charts](https://github.com/tradingview/lightweight-charts), © [TradingView, Inc.](https://www.tradingview.com/), Apache 2.0.")


# ═════════════════════════════ APP ═════════════════════════════
st.markdown("<style>.block-container{padding:.7rem 1rem .3rem;max-width:100%}[data-testid=stHeader]{display:none}"
            "[data-testid=stVerticalBlock]{gap:.6rem}</style>", unsafe_allow_html=True)

if "jump" in st.session_state:                     # a row was clicked on the Look at page
    go("Charts", st.session_state.pop("jump"))
    st.session_state.show = st.session_state.last_show = st.session_state.pop("want_show")

PAGES = ["Look at today", "Charts", "Watchlist"]
st.session_state.setdefault("page", PAGES[0])
page = st.segmented_control("Page", PAGES, key="page", required=True, label_visibility="collapsed")


@st.fragment(run_every=2 if S.scan is None else 5)
def body():
    """Redraws every few seconds from whatever the background workers have ready."""
    S.seen = time.time()
    watch, had = S.watch, st.session_state.get("had_scan", S.scan is not None)
    st.session_state.had_scan = S.scan is not None
    if not had and S.scan is not None:
        st.rerun(scope="app")                      # first prices are in: switch to the slower redraw
    if page == "Charts":
        page_charts(watch, S.names)
    elif page == "Watchlist":
        page_watchlist(watch, S.names, S.watch_note)
    else:
        page_look(watch)
    if page != "Watchlist":
        loading_bar()
    for note in (S.note, S.hist_note, D.error if page == "Charts" else ""):
        if note:
            st.caption(note)


body()
