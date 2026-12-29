"""
Watchlist charts for NSE stocks.

  All prices come from NSE.
  Live prices   NSE's public data server (mcp.nseindia.in), 1-3 minutes behind the market
  Past candles  NSE's official daily files (bhavcopy), adjusted here for splits and bonuses
                using NSE's corporate-actions data. Kept in history.json.gz in the "app-data"
                branch so the big download happens only once.
  Watchlist     watchlist.csv in this GitHub repo. The app reads it and writes it.
  Drawings      drawings.json in the "app-data" branch of the same repo, one entry per stock
"""
import base64
import gzip
import io
import json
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
HISTORY_DAYS = 760         # calendar days of past candles to keep (about 2 years)
CHART_BARS = 520           # candles sent to the chart (about 2 years)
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


@st.cache_data(ttl=60, show_spinner=False)
def load_watchlist():
    """Returns (table, problem). Always the latest copy from GitHub when connected."""
    problem = ""
    if GH_ON:
        try:
            return parse_watchlist(gh_read()[0]), ""
        except Exception as e:
            problem = f"Could not read the watchlist from GitHub ({type(e).__name__}). Showing the copy the app started with."
    with open(LOCAL, encoding="utf-8-sig") as f:
        return parse_watchlist(f.read()), problem


def change_watchlist(edit, message):
    """Apply `edit(table) -> table` to the newest copy and save it. Returns an error or ''."""
    err = ""
    if GH_ON:
        for _ in range(3):                       # retry if someone else saved in between
            try:
                text, sha = gh_read()
                body = edit(parse_watchlist(text)).to_csv(index=False)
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
        with open(LOCAL, encoding="utf-8-sig") as f:
            table = edit(parse_watchlist(f.read()))
        table.to_csv(LOCAL, index=False)
    load_watchlist.clear()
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
        with self.lock:
            if not self.loaded and time.time() - self.tried > 30:
                self.tried = time.time()
                try:
                    self.data = self._read()[0] | {s: self.data[s] for s in self.dirty}
                    self.loaded, self.error = True, ""
                except Exception as e:
                    self.error = f"Saved drawings could not be loaded ({type(e).__name__}). Retrying."
            return self.data.get(sym, [])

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


class Store:
    """One shared copy of all market data, so every open tab uses the same downloads."""
    def __init__(self):
        self.lock = threading.RLock()
        self.live, self.eod = NSE("live"), NSE("eod")
        self.day = None
        self.raw, self.acts, self.hist, self.failed = {}, {}, {}, {}
        self.through, self.loaded, self.saved_through, self.saved_syms = None, False, None, set()
        self.archive_off, self.acts_off, self.ex_today, self.hist_note = 0.0, 0.0, set(), ""
        self.quotes, self.quotes_at, self.feed_time = {}, 0.0, ""
        self.nse_pause, self.note = 0.0, ""
        self.version, self.scan_key, self.scan = 0, None, None


@st.cache_resource(show_spinner=False)
def market():
    return Store()


S = market()


# ═════════════════════════════ PAST CANDLES (NSE's daily files) ═════════════════════════════
SERIES = ["EQ", "BE", "BZ", "SM", "ST", "SZ", "RR", "IV"]        # main board, trade-to-trade, SME, REIT, InvIT
WEEKEND_SESSIONS = {date(2025, 2, 1), date(2026, 2, 1), date(2026, 11, 8)}   # Budget days and Diwali trading
HIST_FILE = "history.json.gz"


class Blocked(Exception):
    """NSE's file server is not answering."""


def tidy(df):
    df = df[OHLCV].apply(pd.to_numeric, errors="coerce")
    df = df[df["Close"] > 0]
    for c in ("Open", "High", "Low"):
        df[c] = df[c].where(df[c] > 0, df["Close"])
    df["Volume"] = df["Volume"].fillna(0)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
    return df[~df.index.duplicated(keep="last")].sort_index().astype(float)


def read_day(d):
    """NSE's official end-of-day file for one date. None on a holiday."""
    url = f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*",
                                                       "Referer": "https://www.nseindia.com/all-reports"})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            t = pd.read_csv(z.open(z.namelist()[0]), usecols=["ISIN", "TckrSymb", "SctySrs", "OpnPric", "HghPric",
                                                              "LwPric", "ClsPric", "TtlTradgVol"])
            t.columns = [c.strip() for c in t.columns]
            for c in ("ISIN", "TckrSymb", "SctySrs"):
                t[c] = t[c].astype(str).str.strip()
            t = t[t["SctySrs"].isin(SERIES)]
            t = t.assign(rank=t["SctySrs"].map(SERIES.index)).sort_values("rank").drop_duplicates("TckrSymb")
            return t.assign(date=pd.Timestamp(d))
        except Exception as e:
            err = e
            time.sleep(1 + 2 * attempt)
    raise Blocked(f"{d}: {type(err).__name__}")


def trading_days(first, last):
    n = (last - first).days
    days = [first + timedelta(days=i) for i in range(n + 1)]
    return [d for d in days if d.weekday() < 5 or d in WEEKEND_SESSIONS]


def from_files(symbols, first, last, say):
    """Candles for many stocks at once: one small NSE file per day."""
    days = trading_days(first, last)[::-1]
    names, isins, parts = set(symbols), {}, []

    def keep(t):
        if t is None:
            return
        t = t[t["TckrSymb"].isin(names) | t["ISIN"].isin(isins)].copy()
        # a stock that changed its symbol is followed back through its ISIN
        t["sym"] = [a if a in names else isins[b] for a, b in zip(t["TckrSymb"], t["ISIN"])]
        parts.append(t)

    done = 0
    for d in days:                               # newest file first: it tells us today's ISINs
        t = read_day(d)
        done += 1
        if t is not None:
            isins = {b: a for a, b in zip(t["TckrSymb"], t["ISIN"]) if a in names}
            keep(t)
            break
    with ThreadPoolExecutor(4) as ex:
        for t in ex.map(read_day, days[done:]):
            keep(t)
            done += 1
            say(done / len(days), f"Reading NSE's daily files: {done} of {len(days)}")
    if not parts:
        return {}
    a = pd.concat(parts).rename(columns={"OpnPric": "Open", "HghPric": "High", "LwPric": "Low", "ClsPric": "Close",
                                         "TtlTradgVol": "Volume"})
    a["own"] = a["sym"] == a["TckrSymb"]         # if both the old and new symbol appear, trust the current one
    a = a.sort_values("own")
    return {s: tidy(g.set_index("date")) for s, g in a.groupby("sym")}


def from_server(sym, months=24):
    """Candles for one stock from NSE's data server, three months per request."""
    rows, end = [], "today"
    for left in range(months, 0, -3):
        try:
            d = S.eod.call("get_stock_history", symbol=sym, months=min(3, left), endDate=end)
        except LookupError:                      # not on NSE, or before it was listed
            break
        rows += d.get("data") or []
        end = d.get("next_end_date")
        if not d.get("data") or not end:
            break
    if not rows:
        return None
    df = pd.DataFrame(rows).rename(columns=str.capitalize)
    if "Series" in df:
        df = df[df["Series"].fillna("EQ").isin(SERIES)]
    df = tidy(df.set_index("Date"))
    return df[df.index < pd.Timestamp(now().date())]


def fetch_actions(symbols, say=lambda f, t: None):
    """NSE's list of splits and bonuses for each stock."""
    errors = []

    def one(s):
        if len(errors) >= 3:
            return s, None
        try:
            got = S.eod.call("get_corporate_actions", symbol=s, fromDate="", toDate="").get("actions") or []
        except LookupError:
            got = []
        except Exception as e:
            errors.append(e)
            return s, None
        return s, [[a["exDate"], float(a["adjustmentFactor"])] for a in got
                   if a.get("exDate") and 0 < float(a.get("adjustmentFactor") or 1) != 1]

    today = now().strftime("%Y-%m-%d")
    with ThreadPoolExecutor(3) as ex:
        for i, (s, a) in enumerate(ex.map(one, symbols), 1):
            if a is not None:
                S.acts[s] = {"checked": today, "list": a}
            say(i / len(symbols), f"Checking splits and bonuses: {i} of {len(symbols)}")


def needs_actions(s):
    """Ask NSE about splits once per stock, then again only after a sudden drop at the open."""
    if s not in S.acts:
        return True
    df = S.raw[s]
    gap = df["Open"] / df["Close"].shift()
    new = gap[(df.index >= pd.Timestamp(S.acts[s]["checked"])) & ((gap < 0.955) | (gap > 1.5))]
    return len(new) > 0 and S.acts[s]["checked"] < now().strftime("%Y-%m-%d")


def adjust(s):
    df, today = S.raw[s].copy(), pd.Timestamp(now().date())
    for ex, f in S.acts.get(s, {}).get("list", []):
        ex = pd.Timestamp(ex)
        if ex <= today:
            old = df.index < ex
            df.loc[old, ["Open", "High", "Low", "Close"]] *= f
            df.loc[old, "Volume"] /= f
            if ex == today:
                S.ex_today.add(s)
    S.hist[s] = df


def pack(raw_, acts, through):
    raw = {s: {"d": [int(x) for x in d.index.strftime("%Y%m%d")], "v": d["Volume"].astype("int64").tolist(),
               **{c[0].lower(): d[c].round(2).tolist() for c in ("Open", "High", "Low", "Close")}} for s, d in raw_.items()}
    return gzip.compress(json.dumps({"through": str(through), "acts": acts, "raw": raw}, separators=(",", ":")).encode(), mtime=0)


def unpack(blob):
    j = json.loads(gzip.decompress(blob))
    for s, x in j["raw"].items():
        S.raw[s] = pd.DataFrame({"Open": x["o"], "High": x["h"], "Low": x["l"], "Close": x["c"], "Volume": x["v"]}, dtype=float,
                                index=pd.DatetimeIndex(pd.to_datetime([str(d) for d in x["d"]], format="%Y%m%d")))
    S.acts, S.through = j["acts"], date.fromisoformat(j["through"])
    S.saved_through, S.saved_syms = S.through, set(S.raw)


def load_saved():
    try:
        if GH_ON:
            r = _gh("GET", f"contents/{HIST_FILE}", params={"ref": DRAW_BRANCH}, accept="application/vnd.github.raw+json", timeout=40)
            if r.status_code == 404:
                return
            r.raise_for_status()
            unpack(r.content)
        else:
            with open(HIST_FILE, "rb") as f:
                unpack(f.read())
    except FileNotFoundError:
        pass
    except Exception:
        S.raw, S.acts, S.through = {}, {}, None      # unreadable: it is simply rebuilt


def save_history():
    """Runs in the background."""
    with S.lock:
        raw, acts, through = dict(S.raw), dict(S.acts), S.through
    syms = set(raw)
    try:
        blob = pack(raw, acts, through)
        if GH_ON:
            for _ in range(3):
                r = _gh("GET", "contents", params={"ref": DRAW_BRANCH})
                if r.status_code == 404:
                    make_data_branch()
                    continue
                r.raise_for_status()
                sha = next((x["sha"] for x in r.json() if x["name"] == HIST_FILE), None)
                r = _gh("PUT", f"contents/{HIST_FILE}", timeout=90, json={
                    "message": f"Price history to {through}", "branch": DRAW_BRANCH,
                    "content": base64.b64encode(blob).decode()} | ({"sha": sha} if sha else {}))
                if r.status_code in (409, 422):
                    continue
                r.raise_for_status()
                break
            else:
                raise ConnectionError
        else:
            with open(HIST_FILE, "wb") as f:
                f.write(blob)
        S.saved_through, S.saved_syms = through, syms
    except Exception as e:
        S.hist_note = f"Price history could not be saved to GitHub ({type(e).__name__}), so the next restart will download it again."


def ensure_history(symbols, progress=None):
    """Make sure past candles are loaded, up to the last closed session."""
    say = progress or (lambda f, t: None)
    say_ = lambda f, t: say(min(0.99, max(0.0, f)), t)
    with S.lock:
        today = now().date()
        yesterday, start = today - timedelta(days=1), today - timedelta(days=HISTORY_DAYS)
        if S.day != today:
            S.day, S.failed, S.ex_today, S.quotes_at = today, {}, set(), 0
            S.hist = {}
        if not S.loaded:
            say_(0, "Opening saved price history")
            load_saved()
            S.loaded = True
        touched, note = set(), ""

        # 1. bring stocks we already have up to date
        if S.raw and S.through and S.through < yesterday and time.time() > S.archive_off:
            have = list(S.raw)
            try:
                got = from_files(have, S.through + timedelta(days=1), yesterday, say_)
                for s, d in got.items():
                    S.raw[s] = tidy(pd.concat([S.raw[s], d]))
                S.through = yesterday
                touched |= set(got)
            except Blocked:
                S.archive_off = time.time() + 1800
                errors = 0
                for i, s in enumerate(have):
                    say_(i / len(have), f"Updating {i} of {len(have)} from NSE's data server")
                    try:
                        d = from_server(s, 3)
                    except Exception:
                        errors += 1
                        if errors >= 3:
                            break
                        continue
                    if d is not None:
                        S.raw[s] = tidy(pd.concat([S.raw[s], d]))
                        touched.add(s)
                if errors < 3:
                    S.through = yesterday
                else:
                    note = "NSE did not send the latest closed sessions. Older candles are shown; retrying in 30 minutes."

        # 2. stocks we do not have yet
        need = [s for s in symbols if s not in S.raw and time.time() - S.failed.get(s, 0) > 900]
        got = {}
        if len(need) > 15 and time.time() > S.archive_off:
            try:
                got = from_files(need, start, yesterday, say_)
                S.through = S.through or yesterday
                for s in need:
                    if s not in got:
                        S.failed[s] = time.time() + 80000      # not in NSE's files at all: do not ask again today
            except Blocked:
                S.archive_off = time.time() + 1800
        errors = 0
        todo = [s for s in need if s not in got and time.time() - S.failed.get(s, 0) > 900]
        for i, s in enumerate(todo):
            say_(i / len(todo), f"Loading {s} from NSE: {i + 1} of {len(todo)}")
            d = None
            if errors < 3:
                try:
                    d = from_server(s)
                except Exception:
                    errors += 1
            if d is not None and len(d):
                got[s] = d
            else:
                S.failed[s] = time.time()
        if errors >= 3:
            note = "NSE's servers stopped answering part-way. The missing stocks will be retried in 15 minutes."
        if got:
            S.raw |= got
            S.through = S.through or yesterday
            touched |= set(got)

        # 3. splits and bonuses
        for s in touched:
            S.raw[s] = S.raw[s][S.raw[s].index >= pd.Timestamp(start)]
        ask = [s for s in S.raw if (s in touched or s not in S.acts) and needs_actions(s)] if time.time() > S.acts_off else []
        if ask:
            fetch_actions(ask, say_)
            if any(s not in S.acts for s in ask):
                S.acts_off = time.time() + 900
                note += " Some stocks could not be checked for splits and bonuses yet."
        for s in list(S.raw):
            if s in touched or s in ask or s not in S.hist:
                adjust(s)
        if touched or note:
            S.hist_note = note.strip()
        if touched or ask:
            S.quotes_at = 0
            S.version += 1
            # saved weekly, or when stocks are added, to keep the repo small
            if S.through and (set(S.raw) - S.saved_syms or not S.saved_through or (S.through - S.saved_through).days >= 7):
                threading.Thread(target=save_history, daemon=True).start()


# ═════════════════════════════ LIVE PRICES ═════════════════════════════
def _nse_row(x):
    return dict(o=x.get("openPrice"), h=x.get("highPrice"), l=x.get("lowPrice"), c=x.get("lastTradedPrice"),
                v=x.get("volume"), prev=x.get("preClosePrice"), date=str(x.get("latestTimestamp", ""))[:10],
                time=str(x.get("latestTimestamp", ""))[11:16])


def nse_quotes(symbols):
    """NSE returns up to 500 stocks per call, filtered by first letter: ~25 calls for the lot."""
    want, out, errors = set(symbols), {}, []

    def letter(p):
        if len(errors) >= 2:                          # server is struggling, stop asking
            return []
        try:
            return S.live.call("cm_get_equity_stocks", limit=500, symbolFilter=p).get("stocks") or []
        except Exception as e:
            errors.append(e)
            return []

    S.live.start()
    with ThreadPoolExecutor(3) as ex:
        for rows in ex.map(letter, sorted({s[0] for s in want})):
            for x in rows:
                if x["symbol"] in want and x.get("lastTradedPrice"):
                    out[x["symbol"]] = _nse_row(x)
    if errors and len(out) < len(want) / 2:
        raise errors[0]
    if errors:
        return out
    # REITs, SME stocks and anything past the 500 cap
    for s in sorted(want - set(out))[:25]:
        try:
            x = S.live.call("cm_get_stock_quote", symbol=s).get("stock") or {}
            if x.get("lastTradedPrice"):
                out[s] = _nse_row(x)
        except LookupError:
            pass
        except Exception:
            break
    return out


def refresh_quotes(symbols):
    age = time.time() - S.quotes_at
    limit = REFRESH_SECONDS - 5 if market_open() else 900
    if age < limit and all(s in S.quotes or s in S.hist for s in symbols):
        return
    if not S.lock.acquire(blocking=not S.quotes):     # someone else is already refreshing
        return
    try:
        if time.time() - S.quotes_at < limit and S.quotes and not set(symbols) - set(S.quotes) - set(S.hist):
            return
        if time.time() < S.nse_pause:
            return
        ask = [s for s in symbols if s in S.hist]
        try:
            got, S.note = nse_quotes(ask), ""
        except Exception as e:
            got, S.nse_pause = {}, time.time() + 120       # be polite, try again in 2 minutes
            S.note = f"NSE's live server did not answer ({type(e).__name__}). Showing the last prices received; retrying every 2 minutes."
        if got:
            S.quotes.update(got)
            S.feed_time = max(f'{q["date"]} {q["time"]}' for q in got.values())
            # a sudden drop at today's open can be a split or bonus: ask NSE before calling it a breakdown
            today = now().strftime("%Y-%m-%d")
            odd = [s for s, q in got.items() if q["o"] and q["date"] == today and s not in S.ex_today
                   and float(q["o"]) / S.hist[s]["Close"].iloc[-1] < 0.955 and S.acts.get(s, {}).get("live") != today]
            if odd:
                fetch_actions(odd[:20])
                for s in odd[:20]:
                    if S.acts.get(s, {}).get("checked") == today:
                        S.acts[s]["live"] = today
                    adjust(s)
        S.quotes_at = time.time()
        S.version += 1
    finally:
        S.lock.release()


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
    key = (S.version, tuple(symbols))
    if S.scan_key == key:
        return S.scan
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
    S.scan_key, S.scan = key, out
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
.wrap{display:flex;gap:8px;height:max(620px,calc(100vh - 175px));outline:none;color:#131722;background:#fff;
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
.leg{position:absolute;left:10px;z-index:5;pointer-events:none;line-height:18px;max-width:75%}
.leg b{font-size:14px;font-weight:600}.leg span{margin-right:9px;white-space:nowrap}
.leg div{background:rgba(255,255,255,.72);width:fit-content;padding:0 3px;border-radius:3px}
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
  load(sym,items){if(!(sym in this.all))this.all[sym]=items||[];this.sel=null;this.cancel();this.ui();this.redraw();}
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
  save(){this.dirty[this.sym]=this.list;this.ui();this.redraw();clearTimeout(this.t);this.t=setTimeout(()=>this.push(),300);}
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
    for(const[n,b]of[["1M",21],["3M",63],["6M",126],["1Y",250],["All",1e5]]){const x=document.createElement("button");x.textContent=n;
      x.onclick=()=>{this.range=b;this.zoom();};x.dataset.b=b;f.append(x);}
    const vp=document.createElement("button");vp.textContent="Volume profile";vp.className="on";
    vp.onclick=()=>{this.showVP=!this.showVP;vp.classList.toggle("on",this.showVP);this.rev++;this.candle?.applyOptions({});};f.append(vp);
    this.info=document.createElement("i");f.append(this.info);this.draw=new Draw(this);
  }
  async build(){
    const L=this.L=await lib();const el=this.$(".chart");
    const ch=this.chart=L.createChart(el,{autoSize:true,layout:{background:{color:"#fff"},textColor:"#131722",fontSize:11,panes:{separatorColor:"#e0e3eb"}},
      grid:{vertLines:{color:"#f0f3fa"},horzLines:{color:"#f0f3fa"}},crosshair:{mode:0},rightPriceScale:{borderColor:"#e0e3eb",minimumWidth:74},
      timeScale:{borderColor:"#e0e3eb",rightOffset:6},localization:{locale:"en-IN"}});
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
  async update(data){
    this.data=data;this.draw.ack(data.ack);
    if(this.want&&data.symbol!==this.want&&Date.now()-this.wantAt<8000){this.rail();return;}  // an older reply arrived late
    this.want=null;this.sel=data.symbol;this.rail();
    try{await(this.ready||=this.build());}catch(e){this.ready=null;this.$(".l0").textContent="The chart library could not load. Check that cdn.jsdelivr.net is not blocked on your network.";return;}
    if(this.dead||data!==this.data)return;
    const fresh=this.shown!==data.symbol,B=this.bars=data.bars;this.rev++;
    const S=j=>B.map(b=>b[j]==null?{time:b[0]}:{time:b[0],value:b[j]});
    this.candle.setData(B.map(b=>({time:b[0],open:b[1],high:b[2],low:b[3],close:b[4]})));
    this.vol.setData(B.map(b=>({time:b[0],value:b[5],color:b[4]>=b[1]?"rgba(8,153,129,.45)":"rgba(242,54,69,.42)"})));
    this.vma.setData(S(6));this.s1.setData(S(7));this.s2.setData(S(8));this.s3.setData(S(9));this.k.setData(S(10));this.d.setData(S(11));
    this.combo.setData(B.map(b=>b[12]==null?{time:b[0]}:{time:b[0],value:b[12],color:b[12]>=0?C.cu:C.cd}));
    const m=[];for(let i=1;i<B.length;i++){const a=B[i-1][12],b=B[i][12];if(a==null||b==null)continue;
      if(a<=0&&b>0)m.push({time:B[i][0],position:"belowBar",shape:"arrowUp",color:C.cu});
      if(a>=0&&b<0)m.push({time:B[i][0],position:"aboveBar",shape:"arrowDown",color:C.cd});}
    this.marks.setMarkers(m);
    if(fresh){this.shown=data.symbol;this.draw.load(data.symbol,data.drawings);this.zoom();}
    this.legend(B.length-1);this.place();this.info.textContent=data.status;
  }
  zoom(){const n=this.bars.length;if(!n)return;this.chart.timeScale().setVisibleLogicalRange({from:Math.max(-1,n-this.range),to:n+5});
    this.candle.priceScale().applyOptions({autoScale:true});
    this.$(".foot").querySelectorAll("[data-b]").forEach(x=>x.classList.toggle("on",+x.dataset.b===this.range));}
  place(){if(!this.chart)return;let y=6;this.chart.panes().forEach((p,i)=>{const e=this.$(".l"+i);if(e)e.style.top=y+"px";y+=p.getHeight()+1;});}
  legend(i){
    const b=this.bars[i];if(!b)return;const pr=i?this.bars[i-1][4]:b[1],ch=b[4]-pr,cl=ch>=0?"up":"dn",col=(c,t)=>`<span style="color:${c}">${t}</span>`;
    const l=this.$(".l0");l.innerHTML=`<div><b></b></div><div>${["O","H","L","C"].map((n,j)=>`<span>${n} <span class="${cl}" style="margin:0">${nf(b[j+1])}</span></span>`).join("")}<span class="${cl}">${ch>=0?"+":""}${nf(ch)} (${(ch/pr*100).toFixed(2)}%)</span></div>`+
      `<div>${col(C.s1,"SMA "+this.data.sma[0]+"  "+nf(b[7]))}${col("#0b8fa3","SMA "+this.data.sma[1]+"  "+nf(b[8]))}${col(C.s3,"SMA "+this.data.sma[2]+"  "+nf(b[9]))}</div><div><span>Vol ${vol(b[5])}</span><span>20d avg ${vol(b[6])}</span></div>`;
    l.querySelector("b").textContent=this.data.name+" · 1D · "+b[0];
    this.$(".l1").innerHTML=`<div><span>${this.data.stoch}</span>${col(C.k,nf(b[10],2))}${col("#c66300",nf(b[11],2))}</div>`;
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
  pick(s,wait){this.draw.cancel();this.draw.push();this.want=this.sel=s;this.wantAt=Date.now();this.mark();clearTimeout(this.t);this.t=setTimeout(()=>{this.wantAt=Date.now();this.send("pick",s);},wait);}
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


def chart_data(sym, name, rail, status):
    saved = D.get(sym)
    df, _, _ = with_live(sym)
    o = indicators(df).tail(CHART_BARS)
    cols = OHLCV + ["vma", "s1", "s2", "s3", "k", "d", "combo"]
    vals = o[cols].astype(float).round(2).to_numpy()
    bars = [[t.strftime("%Y-%m-%d")] + [None if x != x else x for x in row] for t, row in zip(o.index, vals.tolist())]
    return dict(symbol=sym, name=name, bars=bars, rail=rail, status=status, sma=[SMA_FAST, SMA_MID, SMA_SLOW],
                drawings=saved, ack=st.session_state.get("draw_ack"), fib=FIB_LEVELS,
                stoch=f"Stoch {STOCH_LEN} {STOCH_K_SMOOTH} {STOCH_D_SMOOTH}")


# ═════════════════════════════ PAGES ═════════════════════════════
@st.cache_data(ttl=43200, show_spinner=False)
def nse_symbol_list():
    """Every stock on NSE with its company name, for the search box."""
    r = requests.get("https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv", timeout=15,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    t = pd.read_csv(io.StringIO(r.text))
    return dict(zip(t["SYMBOL"].str.strip(), t["NAME OF COMPANY"].str.strip()))


def all_names():
    try:
        return nse_symbol_list()
    except Exception:
        return {}


def go(page, sym=None):
    st.session_state.page = page
    if sym:
        st.session_state.sym = sym


def status_line():
    if not S.quotes:
        return "Showing past candles only"
    t = S.feed_time[11:16] if S.feed_time[:10] == now().strftime("%Y-%m-%d") else S.feed_time
    return f"NSE prices as of {t}"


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

    ensure_history([st.session_state.sym])
    refresh_quotes(symbols + ([st.session_state.sym] if st.session_state.sym not in symbols else []))
    sc = scan(symbols)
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
        st.warning(f"NSE has no price data for {sym}. Check the symbol, or it may trade only on BSE." if S.hist and not S.hist_note
                   else "NSE's servers are not answering right now. The app will try again in 15 minutes.")
        return
    if not rail:
        st.caption("Nothing in this list right now. Switch to All.")
    picked = chart(key="chart", data=chart_data(sym, f"{name} ({sym})", rail, status_line()),
                   on_pick_change=lambda: None, on_draw_change=drew)
    if picked.pick and picked.pick != sym:
        st.session_state.sym = picked.pick
        st.rerun(scope="fragment")


def page_look(wl):
    symbols = wl["nse_symbol"].tolist()
    refresh_quotes(symbols)
    sc = scan(symbols).merge(wl[["nse_symbol", "company_name", "list"]], left_on="symbol", right_on="nse_symbol")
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
                with st.spinner(f"Checking {sym}"):
                    ensure_history([sym])
                if sym not in S.hist:
                    st.error(f"NSE has no price data for {sym}. Check the symbol, or it may trade only on BSE.")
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
    missing = [s for s in symbols if s not in S.hist]
    bad = [s for s in symbols if scale_problem(s)]
    if missing:
        st.caption(f"Not found on NSE (check the symbol, or it may trade only on BSE): {', '.join(missing)}")
    if bad:
        st.caption(f"Past prices do not match NSE's previous close (often a split today), left out of signals: {', '.join(bad)}")


# ═════════════════════════════ APP ═════════════════════════════
st.markdown("<style>.block-container{padding:2.6rem 1.2rem .5rem;max-width:100%}</style>", unsafe_allow_html=True)

watch, wl_problem = load_watchlist()
company = all_names()

if any(s not in S.hist and time.time() - S.failed.get(s, 0) > 900 for s in watch["nse_symbol"]) or S.day != now().date():
    if not S.raw and not S.loaded:
        st.caption("The very first start downloads two years of NSE's daily files and can take several minutes. After that it opens from the saved copy.")
    bar = st.progress(0.0, "Loading past candles")
    ensure_history(watch["nse_symbol"].tolist(), lambda f, t: bar.progress(f, t))
    bar.empty()

if "jump" in st.session_state:                     # a row was clicked on the Look at page
    go("Charts", st.session_state.pop("jump"))
    st.session_state.show = st.session_state.last_show = st.session_state.pop("want_show")

PAGES = ["Look at today", "Charts", "Watchlist"]
st.session_state.setdefault("page", PAGES[0])
page = st.segmented_control("Page", PAGES, key="page",
                            required=True, label_visibility="collapsed")
every = REFRESH_SECONDS if market_open() else 300


@st.fragment(run_every=every)
def body():
    if page == "Charts":
        page_charts(watch, company)
    elif page == "Watchlist":
        page_watchlist(watch, company, wl_problem)
    else:
        page_look(watch)
    for note in (S.note, S.hist_note, D.error if page == "Charts" else ""):
        if note:
            st.caption(note)


body()
