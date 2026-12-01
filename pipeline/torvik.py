"""
Bart Torvik (barttorvik.com): team ratings and his projected score for every game.

  ratings   {YEAR}_team_results.csv   Adj O, Adj D, tempo, Barthag, rank
  games     {YEAR}_super_sked.json    projected score + win chance per game, matched to
                                      the CBBD GameIDs and turned into a HOME margin and total

barttorvik.com refuses downloads from cloud servers like GitHub's (status 403), so a small
script on Grant's Mac (mac/torvik_uploader.py) downloads the schedule file each morning and
uploads it to torvik/super_sked.json in the repo. That upload starts the daily update.
"""
import io
import json
import re
from datetime import date

import numpy as np
import pandas as pd
import requests

from . import config

BASE = "https://barttorvik.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/131.0 Safari/537.36",
    "Accept": "text/csv,application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://barttorvik.com/",
}

# Torvik name -> CollegeBasketballData name (the ones the automatic swaps can't work out).
NAME_FIX = {
    "Albany": "UAlbany", "American": "American University", "Appalachian St.": "App State",
    "Arkansas Pine Bluff": "Arkansas-Pine Bluff", "Bethune Cookman": "Bethune-Cookman",
    "Cal Baptist": "California Baptist", "Connecticut": "UConn", "FIU": "Florida International",
    "Gardner Webb": "Gardner-Webb", "Grambling St.": "Grambling", "Hawaii": "Hawai'i",
    "IU Indy": "IU Indianapolis", "Illinois Chicago": "UIC", "LIU": "Long Island University",
    "Louisiana Monroe": "UL Monroe", "Loyola MD": "Loyola Maryland", "McNeese St.": "McNeese",
    "Miami FL": "Miami", "Miami OH": "Miami (OH)", "Mississippi": "Ole Miss", "N.C. State": "NC State",
    "Nebraska Omaha": "Omaha", "Nicholls St.": "Nicholls", "Penn": "Pennsylvania", "Queens": "Queens University",
    "Sam Houston St.": "Sam Houston", "San Jose St.": "San José State", "Seattle": "Seattle U",
    "Southeastern Louisiana": "SE Louisiana", "St. Thomas": "St. Thomas-Minnesota",
    "Tennessee Martin": "UT Martin", "Texas A&M Corpus Chris": "Texas A&M-Corpus Christi",
    "UMKC": "Kansas City", "USC Upstate": "South Carolina Upstate",
}

SKED_COLS = [
    "muid", "date", "conmatch", "matchup", "prediction", "ttq", "conf", "venue",
    "team1", "t1oe", "t1de", "t1py", "t1wp", "t1propt",
    "team2", "t2oe", "t2de", "t2py", "t2wp", "t2propt", "tpro",
    "t1qual", "t2qual", "gp", "result", "tempo", "possessions", "t1pts", "t2pts",
    "winner", "loser", "t1adjt", "t2adjt", "t1adjo", "t1adjd", "t2adjo", "t2adjd",
    "gamevalue", "mismatch", "blowout", "t1elite", "t2elite", "ord_date",
    "t1ppp", "t2ppp", "gameppp", "t1rk", "t2rk", "t1gs", "t2gs", "gamestats",
    "overtimes", "t1fun", "t2fun", "results",
]


# A projection only counts for a game if it was downloaded before the game and at most
# this many days ahead of it (older ones miss injuries, form and rating changes).
MAX_AGE_DAYS = 2


def usable(games):
    """Only the rows that are honest pre-game projections, fresh enough to use."""
    if games is None or not len(games) or "Saved" not in games:
        return games.iloc[0:0] if games is not None else games
    age = (pd.to_datetime(games["Date"]) - pd.to_datetime(games["Saved"])).dt.days
    return games[age.between(0, MAX_AGE_DAYS)]


def fetch(filename):
    r = requests.get(f"{BASE}/{filename}", timeout=60, headers=HEADERS)
    head = r.text[:400].lower()
    if not r.ok or "<html" in head or "<!doctype" in head or len(r.text) < 1000:
        hint = " - looks like a bot check" if ("just a moment" in head or "cloudflare" in r.text[:3000].lower()) else ""
        raise RuntimeError(f"{filename}: download didn't return data (status {r.status_code}{hint})")
    return r.text


def make_namer(ours):
    swaps = ((" St.", " State"), (" State", " St."), ("Saint ", "St. "), ("St. ", "Saint "),
             ("&amp;", "&"), ("Cal St.", "Cal State"))
    cache = {}

    def name(t):
        t = str(t).strip()
        if t in cache:
            return cache[t]
        out = NAME_FIX.get(t, t)
        if ours and out not in ours:
            for a, b in swaps:
                alt = out.replace(a, b)
                if alt in ours:
                    out = alt
                    break
        cache[t] = out
        return out
    return name


def parse_ratings(text):
    """Read by position: the header row has one fewer name than each data row."""
    raw = pd.read_csv(io.StringIO(text), header=None, skiprows=1)
    df = pd.DataFrame({
        "Torvik Team": raw[1].astype(str).str.strip(), "T Rank": pd.to_numeric(raw[0], errors="coerce"),
        "T Conf": raw[2], "T Record": raw[3],
        "T Adj O": pd.to_numeric(raw[4], errors="coerce"), "T Adj D": pd.to_numeric(raw[6], errors="coerce"),
        "T Barthag": pd.to_numeric(raw[8], errors="coerce"),
        "T Tempo": pd.to_numeric(raw[raw.columns[-1]], errors="coerce"),
    })
    for col, (lo, hi) in {"T Adj O": (75, 140), "T Adj D": (75, 140), "T Tempo": (55, 85), "T Barthag": (0, 1)}.items():
        med = df[col].median()
        if not (lo <= med <= hi):
            raise ValueError(f"Torvik ratings: {col} median is {med:.2f}, expected {lo}-{hi}; the layout may have changed.")
    return df.dropna(subset=["T Adj O", "T Adj D"])


PRED_RE = re.compile(r"^\s*(?P<fav>.+?)\s+(?:\(?-?\d+(?:\.\d+)?\)?,?\s*)?(?P<a>\d{2,3})-(?P<b>\d{2,3})\s*\((?P<wp>\d{1,3})%\)")


def parse_prediction(s):
    """'Duke -7.5, 78-70 (75%)' -> ('Duke', 78, 70, 0.75)."""
    if not isinstance(s, str):
        return None
    m = PRED_RE.match(s)
    if not m:
        return None
    a, b = int(m["a"]), int(m["b"])
    return m["fav"].strip(), max(a, b), min(a, b), int(m["wp"]) / 100


def parse_sked(text):
    raw = json.loads(text)
    rows = [[";".join(map(str, x)) if isinstance(x, list) else x for x in g] for g in raw]
    width = max(len(r) for r in rows)
    cols = SKED_COLS if width == len(SKED_COLS) else [f"c{i}" for i in range(width)]
    if width != len(SKED_COLS):
        print(f"  super schedule has {width} fields per game (expected {len(SKED_COLS)}); layout changed?")
    df = pd.DataFrame([r + [None] * (width - len(r)) for r in rows], columns=cols)
    df["game_date"] = pd.to_datetime(df["date"], format="%m/%d/%y", errors="coerce").dt.date
    for c in ["t1pts", "t2pts", "t1propt", "t2propt", "t1wp", "gp", "venue"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def torvik_projection(row):
    p1, p2, wp = row.get("t1propt"), row.get("t2propt"), row.get("t1wp")
    if pd.notna(p1) and pd.notna(p2) and 40 <= p1 <= 130 and 40 <= p2 <= 130:
        return float(p1), float(p2), (float(wp) if pd.notna(wp) and 0 <= wp <= 1 else None)
    parsed = parse_prediction(row.get("prediction"))
    if not parsed:
        return None
    fav, hi, lo, fwp = parsed
    if fav == str(row["team1"]).strip():
        return float(hi), float(lo), fwp
    if fav == str(row["team2"]).strip():
        return float(lo), float(hi), 1 - fwp
    return None


def schedule_games(schedule):
    g = schedule[schedule["GameID"].notna() & schedule["Team"].notna()]
    away = g["Site"] == "Away"
    out = pd.DataFrame({
        "GameID": g["GameID"].map(lambda v: str(int(v))),
        "game_date": pd.to_datetime(g["Date"], errors="coerce").dt.date,
        "Home": np.where(away, g["Opponent"], g["Team"]),
        "Away": np.where(away, g["Team"], g["Opponent"]),
        "Neutral": g["Site"] == "Neutral",
    })
    return out.drop_duplicates("GameID")


def match_games(sked, namer, wb):
    lookup = {(r.game_date, frozenset((r.Home, r.Away))): r for r in wb.itertuples(index=False)}
    out, unmatched = [], 0
    for _, row in sked.iterrows():
        t1, t2 = namer(row["team1"]), namer(row["team2"])
        hit = lookup.get((row["game_date"], frozenset((t1, t2))))
        if hit is None:
            unmatched += 1
            continue
        proj = torvik_projection(row)
        if proj is None:
            continue
        p1, p2, wp1 = proj
        home_is_1 = (t1 == hit.Home)
        hp, ap = (p1, p2) if home_is_1 else (p2, p1)
        hwp = None if wp1 is None else (wp1 if home_is_1 else 1 - wp1)
        out.append({"GameID": hit.GameID, "Date": hit.game_date, "Away": hit.Away, "Home": hit.Home,
                    "Neutral": "Yes" if hit.Neutral else "No", "Torvik Home Pts": hp, "Torvik Away Pts": ap,
                    "Torvik Home Margin": hp - ap, "Torvik Total": hp + ap, "Torvik Home Win %": hwp,
                    "Torvik Prediction": row.get("prediction")})
    return pd.DataFrame(out), unmatched


GAME_COLS = ["GameID", "Date", "Away", "Home", "Neutral", "Torvik Home Pts", "Torvik Away Pts",
             "Torvik Home Margin", "Torvik Total", "Torvik Home Win %", "Torvik Prediction", "Saved", "SavedAt"]


def load_cache():
    if not config.TORVIK_GAMES.exists():
        return pd.DataFrame(columns=GAME_COLS)
    df = pd.read_csv(config.TORVIK_GAMES, dtype={"GameID": str})
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    df["Saved"] = pd.to_datetime(df["Saved"]).dt.date
    if "SavedAt" not in df:
        df["SavedAt"] = df["Saved"].map(lambda d: f"{d.isoformat()}T03:46")      # the Nov 23 file was pulled at 3:46 AM
    return df.loc[df["Date"] >= df["Saved"], GAME_COLS]          # rows for games already played when saved are not pre-game


def tipoffs(schedule):
    """GameID -> tip-off (naive Eastern datetime); None when the time isn't set."""
    out = {}
    g = schedule[schedule["GameID"].notna() & schedule["Date"].notna()]
    for gid, d, t in zip(g["GameID"], g["Date"], g["Time (ET)"]):
        gid = str(int(gid))
        if gid in out:
            continue
        d = pd.to_datetime(d)
        out[gid] = None if pd.isna(t) else d + pd.Timedelta(minutes=round(float(t) % 1 * 1440))
    return out


def merge_cache(cache, fresh, fetched_at, starts):
    """
    Add one download to the saved projections. A game only takes numbers downloaded before it
    tipped off (Torvik keeps changing his numbers for games already played), and for each game
    the most recent such download wins.
    """
    if fresh is None or not len(fresh):
        return cache
    fresh = fresh.copy()
    fresh["GameID"] = fresh["GameID"].astype(str)
    fresh["Saved"] = fetched_at.date()
    fresh["SavedAt"] = fetched_at.strftime("%Y-%m-%dT%H:%M")

    def before_tip(row):
        tip = starts.get(row["GameID"])
        if tip is not None:
            return tip > fetched_at
        return row["Date"] > fetched_at.date() or (row["Date"] == fetched_at.date() and fetched_at.hour < 11)
    fresh = fresh[fresh.apply(before_tip, axis=1)] if len(fresh) else fresh
    out = pd.concat([cache, fresh[GAME_COLS]], ignore_index=True) if len(cache) else fresh[GAME_COLS]
    out = out.sort_values("SavedAt").drop_duplicates("GameID", keep="last")
    return out.sort_values(["Date", "GameID"]).reset_index(drop=True)


UPLOAD = config.ROOT / "torvik" / "super_sked.json"     # today's file, sent by the Mac uploader
HISTORY = config.ROOT / "torvik" / "history.json"       # older dated snapshots (mac/torvik_backfill.py)


def _sked_from(d):
    df = pd.DataFrame(d["rows"], columns=d["cols"])
    df["game_date"] = pd.to_datetime(df["date"], format="%m/%d/%y", errors="coerce").dt.date
    for c in ["t1propt", "t2propt", "t1wp"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _et_naive(iso):
    t = pd.Timestamp(iso)
    if t.tzinfo is not None:
        t = t.tz_convert("America/New_York").tz_localize(None)
    return t


def read_upload(season):
    """(sked DataFrame, fetched time) from the Mac's upload, or (None, None)."""
    if not UPLOAD.exists():
        return None, None
    d = json.loads(UPLOAD.read_text(encoding="utf-8"))
    if d.get("season") != season:
        return None, None
    return _sked_from(d), _et_naive(d["fetched"])


def read_history(season):
    """[(sked DataFrame, fetched time), ...] oldest first, from the snapshot backfill."""
    if not HISTORY.exists():
        return []
    d = json.loads(HISTORY.read_text(encoding="utf-8"))
    if d.get("season") != season:
        return []
    return sorted(((_sked_from(s), _et_naive(s["fetched"])) for s in d.get("snapshots", [])), key=lambda x: x[1])


def run(season, teams, schedule):
    """
    Returns (ratings, games): games = the usable pre-game projections. The newest numbers come
    from barttorvik.com directly if it answers, otherwise from the Mac's upload. Every
    projection is kept in state/torvik_games.csv with the time it was downloaded.
    """
    ours = set(teams["Team"].dropna().astype(str))
    namer = make_namer(ours)
    starts = tipoffs(schedule)
    wb = schedule_games(schedule)
    cache = load_cache()
    history = read_history(season)
    for sked, at in history:
        cache = merge_cache(cache, match_games(sked, namer, wb)[0], at, starts)
    if history:
        print(f"Torvik: replayed {len(history)} saved snapshots ({history[0][1]:%b %d} to {history[-1][1]:%b %d})")
    try:
        sked, at, source = parse_sked(fetch(f"{season}_super_sked.json")), config.now_et().replace(tzinfo=None), "barttorvik.com"
    except Exception as e:
        print(f"Torvik: direct download failed ({e})")
        (sked, at), source = read_upload(season), "the Mac uploader"
        if sked is None:
            print("  no upload from the Mac uploader either")
    if sked is not None:
        fresh, unmatched = match_games(sked, namer, wb)
        print(f"Torvik: {len(sked)} games from {source} (downloaded {at:%b %d %I:%M %p}); "
              f"{len(fresh)} matched, {unmatched} not on our schedule")
        cache = merge_cache(cache, fresh, at, starts)
    if len(cache):
        config.TORVIK_GAMES.parent.mkdir(parents=True, exist_ok=True)
        cache.to_csv(config.TORVIK_GAMES, index=False)
    ok = usable(cache)
    print(f"  {len(ok)} games have a usable pre-game Torvik projection "
          f"(downloaded before tip-off, at most {MAX_AGE_DAYS} days ahead)")
    return pd.DataFrame(), ok
