"""
Bart Torvik (barttorvik.com): team ratings and his projected score for every game.

  ratings   {YEAR}_team_results.csv   Adj O, Adj D, tempo, Barthag, rank
  games     {YEAR}_super_sked.json    projected score + win chance per game, matched to
                                      the CBBD GameIDs and turned into a HOME margin and total

Torvik's site sometimes blocks cloud servers. If the download fails, the rest of the update
still runs; only the Torvik and Consensus pick methods go missing for that day.
"""
import io
import json
import re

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
             "Torvik Home Margin", "Torvik Total", "Torvik Home Win %", "Torvik Prediction", "Saved"]


def load_cache():
    if not config.TORVIK_GAMES.exists():
        return pd.DataFrame(columns=GAME_COLS)
    df = pd.read_csv(config.TORVIK_GAMES, dtype={"GameID": str})
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    df["Saved"] = pd.to_datetime(df["Saved"]).dt.date if "Saved" in df else None
    return df


def merge_cache(cache, fresh, today, finished=()):
    """
    Keep the projection Torvik made BEFORE each game. Torvik's file keeps updating its numbers
    for games already played, so for those the saved (pre-game) copy wins. Unplayed games take
    the fresh numbers, stamped with the day they were downloaded ("Saved").
    """
    if fresh is None or not len(fresh):
        return cache
    fresh = fresh.copy()
    fresh["GameID"] = fresh["GameID"].astype(str)
    fresh["Saved"] = today
    fresh = fresh[~fresh["GameID"].isin(set(finished)) & (fresh["Date"] >= today)]
    if not len(cache):
        return fresh[GAME_COLS]
    keep_old = cache[(cache["Date"] < today) | cache["GameID"].isin(set(finished))]
    new = fresh[~fresh["GameID"].isin(set(keep_old["GameID"]))]
    out = pd.concat([keep_old, new], ignore_index=True)[GAME_COLS]
    return out.drop_duplicates("GameID", keep="first").sort_values(["Date", "GameID"]).reset_index(drop=True)


def run(season, teams, schedule):
    """
    Returns (ratings, games). games always includes the saved projections in
    state/torvik_games.csv, so the Torvik methods keep their history on days Torvik
    can't be reached.
    """
    ours = set(teams["Team"].dropna().astype(str))
    namer = make_namer(ours)
    ratings, fresh = pd.DataFrame(), pd.DataFrame()
    try:
        ratings = parse_ratings(fetch(f"{season}_team_results.csv"))
        ratings["Team"] = ratings["Torvik Team"].map(namer)
        missing = sorted(ours - set(ratings["Team"]))
        print(f"Torvik: ratings for {len(ratings)} teams; matched {len(ours) - len(missing)} of {len(ours)}")
        if missing:
            print("  no Torvik match (add to NAME_FIX in pipeline/torvik.py):", ", ".join(missing))
            print("  Torvik leftovers:", ", ".join(sorted(set(ratings["Team"]) - ours)))
    except Exception as e:
        print(f"Torvik: ratings skipped ({e})")
    try:
        sked = parse_sked(fetch(f"{season}_super_sked.json"))
        fresh, unmatched = match_games(sked, namer, schedule_games(schedule))
        print(f"  game predictions: {len(sked)} Torvik games; {len(fresh)} matched, {unmatched} not on our schedule")
    except Exception as e:
        print(f"Torvik: game predictions skipped ({e})")
    cache = load_cache()
    done = schedule.loc[schedule["Result"].notna() & schedule["GameID"].notna(), "GameID"].map(lambda v: str(int(v)))
    games = merge_cache(cache, fresh, config.today_et(), set(done))
    if len(games):
        config.TORVIK_GAMES.parent.mkdir(parents=True, exist_ok=True)
        games.to_csv(config.TORVIK_GAMES, index=False)
    if not len(fresh):
        newest = games["Saved"].max() if len(games) and "Saved" in games else None
        print(f"  Torvik download failed - using saved projections (last downloaded {newest}). "
              f"Games more than {MAX_AGE_DAYS} days past that get no Torvik numbers.")
    ok = usable(games)
    print(f"  {len(ok)} games have a usable pre-game Torvik projection")
    return ratings, ok
