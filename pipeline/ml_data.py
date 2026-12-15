"""
Game-by-game box scores (and last season's lines) for the Auto Model.

The Auto Model learns from every stat in every box score, so it needs each team's numbers
game by game, not just season totals: that's how it knows what a team looked like BEFORE
each game it predicts.

Saved in state/ml/ (committed, so they're only downloaded once):
    box_<season>.csv.gz     one row per team per game: every numeric stat the API gives,
                            t_* = the team's own numbers, o_* = what its opponent did
    lines_<season>.csv.gz   last season's betting lines (this season's come in every run)
    sample_games_teams.json one raw API record, for reference

API cost: last season once (~35 calls), then about 1 call a day for the last few days.
"""
import json
from datetime import date, timedelta

import pandas as pd

from . import api, config, records

ML_DIR = config.STATE / "ml"
CHUNK_DAYS = 7          # /games/teams caps how many rows one call returns, so ask a week at a time
REFRESH_DAYS = 3        # re-pull the last few days each run (late finishes, corrections)


def _flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}_{k}" if prefix else k, v, out)
    elif isinstance(obj, bool):
        out[prefix] = int(obj)
    elif isinstance(obj, (int, float)):
        out[prefix] = obj


def flatten(rec):
    """One API record -> one flat row: ids + every numeric stat (t_* own, o_* opponent)."""
    row = {
        "game_id": rec.get("gameId"), "season": rec.get("season"),
        "date": str(rec.get("startDate") or rec.get("gameDate") or rec.get("date") or "")[:10],
        "start": rec.get("startDate") or rec.get("gameDate"),
        "team_id": rec.get("teamId"), "team": rec.get("team"),
        "opp_id": rec.get("opponentId"), "opp": rec.get("opponent"),
        "home": int(bool(rec.get("isHome"))), "neutral": int(bool(rec.get("neutralSite"))),
        "conf_game": int(bool(rec.get("conferenceGame"))),
    }
    stats = {}
    for key, pre in (("teamStats", "t"), ("opponentStats", "o")):
        _flatten(pre, rec.get(key) or {}, stats)
    for k, v in rec.items():                       # top-level numbers (pace, etc.)
        if k not in ("gameId", "season", "teamId", "opponentId", "seasonType") and isinstance(v, (int, float)) and not isinstance(v, bool):
            stats[k] = v
    row.update(stats)
    return row


def fetch_box(season, start, end):
    rows, sample, biggest = [], None, 0
    d = start
    while d <= end:
        stop = min(d + timedelta(days=CHUNK_DAYS - 1), end)
        chunk = api.get("/games/teams", season=season, startDateRange=d.isoformat(), endDateRange=stop.isoformat())
        if chunk and sample is None:
            sample = chunk[0]
        biggest = max(biggest, len(chunk))
        rows += [flatten(r) for r in chunk]
        d = stop + timedelta(days=1)
    if sample is not None:
        ML_DIR.mkdir(parents=True, exist_ok=True)
        (ML_DIR / "sample_games_teams.json").write_text(json.dumps(sample, indent=1, default=str))
    print(f"    /games/teams {start}..{end}: {len(rows)} rows, biggest call {biggest}")
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(["game_id", "team_id"], keep="last")
    return df


def season_span(season):
    return date(season - 1, 11, 1), date(season, 4, 10)


def box_file(season):
    return ML_DIR / f"box_{season}.csv.gz"


def lines_file(season):
    return ML_DIR / f"lines_{season}.csv.gz"


def eastern_dates(box):
    """Date each game by its Eastern tip-off, like the schedule does. The API's times are UTC, so a
    7 PM ET (or later) game would otherwise be filed under the next day and throw off days of rest."""
    if not len(box):
        return box
    et = pd.to_datetime(box["start"], utc=True, errors="coerce").dt.tz_convert("America/New_York")
    return box.assign(date=et.dt.strftime("%Y-%m-%d").fillna(box["date"]))


def load_box(season):
    f = box_file(season)
    return eastern_dates(pd.read_csv(f, low_memory=False)) if f.exists() else pd.DataFrame()


def load_lines(season):
    f = lines_file(season)
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def sync(season):
    """Make sure last season is saved and this season is current. Returns {season: box df}."""
    ML_DIR.mkdir(parents=True, exist_ok=True)
    prev = season - 1
    if not box_file(prev).exists():
        start, end = season_span(prev)
        print(f"  Auto Model: downloading {prev - 1}-{str(prev)[-2:]} box scores (one time) ...")
        b = fetch_box(prev, start, end)
        if len(b):
            b.to_csv(box_file(prev), index=False)
        print(f"    {len(b)} team-games")
    if not lines_file(prev).exists():
        ln = records.get_betting_lines(prev)
        df = pd.DataFrame([{"game_id": k, **v} for k, v in ln.items()])
        df.to_csv(lines_file(prev), index=False)
        print(f"    {len(df)} lines for last season")

    cur = load_box(season)
    today = config.today_et()
    start, _ = season_span(season)
    if len(cur):
        last = pd.to_datetime(cur["date"]).max().date()
        start = max(start, last - timedelta(days=REFRESH_DAYS))
    new = eastern_dates(fetch_box(season, start, today))
    if len(new):
        cur = pd.concat([cur, new], ignore_index=True) if len(cur) else new
        cur = cur.drop_duplicates(["game_id", "team_id"], keep="last")
    if len(cur):
        cur.to_csv(box_file(season), index=False)
    print(f"  Auto Model data: {len(cur)} team-games this season, {len(load_box(prev))} last season")
    return {prev: load_box(prev), season: cur}
