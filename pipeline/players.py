"""
Players: every player's line from every game, each player's D-I history, and the player inputs
the Auto Model can use.

Saved in state/ (committed, so each piece is only downloaded once):
    state/ml/players_<season>.csv.gz   one row per player per game (minutes, points, rebounds, ...)
    state/player_history.json          for each player (by API id): first season on any D-I roster,
                                       height, and the seasons already pulled

API cost:
    one time: past rosters (6 calls) + last season's player box scores (~25 calls)
              + this season so far (~7 calls)
    each day: about 1 call (the last few days of player box scores)

Model inputs (named ply_*), each team's numbers from games played BEFORE the game being scored:
    Missing players  rotation players who sat out the team's last game (they had been playing),
                     weighted by their usual minutes and production. The model only knows a player
                     is out once he has missed a game; same-day injury news isn't in the data.
    Experience       minutes-weighted years in D-I (from player_history.json, so transfers count)
    Size             minutes-weighted height
    Depth            how much of the scoring runs through the top player; how many minutes the
                     bench plays; how productive the 6th-9th men are; how many players are in the
                     rotation
    Player form      the top 9 players' last 3 games compared with their season averages,
                     weighted by their minutes (a 9th man counts less than a starter)
"""
import json
import re
from collections import Counter, deque
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import api, config, ml_data

HISTORY_FILE = config.PLAYER_HISTORY_FILE
HISTORY_SEASONS = 6        # past rosters kept, so a 6th-year player's first season is still found
CHUNK_DAYS = 7             # player box scores asked for a week at a time
REFRESH_DAYS = 3           # re-pull the last few days each run (late finishes, corrections)
MIN_TEAM_GAMES = 3         # a team needs this many games with player data before its inputs count
ROTATION_MPG = 12          # "rotation player" = this many minutes a game or more ...
ROTATION_SHARE = 0.4       # ... and played in at least this share of the team's games
RECENT_GAMES = 6           # a missing player must have played in one of the team's last games before this
ROTATION_SIZE = 9          # depth and form look at a team's top 9 players by minutes
DEPTH_MPG = 10             # players averaging this much (and in 40% of games) count toward rotation size
NOTE_DAYS = 14             # write "missing players" notes for games this recent (and upcoming)


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def made_att(obj):
    obj = obj or {}
    return num(obj.get("made")), num(obj.get("attempted"))


def norm_name(s):
    return re.sub(r"[^a-z]", "", str(s or "").lower().replace(" jr", "").replace(" iii", "").replace(" ii", ""))


def class_year(first, season):
    if first is None:
        return None
    yr = int(season - first + 1)
    return {1: "Fr", 2: "So", 3: "Jr", 4: "Sr"}.get(yr, "Gr" if yr > 4 else None)


def height_str(inches):
    if inches is None or not np.isfinite(inches) or inches <= 0:
        return None
    return f"{int(inches) // 12}-{int(round(inches)) % 12}"


# ----------------------------------------------------------------------
# D-I history (classes that follow transfers)
# ----------------------------------------------------------------------
def load_history():
    try:
        h = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        h = {}
    h.setdefault("pulled", [])
    h.setdefault("first", {})          # athlete id -> first season on any D-I roster
    h.setdefault("first_by_name", {})  # name|birth date -> first season (if the id ever changes)
    h.setdefault("height", {})         # athlete id -> inches (latest seen)
    return h


def save_history(h):
    HISTORY_FILE.write_text(json.dumps(h, separators=(",", ":")), encoding="utf-8")


def add_roster_season(h, data, season):
    """Fold one season's rosters (raw API answer) into the history."""
    first, by_name, height = h["first"], h["first_by_name"], h["height"]
    for t in data or []:
        for p in t.get("players") or []:
            pid = p.get("id")
            seen = season
            start = num(p.get("startSeason"))
            if np.isfinite(start) and 1990 < start <= season:
                seen = min(seen, int(start))
            if pid is not None:
                k = str(pid)
                first[k] = min(first.get(k, seen), seen)
                ht = num(p.get("height"))
                if np.isfinite(ht) and ht > 0:
                    height[k] = ht
            dob = p.get("dateOfBirth")
            if dob:
                nk = f"{norm_name(p.get('name'))}|{str(dob)[:10]}"
                by_name[nk] = min(by_name.get(nk, seen), seen)


def first_season(h, p):
    """First D-I season for a roster entry: its own id, then name + birth date, then its startSeason."""
    cands = []
    if p.get("id") is not None and str(p["id"]) in h["first"]:
        cands.append(h["first"][str(p["id"])])
    dob = p.get("dateOfBirth")
    if dob:
        nk = f"{norm_name(p.get('name'))}|{str(dob)[:10]}"
        if nk in h["first_by_name"]:
            cands.append(h["first_by_name"][nk])
    start = num(p.get("startSeason"))
    if np.isfinite(start) and start > 1990:
        cands.append(int(start))
    return min(cands) if cands else None


def sync_history(season):
    """Pull any past seasons' rosters not saved yet (one call each, once ever)."""
    h = load_history()
    want = [s for s in range(season - HISTORY_SEASONS, season) if s not in h["pulled"]]
    for s in want:
        try:
            data = api.get("/teams/roster", season=s)
        except Exception as e:                    # tried again tomorrow
            print(f"  Player history: {s} rosters skipped ({e!r})")
            continue
        add_roster_season(h, data, s)
        h["pulled"].append(s)
    if want:
        h["pulled"] = sorted(set(h["pulled"]))
        save_history(h)
        print(f"  Player history: added {len(want)} past season(s) of rosters; {len(h['first'])} players known")
    return h


# ----------------------------------------------------------------------
# Player box scores
# ----------------------------------------------------------------------
COLS = ["game_id", "season", "date", "start", "team_id", "team", "opp", "athlete_id", "name", "pos", "starter",
        "min", "pts", "reb", "oreb", "ast", "tov", "stl", "blk", "pf", "fgm", "fga", "tpm", "tpa", "ftm", "fta",
        "usage", "ortg", "drtg", "gs"]


def flatten(rec):
    """One API record (one team in one game) -> one row per player."""
    base = {"game_id": rec.get("gameId"), "season": rec.get("season"),
            "date": str(rec.get("startDate") or "")[:10], "start": rec.get("startDate"),
            "team_id": rec.get("teamId"), "team": rec.get("team"), "opp": rec.get("opponent")}
    out = []
    for p in rec.get("players") or []:
        reb = p.get("rebounds") or {}
        if not isinstance(reb, dict):
            reb = {"total": reb}
        fgm, fga = made_att(p.get("fieldGoals"))
        tpm, tpa = made_att(p.get("threePointFieldGoals"))
        ftm, fta = made_att(p.get("freeThrows"))
        out.append({**base, "athlete_id": p.get("athleteId"), "name": p.get("name"), "pos": p.get("position"),
                    "starter": int(bool(p.get("starter"))), "min": num(p.get("minutes")), "pts": num(p.get("points")),
                    "reb": num(reb.get("total")), "oreb": num(reb.get("offensive")), "ast": num(p.get("assists")),
                    "tov": num(p.get("turnovers")), "stl": num(p.get("steals")), "blk": num(p.get("blocks")),
                    "pf": num(p.get("fouls")), "fgm": fgm, "fga": fga, "tpm": tpm, "tpa": tpa, "ftm": ftm, "fta": fta,
                    "usage": num(p.get("usage")), "ortg": num(p.get("offensiveRating")),
                    "drtg": num(p.get("defensiveRating")), "gs": num(p.get("gameScore"))})
    return out


def file_for(season):
    return ml_data.ML_DIR / f"players_{season}.csv.gz"


def load(season):
    f = file_for(season)
    if not f.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(f, low_memory=False)


def expected_counts(box):
    """Team-games per Eastern date in the team box scores, to tell whether a player pull came back short."""
    if box is None or not len(box):
        return Counter()
    return Counter(pd.to_datetime(box["date"]).dt.date)


def fetch_range(season, start, end, expect, stats):
    """One call for [start, end]; split it in half if it came back clearly short of the team box scores
    (the API caps how much one call returns)."""
    # the API's times are UTC: a 9 PM Eastern game on `end` starts after midnight UTC, so ask a day past it
    chunk = api.get("/games/players", season=season, startDateRange=start.isoformat(),
                    endDateRange=(end + timedelta(days=1)).isoformat())
    stats["calls"] += 1
    stats["biggest"] = max(stats["biggest"], len(chunk))
    want = sum(v for d, v in expect.items() if start <= d <= end)
    if want and len(chunk) < 0.9 * want and len(chunk) >= 200 and start < end:
        stats["split"] += 1
        mid = start + (end - start) // 2
        return fetch_range(season, start, mid, expect, stats) + fetch_range(season, mid + timedelta(days=1), end, expect, stats)
    return chunk


def fetch(season, start, end, box=None):
    expect = expected_counts(box)
    stats = {"calls": 0, "biggest": 0, "split": 0}
    rows, d = [], start
    while d <= end:
        stop = min(d + timedelta(days=CHUNK_DAYS - 1), end)
        for rec in fetch_range(season, d, stop, expect, stats):
            rows += flatten(rec)
        d = stop + timedelta(days=1)
    df = pd.DataFrame(rows, columns=COLS)
    if len(df):
        df = ml_data.eastern_dates(df)        # chunks overlap a day (late games are past midnight UTC)
        df = df.drop_duplicates(["game_id", "team_id", "athlete_id"], keep="last")
    print(f"    /games/players {start}..{end}: {len(df)} player-games, {stats['calls']} calls"
          + (f" ({stats['split']} split for size)" if stats["split"] else "") + f", biggest call {stats['biggest']}")
    return df


def sync(season, boxes=None):
    """Make sure last season is saved and this season is current. Returns {season: player df}."""
    boxes = boxes or {}
    ml_data.ML_DIR.mkdir(parents=True, exist_ok=True)
    prev = season - 1
    if not file_for(prev).exists():
        start, end = ml_data.season_span(prev)
        print(f"  Players: downloading {prev - 1}-{str(prev)[-2:]} player box scores (one time) ...")
        p = fetch(prev, start, end, boxes.get(prev))
        if len(p):
            p.to_csv(file_for(prev), index=False)
    cur = load(season)
    today = config.today_et()
    start, _ = ml_data.season_span(season)
    if len(cur):
        last = pd.to_datetime(cur["date"]).max().date()
        start = max(start, last - timedelta(days=REFRESH_DAYS))
    new = fetch(season, start, today, boxes.get(season))
    if len(new):
        keep = cur[pd.to_datetime(cur["date"]).dt.date < start] if len(cur) else cur
        cur = pd.concat([keep, new], ignore_index=True) if len(keep) else new
        cur = cur.drop_duplicates(["game_id", "team_id", "athlete_id"], keep="last")
        cur.to_csv(file_for(season), index=False)
    print(f"  Players: {len(cur)} player-games this season ({cur['athlete_id'].nunique() if len(cur) else 0} players), "
          f"{len(load(prev))} last season")
    return {prev: load(prev), season: cur}


# ----------------------------------------------------------------------
# Season stats for the site
# ----------------------------------------------------------------------
def season_stats(pg):
    """Per player per team: games, starts, per-game numbers and shooting, from the game rows."""
    if pg is None or not len(pg):
        return {}
    d = pg[pd.to_numeric(pg["min"], errors="coerce").fillna(0) > 0]
    if not len(d):
        return {}
    num_cols = ["min", "pts", "reb", "oreb", "ast", "tov", "stl", "blk", "pf", "fgm", "fga", "tpm", "tpa", "ftm", "fta"]
    d = d.assign(**{c: pd.to_numeric(d[c], errors="coerce").fillna(0) for c in num_cols})
    d = d.assign(usage_w=pd.to_numeric(d["usage"], errors="coerce") * d["min"],
                 ortg_w=pd.to_numeric(d["ortg"], errors="coerce") * d["min"],
                 has_usage=pd.to_numeric(d["usage"], errors="coerce").notna() * d["min"],
                 has_ortg=pd.to_numeric(d["ortg"], errors="coerce").notna() * d["min"])
    g = d.groupby(["team", "athlete_id"])
    agg = g[num_cols + ["starter", "usage_w", "ortg_w", "has_usage", "has_ortg"]].sum()
    agg["g"] = g.size()
    agg["name"] = g["name"].last()
    out = {}
    for (team, aid), r in agg.iterrows():
        n = r["g"]
        pct = lambda m, a: round(100 * m / a, 1) if a > 0 else None
        out[(team, str(int(aid)) if pd.notna(aid) else None)] = {
            "g": int(n), "gs": int(r["starter"]), "mpg": round(r["min"] / n, 1), "ppg": round(r["pts"] / n, 1),
            "rpg": round(r["reb"] / n, 1), "apg": round(r["ast"] / n, 1), "spg": round(r["stl"] / n, 1),
            "bpg": round(r["blk"] / n, 1), "tpg": round(r["tov"] / n, 1),
            "fg": pct(r["fgm"], r["fga"]), "tp": pct(r["tpm"], r["tpa"]), "ft": pct(r["ftm"], r["fta"]),
            "tpm": round(r["tpm"] / n, 1),
            "usg": round(r["usage_w"] / r["has_usage"], 1) if r["has_usage"] > 0 else None,
            "ortg": round(r["ortg_w"] / r["has_ortg"], 1) if r["has_ortg"] > 0 else None,
            "name": r["name"]}
    return out


# ----------------------------------------------------------------------
# Model inputs (no peeking: a game only sees player games from earlier dates)
# ----------------------------------------------------------------------
class TeamState:
    __slots__ = ("n", "min_tot", "pts_tot", "players", "recent", "last")

    def __init__(self):
        self.n = 0                      # team games with player data
        self.min_tot = 0.0
        self.pts_tot = 0.0
        self.players = {}               # athlete -> [games, minutes, points, game score sum, last3 deque, name]
        self.recent = deque(maxlen=RECENT_GAMES + 1)   # sets of who played, newest last
        self.last = None


def team_inputs(t, season, hist):
    """One team's player inputs as of now, plus who is missing (for the notes)."""
    if t.n < MIN_TEAM_GAMES:
        return None, []
    rows = []
    for aid, (g, mn, pts, gs, last3, name) in t.players.items():
        rows.append((aid, g, mn, pts, gs, last3, name))
    team_mpg = t.min_tot / t.n if t.n else 200.0
    last_game = t.recent[-1] if t.recent else set()
    before = set().union(*list(t.recent)[:-1]) if len(t.recent) > 1 else set()
    missing, miss_min, miss_val = [], 0.0, 0.0
    by_min = sorted(rows, key=lambda r: -r[2])
    for aid, g, mn, pts, gs, last3, name in by_min:
        mpg = mn / g
        if mpg >= ROTATION_MPG and g >= ROTATION_SHARE * t.n and aid not in last_game and aid in before:
            miss_min += mpg / max(team_mpg, 1)              # share of the team's minutes
            miss_val += gs / g
            missing.append((name, mpg, pts / g))
    # experience and size, weighted by minutes this season
    w_exp = w_ht = s_exp = s_ht = 0.0
    for aid, g, mn, pts, gs, last3, name in rows:
        first = hist["first"].get(str(aid))
        yrs = min(season - first + 1, 5) if first is not None else 1
        s_exp += mn * yrs
        w_exp += mn
        ht = hist["height"].get(str(aid))
        if ht:
            s_ht += mn * ht
            w_ht += mn
    top = by_min[:5]
    bench = 1 - sum(r[2] for r in top) / t.min_tot if t.min_tot else np.nan
    star = max((r[3] for r in rows), default=0) / t.pts_tot if t.pts_tot else np.nan
    rotation = by_min[:ROTATION_SIZE]
    # bench production: the 6th-9th men's game score per team game (a bench that plays and produces)
    bench_q = sum(r[4] for r in rotation[5:]) / t.n
    rot_n = sum(1 for r in rows if r[2] / r[1] >= DEPTH_MPG and r[1] >= ROTATION_SHARE * t.n)
    # form: each rotation player's last 3 games vs his season, weighted by his minutes per game
    fw = [(r[2] / r[1], np.mean(r[5]) - r[4] / r[1]) for r in rotation if len(r[5]) >= 2]
    form = sum(w * v for w, v in fw) / sum(w for w, _ in fw) if fw else 0.0
    vals = {"missing_val": miss_val, "missing_min": miss_min, "missing_n": float(len(missing)),
            "exp": s_exp / w_exp if w_exp else np.nan, "height": s_ht / w_ht if w_ht else np.nan,
            "star": star, "bench": bench, "bench_q": bench_q, "rot_n": float(rot_n), "form": float(form)}
    return vals, missing


def build(G, pdata, hist):
    """Player inputs for every game in G (home minus away, and both together for totals), and notes."""
    if not pdata:
        return None
    pg = pd.concat([d.assign(season=s) for s, d in pdata.items() if d is not None and len(d)], ignore_index=True)
    if not len(pg):
        return None
    pg["date"] = pd.to_datetime(pg["date"]).dt.date
    for c in ("min", "pts", "gs"):
        pg[c] = pd.to_numeric(pg[c], errors="coerce").fillna(0.0)
    pg = pg[pg["athlete_id"].notna()]
    by_day = {d: grp for d, grp in pg.groupby("date")}
    g_by_day = {d: idx.to_numpy() for d, idx in G.groupby("date").groups.items()}
    season_of = dict(zip(pg["date"], pg["season"]))
    season_of.update(dict(zip(G["date"], G["season"])))
    n = len(G)
    keys = ["missing_val", "missing_min", "missing_n", "exp", "height", "star", "bench", "bench_q", "rot_n", "form"]
    H = {k: np.full(n, np.nan) for k in keys}
    A = {k: np.full(n, np.nan) for k in keys}
    miss_h, miss_a = [None] * n, [None] * n
    states = {}
    homes, aways = G["home"].to_numpy(), G["away"].to_numpy()
    for day in sorted(set(by_day) | set(g_by_day)):
        s = season_of[day]
        for k in g_by_day.get(day, ()):                       # 1) score the day's games from earlier games
            for team, out, miss in ((homes[k], H, miss_h), (aways[k], A, miss_a)):
                t = states.get((s, team))
                if t is None:
                    continue
                vals, missing = team_inputs(t, s, hist)
                if vals is None:
                    continue
                for key in keys:
                    out[key][k] = vals[key]
                miss[k] = missing
        grp = by_day.get(day)
        if grp is None:
            continue
        for (team, gid), tg in grp.groupby(["team", "game_id"]):  # 2) then add the day's games
            t = states.setdefault((s, team), TeamState())
            played = set()
            for aid, name, mn, pts, gs in zip(tg["athlete_id"], tg["name"], tg["min"], tg["pts"], tg["gs"]):
                if mn <= 0:
                    continue
                aid = int(aid)
                rec = t.players.get(aid)
                if rec is None:
                    rec = t.players[aid] = [0, 0.0, 0.0, 0.0, deque(maxlen=3), name]
                rec[0] += 1
                rec[1] += mn
                rec[2] += pts
                rec[3] += gs
                rec[4].append(gs)
                played.add(aid)
                t.min_tot += mn
                t.pts_tot += pts
            if played:
                t.n += 1
                t.recent.append(played)
                t.last = day
    X = {
        "ply_missing_val": H["missing_val"] - A["missing_val"],
        "ply_missing_min": H["missing_min"] - A["missing_min"],
        "ply_missing_sum": H["missing_val"] + A["missing_val"],
        "ply_exp": H["exp"] - A["exp"],
        "ply_height": H["height"] - A["height"],
        "ply_star": H["star"] - A["star"],
        "ply_bench": H["bench"] - A["bench"],
        "ply_bench_sum": H["bench"] + A["bench"],
        "ply_bench_q": H["bench_q"] - A["bench_q"],
        "ply_rotation": H["rot_n"] - A["rot_n"],
        "ply_form": H["form"] - A["form"],
        "ply_form_sum": H["form"] + A["form"],
    }
    return {"X": X, "home": H, "away": A, "miss_home": miss_h, "miss_away": miss_a}


def missing_text(team, missing):
    if not missing:
        return ""
    share = sum(m[1] for m in missing) / 200 * 100       # a team plays 200 minutes a game
    who = ", ".join(f"{m[0]} ({m[2]:.1f} ppg)" for m in sorted(missing, key=lambda m: -m[2])[:3])
    k = len(missing)
    return (f"{team}: {k} rotation player{'s' if k > 1 else ''} sat out its last game "
            f"(~{share:.0f}% of its minutes): {who}")


def notes(G, built, today):
    """"Missing players" notes for recent and upcoming games, for the site."""
    if built is None:
        return {}
    out = {}
    dates = G["date"].to_numpy()
    lo, hi = today - timedelta(days=NOTE_DAYS), today + timedelta(days=1)
    for k in np.flatnonzero([(lo <= d <= hi) for d in dates]):
        h = missing_text(G.at[k, "home"], built["miss_home"][k])
        a = missing_text(G.at[k, "away"], built["miss_away"][k])
        if h or a:
            out[G.at[k, "game_id"]] = {"home": h, "away": a,
                                       "home_n": len(built["miss_home"][k] or []), "away_n": len(built["miss_away"][k] or [])}
    return out
