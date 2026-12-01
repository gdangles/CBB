"""
Team records, ratings and the full schedule, straight from the CollegeBasketballData API.

Produces two tables (the same columns the old workbook's "All Teams" and "Games" tabs had):
  teams     one row per D-I team: records, splits, best win / worst loss, adjusted
            ratings with national ranks, pace, four factors
  schedule  one row per D-I team per game, played and upcoming, with betting lines,
            cover / over-under results and Spread / O-U Difference

About 19 API calls per run (5 lookups + 7 months of games + 7 months of lines).
"""
from datetime import date, timedelta

import pandas as pd
import requests

from . import api, config


# ----------------------------------------------------------------------
# Data pulls
# ----------------------------------------------------------------------
def get_conferences():
    data = api.get("/conferences")
    return {c.get("abbreviation"): c.get("name") for c in data if c.get("abbreviation")}


def hex_color(v):
    """'#0C2340' / '0c2340' -> '#0c2340'; anything else -> None."""
    v = str(v or "").strip().lstrip("#")
    return f"#{v.lower()}" if len(v) == 6 and all(c in "0123456789abcdefABCDEF" for c in v) else None


def get_teams(season):
    data = api.get("/teams", season=season)
    return pd.DataFrame([{"TeamID": t.get("id"), "Team": t.get("school"), "Mascot": t.get("mascot"),
                          "Conference": t.get("conference"),
                          "Color": hex_color(t.get("primaryColor") or t.get("color"))} for t in data],
                        columns=["TeamID", "Team", "Mascot", "Conference", "Color"])


def get_season_stats(season):
    data = api.get("/stats/team/season", season=season)
    rows = []
    for s in data:
        tff = (s.get("teamStats") or {}).get("fourFactors") or {}
        off = (s.get("opponentStats") or {}).get("fourFactors") or {}
        rows.append({
            "TeamID": s.get("teamId"), "Games": s.get("games") or 0,
            "W": s.get("wins") or 0, "L": s.get("losses") or 0,
            "StatsConference": s.get("conference"), "Pace": s.get("pace"),
            "eFG%": tff.get("effectiveFieldGoalPct"), "Opp eFG%": off.get("effectiveFieldGoalPct"),
            "TO%": tff.get("turnoverRatio"), "Opp TO%": off.get("turnoverRatio"),
            "ORB%": tff.get("offensiveReboundPct"), "Opp ORB%": off.get("offensiveReboundPct"),
        })
    return pd.DataFrame(rows)


def get_adjusted_ratings(season):
    data = api.get("/ratings/adjusted", season=season)
    return pd.DataFrame([{"TeamID": r.get("teamId"), "Adj Net": r.get("netRating"),
                          "Adj O": r.get("offensiveRating"), "Adj D": r.get("defensiveRating")} for r in data],
                        columns=["TeamID", "Adj Net", "Adj O", "Adj D"])


def get_srs(season):
    data = api.get("/ratings/srs", season=season)
    return pd.DataFrame([{"TeamID": r.get("teamId"), "SRS": r.get("rating")} for r in data],
                        columns=["TeamID", "SRS"])


GAMES_PER_CALL_CAP = 3000  # /games returns at most this many per request


def fetch_range(endpoint, season, start, end):
    """Fetch [start, end]; split the range in half if the per-call cap was hit."""
    chunk = api.get(endpoint, season=season, startDateRange=start.isoformat(), endDateRange=end.isoformat())
    if len(chunk) >= GAMES_PER_CALL_CAP and start < end:
        mid = start + (end - start) / 2
        return fetch_range(endpoint, season, start, mid) + fetch_range(endpoint, season, mid + timedelta(days=1), end)
    return chunk


def fetch_season(endpoint, season, id_field):
    """Pull a game-level endpoint for the whole season, month by month, de-duplicated."""
    start, end = date(season - 1, 10, 1), date(season, 4, 30)
    items, seen = [], set()
    cursor = start
    while cursor <= end:
        nxt = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        for item in fetch_range(endpoint, season, cursor, min(nxt - timedelta(days=1), end)):
            if item.get(id_field) not in seen:
                seen.add(item.get(id_field))
                items.append(item)
        cursor = nxt
    return items


def get_betting_lines(season):
    """One line per game, spread from the HOME team's view (negative = home favored)."""
    preferred = [p.lower() for p in config.PREFERRED_PROVIDERS]

    def rank(line):
        name = str(line.get("provider") or "").lower()
        return (line.get("spread") is None, preferred.index(name) if name in preferred else len(preferred))

    picked = {}
    for game in fetch_season("/lines", season, "gameId"):
        lines = [l for l in (game.get("lines") or []) if l.get("spread") is not None or l.get("overUnder") is not None]
        if lines:
            picked[game.get("gameId")] = min(lines, key=rank)

    # Sign check with moneylines: if home favorites mostly carry a POSITIVE spread,
    # the API is giving the away team's view, so flip everything to home view.
    agree = disagree = 0
    for l in picked.values():
        hml, aml, sp = l.get("homeMoneyline"), l.get("awayMoneyline"), l.get("spread")
        if None in (hml, aml, sp) or sp == 0 or hml == aml:
            continue
        if (hml < aml) == (sp < 0):
            agree += 1
        else:
            disagree += 1
    flip = -1 if disagree > agree else 1

    out = {}
    for gid, l in picked.items():
        sp, spo = l.get("spread"), l.get("spreadOpen")
        out[gid] = {
            "home_spread": None if sp is None else flip * sp,
            "home_spread_open": None if spo is None else flip * spo,
            "total": l.get("overUnder"), "total_open": l.get("overUnderOpen"),
            "home_ml": l.get("homeMoneyline"), "away_ml": l.get("awayMoneyline"),
            "provider": l.get("provider"),
        }
    return out


def is_completed(g):
    hp, ap = g.get("homePoints"), g.get("awayPoints")
    if hp is None or ap is None or hp == ap:
        return False
    return str(g.get("status", "final")).lower() in ("final", "completed", "complete")


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------
SCHEDULE_COLS = ["Date", "Time (ET)", "Team", "Conference", "Site", "Opponent", "Opp Conference", "Opp Rating",
                 "Result", "Pts", "Opp Pts", "Margin", "Score", "Spread", "Open Spread", "ATS", "O/U", "Open O/U",
                 "Game Total", "Over/Under", "Spread Difference", "O/U Difference", "Moneyline", "Opp Moneyline",
                 "Sportsbook", "Conf Game", "Status", "Game Type", "Venue", "City", "State", "GameID"]
NUMERIC_SCHEDULE = ["Time (ET)", "Opp Rating", "Pts", "Opp Pts", "Margin", "Spread", "Open Spread", "O/U",
                    "Open O/U", "Game Total", "Spread Difference", "O/U Difference", "Moneyline", "Opp Moneyline"]


def schedule_table(games, teams, ratings, d1_ids, lines=None):
    """One row per D-I team per game (each D-I vs D-I game appears twice, once from each side)."""
    conf_of = dict(zip(teams["TeamID"], teams["Conference"]))
    rating_of = dict(zip(ratings["TeamID"], ratings["Rating"]))
    lines = lines or {}

    def team_view(value, side):
        if value is None:
            return None
        return value if side == "home" else -value

    rows = []
    for g in games:
        start = pd.to_datetime(g.get("startDate"), utc=True, errors="coerce")
        local = start.tz_convert("America/New_York") if pd.notna(start) else None
        done = is_completed(g)
        neutral = bool(g.get("neutralSite"))
        for side, opp in (("home", "away"), ("away", "home")):
            tid, oid = g.get(f"{side}TeamId"), g.get(f"{opp}TeamId")
            if tid not in d1_ids:
                continue
            pts, opp_pts = g.get(f"{side}Points"), g.get(f"{opp}Points")
            orating = rating_of.get(oid)
            line = lines.get(g.get("id"), {})
            spread = team_view(line.get("home_spread"), side)
            total = line.get("total")
            ats = None
            if done and spread is not None:
                x = pts - opp_pts + spread
                ats = "Cover" if x > 0 else ("Push" if x == 0 else "Miss")
            open_spread = team_view(line.get("home_spread_open"), side)
            open_total = line.get("total_open")
            if config.ANALYSIS_LINE == "open":
                a_spread = open_spread if open_spread is not None else spread
                a_total = open_total if open_total is not None else total
            else:
                a_spread = spread if spread is not None else open_spread
                a_total = total if total is not None else open_total
            ou = None
            if done and total is not None:
                gt = pts + opp_pts
                ou = "Over" if gt > total else ("Push" if gt == total else "Under")
            rows.append({
                "Date": local.date() if local is not None else None,
                # time as a fraction of a day (the old Excel convention, which the site reads)
                "Time (ET)": None if (local is None or g.get("startTimeTbd")) else (local.hour * 60 + local.minute) / 1440,
                "Team": g.get(f"{side}Team"), "Conference": conf_of.get(tid),
                "Site": "Neutral" if neutral else side.title(), "Opponent": g.get(f"{opp}Team"),
                "Opp Conference": conf_of.get(oid) or ("non-D1" if oid not in d1_ids else None),
                "Opp Rating": None if orating is None or pd.isna(orating) else round(float(orating), 1),
                "Result": ("W" if pts > opp_pts else "L") if done else None,
                "Pts": pts if done else None, "Opp Pts": opp_pts if done else None,
                "Margin": (pts - opp_pts) if done else None, "Score": f"{pts}-{opp_pts}" if done else None,
                "Spread": spread, "Open Spread": open_spread, "ATS": ats,
                "O/U": total, "Open O/U": open_total, "Game Total": (pts + opp_pts) if done else None,
                "Over/Under": ou,
                "Spread Difference": (pts - opp_pts + a_spread) if done and a_spread is not None else None,
                "O/U Difference": (a_total - (pts + opp_pts)) if done and a_total is not None else None,
                "Moneyline": line.get(f"{side}_ml"), "Opp Moneyline": line.get(f"{opp}_ml"),
                "Sportsbook": line.get("provider"),
                "Conf Game": "Yes" if g.get("conferenceGame") else "No",
                "Status": str(g.get("status") or "").replace("_", " ").title(),
                "Game Type": g.get("tournament") or g.get("gameType"),
                "Venue": g.get("venue"), "City": g.get("city"), "State": g.get("state"), "GameID": g.get("id"),
            })
    out = pd.DataFrame(rows, columns=SCHEDULE_COLS)
    for c in NUMERIC_SCHEDULE:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if not out.empty:
        out = out.sort_values(["Date", "Time (ET)", "Team"], na_position="last").reset_index(drop=True)
    return out


def team_results(games):
    rows = []
    for g in (g for g in games if is_completed(g)):
        home_won = g["homePoints"] > g["awayPoints"]
        neutral = bool(g.get("neutralSite"))
        for side, opp, won in (("home", "away", home_won), ("away", "home", not home_won)):
            rows.append({
                "TeamID": g.get(f"{side}TeamId"), "OppID": g.get(f"{opp}TeamId"), "OppName": g.get(f"{opp}Team"),
                "Site": "vs" if (neutral or side == "home") else "@", "Neutral": neutral, "Won": won,
                "Score": f"{g[side + 'Points']}-{g[opp + 'Points']}",
                "Loc": "Neutral" if neutral else side.title(),
                "Margin": g[side + "Points"] - g[opp + "Points"], "ConfGame": bool(g.get("conferenceGame")),
            })
    return pd.DataFrame(rows)


def conference_records(results):
    conf = results[results["ConfGame"]]
    out = conf.groupby("TeamID")["Won"].agg(["sum", "count"]).reset_index()
    out["Conf W"] = out["sum"].astype(int)
    out["Conf L"] = (out["count"] - out["sum"]).astype(int)
    return out[["TeamID", "Conf W", "Conf L"]]


def location_splits(results):
    """Record and average point differential per game at Home / Away / Neutral."""
    out = pd.DataFrame({"TeamID": results["TeamID"].unique()})
    for loc in ("Home", "Away", "Neutral"):
        g = results[results["Loc"] == loc].groupby("TeamID").agg(
            W=("Won", "sum"), G=("Won", "count"), Margin=("Margin", "mean")).reset_index()
        g[f"{loc} Rec"] = g["W"].astype(int).astype(str) + "-" + (g["G"] - g["W"]).astype(int).astype(str)
        g[f"{loc} +/-"] = g["Margin"].round(1)
        out = out.merge(g[["TeamID", f"{loc} Rec", f"{loc} +/-"]], on="TeamID", how="left")
    return out


def best_win_worst_loss(results, ratings, d1_ids):
    r = results.merge(ratings.rename(columns={"TeamID": "OppID", "Rating": "OppRating"}), on="OppID", how="left")
    r["OppD1"] = r["OppID"].isin(d1_ids)

    def label(row):
        if pd.notna(row["OppRating"]):
            tag = f"{row['OppRating']:+.1f}"
        else:
            tag = "unrated" if row["OppD1"] else "non-D1"
        neutral = " (N)" if row["Neutral"] else ""
        return f"{row['Site']} {row['OppName']}{neutral}, {row['Score']} [{tag}]"

    wins = r[r["Won"] & r["OppD1"]].copy()
    wins["Sort"] = pd.to_numeric(wins["OppRating"], errors="coerce").fillna(float("-inf"))
    best = wins.loc[wins.groupby("TeamID")["Sort"].idxmax()]
    best = best.assign(**{"Best Win": best.apply(label, axis=1)})[["TeamID", "Best Win"]] if len(best) else \
        pd.DataFrame(columns=["TeamID", "Best Win"])

    losses = r[~r["Won"]].copy()
    losses["Sort"] = pd.to_numeric(losses["OppRating"], errors="coerce").fillna(float("inf"))
    losses.loc[~losses["OppD1"], "Sort"] = float("-inf")
    worst = losses.loc[losses.groupby("TeamID")["Sort"].idxmin()]
    worst = worst.assign(**{"Worst Loss": worst.apply(label, axis=1)})[["TeamID", "Worst Loss"]] if len(worst) else \
        pd.DataFrame(columns=["TeamID", "Worst Loss"])
    return best.merge(worst, on="TeamID", how="outer")


def quality_ratings(df, season):
    """Rating used to judge wins/losses: this season's SRS -> Adj Net -> last season's."""
    order = {"srs": ["SRS"], "adj_net": ["Adj Net"]}.get(config.QUALITY_RATING, ["SRS", "Adj Net"])
    for col in order:
        if df[col].notna().any():
            return df[["TeamID", col]].rename(columns={col: "Rating"}), col
    prev = season - 1
    getters = {"SRS": get_srs, "Adj Net": get_adjusted_ratings}
    for col in order:
        prior = getters[col](prev)
        if not prior.empty and prior[col].notna().any():
            prior = pd.to_numeric(prior.set_index("TeamID")[col], errors="coerce")
            return prior.rename("Rating").reset_index(), f"last season's {col} (current not out yet)"
    return pd.DataFrame(columns=["TeamID", "Rating"]), "no ratings available yet"


def win_pct(wins, losses):
    total = wins + losses
    return (wins / total.where(total > 0)).fillna(0).round(3)


def as_percent(series):
    """Rates as percents (52.3). The API may send 0.523 or 52.3; handle both."""
    series = pd.to_numeric(series, errors="coerce")
    if series.notna().any() and series.abs().max() <= 1.5:
        series = series * 100
    return series.round(1)


TEAM_COLS = ["Team", "Conference", "Record", "W", "L", "Win %", "Conf Record", "Conf W", "Conf L", "Conf Win %",
             "Home Rec", "Home +/-", "Away Rec", "Away +/-", "Neutral Rec", "Neutral +/-", "Best Win", "Worst Loss",
             "Adj Net", "Net Rk", "SRS", "Adj O", "O Rk", "Adj D", "D Rk", "Pace",
             "eFG%", "Opp eFG%", "TO%", "Opp TO%", "ORB%", "Opp ORB%", "Games", "Mascot", "Color", "TeamID"]


def build(season=None):
    """Pull everything and return {"season", "teams", "schedule", "conferences", "rating_desc"}."""
    season = season or config.SEASON or config.current_season()
    print(f"Pulling season {season - 1}-{str(season)[-2:]} ...")
    conf_names = get_conferences()
    teams = get_teams(season)
    records = get_season_stats(season)
    if records.empty and config.SEASON is None:
        print("No stats yet for this season - falling back to last season.")
        season -= 1
        teams = get_teams(season)
        records = get_season_stats(season)

    df = teams.merge(records, on="TeamID", how="left")
    df = df.merge(get_adjusted_ratings(season), on="TeamID", how="left")
    df = df.merge(get_srs(season), on="TeamID", how="left")
    print(f"  ratings: Adj Net for {df['Adj Net'].notna().sum()} teams, SRS for {df['SRS'].notna().sum()}")
    df["Conference"] = df["Conference"].fillna(df.get("StatsConference"))
    df = df.drop(columns=["StatsConference"], errors="ignore")
    df = df[df["Conference"].notna()].copy()

    for col in ["Games", "W", "L"]:
        df[col] = df[col].fillna(0).astype(int)
    df["Record"] = df["W"].astype(str) + "-" + df["L"].astype(str)
    df["Win %"] = win_pct(df["W"], df["L"])
    for col in ["eFG%", "Opp eFG%", "TO%", "Opp TO%", "ORB%", "Opp ORB%"]:
        df[col] = as_percent(df[col])
    for col in ["Adj Net", "SRS", "Adj O", "Adj D", "Pace"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").round(1)
    df["Net Rk"] = df["Adj Net"].rank(ascending=False, method="min").astype("Int64")
    df["O Rk"] = df["Adj O"].rank(ascending=False, method="min").astype("Int64")
    df["D Rk"] = df["Adj D"].rank(ascending=True, method="min").astype("Int64")

    try:
        all_games = fetch_season("/games", season, "id")
        results = team_results(all_games)
    except requests.HTTPError as e:
        print(f"  skipping game-based columns ({e})")
        all_games, results = [], pd.DataFrame()
    ratings, rating_desc = quality_ratings(df, season)
    d1_ids = set(teams["TeamID"])
    try:
        lines = get_betting_lines(season)
    except requests.HTTPError as e:
        print(f"  skipping betting lines ({e})")
        lines = {}
    schedule = schedule_table(all_games, teams, ratings, d1_ids, lines)
    played = int(schedule["Result"].notna().sum()) if not schedule.empty else 0
    print(f"  games: {len(schedule)} team-game rows ({played} with results), lines for {len(lines)} games")

    if not results.empty:
        df = df.merge(conference_records(results), on="TeamID", how="left")
        df = df.merge(location_splits(results), on="TeamID", how="left")
        df = df.merge(best_win_worst_loss(results, ratings, d1_ids), on="TeamID", how="left")
    for col in ["Conf W", "Conf L"]:
        df[col] = df[col].fillna(0).astype(int) if col in df else 0
    df["Conf Record"] = df["Conf W"].astype(str) + "-" + df["Conf L"].astype(str)
    df["Conf Win %"] = win_pct(df["Conf W"], df["Conf L"])
    for col in ["Home Rec", "Away Rec", "Neutral Rec"]:
        df[col] = df[col].fillna("0-0") if col in df else "0-0"
    for col in ["Best Win", "Worst Loss"]:
        df[col] = df[col].fillna("-") if col in df else "-"
    for col in ["Home +/-", "Away +/-", "Neutral +/-"]:
        if col not in df:
            df[col] = None
    df = df[[c for c in TEAM_COLS if c in df.columns]].reset_index(drop=True)
    print(f"  {len(df)} teams across {df['Conference'].nunique()} conferences; best win / worst loss by {rating_desc}")
    return {"season": season, "teams": df, "schedule": schedule, "conferences": conf_names, "rating_desc": rating_desc}
