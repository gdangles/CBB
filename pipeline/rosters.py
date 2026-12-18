"""
Rosters (name, number, position, class, height) plus each player's season stats, for the site.

Class counts from a player's FIRST season on any D-I roster (players.py keeps that history), so a
senior who transferred this year shows as a senior, not a freshman. The API doesn't say who
redshirted or took a medical year, so those players can still show one class too high.

Rosters are re-pulled every day (1 API call; reruns the same day reuse it).
"""
import json

import pandas as pd

from . import api, config, players as P


def pull(season, teams, hist):
    names = dict(zip(teams["TeamID"], teams["Team"]))
    data = api.get("/teams/roster", season=season)
    out = []
    for t in data:
        team = names.get(t.get("teamId")) or t.get("team")
        if not team:
            continue
        for p in t.get("players") or []:
            name = p.get("name") or f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
            if not name:
                continue
            jersey = p.get("jersey")
            ht = P.num(p.get("height"))
            wt = P.num(p.get("weight"))
            out.append({"team": team, "id": None if p.get("id") is None else str(p["id"]), "name": name,
                        "num": None if jersey in (None, "") else str(jersey), "pos": p.get("position"),
                        "cls": P.class_year(P.first_season(hist, p), season), "ht": P.height_str(ht),
                        "wt": None if pd.isna(wt) or wt <= 0 else int(wt)})
    # this season's rosters go into the history too (heights, first seasons for next year)
    P.add_roster_season(hist, data, season)
    P.save_history(hist)
    return out


def add_stats(players, stats):
    """Attach each player's season stats; add any D-I player who has played but isn't on the roster file."""
    by_name = {}
    for (team, aid), st in stats.items():
        by_name.setdefault((team, P.norm_name(st["name"])), (aid, st))
    used = set()
    for p in players:
        key = (p["team"], p.get("id"))
        st = stats.get(key)
        if st is None:
            hit = by_name.get((p["team"], P.norm_name(p["name"])))
            if hit:
                key, st = (p["team"], hit[0]), hit[1]
        if st is not None:
            used.add(key)
            p["st"] = {k: v for k, v in st.items() if k != "name"}
    d1 = {p["team"] for p in players}            # box scores also list non-D-I opponents' players; skip those
    for (team, aid), st in stats.items():
        if (team, aid) not in used and team in d1:
            players.append({"team": team, "id": aid, "name": st["name"], "num": None, "pos": None, "cls": None,
                            "ht": None, "st": {k: v for k, v in st.items() if k != "name"}})
    return players


def load_or_refresh(season, teams, hist=None, player_games=None):
    """Today's rosters with stats. Never fails the update: falls back to the saved file."""
    hist = hist if hist is not None else P.load_history()
    saved = None
    if config.ROSTERS_FILE.exists():
        try:
            saved = json.loads(config.ROSTERS_FILE.read_text(encoding="utf-8"))
        except ValueError:
            saved = None
    try:
        players = pull(season, teams, hist)
        if players:
            saved = {"updated": config.today_et().isoformat(), "season": season, "players": players}
            config.ROSTERS_FILE.write_text(json.dumps(saved, ensure_ascii=False, indent=0), encoding="utf-8")
            counts = pd.Series([p["cls"] for p in players]).value_counts().to_dict()
            print(f"Rosters: pulled {len(players)} players from the API; classes "
                  + ", ".join(f"{k} {counts.get(k, 0)}" for k in ("Fr", "So", "Jr", "Sr", "Gr")))
    except api.ApiError as e:
        print(f"Rosters: refresh skipped ({e}); using the saved file")
    except Exception as e:
        print(f"Rosters: refresh skipped ({e!r}); using the saved file")
    saved = saved or {"players": []}
    stats = P.season_stats(player_games)
    if stats:
        saved = {**saved, "players": add_stats([dict(p) for p in saved["players"]], stats)}
        print(f"  Player stats: {sum(1 for p in saved['players'] if p.get('st'))} players with stats this season")
    return saved
