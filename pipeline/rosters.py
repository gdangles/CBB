"""
Rosters (name, number, position, class, height) for the site's team pages.

Rosters barely change during the season, so they're kept in state/rosters.json and only
re-pulled from the API when that file is more than ROSTER_MAX_AGE_DAYS old (1 API call).
"""
import json
from datetime import date

import pandas as pd

from . import api, config


def class_year(start_season, season):
    if start_season is None or pd.isna(start_season):
        return None
    yr = int(season - start_season + 1)
    return {1: "Fr", 2: "So", 3: "Jr", 4: "Sr"}.get(yr, "Gr" if yr > 4 else None)


def height_str(inches):
    try:
        inches = float(inches)
    except (TypeError, ValueError):
        return None
    if inches <= 0:
        return None
    return f"{int(inches) // 12}-{int(round(inches)) % 12}"


def pull(season, teams):
    names = dict(zip(teams["TeamID"], teams["Team"]))
    data = api.get("/teams/roster", season=season)
    players = []
    for t in data:
        team = names.get(t.get("teamId")) or t.get("team")
        if not team:
            continue
        for p in t.get("players") or []:
            name = p.get("name") or f"{p.get('firstName', '')} {p.get('lastName', '')}".strip()
            if not name:
                continue
            jersey = p.get("jersey")
            players.append({"team": team, "name": name, "num": None if jersey in (None, "") else str(jersey),
                            "pos": p.get("position"), "cls": class_year(p.get("startSeason"), season),
                            "ht": height_str(p.get("height"))})
    return players


def load_or_refresh(season, teams):
    """The saved rosters, re-pulled from the API if they're stale. Never fails the update."""
    saved = None
    if config.ROSTERS_FILE.exists():
        try:
            saved = json.loads(config.ROSTERS_FILE.read_text(encoding="utf-8"))
        except ValueError:
            saved = None
    age = None
    if saved and saved.get("updated"):
        age = (config.today_et() - date.fromisoformat(saved["updated"][:10])).days
    if saved and saved.get("season") == season and age is not None and age < config.ROSTER_MAX_AGE_DAYS:
        print(f"Rosters: {len(saved['players'])} players (saved {age} day(s) ago)")
        return saved
    try:
        players = pull(season, teams)
        if players:
            saved = {"updated": config.today_et().isoformat(), "season": season, "players": players}
            config.ROSTERS_FILE.write_text(json.dumps(saved, ensure_ascii=False, indent=0), encoding="utf-8")
            print(f"Rosters: pulled {len(players)} players from the API")
    except Exception as e:
        print(f"Rosters: refresh skipped ({e})")
    return saved or {"players": []}
