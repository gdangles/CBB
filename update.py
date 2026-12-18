"""
CBB Hype daily update: pull the data, run the models, write the website's data files.

    python update.py              full update (needs CBBD_API_KEY)
    python update.py --no-torvik  skip the Torvik download
    python update.py --skip-if-done   do nothing if today's update already ran

Writes site/data/*.json (what the website reads) and updates state/ (the pick engine's
memory). In GitHub this runs every morning from .github/workflows/daily.yml.
"""
import json
import os
import sys
import time

from pipeline import api, config, export, methods, picks, players, records, rosters, torvik, ml_data


LAST_METHODS = None


def already_done_today():
    try:
        return json.loads(config.PARAMS_FILE.read_text()).get("as_of") == config.today_et().isoformat()
    except (OSError, ValueError):
        return False


def set_output(**kv):
    """Tell the GitHub workflow what happened (no-op when run by hand)."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            for k, v in kv.items():
                f.write(f"{k}={v}\n")


def main(argv):
    t0 = time.time()
    if "--skip-if-done" in argv and already_done_today():
        print("Today's update already ran (the Mac uploader started it) - nothing to do.")
        set_output(ran="false")
        return
    built = records.build()
    season, teams, schedule = built["season"], built["teams"], built["schedule"]

    tr_ratings, tr_games = (torvik.run(season, teams, schedule) if "--no-torvik" not in argv
                            else (None, None))

    try:
        ml_box = ml_data.sync(season)
    except Exception as e:                      # the Auto Model's data; never blocks the rest
        print(f"Auto Model data failed: {e!r}")
        ml_box = None

    hist, player_games = players.load_history(), None
    try:                                        # player box scores + D-I history; never blocks the rest
        hist = players.sync_history(season)
        player_games = players.sync(season, ml_box)
    except Exception as e:
        print(f"Player data failed: {e!r}")

    engine = picks.run(teams, schedule)
    try:
        meth = methods.run(teams, schedule, engine["log"], tr_games, boxes=ml_box, season=season,
                           player_data=(player_games, hist) if player_games else None)
    except Exception as e:                      # the main picks still go out if this breaks
        print(f"Methods engine failed: {e!r}")
        meth = {}

    global LAST_METHODS
    LAST_METHODS = meth
    roster = rosters.load_or_refresh(season, teams, hist, (player_games or {}).get(season))

    now = config.now_et()
    meta = {
        "updated": now.isoformat(timespec="seconds"), "date": now.date().isoformat(), "season": season,
        "rating_desc": built["rating_desc"], "api_calls": api.CALLS, "api_reused": api.CACHED,
        "torvik": bool(tr_games is not None and len(tr_games)),
    }
    sizes = {
        "core.json": export.write("core.json", {
            "meta": meta,
            "tables": {
                "All Teams": export.table(teams),
                "Games": export.table(schedule),
                "Picks": export.table(engine["picks"]),
                "Pick Log": export.table(engine["pick_log"]),
                "Model": export.table(engine["model"]),
                "Torvik": export.table(None if tr_games is None or not len(tr_games) else tr_games[[c for c in
                    ["GameID", "Torvik Home Margin", "Torvik Total", "Torvik Home Win %", "Torvik Prediction", "SavedAt"] if c in tr_games]]),
            },
        }),
        "methods.json": export.write("methods.json", {
            "Method Picks": export.table(meth.get("method_picks")),
            "Method Factors": export.table(meth.get("method_factors")),
            "Method Weights": export.table(meth.get("method_weights")),
            "Team Spots": export.table(meth.get("team_spots")),
            "Player Notes": export.table(meth.get("player_notes")),
            "Auto Model Factors": export.table(meth.get("auto_factors")),
            "Auto Model Summary": meth.get("auto_summary") or {},
        }),
        "rosters.json": export.write("rosters.json", {"modified": roster.get("updated"), "players": roster["players"]}),
    }
    print("Wrote " + ", ".join(f"{k} ({v / 1e6:.1f} MB)" for k, v in sizes.items())
          + f" - {api.CALLS} API calls" + (f" ({api.CACHED} reused from this morning)" if api.CACHED else "")
          + f", {time.time() - t0:.0f}s")
    set_output(ran="true")


class Tee:
    """Print to the screen and keep a copy for state/last_run.log (so the run can be checked later)."""
    def __init__(self, stream):
        self.stream, self.lines = stream, []

    def write(self, s):
        self.stream.write(s)
        self.lines.append(s)

    def flush(self):
        self.stream.flush()


def summary(meth):
    """Today's and tomorrow's pick counts per method, saved with the log."""
    picks = meth.get("method_picks") if meth else None
    if picks is None or not len(picks):
        return {}
    days = {config.today_et().isoformat(), (config.today_et() + __import__("datetime").timedelta(days=1)).isoformat()}
    p = picks[picks["Date"].isin(days)]
    out = {}
    for (d, m, t), g in p.groupby(["Date", "Method", "Type"]):
        out.setdefault(d, {}).setdefault(m, {})[t] = {"games": int(len(g)), "picks": int((g["Tier"] != "").sum()),
                                                    "top_conf": round(float(g["Confidence"].max()), 3)}
    season = {}
    for (m, t), g in picks.groupby(["Method", "Type"]):
        tiered = g[g["Tier"] != ""]
        w, l = int((tiered["Result"] == "W").sum()), int((tiered["Result"] == "L").sum())
        season.setdefault(m, {})[t] = {"record": f"{w}-{l}", "pct": round(w / (w + l), 3) if w + l else None,
                                       "units": round(float(tiered["Units"].sum()), 1),
                                       "picks_per_day": round(len(tiered) / max(1, g["Date"].nunique()), 1)}
    out["season"] = season
    return out


if __name__ == "__main__":
    tee = Tee(sys.stdout)
    sys.stdout = tee
    try:
        main(sys.argv[1:])
    except api.ApiError as e:
        print(f"Update failed: {e}")
        code = 1
    else:
        code = 0
    finally:
        sys.stdout = tee.stream
    if not ("--skip-if-done" in sys.argv and already_done_today()) or code:
        log = "".join(tee.lines)
        config.STATE.mkdir(exist_ok=True)
        (config.STATE / "last_run.log").write_text(f"{config.now_et():%Y-%m-%d %H:%M ET}\n{log}", encoding="utf-8")
        if LAST_METHODS:
            (config.STATE / "last_run_picks.json").write_text(json.dumps(summary(LAST_METHODS), indent=1))
    sys.exit(code)
