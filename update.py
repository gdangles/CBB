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

from pipeline import api, config, export, methods, picks, records, rosters, torvik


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

    engine = picks.run(teams, schedule)
    try:
        meth = methods.run(teams, schedule, engine["log"], tr_games)
    except Exception as e:                      # the main picks still go out if this breaks
        print(f"Methods engine failed: {e!r}")
        meth = {}

    roster = rosters.load_or_refresh(season, teams)

    now = config.now_et()
    meta = {
        "updated": now.isoformat(timespec="seconds"), "date": now.date().isoformat(), "season": season,
        "rating_desc": built["rating_desc"], "api_calls": api.CALLS,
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
            },
        }),
        "methods.json": export.write("methods.json", {
            "Method Picks": export.table(meth.get("method_picks")),
            "Method Factors": export.table(meth.get("method_factors")),
            "Method Weights": export.table(meth.get("method_weights")),
        }),
        "rosters.json": export.write("rosters.json", {"modified": roster.get("updated"), "players": roster["players"]}),
    }
    print("Wrote " + ", ".join(f"{k} ({v / 1e6:.1f} MB)" for k, v in sizes.items())
          + f" - {api.CALLS} API calls, {time.time() - t0:.0f}s")
    set_output(ran="true")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except api.ApiError as e:
        sys.exit(f"Update failed: {e}")
