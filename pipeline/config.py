"""Settings and file locations for the CBB Hype pipeline."""
import os
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "state"                 # committed: the model's memory
SITE = ROOT / "site"
DATA = SITE / "data"                   # generated each run, not committed

LOG_FILE = STATE / "games_log.csv"
PARAMS_FILE = STATE / "model_params.json"
TREND_SETTINGS = STATE / "trend_settings.json"
ROSTERS_FILE = STATE / "rosters.json"
TORVIK_GAMES = STATE / "torvik_games.csv"     # Torvik's projection for each game, saved before tip-off

# CollegeBasketballData.com. The key comes from the CBBD_API_KEY environment variable
# (a GitHub Actions secret when it runs in the cloud). Never put the key in this file.
API_KEY = os.getenv("CBBD_API_KEY", "").strip()
BASE_URL = "https://api.collegebasketballdata.com"

# Season = the year the season ENDS (2026-27 -> 2027). None = pick automatically.
SEASON = None

# Rating used to judge best win / worst loss: "srs", "adj_net", or "auto"
QUALITY_RATING = "auto"

# When several sportsbooks have a line, use the first one found in this order.
PREFERRED_PROVIDERS = ["DraftKings", "ESPN BET", "consensus", "Bovada"]

# Line used for Spread Difference / O/U Difference: "open" or "close".
ANALYSIS_LINE = "open"

PLAYER_HISTORY_FILE = STATE / "player_history.json"   # each player's first D-I season (for classes)


def today_et():
    forced = os.environ.get("CBB_TODAY")          # for testing
    if forced:
        return date.fromisoformat(forced)
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York")).date()


def now_et():
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))


def current_season():
    """Seasons are labeled by ending year; Oct-Dec belongs to next year's season."""
    t = today_et()
    return t.year + 1 if t.month >= 10 else t.year
