"""
CBB Hype - Torvik uploader for your Mac.

barttorvik.com refuses downloads from GitHub's servers, but not from your computer. This script
runs quietly on your Mac: once a day (the first time the Mac is on after 6 AM) it downloads
Torvik's game projections, shrinks them to the few fields the models use, and uploads them to
torvik/super_sked.json in the gdangles/CBB repo. That upload starts the daily update on GitHub,
so the site gets fresh Torvik numbers.

SETUP (once) - paste this whole file into a JupyterLab cell and run it. It will:
  1. ask for a GitHub token (see the README: Settings > Developer settings > Fine-grained tokens,
     access to the CBB repo only, Contents: Read and write),
  2. save itself and the token in ~/Library/Application Support/CBBHype/,
  3. upload today's Torvik file right away,
  4. tell your Mac to run it at login and every hour (it does nothing once today's upload is done),
  5. turn off the old PythonFun daily update (it would spend API calls the cloud now spends).

Later, in a JupyterLab cell:
    !python ~/Library/Application\\ Support/CBBHype/torvik_uploader.py status
    !python ~/Library/Application\\ Support/CBBHype/torvik_uploader.py --force      upload again now
    !python ~/Library/Application\\ Support/CBBHype/torvik_uploader.py uninstall
"""
import base64
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

REPO = "gdangles/CBB"
PATH_IN_REPO = "torvik/super_sked.json"
SEASON = None                      # None = automatic (2026-27 season -> 2027)
EARLIEST_HOUR = 6                  # don't upload before 6 AM Eastern (Torvik refreshes overnight)
REMOVE_OLD_DAILY_UPDATE = True     # the old Excel daily update is replaced by the GitHub one

HOME = Path.home() / "Library" / "Application Support" / "CBBHype"
SELF = HOME / "torvik_uploader.py"
TOKEN = HOME / "github_token"
STATE = HOME / "state.json"
LOG = HOME / "uploader.log"
LABEL = "com.cbbhype.torvik-uploader"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
OLD_PLIST = Path.home() / "Library" / "LaunchAgents" / "com.cbb.daily-update.plist"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/131.0 Safari/537.36", "Referer": "https://barttorvik.com/"}
# positions in Torvik's super schedule rows
FIELDS = {"date": 1, "prediction": 4, "team1": 8, "t1wp": 12, "t1propt": 13, "team2": 14, "t2propt": 19}

try:
    __file__
    IN_NOTEBOOK = False
except NameError:
    IN_NOTEBOOK = True


def now_et():
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))


def season():
    t = now_et()
    return SEASON or (t.year + 1 if t.month >= 10 else t.year)


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line)
    try:
        HOME.mkdir(parents=True, exist_ok=True)
        old = LOG.read_text().splitlines()[-400:] if LOG.exists() else []
        LOG.write_text("\n".join(old + [line]) + "\n")
    except OSError:
        pass


def load_state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


# ----------------------------------------------------------------------
# Download + shrink
# ----------------------------------------------------------------------
def download(yr):
    import requests
    r = requests.get(f"https://barttorvik.com/{yr}_super_sked.json", headers=HEADERS, timeout=90)
    if not r.ok or r.text.lstrip()[:1] != "[":
        raise RuntimeError(f"Torvik didn't return the schedule (status {r.status_code})")
    games = json.loads(r.text)
    rows = []
    for g in games:
        if len(g) <= max(FIELDS.values()):
            continue
        rows.append([g[i] if not isinstance(g[i], list) else None for i in FIELDS.values()])
    if len(rows) < 100:
        raise RuntimeError(f"Torvik's schedule only had {len(rows)} usable games - layout changed?")
    return {"fetched": now_et().isoformat(timespec="seconds"), "season": yr, "cols": list(FIELDS), "rows": rows}


# ----------------------------------------------------------------------
# Upload (GitHub contents API - one commit, which starts the daily update)
# ----------------------------------------------------------------------
def upload(payload):
    import requests
    token = TOKEN.read_text().strip()
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    url = f"https://api.github.com/repos/{REPO}/contents/{PATH_IN_REPO}"
    cur = requests.get(url, headers=h, timeout=60)
    if cur.status_code == 401:
        raise RuntimeError("GitHub says the token is invalid or expired - make a new one and run setup again.")
    sha = cur.json().get("sha") if cur.status_code == 200 else None
    body = {"message": f"Torvik projections {payload['fetched'][:10]} (from the Mac uploader)",
            "content": base64.b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode(),
            "committer": {"name": "CBB Hype Mac uploader", "email": "noreply@github.com"}}
    if sha:
        body["sha"] = sha
    r = requests.put(url, headers=h, json=body, timeout=120)
    if r.status_code == 403:
        raise RuntimeError("GitHub refused the upload (403) - the token needs Contents: Read and write on the CBB repo.")
    if r.status_code == 409:                       # someone else committed in between; try once more
        time.sleep(5)
        return upload(payload)
    r.raise_for_status()


# ----------------------------------------------------------------------
# The hourly check
# ----------------------------------------------------------------------
def run(force=False):
    t = now_et()
    st = load_state()
    today = t.date().isoformat()
    if not force:
        if st.get("uploaded") == today:
            return 0
        if t.hour < EARLIEST_HOUR:
            return 0
    try:
        payload = download(season())
        upload(payload)
    except Exception as e:
        log(f"Failed: {e}  (will try again within the hour)")
        return 1
    st.update(uploaded=today, at=t.isoformat(timespec="seconds"), games=len(payload["rows"]))
    STATE.write_text(json.dumps(st, indent=2))
    log(f"Uploaded {len(payload['rows'])} Torvik games to {REPO}. The site update starts on GitHub now.")
    return 0


def status():
    st = load_state()
    print(f"Last upload: {st.get('at', 'never')}  ({st.get('games', 0)} games)")
    print(f"Scheduled: {'yes' if PLIST.exists() else 'no'}   Log: {LOG}")


# ----------------------------------------------------------------------
# Install
# ----------------------------------------------------------------------
def install():
    HOME.mkdir(parents=True, exist_ok=True)
    if IN_NOTEBOOK:
        source = get_ipython().user_ns["_ih"][-1]          # noqa: F821 - this cell's own code
        if "def install" not in source:
            raise SystemExit("Couldn't save a copy of this code - make sure the whole file is in one cell.")
        SELF.write_text(source)
    if not TOKEN.exists() or not TOKEN.read_text().strip():
        from getpass import getpass
        tok = getpass("Paste your GitHub token (it won't show) and press Enter: ").strip()
        if not tok:
            raise SystemExit("No token entered.")
        TOKEN.write_text(tok)
        os.chmod(TOKEN, 0o600)
    print("Uploading today's Torvik file ...")
    if run(force=True) != 0:
        raise SystemExit("The first upload failed - see the message above. Nothing was scheduled.")

    p = lambda x: escape(str(x))
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key><array><string>{p(sys.executable)}</string><string>{p(SELF)}</string></array>
  <key>RunAtLoad</key><true/>
  <key>StartInterval</key><integer>3600</integer>
  <key>StandardOutPath</key><string>{p(HOME / 'launchd.log')}</string>
  <key>StandardErrorPath</key><string>{p(HOME / 'launchd.log')}</string>
</dict></plist>
""")
    domain = f"gui/{os.getuid()}"
    subprocess.run(["launchctl", "bootout", domain, str(PLIST)], capture_output=True)
    r = subprocess.run(["launchctl", "bootstrap", domain, str(PLIST)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"launchctl said: {r.stderr.strip()}")
    print("Scheduled: runs at login and hourly; uploads once a day after 6 AM.")

    if REMOVE_OLD_DAILY_UPDATE and OLD_PLIST.exists():
        subprocess.run(["launchctl", "bootout", domain, str(OLD_PLIST)], capture_output=True)
        OLD_PLIST.unlink(missing_ok=True)
        print("Turned off the old PythonFun daily update (your notebooks and files are untouched).")
    status()


def uninstall():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(PLIST)], capture_output=True)
    PLIST.unlink(missing_ok=True)
    print("Removed the schedule. (The token is still saved in", TOKEN, "- delete it if you like.)")


if IN_NOTEBOOK:
    install()
elif __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "status":
        status()
    elif arg == "uninstall":
        uninstall()
    else:
        sys.exit(run(force=(arg == "--force")))
