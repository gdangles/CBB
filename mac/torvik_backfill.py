"""
CBB Hype - one-time upload of your old Torvik snapshots (run once, after torvik_uploader.py is set up).

Your old torvik_pull notebook saved a dated copy of Torvik's schedule file every time it ran, in
PythonFun/torvik_snapshots/ (e.g. 20261121_2027_super_sked.json). Each one is what Torvik projected
BEFORE those games were played, which is exactly the honest history the Torvik method needs.

Paste this whole file into a JupyterLab cell and run it. It finds the snapshots, keeps the few
fields the models use (only games that hadn't started yet when each file was saved), and uploads
them in one go to torvik/history.json in the repo. The site rebuilds with them a few minutes later.
It reuses the GitHub token saved by the uploader setup.
"""
import base64
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

REPO = "gdangles/CBB"
PATH_IN_REPO = "torvik/history.json"
SEASON = 2027
TOKEN = Path.home() / "Library" / "Application Support" / "CBBHype" / "github_token"
FIELDS = {"date": 1, "prediction": 4, "team1": 8, "t1wp": 12, "t1propt": 13, "team2": 14, "t2propt": 19}
ET = ZoneInfo("America/New_York")


def find_folder():
    home = Path.home()
    for cand in (home / "Desktop" / "PythonFun" / "torvik_snapshots", home / "PythonFun" / "torvik_snapshots",
                 Path.cwd() / "torvik_snapshots", home / "Documents" / "PythonFun" / "torvik_snapshots"):
        if cand.is_dir():
            return cand
    for cand in home.glob("*/*/torvik_snapshots"):
        return cand
    raise SystemExit("Couldn't find a torvik_snapshots folder. Set FOLDER = Path('...') to its location and run again.")


def snapshot(path):
    when = datetime.fromtimestamp(path.stat().st_mtime, ET)        # when the file was saved
    named = datetime.strptime(path.name[:8], "%Y%m%d").replace(hour=4, tzinfo=ET)
    if when.date() != named.date():                                 # file was copied/touched later: trust the name
        when = named
    games = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    rows = []
    for g in games:
        if len(g) <= max(FIELDS.values()):
            continue
        try:
            gd = datetime.strptime(str(g[1]), "%m/%d/%y").date()
        except ValueError:
            continue
        if gd < when.date():                                         # already played - not a pre-game number
            continue
        rows.append([g[i] if not isinstance(g[i], list) else None for i in FIELDS.values()])
    return {"fetched": when.isoformat(timespec="seconds"), "file": path.name, "cols": list(FIELDS), "rows": rows}


FOLDER = None
folder = FOLDER or find_folder()
files = sorted(p for p in folder.glob("*_super_sked.json") if re.match(r"\d{8}_%d_" % SEASON, p.name))
if not files:
    raise SystemExit(f"No {SEASON} super_sked snapshots in {folder}.")
snaps = [snapshot(p) for p in files]
for s in snaps:
    print(f"  {s['file']}: saved {s['fetched'][:16].replace('T', ' ')}, {len(s['rows'])} upcoming games")
payload = {"season": SEASON, "uploaded": datetime.now(ET).isoformat(timespec="seconds"), "snapshots": snaps}
blob = json.dumps(payload, separators=(",", ":")).encode()
print(f"Uploading {len(snaps)} snapshots ({len(blob) / 1e6:.1f} MB) ...")

h = {"Authorization": f"Bearer {TOKEN.read_text().strip()}", "Accept": "application/vnd.github+json"}
url = f"https://api.github.com/repos/{REPO}/contents/{PATH_IN_REPO}"
cur = requests.get(url, headers=h, timeout=60)
body = {"message": f"Torvik snapshot history ({len(snaps)} files, from the Mac)",
        "content": base64.b64encode(blob).decode(),
        "committer": {"name": "CBB Hype Mac uploader", "email": "noreply@github.com"}}
if cur.status_code == 200:
    body["sha"] = cur.json()["sha"]
r = requests.put(url, headers=h, json=body, timeout=300)
if r.status_code >= 300:
    raise SystemExit(f"Upload failed ({r.status_code}): {r.text[:300]}")
print("Done. The site rebuilds with this history in a few minutes.")
