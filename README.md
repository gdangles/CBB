# CBB Hype

College basketball ratings, schedules, betting lines and model picks. The site updates itself
every morning.

**How it works.** Every morning a GitHub Action runs `update.py`. It:

1. pulls teams, ratings, every game, the betting lines, rosters and every player's box score from the
   [CollegeBasketballData.com](https://collegebasketballdata.com) API (about 22 calls; the first run
   after adding players also downloads past rosters and last season's player box scores once, ~40 calls),
2. reads Torvik's game projections, which a small script on the Mac uploads (see below),
3. grades yesterday's picks, re-learns the model and makes today's picks,
4. writes the data the site reads (`site/data/*.json`) and publishes the site on GitHub Pages.

Nothing goes through Excel. The update starts as soon as the Mac uploads the day's Torvik file
(first time the Mac is on after 6 AM), or at about 11:40 AM Eastern if the Mac is off that day,
in which case the site updates without fresh Torvik numbers.

```
update.py              runs the whole daily update
pipeline/
  records.py           API pull: teams, records, splits, schedule, lines
  picks.py             the pick engine (grades, learns, logs, picks)
  methods.py           the five pick methods (Model, Model + Trends, Trends, Torvik, Consensus)
  situations.py        what each team does in certain spots (as an underdog, after a loss, ...), learned team by team
  travel.py            road-trip miles, from team_locations.csv (add a row there for a new D-I school)
  torvik.py            Torvik ratings + game projections (NAME_FIX maps Torvik names to ours)
  rosters.py           rosters + each player's season stats, refreshed daily
  players.py           player box scores, each player's first D-I season (so transfers keep their class),
                       and the Auto Model's player inputs (missing players, experience, size, depth, form)
  config.py            settings (season, sportsbook order, ...)
site/index.html        the website
mac/torvik_uploader.py runs on the Mac: downloads Torvik's projections and uploads them
torvik/super_sked.json the latest upload (written by the Mac, read by update.py)
state/                 the model's memory, saved back to the repo after every run
  games_log.csv        every game the engine has logged: projection, line, result
  model_params.json    what it has learned
  rosters.json         rosters (name, number, position, class, height)
  player_history.json  each player's first season on any D-I roster, and height
  ml/players_*.csv.gz  every player's line from every game
.github/workflows/daily.yml   the schedule
```

## One-time setup

1. **API key:** in the repo, go to **Settings → Secrets and variables → Actions → New repository
   secret**. Name it `CBBD_API_KEY` and paste your CollegeBasketballData key as the value.
2. **Pages:** go to **Settings → Pages**, and under **Build and deployment → Source** pick
   **GitHub Actions**. (Pages is free for public repos. A private repo needs a paid plan.)
3. **First run:** go to **Actions → Daily update → Run workflow**. When it finishes, the site is at
   `https://<your-username>.github.io/<repo-name>/`.

After that it runs every morning by itself. Use **Run workflow** any time you want a fresh
update (each run uses about 22 API calls).

## Torvik uploader (on the Mac)

barttorvik.com refuses downloads from GitHub's servers (status 403), so the Mac does that part.

1. **Make a token** so the Mac can upload: on GitHub, click your picture → **Settings** →
   **Developer settings** → **Personal access tokens** → **Fine-grained tokens** →
   **Generate new token**. Name it "CBB Hype Mac", set an expiration (up to a year),
   choose **Only select repositories → CBB**, and under **Repository permissions** set
   **Contents** to **Read and write**. Generate it and copy it (it starts with `github_pat_`).
2. **Run the setup:** open `mac/torvik_uploader.py`, copy the whole file into a JupyterLab cell
   and run it. Paste the token when it asks. It uploads today's file, schedules itself
   (at login and hourly, uploading once a day after 6 AM), and turns off the old PythonFun daily update.

Check on it any time with `!python ~/Library/Application\ Support/CBBHype/torvik_uploader.py status`.
When the token expires, make a new one, delete `~/Library/Application Support/CBBHype/github_token`,
and run the setup cell again.

## Running it on your own computer (optional)

```bash
pip install -r requirements.txt
export CBBD_API_KEY="your key"          # Windows: set CBBD_API_KEY=your key
python update.py
python -m http.server -d site 8000      # then open http://localhost:8000
```

The page has to be opened through a web server, as above. Double-clicking `index.html` won't work,
because browsers block a file from loading its data files.

If you run it locally, the copy in GitHub won't know about that run. Push the changed `state/` files,
or the next GitHub run will redo that day's work.

## Tweaks

- **Manual trend weights:** set them on the Picks tab, click **Export trend_settings.json**, and add
  that file to `state/`. Both engines will use it from the next run.
- **Pick rules** (confidence bars, picks per day, look-ahead days) are at the top of `pipeline/picks.py`.
- **Run time:** change the `cron` line in `.github/workflows/daily.yml`. It's in UTC, so
  `41 14 * * *` = 9:41 AM Eastern in winter.

## Accounts (sign in)

The site has optional username + password accounts so each person's Settings follow them to any device. Logins and settings live in a free Supabase project:

1. Create a project at supabase.com.
2. SQL Editor → paste `supabase/setup.sql` → Run.
3. Authentication → Sign In / Providers → Email: turn **off** "Confirm email" (usernames have no real email behind them).
4. Project Settings → API: copy the Project URL and the publishable (anon) key into `CBB_AUTH` near the bottom of `site/index.html`. Both are safe to be public; the table rules only let people read and write their own row. Never put the secret/service_role key in the site.

Usernames are unique and not case-sensitive. There's no password reset by email; to reset someone, delete their user under Authentication → Users and they can sign up again.
