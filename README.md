# CBB Hype

College basketball ratings, schedules, betting lines and model picks. The site updates itself
every morning.

**How it works.** Every day at about 9:40 AM Eastern, a GitHub Action runs `update.py`. It:

1. pulls teams, ratings, every game and the betting lines from the
   [CollegeBasketballData.com](https://collegebasketballdata.com) API (about 19 calls),
2. pulls Torvik's game projections from barttorvik.com,
3. grades yesterday's picks, re-learns the model and makes today's picks,
4. writes the data the site reads (`site/data/*.json`) and publishes the site on GitHub Pages.

Nothing goes through Excel, and your computer doesn't need to be on.

```
update.py              runs the whole daily update
pipeline/
  records.py           API pull: teams, records, splits, schedule, lines
  picks.py             the pick engine (grades, learns, logs, picks)
  methods.py           the five pick methods (Model, Model + Trends, Trends, Torvik, Consensus)
  torvik.py            Torvik ratings + game projections (NAME_FIX maps Torvik names to ours)
  rosters.py           rosters, refreshed weekly
  config.py            settings (season, sportsbook order, ...)
site/index.html        the website
state/                 the model's memory, saved back to the repo after every run
  games_log.csv        every game the engine has logged: projection, line, result
  model_params.json    what it has learned
  rosters.json         rosters (name, number, position, class, height)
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
update (each run uses about 19 API calls).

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
