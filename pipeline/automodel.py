"""
Auto Model: a machine-learning picker that teaches itself from every box score.

Every run it:
  1. TEAM PROFILES  For every stat in the box scores (shooting, turnovers, rebounding, pace,
                    free throws, assists, blocks, points in the paint, ...) it keeps a running,
                    opponent-adjusted number for what each team DOES and what it ALLOWS. Recent
                    games count more. A new season starts from last season's numbers, pulled
                    partway back to average. A game is always scored from profiles built only
                    from games played BEFORE it. New stats in the data are picked up on their own.
  2. MATCHUPS       For each game: one team's offense against the other's defense, stat by stat,
                    plus pace, rest, home court, underdog size and line movement.
                    REST: the gap in days off between the teams, back-to-backs, and each team's
                    own learned sensitivity to rest (how it has done with more or less rest than
                    its opponent, shrunk toward "none" until its games back it up).
                    PACE MATCHUP: projected tempo from which team usually controls it, each
                    team's learned split against fast vs slow opponents, and how the main edges
                    grow or shrink with tempo.
                    TEAMS: how each team has done in the spot it's in today (as an underdog, on
                    the road, after a loss, against fast teams, ...), learned team by team. See
                    situations.py.
                    PLAYERS: who sat out the team's last game (rotation players, weighted by their
                    minutes and production), experience, size, depth and the top players' recent
                    form. See players.py.
                    Each morning it tries Base and each of these added on, on past weeks, and
                    keeps the best; a bigger set must win by a margin to be used.
  3. LEARN          A ridge regression re-learns, from every finished game (last season too), how
                    far results land from the line given those matchups. It also picks its own
                    amount of caution (the ridge strength) by testing several on past weeks.
  4. CALIBRATE      Raw predictions become win chances by checking how its earlier out-of-sample
                    predictions actually did. If it stops finding an edge, its chances shrink
                    toward 50% by themselves and it makes fewer picks.
  5. EXPLAIN        Each pick lists the stat groups that pushed it hardest.
  6. LOG            Each game's number is saved in state/ml/auto_log.csv and frozen once its day
                    has passed, so the record can't be rewritten later.

Graded at the same line as every other method on the site.
"""
import re
from datetime import timedelta

import numpy as np
import pandas as pd

from . import config, ml_data, players, situations

HALF_LIFE_GAMES = 8       # a game this many games back counts half as much as the latest one
PRIOR_GAMES = 3           # last season's profile counts like this many games at the start of a season
CARRYOVER = 0.6           # share of last season's above/below-average carried into the new season
MIN_TEAM_GAMES = 2        # each team needs this many games this season before a game is used to learn
ALPHAS = [0.003, 0.01, 0.03, 0.1, 0.3]   # caution levels it tries; it keeps the best on past weeks
FIRST_TEST = "12-15"      # walk-forward testing of last season starts here (mm-dd)
LEAN, STRONG = 0.525, 0.55
# Team traits (pace and rest habits). Each is learned game by game from how a team did against
# what its profiles expected, and pulled hard toward "no trait" until enough games back it up.
TRAIT_HALF_LIFE = 30      # games; traits change slowly, so older games still count a lot
TRAIT_CARRYOVER = 0.5     # share of last season's trait evidence carried into the new season
PACE_SPLIT_PRIOR = 20     # games' worth of "no pace split" evidence
REST_SPLIT_PRIOR = 30     # games' worth of "no rest sensitivity" evidence
TEMPO_PRIOR = 10          # games' worth of "each team controls half the tempo"
REST_CAP = 4              # rest gaps beyond this many days count as this many
FEATURE_SETS = ("rest", "pace")   # extra feature groups features() builds by default
# Each morning it tries these and keeps the one that did best on past weeks. A bigger set has to
# beat the smaller one by MIN_GAIN (correlation) to be used, so noise alone can't switch one on.
CANDIDATE_SETS = [("Base", ()), ("Rest", ("rest",)), ("Rest + Pace", ("rest", "pace")),
                  ("Rest + Teams", ("rest", "teams")),
                  # PLAYERS: who's missing, experience, size, depth and player form (players.py)
                  ("Rest + Players", ("rest", "players")), ("Rest + Teams + Players", ("rest", "teams", "players"))]
MIN_GAIN = 0.002
MIN_SCORE = 0.02          # and it has to show a real edge at all (totals don't yet, so they stay on Base)
PAYOUT = 100 / 110
AUTO_LOG = ml_data.ML_DIR / "auto_log.csv"
SKIP = ("seed", "byPeriod", "gameMinutes", "technical", "flagrant", "teamTotal")
PER_POSS = ("made", "attempted", "total", "offensive", "defensive", "assists", "steals", "blocks",
            "fastBreak", "inPaint", "offTurnovers")


# ----------------------------------------------------------------------
# Games
# ----------------------------------------------------------------------
def season_games(box, lines, season):
    """Last season's games (home side's view) from its box scores + saved lines."""
    h = box[box["home"] == 1].drop(columns=["home"])
    a = box[box["home"] == 0][["game_id", "team"]].rename(columns={"team": "away"})
    g = h.merge(a, on="game_id").rename(columns={"team": "home"})
    out = pd.DataFrame({
        "game_id": g["game_id"].astype(str), "season": season, "date": pd.to_datetime(g["date"]).dt.date,
        "time": np.nan, "home": g["home"], "away": g["away"], "neutral": g["neutral"].astype(bool),
        "hp": pd.to_numeric(g["t_points_total"], errors="coerce"), "ap": pd.to_numeric(g["o_points_total"], errors="coerce"),
    })
    if len(lines):
        L = lines.copy()
        L["game_id"] = L["game_id"].astype(str)
        out = out.merge(L[["game_id", "home_spread", "home_spread_open", "total", "total_open"]], on="game_id", how="left")
    else:
        for c in ["home_spread", "home_spread_open", "total", "total_open"]:
            out[c] = np.nan
    out["final"] = out["hp"].notna() & out["ap"].notna() & ((out["hp"] + out["ap"]) > 0)
    return out


def current_games(G_methods, season):
    """This season's games (finished and upcoming) from the methods engine's game table."""
    g = G_methods
    return pd.DataFrame({
        "game_id": g["id"].astype(str), "season": season, "date": g["date"], "time": g["time"],
        "home": g["home"], "away": g["away"], "neutral": g["neutral"].astype(bool),
        "hp": g["hp"], "ap": g["ap"], "final": g["final"].astype(bool),
        "home_spread": g["close"], "home_spread_open": g["open"], "total": g["tclose"], "total_open": g["topen"],
    })


# ----------------------------------------------------------------------
# Team profiles (no peeking)
# ----------------------------------------------------------------------
def stat_columns(box):
    return sorted(c for c in box.columns if c.startswith("t_") and not any(s in c for s in SKIP)
                  and pd.api.types.is_numeric_dtype(box[c]) and ("o_" + c[2:]) in box.columns)


def per_game(box, cols):
    poss_t = pd.to_numeric(box.get("t_possessions"), errors="coerce")
    poss_o = pd.to_numeric(box.get("o_possessions"), errors="coerce")
    off, de = {}, {}
    for c in cols:
        name = c[2:]
        t = pd.to_numeric(box[c], errors="coerce")
        o = pd.to_numeric(box["o_" + name], errors="coerce")
        if name.split("_")[-1] in PER_POSS:
            t, o = t / poss_t * 100, o / poss_o * 100
        off[name], de[name] = t, o
    off, de = pd.DataFrame(off), pd.DataFrame(de)
    if "pace" in box:
        off["pace"] = de["pace"] = pd.to_numeric(box["pace"], errors="coerce")
    return off, de


def profiles(boxes, G):
    """Both teams' pre-game, opponent-adjusted offense/defense profiles for every game in G."""
    box = pd.concat([b.assign(season=s) for s, b in boxes.items() if b is not None and len(b)], ignore_index=True)
    off, de = per_game(box, stat_columns(box))
    names = list(off.columns)
    OFF, DEF = off.to_numpy(float), de.to_numpy(float)
    S = len(names)
    decay = 0.5 ** (1 / HALF_LIFE_GAMES)
    box["date"] = pd.to_datetime(box["date"]).dt.date
    box_by_date = {d: idx.to_numpy() for d, idx in box.groupby("date").groups.items()}
    g_by_date = {d: idx.to_numpy() for d, idx in G.groupby("date").groups.items()}
    season_of = dict(zip(box["date"], box["season"]))
    season_of.update(dict(zip(G["date"], G["season"])))
    bteam, bopp = box["team"].to_numpy(), box["opp"].to_numpy()
    box_home = pd.to_numeric(box["home"], errors="coerce").fillna(0).astype(int).to_numpy()
    box_neutral = pd.to_numeric(box["neutral"], errors="coerce").fillna(0).astype(bool).to_numpy()

    teams = {}
    def st(name):
        if name not in teams:
            teams[name] = {"w": 0.0, "off": np.zeros(S), "def": np.zeros(S), "n": 0, "last": None, "po": None, "pd": None,
                           # running sums for the trait fits: pace split, rest split, tempo control
                           "ps_xy": 0.0, "ps_xx": 0.0, "rs_xy": 0.0, "rs_xx": 0.0, "tc_xy": 0.0, "tc_xx": 0.0}
        return teams[name]

    lg_sum, lg_n = np.zeros(S), np.zeros(S)
    lg_prev = None
    def league():
        with np.errstate(invalid="ignore", divide="ignore"):
            cur = np.nan_to_num(lg_sum / lg_n)
        if lg_prev is None:
            return cur
        w = np.minimum(lg_n / 2000.0, 1.0)
        return w * cur + (1 - w) * lg_prev

    def prof(t, lg):
        po = t["po"] if t["po"] is not None else lg
        pd_ = t["pd"] if t["pd"] is not None else lg
        return (t["off"] + PRIOR_GAMES * po) / (t["w"] + PRIOR_GAMES), (t["def"] + PRIOR_GAMES * pd_) / (t["w"] + PRIOR_GAMES)

    n = len(G)
    HO, HD, AO, AD, LG = (np.full((n, S), np.nan) for _ in range(5))
    NH, NA, RH, RA = (np.full(n, np.nan) for _ in range(4))
    TR = {k: np.full((n, 2), np.nan) for k in ("ps", "rs", "tc")}
    ri = names.index("rating") if "rating" in names else None
    pi = names.index("pace") if "pace" in names else None
    tdecay = 0.5 ** (1 / TRAIT_HALF_LIFE)
    site_sum, site_n = {1: 0.0, 0: 0.0}, {1: 0.0, 0: 0.0}       # league home/away edge in the residuals

    def trait(t):
        """A team's pace split, rest split and tempo control, as of now (shrunk)."""
        x2p = 9.0      # typical squared opponent-pace gap; sets the prior's size in the same units
        x2r = 3.0      # typical squared rest gap
        x2t = 16.0     # typical squared pace gap between two teams
        ps = t["ps_xy"] / (t["ps_xx"] + PACE_SPLIT_PRIOR * x2p)
        rs = t["rs_xy"] / (t["rs_xx"] + REST_SPLIT_PRIOR * x2r)
        tc = (t["tc_xy"] + TEMPO_PRIOR * x2t * 0.5) / (t["tc_xx"] + TEMPO_PRIOR * x2t)
        return ps, rs, float(np.clip(tc, 0.1, 0.9))
    season_now = None
    homes, aways = G["home"].to_numpy(), G["away"].to_numpy()
    for day in sorted(set(box_by_date) | set(g_by_date)):
        s = season_of[day]
        if season_now is not None and s != season_now:          # new season: carry profiles over
            lg_prev = league()
            for t in teams.values():
                o, d = prof(t, lg_prev)
                t["po"], t["pd"] = lg_prev + CARRYOVER * (o - lg_prev), lg_prev + CARRYOVER * (d - lg_prev)
                t["w"], t["off"], t["def"], t["n"] = 0.0, np.zeros(S), np.zeros(S), 0
                for k in ("ps_xy", "ps_xx", "rs_xy", "rs_xx", "tc_xy", "tc_xx"):
                    t[k] *= TRAIT_CARRYOVER
            lg_sum[:], lg_n[:] = 0, 0
        season_now = s
        lg = league()
        for k in g_by_date.get(day, ()):                         # 1) score the day's games, pre-game
            th, ta = st(homes[k]), st(aways[k])
            HO[k], HD[k] = prof(th, lg)
            AO[k], AD[k] = prof(ta, lg)
            LG[k], NH[k], NA[k] = lg, th["n"], ta["n"]
            RH[k] = (day - th["last"]).days if th["last"] else np.nan
            RA[k] = (day - ta["last"]).days if ta["last"] else np.nan
            for c, tt in enumerate((th, ta)):
                ps, rs, tc = trait(tt)
                TR["ps"][k, c], TR["rs"][k, c], TR["tc"][k, c] = ps, rs, tc
        rows = box_by_date.get(day, ())
        snap = {i: (prof(st(bteam[i]), lg), prof(st(bopp[i]), lg)) for i in rows}
        rest_now = {}
        for i in rows:
            lt, lo = st(bteam[i])["last"], st(bopp[i])["last"]
            rest_now[i] = ((day - lt).days if lt else np.nan, (day - lo).days if lo else np.nan)
        for i in rows:                                           # 2) then learn from the day's games
            if not np.isfinite(OFF[i]).any():
                continue
            t = st(bteam[i])
            (o, d), (oo, od) = snap[i]
            adj_off, adj_def = OFF[i] - (od - lg), DEF[i] - (oo - lg)
            t["off"] = t["off"] * decay + np.where(np.isfinite(adj_off), adj_off, o)
            t["def"] = t["def"] * decay + np.where(np.isfinite(adj_def), adj_def, d)
            t["w"] = t["w"] * decay + 1
            # traits: how this game went against what the profiles expected
            if ri is not None and np.isfinite(OFF[i, ri]) and np.isfinite(DEF[i, ri]):
                exp_net = (o[ri] + od[ri] - lg[ri]) - (oo[ri] + d[ri] - lg[ri])
                site = -1 if box_neutral[i] else int(box_home[i])
                resid = (OFF[i, ri] - DEF[i, ri]) - exp_net
                if site in site_sum:
                    edge = site_sum[site] / site_n[site] if site_n[site] else 0.0
                    site_sum[site] += resid
                    site_n[site] += 1
                    resid -= edge
                for k in ("ps_xy", "ps_xx", "rs_xy", "rs_xx", "tc_xy", "tc_xx"):
                    t[k] *= tdecay
                if pi is not None:
                    xp = oo[pi] - lg[pi]                                  # opponent's usual pace vs average
                    t["ps_xy"] += xp * resid
                    t["ps_xx"] += xp * xp
                    if np.isfinite(OFF[i, pi]):
                        xt = o[pi] - oo[pi]                               # pace gap between the two teams
                        t["tc_xy"] += xt * (OFF[i, pi] - oo[pi])
                        t["tc_xx"] += xt * xt
                rt, ro = rest_now[i]
                if np.isfinite(rt) and np.isfinite(ro):
                    xr = float(np.clip(rt, 0, 10) - np.clip(ro, 0, 10))
                    xr = float(np.clip(xr, -REST_CAP, REST_CAP))
                    t["rs_xy"] += xr * resid
                    t["rs_xx"] += xr * xr
            t["n"] += 1
            t["last"] = day
            good = np.isfinite(OFF[i])
            lg_sum[good] += OFF[i][good]
            lg_n[good] += 1
    return {"names": names, "HO": HO, "HD": HD, "AO": AO, "AD": AD, "LG": LG, "NH": NH, "NA": NA, "RH": RH, "RA": RA, "TR": TR}


# ----------------------------------------------------------------------
# Matchup features
# ----------------------------------------------------------------------
def features(G, P, sets=None):
    sets = FEATURE_SETS if sets is None else sets
    names = P["names"]
    eh = P["HO"] + P["AD"] - P["LG"]          # what the home team should do in this game
    ea = P["AO"] + P["HD"] - P["LG"]          # what the away team should do
    X = {}
    for j, s in enumerate(names):
        X[f"diff_{s}"] = eh[:, j] - ea[:, j]
        X[f"sum_{s}"] = eh[:, j] + ea[:, j]
    ji = {s: j for j, s in enumerate(names)}
    pace = eh[:, ji["pace"]] if "pace" in ji else np.full(len(G), 68.0)
    line, total = G["home_spread"].to_numpy(float), G["total"].to_numpy(float)
    if "rating" in ji:
        X["proj_margin"] = (eh[:, ji["rating"]] - ea[:, ji["rating"]]) * pace / 100
        X["proj_total"] = (eh[:, ji["rating"]] + ea[:, ji["rating"]]) * pace / 100
        X["proj_vs_line"] = X["proj_margin"] + line
        X["proj_vs_total"] = X["proj_total"] - total
    X["neutral"] = G["neutral"].astype(float).to_numpy()
    X["games_home"], X["games_away"] = P["NH"], P["NA"]
    X["line"], X["total_line"] = line, total
    X["line_move"] = np.nan_to_num(line - G["home_spread_open"].to_numpy(float))
    X["total_move"] = np.nan_to_num(total - G["total_open"].to_numpy(float))
    L = pd.Series(line)
    for nm, (lo, hi) in {"dog_small": (0.5, 3.5), "dog_mid": (4, 9.5), "dog_big": (10, 99)}.items():
        X[nm] = np.where(L.between(lo, hi), 1.0, np.where((-L).between(lo, hi), -1.0, 0.0))
    d = pd.to_datetime(G["date"])
    X["season_day"] = (d - d.groupby(G["season"]).transform("min")).dt.days.to_numpy(float)
    TR = P.get("TR")
    if TR is not None and "rest" in sets:
        X.update(rest_features(P, TR, pace))
    if TR is not None and "pace" in sets and "pace" in ji:
        X.update(pace_features(P, TR, ji, eh, ea, total))
    if "players" in sets and P.get("PLY") is not None:
        X.update(P["PLY"]["X"])
    return pd.DataFrame(X, index=G.index)


def rest_features(P, TR, pace):
    """Rest: the gap in days off, back-to-backs, and each team's own learned sensitivity to rest.
    Named rst_* (shown as "Rest"). Kept to three inputs on purpose: with 17 overlapping ones the
    model talked itself into favoring the less-rested team, which results don't back up."""
    rh, ra = np.clip(P["RH"], 0, 10), np.clip(P["RA"], 0, 10)
    gap = np.clip(rh - ra, -REST_CAP, REST_CAP)
    b2b = (rh <= 1).astype(float) - (ra <= 1).astype(float)
    return {
        "rst_gap": gap,
        "rst_b2b_diff": np.where(np.isfinite(rh) & np.isfinite(ra), b2b, 0.0),
        # each team's own learned rest sensitivity, applied to this game's gap, in points
        "rst_trait": (TR["rs"][:, 0] * gap - TR["rs"][:, 1] * gap) * pace / 100,
    }


def pace_features(P, TR, ji, eh, ea, total):
    """Pace matchups: projected tempo from who usually controls it, each team's learned pace split,
    and how the main edges grow or shrink with tempo. Named pcx_* (shown as "Pace matchup")."""
    pj = ji["pace"]
    lgp = P["LG"][:, pj]
    hp, ap = P["HO"][:, pj], P["AO"][:, pj]                        # each team's usual pace
    ch, ca = TR["tc"][:, 0], TR["tc"][:, 1]
    pace_tc = (ch * hp + ca * ap) / (ch + ca)                       # tempo, weighted by who controls it
    X = {"pcx_pace": pace_tc, "pcx_gap": np.abs(hp - ap), "pcx_control_shift": pace_tc - (hp + ap) / 2}
    # each team's pace split, applied to its opponent's usual pace, in points
    X["pcx_split"] = (TR["ps"][:, 0] * (ap - lgp) - TR["ps"][:, 1] * (hp - lgp)) * pace_tc / 100
    X["pcx_split_sum"] = (TR["ps"][:, 0] * (ap - lgp) + TR["ps"][:, 1] * (hp - lgp)) * pace_tc / 100
    pdev = pace_tc - lgp
    if "rating" in ji:
        X["pcx_strength_x_pace"] = (eh[:, ji["rating"]] - ea[:, ji["rating"]]) * pdev
        X["pcx_total_proj"] = (eh[:, ji["rating"]] + ea[:, ji["rating"]]) * pace_tc / 100 - total
    for key in ("threePointFieldGoals_attempted", "turnovers_total", "rebounds_offensive", "fourFactors_effectiveFieldGoalPct"):
        if key in ji:
            X[f"pcx_{key}_x_pace"] = (eh[:, ji[key]] - ea[:, ji[key]]) * pdev
    return X


# ----------------------------------------------------------------------
# Learning
# ----------------------------------------------------------------------
class Ridge:
    def __init__(self, X, y, alpha):
        mu = np.nanmedian(X, 0)
        self.mu = np.where(np.isfinite(mu), mu, 0.0)
        Xf = np.where(np.isfinite(X), X, self.mu)
        self.m0 = Xf.mean(0)
        self.sd = Xf.std(0)
        self.sd[self.sd == 0] = 1
        Z = (Xf - self.m0) / self.sd
        self.ym = float(y.mean())
        self.beta = np.linalg.solve(Z.T @ Z + alpha * len(y) * np.eye(Z.shape[1]), Z.T @ (y - self.ym))

    def contrib(self, X):
        Xf = np.where(np.isfinite(X), X, self.mu)
        return ((Xf - self.m0) / self.sd) * self.beta

    def predict(self, X):
        return self.ym + self.contrib(X).sum(1)


def targets(G):
    return {"spread": (G["hp"] - G["ap"] + G["home_spread"]).to_numpy(float),
            "total": (G["hp"] + G["ap"] - G["total"]).to_numpy(float)}


def calibrate(pred, y):
    """Logistic fit of 'did it cover' on the raw prediction, from out-of-sample pairs."""
    ok = np.isfinite(pred) & np.isfinite(y) & (y != 0)
    x, t = pred[ok], (y[ok] > 0).astype(float)
    if len(x) < 300:
        return 0.0, 0.0
    a = b = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(a + b * x)))
        w = p * (1 - p)
        g = np.array([np.sum(p - t) + 20 * a, np.sum((p - t) * x) + 20 * b])
        H = np.array([[np.sum(w) + 20, np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x) + 20]])
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-9:
            break
    return float(np.clip(a, -0.08, 0.08)), float(max(b, 0.0))   # a bigger guess never means a smaller chance


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ----------------------------------------------------------------------
# Explanations
# ----------------------------------------------------------------------
GROUPS = [
    ("ply_missing", "Missing players"), ("ply_exp", "Experience"), ("ply_height", "Size"),
    ("ply_star", "Depth"), ("ply_bench", "Depth"), ("ply_rotation", "Depth"), ("ply_form", "Player form"),
    ("rst_", "Rest"), ("pcx_", "Pace matchup"), ("tms_covers", "Bounce-back vs the line"), ("tms_", "Team situations"),
    ("offensiveRebound", "Offensive rebounding"), ("rebounds_offensive", "Offensive rebounding"),
    ("rebounds_defensive", "Defensive rebounding"), ("rebounds", "Rebounding"),
    ("threePoint", "3-point shooting"), ("twoPoint", "2-point shooting"), ("freeThrow", "Free throws"),
    ("inPaint", "Paint scoring"), ("fastBreak", "Fast breaks"), ("offTurnovers", "Points off turnovers"),
    ("turnover", "Turnovers"), ("steals", "Steals"), ("blocks", "Blocks"), ("assists", "Ball movement"),
    ("fouls", "Fouls"), ("largestLead", "Blowout tendency"), ("pace", "Pace"), ("possessions", "Pace"),
    ("fieldGoals", "Shooting efficiency"), ("effectiveFieldGoal", "Shooting efficiency"), ("trueShooting", "Shooting efficiency"),
    ("proj_", "Team strength"), ("rating", "Team strength"), ("points_total", "Team strength"), ("gameScore", "Team strength"),
    ("line_move", "Line movement"), ("total_move", "Line movement"), ("dog_", "Underdog size"), ("total_line", "Size of the total"),
    ("line", "Size of the spread"), ("rest_", "Rest"), ("games_", "Games played"), ("neutral", "Home court"),
    ("season_day", "Time of season"),
]


def group_of(feature):
    for key, label in GROUPS:
        if key in feature:
            return label
    base = re.sub(r"^(diff|sum)_", "", feature).split("_")[-1]
    return re.sub(r"(?<!^)(?=[A-Z])", " ", base).capitalize()


def explain(contribs, groups, sign, k=3):
    """Top stat groups pushing toward the picked side, in points."""
    by = {}
    for c, g in zip(contribs * sign, groups):
        by[g] = by.get(g, 0.0) + c
    top = sorted(((v, g) for g, v in by.items() if v > 0.05), reverse=True)[:k]
    return " · ".join(f"{g} +{v:.1f}" for v, g in top)


def breakdown(contribs, groups, sign):
    """Every stat group's push toward the picked side, in points (+ = toward the pick, − = against it).
    Saved as "Rest:1.0;Turnovers:-0.3" so the site can sort and filter picks by any reason."""
    by = {}
    for c, g in zip(contribs * sign, groups):
        by[g] = by.get(g, 0.0) + c
    return ";".join(f"{g}:{v:.2f}" for g, v in sorted(by.items(), key=lambda t: -abs(t[1])) if abs(v) >= 0.05)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def walk_forward(X, y, ok, dates, starts, alpha):
    """Out-of-sample predictions: each block is predicted by a fit on everything before it."""
    oof = np.full(len(y), np.nan)
    for b0, b1 in zip(starts, list(starts[1:]) + [None]):
        past = ok & (dates < b0)
        now = ok & (dates >= b0)
        if b1 is not None:
            now &= dates < b1
        if now.sum() and past.sum() >= 500:
            oof[now] = Ridge(X[past], y[past], alpha).predict(X[now])
    return oof


def score(oof, y):
    ev = np.isfinite(oof) & (y != 0)
    if ev.sum() < 300:
        return -1.0
    return float(np.corrcoef(oof[ev], y[ev])[0, 1])


def load_log():
    if AUTO_LOG.exists():
        lg = pd.read_csv(AUTO_LOG, dtype={"game_id": str})
        return {(r["game_id"], r["kind"]): r for r in lg.to_dict("records")}
    return {}


def run(G_methods, season, boxes, player_data=None):
    """Returns {"probs": {(game_id, kind): chance home covers / over hits}, "why", "why_all", "factors", "summary"}."""
    today = config.today_et()
    prev = season - 1
    parts = []
    if prev in boxes and boxes[prev] is not None and len(boxes[prev]):
        parts.append(season_games(boxes[prev], ml_data.load_lines(prev), prev))
    Gc = current_games(G_methods, season)
    parts.append(Gc)
    G = pd.concat(parts, ignore_index=True).sort_values(["date", "game_id"]).reset_index(drop=True)
    P = profiles(boxes, G)
    P["PLY"] = None
    if player_data:
        try:
            P["PLY"] = players.build(G, player_data[0], player_data[1])
        except Exception as e:                  # the other input sets still run if this breaks
            import traceback
            traceback.print_exc()
            print(f"  Player inputs failed: {e!r}")
    base = features(G, P, ())
    spots = None
    try:
        spots = situations.build(G, P, base["proj_margin"].to_numpy(float), base["proj_total"].to_numpy(float))
    except Exception as e:                      # the other input sets still run if this breaks
        print(f"  Team situations failed: {e!r}")
    Xsets = {}
    for kind in ("spread", "total"):
        for name, sets in CANDIDATE_SETS:
            if "teams" in sets and spots is None:
                continue
            if "players" in sets and P["PLY"] is None:
                continue
            Xdf = features(G, P, sets)
            if "teams" in sets:
                use = ("tms_plays", "tms_covers") if kind == "spread" else ("tms_scoring",)
                Xdf = Xdf.assign(**{c: spots["features"][c] for c in use})
            if kind == "spread":                # both teams' player numbers added together only matter for totals
                Xdf = Xdf.drop(columns=[c for c in Xdf.columns if c.startswith("ply_") and c.endswith("_sum")])
            Xsets[kind, name] = (Xdf.to_numpy(float), [group_of(c) for c in Xdf.columns])
    Y = targets(G)
    dates = G["date"].to_numpy()
    this_season = G["season"].to_numpy() == season
    enough = (np.nan_to_num(P["NH"]) >= MIN_TEAM_GAMES) & (np.nan_to_num(P["NA"]) >= MIN_TEAM_GAMES)

    cur_days = sorted(d for d in Gc["date"].unique() if d <= today + timedelta(days=1))
    first = pd.Timestamp(f"{prev - 1}-{FIRST_TEST}").date()
    weekly = [d.date() for d in pd.date_range(first, today, freq="7D")]
    blocks = sorted(set(d for d in weekly if not cur_days or d < cur_days[0]) | set(cur_days))

    probs, why, why_all, info, imp = {}, {}, {}, {}, []
    log = load_log()
    new_log = dict(log)
    for kind in ("spread", "total"):
        y = Y[kind]
        line_ok = G["home_spread" if kind == "spread" else "total"].notna().to_numpy()
        trainable = G["final"].to_numpy() & line_ok & enough & np.isfinite(y)
        # 1) choose its own inputs and caution level by how each did on past weeks
        chosen, tests, alpha, best = None, None, None, None
        for name, _ in CANDIDATE_SETS:
            if (kind, name) not in Xsets:
                continue
            Xc = Xsets[kind, name][0]
            tc = {a: walk_forward(Xc, y, trainable, dates, weekly, a) for a in ALPHAS}
            ac = max(ALPHAS, key=lambda a: score(tc[a], y))
            sc = score(tc[ac], y)
            print(f"    {kind} inputs {name:12} past-weeks correlation {sc:+.4f}")
            if best is None or (sc > best + MIN_GAIN and sc >= MIN_SCORE):
                chosen, tests, alpha, best = name, tc, ac, sc
        X, groups = Xsets[kind, chosen]
        oof = walk_forward(X, y, trainable, dates, blocks, alpha)
        # 2) each day of this season, from earlier games only (frozen once the day has passed)
        for d in cur_days:
            day = np.flatnonzero((dates == d) & line_ok & this_season)
            past = trainable & (dates < d)
            if not len(day) or past.sum() < 500:
                continue
            cal_ok = past & np.isfinite(oof)
            cal = calibrate(oof[cal_ok], y[cal_ok])
            model = Ridge(X[past], y[past], alpha)
            raw, con = model.predict(X[day]), model.contrib(X[day])
            for j, k in enumerate(day):
                gid = G.at[k, "game_id"]
                key = (gid, kind)
                if d < today and key in log:
                    probs[key] = float(log[key]["p"])
                    why[key] = log[key].get("why") if isinstance(log[key].get("why"), str) else ""
                    why_all[key] = log[key].get("why_all") if isinstance(log[key].get("why_all"), str) else ""
                    continue
                p = float(sigmoid(cal[0] + cal[1] * raw[j]))
                sign = 1 if p >= 0.5 else -1
                text, full = explain(con[j], groups, sign), breakdown(con[j], groups, sign)
                probs[key], why[key], why_all[key] = p, text, full
                new_log[key] = {"game_id": gid, "kind": kind, "date": d.isoformat(), "p": round(p, 5),
                                "raw": round(float(raw[j]), 3), "why": text, "why_all": full,
                                "made": config.now_et().strftime("%Y-%m-%dT%H:%M")}
        # 3) what it's leaning on lately: share of the total push, by stat group
        recent = trainable & (dates >= today - timedelta(days=30))
        if recent.sum() >= 50 and trainable.sum() >= 500:
            m = Ridge(X[trainable], y[trainable], alpha)
            c = np.abs(m.contrib(X[recent])).mean(0)
            by = {}
            for v, g in zip(c, groups):
                by[g] = by.get(g, 0.0) + v
            tot = sum(by.values()) or 1
            for g, v in sorted(by.items(), key=lambda t: -t[1]):
                imp.append({"Kind": kind.title(), "Factor": g, "Share": round(100 * v / tot, 1)})
        prev_ev = np.isfinite(tests[alpha]) & (y != 0) & ~this_season
        hit = float(((tests[alpha][prev_ev] > 0) == (y[prev_ev] > 0)).mean()) if prev_ev.sum() else float("nan")
        info[kind] = {"inputs": chosen, "alpha": alpha, "test_corr": round(score(tests[alpha], y), 3), "features": X.shape[1],
                      "train_games": int(trainable.sum()), "last_season_side_hit": round(hit, 3)}
        print(f"  Auto Model {kind}: inputs {chosen}, {X.shape[1]} features, {int(trainable.sum())} games to learn from, "
              f"caution {alpha}, past-weeks correlation {info[kind]['test_corr']:+.3f}")

    if new_log:
        pd.DataFrame(sorted(new_log.values(), key=lambda r: (r["date"], str(r["game_id"]), r["kind"]))).to_csv(AUTO_LOG, index=False)
    team_spots = {}
    if spots is not None:                        # for Trends, and for the site's notes
        for k in np.flatnonzero(this_season & (dates <= today + timedelta(days=1))):
            recent = dates[k] >= today - timedelta(days=14)
            team_spots[G.at[k, "game_id"]] = {
                "covers": float(spots["features"]["tms_covers"][k]),
                "plays": float(spots["features"]["tms_plays"][k]),
                "note_plays": situations.facts(spots, k, "plays") if recent else "",
                "note_covers": situations.facts(spots, k, "covers") if recent else ""}
    player_notes = players.notes(G[this_season].reset_index(drop=True), None if P["PLY"] is None else {
        k: (v[this_season] if isinstance(v, np.ndarray) else [x for x, keep in zip(v, this_season) if keep])
        for k, v in P["PLY"].items() if k in ("miss_home", "miss_away")}, today)
    return {"probs": probs, "why": why, "why_all": why_all, "factors": pd.DataFrame(imp), "summary": info,
            "team_spots": team_spots, "player_notes": player_notes}
