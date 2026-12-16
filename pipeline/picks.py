"""
CBB pick engine - the model's memory and its daily picks.

Every run it:
  1. GRADES  - fills in final scores and closing lines for games it logged before.
  2. LEARNS  - re-fits the model from its own graded history: home-court points, how much
               to trust the adjusted ratings vs its own results ratings vs the schedule gap,
               a scoring adjustment for totals, and how much of the model's disagreement
               with the betting line actually came true.
  3. LOGS    - records the projection and line for every unplayed game from today through
               LOOKAHEAD_DAYS ahead, using ratings as they are BEFORE the game (no peeking).
  4. PICKS   - picks only games where the learned edge clears a confidence bar.

Files it keeps in state/ - they ARE the learning, so they're committed to the repo:
    games_log.csv       every game it has seen: projection, line, result
    model_params.json   the latest learned numbers
"""
import json
import math
import os
from datetime import datetime, timedelta, time as dtime

import numpy as np
import pandas as pd

from . import config, travel

# ----------------------------------------------------------------------
# Pick rules (edit to taste)
# ----------------------------------------------------------------------
STRONG = 0.570          # model chance to win the bet for a "Strong" pick
LEAN = 0.545            # ... for a "Lean" pick (52.4% breaks even at -110)
MAX_SPREAD_PICKS = 5    # per day, best first
MAX_TOTAL_PICKS = 3
PAYOUT = 100 / 110      # units won per unit risked at -110
LOOKAHEAD_DAYS = 1      # also pick games this many days ahead

PRIORS = {
    "rating_weight": 0.90, "results_weight": 0.10, "sos_weight": 0.0, "hca": 3.0, "travel": 0.0, "total_bias": 0.0,
    "market_a": 0.0, "market_b": 0.25, "total_a": 0.0, "total_c": 0.15,
    "spread_xbar": 0.0, "total_xbar": 0.0,
    "spread_alpha": 0.0, "spread_beta": 1.0, "total_alpha": 0.0, "total_beta": 1.0,
    "sd_margin": 11.0, "sd_vs_spread": 11.0, "sd_vs_total": 15.0,
}
PRIOR_GAMES = {"margin": 150, "total": 40, "market": 400}
RESULTS_LAMBDA, RESULTS_CAP = 2.0, 30.0
GAP_CAP = {"spread": 10.0, "total": 15.0}
MAX_FLAGGED = {"spread": 3, "total": 2}
STRONG_NEEDS_LEARNED = 0.30


def slate_days(today):
    return [today + timedelta(days=i) for i in range(max(0, int(LOOKAHEAD_DAYS)) + 1)]


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def to_minutes(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (dtime, datetime)):
        return v.hour * 60 + v.minute
    if isinstance(v, (int, float)):
        return int(round((v % 1) * 1440))
    return None


def clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def num(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def is_true(v):
    return v is True or v == 1 or str(v).lower() in ("true", "1", "1.0")


# ----------------------------------------------------------------------
# Inputs (from the records tables)
# ----------------------------------------------------------------------
def game_index(teams, rows):
    teams = teams[teams["Team"].notna()]
    by_team = {r["Team"]: r for r in teams.to_dict("records")}
    games = {}
    for r in rows.to_dict("records"):
        gid = clean(r.get("GameID"))
        if gid is None or clean(r.get("Team")) is None:
            continue
        gid = str(int(gid)) if isinstance(gid, (float, np.integer, int)) else str(gid)
        away = r.get("Site") == "Away"
        flip = (lambda v: None if clean(v) is None else (-v if away else v))
        d = r.get("Date")
        d = pd.to_datetime(d).date() if clean(d) is not None else None
        g = {
            "game_id": gid, "date": d.isoformat() if d else None, "minutes": to_minutes(r.get("Time (ET)")),
            "home": r["Opponent"] if away else r["Team"], "away": r["Team"] if away else r["Opponent"],
            "neutral": r.get("Site") == "Neutral", "conf_game": r.get("Conf Game") == "Yes",
            "spread": flip(r.get("Spread")), "open_spread": flip(r.get("Open Spread")),
            "total_line": clean(r.get("O/U")), "open_total": clean(r.get("Open O/U")),
            "home_ml": clean(r.get("Opp Moneyline") if away else r.get("Moneyline")),
            "away_ml": clean(r.get("Moneyline") if away else r.get("Opp Moneyline")),
            "final": clean(r.get("Result")) is not None,
            "home_pts": clean(r.get("Opp Pts") if away else r.get("Pts")),
            "away_pts": clean(r.get("Pts") if away else r.get("Opp Pts")),
            "from_home": r.get("Site") == "Home",
        }
        prev = games.get(gid)
        if prev is None or (not prev["from_home"] and g["from_home"]):
            games[gid] = g
    return teams, by_team, games


def results_ratings(games, d1, before):
    """Ridge-regression team ratings from every final game before `before`."""
    played = [g for g in games.values() if g["final"] and g["home_pts"] is not None
              and g["date"] and g["date"] < before.isoformat()]
    if len(played) < 50:
        return {}, PRIORS["hca"]
    name = lambda t: t if t in d1 else "non-D1"
    teams = sorted({name(g["home"]) for g in played} | {name(g["away"]) for g in played})
    ix = {t: i for i, t in enumerate(teams)}
    k = len(teams)
    X = np.zeros((len(played), k + 1))
    y = np.zeros(len(played))
    for j, g in enumerate(played):
        X[j, ix[name(g["home"])]] += 1
        X[j, ix[name(g["away"])]] -= 1
        X[j, k] = 0 if g["neutral"] else 1
        y[j] = max(-RESULTS_CAP, min(RESULTS_CAP, float(g["home_pts"]) - float(g["away_pts"])))
    pen = np.eye(k + 1) * RESULTS_LAMBDA
    pen[k, k] = 0.01
    beta = np.linalg.solve(X.T @ X + pen, X.T @ y)
    return {t: float(beta[i]) for t, i in ix.items()}, float(beta[k])


def schedule_strength(rows):
    played = rows[rows["Result"].notna() & rows["Opp Rating"].notna()]
    return played.groupby("Team")["Opp Rating"].mean().to_dict()


# ----------------------------------------------------------------------
# Projection (same math as the site)
# ----------------------------------------------------------------------
def league(teams):
    return {"o": teams["Adj O"].mean(), "d": teams["Adj D"].mean(), "pace": teams["Pace"].mean()}


def raw_projection(h, a, lg):
    vals = [h.get("Adj O"), h.get("Adj D"), a.get("Adj O"), a.get("Adj D")]
    if any(clean(v) is None for v in vals):
        return None
    hp_pace = clean(h.get("Pace")) or lg["pace"]
    ap_pace = clean(a.get("Pace")) or lg["pace"]
    poss = hp_pace * ap_pace / lg["pace"]
    hp = h["Adj O"] * a["Adj D"] / lg["d"] * poss / 100
    ap = a["Adj O"] * h["Adj D"] / lg["d"] * poss / 100
    return hp - ap, hp + ap, poss


def trip(miles):
    """The road team's trip in thousands of miles (capped at 2)."""
    return min((num(miles) or 0.0) / 1000.0, 2.0)


def model_numbers(raw_margin, raw_total, neutral, p, results_margin=None, sos_diff=None, miles=None):
    rm = raw_margin if results_margin is None else results_margin
    margin = (p["rating_weight"] * raw_margin + p["results_weight"] * rm
              + p["sos_weight"] * (sos_diff or 0.0) + (0 if neutral else p["hca"])
              + p["travel"] * trip(miles))
    return margin, raw_total + p["total_bias"]


def row_inputs(r):
    return num(r["raw_margin"]), num(r["raw_total"]), num(r.get("results_margin")), num(r.get("sos_diff"))


# ----------------------------------------------------------------------
# Log
# ----------------------------------------------------------------------
LOG_COLS = [
    "game_id", "date", "minutes", "away", "home", "neutral", "conf_game", "logged_at",
    "home_adj_o", "home_adj_d", "home_pace", "away_adj_o", "away_adj_d", "away_pace",
    "raw_margin", "raw_total", "poss", "results_margin", "sos_diff", "miles", "model_margin", "model_total",
    "line_spread", "open_spread", "line_total", "open_total", "home_ml", "away_ml",
    "spread_pick", "spread_edge", "spread_prob", "spread_tier", "spread_flag", "spread_note",
    "total_pick", "total_edge", "total_prob", "total_tier", "total_flag", "total_note",
    "final", "home_pts", "away_pts", "close_spread", "close_total",
    "spread_result", "total_result", "spread_units", "total_units", "spread_clv", "total_clv",
]


def load_log(path=None):
    path = path or config.LOG_FILE
    if path.exists():
        df = pd.read_csv(path, dtype={"game_id": str})
        for c in LOG_COLS:
            if c not in df.columns:
                df[c] = None
        todo = df["miles"].isna()                # games logged before travel was added
        df["miles"] = df["miles"].astype(object)
        for i in df.index[todo]:
            df.at[i, "miles"] = travel.miles(df.at[i, "away"], df.at[i, "home"], is_true(df.at[i, "neutral"]))
        return df[LOG_COLS].astype(object)
    return pd.DataFrame(columns=LOG_COLS).astype(object)


def save_log(df, path=None):
    path = path or config.LOG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.sort_values(["date", "minutes", "game_id"], na_position="last").to_csv(tmp, index=False)
    os.replace(tmp, path)


# ----------------------------------------------------------------------
# 1. Grade
# ----------------------------------------------------------------------
def bet_result(x):
    return "P" if abs(x) < 1e-9 else ("W" if x > 0 else "L")


def units(res):
    return {"W": PAYOUT, "L": -1.0, "P": 0.0}.get(res)


def grade(log, games):
    n = 0
    for i, row in log.iterrows():
        if is_true(row["final"]):
            continue
        g = games.get(str(row["game_id"]))
        if not g or not g["final"] or g["home_pts"] is None:
            continue
        hp, ap = float(g["home_pts"]), float(g["away_pts"])
        margin, total = hp - ap, hp + ap
        log.at[i, "final"] = True
        log.at[i, "home_pts"], log.at[i, "away_pts"] = hp, ap
        log.at[i, "close_spread"] = g["spread"]
        log.at[i, "close_total"] = g["total_line"]
        line, tl = num(row["line_spread"]), num(row["line_total"])
        if isinstance(row["spread_pick"], str) and row["spread_pick"] in ("home", "away") and line is not None:
            side = 1 if row["spread_pick"] == "home" else -1
            res = bet_result(side * (margin + line))
            log.at[i, "spread_result"], log.at[i, "spread_units"] = res, units(res)
            if g["spread"] is not None:
                log.at[i, "spread_clv"] = side * (line - g["spread"])
        if isinstance(row["total_pick"], str) and row["total_pick"] in ("over", "under") and tl is not None:
            side = 1 if row["total_pick"] == "over" else -1
            res = bet_result(side * (total - tl))
            log.at[i, "total_result"], log.at[i, "total_units"] = res, units(res)
            if g["total_line"] is not None:
                log.at[i, "total_clv"] = side * (g["total_line"] - tl)
        n += 1
    return n


# ----------------------------------------------------------------------
# 2. Learn
# ----------------------------------------------------------------------
def ridge2(x1, x2, y, prior, strength):
    x1, x2, y = map(np.asarray, (x1, x2, y))
    l1 = strength * max(np.mean(x1 ** 2), 1e-6) if len(x1) else strength
    l2 = strength * max(np.mean(x2 ** 2), 1e-6) if len(x2) else strength
    s11, s22, s12 = x1 @ x1 + l1, x2 @ x2 + l2, x1 @ x2
    t1, t2 = x1 @ y + l1 * prior[0], x2 @ y + l2 * prior[1]
    det = s11 * s22 - s12 * s12
    return (t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det


def ridge_n(X, y, prior, strength):
    X, y, prior = np.asarray(X, float), np.asarray(y, float), np.asarray(prior, float)
    lam = strength * np.maximum(np.mean(X ** 2, axis=0), 1e-6)
    return np.linalg.solve(X.T @ X + np.diag(lam), X.T @ y + lam * prior)


def shrunk_sd(resid, prior, strength):
    n = len(resid)
    if n == 0:
        return prior
    return math.sqrt((np.sum(np.asarray(resid) ** 2) + strength * prior ** 2) / (n + strength))


def market_fit(model_vals, market_vals, prior_beta=1.0, min_n=20):
    m, k = np.asarray(model_vals, float), np.asarray(market_vals, float)
    ok = ~(np.isnan(m) | np.isnan(k))
    m, k = m[ok], k[ok]
    if len(m) < min_n or np.var(m) < 1e-6:
        return 0.0, prior_beta
    beta = float(np.clip(np.cov(m, k, bias=True)[0, 1] / np.var(m), 0.5, 3.0))
    return float(np.mean(k) - beta * np.mean(m)), beta


def aligned_gap(model_val, market_val, alpha, beta):
    return (alpha + beta * model_val) - market_val


def _model_margins(df, p):
    raw = pd.to_numeric(df["raw_margin"], errors="coerce").to_numpy(float)
    res = pd.to_numeric(df["results_margin"], errors="coerce").to_numpy(float)
    res = np.where(np.isnan(res), raw, res)
    sos = pd.to_numeric(df["sos_diff"], errors="coerce").fillna(0).to_numpy(float)
    home = (~df["neutral"].map(is_true).astype(bool)).astype(float).to_numpy()
    mm = p["rating_weight"] * raw + p["results_weight"] * res + p["sos_weight"] * sos + p["hca"] * home + p["travel"] * df["miles"].map(trip).to_numpy(float)
    mt = pd.to_numeric(df["raw_total"], errors="coerce").to_numpy(float) + p["total_bias"]
    return mm, mt


def learn(log):
    p = dict(PRIORS)
    g = log[log["final"].map(is_true).astype(bool)].copy()
    for c in ["raw_margin", "raw_total", "home_pts", "away_pts", "line_spread", "line_total"]:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    g = g[g["raw_margin"].notna() & g["home_pts"].notna()]
    stats = {"graded_games": int(len(g))}
    if len(g):
        actual_m = (g["home_pts"] - g["away_pts"]).to_numpy()
        actual_t = (g["home_pts"] + g["away_pts"]).to_numpy()
        home = (~g["neutral"].map(is_true).astype(bool)).astype(float).to_numpy()
        raw = g["raw_margin"].to_numpy(float)
        res = pd.to_numeric(g["results_margin"], errors="coerce").to_numpy(float)
        res = np.where(np.isnan(res), raw, res)
        sos = pd.to_numeric(g["sos_diff"], errors="coerce").fillna(0).to_numpy(float)
        far = g["miles"].map(trip).to_numpy(float)
        coef = ridge_n(np.c_[raw, res, sos, home, far], actual_m,
                       [PRIORS["rating_weight"], PRIORS["results_weight"], PRIORS["sos_weight"], PRIORS["hca"], PRIORS["travel"]],
                       PRIOR_GAMES["margin"])
        p["rating_weight"] = float(np.clip(coef[0], 0.0, 1.3))
        p["results_weight"] = float(np.clip(coef[1], 0.0, 1.0))
        p["sos_weight"] = float(np.clip(coef[2], -1.0, 1.0))
        p["hca"] = float(np.clip(coef[3], 0.0, 6.0))
        p["travel"] = float(np.clip(coef[4], 0.0, 4.0))
        model_m = p["rating_weight"] * raw + p["results_weight"] * res + p["sos_weight"] * sos + p["hca"] * home + p["travel"] * far
        p["sd_margin"] = shrunk_sd(actual_m - model_m, PRIORS["sd_margin"], 50)
        diff = actual_t - g["raw_total"].to_numpy()
        p["total_bias"] = float(np.clip(np.sum(diff) / (len(diff) + PRIOR_GAMES["total"]), -12, 12))
        model_t = g["raw_total"].to_numpy() + p["total_bias"]

        a_mm, a_mt = _model_margins(log, p)
        p["spread_alpha"], p["spread_beta"] = market_fit(a_mm, -pd.to_numeric(log["line_spread"], errors="coerce").to_numpy(float))
        p["total_alpha"], p["total_beta"] = market_fit(a_mt, pd.to_numeric(log["line_total"], errors="coerce").to_numpy(float))

        ls = g["line_spread"].to_numpy()
        ok = ~np.isnan(ls)
        stats["games_with_spread"] = int(ok.sum())
        if ok.any():
            mkt = -ls[ok]
            x = aligned_gap(model_m[ok], mkt, p["spread_alpha"], p["spread_beta"])
            y = actual_m[ok] - mkt
            p["spread_xbar"] = float(np.mean(x))
            xc = np.clip(x - p["spread_xbar"], -GAP_CAP["spread"], GAP_CAP["spread"])
            a, b = ridge2(np.ones(ok.sum()), xc, y, (PRIORS["market_a"], PRIORS["market_b"]), PRIOR_GAMES["market"])
            p["market_a"], p["market_b"] = float(np.clip(a, -2, 2)), float(np.clip(b, 0.0, 1.0))
            p["sd_vs_spread"] = shrunk_sd(y - (p["market_a"] + p["market_b"] * xc), PRIORS["sd_vs_spread"], 50)
            stats["model_mae_vs_result"] = float(np.mean(np.abs(actual_m[ok] - model_m[ok])))
            stats["market_mae_vs_result"] = float(np.mean(np.abs(actual_m[ok] - mkt)))
        lt = g["line_total"].to_numpy()
        ok = ~np.isnan(lt)
        stats["games_with_total"] = int(ok.sum())
        if ok.any():
            x = aligned_gap(model_t[ok], lt[ok], p["total_alpha"], p["total_beta"])
            y = actual_t[ok] - lt[ok]
            p["total_xbar"] = float(np.mean(x))
            xc = np.clip(x - p["total_xbar"], -GAP_CAP["total"], GAP_CAP["total"])
            a, c = ridge2(np.ones(ok.sum()), xc, y, (PRIORS["total_a"], PRIORS["total_c"]), PRIOR_GAMES["market"])
            p["total_a"], p["total_c"] = float(np.clip(a, -4, 4)), float(np.clip(c, 0.0, 1.0))
            p["sd_vs_total"] = shrunk_sd(y - (p["total_a"] + p["total_c"] * xc), PRIORS["sd_vs_total"], 50)
            stats["model_total_mae"] = float(np.mean(np.abs(actual_t[ok] - model_t[ok])))
            stats["market_total_mae"] = float(np.mean(np.abs(actual_t[ok] - lt[ok])))
    stats["learned_share"] = stats["graded_games"] / (stats["graded_games"] + PRIOR_GAMES["market"])
    return p, stats


# ----------------------------------------------------------------------
# 3 + 4. Log the slate and pick
# ----------------------------------------------------------------------
def tier(prob):
    return "Strong" if prob >= STRONG else ("Lean" if prob >= LEAN else "")


def log_slate(log, games, by_team, lg, p, days, results=None, sos=None):
    now = config.now_et().strftime("%Y-%m-%dT%H:%M")
    slate = [g for g in games.values() if g["date"] in days and not g["final"]]
    index = {str(gid): i for i, gid in log["game_id"].items()}
    new_rows = []
    for g in slate:
        h, a = by_team.get(g["home"]), by_team.get(g["away"])
        if h is None or a is None:
            continue
        proj = raw_projection(h, a, lg)
        if proj is None:
            continue
        rm, rt, poss = proj
        res_m = (results.get(g["home"], 0.0) - results.get(g["away"], 0.0)) if results else None
        sd = float(sos[g["home"]] - sos[g["away"]]) if sos and g["home"] in sos and g["away"] in sos else None
        mi = travel.miles(g["away"], g["home"], g["neutral"])
        mm, mt = model_numbers(rm, rt, g["neutral"], p, res_m, sd, mi)
        row = {
            "game_id": g["game_id"], "date": g["date"], "minutes": g["minutes"], "away": g["away"], "home": g["home"],
            "neutral": g["neutral"], "conf_game": g["conf_game"], "logged_at": now,
            "home_adj_o": h["Adj O"], "home_adj_d": h["Adj D"], "home_pace": h.get("Pace"),
            "away_adj_o": a["Adj O"], "away_adj_d": a["Adj D"], "away_pace": a.get("Pace"),
            "raw_margin": rm, "raw_total": rt, "poss": poss, "results_margin": res_m, "sos_diff": sd, "miles": mi,
            "model_margin": mm, "model_total": mt,
            "line_spread": g["spread"] if g["spread"] is not None else g["open_spread"],
            "open_spread": g["open_spread"],
            "line_total": g["total_line"] if g["total_line"] is not None else g["open_total"],
            "open_total": g["open_total"], "home_ml": g["home_ml"], "away_ml": g["away_ml"], "final": False,
        }
        if row["game_id"] in index:
            i = index[row["game_id"]]
            for k, v in row.items():
                log.at[i, k] = v
        else:
            new_rows.append(row)
    if new_rows:
        add = pd.DataFrame(new_rows, columns=LOG_COLS).astype(object)
        log = add if log.empty else pd.concat([log, add], ignore_index=True)
    return log


def slate_offsets(log, mask, p, stats):
    gs, gt = [], []
    for i in log.index[mask]:
        r = log.loc[i]
        rm, rt, res_m, sd = row_inputs(r)
        if rm is None:
            continue
        mm, mt = model_numbers(rm, rt, is_true(r["neutral"]), p, res_m, sd, r["miles"])
        if num(r["line_spread"]) is not None:
            gs.append(aligned_gap(mm, -num(r["line_spread"]), p["spread_alpha"], p["spread_beta"]))
        if num(r["line_total"]) is not None:
            gt.append(aligned_gap(mt, num(r["line_total"]), p["total_alpha"], p["total_beta"]))
    out = {}
    for key, gaps, n_hist in (("spread", gs, stats.get("games_with_spread", 0)), ("total", gt, stats.get("games_with_total", 0))):
        hist = p[f"{key}_xbar"]
        med = float(np.median(gaps)) if len(gaps) >= 5 else hist
        out[key] = (n_hist * hist + 100 * med) / (n_hist + 100)
    return out


def align_to_market(log, p):
    mm, mt = _model_margins(log, p)
    p = dict(p)
    p["spread_alpha"], p["spread_beta"] = market_fit(mm, -pd.to_numeric(log["line_spread"], errors="coerce").to_numpy(float))
    p["total_alpha"], p["total_beta"] = market_fit(mt, pd.to_numeric(log["line_total"], errors="coerce").to_numpy(float))
    return p


def pick(log, p, day, stats):
    allow_strong = stats.get("learned_share", 0) >= STRONG_NEEDS_LEARNED
    mask = (log["date"] == day.isoformat()) & ~log["final"].map(is_true).astype(bool)
    xbar = slate_offsets(log, mask, p, stats)
    cands_s, cands_t = [], []
    for i in log.index[mask]:
        r = log.loc[i]
        rm, rt, res_m, sd = row_inputs(r)
        if rm is None:
            continue
        mm, mt = model_numbers(rm, rt, is_true(r["neutral"]), p, res_m, sd, r["miles"])
        log.at[i, "model_margin"], log.at[i, "model_total"] = mm, mt
        for c in ["spread_pick", "spread_edge", "spread_prob", "spread_tier", "spread_flag", "spread_note",
                  "total_pick", "total_edge", "total_prob", "total_tier", "total_flag", "total_note"]:
            log.at[i, c] = None
        line = num(r["line_spread"])
        if line is not None:
            gap_c = aligned_gap(mm, -line, p["spread_alpha"], p["spread_beta"]) - xbar["spread"]
            over = abs(gap_c) > GAP_CAP["spread"]
            edge = p["market_a"] + p["market_b"] * max(-GAP_CAP["spread"], min(GAP_CAP["spread"], gap_c))
            prob = phi(abs(edge) / p["sd_vs_spread"])
            flag = (f"Model and line disagree by {abs(gap_c):.1f} pts (guardrail: {GAP_CAP['spread']:.0f}). "
                    "Gaps this big usually mean news the model can't see - check injuries first.") if over else None
            cands_s.append((prob, i, "home" if edge > 0 else "away", edge, flag))
        tl = num(r["line_total"])
        if tl is not None and mt is not None:
            gap_c = aligned_gap(mt, tl, p["total_alpha"], p["total_beta"]) - xbar["total"]
            over = abs(gap_c) > GAP_CAP["total"]
            edge = p["total_a"] + p["total_c"] * max(-GAP_CAP["total"], min(GAP_CAP["total"], gap_c))
            prob = phi(abs(edge) / p["sd_vs_total"])
            flag = (f"Model and line disagree by {abs(gap_c):.1f} pts on the total (guardrail: {GAP_CAP['total']:.0f}). "
                    "Check injuries and lineup news first.") if over else None
            cands_t.append((prob, i, "over" if edge > 0 else "under", edge, flag))
    for cands, kind, cap in ((cands_s, "spread", MAX_SPREAD_PICKS), (cands_t, "total", MAX_TOTAL_PICKS)):
        cands.sort(key=lambda c: c[0], reverse=True)
        n_clean = n_flagged = 0
        for prob, i, side, edge, flag in cands:
            log.at[i, f"{kind}_edge"], log.at[i, f"{kind}_prob"] = edge, prob
            t = tier(prob)
            if not t:
                continue
            if t == "Strong" and not allow_strong:
                t = "Lean"
                log.at[i, f"{kind}_note"] = (f"Model rates this Strong ({prob:.0%}), but Strong picks are held back "
                                             f"until {STRONG_NEEDS_LEARNED:.0%} of the model is learned from results.")
            if flag:
                if n_flagged >= MAX_FLAGGED[kind]:
                    continue
                n_flagged += 1
                log.at[i, f"{kind}_flag"] = flag
            else:
                if n_clean >= cap:
                    continue
                n_clean += 1
            log.at[i, f"{kind}_pick"], log.at[i, f"{kind}_tier"] = side, t
    return log


# ----------------------------------------------------------------------
# 5. Tables for the site
# ----------------------------------------------------------------------
PICK_COLS = ["Date", "Time (ET)", "GameID", "Away", "Home", "Neutral", "Type", "Pick", "Side", "Line", "Model Line",
             "Edge", "Confidence", "Tier", "Flag", "Note", "Model Margin (Home)", "Model Total", "Open Line", "Result",
             "Units", "Close Line", "CLV", "Home Pts", "Away Pts"]


def pick_rows(log):
    out = []
    for _, r in log.iterrows():
        for kind in ("spread", "total"):
            side = r[f"{kind}_pick"]
            if not isinstance(side, str) or side not in ("home", "away", "over", "under"):
                continue
            line = num(r["line_spread"] if kind == "spread" else r["line_total"])
            if kind == "spread":
                team = r["home"] if side == "home" else r["away"]
                team_line = line if side == "home" else -line
                text = f"{team} {'PK' if team_line == 0 else f'{team_line:+.1f}'}"
                model_line = -num(r["model_margin"]) if side == "home" else num(r["model_margin"])
            else:
                text = f"{side.title()} {line:.1f}"
                model_line = num(r["model_total"])
            out.append({
                "Date": r["date"], "Time (ET)": (num(r["minutes"]) / 1440 if num(r["minutes"]) is not None else None),
                "GameID": r["game_id"], "Away": r["away"], "Home": r["home"],
                "Neutral": "Yes" if is_true(r["neutral"]) else "No", "Type": kind.title(), "Pick": text, "Side": side,
                "Line": line, "Model Line": model_line, "Edge": num(r[f"{kind}_edge"]),
                "Confidence": num(r[f"{kind}_prob"]), "Tier": r[f"{kind}_tier"],
                "Flag": r[f"{kind}_flag"] if isinstance(r[f"{kind}_flag"], str) else None,
                "Note": r[f"{kind}_note"] if isinstance(r[f"{kind}_note"], str) else None,
                "Model Margin (Home)": num(r["model_margin"]), "Model Total": num(r["model_total"]),
                "Open Line": num(r["open_spread"] if kind == "spread" else r["open_total"]),
                "Result": r[f"{kind}_result"] if isinstance(r[f"{kind}_result"], str)
                else ("Pending" if not is_true(r["final"]) else "No line"),
                "Units": num(r[f"{kind}_units"]),
                "Close Line": num(r["close_spread"] if kind == "spread" else r["close_total"]),
                "CLV": num(r[f"{kind}_clv"]), "Home Pts": num(r["home_pts"]), "Away Pts": num(r["away_pts"]),
            })
    return pd.DataFrame(out, columns=PICK_COLS)


def model_table(p, stats, today, graded_clean):
    r2 = lambda k: round(stats[k], 2) if k in stats else None
    rows = [
        ("As of", today.isoformat(), "Date the engine last ran"),
        ("Look-ahead days", int(LOOKAHEAD_DAYS), "Picks cover today plus this many days ahead"),
        ("Graded games", stats.get("graded_games", 0), "Games the model has logged and seen finish"),
        ("Games with a spread", stats.get("games_with_spread", 0), ""),
        ("Learned share", round(stats.get("learned_share", 0), 3), "0 = all starting beliefs, 1 = all learned from results"),
        ("Home court (pts)", round(p["hca"], 2), "Learned from margins"),
        ("Travel (pts per 1,000 miles)", round(p["travel"], 2), "Added for the home team; learned from results"),
        ("Rating weight", round(p["rating_weight"], 3), "Weight on the adjusted ratings"),
        ("Results rating weight", round(p["results_weight"], 3), "Weight on the engine's own schedule-adjusted ratings"),
        ("Schedule gap weight", round(p["sos_weight"], 3), "Points per point of schedule-strength gap"),
        ("Total adjustment (pts)", round(p["total_bias"], 2), "Added to every projected total"),
        ("Spread: share of gap that comes true", round(p["market_b"], 3), "Near 0 = no edge over the line"),
        ("Spread: home lean vs line (pts)", round(p["market_a"], 2), ""),
        ("Total: share of gap that comes true", round(p["total_c"], 3), ""),
        ("Total: lean vs line (pts)", round(p["total_a"], 2), "+ = games tend to go over the line"),
        ("Spread scale vs market", round(p["spread_beta"], 3), "Market margin per model point"),
        ("Total scale vs market", round(p["total_beta"], 3), ""),
        ("Margin error SD", round(p["sd_margin"], 2), ""),
        ("Error vs spread SD", round(p["sd_vs_spread"], 2), ""),
        ("Error vs total SD", round(p["sd_vs_total"], 2), ""),
        ("Model avg miss (margin)", r2("model_mae_vs_result"), "Lower is better"),
        ("Line avg miss (margin)", r2("market_mae_vs_result"), "The bar to beat"),
        ("Model avg miss (total)", r2("model_total_mae"), ""),
        ("Line avg miss (total)", r2("market_total_mae"), ""),
        ("Strong pick bar", STRONG, "Model chance to win the bet"),
        ("Lean pick bar", LEAN, "52.4% breaks even at -110"),
        ("Picks graded", int(len(graded_clean)), "Not counting flagged picks"),
        ("Units", round(float(graded_clean["Units"].sum()), 2) if len(graded_clean) else 0, "1 unit per pick at -110"),
        ("Avg CLV (pts)", round(float(graded_clean["CLV"].dropna().mean()), 2)
         if len(graded_clean) and graded_clean["CLV"].notna().any() else None, "Beat the closing line by this much on average"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value", "Note"])


# ----------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------
def run(teams_df, schedule_df):
    today = config.today_et()
    days = slate_days(today)
    teams, by_team, games = game_index(teams_df, schedule_df)
    lg = league(teams)
    results, _ = results_ratings(games, set(by_team), today)
    sos = schedule_strength(schedule_df)
    log = load_log()
    n_graded = grade(log, games)
    params, stats = learn(log)
    log = log_slate(log, games, by_team, lg, params, {d.isoformat() for d in days}, results, sos)
    params = align_to_market(log, params)
    for d in days:
        log = pick(log, params, d, stats)
    save_log(log)
    config.PARAMS_FILE.write_text(json.dumps({"as_of": today.isoformat(), "params": params, "stats": stats}, indent=2))

    picks = pick_rows(log)
    window = [d.isoformat() for d in days]
    upcoming = picks[picks["Date"].isin(window)].sort_values(["Date", "Time (ET)"], na_position="last")
    history = picks.sort_values(["Date", "Time (ET)"], ascending=[False, True])
    graded = history[history["Result"].isin(["W", "L", "P"])]
    graded_clean = graded[graded["Flag"].isna()]
    model = model_table(params, stats, today, graded_clean)

    print(f"Pick engine - {today:%a %b %d}: graded {n_graded} newly finished games; "
          f"{stats['graded_games']} graded in total (learned share {stats['learned_share']:.0%})")
    print(f"  home court {params['hca']:.2f} pts, spread gap that comes true {params['market_b']:.2f}, "
          f"total gap {params['total_c']:.2f}")
    if len(graded_clean):
        w, l = (graded_clean["Result"] == "W").sum(), (graded_clean["Result"] == "L").sum()
        print(f"  pick record {w}-{l}, units {graded_clean['Units'].sum():+.2f} (flagged picks tracked separately)")
    for _, r in upcoming.iterrows():
        mark = "  FLAGGED" if isinstance(r["Flag"], str) else ""
        print(f"    {r['Date']} {r['Tier']:6} {r['Pick']:28} ({r['Away']} @ {r['Home']})  {r['Confidence']:.1%}{mark}")
    return {"picks": upcoming, "pick_log": history, "model": model, "log": log}
