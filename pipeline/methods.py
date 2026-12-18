"""
Pick methods engine: five ways of picking every game, day by day, using ONLY games
played before each day (no peeking).

  Model          the team-ratings model vs the line
  Model + Trends the model, nudged by learned trend factors
  Trends         the trend factors alone
  Torvik         Torvik's projected score vs the line
  Consensus      only games where two or more of Model + Trends, Trends and Torvik agree

Each method is a small logistic model re-learned every day from earlier games and pulled
toward "no edge" (50%) until results prove otherwise.

Manual trend weights: put trend_settings.json in state/ (the site's Export button makes it).
With "mode": "manual", Model + Trends and Trends use your weights instead of learned ones.
"""
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from . import config

LEAN, STRONG = 0.545, 0.570
PAYOUT = 100 / 110
MIN_TRAIN = 150
PRIOR_GAMES = 300
GAP_CLIP = {"spread": 12.0, "total": 15.0}
RESULTS_LAMBDA, RESULTS_CAP = 2.0, 30.0
METHODS = ["Model", "Model + Trends", "Trends", "Torvik", "Auto Model", "Consensus"]
FACTORS = {
    "spread": [("dog_small", "Underdog of 0.5-3.5"), ("dog_mid", "Underdog of 4-9.5"), ("dog_big", "Underdog of 10+"),
               ("home", "Home team (not neutral)"), ("move", "Line moved toward this side (per 3 pts)"),
               ("team", "Team's own record vs the line in this spot (per 3 pts)")],
    "total": [("lean", "Every game (overall over/under lean)"), ("high", "Total of 150+"), ("low", "Total under 135"),
              ("tmove", "Total moved this way (per 3 pts)")],
}
PP_PER_LOGIT = 25.0
INDEPENDENT = ("Model + Trends", "Trends", "Torvik", "Auto Model")   # the universal Consensus voters
AGREE = 0.52
# Starting belief about Torvik (Grant's call): when Torvik disagrees with the line by this many
# points, his side covers 54.5% of the time (the Lean bar), and more for bigger gaps. Each day
# the weight is re-fit from Torvik's honest pre-game record, starting from this belief, so his
# real results move it up or down. Set TORVIK_PRIOR_GAP to None to start from "no edge" instead.
TORVIK_PRIOR_GAP = {"spread": 3.0, "total": 4.0}
TORVIK_PRIOR_GAMES = 300


def torvik_prior(kind):
    """Logistic weight on the scaled gap that puts a TORVIK_PRIOR_GAP disagreement at the Lean bar."""
    if not TORVIK_PRIOR_GAP:
        return 0.0
    x = TORVIK_PRIOR_GAP[kind] / GAP_CLIP[kind]
    return float(np.log(LEAN / (1 - LEAN)) / x)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_games(schedule, d1):
    g = schedule[schedule["GameID"].notna() & schedule["Team"].notna() & schedule["Opponent"].notna()].copy()
    g["GameID"] = g["GameID"].map(lambda v: str(int(v)))
    g["pref"] = g["Site"].map({"Home": 0, "Neutral": 1, "Away": 2}).fillna(3)
    g = g.sort_values(["GameID", "pref"]).drop_duplicates("GameID")
    away = (g["Site"] == "Away").to_numpy()
    f = lambda col: pd.to_numeric(g[col], errors="coerce").to_numpy(float)
    flip = lambda col: np.where(away, -f(col), f(col))
    G = pd.DataFrame({
        "id": g["GameID"].to_numpy(),
        "date": pd.to_datetime(g["Date"]).dt.date.to_numpy(),
        "time": g["Time (ET)"].to_numpy(),
        "home": np.where(away, g["Opponent"], g["Team"]),
        "away": np.where(away, g["Team"], g["Opponent"]),
        "neutral": (g["Site"] == "Neutral").to_numpy(),
        "final": g["Result"].notna().to_numpy() & g["Pts"].notna().to_numpy(),
        "hp": np.where(away, f("Opp Pts"), f("Pts")),
        "ap": np.where(away, f("Pts"), f("Opp Pts")),
        "close": flip("Spread"), "open": flip("Open Spread"),
        "tclose": f("O/U"), "topen": f("Open O/U"),
    })
    G["open"] = G["open"].fillna(G["close"])
    G["topen"] = G["topen"].fillna(G["tclose"])
    return G[G["date"].notna()].sort_values(["date", "id"]).reset_index(drop=True)


def logged_model(G, log):
    """The pick engine's pre-game model numbers, re-oriented to this table's home team."""
    if log is None or not len(log) or "model_margin" not in log:
        return {}
    homes = dict(zip(G["id"], G["home"]))
    out = {}
    for r in log.itertuples(index=False):
        gid = str(r.game_id)
        mm = pd.to_numeric(r.model_margin, errors="coerce")
        if gid not in homes or pd.isna(mm):
            continue
        m = float(mm) if r.home == homes[gid] else -float(mm)
        mt = pd.to_numeric(getattr(r, "model_total", np.nan), errors="coerce")
        out[gid] = (m, None if pd.isna(mt) else float(mt))
    return out


def torvik_numbers(G, tg):
    if tg is None or not len(tg) or "Torvik Home Margin" not in tg:
        return {}
    homes = dict(zip(G["id"], G["home"]))
    out = {}
    for r in tg.to_dict("records"):
        gid = str(r["GameID"])
        if gid not in homes or pd.isna(r["Torvik Home Margin"]):
            continue
        m = float(r["Torvik Home Margin"])
        if r["Home"] != homes[gid]:
            m = -m
        out[gid] = (m, None if pd.isna(r["Torvik Total"]) else float(r["Torvik Total"]))
    return out


def load_settings():
    if config.TREND_SETTINGS.exists():
        try:
            s = json.loads(config.TREND_SETTINGS.read_text())
            return {"mode": s.get("mode", "learned"), "spread": s.get("spread", {}), "total": s.get("total", {})}
        except Exception as e:
            print(f"  trend_settings.json couldn't be read ({e}); using learned weights")
    return {"mode": "learned", "spread": {}, "total": {}}


# ----------------------------------------------------------------------
# Walk-forward results ratings
# ----------------------------------------------------------------------
def fit_ratings(prior, d1):
    name = np.vectorize(lambda t: t if t in d1 else "non-D1")
    h, a = name(prior["home"].to_numpy()), name(prior["away"].to_numpy())
    teams = sorted(set(h) | set(a))
    ix = {t: i for i, t in enumerate(teams)}
    k, n = len(teams), len(prior)
    hi, ai = np.array([ix[t] for t in h]), np.array([ix[t] for t in a])
    home = (~prior["neutral"].to_numpy().astype(bool)).astype(float)
    rows = np.arange(n)
    X = np.zeros((n, k + 1)); X[rows, hi] += 1; X[rows, ai] -= 1; X[:, k] = home
    y = np.clip((prior["hp"] - prior["ap"]).to_numpy(), -RESULTS_CAP, RESULTS_CAP)
    P = np.eye(k + 1) * RESULTS_LAMBDA; P[k, k] = 0.01
    b = np.linalg.solve(X.T @ X + P, X.T @ y)
    XT = np.zeros((2 * n, 2 * k + 2))
    XT[rows, hi] = 1; XT[rows, k + ai] = 1; XT[rows, 2 * k] = 1; XT[rows, 2 * k + 1] = 0.5 * home
    XT[n + rows, ai] = 1; XT[n + rows, k + hi] = 1; XT[n + rows, 2 * k] = 1; XT[n + rows, 2 * k + 1] = -0.5 * home
    yT = np.r_[prior["hp"].to_numpy(), prior["ap"].to_numpy()]
    PT = np.eye(2 * k + 2) * RESULTS_LAMBDA * 4; PT[2 * k, 2 * k] = PT[2 * k + 1, 2 * k + 1] = 1e-4
    bT = np.linalg.solve(XT.T @ XT + PT, XT.T @ yT)
    return ix, b, bT, k


def wf_projection(fit, d1, home, away, neutral):
    ix, b, bT, k = fit
    nm = lambda t: t if t in d1 else "non-D1"
    h, a = ix.get(nm(home)), ix.get(nm(away))
    if h is None or a is None:
        return None, None
    margin = b[h] - b[a] + (0 if neutral else b[k])
    total = 2 * bT[2 * k] + bT[h] + bT[k + a] + bT[a] + bT[k + h]
    return float(margin), float(total)


# ----------------------------------------------------------------------
# Features + fitting
# ----------------------------------------------------------------------
def add_factor_columns(G, team_spots=None):
    L, T = G["close"], G["tclose"]
    for f, (lo, hi) in {"dog_small": (0.5, 3.5), "dog_mid": (4.0, 9.5), "dog_big": (10.0, 99.0)}.items():
        G[f"fs_{f}"] = np.where(L.between(lo, hi), 1.0, np.where((-L).between(lo, hi), -1.0, 0.0))
    G["fs_home"] = np.where(G["neutral"], 0.0, 1.0)
    G["fs_move"] = np.clip(G["open"] - G["close"], -3, 3).fillna(0) / 3
    # each team's own history vs the line in the spots it's in today (situations.py), home side minus away
    covers = G["id"].astype(str).map(lambda i: (team_spots or {}).get(i, {}).get("covers", 0.0)) if len(G) else 0.0
    G["fs_team"] = np.clip(covers, -6, 6) / 3
    G["ft_lean"] = 1.0
    G["ft_high"] = (T >= 150).astype(float)
    G["ft_low"] = (T < 135).astype(float)
    G["ft_tmove"] = np.clip(G["tclose"] - G["topen"], -3, 3).fillna(0) / 3


def fit_logistic(X, y, strength=PRIOR_GAMES, prior=None):
    X, y = np.asarray(X, float), np.asarray(y, float)
    k = X.shape[1]
    prior = np.zeros(k) if prior is None else np.asarray(prior, float)
    lam = strength * 0.25 * np.maximum((X ** 2).mean(axis=0) if len(X) else np.ones(k), 1e-6)
    w = prior.copy()
    for _ in range(25):
        p = sigmoid(X @ w)
        grad = X.T @ (y - p) - lam * (w - prior)
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(lam)
        step = np.linalg.solve(H, grad)
        w += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w


def tier(p, method=None):
    if method == "Auto Model":                 # calibrated chances, so it has its own (lower) bars
        from .automodel import LEAN as A_LEAN, STRONG as A_STRONG
        return "Strong" if p >= A_STRONG else ("Lean" if p >= A_LEAN else "")
    return "Strong" if p >= STRONG else ("Lean" if p >= LEAN else "")


def consensus(probs):
    votes = [(p >= 0.5, max(p, 1 - p)) for m, p in probs.items() if m in INDEPENDENT and p is not None]
    if len(votes) < 2:
        return None
    home = [c for h, c in votes if h and c >= AGREE]
    away = [c for h, c in votes if not h and c >= AGREE]
    if len(home) >= 2 and not away:
        return float(np.mean(home))
    if len(away) >= 2 and not home:
        return 1 - float(np.mean(away))
    lean = float(np.mean([(c if h else 1 - c) for h, c in votes]))
    return float(np.clip(lean, 1 - LEAN + 0.001, LEAN - 0.001))


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------
def run(teams, schedule, log, torvik_games, boxes=None, season=None, player_data=None):
    today = config.today_et()
    d1 = set(teams["Team"].dropna())
    G = load_games(schedule, d1)
    auto = {"probs": {}, "why": {}, "why_all": {}, "factors": pd.DataFrame(), "summary": {}, "team_spots": {}, "player_notes": {}}
    if boxes:
        try:
            from . import automodel
            auto = automodel.run(G, season, boxes, player_data)
        except Exception as e:                  # the other methods still run if this breaks
            import traceback
            traceback.print_exc()
            print(f"  Auto Model failed: {e!r}")
    logged = logged_model(G, log)
    torvik = torvik_numbers(G, torvik_games)
    settings = load_settings()
    print(f"Methods engine - {today:%a %b %d}: {len(G)} games, {int(G['final'].sum())} final; "
          f"{len(logged)} with logged model numbers, {len(torvik)} with Torvik numbers; trend weights: {settings['mode']}")

    add_factor_columns(G, auto.get("team_spots"))
    G["x_spread"] = G["hp"] - G["ap"] + G["close"]
    G["x_total"] = G["hp"] + G["ap"] - G["tclose"]
    for c in ["model_m", "model_t", "torvik_m", "torvik_t"]:
        G[c] = np.nan
    G["model_src"] = ""

    dates = sorted(d for d in G["date"].unique() if d <= today + timedelta(days=1))
    rows, factor_rows, weights_latest = [], [], {}
    for d in dates:
        prior = G[(G["date"] < d) & G["final"]]
        day = G.index[G["date"] == d]
        fit = fit_ratings(prior, d1) if len(prior) >= 50 else None
        for i in day:
            r = G.loc[i]
            if r["id"] in logged:
                G.at[i, "model_m"], mt = logged[r["id"]]
                G.at[i, "model_t"] = mt if mt is not None else np.nan
                G.at[i, "model_src"] = "pick engine"
            elif fit is not None:
                m, t = wf_projection(fit, d1, r["home"], r["away"], r["neutral"])
                if m is not None:
                    G.at[i, "model_m"], G.at[i, "model_t"] = m, t
                    G.at[i, "model_src"] = "results ratings"
            if r["id"] in torvik:
                G.at[i, "torvik_m"], tt = torvik[r["id"]]
                G.at[i, "torvik_t"] = tt if tt is not None else np.nan
        if len(prior) < MIN_TRAIN:
            continue

        for kind in ("spread", "total"):
            line_col, x_col = ("close", "x_spread") if kind == "spread" else ("tclose", "x_total")
            mcol, tcol = ("model_m", "torvik_m") if kind == "spread" else ("model_t", "torvik_t")
            fkeys = [f for f, _ in FACTORS[kind]]
            fcols = [("fs_" if kind == "spread" else "ft_") + f for f in fkeys]
            clip = GAP_CLIP[kind]

            def gap_of(df, col):
                v = df[col] + (df[line_col] if kind == "spread" else -df[line_col])
                return np.clip(v.to_numpy(float), -clip, clip) / clip

            tr = prior[prior[line_col].notna() & prior[x_col].notna() & (prior[x_col] != 0)]
            y = (tr[x_col] > 0).astype(float).to_numpy()
            F_tr = tr[fcols].to_numpy(float)
            learned = {}
            okm = tr[mcol].notna().to_numpy()
            if okm.sum() >= 50:
                learned["Model"] = fit_logistic(gap_of(tr[okm], mcol)[:, None], y[okm])
                learned["Model + Trends"] = fit_logistic(np.c_[gap_of(tr[okm], mcol), F_tr[okm]], y[okm])
            if len(tr) >= 50:
                learned["Trends"] = fit_logistic(F_tr, y)
            okt = tr[tcol].notna().to_numpy()
            prior_w = torvik_prior(kind)
            learned["Torvik"] = (fit_logistic(gap_of(tr[okt], tcol)[:, None], y[okt], strength=TORVIK_PRIOR_GAMES, prior=[prior_w])
                                 if okt.sum() else np.array([prior_w]))
            torvik_n = int(okt.sum())
            weights_latest[kind] = {"date": d.isoformat(), "n": len(tr), "torvik_n": torvik_n, **{m: w.tolist() for m, w in learned.items()}}

            manual = settings["mode"] == "manual"
            man_w = np.array([float(settings[kind].get(f, 0.0)) / PP_PER_LOGIT for f in fkeys])

            for i in day:
                r = G.loc[i]
                if pd.isna(r[line_col]):
                    continue
                fv = r[fcols].to_numpy(float)
                fd = dict(zip(fkeys, fv))
                gm = gap_of(G.loc[[i]], mcol)[0] if pd.notna(r[mcol]) else None
                gt = gap_of(G.loc[[i]], tcol)[0] if pd.notna(r[tcol]) else None
                probs = {}
                if "Model" in learned and gm is not None:
                    probs["Model"] = float(sigmoid(learned["Model"][0] * gm))
                    probs["Model + Trends"] = float(sigmoid(learned["Model"][0] * gm + man_w @ fv)) if manual else \
                        float(sigmoid(learned["Model + Trends"] @ np.r_[gm, fv]))
                if "Trends" in learned:
                    probs["Trends"] = float(sigmoid((man_w if manual else learned["Trends"]) @ fv))
                raw_t = None                       # Torvik vs the line in points (+ = likes home / over)
                if pd.notna(r[tcol]):
                    raw_t = float(r[tcol] + r[line_col]) if kind == "spread" else float(r[tcol] - r[line_col])
                if gt is not None:
                    probs["Torvik"] = float(sigmoid(learned["Torvik"][0] * gt))
                ap = auto["probs"].get((str(r["id"]), kind))
                if ap is not None:
                    probs["Auto Model"] = ap
                probs["Consensus"] = consensus(probs)

                fin = bool(r["final"])
                xval = r[x_col] if fin else np.nan
                factor_rows.append({
                    "Date": d.isoformat(), "GameID": r["id"], "Kind": kind.title(), "Away": r["away"], "Home": r["home"],
                    "Line": r[line_col], "Model Gap": gm,
                    "Model Slope": float(learned["Model"][0]) if "Model" in learned else None,
                    **{f"F {k}": fd[k] for k in fkeys}, "Outcome": xval, "Final": fin,
                })
                for meth in METHODS:
                    p_home = probs.get(meth)
                    if p_home is None:
                        continue
                    side_home = p_home >= 0.5
                    conf = p_home if side_home else 1 - p_home
                    if kind == "spread":
                        side = "home" if side_home else "away"
                        team = r["home"] if side_home else r["away"]
                        tl = r["close"] if side_home else -r["close"]
                        text = f"{team} {'PK' if tl == 0 else f'{tl:+.1f}'}"
                    else:
                        side = "over" if side_home else "under"
                        text = f"{side.title()} {r['tclose']:.1f}"
                    t = tier(conf, meth)
                    res, u = "Pending", None
                    if fin and not pd.isna(xval):
                        s = 1 if side_home else -1
                        res = "P" if xval == 0 else ("W" if s * xval > 0 else "L")
                        u = {"W": PAYOUT, "L": -1.0, "P": 0.0}[res] if t else None
                    rows.append({
                        "Date": d.isoformat(), "Time (ET)": r["time"], "GameID": r["id"], "Away": r["away"],
                        "Home": r["home"], "Neutral": "Yes" if r["neutral"] else "No", "Type": kind.title(),
                        "Method": meth, "Pick": text, "Side": side, "Line": r[line_col],
                        "Open": r["open"] if kind == "spread" else r["topen"],
                        "Confidence": round(conf, 4), "Tier": t, "Result": res, "Units": u,
                        "Model Value": r[mcol] if meth in ("Model", "Model + Trends") else (r[tcol] if meth == "Torvik" else None),
                        "Model Source": r["model_src"] if meth in ("Model", "Model + Trends") else None,
                        "Home Pts": r["hp"] if fin else None, "Away Pts": r["ap"] if fin else None,
                        "Torvik Gap": None if raw_t is None else round(raw_t if side_home else -raw_t, 1),
                        "Why": auto["why"].get((str(r["id"]), kind)) if meth == "Auto Model" else None,
                        "Why All": auto.get("why_all", {}).get((str(r["id"]), kind)) if meth == "Auto Model" else None,
                    })

    picks = pd.DataFrame(rows)
    factors = pd.DataFrame(factor_rows)
    weights = weight_table(weights_latest, settings)
    print_records(picks)
    return {"method_picks": picks, "method_factors": factors, "method_weights": weights,
            "team_spots": spot_table(auto.get("team_spots")),
            "player_notes": note_table(auto.get("player_notes")),
            "auto_factors": auto["factors"], "auto_summary": auto["summary"]}


def spot_table(spots):
    """What each team tends to do in the spot it's in, for recent and upcoming games (notes on the site)."""
    return pd.DataFrame([{"GameID": i, "Plays": v["note_plays"], "Covers": v["note_covers"],
                          "Plays Net": round(v["plays"], 2), "Covers Net": round(v["covers"], 2)} for i, v in (spots or {}).items()
                         if v["note_plays"] or v["note_covers"]], columns=["GameID", "Plays", "Covers", "Plays Net", "Covers Net"])


def note_table(notes):
    """Rotation players who sat out each team's last game, for recent and upcoming games (players.py)."""
    return pd.DataFrame([{"GameID": i, "Home": v["home"], "Away": v["away"]} for i, v in (notes or {}).items()],
                        columns=["GameID", "Home", "Away"])


def weight_table(wl, settings):
    rows = []
    for kind in ("spread", "total"):
        w = wl.get(kind)
        if not w:
            continue
        mt, tr = w.get("Model + Trends"), w.get("Trends")
        rows.append({"Kind": kind.title(), "Factor": "model_gap", "Label": "Model disagreement with the line (full gap)",
                     "Model": w["Model"][0] * PP_PER_LOGIT if "Model" in w else None,
                     "Model + Trends": mt[0] * PP_PER_LOGIT if mt else None, "Trends": None,
                     "Torvik": w["Torvik"][0] * PP_PER_LOGIT if "Torvik" in w else None,
                     "Manual": None, "As Of": w["date"], "Games": w["n"]})
        for j, (f, label) in enumerate(FACTORS[kind]):
            rows.append({"Kind": kind.title(), "Factor": f, "Label": label, "Model": None,
                         "Model + Trends": mt[1 + j] * PP_PER_LOGIT if mt else None,
                         "Trends": tr[j] * PP_PER_LOGIT if tr else None, "Torvik": None,
                         "Manual": settings[kind].get(f), "As Of": w["date"], "Games": w["n"]})
    df = pd.DataFrame(rows)
    for c in ["Model", "Model + Trends", "Trends", "Torvik"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(2)
    df["Mode"] = settings["mode"]
    return df


def print_records(picks):
    if not len(picks):
        print("  no method picks yet (needs more finished games)")
        return
    graded = picks[(picks["Tier"] != "") & picks["Result"].isin(["W", "L", "P"])]
    print("  records (picks that cleared the bar, graded at the closing line):")
    for meth in METHODS:
        for kind in ("Spread", "Total"):
            g = graded[(graded["Method"] == meth) & (graded["Type"] == kind)]
            w, l = (g["Result"] == "W").sum(), (g["Result"] == "L").sum()
            print(f"    {meth:15} {kind:6} {w:>4}-{l:<4} units {g['Units'].sum():+.1f}")
