"""
Team situations: what each team does in particular spots, learned team by team.

For every team and every spot below it keeps two running averages, in points:
  plays   how much better or worse the team did than its own stats said it should
  covers  how far it finished from the betting line
Each is measured against the team's own overall average, so "good as an underdog" means better
than that team usually is, not just that it's a good team. Recent games count more, half of last
season's evidence carries over, and every number is pulled hard toward zero until the team has
been in that spot often enough to trust it. A game only ever uses games played BEFORE its day.

The Auto Model and Trends decide for themselves how much to believe these numbers, and which way.
(Covering in a spot hasn't tended to repeat; if the line over-corrects for it, the weight goes negative.)
"""
import numpy as np
import pandas as pd

from . import travel

SPOT_PRIOR = 30        # games' worth of "nothing special in this spot" evidence
TEAM_PRIOR = 20        # same, for a team's overall average
HALF_LIFE = 40         # a team's games; this many games back counts half
CARRY = 0.5            # share of last season's evidence kept
CAP = 20.0             # one blowout can't count for more than this
MIN_GAMES = 2          # both teams need this many games before a result says much about their stats
SHOW_GAMES, SHOW_PTS = 4, 0.3    # a spot is listed on the site once it has this much behind it
# An opponent counts as high or low in a stat when it's this many standard deviations off average.
STYLE_SD = 0.7
STYLES = [  # (box score stat, offense or defense profile, label when high, label when low)
    ("pace", "O", "against fast teams", "against slow teams"),
    ("threePointFieldGoals_attempted", "O", "against teams that shoot a lot of 3s", "against teams that shoot few 3s"),
    ("rebounds_offensive", "O", "against strong offensive rebounding teams", "against weak offensive rebounding teams"),
    ("rating", "O", "against good offenses", "against poor offenses"),
    ("rating", "D", "against poor defenses", "against good defenses"),
]


def last_margins(G):
    """Each side's margin in its previous game this season (nan if none)."""
    out, prev = np.full((len(G), 2), np.nan), {}
    H, A, S = G["home"].to_numpy(), G["away"].to_numpy(), G["season"].to_numpy()
    m, fin, dates = (G["hp"] - G["ap"]).to_numpy(float), G["final"].to_numpy(bool), G["date"].to_numpy()
    for d in pd.unique(dates):
        idx = np.flatnonzero(dates == d)
        for i in idx:
            out[i] = prev.get((H[i], S[i]), np.nan), prev.get((A[i], S[i]), np.nan)
        for i in idx:
            if fin[i] and np.isfinite(m[i]):
                prev[(H[i], S[i])], prev[(A[i], S[i])] = m[i], -m[i]
    return out


def spots(G, P):
    """[home side, away side], each {spot label: True/False per game}. All known before tip-off."""
    line, neu = G["home_spread"].to_numpy(float), G["neutral"].to_numpy(bool)
    mi = np.array([travel.miles(a, h, n) or 0.0 for a, h, n in zip(G["away"], G["home"], neu)])
    prev, rest = last_margins(G), (P["RH"], P["RA"])
    ix = {s: j for j, s in enumerate(P["names"])}
    sides = []
    with np.errstate(invalid="ignore"):
        for c in (0, 1):
            o, tl = 1 - c, line if c == 0 else -line
            F = {
                "at home": (c == 0) & ~neu, "on the road": (c == 1) & ~neu, "at neutral sites": neu,
                "as a favorite of 4+": tl <= -4, "as a favorite of 10+": tl <= -10,
                "as an underdog of 4+": tl >= 4, "as an underdog of 10+": tl >= 10, "in close-line games": np.abs(tl) < 4,
                "on 2 or fewer days off": rest[c] <= 2, "on 6+ days off": rest[c] >= 6,
                "with more rest than its opponent": rest[c] - rest[o] >= 2,
                "with less rest than its opponent": rest[c] - rest[o] <= -2,
                "on trips of 600+ miles": (c == 1) & (mi >= 600),
                "after a loss": prev[:, c] < 0, "after a win": prev[:, c] > 0,
                "after a loss by 15+": prev[:, c] <= -15, "after a close game": np.abs(prev[:, c]) <= 5,
            }
            for stat, unit, high, low in STYLES:
                if stat not in ix:
                    continue
                dev = P[("H" if o == 0 else "A") + unit][:, ix[stat]] - P["LG"][:, ix[stat]]
                sd = np.nanstd(dev) or 1.0
                F[high], F[low] = dev >= STYLE_SD * sd, dev <= -STYLE_SD * sd
            sides.append(F)
    return sides


def learn(G, sides, target, flip):
    """Walk forward through the season. Returns per game, spot and side: the team's shrunk average
    in points, and how many games are behind it. flip: the away team's result is minus the home team's."""
    names = list(sides[0])
    n, k = len(G), len(names)
    f = [np.stack([s[x] for x in names], 1) for s in sides]
    H, A = G["home"].to_numpy(), G["away"].to_numpy()
    season, dates, fin = G["season"].to_numpy(), G["date"].to_numpy(), G["final"].to_numpy(bool)
    est, cnt = np.zeros((n, k, 2)), np.zeros((n, k, 2))
    teams, now, decay = {}, None, 0.5 ** (1 / HALF_LIFE)
    i = 0
    while i < n:
        j = i
        while j < n and dates[j] == dates[i]:
            j += 1
        if now is not None and season[i] != now:
            for v in teams.values():
                v *= CARRY
        now = season[i]
        for g in range(i, j):                                    # 1) read, before the day's games
            for c, t in enumerate((H[g], A[g])):
                v = teams.get(t)
                if v is not None:
                    base = v[-1, 0] / (v[-1, 1] + TEAM_PRIOR)
                    e = (v[:-1, 0] - v[:-1, 1] * base) / (v[:-1, 1] + SPOT_PRIOR)
                    est[g, :, c], cnt[g, :, c] = np.where(f[c][g], e, 0.0), np.where(f[c][g], v[:-1, 1], 0.0)
        for g in range(i, j):                                    # 2) then learn from them
            if not fin[g] or not np.isfinite(target[g]):
                continue
            for c, t in enumerate((H[g], A[g])):
                v = teams.setdefault(t, np.zeros((k + 1, 2)))
                v *= decay
                m = np.r_[f[c][g], True]
                v[m, 0] += np.clip(-target[g] if flip and c else target[g], -CAP, CAP)
                v[m, 1] += 1
        i = j
    return est, cnt


def build(G, P, proj_margin, proj_total):
    """Features (points, + = helps the home team / the over) and the notes the site shows.
    G must be sorted by date."""
    margin, total = (G["hp"] - G["ap"]).to_numpy(float), (G["hp"] + G["ap"]).to_numpy(float)
    neu = G["neutral"].to_numpy(bool)
    enough = np.minimum(np.nan_to_num(P["NH"]), np.nan_to_num(P["NA"])) >= MIN_GAMES
    dates = pd.Series(G["date"].to_numpy())

    def so_far(x, use):
        """Average of x over earlier days only (the league's home edge, or its scoring lean)."""
        s = pd.DataFrame({"d": dates, "x": np.where(use, x, 0.0), "n": use.astype(float)}).groupby("d")[["x", "n"]].sum()
        c = s.cumsum().shift(1).fillna(0.0)
        return dates.map(c["x"] / (c["n"] + 50)).to_numpy(float)

    r = margin - proj_margin
    ok = enough & np.isfinite(r)
    plays = np.where(ok, r - np.where(neu, 0.0, so_far(np.nan_to_num(r), ok & ~neu)), np.nan)
    rt = total - proj_total
    okt = enough & np.isfinite(rt)
    scoring = np.where(okt, rt - so_far(np.nan_to_num(rt), okt), np.nan)
    covers = margin + G["home_spread"].to_numpy(float)

    sides = spots(G, P)
    names = list(sides[0])
    ep, n_play = learn(G, sides, plays, True)
    ec, n_cover = learn(G, sides, covers, True)
    es, _ = learn(G, sides, scoring, False)
    feats = {
        "tms_plays": ep[:, :, 0].sum(1) - ep[:, :, 1].sum(1),
        "tms_covers": ec[:, :, 0].sum(1) - ec[:, :, 1].sum(1),
        "tms_scoring": es.sum((1, 2)),
    }
    return {"features": feats, "names": names, "plays": (ep, n_play), "covers": (ec, n_cover)}


def facts(S, g, which):
    """Every spot with enough behind it in game g, biggest first: "H:-1.1:after a win;A:0.4:on the road".
    H/A = home or away team; points better (+) or worse (-) than that team usually is.
    which: plays (against its own stats) or covers (against the betting line)."""
    est, cnt = S[which]
    out = [(est[g, j, c], "HA"[c], S["names"][j]) for c in (0, 1) for j in range(len(S["names"]))
           if abs(est[g, j, c]) >= SHOW_PTS and cnt[g, j, c] >= SHOW_GAMES]
    return ";".join(f"{side}:{v:.1f}:{name}" for v, side, name in sorted(out, key=lambda t: -abs(t[0])))
