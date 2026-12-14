"""Per-simulation game draws: quarter and half scores, first / last goal, and same-game parlay pricing.

Everything here is read off one game simulation (pll/model.py), so a parlay's legs are priced on the same
simulated games and their correlation comes for free: the joint TRUE probability is the share of simulations
in which every leg wins.

Quarter split. Each simulated team score (regulation part; an overtime winner is one extra goal, kept apart)
is turned into goal events: the team's simulated two-point goals (players' draws, capped by the score) plus
one-point goals for the rest. Each event gets a quarter from the league's historical quarter shares of goals
(play-by-play 2021 on, regulation only) and a random time inside it, so the events can be ordered: first goal =
the earliest, last goal = the overtime winner if there is one, else the latest. The scorer of a team's goal is
drawn in proportion to its players' simulated goals in that simulation (their goal share when nobody did),
so a first-goal-scorer price can't disagree with the player's goals prop.
"""
from __future__ import annotations

import zlib
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from pll import model as M

DEFAULT_Q = np.array([0.262, 0.250, 0.255, 0.233])
# stats kept per player and simulation (int8): enough for every player-prop leg and the correlations view
DRAW_STATS = ("points", "goals", "assists", "two_point_goals", "shots", "shots_on_goal", "ground_balls",
              "caused_turnovers", "turnovers", "saves", "faceoffs_won")
_Q: dict = {}


def quarter_shares() -> np.ndarray:
    """League share of regulation goals scored in each quarter (play-by-play), Q1..Q4."""
    f = M.DATA / "pbp_shots.parquet"
    t = f.stat().st_mtime if f.exists() else 0.0
    if _Q.get("t") == t:
        return _Q["q"]
    q = DEFAULT_Q
    try:
        s = pd.read_parquet(f, columns=["period", "is_goal"])
        s = s[s.is_goal.astype(bool) & s.period.between(1, 4)]
        if len(s) > 500:
            c = s.period.value_counts().reindex([1, 2, 3, 4], fill_value=0).to_numpy(float)
            q = c / c.sum()
    except Exception:   # noqa: BLE001 - no play-by-play: league-typical shares
        pass
    _Q.update(t=t, q=q)
    return q


def _team_events(reg: np.ndarray, two: np.ndarray, qcum: np.ndarray, rng):
    """reg: (n,) regulation points; two: (n,) simulated two-point goals. Returns (pts (n,K), quarter (n,K),
    time key (n,K)) with pts 0 for padding."""
    n2 = np.minimum(two.astype(int), reg.astype(int) // 2)
    n1 = reg.astype(int) - 2 * n2
    ne = n1 + n2
    K = max(int(ne.max()) if len(ne) else 0, 1)
    j = np.arange(K)[None, :]
    pts = np.where(j < n2[:, None], 2, np.where(j < ne[:, None], 1, 0)).astype(np.int8)
    u = rng.random((len(reg), K))
    qtr = np.searchsorted(qcum, u, side="right").clip(0, 3)
    key = qtr + rng.random((len(reg), K))
    key = np.where(pts > 0, key, np.inf)
    return pts, qtr, key


def _pick(weights: np.ndarray, fallback: np.ndarray, rows: np.ndarray, rng) -> np.ndarray:
    """For each selected row, a column index drawn ∝ weights[row] (fallback weights when the row is all 0)."""
    if weights.shape[1] == 0:
        return np.full(len(rows), -1, dtype=np.int16)
    w = weights[rows].astype(float)
    empty = w.sum(1) <= 0
    w[empty] = fallback
    w = w / w.sum(1, keepdims=True)
    c = np.cumsum(w, 1)
    u = rng.random(len(rows))[:, None]
    return (u > c).sum(1).clip(0, weights.shape[1] - 1).astype(np.int16)


def derive(gp: M.GameProjection) -> dict:
    """Quarter scores, OT flag, first / last goal team and scorer for every simulation of `gp`.

    Returns q_home, q_away (n, 4) int8 regulation points per quarter; ot (n,) bool; ot_home (n,) bool (home
    scored the OT winner); first_team / last_team (n,) int8: 0 home, 1 away, -1 no goal; first_scorer /
    last_scorer (n,) int16 index into `pids` (-1 none); pids: player ids in that index."""
    sh, sa = np.asarray(gp.sims_home, float), np.asarray(gp.sims_away, float)
    n = len(sh)
    ot = np.asarray(gp.sims_ot, bool) if gp.sims_ot is not None else np.zeros(n, bool)
    ot_home = ot & (sh > sa)
    reg_h, reg_a = sh - (ot & (sh > sa)), sa - (ot & (sa > sh))
    rng = np.random.default_rng([7, zlib.crc32(f"{gp.home}|{gp.away}|{gp.date}|{n}".encode())])
    qcum = np.cumsum(quarter_shares())[:-1]
    out: Dict[str, object] = {}
    sk = {t: [p for p in gp.players if p.team_id == t and "goals" in p.dist] for t in (gp.home, gp.away)}
    pids = [p.player_id for t in (gp.home, gp.away) for p in sk[t]]
    off = {gp.home: 0, gp.away: len(sk[gp.home])}
    ev = {}
    for t, reg in ((gp.home, reg_h), (gp.away, reg_a)):
        two = sum((p.dist.get("two_point_goals", np.zeros(n)) for p in sk[t]), np.zeros(n))
        pts, qtr, key = _team_events(reg, two, qcum, rng)
        q = np.stack([(pts * (qtr == k)).sum(1) for k in range(4)], 1).astype(np.int8)
        out["q_home" if t == gp.home else "q_away"] = q
        ev[t] = key.min(1), key.max(1, initial=-np.inf, where=np.isfinite(key))
    fh, fa = ev[gp.home][0], ev[gp.away][0]
    lh, la = ev[gp.home][1], ev[gp.away][1]
    first = np.where(np.isinf(fh) & np.isinf(fa), -1, np.where(fh <= fa, 0, 1)).astype(np.int8)
    last = np.where(np.isinf(lh) & np.isinf(la), -1, np.where(lh >= la, 0, 1)).astype(np.int8)
    last = np.where(ot, np.where(ot_home, 0, 1), last).astype(np.int8)
    for name, team_arr in (("first", first), ("last", last)):
        sc = np.full(n, -1, dtype=np.int16)
        for side, t in ((0, gp.home), (1, gp.away)):
            rows = np.flatnonzero(team_arr == side)
            if not len(rows) or not sk[t]:
                continue
            G = np.stack([p.dist["goals"] for p in sk[t]], 1)
            share = np.array([max(p.mean.get("goals", 0.0), 1e-6) for p in sk[t]])
            sc[rows] = _pick(G, share, rows, rng) + off[t]
        out[f"{name}_team"], out[f"{name}_scorer"] = team_arr, sc
    out.update(ot=ot, ot_home=ot_home, pids=pids)
    return out


def player_draws(gp: M.GameProjection) -> dict:
    """{"pids": [...], "teams": [...], stat: {"rows": {pid: row}, "a": (rows, n) int8}} for each DRAW_STATS stat,
    holding only the players simulated for it (saves: the goalies, faceoffs: the specialists): ~3 MB a game at
    10,000 simulations."""
    pl = gp.players
    out = {"pids": [p.player_id for p in pl], "teams": [p.team_id for p in pl]}
    for s in DRAW_STATS:
        has = [p for p in pl if s in p.dist]
        if has:
            out[s] = {"rows": {p.player_id: i for i, p in enumerate(has)},
                      "a": np.stack([np.clip(p.dist[s], 0, 127).astype(np.int8) for p in has])}
    return out


def draw(pdraw: dict, pid: str, stat: str) -> Optional[np.ndarray]:
    """One player's simulated values of `stat` (None when he wasn't simulated for it)."""
    x = pdraw.get(stat)
    if not x or pid not in x["rows"]:
        return None
    return x["a"][x["rows"][pid]].astype(int)


def draws_nbytes(pdraw: dict) -> int:
    return sum(v["a"].nbytes for v in pdraw.values() if isinstance(v, dict) and "a" in v)


# ---------------------------------------------------------------- markets off the draws

PERIODS = {"Q1": (0,), "Q2": (1,), "Q3": (2,), "Q4": (3,), "1st half": (0, 1), "2nd half": (2, 3)}


def period_scores(d: dict, period: str) -> tuple[np.ndarray, np.ndarray]:
    ix = list(PERIODS[period])
    return d["q_home"][:, ix].sum(1).astype(int), d["q_away"][:, ix].sum(1).astype(int)


def period_markets(d: dict, period: str) -> dict:
    """3-way moneyline (home / tie / away), balanced spread and total for a quarter or half."""
    h, a = period_scores(d, period)
    tot, mar = h + a, h - a
    total = float(np.floor(np.median(tot)) + 0.5)
    fav_home = h.mean() >= a.mean()
    fm = mar if fav_home else -mar
    spread = 0.5 if np.median(fm) <= 0.5 else float(np.floor(np.median(fm)) + 0.5)
    return dict(p_home=float((mar > 0).mean()), p_tie=float((mar == 0).mean()), p_away=float((mar < 0).mean()),
                mu_h=float(h.mean()), mu_a=float(a.mean()), total=total, p_over=float((tot > total).mean()),
                fav_home=bool(fav_home), spread=spread, p_fav_cover=float((fm > spread).mean()))


def scorer_table(d: dict, which: str, names: dict, teams: dict) -> pd.DataFrame:
    """P(player scores the first / last goal) for every player, plus 'No goal'."""
    sc = d[f"{which}_scorer"]
    n = len(sc)
    cnt = np.bincount(sc[sc >= 0].astype(int), minlength=len(d["pids"])) / n
    t = pd.DataFrame({"player_id": d["pids"], "p": cnt})
    t["Player"] = t.player_id.map(lambda p: names.get(p, p))
    t["Team"] = t.player_id.map(teams)
    return t.sort_values("p", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- parlay legs
#
# A leg is a dict: {"kind": ..., plus fields}; mask() returns the simulations in which it wins.
#   moneyline  team                         spread  team, line (e.g. -1.5 = wins by 2+)
#   total      side (over/under), line      team_total  team, side, line
#   period     period, market (moneyline/spread/total), pick (team / "Tie" / over / under), line
#   prop       player, stat, side, line     first_scorer / last_scorer  player
#   first_team team

def leg_mask(leg: dict, sh: np.ndarray, sa: np.ndarray, home: str, d: dict, pdraw: dict) -> np.ndarray:
    k = leg["kind"]
    sh, sa = sh.astype(int), sa.astype(int)
    if k == "moneyline":
        return sh > sa if leg["team"] == home else sa > sh
    if k == "spread":
        m = (sh - sa) if leg["team"] == home else (sa - sh)
        return m + float(leg["line"]) > 0
    if k == "total":
        return (sh + sa > leg["line"]) if leg["side"] == "over" else (sh + sa < leg["line"])
    if k == "team_total":
        s = sh if leg["team"] == home else sa
        return (s > leg["line"]) if leg["side"] == "over" else (s < leg["line"])
    if k == "period":
        h, a = period_scores(d, leg["period"])
        mk, pick = leg["market"], leg["pick"]
        if mk == "moneyline":
            return h == a if pick == "Tie" else ((h > a) if pick == home else (a > h))
        if mk == "spread":
            m = (h - a) if pick == home else (a - h)
            return m + float(leg["line"]) > 0
        return (h + a > leg["line"]) if pick == "over" else (h + a < leg["line"])
    if k == "first_team":
        return d["first_team"] == (0 if leg["team"] == home else 1)
    if k in ("first_scorer", "last_scorer"):
        pids = d["pids"]
        if leg["player"] not in pids:
            return np.zeros(len(sh), bool)
        return d[f"{k.split('_')[0]}_scorer"] == pids.index(leg["player"])
    if k == "prop":
        v = draw(pdraw, leg["player"], leg["stat"])
        if v is None:
            return np.zeros(len(sh), bool)
        return (v > leg["line"]) if leg["side"] == "over" else (v < leg["line"])
    raise ValueError(f"unknown leg {k}")


def price(legs: List[dict], sh, sa, home: str, d: dict, pdraw: dict) -> dict:
    """Joint TRUE probability (share of simulations where every leg wins), each leg's own probability, the
    independent product and the correlation effect (joint / product)."""
    masks = [leg_mask(l_, sh, sa, home, d, pdraw) for l_ in legs]
    each = [float(m.mean()) for m in masks]
    joint = float(np.logical_and.reduce(masks).mean()) if masks else float("nan")
    indep = float(np.prod(each)) if each else float("nan")
    return dict(each=each, joint=joint, indep=indep, lift=joint / indep if indep > 0 else float("nan"),
                n=len(sh), hits=int(round(joint * len(sh))))


def correlations(pdraw: dict, sh, sa, home: str, names: dict, key: List[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Key players' points against their team's result and the game total, and pairwise points correlations."""
    sh, sa = np.asarray(sh, int), np.asarray(sa, int)
    rows, series = [], {}
    tot = sh + sa
    tline = float(np.floor(np.median(tot)) + 0.5)
    for pid in key:
        v = draw(pdraw, pid, "points")
        if v is None or pid not in pdraw["pids"]:
            continue
        v = v.astype(float)
        team = pdraw["teams"][pdraw["pids"].index(pid)]
        win = (sh > sa) if team == home else (sa > sh)
        own = sh if team == home else sa
        lad = [(v >= k).mean() for k in range(1, 15)]
        line = float(np.argmin(np.abs(np.array(lad) - 0.5)) + 0.5)
        over = v > line
        nm = names.get(pid, pid)
        series[nm] = v
        rows.append({"Player": nm, "Team": team, "Proj PTS": v.mean(), "Line": line, "Over": over.mean(),
                     "Over if team wins": over[win].mean() if win.any() else np.nan,
                     "Over if team loses": over[~win].mean() if (~win).any() else np.nan,
                     f"Over if game o{tline:g}": over[tot > tline].mean() if (tot > tline).any() else np.nan,
                     "Corr w/ team goals": float(np.corrcoef(v, own)[0, 1]) if v.std() > 0 and own.std() > 0 else np.nan})
    mat = pd.DataFrame(series).corr() if len(series) > 1 else pd.DataFrame()
    return pd.DataFrame(rows), mat
