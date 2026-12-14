"""Saved projections and how they did (replaces the old Google Sheets snapshots).

The refresh workflow calls `snapshot()` for every upcoming game in the window; the latest snapshot
before a game starts is the one graded. `grade()` joins finished games' box scores. Both files live
under data/history/ and travel in the data release, so the History page needs no credentials.

    data/history/games.parquet     one row per (game, snapshot): teams, projected scores/total/win prob, the
                                   balanced spread / total lines, each side's active ids, starting goalie and
                                   override summary (for the Game page's Line history)
    data/history/players.parquet   one row per (game, snapshot, player, stat): mean, P(X>=k) k=1..6, line
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from pll import fits
from pll import live as L
from pll import model as M
from pll import pricing as PR

ROOT = Path(__file__).resolve().parents[1]
HIST = Path(os.environ.get("PLL_HISTORY_DIR", ROOT / "data" / "history"))
GAMES, PLAYERS = HIST / "games.parquet", HIST / "players.parquet"
STATS = ["points", "goals", "assists", "shots", "shots_on_goal", "two_point_goals", "ground_balls",
         "caused_turnovers", "saves", "faceoffs_won"]
KMAX = 6
LADMAX = 30          # full ladder saved (P(X>=k), k=1..30) so every line can be graded


def _append(path: Path, new: pd.DataFrame) -> None:
    HIST.mkdir(parents=True, exist_ok=True)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
    new.to_parquet(path, index=False)


def lineup_fields(lu: L.Lineup, gp, side: str) -> dict:
    """What a snapshot keeps about one side's lineup: active ids, starting goalie (the model's pick when none is
    set) and a JSON summary of saved overrides (ratings, team ratings, positions, goalie)."""
    g = [p.player_id for p in gp.players if p.team_id == lu.team_id and p.pos == "G"]
    ov = {}
    if lu.source == "override":
        ov = {k: v for k, v in (("ratings", lu.ratings), ("team", lu.team), ("positions", lu.positions),
                                ("goalie", lu.goalie), ("adj", lu.adj)) if v}
    return {f"{side}_players": json.dumps(list(lu.players)), f"{side}_goalie": g[0] if g else (lu.goalie or ""),
            f"{side}_ov": json.dumps(ov, sort_keys=True, default=str)}


def game_lines(sh, sa, mu_h: float, mu_a: float) -> dict:
    """Balanced total and favourite spread (half-point lines) with their true probabilities, from the sims."""
    sh, sa = np.asarray(sh, int), np.asarray(sa, int)
    tot, mar = sh + sa, sh - sa
    total = float(np.floor(np.median(tot)) + 0.5)
    fm = mar if mu_h >= mu_a else -mar
    spread = max(1.5, float(np.floor(np.median(fm)) + 0.5)) if np.median(fm) > 1 else 1.5
    return dict(total_line=total, p_over=float((tot > total).mean()), fav=("home" if mu_h >= mu_a else "away"),
                spread=spread, p_fav_cover=float((fm > spread).mean()))


def snapshot(days: int = 8, n_sims: int = 10000, today: dt.date | None = None, hours: float | None = None) -> int:
    """Project every unplayed game in the next `days` days (or, with `hours`, only games starting within that many
    hours: the near-game freeze) with its current default/override lineup. The last snapshot before a game starts
    is the one graded."""
    up = L.upcoming(days, today)
    if hours is not None and not up.empty:
        now = pd.Timestamp.now(tz="UTC")
        st_ = pd.to_datetime(up.start, utc=True)
        up = up[(st_ > now) & (st_ <= now + pd.Timedelta(hours=hours))]
    if up.empty:
        print("history: no upcoming games")
        return 0
    taken = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    data = M.load_data()
    fits.clear()
    gr, pr = [], []
    for g in up.itertuples():
        m = fits.get(g.date, data, n_sims)     # fits and saves the date once (the app loads the saved fit)
        h = L.lineup(m, g.game_id, g.home_team_id, g.date)
        a = L.lineup(m, g.game_id, g.away_team_id, g.date)
        gp = L.project(m, h, a, g.date, playoff=g.competition_type == "post")
        mins = round((pd.Timestamp(g.start).tz_convert("UTC") - pd.Timestamp(taken)).total_seconds() / 60) \
            if pd.Timestamp(g.start).tzinfo else None
        gr.append(dict(game_id=g.game_id, taken_at=taken, minutes_before=mins, date=g.date, start=g.start, home=g.home_team_id,
                       away=g.away_team_id, proj_home=gp.home_scores, proj_away=gp.away_scores, proj_total=gp.total,
                       p_home=gp.home_win_prob, home_source=h.source, away_source=a.source,
                       **game_lines(gp.sims_home, gp.sims_away, gp.home_scores, gp.away_scores),
                       **lineup_fields(h, gp, "home"), **lineup_fields(a, gp, "away")))
        nm = L.names(m)
        for p in gp.players:
            for s in STATS:
                d = p.dist.get(s)
                if d is None:
                    continue
                lad = PR.ladder(d, KMAX)
                r = dict(game_id=g.game_id, taken_at=taken, player_id=p.player_id, name=nm.get(p.player_id, p.name),
                         team_id=p.team_id, pos=p.pos, stat=s, mean=float(p.mean[s]),
                         line=PR.balanced_line(PR.ladder(d, PR.ladder_len(d))))
                r.update({f"ge{k}": lad[k - 1] for k in range(1, KMAX + 1)})
                r["ladder"] = [float(x) for x in PR.ladder(d, max(LADMAX, PR.ladder_len(d)))]
                lu_ = h if p.team_id == g.home_team_id else a
                r["player_ov"] = bool(lu_.source == "override" and (p.player_id in (lu_.adj or {})
                                                                      or p.player_id in (lu_.ratings or {})))
                pr.append(r)
    _append(GAMES, pd.DataFrame(gr))
    _append(PLAYERS, pd.DataFrame(pr))
    print(f"history: saved {len(gr)} games, {len(pr)} player-stat rows ({taken})")
    return len(gr)


def game_snapshots(game_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every saved snapshot of one game, oldest first (games), and their player rows (mean per stat)."""
    if not GAMES.exists():
        return pd.DataFrame(), pd.DataFrame()
    g = pd.read_parquet(GAMES)
    g = g[g.game_id == game_id].sort_values("taken_at").drop_duplicates("taken_at", keep="last")
    if g.empty or not PLAYERS.exists():
        return g, pd.DataFrame()
    p = pd.read_parquet(PLAYERS, columns=["game_id", "taken_at", "player_id", "name", "team_id", "pos", "stat", "mean"],
                        filters=[("game_id", "==", game_id)])
    return g.reset_index(drop=True), p


def _ids(v) -> list:
    try:
        return list(json.loads(v)) if isinstance(v, str) and v else []
    except ValueError:
        return []


def _ov(v) -> dict:
    try:
        return json.loads(v) if isinstance(v, str) and v else {}
    except ValueError:
        return {}


def diffs(prev: pd.Series, cur: pd.Series, players: pd.DataFrame, names: dict | None = None,
          n_moves: int = 3) -> list[str]:
    """Plain-language changes between two consecutive snapshots of a game."""
    names = dict(names or {})
    if len(players):
        names |= players.drop_duplicates("player_id").set_index("player_id").name.to_dict()
    nm = lambda p: names.get(p, p)   # noqa: E731
    out = []
    for side in ("away", "home"):
        team = cur[side]
        a, b = _ids(prev.get(f"{side}_players")), _ids(cur.get(f"{side}_players"))
        if a and b:
            inn, outp = [p for p in b if p not in a], [p for p in a if p not in b]
            if inn:
                out.append(f"{team} in: " + ", ".join(nm(p) for p in inn))
            if outp:
                out.append(f"{team} out: " + ", ".join(nm(p) for p in outp))
        g0, g1 = prev.get(f"{side}_goalie"), cur.get(f"{side}_goalie")
        if isinstance(g0, str) and isinstance(g1, str) and g0 and g1 and g0 != g1:
            out.append(f"{team} goalie: {nm(g0)} → {nm(g1)}")
        if prev.get(f"{side}_source") != cur.get(f"{side}_source"):
            out.append(f"{team} lineup source: {prev.get(f'{side}_source')} → {cur.get(f'{side}_source')}")
        o0, o1 = _ov(prev.get(f"{side}_ov")), _ov(cur.get(f"{side}_ov"))
        if o0 != o1:
            bits = []
            for k in sorted(set(o0) | set(o1)):
                if o0.get(k) == o1.get(k):
                    continue
                if k == "ratings":
                    r0, r1 = o0.get(k) or {}, o1.get(k) or {}
                    for p in sorted(set(r0) | set(r1)):
                        if r0.get(p) != r1.get(p):
                            bits.append(f"{nm(p)} ratings " + ("cleared" if p not in r1 else
                                        ", ".join(f"{a_} {v:.3g}" for a_, v in r1[p].items())))
                elif k == "team":
                    t1 = o1.get(k) or {}
                    bits.append("team ratings " + (", ".join(f"{a_} {v:.2f}" for a_, v in t1.items()) or "cleared"))
                elif k == "positions":
                    p1 = o1.get(k) or {}
                    bits.append("positions " + (", ".join(f"{nm(p)} {v}" for p, v in p1.items()) or "back to usual"))
                elif k == "goalie":
                    bits.append(f"goalie set to {nm(o1[k])}" if o1.get(k) else "goalie back to the model's pick")
                else:
                    bits.append(f"{k} changed")
            out.append(f"{team} overrides: " + "; ".join(bits) if bits else f"{team} overrides changed")
    if len(players) and {"taken_at", "stat"} <= set(players.columns):
        pts = players[players.stat == "points"]
        a = pts[pts.taken_at == prev.taken_at].set_index("player_id")["mean"]
        b = pts[pts.taken_at == cur.taken_at].set_index("player_id")["mean"]
        d = (b - a).dropna()
        d = d[d.abs() >= 0.15].sort_values(key=abs, ascending=False).head(n_moves)
        if len(d):
            out.append("Biggest moves (points): " + ", ".join(f"{nm(p)} {a[p]:.2f} → {b[p]:.2f}" for p in d.index))
    return out


def latest_pregame() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last snapshot taken before each game started."""
    if not GAMES.exists():
        return pd.DataFrame(), pd.DataFrame()
    g = pd.read_parquet(GAMES)
    g = g[pd.to_datetime(g.taken_at, utc=True) < pd.to_datetime(g.start, utc=True)]
    g = g.sort_values("taken_at").groupby("game_id").tail(1)
    p = pd.read_parquet(PLAYERS).merge(g[["game_id", "taken_at"]], on=["game_id", "taken_at"])
    return g, p


def lines(g: pd.DataFrame | None = None, p: pd.DataFrame | None = None) -> pd.DataFrame:
    """Graded pre-game props, one row per priced line (each stat's balanced line and every rung priced 3-97%):
    date, game_id, player, Player, Team, Opp, Pos, stat, line, balanced, p_over, actual, over, minutes_before,
    player_ov, team_ov. The layout the Prop grading tab reads."""
    if g is None:
        g, p = graded()
    if g is None or g.empty or p is None or p.empty:
        return pd.DataFrame()
    gi = g.set_index("game_id")
    rows = []
    for r in p.itertuples(index=False):
        lad = list(r.ladder) if hasattr(r, "ladder") and r.ladder is not None and len(r.ladder) else \
            [getattr(r, f"ge{k}") for k in range(1, KMAX + 1)]
        home = gi.home.get(r.game_id)
        team_ov = (gi.home_source.get(r.game_id) if r.team_id == home else gi.away_source.get(r.game_id)) == "override"
        base = dict(date=gi.date.get(r.game_id), game_id=r.game_id, player=r.player_id, Player=r.name, Team=r.team_id,
                    Opp=gi.away.get(r.game_id) if r.team_id == home else home, Pos=r.pos, stat=r.stat, mean=r.mean,
                    actual=float(r.actual), minutes_before=gi.minutes_before.get(r.game_id) if "minutes_before" in gi else None,
                    player_ov=bool(getattr(r, "player_ov", False) or False), team_ov=bool(team_ov))
        for k in range(1, len(lad) + 1):
            pk = float(lad[k - 1])
            bal = abs((k - .5) - r.line) < 1e-9
            if not bal and not (.03 < pk < .97):
                continue
            rows.append({**base, "line": k - .5, "balanced": bal, "p_over": pk, "over": int(r.actual >= k)})
    return pd.DataFrame(rows)


def graded() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pre-game snapshots joined to final results (games) and box scores (players)."""
    g, p = latest_pregame()
    if g.empty:
        return g, p
    s = L.schedule()
    s = s[s.final][["game_id", "home_score", "away_score"]]
    g = g.merge(s, on="game_id")
    g["home_win"] = (g.home_score > g.away_score).astype(int)
    g["total"] = g.home_score + g.away_score
    _, _, P = M.load_data()
    box = P[["game_id", "player_id"] + STATS].melt(["game_id", "player_id"], var_name="stat", value_name="actual")
    p = p.merge(box.dropna(), on=["game_id", "player_id", "stat"])
    p["over"] = (p.actual > p.line).astype(int)
    def _pov(r):
        k = int(np.floor(r["line"])) + 1
        lad = r.get("ladder")
        if lad is not None and len(lad) >= k:
            return float(lad[k - 1])
        return r.get(f"ge{k}", np.nan) if k <= KMAX else np.nan
    p["p_over"] = [_pov(r) for r in p.to_dict("records")]
    return g, p
