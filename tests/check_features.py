"""AppTest checks for the Projections app's game-day features: same-game parlay, quarters / scorers, line history
(two saved snapshots in a temp history dir), Results, Player splits, backtest lineup modes, prop grading, the
'Finished games use' switch and the Lineups overview.   python tests/check_features.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
HIST = Path(tempfile.mkdtemp())
os.environ.update(PLL_DATA_SYNC="0", PLL_SIMS="2000", PLL_KEEP_DAYS="3650", PLL_HISTORY_DIR=str(HIST),
                  PLL_OVERRIDES_FILE=str(Path(tempfile.mkdtemp()) / "pll_lineups.json"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from pll import history, sgp  # noqa: E402
from pll import live as L  # noqa: E402
from pll import model as M  # noqa: E402
from pll import pricing as PR  # noqa: E402

fails: list[str] = []
S = L.schedule()
FIN = S[S.final]
DAY = str(FIN.date.max())
G = FIN[FIN.date == DAY].iloc[0]
GID, HOME, AWAY = G.game_id, G.home_team_id, G.away_team_id


def run(page: str, **state) -> AppTest:
    os.environ["APP_PAGE"] = page
    at = AppTest.from_file("projections_app.py", default_timeout=600)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    return at


def ok(label: str, cond: bool, at: AppTest | None = None, extra: str = "") -> None:
    errs = ([str(e.value)[:400] for e in at.exception] + [str(e.value)[:300] for e in at.error]) if at else []
    good = cond and not errs
    print(f"  {'ok  ' if good else 'FAIL'} {label}" + (f" {extra}" if extra else "") + (f": {errs}" if errs else ""),
          flush=True)
    if not good:
        fails.append(label)


def texts(at: AppTest) -> str:
    return " ".join(str(m.value) for m in list(at.markdown) + list(at.caption) + list(at.info))


def seed_history() -> None:
    """Two pre-game snapshots of GID: the second drops the home team's top scorer and changes a team rating."""
    m = M.PLLModel(n_sims=2000).fit(DAY)
    start = pd.Timestamp(G.start)
    gr, pr = [], []
    for i, minutes in enumerate((600, 90)):
        h = L.default_lineup(m, GID, HOME, "actual")
        a = L.default_lineup(m, GID, AWAY, "actual")
        if i == 1:
            gp0 = L.project(m, h, a, DAY)
            star = max((p for p in gp0.players if p.team_id == HOME and "points" in p.mean), key=lambda p: p.mean["points"])
            h = L.Lineup(HOME, [p for p in h.players if p != star.player_id], h.goalie, h.positions, source="override",
                         team={"attack": 13.0})
        gp = L.project(m, h, a, DAY)
        taken = (start - pd.Timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%MZ")
        gr.append(dict(game_id=GID, taken_at=taken, minutes_before=minutes, date=DAY, start=G.start, home=HOME, away=AWAY,
                       proj_home=gp.home_scores, proj_away=gp.away_scores, proj_total=gp.total, p_home=gp.home_win_prob,
                       home_source=h.source, away_source=a.source,
                       **history.game_lines(gp.sims_home, gp.sims_away, gp.home_scores, gp.away_scores),
                       **history.lineup_fields(h, gp, "home"), **history.lineup_fields(a, gp, "away")))
        for p in gp.players:
            for s in history.STATS:
                d = p.dist.get(s)
                if d is None:
                    continue
                lad = PR.ladder(d, history.KMAX)
                r = dict(game_id=GID, taken_at=taken, player_id=p.player_id, name=p.name, team_id=p.team_id, pos=p.pos,
                         stat=s, mean=float(p.mean[s]), line=PR.balanced_line(PR.ladder(d, PR.ladder_len(d))),
                         ladder=[float(x) for x in PR.ladder(d, history.LADMAX)], player_ov=False)
                r.update({f"ge{k}": lad[k - 1] for k in range(1, history.KMAX + 1)})
                pr.append(r)
    HIST.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(gr).to_parquet(history.GAMES, index=False)
    pd.DataFrame(pr).to_parquet(history.PLAYERS, index=False)


def main() -> None:
    print(f"features (game {GID} {AWAY} @ {HOME}, {DAY}; history in {HIST})")
    base = dict(day=DAY, **{f"game_{DAY}": GID})

    # quarters + first / last scorer: quarters add up to regulation, markets render
    at = run("game", **base, game_tab="Quarters & scorers")
    ok("game › Quarters & scorers", len(at.dataframe) >= 4, at)
    m = M.PLLModel(n_sims=3000).fit(DAY)
    gp = L.project(m, L.default_lineup(m, GID, HOME, "actual"), L.default_lineup(m, GID, AWAY, "actual"), DAY)
    d = sgp.derive(gp)
    reg_ok = (d["q_home"].sum(1) + d["ot_home"] == gp.sims_home).all() and \
             (d["q_away"].sum(1) + (d["ot"] & ~d["ot_home"]) == gp.sims_away).all()
    fs = sgp.scorer_table(d, "first", {}, {})
    ok("quarter split adds up to every simulated score", bool(reg_ok))
    ok("first scorer probabilities sum to P(any goal)", abs(fs.p.sum() - (d["first_team"] >= 0).mean()) < 1e-9)

    # same-game parlay: three legs, joint vs independent, removing a leg reprices
    pdraw = sgp.player_draws(gp)
    star = max((p for p in gp.players if p.team_id == HOME and "points" in p.mean), key=lambda p: p.mean["points"])
    legs = [{"kind": "moneyline", "team": HOME},
            {"kind": "prop", "player": star.player_id, "stat": "points", "side": "over", "line": 2.5},
            {"kind": "total", "side": "over", "line": float(np.floor(np.median(gp.sims_home + gp.sims_away)) + 0.5)}]
    res = sgp.price(legs, gp.sims_home, gp.sims_away, HOME, d, pdraw)
    ok("parlay: joint <= every leg, star points positively correlated with his team winning",
       res["joint"] <= min(res["each"]) + 1e-12 and res["lift"] > 1.0, extra=f"lift {res['lift']:.2f}")
    key = f"sgp_legs_{GID}_{HOME}_{AWAY}"
    at = run("game", **base, game_tab="Same-game parlay", **{key: list(legs)})
    labels = [mt.label for mt in at.metric]
    ok("game › Same-game parlay (3 legs priced)", "Parlay true odds" in labels and "Correlation effect" in labels, at)
    rm = [b for b in at.button if b.label == "Remove"]
    if rm:
        rm[0].click()
        at.run()
    ok("parlay: Remove a leg", len(at.session_state[key]) == 2, at)
    at.selectbox(key="sgp_kind").set_value("Quarter / half")
    at.run()
    [b for b in at.button if b.label == "Add leg"][0].click()
    at.run()
    ok("parlay: Add a quarter leg", len(at.session_state[key]) == 3 and at.session_state[key][-1]["kind"] == "period", at)
    at.selectbox(key="sgp_kind").set_value("First goal scorer")
    at.run()
    [b for b in at.button if b.label == "Add leg"][0].click()
    at.run()
    ok("parlay: Add a first goal scorer leg", at.session_state[key][-1]["kind"] == "first_scorer", at)
    at = run("game", **base, game_tab="Correlations")
    ok("game › Correlations", len(at.dataframe) >= 1, at)

    # box score + matchup history + alternate team totals
    at = run("game", **base, game_tab="Box score")
    ok("game › Box score (quarters, team, players, goalies)", len(at.dataframe) >= 6, at)
    at = run("game", **base, game_tab="Matchup history")
    ok("game › Matchup history", len(at.dataframe) >= 1, at)
    at = run("game", **base)
    ok("game: alternates expander has team totals",
       any("Team total" in getattr(df.value, "columns", []) for df in at.dataframe), at)

    # line history: 2 snapshots in a temp HIST dir with a player out and a team rating change
    seed_history()
    at = run("game", **base, game_tab="Line history")
    t = texts(at)
    ok("game › Line history (2 saves, diffs)", "What changed" in t and f"{HOME} out:" in t and "team ratings" in t, at)

    # Results: saved pre-game first, backtest otherwise; both lineup modes; a selected game's tabs
    for mode in ("Players who dressed", "Projected lineup"):
        at = run("results", past_lineups=mode, rs_pick=GID)
        tbl = at.dataframe[0].value if len(at.dataframe) else pd.DataFrame()
        srcs = set(tbl.get("Projection", []))
        ok(f"results ({mode})", "Saved pre-game" in srcs and any(str(x).startswith("Backtest") for x in srcs), at)
    at = run("results", rs_pick=GID, rs_tab="Projected vs actual")
    ok("results › Projected vs actual", len(at.dataframe) >= 2, at)
    at = run("results", rs_pick=GID, rs_tab="Box score")
    ok("results › Box score", len(at.dataframe) >= 4, at)

    # Finished games use: the two modes give different lineups for a past game
    m1 = run("game", **base, past_lineups="Players who dressed")
    m2 = run("game", **base, past_lineups="Projected lineup")
    pills = lambda a: " ".join(str(x.value) for x in a.markdown)   # noqa: E731
    ok("sidebar 'Finished games use' switch changes the lineup source",
       "Players who played" in pills(m1) and ("Last game" in pills(m2) or "gameday roster" in pills(m2)), m2)

    # player splits + ladders
    at = run("player", day=DAY, pl_hist_tab="Splits")
    ok("player › Splits", any("Split" in getattr(df.value, "columns", []) for df in at.dataframe), at)

    # History: backtest lineup modes and prop grading on each, plus live grading of the seeded snapshot
    for mode in ("Players who dressed", "Projected lineup"):
        at = run("history", h_src="2026 backtest", h_btmode=mode)
        ok(f"history › 2026 backtest ({mode})", len(at.metric) >= 4, at)
        at = run("history", h_src="2026 backtest", h_btmode=mode, hist_tab="Prop grading")
        ok(f"history › Prop grading ({mode})", len(at.dataframe) >= 1, at)
    at = run("history", h_src="Saved pre-game projections", hist_tab="Prop grading")
    ok("history › Prop grading (saved pre-game)", len(at.dataframe) >= 1, at)

    # Lineups overview, goalie save % override round trip
    at = run("lineups", day=DAY, **{f"game_{DAY}": "custom", "c_away": "OUT", "c_home": "WAT",
                                    f"lu_side_custom-{DAY}": "WAT"})
    html_ = " ".join(str(h.proto.body) for h in at.get("html"))
    ok("lineups overview tiles + depth chart", "Starting goalie" in html_ and "Inactive" in html_, at)
    sv = [n for n in at.number_input if n.label.startswith("Starting goalie save %")]
    if sv:
        sv[0].set_value(round(float(sv[0].value) + 3.0, 1))
        [b for b in at.button if b.label == "Save team ratings"][0].click()
        at.run()
    from pll import store
    saved = store.load().get(f"custom-{DAY}|WAT") or {}
    ok("lineups: goalie save % saved as a rating", bool(sv) and any("sv_pct" in v for v in saved.get("ratings", {}).values()), at)
    L.clear_lineup(None, DAY, "WAT")

    # props Vs, player totals Goalies, playoffs chart, trends overview, sidebar link
    at = run("props", day=DAY)
    ok("props: Vs column", "Vs" in at.dataframe[0].value.columns, at)
    at = run("season", day=DAY, se_pview="Goalies")
    ok("player totals › Goalies", len(at.dataframe) == 1 and "Goalie" in at.dataframe[0].value.columns, at)
    at = run("playoffs", day=DAY)
    ok("playoffs: title-odds chart", any("Title odds by round" in str(x.value) for x in at.markdown), at)
    at = run("trends", day=DAY, trends_tab="Overview")
    ok("trends › Overview", len(at.dataframe) >= 1 and "Hit L10" in at.dataframe[0].value.columns, at)
    ok("sidebar: Analytics link + override status",
       any("Analytics" in str(b.proto.label) for b in at.get("link_button")) and "saved to" in texts(at), at)

    print(f"\n{len(fails)} failure(s)" + (f": {fails}" if fails else ""))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
