"""History -> Prop grading: how the final pre-game prop prices did.

Input: one row per priced prop with columns
    date, game_id, player, Player, Team, Opp, Pos, stat, line, balanced (bool), p_over, actual, over (0/1),
    and optionally minutes_before, player_ov, team_ov.
Every prop is scored at the model's TRUE price (no margin): if you had taken the side the model favoured at
the true price, the expected profit is zero when the model is calibrated, so "Return at true odds" > 0 means
the model's probabilities were too cautious, < 0 too confident.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def american(p: float) -> str:
    if not (0 < p < 1):
        return "—"
    return f"{-100 * p / (1 - p):+.0f}" if p >= .5 else f"+{100 * (1 - p) / p:.0f}"


def _score(d: pd.DataFrame) -> pd.Series:
    p = d.p_over.clip(1e-4, 1 - 1e-4)
    y = d.over
    pick_over = p >= .5
    pp = np.where(pick_over, p, 1 - p)                      # probability of the side the model favoured
    won = np.where(pick_over, y == 1, y == 0)
    ret = np.where(won, 1 / pp - 1, -1.0)                  # 1 unit at the true price of the favoured side
    return pd.Series({
        "Props": len(d), "Model over %": p.mean() * 100, "Actual over %": y.mean() * 100,
        "Favoured side hit %": won.mean() * 100, "Model expected %": pp.mean() * 100,
        "Brier": float(((p - y) ** 2).mean()),
        "Skill vs 50/50": 1 - float(((p - y) ** 2).mean()) / 0.25,
        "Log loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
        "Return at true odds": float(ret.mean()) * 100,
    })


FMT = {"Model over %": "%.1f%%", "Actual over %": "%.1f%%", "Favoured side hit %": "%.1f%%", "Model expected %": "%.1f%%",
       "Brier": "%.3f", "Skill vs 50/50": "%.3f", "Log loss": "%.3f", "Return at true odds": "%+.1f%%", "Props": "%d"}
HELP = {"Favoured side hit %": "How often the side the model priced above 50% won",
        "Model expected %": "How often the model expected that side to win (average of its probabilities)",
        "Brier": "Mean squared error of the over probability: lower is better, 0.25 = coin flip",
        "Skill vs 50/50": "1 − Brier / 0.25: share of a coin flip's error removed (0 = no better, higher = better)",
        "Log loss": "Penalises confident misses hard; lower is better (0.693 = coin flip)",
        "Return at true odds": "Average profit per 1-unit bet on the favoured side at the model's own true price. "
                               "≈0 when calibrated; + = probabilities too cautious, − = too confident"}


def _cfg(cols):
    return {c: st.column_config.NumberColumn(c, format=FMT[c], help=HELP.get(c)) for c in cols if c in FMT}


def table(g: pd.DataFrame, by, label: str | None = None, min_n: int = 1) -> pd.DataFrame:
    t = g.groupby(by, observed=True).apply(_score, include_groups=False).reset_index()
    t = t[t.Props >= min_n]
    if label:
        t = t.rename(columns={by: label} if isinstance(by, str) else {})
    return t


def render(L: pd.DataFrame, long_names: dict, key: str = "pg", source_note: str = ""):
    """The whole Prop grading tab. L as described in the module docstring."""
    if L is None or L.empty:
        st.info("No graded props yet. The final pre-game projection of every game is saved just before it starts and "
                "graded here once the box score is in.", icon=":material/hourglass_empty:")
        return
    L = L.copy()
    L["Stat"] = L.stat.map(long_names).fillna(L.stat)
    if source_note:
        st.caption(source_note)
    c = st.columns([2, 2, 2])
    which = c[0].segmented_control("Lines", ["Balanced line", "Every rung"], default="Balanced line", key=f"{key}_which",
                                   help="Balanced line = each player-stat's oX.5 line nearest 50/50, the line a book would "
                                        "hang. Every rung = every X+ ladder price between 3% and 97%.") or "Balanced line"
    stats = sorted(L.Stat.unique(), key=lambda s: list(long_names.values()).index(s) if s in long_names.values() else 99)
    pick = c[1].multiselect("Stats", stats, default=stats, key=f"{key}_stats")
    pos = sorted(L.Pos.dropna().unique())
    pp = c[2].multiselect("Positions", pos, default=pos, key=f"{key}_pos")
    d = L[L.Stat.isin(pick) & L.Pos.isin(pp)]
    if which == "Balanced line":
        d = d[d.balanced]
    if d.empty:
        st.info("Nothing graded for that selection.")
        return
    s = _score(d)
    k = st.columns(5)
    k[0].metric("Props graded", f"{int(s.Props):,}", f"{d.game_id.nunique()} games", delta_color="off")
    k[1].metric("Favoured side hit", f"{s['Favoured side hit %']:.1f}%", f"model expected {s['Model expected %']:.1f}%",
                delta_color="off", help=HELP["Favoured side hit %"])
    k[2].metric("Brier", f"{s.Brier:.3f}", f"skill {s['Skill vs 50/50']:+.3f} vs 50/50", delta_color="off", help=HELP["Brier"])
    k[3].metric("Log loss", f"{s['Log loss']:.3f}", "0.693 = coin flip", delta_color="off", help=HELP["Log loss"])
    k[4].metric("Return at true odds", f"{s['Return at true odds']:+.1f}%", "≈0 = calibrated", delta_color="off",
                help=HELP["Return at true odds"])

    t1, t2, t3, t4, t5 = st.tabs(["By stat", "Calibration", "By confidence", "Teams & players", "Every prop"])
    with t1:
        t = table(d, "Stat").sort_values("Props", ascending=False)
        st.dataframe(t, hide_index=True, width="stretch", column_config=_cfg(t.columns))
        if {"player_ov", "team_ov"} <= set(d.columns) and (d.player_ov.fillna(False) | d.team_ov.fillna(False)).any():
            o = d.assign(Overrides=np.where(d.player_ov.fillna(False) | d.team_ov.fillna(False), "With overrides", "Model only"))
            t = table(o, "Overrides")
            st.markdown("**Overrides vs model only**")
            st.dataframe(t, hide_index=True, width="stretch", column_config=_cfg(t.columns))
            st.caption("With overrides = the player, or his team's lineup / strength, had a saved override at the final save.")
        if "minutes_before" in d and d.minutes_before.notna().any():
            st.caption(f"Final saves were taken a median {d.drop_duplicates('game_id').minutes_before.median():.0f} minutes "
                       "before start.")
    with t2:
        q = d.copy()
        q["bin"] = (q.p_over * 10).clip(0, 9.999).astype(int)
        b = q.groupby("bin").agg(pred=("p_over", "mean"), hit=("over", "mean"), n=("over", "size")).reset_index()
        b["lo"] = b.hit - 1.96 * np.sqrt(b.hit * (1 - b.hit) / b.n)
        b["hi"] = b.hit + 1.96 * np.sqrt(b.hit * (1 - b.hit) / b.n)
        base = alt.Chart(b)
        line = alt.Chart(pd.DataFrame({"x": [0, 1]})).mark_line(strokeDash=[4, 4], color="#8a8984").encode(x="x:Q", y="x:Q")
        err = base.mark_rule(color="#2a78d6", opacity=.45).encode(x="pred:Q", y="lo:Q", y2="hi:Q")
        pts = base.mark_circle(color="#2a78d6").encode(
            x=alt.X("pred:Q", title="Model probability of the over", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("hit:Q", title="How often it went over", scale=alt.Scale(domain=[0, 1])),
            size=alt.Size("n:Q", legend=None),
            tooltip=[alt.Tooltip("pred:Q", format=".1%", title="Model"), alt.Tooltip("hit:Q", format=".1%", title="Actual"),
                     alt.Tooltip("n:Q", title="Props")])
        st.altair_chart((line + err + pts).properties(height=380), width="stretch")
        st.caption("Each dot is a 10% probability bucket with a 95% range. Dots on the dashed line = the prices mean what "
                   "they say; above it = overs hit more than priced.")
    with t3:
        q = d.copy()
        q["edge"] = (q.p_over - .5).abs()
        q["Confidence"] = pd.cut(np.maximum(q.p_over, 1 - q.p_over), [.5, .55, .6, .65, .7, .8, .9, 1.0001], right=False,
                                 labels=["50–55%", "55–60%", "60–65%", "65–70%", "70–80%", "80–90%", "90%+"])
        t = table(q, "Confidence")
        st.dataframe(t, hide_index=True, width="stretch", column_config=_cfg(t.columns))
        st.caption("Grouped by the model's probability of the side it favoured. Calibrated = Favoured side hit % inside "
                   "each bucket.")
    with t4:
        a, b_ = st.columns(2)
        with a:
            t = table(d[d.Team.astype(str) != ""], "Team", min_n=10).sort_values("Brier") if (d.Team.astype(str) != "").any() \
                else pd.DataFrame(columns=["Team", "Props", "Favoured side hit %", "Model expected %", "Brier", "Return at true odds"])
            st.markdown("**By team**")
            st.dataframe(t[["Team", "Props", "Favoured side hit %", "Model expected %", "Brier", "Return at true odds"]],
                         hide_index=True, width="stretch", column_config=_cfg(t.columns))
        with b_:
            mn = st.number_input("Min props", 1, 500, 15, key=f"{key}_minp")
            t = table(d.assign(Team=d.Team.astype(str)), ["player", "Player", "Team"], min_n=mn).drop(columns="player").sort_values("Props", ascending=False)
            st.markdown("**By player**")
            st.dataframe(t[["Player", "Team", "Props", "Favoured side hit %", "Model expected %", "Brier",
                            "Return at true odds"]], hide_index=True, width="stretch", height=420,
                         column_config=_cfg(t.columns))
    with t5:
        e = d.sort_values(["date", "Player"], ascending=[False, True])
        out = pd.DataFrame({
            "Date": pd.to_datetime(e.date).dt.strftime("%Y-%m-%d").to_numpy(), "Player": e.Player.to_numpy(),
            "Team": e.Team.to_numpy(), "Opp": e.Opp.to_numpy(), "Stat": e.Stat.to_numpy(),
            "Line": ("o" + e.line.map(lambda x: f"{x:g}")).to_numpy(),
            "Over %": (e.p_over * 100).round(1).to_numpy(), "Over price": e.p_over.map(american).to_numpy(),
            "Under price": (1 - e.p_over).map(american).to_numpy(), "Actual": e.actual.to_numpy(),
            "Result": np.where(e.over == 1, "Over", "Under")})
        st.dataframe(out.head(5000), hide_index=True, width="stretch", height=520,
                     column_config={"Over %": st.column_config.NumberColumn(format="%.1f%%"),
                                    "Actual": st.column_config.NumberColumn(format="%g")})
        if len(out) > 5000:
            st.caption(f"Newest 5,000 of {len(out):,}.")
