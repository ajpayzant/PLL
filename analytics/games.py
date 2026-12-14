"""Game-level results shared by the schedule, team, matchup and league pages: one row per team per game with
the margin, the result and whether it went to overtime.

Overtime comes from play-by-play (a fifth period), so it is known from 2021 on; earlier games carry
`ot = <NA>` and are left out of overtime counts rather than counted as regulation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from analytics import pbp
from analytics.db import query_df

TEAM_GAME_COLS = ("season, competition_type, game_id, game_slug, game_number, game_date_utc, team_id, team_name, "
                  "opponent_team_id, opponent_team_name, is_home, scores, scores_against, goals, goals_against, "
                  "two_point_goals, shots, shots_on_goal, saves, ground_balls, turnovers, caused_turnovers, "
                  "faceoffs_won, faceoffs_lost, num_penalties, pim, power_play_goals, times_man_up, "
                  "power_play_goals_against, times_short_handed")


@st.cache_data(show_spinner=False, max_entries=4)
def _overtime(mtime: float) -> pd.Series:
    e = pbp.read("pbp_events_clean", ["game_slug", "period"])
    if e.empty:
        return pd.Series(dtype="boolean")
    return (e.groupby("game_slug").period.max() > 4).astype("boolean")


def overtime() -> pd.Series:
    """game_slug -> True if the game went past four quarters (play-by-play games only)."""
    return _overtime(pbp._mtime("pbp_events_clean"))


def with_results(df: pd.DataFrame) -> pd.DataFrame:
    """Add margin, win, ot, save % and shot % columns to a clean.team_game_stats frame."""
    if df is None or df.empty:
        return df
    d = df.copy()
    for c in ("scores", "scores_against", "goals", "goals_against", "shots", "saves"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["margin"] = d.scores - d.scores_against
    d["win"] = d.margin > 0
    d["ot"] = d.game_slug.map(overtime()).astype("boolean") if "game_slug" in d else pd.NA
    d["date"] = pd.to_datetime(d.get("game_date_utc"), errors="coerce", utc=True)
    d["home"] = pd.to_numeric(d.get("is_home"), errors="coerce").fillna(0).astype(int) == 1
    return d


def team_games(team_id=None, scoped: bool = True) -> pd.DataFrame:
    """Every team-game (one team, or all), honouring the regular-season / playoffs scope when `scoped`."""
    where = "WHERE team_id = ?" if team_id is not None else ""
    d = query_df(f"SELECT {TEAM_GAME_COLS} FROM clean.team_game_stats {where}",
                 [team_id] if team_id is not None else None, scoped=scoped)
    return with_results(d).sort_values("date") if len(d) else d


def split_row(df: pd.DataFrame, name: str) -> dict | None:
    """One line of a team splits table: record, scoring both ways, shooting, goaltending, faceoffs."""
    if df is None or df.empty:
        return None
    n, w = len(df), int(df.win.sum())
    sh = df.shots.sum()
    faced = df.saves.sum() + df.goals_against.sum()
    fo = df.faceoffs_won.sum() + df.faceoffs_lost.sum()
    return {"Split": name, "GP": n, "W-L": f"{w}-{n - w}", "W%": w / n,
            "Scores/G": df.scores.mean(), "Allowed/G": df.scores_against.mean(), "Margin/G": df.margin.mean(),
            "Shot %": df.goals.sum() / sh if sh else np.nan,
            "Save %": df.saves.sum() / faced if faced else np.nan,
            "Faceoff %": df.faceoffs_won.sum() / fo if fo else np.nan,
            "GB/G": df.ground_balls.mean(), "TO/G": df.turnovers.mean()}


SPLIT_CFG = {"W%": st.column_config.NumberColumn(format="percent"),
             "Scores/G": st.column_config.NumberColumn(format="%.2f"),
             "Allowed/G": st.column_config.NumberColumn(format="%.2f"),
             "Margin/G": st.column_config.NumberColumn(format="%+.2f"),
             "Shot %": st.column_config.NumberColumn(format="percent"),
             "Save %": st.column_config.NumberColumn(format="percent"),
             "Faceoff %": st.column_config.NumberColumn(format="percent"),
             "GB/G": st.column_config.NumberColumn(format="%.1f"),
             "TO/G": st.column_config.NumberColumn(format="%.1f")}


def score_text(gf, ga, ot) -> str:
    went_ot = bool(ot) if ot is not None and not pd.isna(ot) else False
    return f"{int(gf)}-{int(ga)}{' OT' if went_ot else ''}"


def team_scatter(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str, x_fmt: str = ".2f",
                 y_fmt: str = ".2f", reverse_y: bool = False, height: int = 360, tooltip_extra=None):
    """Team scatter: logo at each point with the team code under it (so identity never rests on the image),
    dashed league-average rules. `df` needs team_id, team_name and the two columns."""
    import altair as alt
    from pll import brand
    d = df[["team_id", "team_name", x, y] + list(tooltip_extra or [])].copy()
    d[x], d[y] = pd.to_numeric(d[x], errors="coerce"), pd.to_numeric(d[y], errors="coerce")
    d = d.dropna(subset=[x, y])
    if d.empty:
        st.info("Not recorded for this season.")
        return
    d["logo"] = d.team_id.map(brand.LOGO)
    d["code"] = d.team_id.astype(str)
    tips = ["team_name:N", alt.Tooltip(f"{x}:Q", title=x_title, format=x_fmt),
            alt.Tooltip(f"{y}:Q", title=y_title, format=y_fmt)] + [f"{c}" for c in (tooltip_extra or [])]
    base = alt.Chart(d).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(format=x_fmt)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=alt.Scale(zero=False, nice=True, reverse=reverse_y),
                axis=alt.Axis(format=y_fmt)),
        tooltip=tips)
    rx = alt.Chart(pd.DataFrame({"v": [d[x].mean()]})).mark_rule(strokeDash=[4, 4], color="#999").encode(x="v:Q")
    ry = alt.Chart(pd.DataFrame({"v": [d[y].mean()]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="v:Q")
    pts = base.mark_circle(size=900, opacity=0)          # generous hover target behind the logo
    img = base.mark_image(width=30, height=30).encode(url="logo:N")
    txt = base.mark_text(dy=22, fontSize=10).encode(text="code:N")
    st.altair_chart((rx + ry + pts + img + txt).properties(height=height), width="stretch")


def phase(competition_type) -> str:
    return "Playoffs" if str(competition_type or "").lower() == "post" else "Regular"
