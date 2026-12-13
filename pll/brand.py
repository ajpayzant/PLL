"""Team identity for both PLL apps: logos and colours.

Logos are the official marks the PLL's own sites serve (stats.premierlacrosseleague.com uses these exact files).
The visitor's browser loads them straight from the PLL image server; nothing is downloaded or stored here.
Unknown team ids get a coloured initials badge so every spot still renders.
"""
from __future__ import annotations

from html import escape

_I = "https://img.premierlacrosseleague.com/Teams/"
LEAGUE_LOGO = "https://premierlacrosseleague.com/wp-content/uploads/2026/01/2026_pll_site_header_logo.webp"
LEAGUE_ICON = "https://premierlacrosseleague.com/wp-content/uploads/2019/03/PLL__Square_Logo_Social.png"

TEAMS = {"ARC": "Archers", "ATL": "Atlas", "CAN": "Cannons", "CHA": "Chaos", "OUT": "Outlaws",
         "RED": "Redwoods", "WAT": "Waterdogs", "WHP": "Whipsnakes"}

LOGO = {
    "ARC": _I + "2024/Logo/2024_archers_primary_color.png",
    "ATL": _I + "2024/Logo/2024_atlas_primary_color.png",
    "CAN": _I + "2024/Logo/2024_cannons_primary_color.png",
    "CHA": _I + "2024/Logo/2024_chaos_primary_color.png",
    "OUT": _I + "2026/Logo/outlaws-primary.webp",
    "RED": _I + "2024/Logo/2024_redwoods_primary_color.png",
    "WAT": _I + "2024/Logo/2024_waterdogs_primary_color.png",
    "WHP": _I + "2026/Logo/whipsnakes-primary.webp",
}

COLOR = {"ARC": "#F26B21", "ATL": "#00A3E0", "CAN": "#0D2D6C", "CHA": "#C8102E", "OUT": "#1E3D73",
         "RED": "#0C5940", "WAT": "#5A2D82", "WHP": "#B7212F"}

_BY_NAME = {v.lower(): k for k, v in TEAMS.items()}


def code(t) -> str:
    """Team id from an id or a display name ('Atlas', 'Boston Cannons LC' -> 'CAN')."""
    s = str(t or "").strip()
    if s.upper() in LOGO:
        return s.upper()
    low = s.lower()
    for nm, k in _BY_NAME.items():
        if nm in low:
            return k
    return s


def logo_url(t) -> str | None:
    return LOGO.get(code(t))


def logo(t, size: int = 20) -> str:
    """Inline HTML: the team's logo, or a coloured initials badge."""
    k = code(t)
    u = LOGO.get(k)
    tip = escape(TEAMS.get(k, str(t)))
    if u:   # CSS background, not <img>: if the image server refuses a client nothing broken shows
        return (f'<span role="img" aria-label="{tip}" title="{tip}" style="display:inline-block;width:{size}px;'
                f'height:{size}px;background:url(\'{u}\') center/contain no-repeat;vertical-align:middle;'
                f'flex:0 0 {size}px"></span>')
    return (f'<span title="{tip}" style="display:inline-flex;align-items:center;justify-content:center;width:{size}px;'
            f'height:{size}px;border-radius:50%;background:{COLOR.get(k, "#888")};color:#fff;'
            f'font-size:{max(size // 2.6, 7):.0f}px;font-weight:700;vertical-align:middle">{escape(k[:3])}</span>')


LOCAL_LOGO = __import__("pathlib").Path(__file__).resolve().parents[1] / "assets" / "pll_logo.png"   # shield, transparent


def sidebar_logo():
    import streamlit as st
    img = str(LOCAL_LOGO) if LOCAL_LOGO.exists() else LEAGUE_ICON
    try:
        st.logo(img, size="large", link="https://premierlacrosseleague.com", icon_image=img)
    except Exception:  # noqa: BLE001
        pass


def logo_column(**kw):
    import streamlit as st
    return st.column_config.ImageColumn("", width=kw.pop("width", 36), help=kw.pop("help", "Team"), **kw)
