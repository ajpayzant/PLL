"""Reload our library modules when their files change under a running app.

Streamlit Cloud re-runs the main script after a git push but keeps already-imported modules (pll.*, analytics.*)
in memory, so new app code can call old library code ("TypeError: lineup() takes 4 positional arguments ...").
Call ensure_fresh() at the very top of each app, before importing the packages: if any of their .py files is newer
than when it was loaded, the cached modules are dropped (and Streamlit's caches cleared) so this run imports the
new code.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

_LOADED: dict = {}


def ensure_fresh(root: Path, packages=("pll", "analytics")) -> bool:
    files = [f for p in packages for f in (root / p).rglob("*.py")]
    newest = max((f.stat().st_mtime for f in files), default=0.0)
    key = str(root)
    first = key not in _LOADED
    stale = not first and newest > _LOADED[key]
    if stale:
        for name in [m for m in sys.modules if m.split(".")[0] in packages and m != __name__]:
            sys.modules.pop(name, None)
        try:
            import streamlit as st
            st.cache_data.clear()
            st.cache_resource.clear()
        except Exception:  # noqa: BLE001
            pass
    if first or stale:
        _LOADED[key] = max(newest, time.time())
    return stale
