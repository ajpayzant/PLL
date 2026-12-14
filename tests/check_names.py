"""Open every page of both apps and flag any table cell where a player/team name should be but an id, '?', 'nan' or
blank shows instead.   python tests/check_names.py"""
import os
import re
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
NAME_COLS = re.compile(r"^(player|name|goalie|starter|scorer|assist|leader|who|team|opp|opponent|home|away|"
                       r"starting goalie|top scorer|best)s?$", re.I)
BAD = re.compile(r"^(\?|nan|none|<na>|\d{4,9}(\.0)?)$", re.I)

os.environ["PLL_DATA_SYNC"] = "0"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
APPS = {"projections": "projections_app.py", "analytics": "analytics_app.py"}
issues = []
for app, f in APPS.items():
    pages = list(dict.fromkeys(re.findall(r'\("([a-z_]+)",\s*(?:page_\w+|"[^"]+\.py")', (ROOT / f).read_text(encoding="utf-8"))))
    print(app, pages, flush=True)
    for p in pages:
        os.environ["APP_PAGE"] = p
        at = AppTest.from_file(str(ROOT / f), default_timeout=900)
        at.run()
        for e in at.exception:
            issues.append((app, p, "EXCEPTION", str(e.value)[:200]))
        for i, df in enumerate([x.value for x in at.dataframe]):
            if not isinstance(df, pd.DataFrame):
                continue
            for c in df.columns:
                if not NAME_COLS.match(str(c).strip()):
                    continue
                v = df[c].astype(str).str.strip()
                bad = v[v.str.match(BAD) | (v == "")]
                if len(bad):
                    issues.append((app, p, f"table{i}.{c}", f"{len(bad)} cells e.g. {bad.unique()[:5].tolist()}"))
        # markdown / html text: '#?' or ' ? ' placeholders
        for m in at.markdown:
            t = str(m.value)
            if re.search(r">\s*\?\s*<|\b(nan|None)\b(?![-\w])", t) and "None of" not in t:
                issues.append((app, p, "markdown", re.sub(r"<[^>]+>", " ", t)[:160]))
        print(f"{app}/{p}: checked", flush=True)
print("\nISSUES", len(issues))
for x in issues:
    print(" ", x)
sys.exit(1 if issues else 0)
