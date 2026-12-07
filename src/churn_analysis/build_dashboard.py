"""
build_dashboard.py
--------------------
Inlines outputs/dashboard_data.json into dashboard/template.html to
produce a single self-contained dashboard/index.html. No server, no
fetch() call, no build tooling -- it works by being opened directly in
a browser, and works the same way if the repo is later hosted on
GitHub Pages.
"""
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "outputs" / "analysis" / "dashboard_data.json"
TEMPLATE_PATH = BASE_DIR / "dashboards" / "web" / "template.html"
OUT_PATH = BASE_DIR / "dashboards" / "web" / "index.html"

PLACEHOLDER = "__DASHBOARD_DATA__"


def run() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise ValueError(f"Template is missing the {PLACEHOLDER} placeholder -- nothing to inline.")
    html = template.replace(PLACEHOLDER, json.dumps(data))
    OUT_PATH.write_text(html, encoding="utf-8")
    print(f"Dashboard written to {OUT_PATH} ({len(html):,} bytes)")


if __name__ == "__main__":
    run()
