"""Assemble the same interface for Streamlit and the portable offline file."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"


def dashboard():
    """Read only bundled assets. No user-provided HTML, scripts or remote URLs."""
    def payload(path):
        raw = json.loads((ROOT / path).read_text(encoding="utf-8"))
        return json.dumps(raw, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")

    font = b64encode((WEB / "DMSans.ttf").read_bytes()).decode("ascii")
    css = (WEB / "style.css").read_text(encoding="utf-8").replace("__FONT__", font)
    scripts = "\n".join((WEB / file).read_text(encoding="utf-8")
                         for file in ["score.js", "dashboard.js"])
    data, results = payload("data/model.json"), payload("validation.json")
    return f"""<style>{css}</style>
<div id="hw">Loading HeartWise…</div>
<script>
(() => {{
{scripts}
mountDashboard(document.getElementById("hw"), {data}, {results});
}})();
</script>"""


def portable():
    # Keep the license with the portable font even if only this HTML file is copied.
    license_text = escape((WEB / "OFL.txt").read_text(encoding="utf-8"))
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; font-src data:; img-src data:; connect-src 'none'; base-uri 'none'; form-action 'none'">
<title>HeartWise V2 · Case explorer</title>
<link rel="icon" href="data:,">
<style>body{margin:0;background:#f3f7f8}</style>
</head><body>
<noscript>Open this file in a browser with JavaScript enabled to run the local demo.</noscript>
<template id="font-license">""" + license_text + "</template>" + dashboard() + "\n</body></html>\n"


if __name__ == "__main__":
    target = ROOT / "HeartWise.html"
    target.write_text(portable(), encoding="utf-8")
    print("Built", target)
