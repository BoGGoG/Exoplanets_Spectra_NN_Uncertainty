"""Export notebooks/slice_016_overview.py as one standalone HTML file (no code, works offline).

    ~/miniconda3/envs/exoplanets-jax/bin/python docs/overview/export_html.py

Uses the marimo-to-html skill (charts as inline SVG) and adds what it lacks: marimo's fold-out boxes as <details>, and MathJax embedded in
the file. MathJax is downloaded once to the cache directory. Writes notebooks/slice_016_overview.html (gitignored).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from html import unescape
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NAME = "slice_016_overview"
SKILL = Path.home() / ".claude/skills/marimo-to-html/scripts/marimo-to-html.sh"
MATHJAX_URL = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg-full.js"
MATHJAX = Path.home() / ".cache/mathjax/tex-svg-full-3.2.2.js"
STYLE = """<style>
details.fold, div.short { border: 1px solid #dfe3e8; border-left: 5px solid #257de0; border-radius: 6px; padding: 8px 16px; margin: 10px 0; }
details.fold > summary { cursor: pointer; font-weight: 600; }
.stat b { display: block; font-size: 1.8em; } .stat small { color: #666666; }
</style>"""
CONFIG = r"""<script>window.MathJax = {tex: {inlineMath: [['$', '$'], ['\\(', '\\)']], displayMath: [['$$', '$$'], ['\\[', '\\]']], processEscapes: true},
svg: {fontCache: 'local'}};</script>"""


def mark_boxes(source):
    """'/// details | title ... ///' and '/// admonition | title ... ///' -> marker paragraphs: nbconvert closes open HTML tags after every block,
    so the tags can only be set in the finished HTML (place_boxes)."""
    out, kind = [], None
    for line in source.split("\n"):
        start = re.fullmatch(r"    /// (details|admonition) \| (.*)", line)
        if start:
            kind = start.group(1)
            out += [f"    BOXOPEN:{kind}:{start.group(2)}:BOX", ""]
        elif line == "    ///" and kind:
            out += ["", f"    BOXCLOSE:{kind}:BOX", ""]
            kind = None
        else:
            out.append(line)
    return "\n".join(out)


def place_boxes(html):
    html = re.sub(r"<p>BOXOPEN:details:(.*?):BOX</p>", r'<details class="fold"><summary>\1</summary>', html)
    html = re.sub(r"<p>BOXOPEN:admonition:(.*?):BOX</p>", r'<div class="short"><b>\1</b>', html)
    return html.replace("<p>BOXCLOSE:details:BOX</p>", "</details>").replace("<p>BOXCLOSE:admonition:BOX</p>", "</div>")


def place_stats(html):
    """mo.stat -> plain HTML (a <marimo-stat> element is invisible outside marimo)."""
    def stat(match):
        value = lambda name: str(json.loads(unescape(re.search(rf"data-{name}='([^']*)'", match.group(0)).group(1))))
        return f'<div class="stat">{value("label")}<b>{value("value")}</b><small>{value("caption")}</small></div>'

    return re.sub(r"<marimo-stat\b[^>]*>\s*</marimo-stat>", stat, html)


def main():
    if not MATHJAX.exists():
        MATHJAX.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MATHJAX_URL, MATHJAX)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "notebooks").mkdir()
        (tmp / "docs").symlink_to(REPO / "docs")  # the notebook reads docs/overview/data relative to itself
        (tmp / f"notebooks/{NAME}.py").write_text(mark_boxes((REPO / f"notebooks/{NAME}.py").read_text()))
        path = os.pathsep.join([str(Path(sys.executable).parent), str(Path.home() / "miniconda3/bin"), os.environ["PATH"]])  # base env: nbconvert
        subprocess.run(["bash", SKILL, "--no-code", "-f", tmp / f"notebooks/{NAME}.py", "-o", tmp], check=True, env={**os.environ, "PATH": path})
        html = (tmp / f"{NAME}.html").read_text()
    html = re.sub(r'<script[^>]*src="https?://[^"]*"[^>]*>\s*</script>', "", html)  # MathJax 2 and require.js from CDNs
    html = re.sub(r'<script type="text/x-mathjax-config">.*?</script>', "", html, flags=re.S)
    html = place_stats(place_boxes(html))
    script = MATHJAX.read_text().replace("</script", "<\\/script")
    head, rest = html.split("</head>", 1)
    html = f"{head}{STYLE}{CONFIG}<script>{script}</script></head>{rest}"
    left = re.findall(r'(?:src|href)="(https?://[^"]+\.(?:js|css|woff2?|png|svg))"', html)
    assert not left, f"still loads from the internet: {left}"
    for leftover in ("/// ", "BOXOPEN", "BOXCLOSE", "<marimo-"):
        assert leftover not in html.replace(script, ""), f"not converted: {leftover}"
    target = REPO / f"notebooks/{NAME}.html"
    target.write_text(html)
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
