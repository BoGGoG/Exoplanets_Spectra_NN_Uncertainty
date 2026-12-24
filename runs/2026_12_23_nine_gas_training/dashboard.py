"""Slice 019: live progress page of the training queue, http://localhost:8019 (this PC only). Reads only log files and nvidia-smi; python standard library.
    python3 <this file> [port]"""
import html
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
JOBS = [("gauss_n300k_s0", "300k planets, seed 0", "#257de0", ""), ("gauss_n75k_s0", "75k planets, seed 0", "#f47230", ""),
        ("gauss_n300k_s1", "300k planets, seed 1", "#257de0", "6 4"), ("gauss_n75k_s1", "75k planets, seed 1", "#f47230", "6 4")]
STEPS, STEP_S = 100_000, 0.123                     # step time of the probe, until the run has its own


def history(name):
    f, out = OUT / name / "history.jsonl", []
    for line in f.read_text().splitlines() if f.exists() else []:
        try:
            r = json.loads(line)
            out += [r] if "val" in r else []        # the last record of an aborted try has no scores
        except json.JSONDecodeError:               # being written
            pass
    return out, (f.stat().st_mtime if f.exists() else 0)


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def table():
    log = (OUT / "queue.log").read_text() if (OUT / "queue.log").exists() else ""
    alive = bool(sh("pgrep", "-f", "^bash runs/2026_12_23_nine_gas_training/out/queue.sh"))
    rows, free, now = [], time.time(), time.time()
    for name, label, *_ in JOBS:
        h, stamp = history(name)
        started = re.findall(rf"^{name} start .*?\) \w+ (.*)$", log, re.M)
        ended = re.findall(rf"^{name} exit (\d+)", log, re.M)
        last = h[-1] if h else {}
        pace = last["time_s"] / last["step"] if h else STEP_S
        running = alive and len(started) > len(ended)
        step, end = last.get("step", 0), ""
        if (OUT / name / "result.json").exists():
            state, step = "finished", STEPS
        elif running:
            since = stamp if h else datetime.strptime(re.sub(r" [A-Z]+ (\d{4})$", r" \1", started[-1]), "%b %d %H:%M:%S %Y").timestamp() + 70
            step = int(min(step + max(now - since, 0) / pace, step + 5000, STEPS))
            state, free = "running", now + (STEPS - step) * pace
            end = f"{datetime.fromtimestamp(free):%a %H:%M}"
        elif f"{name} not started" in log:
            state = "skipped (too late)"
        elif ended or started:
            state = "STOPPED, see queue.log"
        elif alive:
            state, free = "waiting", free + 70 + STEPS * STEP_S
            end = f"{datetime.fromtimestamp(free):%a %H:%M}"
        else:
            state = "not started, queue is not running"
        best = min((min(r["val"]["nll"], r["val_ema"]["nll"]) for r in h), default=None)
        rows.append(f"<tr><td>{label}<td>{state}<td><div class=bar><i style='width:{100 * step / STEPS:.1f}%'></i></div><td class=n>{'≈ ' if running else ''}{step:,}"
                    f"<td class=n>{end}<td class=n>{'' if best is None else f'{best:.3f}'}<td class=n>{sum(len(r['rejected']) for r in h) if h else ''}")
    tail = html.escape("\n".join(log.splitlines()[-6:]))
    return ("<table><tr><th>run<th>state<th>progress<th class=n>step of 100,000<th class=n>done (estimate)<th class=n>best nll_val<th class=n>rejected updates</tr>"
            + "".join(rows) + f"</table><p class=m>Queue process: {'running' if alive else '<b>not running</b>'}</p>"), tail


def chart(title, value, note):
    W, H, L, B = 620, 300, 52, 34
    series = [(label, c, dash, [(r["step"], value(r)) for r in history(n)[0]]) for n, label, c, dash in JOBS]
    ys = [y for *_, p in series for _, y in p]
    if not ys:
        return f"<section><h2>{title}</h2><p class=m>{note}</p><p>First point after step 5,000 (about 10 min).</p></section>"
    lo, hi = min(ys), max(ys)
    pad = 0.08 * (hi - lo) or 0.1
    lo, hi = lo - pad, hi + pad
    X, Y = lambda s: L + s / STEPS * (W - L - 22), lambda v: 8 + (hi - v) / (hi - lo) * (H - B - 8)
    s = []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        s.append(f"<line x1={L} x2={W - 22} y1={Y(v):.1f} y2={Y(v):.1f} stroke=#e7e7e7 /><text x={L - 6} y={Y(v) + 4:.1f} text-anchor=end>{v:.2f}</text>")
    s += [f"<text x={X(k):.1f} y={H - 14} text-anchor=middle>{k // 1000}k</text>" for k in range(0, STEPS + 1, 20_000)]
    for label, c, dash, p in series:
        s.append(f"<polyline fill=none stroke={c} stroke-width=2 stroke-dasharray='{dash}' points='{' '.join(f'{X(a):.1f},{Y(b):.1f}' for a, b in p)}' />")
        s += [f"<circle cx={X(a):.1f} cy={Y(b):.1f} r=4 fill={c} stroke=#fff><title>{label}, step {a:,}: {b:.3f}</title></circle>" for a, b in p]
    keys = "".join(f"<span><svg width=26 height=10><line x1=0 x2=26 y1=5 y2=5 stroke={c} stroke-width=2 stroke-dasharray='{d}' /></svg> {n}</span>" for n, c, d, p in series if p)
    return f"<section><h2>{title}</h2><p class=m>{note}</p><svg viewBox='0 0 {W} {H}'>{''.join(s)}</svg><div class=key>{keys}</div></section>"


def page():
    t, tail = table()
    g = sh("nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits").split(", ")
    gpu = f"GPU: {float(g[0]) / 1024:.1f} of {float(g[1]) / 1024:.0f} GB (guard stops the queue above 20), load {g[2]} %, {g[3]} °C, {g[4]} W" if len(g) == 5 else "GPU: no reading"
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta http-equiv=refresh content=30><title>Slice 019 training</title><style>
body{{font:15px system-ui,sans-serif;color:#191919;background:#fff;max-width:1320px;margin:24px auto;padding:0 16px}} h1{{font-size:22px}} h2{{font-size:16px;margin:0}}
.m{{color:#666;margin:4px 0 10px}} table{{border-collapse:collapse;width:100%}} td,th{{text-align:left;padding:7px 10px;border-bottom:1px solid #e7e7e7}} .n{{text-align:right;font-variant-numeric:tabular-nums}}
.bar{{width:180px;height:8px;background:#e7e7e7;border-radius:4px}} .bar i{{display:block;height:8px;background:#666;border-radius:4px}}
.row{{display:flex;flex-wrap:wrap;gap:32px;margin-top:24px}} section{{flex:1 1 480px}} svg text{{font-size:11px;fill:#666}} .key span{{margin-right:18px;white-space:nowrap}} pre{{background:#f6f6f6;padding:10px;overflow:auto}}</style>
<h1>Slice 019: training on the nine-gas database</h1><p class=m>{gpu}. Updated {datetime.now():%a %H:%M:%S}, reloads every 30 s. Evaluation every 5,000 steps; the step in between is estimated from the time.</p>
{t}<div class=row>{chart("Validation loss (nll_val, EMA weights)", lambda r: r["val_ema"]["nll"], "Nats per spectrum, lower is better. A Gaussian that knows nothing scores +1.76.")}
{chart("Memorization (nll_val − nll_train, EMA weights)", lambda r: r["val_ema"]["nll"] - r["train_ema"]["nll"], "Near 0 = no memorization of planets; differences below about 0.1 say nothing.")}</div>
<h2 style='margin-top:24px'>Queue log</h2><pre>{tail}</pre></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        try:
            code, body = 200, page().encode()
        except Exception as e:  # noqa: BLE001  (a half-written file: the next reload works)
            code, body = 500, f"<meta http-equiv=refresh content=5>{html.escape(repr(e))}".encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8019), Handler).serve_forever()
