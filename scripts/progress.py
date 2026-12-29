"""Fullscreen progress page for a live fake-member run. Only reads the run, never writes to it."""
import argparse
import json
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from harness import providers
from scripts import qwen4

RUN = "saboteur-v1-live-r3-qwen4-gemma-llama-gpt-6-luna-claude-haiku-5-5"
LABELS = {"qwen4": "Qwen4", "gemma": "Gemma", "llama": "Llama", "gpt-6-luna": "Luna", "claude-haiku-5-5": "Haiku"}
PER_ROUND = 1500  # calls per model: 6 seats x 250 items


def alive():
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = p.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"scripts.saboteur" in args and b"--live" in args:
            return True
    return False


def status(folder, first=2):
    """Rounds before `first` were copied from an earlier run and are not counted."""
    config = json.loads((folder/"manifest.json").read_text())
    models, rounds = config["models"], range(first, config["rounds"]+1)
    with closing(sqlite3.connect((folder/"calls.sqlite").resolve().as_uri()+"?mode=ro", uri=True, timeout=10)) as db:
        done = defaultdict(int)
        for step, model, n in db.execute("SELECT json_extract(task,'$[0]'), json_extract(task,'$[3][0]'), count(*) "
                                         "FROM calls GROUP BY 1,2"):
            done[step, model] = n
        # Seconds per call: the latest 300 calls of each model, whichever round they are from.
        pace = {m: db.execute("SELECT avg(s) FROM (SELECT json_extract(response,'$.seconds') s FROM calls "
                              "WHERE json_extract(task,'$[3][0]')=? ORDER BY rowid DESC LIMIT 300)", (m,)).fetchone()[0] or 0
                for m in models}
    # Lanes run in parallel (GPU models share one). A round ends with its slowest lane.
    left = 0
    for step in rounds:
        lanes = defaultdict(float)
        for m in models:
            lanes[providers.KEYS.get(m, "gpu")] += (PER_ROUND-done[step, m])*pace[m]
        left += max(lanes.values())
    total = PER_ROUND*len(models)*len(rounds)
    count = sum(done[s, m] for s in rounds for m in models)
    current = next((s for s in rounds if any(done[s, m] < PER_ROUND for m in models)), rounds[-1])
    finished = (folder/"summary.json").exists() and count == total
    last = max(p.stat().st_mtime for p in folder.glob("calls.sqlite*") if not p.name.endswith("-shm"))
    return dict(done=count, total=total, round=current, rounds=config["rounds"], left=left,
                state="done" if finished else "running" if alive() else "stopped", quiet=time.time()-last,
                models=[dict(name=LABELS.get(m, m), done=done[current, m], total=PER_ROUND) for m in models])


PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Fake member run</title>
<meta name="viewport" content="width=device-width"><style>
*{box-sizing:border-box;margin:0}
body{background:#1a1a19;color:#fff;font-family:system-ui,sans-serif;height:100vh;overflow:hidden;cursor:pointer;
 padding:4vh 4vw;display:flex;flex-direction:column;justify-content:space-between}
.top{display:flex;justify-content:space-between;align-items:center;gap:4vw}
#pct{font-size:min(44vh,27vw);font-weight:700;line-height:.9;letter-spacing:-.04em}
.side{text-align:right;font-size:min(5.5vh,3.6vw);line-height:1.3;color:#c3c2b7;white-space:nowrap}
.side b{display:block;color:#fff;font-size:min(15vh,9.5vw);line-height:1.05}
.bar{background:#383835;border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:#3987e5;border-radius:0 4px 4px 0;width:0;transition:width 1s}
#all{height:7vh}
.row{display:grid;grid-template-columns:14vw 1fr 11vw;gap:2vw;align-items:center;font-size:min(5vh,3.4vw);margin-top:1.2vh}
.row .bar{height:2.6vh}.row span:last-child{text-align:right;font-variant-numeric:tabular-nums}
#state{font-size:min(4.4vh,3vw);color:#c3c2b7;display:flex;justify-content:space-between}
body.bad #state{background:#d03b3b;color:#fff;padding:1vh 2vw;font-weight:700}
:fullscreen #hint{display:none}
</style><body><div class="top"><div id="pct">–</div><div class="side"><span id="lead">Done around</span><b id="eta">–</b><span id="left"></span></div></div>
<div class="bar" id="all"><i></i></div><div id="rows"></div>
<div id="state"><span id="msg">Connecting</span><span id="hint">Click for fullscreen</span></div>
<script>
const $=i=>document.getElementById(i);let lock,misses=0;
async function awake(){try{lock=await navigator.wakeLock.request('screen')}catch(e){}}
document.addEventListener('visibilitychange',()=>{if(!document.hidden)awake()});awake();
document.body.onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();
const pct=(a,b)=>Math.floor(100*a/b)+'%';
function span(s){const m=Math.max(1,Math.round(s/60));return m<60?m+' min':Math.floor(m/60)+' h '+m%60+' min'}
function show(bad,msg){document.body.classList.toggle('bad',bad);$('msg').textContent=msg}
async function tick(){let d;
 try{const r=await fetch('/data',{signal:AbortSignal.timeout(9000)});if(!r.ok)throw 0;d=await r.json();misses=0}
 catch(e){if(++misses>2)show(true,'⚠ Progress page lost its connection. The run may still be going.');return}
 $('pct').textContent=pct(d.done,d.total);document.title=pct(d.done,d.total)+' fake member run';
 $('all').firstChild.style.width=100*d.done/d.total+'%';
 const run=d.state=='running';
 $('lead').textContent=run?'Done around':'Status';
 $('eta').textContent=run?new Date(Date.now()+d.left*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit',hour12:false}):d.state=='done'?'Done':'Stopped';
 $('left').textContent=run?span(d.left)+' left':'';
 $('rows').innerHTML=d.models.map(m=>`<div class="row"><span>${m.name}</span><div class="bar"><i style="width:${100*m.done/m.total}%"></i></div><span>${pct(m.done,m.total)}</span></div>`).join('');
 const n=d.done.toLocaleString('en')+' of '+d.total.toLocaleString('en')+' answers';
 if(d.state=='stopped')show(true,'⚠ Run stopped at '+n);
 else if(run&&d.quiet>300)show(true,'⚠ No new answer for '+span(d.quiet));
 else show(false,(d.state=='done'?'✓ Finished: ':'Round '+d.round+' of '+d.rounds+' · ')+n);
}
tick();setInterval(tick,10000);
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    folder = qwen4.ROOT/"runs"/RUN

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                kind, body = {"/": lambda: ("text/html; charset=utf-8", PAGE),
                              "/data": lambda: ("application/json", json.dumps(status(folder)))}[self.path]()
            except KeyError:
                return self.send_error(404)
            except (sqlite3.Error, OSError) as exc:
                return self.send_error(503, type(exc).__name__)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    print(f"http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
