#!/usr/bin/env python3
"""Browser viewer for trained models: watch rollouts of one scene under both instructions (with video) and run quick
held-out evaluations, without the command line.

    python cfpo/viewer.py [--port 7860] [--host 127.0.0.1]
    # open http://localhost:7860   (on another machine first: ssh -L 7860:localhost:7860 <gpu-host>)

Models offered per task: shared models (`bash cfpo/share.sh fetch-models` -> outputs/cfpo/models/<task>_*), models
trained with cfpo/run.sh (outputs/cfpo/<task>/{d,p}/merged_model), the task's B0, or any merged model folder typed in.
Every job is the official evaluation (tools/run_eval.py, understanding protocol, replan every 25 steps), so a quick
held-out run on the first N scenes reads like the full one. Jobs run one at a time on the GPU; results and videos are
kept in outputs/cfpo/viewer/<job>/. Standard library only.
"""
import argparse
import json
import queue
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/cfpo/viewer"
sys.path.insert(0, str(REPO / "cfpo"))
from util import outcomes  # noqa: E402

VARIANTS = {"t3": ["red", "blue"], "t1": ["cap", "body"], "t4": ["red", "blue", "green"]}
JOBS, QUEUE = {}, queue.Queue()


def task_cfg(t):
    """TASK, TEST_SEEDS, B0 and FINAL of cfpo/<t>.env: the values cfpo/run.sh uses."""
    r = subprocess.run(["bash", "-c", f'WORK=outputs/cfpo/{t}; source cfpo/{t}.env; echo "$TASK|$TEST_SEEDS|$B0|$FINAL"'],
                       cwd=REPO, capture_output=True, text=True, check=True)
    task, seeds, b0, final = r.stdout.strip().split("|")
    return {"task": task, "seeds": [int(s) for s in json.loads((REPO / seeds).read_text())["seeds"]],
            "b0": REPO / b0, "final": final}


CFG = {t: task_cfg(t) for t in VARIANTS}


def models(t):
    found = {}
    for d in sorted((REPO / "outputs/cfpo/models").glob(f"{t}_*"), reverse=True):
        if (d / "config.json").exists():
            found[f"shared {d.name}"] = d
    for s in ("d", "p"):
        d = REPO / f"outputs/cfpo/{t}/{s}/merged_model"
        if (d / "config.json").exists():
            found[f"trained here: {s.upper()}"] = d
    if (CFG[t]["b0"] / "config.json").exists() and CFG[t]["b0"] not in found.values():
        found["B0 (local)"] = CFG[t]["b0"]
    return [{"label": k, "path": str(v.relative_to(REPO)) if REPO in v.parents else str(v)} for k, v in found.items()]


def save(job, **kw):
    job.update(kw)
    (OUT / job["id"] / "job.json").write_text(json.dumps(job))


def load_jobs():
    """Past jobs survive a restart; one that was queued or running when the viewer stopped is marked interrupted."""
    for f in sorted(OUT.glob("*/job.json")):
        job = json.loads(f.read_text())
        if job["status"] in ("queued", "running"):
            job["status"] = "interrupted"
        JOBS[job["id"]] = job


def run_job(job):
    save(job, status="running", started=time.time())
    d = OUT / job["id"]
    cfg, t = CFG[job["t"]], job["t"]
    seeds = job["seeds"] if job["kind"] == "rollout" else cfg["seeds"][:job["n"]]
    (d / "seeds.json").write_text(json.dumps({"seeds": seeds}))
    cmd = [sys.executable, "tools/run_eval.py", "--task", cfg["task"], "--policy-path", job["model"],
           "--seeds", str(d / "seeds.json"), "--mode", "understanding", "--torch-seed", str(job["tseed"]),
           "--n-action-steps", "25", "--runs-dir", str(d / "runs"), "--note", f"cfpo viewer {job['kind']}"]
    if job["kind"] == "rollout":
        cmd.append("--save-video")
    with open(d / "log.txt", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    runs = sorted((d / "runs").glob("*/episodes.csv"))
    if rc or not runs:
        save(job, status="failed", finished=time.time())
        return
    run = runs[-1].parent
    e = outcomes(t, run).reset_index(drop=True)
    rows = []
    for _, r in e.iterrows():
        vid = sorted((run / "official/videos/understanding" / str(r.variant)).glob(f"seed{int(r.seed):06d}_*.mp4"))
        rows.append({"seed": int(r.seed), "variant": str(r.variant), "outcome": str(r.outcome), "success": bool(r.success),
                     "video": f"/files/{job['id']}/{vid[0].relative_to(d)}" if vid else None})
    o, s = e.outcome, e.success
    save(job, status="done", finished=time.time(), rows=rows, summary={
        "episodes": len(e), "SR": round(float(s.mean()), 3),
        "single ok": round(float(((o == "right") & s).mean()), 3), "wrong": round(float((o == "wrong").mean()), 3),
        "both ok": round(float(((o == "both") & s).mean()), 3), "none": round(float((o == "none").mean()), 3),
        "accuracy": round(float((o == "right").sum() / max(int(o.isin(["right", "wrong"]).sum()), 1)), 3)})


def worker():
    while True:
        job = QUEUE.get()
        try:
            run_job(job)
        except Exception as exc:  # keep the worker alive; the job shows the error
            save(job, status="failed", error=f"{type(exc).__name__}: {exc}", finished=time.time())


def new_job(b):
    t = b.get("t")
    if t not in VARIANTS:
        raise ValueError("task must be t3 or t1")
    model = Path(b.get("model", "")).expanduser()
    model = model if model.is_absolute() else REPO / model
    if not (model / "config.json").exists():
        raise ValueError(f"{model} is not a merged model folder (no config.json)")
    kind = b.get("kind")
    shown = str(model.relative_to(REPO)) if REPO in model.parents else str(model)   # repo-relative when possible
    job = {"id": time.strftime("%m%d_%H%M%S_") + uuid.uuid4().hex[:4], "t": t, "kind": kind, "model": shown,
           "tseed": int(b.get("tseed", 0)), "status": "queued", "created": time.time()}
    if kind == "rollout":
        job["seeds"] = [int(x) for x in str(b.get("seeds", "")).replace(",", " ").split()][:8]
        if not job["seeds"]:
            raise ValueError("give at least one scene seed")
    elif kind == "heldout":
        job["n"] = max(1, min(int(b.get("n", 20)), len(CFG[t]["seeds"])))
    else:
        raise ValueError("kind must be rollout or heldout")
    (OUT / job["id"]).mkdir(parents=True)
    save(job)
    JOBS[job["id"]] = job
    QUEUE.put(job)
    return job


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if p == "/api/state":
            return self.send(200, {"tasks": {t: {"models": models(t), "seeds": CFG[t]["seeds"], "variants": VARIANTS[t],
                                                 "final": CFG[t]["final"]} for t in VARIANTS},
                                   "jobs": sorted(JOBS.values(), key=lambda j: -j["created"])})
        if p.startswith("/api/jobs/") and p[10:] in JOBS:
            j = JOBS[p[10:]]
            log = OUT / j["id"] / "log.txt"
            tail = log.read_text(errors="replace").splitlines()[-15:] if log.exists() else []
            return self.send(200, {**j, "log": tail, "position": list(QUEUE.queue).index(j) + 1 if j in QUEUE.queue else 0})
        if p.startswith("/files/"):
            f = (OUT / p[7:]).resolve()
            if OUT.resolve() in f.parents and f.is_file():
                return self.send(200, f.read_bytes(), "video/mp4" if f.suffix == ".mp4" else "application/octet-stream")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/jobs":
            return self.send(404, {"error": "not found"})
        try:
            b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self.send(200, new_job(b))
        except (ValueError, TypeError) as exc:
            self.send(400, {"error": str(exc)})


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CFPO viewer</title><style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e2e1dc;--ok:#1f7a4d;--bad:#b3261e;--warn:#9a6700;--acc:#2f5bd3}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--card:#21211f;--ink:#ecebe6;--mute:#a3a29b;--line:#34332f;--ok:#4cc38a;--bad:#ff8a80;--warn:#e3b341;--acc:#8aa8ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{padding:14px 20px;border-bottom:1px solid var(--line)}h1{font-size:17px;margin:0}header p{margin:2px 0 0;color:var(--mute)}
main{display:grid;grid-template-columns:330px 1fr;gap:16px;padding:16px 20px}@media(max-width:820px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:14px}
label{display:block;font-weight:600;margin:10px 0 4px}select,input{width:100%;padding:7px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);font:inherit}
.row{display:flex;gap:8px}.row>*{flex:1}button{margin-top:12px;width:100%;padding:9px;border:0;border-radius:6px;background:var(--acc);color:#fff;font-weight:600;cursor:pointer}
button.ghost{background:transparent;color:var(--acc);border:1px solid var(--line);margin-top:6px;padding:6px}
.tabs{display:flex;gap:6px}.tabs button{margin:0;background:transparent;color:var(--mute);border:1px solid var(--line)}.tabs button.on{background:var(--acc);color:#fff}
.hint{color:var(--mute);font-size:12px;margin-top:4px}.job{padding:8px 0;border-top:1px solid var(--line);cursor:pointer}.job:first-child{border-top:0}
.st{font-size:12px;font-weight:600}.done{color:var(--ok)}.failed,.interrupted{color:var(--bad)}.running,.queued{color:var(--warn)}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line)}th{color:var(--mute);font-weight:600}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}.ep{border:1px solid var(--line);border-radius:8px;padding:8px}
video{width:100%;border-radius:6px;background:#000}.badge{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;font-weight:600;border:1px solid currentColor}
pre{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px;overflow:auto;font-size:12px;max-height:220px}
</style></head><body>
<header><h1>CFPO viewer</h1><p>Official evaluation (understanding protocol, replan every 25 steps) on held-out scenes, one job at a time.</p></header>
<main><div>
<div class="card"><div class="tabs"><button id="tab-roll" class="on">Rollout</button><button id="tab-held">Held-out eval</button></div>
<label>Task</label><select id="task"><option value="t3">T3: press the red / blue slider</option><option value="t1">T1: grasp the cap / body</option></select>
<label>Model</label><select id="model"></select><input id="custom" placeholder="or a merged model folder path" style="margin-top:6px">
<div id="f-roll"><label>Scene seeds (up to 8)</label><input id="seeds"><button class="ghost" id="rand">Pick a random held-out scene</button>
<div class="hint">Each scene runs under both instructions, with video. About 1 to 2 minutes per scene, plus model loading.</div></div>
<div id="f-held" hidden><label>Held-out scenes</label><input id="n" type="number" min="1" max="200" value="20">
<div class="hint">The first N of the task's held-out scenes, 2 episodes each. The full set is 200 scenes (about 1 hour).</div></div>
<label>Torch seed</label><input id="tseed" type="number" value="0"><button id="go">Run</button><div class="hint" id="msg"></div></div>
<div class="card"><b>Jobs</b><div id="jobs" class="hint">No jobs yet.</div></div></div>
<div id="view" class="card"><span class="hint">Run a job or pick one from the list.</span></div></main>
<script>
let S={},mode='rollout',cur=null;const $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function tab(m){mode=m;$('tab-roll').className=m=='rollout'?'on':'';$('tab-held').className=m=='heldout'?'on':'';$('f-roll').hidden=m!='rollout';$('f-held').hidden=m!='heldout'}
$('tab-roll').onclick=()=>tab('rollout');$('tab-held').onclick=()=>tab('heldout');
function fill(){const t=S.tasks[$('task').value];$('model').innerHTML=t.models.map(m=>`<option value="${esc(m.path)}">${esc(m.label)}</option>`).join('')||'<option value="">no model found: type a path below</option>';if(!$('seeds').value)$('seeds').value=t.seeds[0]}
$('task').onchange=()=>{$('seeds').value='';fill()};
$('rand').onclick=()=>{const s=S.tasks[$('task').value].seeds;$('seeds').value=s[Math.floor(Math.random()*s.length)]};
async function state(){S=await (await fetch('/api/state')).json();if(!$('model').options.length)fill();
 $('jobs').innerHTML=S.jobs.length?S.jobs.map(j=>`<div class="job" onclick="show('${j.id}')"><span class="st ${j.status}">${j.status}</span> ${j.t.toUpperCase()} ${j.kind} · ${esc(j.model.split('/').slice(-3).join('/'))}${j.summary?` · SR ${j.summary.SR}`:''}</div>`).join(''):'No jobs yet.'}
$('go').onclick=async()=>{const b={t:$('task').value,kind:mode,model:$('custom').value.trim()||$('model').value,tseed:+$('tseed').value,seeds:$('seeds').value,n:+$('n').value};
 const r=await fetch('/api/jobs',{method:'POST',body:JSON.stringify(b)});const j=await r.json();if(!r.ok){$('msg').textContent=j.error;return}$('msg').textContent='';show(j.id);state()};
const badge=(o,s)=>{const c=s?'done':(o=='none'?'running':'failed');return `<span class="badge ${c}">${o}${s?', success':''}</span>`};
async function show(id){cur=id;history.replaceState(null,'','#'+id);const j=await (await fetch('/api/jobs/'+id)).json();let h=`<b>${j.t.toUpperCase()} ${j.kind}</b> <span class="st ${j.status}">${j.status}${j.position?` (queue position ${j.position})`:''}</span><div class="hint">${esc(j.model)} · torch seed ${j.tseed}</div>`;
 if(j.summary)h+='<table style="margin:10px 0"><tr>'+Object.keys(j.summary).map(k=>`<th>${k}</th>`).join('')+'</tr><tr>'+Object.values(j.summary).map(v=>`<td>${v}</td>`).join('')+'</tr></table>';
 if(j.rows&&j.kind=='rollout')h+='<div class="grid">'+j.rows.map(r=>`<div class="ep"><div style="margin-bottom:6px">scene ${r.seed} · <b>"${r.variant}"</b> ${badge(r.outcome,r.success)}</div>${r.video?`<video src="${r.video}" controls autoplay muted loop playsinline></video>`:'<span class="hint">no video</span>'}</div>`).join('')+'</div>';
 if(j.rows&&j.kind=='heldout')h+='<details><summary>Episodes</summary><table><tr><th>scene</th><th>instruction</th><th>outcome</th></tr>'+j.rows.map(r=>`<tr><td>${r.seed}</td><td>${r.variant}</td><td>${badge(r.outcome,r.success)}</td></tr>`).join('')+'</table></details>';
 if(j.error)h+=`<p class="failed">${esc(j.error)}</p>`;if(j.status!='done')h+=`<pre>${esc(j.log.join('\n'))||'waiting...'}</pre>`;
 $('view').innerHTML=h;if(j.status=='queued'||j.status=='running')setTimeout(()=>{if(cur==id)show(id)},3000);else state()}
state().then(()=>{if(location.hash.length>1)show(location.hash.slice(1))});setInterval(state,10000);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    load_jobs()
    threading.Thread(target=worker, daemon=True).start()
    print(f"[cfpo viewer] http://{a.host}:{a.port}  (models: {', '.join(m['label'] for t in VARIANTS for m in models(t))})", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
