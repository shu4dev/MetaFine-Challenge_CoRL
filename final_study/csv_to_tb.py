#!/usr/bin/env python3
"""Write one combined T3 run's training logs as TensorBoard scalars (for figures).

    ~/workspace/jaemin/venvs/tb/bin/python final_study/csv_to_tb.py outputs/cfpo/t3_c38ha --lam 0.2 --follow
    ~/workspace/jaemin/venvs/tb/bin/python final_study/csv_to_tb.py outputs/cfpo/t3_c38h --lam 0.81   # post hoc
    ~/workspace/jaemin/venvs/tb/bin/python final_study/csv_to_tb.py --run outputs/final/prior_hinge_stage_l0.2_s1000 \
        --lam 0.2                     # RQ2 run (B0 + 4k): PREFIX.prior.csv if any, PREFIX.train.log -> outputs/final/tb/NAME
    tensorboard --logdir outputs/cfpo --port 6006                                    # one run per WORK/tb

WORK is one cfpo/run.sh dh run with the hinge (C38H, C38H-A). Read (nothing in WORK is changed but WORK/tb):
  WORK/dh/pref.csv        every step, look/pref_loss.py: BC loss, branch preference term, aim BC loss
  WORK/dh.prior.csv       every step, final_study/train_ctx_prior.py: flow loss, unweighted hinge, per-stage hinge
  WORK/logs/dh.log        every 100 steps, lerobot: loss, grad norm, lr, seconds per update. Its "step:2K" is
                          rounded, so the step is (line number) x --log-freq.
  WORK/dh/pref.csv.held, WORK/dh/pref.csv.aim   held-out reads (last step only)
Tags: loss/{bc_flow, branch_pref, aim_bc}, branch/{margin, acc, chosen_drift, rejected_drift, grad_norm},
hinge/{aux, aux_x_lambda, stage_s0_approach, stage_s1_press, stage_s2_idle, valid_frac, active_frac},
lerobot/{loss, grad_norm, lr, update_s}, held/{branch_w, branch_w_lo, branch_w_hi, aim_pos, aim_neg}.
A per-stage hinge value is missing at steps whose batch has no window of that stage (nan in the csv).

--run PREFIX reads an RQ2 run (control / smooth / hinge, outputs/final): PREFIX.prior.csv (hinge runs only; its
flow loss gives loss/bc_flow) and PREFIX.train.log (lerobot), and writes <dir of PREFIX>/tb/<name of PREFIX>.
lerobot/loss is lerobot's mean over each 100 steps and includes lambda x hinge in hinge runs; loss/bc_flow does not.

--stage names the stage folder (default dh; T4: p, ph): WORK/<stage>/pref.csv, WORK/<stage>.prior.csv,
WORK/logs/<stage>.log, written to WORK/tb (dh) or WORK/tb_<stage>.

Without --follow the files are converted once. With --follow the script waits for WORK/<stage>/pref.csv, polls
every --poll seconds while training runs and stops once WORK/<stage>/.done exists (written after the merge), or after
--idle-hours without a new row. Every start rewrites WORK/tb from scratch.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import time
from pathlib import Path

from tensorboardX import SummaryWriter

PREF = {1: "loss/bc_flow", 7: "loss/branch_pref", 8: "branch/margin", 9: "branch/acc",
        10: "branch/chosen_drift", 11: "branch/rejected_drift", 12: "branch/grad_norm", 13: "loss/aim_bc"}
PRIOR = {2: "hinge/aux", 3: "hinge/stage_s0_approach", 4: "hinge/stage_s1_press", 5: "hinge/stage_s2_idle",
         6: "hinge/valid_frac", 7: "hinge/active_frac"}
LEROBOT = re.compile(r"loss:(\S+) grdn:(\S+) lr:(\S+) updt_s:(\S+)")


class Rows:
    """Complete lines appended to a csv since the last call (a half-written last line waits for the next call)."""

    def __init__(self, path: Path | None):
        self.path, self.pos = path, 0

    def new(self) -> list[list[str]]:
        if self.path is None or not self.path.exists():
            return []
        if self.path.stat().st_size < self.pos:
            print(f"[csv_to_tb] {self.path} shrank (restarted run?): reading it again from the top")
            self.pos = 0
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        end = data.rfind(b"\n") + 1
        self.pos += end
        return [ln.split(",") for ln in data[:end].decode().splitlines() if ln and ln[0].isdigit()]


def put(w: SummaryWriter, tag: str, x: str | float, step: int) -> int:
    try:
        v = float(x)
    except ValueError:
        return 0
    if not math.isfinite(v):
        return 0
    w.add_scalar(tag, v, step)
    return 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path, nargs="?", help="a cfpo/run.sh dh run (outputs/cfpo/<work>)")
    p.add_argument("--run", type=Path, help="instead of WORK: an RQ2 run prefix, e.g. outputs/final/control_s1000")
    p.add_argument("--stage", default="dh", help="cfpo/run.sh stage under WORK (T3 dh, T4 p / ph); output "
                   "WORK/tb for dh, WORK/tb_<stage> otherwise")
    p.add_argument("--lam", type=float, help="hinge weight for hinge/aux_x_lambda (default: dh/train/cfpo_hinge.json)")
    p.add_argument("--log-freq", type=int, default=100, help="lerobot --log_freq of the run")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--poll", type=float, default=60)
    p.add_argument("--idle-hours", type=float, default=1.0)
    p.add_argument("--wait-hours", type=float, default=12.0, help="--follow: give up if dh/pref.csv never appears")
    a = p.parse_args()
    if (a.work is None) == (a.run is None):
        p.error("give WORK or --run, not both")
    if a.run:
        if a.follow:
            p.error("--run converts a finished run (no --follow)")
        run = a.run.resolve()
        f = {"pref": None, "prior": run.with_name(run.name + ".prior.csv"), "held": None, "aim": None,
             "log": run.with_name(run.name + ".train.log"), "cfg": None, "done": None, "out": run.parent / "tb" / run.name}
        prior_tags = {1: "loss/bc_flow", **PRIOR}
    else:
        work, st = a.work.resolve(), a.stage
        f = {"pref": work / st / "pref.csv", "prior": work / f"{st}.prior.csv", "held": work / st / "pref.csv.held",
             "aim": work / st / "pref.csv.aim", "log": work / "logs" / f"{st}.log",
             "cfg": work / st / "train/cfpo_hinge.json", "done": work / st / ".done",
             "out": work / ("tb" if st == "dh" else f"tb_{st}")}
        prior_tags = PRIOR
    t0 = time.time()
    while a.follow and not f["pref"].exists():
        if time.time() - t0 > a.wait_hours * 3600:
            raise SystemExit(f"[csv_to_tb] no {f['pref']} after {a.wait_hours} h")
        time.sleep(a.poll)
    shutil.rmtree(f["out"], ignore_errors=True)
    w = SummaryWriter(logdir=str(f["out"]), flush_secs=30)
    pref, prior, held, aim = (Rows(f[k]) for k in ("pref", "prior", "held", "aim"))
    n_lerobot, lam, wrote_cfg, last_new, last_step = 0, a.lam, False, time.time(), 0
    while True:
        n = 0
        cfg = f["cfg"]
        if lam is None and cfg and cfg.exists():
            lam = float(json.loads(cfg.read_text())["prior_lambda"])
        if cfg and cfg.exists() and not wrote_cfg:
            w.add_text("run/cfpo_hinge.json", "```\n" + cfg.read_text() + "\n```", 0)
            wrote_cfg = True
        for r in pref.new():
            s = last_step = int(r[0])
            n += sum(put(w, tag, r[i], s) for i, tag in PREF.items() if i < len(r))
        for r in prior.new():
            s = int(r[0])
            last_step = max(last_step, s)
            n += sum(put(w, tag, r[i], s) for i, tag in prior_tags.items() if i < len(r))
            if lam is not None:
                n += put(w, "hinge/aux_x_lambda", lam * float(r[2]), s)
        for r in held.new():
            if len(r) >= 4:
                n += sum(put(w, f"held/branch_w{x}", r[i], int(r[0])) for i, x in ((1, ""), (2, "_lo"), (3, "_hi")))
        for r in aim.new():
            n += put(w, "held/aim_pos", r[1], int(r[0])) + put(w, "held/aim_neg", r[2], int(r[0]))
        log = f["log"]
        if log.exists():
            hits = LEROBOT.findall(log.read_text(errors="replace"))
            for k, (loss, grdn, lr, upd) in enumerate(hits[n_lerobot:], start=n_lerobot + 1):
                s = k * a.log_freq
                n += put(w, "lerobot/loss", loss, s) + put(w, "lerobot/grad_norm", grdn, s)
                n += put(w, "lerobot/lr", lr, s) + put(w, "lerobot/update_s", upd, s)
            n_lerobot = len(hits)
        w.flush()
        if n:
            last_new = time.time()
        if not a.follow or f["done"].exists():
            break
        if time.time() - last_new > a.idle_hours * 3600:
            print(f"[csv_to_tb] no new rows for {a.idle_hours} h and no {f['done']}: stopping")
            break
        time.sleep(a.poll)
    w.close()
    print(f"[csv_to_tb] {f['out']}: steps 1..{last_step}, {n_lerobot} lerobot lines, lambda {lam}")


if __name__ == "__main__":
    main()
