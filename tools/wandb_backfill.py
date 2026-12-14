#!/usr/bin/env python3
"""Backfill a W&B run from a training job log, for jobs that ran with W&B disabled.

  parse   job log [+ spectral_adapt dir] -> JSON (standard library, Python >= 3.6: login node)
            python3 tools/wandb_backfill.py parse LOG OUT.json [--monitor RUN_DIR/logs/spectral_adapt]
                    [--project P] [--entity E] [--tag T ...]
  upload  JSON -> one W&B run per file (needs wandb and WANDB_API_KEY in the environment: in the
          container, see tools/wandb_backfill.sbatch)
            python tools/wandb_backfill.py upload A.json [B.json ...]

Per iteration it logs what Megatron prints on the iteration line, under the keys Bridge uses for
W&B (step = iteration): lm loss, mtp_1 loss, load_balancing_loss, global_load_balancing_loss,
grad-norm, learning-rate, batch-size, iteration-time (s), throughput/tflops/device, loss-scale,
samples vs steps. With --monitor, per scored step also the uphill share (sum uphill / sum
dirs_after over all rank files) of the four top rank bins of the spectral adapter, each and pooled
(ppmon/uphill_*). The run id is <EXP_NAME[:48]>-bf<job id>: a second upload of the same job is
skipped. The config carries a note naming the job log, the job's settings and its CMD overrides.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

ITER_RE = re.compile(r"\] iteration\s+(\d+)/\s*(\d+) \|(.*)$")
FIELDS = {  # iteration-line field -> (W&B key, scale)
    "consumed samples": ("samples vs steps", 1.0),
    "elapsed time per iteration (ms)": ("iteration-time", 1e-3),
    "throughput per GPU (TFLOP/s/GPU)": ("throughput/tflops/device", 1.0),
    "learning rate": ("learning-rate", 1.0),
    "global batch size": ("batch-size", 1.0),
    "lm loss": ("lm loss", 1.0),
    "load_balancing_loss": ("load_balancing_loss", 1.0),
    "global_load_balancing_loss": ("global_load_balancing_loss", 1.0),
    "mtp_1 loss": ("mtp_1 loss", 1.0),
    "loss scale": ("loss-scale", 1.0),
    "grad norm": ("grad-norm", 1.0),
}
TOP_BINS = ("rank1", "to1pct", "1-2pct", "2-5pct")  # bins 0-3 of SpectralStepAdapter's log


def parse_log(path):
    meta, rows, dups, cmd = {}, {}, 0, ""
    with open(path, errors="replace") as f:
        for line in f:
            if not meta.get("job") and line.startswith("START "):
                m = re.search(r"job=(\d+)", line)
                meta["job"] = m.group(1) if m else ""
            elif "exp" not in meta and line.startswith("mode="):
                m = re.search(r"exp=(\S+)", line)
                meta["exp"] = m.group(1) if m else ""
            elif "scripts" not in meta and line.startswith("scripts: "):
                meta["scripts"] = line.split(None, 1)[1].strip()
            elif "code_snapshot" not in meta and line.startswith("code snapshot: "):
                meta["code_snapshot"] = line.split(": ", 1)[1].strip()
            elif not cmd and line.startswith("CMD: "):
                cmd = line[5:].strip()
            m = ITER_RE.search(line)
            if not m:
                continue
            it = int(m.group(1))
            meta["train_iters"] = int(m.group(2))
            row = {}
            for field in m.group(3).split("|"):
                if ":" not in field:
                    continue
                k, v = (s.strip() for s in field.rsplit(":", 1))
                if k in FIELDS:
                    key, scale = FIELDS[k]
                    row[key] = float(v) * scale
            dups += it in rows
            rows[it] = row  # a restarted job prints an iteration again: keep the last
    return meta, cmd, [dict(step=s, **rows[s]) for s in sorted(rows)], dups


def parse_monitor(mon_dir, lo, hi):
    """step -> {ppmon/...}: uphill share of bins 0-3 (each, pooled) over all rank files."""
    up, da = {}, {}
    files = sorted(glob.glob(os.path.join(mon_dir, "adapt_r*.csv")))
    for path in files:
        with open(path) as f:
            r = csv.reader(f)
            h = next(r)
            i_s, i_b, i_u, i_d = (h.index(n) for n in ("step", "bin", "uphill", "dirs_after"))
            for row in r:
                b = int(row[i_b])
                if b >= len(TOP_BINS):
                    continue
                s = int(row[i_s])
                if lo <= s <= hi:
                    up.setdefault(s, [0.0] * len(TOP_BINS))[b] += float(row[i_u])
                    da.setdefault(s, [0.0] * len(TOP_BINS))[b] += float(row[i_d])
    out = {}
    for s in sorted(da):
        if sum(da[s]) <= 0:
            continue
        d = {"ppmon/uphill_" + n: up[s][b] / da[s][b] for b, n in enumerate(TOP_BINS) if da[s][b] > 0}
        d["ppmon/uphill_top4"] = sum(up[s]) / sum(da[s])
        d["ppmon/dirs_after_top4"] = sum(da[s])
        out[s] = d
    return out, len(files)


def cmd_parse(a):
    meta, cmd, rows, dups = parse_log(a.log)
    if not rows or not meta.get("exp") or not meta.get("job"):
        sys.exit("%s: no iteration lines or no START/mode header" % a.log)
    steps = [r["step"] for r in rows]
    gaps = sorted(set(range(steps[0], steps[-1] + 1)) - set(steps))
    note = "backfilled from job log %s, W&B was disabled in the job" % os.path.abspath(a.log)
    config = {"backfill_note": note, "backfill_log": os.path.abspath(a.log), "slurm_job_id": meta["job"],
              "exp_name": meta["exp"], "scripts": meta.get("scripts", ""), "code_snapshot": meta.get("code_snapshot", ""),
              "train_iters": meta.get("train_iters"), "train_cmd": cmd}
    for tok in cmd.split():  # Hydra-style overrides of the CMD line, e.g. optimizer.lr=3e-4
        if "=" in tok and not tok.startswith("-"):
            k, v = tok.split("=", 1)
            config["override/" + k] = v
    n_mon, mon_files = 0, 0
    if a.monitor:
        mon, mon_files = parse_monitor(a.monitor, steps[0], steps[-1])
        for r in rows:
            r.update(mon.get(r["step"], {}))
        n_mon = len(mon)
        config["backfill_monitor"] = os.path.abspath(a.monitor)
    rid = re.sub(r"[^A-Za-z0-9_-]", "_", "%s-bf%s" % (meta["exp"][:48], meta["job"]))
    doc = {"run": {"project": a.project, "entity": a.entity, "name": meta["exp"], "id": rid,
                   "tags": a.tag, "notes": note}, "config": config, "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(doc, f)
    last = rows[-1]
    print("%s: job %s exp %s: %d iterations %d-%d (%d repeated, %d missing), %d monitor steps from %d files -> %s"
          % (a.log, meta["job"], meta["exp"], len(rows), steps[0], steps[-1], dups, len(gaps), n_mon, mon_files, a.out))
    print("  last: " + ", ".join("%s=%.4g" % (k, v) for k, v in sorted(last.items()) if k != "step"))


def cmd_upload(a):
    import wandb
    api = wandb.Api()
    for path in a.json:
        with open(path) as f:
            doc = json.load(f)
        run_meta, rows = doc["run"], doc["rows"]
        entity = run_meta["entity"] or api.default_entity
        try:
            old = api.run("%s/%s/%s" % (entity, run_meta["project"], run_meta["id"]))
            print("%s: run exists, skipped: %s" % (path, old.url))
            continue
        except Exception:  # wandb.errors.CommError: no such run
            pass
        run = wandb.init(project=run_meta["project"], entity=entity, name=run_meta["name"], id=run_meta["id"],
                         tags=run_meta["tags"], notes=run_meta["notes"], config=doc["config"], job_type="backfill",
                         dir=a.dir, resume="never")
        for r in rows:
            r = dict(r)
            step = r.pop("step")
            run.log(r, step=step)
        run.summary["backfill/iterations"] = len(rows)
        url = run.url
        run.finish()
        print("%s: %d rows -> %s" % (path, len(rows), url))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    q = sub.add_parser("parse")
    q.add_argument("log")
    q.add_argument("out")
    q.add_argument("--monitor", default="", help="RUN_DIR/logs/spectral_adapt (optional)")
    q.add_argument("--project", default=os.environ.get("WANDB_PROJECT", ""))
    q.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", ""))
    q.add_argument("--tag", action="append", default=[])
    u = sub.add_parser("upload")
    u.add_argument("json", nargs="+")
    u.add_argument("--dir", default=os.path.join(os.getcwd(), "logs", "wandb_backfill"))
    a = p.parse_args()
    if a.cmd == "parse":
        if not a.project:
            sys.exit("--project (or WANDB_PROJECT) is required")
        cmd_parse(a)
    elif a.cmd == "upload":
        cmd_upload(a)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
