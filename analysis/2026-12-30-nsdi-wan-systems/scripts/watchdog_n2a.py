#!/usr/bin/env python3
"""Watchdog for the brief A jobs (login node; only squeue / sacct / scancel and reads of the job logs).

Brief N, part N2a, worker C (2026-12-30): copy of analysis/2026-12-24-horizon-seeds/scripts/watchdog.py whose only
change is the control CTL: the 9B reference 5709255 (B:1.4 + EF lean without a link, 501 -> 1,000 from 5567307's step
500) instead of the 0.8B control 5566130, so `gapstop=<x>` compares a 9B link run with 5709255 step by step.

Every 2 minutes, for every job id in the jobs file (one line: JOBID [gapstop | gapstop=<limit>]):
  - a RUNNING job with no training step 45 min after its start, or whose newest step line has not
    changed for 40 min, is cancelled (a run stalled on iopsstor cannot finish in its limit);
  - a job marked `gapstop` gets `scancel --signal=USR1` (save and exit at the next step) once the
    mean paired lm-loss gap against the control 5566130 over its latest 50 steps exceeds +0.05 (or the limit given as `gapstop=<limit>`).
The jobs file is re-read every round, so jobs can be added while it runs. The job's log is found as
logs/*-<JOBID>.log. Stops when <dir>/watchdog.stop exists or no listed job is left in the queue for
6 hours (dependent jobs may be added later).

Usage: watchdog.py <dir>      # <dir>/watchdog.jobs, <dir>/watchdog.log
"""
import glob, os, re, subprocess, sys, time

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
CTL = REPO + "/logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-gdp2-max1000-ppmon-fix-from500-5709255.log"
PAT = re.compile(r"\] iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+)")
GAP_LIMIT, GAP_WINDOW = 0.05, 50
NO_STEP_S, STALL_S = 45 * 60, 40 * 60


def losses(path):
    d = {}
    try:
        with open(path, errors="replace") as f:
            for line in f:
                m = PAT.search(line)
                if m:
                    d[int(m.group(1))] = float(m.group(2))
    except OSError:
        pass
    return d


def window_gap(run, ctl, window=GAP_WINDOW):
    """Mean gap over the run's latest `window` steps (None until that many steps exist), and the last step."""
    steps = sorted(s for s in run if s in ctl)
    if len(steps) < window:
        return None, (steps[-1] if steps else None)
    last = steps[-window:]
    return sum(run[s] - ctl[s] for s in last) / window, last[-1]


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # squeue hiccups must not end the watchdog
        return "ERR " + repr(e)


def main(d):
    logf = open(os.path.join(d, "watchdog.log"), "a", buffering=1)
    say = lambda s: logf.write(time.strftime("%m-%d %H:%M:%S ") + s + "\n")
    say(f"watchdog starts, pid {os.getpid()}")
    ctl = losses(CTL)
    seen, done, signalled, idle_since = {}, set(), set(), None
    while not os.path.exists(os.path.join(d, "watchdog.stop")):
        jobs = {}
        for line in open(os.path.join(d, "watchdog.jobs")):
            p = line.split("#")[0].split()
            if p:
                lim = None                      # `gapstop` = stop at +GAP_LIMIT, `gapstop=<x>` = stop at +x
                for t in p[1:]:
                    if t == "gapstop":
                        lim = GAP_LIMIT
                    elif t.startswith("gapstop="):
                        lim = float(t.split("=", 1)[1])
                jobs[p[0]] = lim
        active = 0
        for j, gapstop in jobs.items():
            if j in done:
                continue
            st = sh("squeue", "-h", "-j", j, "-o", "%T|%S")
            if st.startswith("ERR"):
                active += 1
                continue
            if not st:
                say(f"{j} left the queue: " + " ".join(sh("sacct", "-j", j, "-X", "-n", "-o", "state,elapsed").split()))
                done.add(j)
                continue
            active += 1
            state, start = st.split("|")[:2]
            if state != "RUNNING":
                continue
            logs = glob.glob(f"{REPO}/logs/*-{j}.log")
            run = losses(logs[0]) if logs else {}
            now = time.time()
            try:
                t0 = time.mktime(time.strptime(start, "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                t0 = now
            n = len(run)
            if j not in seen:
                say(f"{j} is running (start {start})")
            if seen.get(j, (None, 0))[0] != n:
                seen[j] = (n, now)
            if n == 0 and now - t0 > NO_STEP_S:
                sh("scancel", j)
                say(f"{j} CANCELLED: no training step {int((now - t0) / 60)} min after start")
            elif n and now - seen[j][1] > STALL_S:
                sh("scancel", j)
                say(f"{j} CANCELLED: {n} steps, none for {int((now - seen[j][1]) / 60)} min")
            elif gapstop and j not in signalled:
                g, last = window_gap(run, ctl)
                if g is not None and g > gapstop:
                    sh("scancel", "--signal=USR1", j)
                    signalled.add(j)
                    say(f"{j} USR1 sent: mean gap {g:+.4f} over steps {last - GAP_WINDOW + 1}-{last} exceeds +{gapstop}")
        if active:
            idle_since = None
        else:
            idle_since = idle_since or time.time()
            if time.time() - idle_since > 6 * 3600:
                break
        time.sleep(120)
    say("watchdog exits")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        # gap rule on a finished run: prints the step at which the rule would have fired, or "never"
        ctl, run = losses(CTL), losses(sys.argv[2])
        steps = sorted(s for s in run if s in ctl)
        for i in range(GAP_WINDOW, len(steps) + 1):
            part = {s: run[s] for s in steps[:i]}
            g, last = window_gap(part, ctl)
            if g > GAP_LIMIT:
                print(f"fires at step {last}: mean gap {g:+.4f}")
                break
        else:
            g, last = window_gap(run, ctl)
            print(f"never fires in {len(steps)} steps; last window ends at {last}, mean gap {g if g is None else round(g, 4)}")
    else:
        main(sys.argv[1])
