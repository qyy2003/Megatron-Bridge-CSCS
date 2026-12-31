#!/usr/bin/env python3
"""G5b plain Transformer (2026-12-31): checks of the control 5736051, the four runs from its step 500 and the share run
5745189; control loss per 100 steps and validation beside the hybrid control 5566130; flip-step learning-rate facts;
paired gaps per 100 / 20 steps, L / T and head / bulk per window for plain and hybrid (3e-4). Job logs only (plus the
codec CSV mismatch flags via run_table.flags). Standard library. The W&B key is read from config.sh only to count it;
it is never printed.
    python3.11 -B g5b_table.py [--flip-plain 38 --flip-hybrid 57]"""
import glob
import os
import re
import statistics
import sys

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
sys.path.insert(0, os.path.join(REPO, "analysis/2026-12-24-band-noise-baselines/scripts"))
import run_table as rt  # noqa: E402

IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+) \|.*?learning rate: ([0-9.E+-]+) \|"
                r".*?lm loss: ([0-9.E+-]+) \|(?: mtp_1 loss: ([0-9.E+-]+) \|)?.*?grad norm: ([0-9.]+).*?"
                r"skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")
VAL = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")
XL = re.compile(r"xdc_codec step (\d+): bits/value ([0-9.]+), e_A ([0-9.]+), e_G ([0-9.]+)(.*)")

PLAIN_CTL, HYB_CTL = 5736051, 5566130
PLAIN = dict(NT=5743869, NL=5743870, head=5743871, bulk=5743872)
HYB = dict(NT=5707434, NL=5707437, head=5734157, bulk=5734158)
SHARE = 5745189


def key_value():
    for line in open(f"{REPO}/config.sh"):
        m = re.match(r'\s*(?:export\s+)?WANDB_API_KEY=["\']?([^"\'\s#]*)', line)
        if m and m.group(1) and not m.group(1).startswith("$"):
            return m.group(1)
    return None


def log_of(job):
    return glob.glob(f"{REPO}/logs/*-{job}.log")[0]


def run_dir(job):
    return os.path.join(RUNS, re.sub(r"^mbcscs-(.*)-\d+\.log$", r"\1", os.path.basename(log_of(job))))


def parse(job):
    it, val, xl = {}, {}, {}
    txt = open(log_of(job), errors="replace").read()
    for line in txt.splitlines():
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = dict(ms=float(m.group(2)), lr=m.group(3), lm=m.group(4), mtp=m.group(5),
                                       gn=float(m.group(6)), sk=int(m.group(7)), nan=int(m.group(8)))
            continue
        m = VAL.search(line)
        if m:
            val[int(m.group(1))] = float(m.group(2))
            continue
        m = XL.search(line)
        if m and int(m.group(1)) not in xl:
            lam = re.search(r"injected lambda ([0-9.]+)", m.group(5))
            xl[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)), float(lam.group(1)) if lam else None)
    return it, val, xl, txt


KEY = key_value()


def checks(job, ctl):
    it, val, xl, txt = parse(job)
    st = sorted(it)
    scripts = glob.glob(f"{REPO}/logs/*-{job}.sbatch") + glob.glob(os.path.join(run_dir(job), "logs", f"sbatch-{job}.sh"))
    kc = txt.count(KEY) + sum(open(p, errors="replace").read().count(KEY) for p in scripts) if KEY else "no key in config.sh"
    srun = re.findall(r"srun exit code: (\d+)", txt)
    out = dict(steps=f"{st[0]}-{st[-1]} ({len(st)})", skipped=max(it[s]["sk"] for s in st), nan=max(it[s]["nan"] for s in st),
               tb=txt.count("Traceback"), srun=",".join(srun), complete="training complete" in txt,
               key=kc, nscripts=len(scripts), ms=statistics.median(it[s]["ms"] for s in st[5:]))
    if ctl:
        cit = parse(ctl)[0]
        f = st[0]
        out["first_gap"] = float(it[f]["lm"]) - float(cit[f]["lm"])
        out["first_exact"] = it[f]["lm"] == cit[f]["lm"] and it[f]["mtp"] == cit[f]["mtp"]
        out["lr_equal"] = all(it[s]["lr"] == cit[s]["lr"] for s in st if s in cit)
        n, bad = rt.flags(run_dir(job))
        out["mismatch"] = f"{bad} of {n}"
        out["coded"] = len(xl)
        out["max_bits"] = max(v[0] for v in xl.values())
        out["max_eA"] = max(v[1] for v in xl.values())
        lams = [v[3] for v in xl.values() if v[3] is not None]
        out["lambda"] = f"{sum(lams) / len(lams):.4f}" if lams else "-"
        out["late_msg"] = txt.count("applied 1 coded step(s) late")
    return out, it, val


def mean(xs):
    return sum(xs) / len(xs)


def gaps(it, cit, lo, hi):
    return mean([float(it[s]["lm"]) - float(cit[s]["lm"]) for s in range(lo, hi + 1)])


def main():
    flip_p = int(sys.argv[sys.argv.index("--flip-plain") + 1]) if "--flip-plain" in sys.argv else 38
    flip_h = int(sys.argv[sys.argv.index("--flip-hybrid") + 1]) if "--flip-hybrid" in sys.argv else 57
    print("# G5b plain Transformer: checks, control, runs from step 500 (g5b_table.py, 2026-12-31)\n")
    print("## Checks\n")
    print("| job | what | steps | skipped / nan | tracebacks | srun exit | training complete | W&B key count (log + scripts) | "
          "first-step gap vs control | lr equal to control | mismatch rows | coded steps; max bits; max e_A; mean lambda | "
          "'applied 1 coded step(s) late' lines | median step time ms |")
    print("|" + "---|" * 14)
    c, pit, pval = checks(PLAIN_CTL, None)
    hit, hval = parse(HYB_CTL)[:2]
    lr_vs_h = all(pit[s]["lr"] == hit[s]["lr"] for s in pit)
    print(f"| {PLAIN_CTL} | plain control | {c['steps']} | {c['skipped']} / {c['nan']} | {c['tb']} | {c['srun']} | {c['complete']} | "
          f"{c['key']} ({c['nscripts']} scripts) | - | lr equal to 5566130 at every step: {lr_vs_h} | - | - | - | {c['ms']:.0f} |")
    runs = {}
    for lab, job in list(PLAIN.items()) + [("share", SHARE)]:
        c, it, val = checks(job, PLAIN_CTL)
        runs[lab] = (it, val)
        print(f"| {job} | {lab} | {c['steps']} | {c['skipped']} / {c['nan']} | {c['tb']} | {c['srun']} | {c['complete']} | "
              f"{c['key']} ({c['nscripts']} scripts) | {c['first_gap']:+.6f} ({'exact' if c['first_exact'] else 'NOT EXACT'}) | "
              f"{c['lr_equal']} | {c['mismatch']} | {c['coded']}; {c['max_bits']:.3f}; {c['max_eA']:.4f}; {c['lambda']} | "
              f"{c['late_msg']} | {c['ms']:.0f} |")
    print("\n(share run 5745189 saves no checkpoint: 'training complete' is not expected; it stops at 600 by exit_interval.)\n")

    print("## Control: train loss per 100 steps and validation (plain 5736051 against hybrid 5566130)\n")
    print("| steps | plain | hybrid | plain - hybrid |\n|---|---|---|---|")
    for b in range(10):
        lo, hi = b * 100 + 1, b * 100 + 100
        p, h = mean([float(pit[s]["lm"]) for s in range(lo, hi + 1)]), mean([float(hit[s]["lm"]) for s in range(lo, hi + 1)])
        print(f"| {lo}-{hi} | {p:.4f} | {h:.4f} | {p - h:+.4f} |")
    for v in (500, 1000):
        print(f"| validation at {v} | {pval[v]:.4f} | {hval[v]:.4f} | {pval[v] - hval[v]:+.4f} |")
    print("\n(hybrid lm loss is the LM loss without the MTP term; the plain model has no MTP. Different models: the "
          "difference is not a paired gap.)\n")
    for lab, itx, s in (("plain", pit, flip_p), ("hybrid", hit, flip_h)):
        cum = sum(float(itx[k]["lr"]) for k in range(1, s + 1))
        lo5 = mean([float(itx[k]["lm"]) for k in range(s - 2, s + 3)])
        print(f"- {lab} at flip step {s}: lr {float(itx[s]['lr']):.3e}, cumulative lr (sum 1..{s}) {cum:.4e}, lm loss "
              f"{float(itx[s]['lm']):.4f} (5-step mean {lo5:.4f}), grad norm {itx[s]['gn']}")
    print()

    hyb = {lab: parse(j)[:2] for lab, j in HYB.items()}
    for title, win in (("per 100 steps", 100), ("per 20 steps, 501-700", 20)):
        print(f"## Paired gaps {title} (each run against its own control)\n")
        print("| steps | plain N:T | plain N:L | plain L/T | plain head late | plain bulk late | plain head/bulk | "
              "hybrid N:T | hybrid N:L | hybrid L/T | hybrid head late | hybrid bulk late | hybrid head/bulk |")
        print("|" + "---|" * 13)
        hi_end = 1000 if win == 100 else 700
        for lo in range(501, hi_end + 1, win):
            hi = lo + win - 1
            cells = []
            for R, C in ((runs, pit), (hyb, hit)):
                g = {lab: gaps(R[lab][0], C, lo, hi) for lab in ("NT", "NL", "head", "bulk")}
                lt = f"{g['NL'] / g['NT']:.1f}" if g["NT"] > 0 and g["NL"] > 0 else "-"
                hb = f"{g['head'] / g['bulk']:.1f}" if g["bulk"] > 0 and g["head"] > 0 else "-"
                cells += [f"{g['NT']:+.4f}", f"{g['NL']:+.4f}", lt, f"{g['head']:+.4f}", f"{g['bulk']:+.4f}", hb]
            print(f"| {lo}-{hi} | " + " | ".join(cells) + " |")
        print()
    print("## Validation gaps at 1,000\n")
    print("| run | plain | hybrid |\n|---|---|---|")
    for lab in ("NT", "NL", "head", "bulk"):
        print(f"| {lab} | {runs[lab][1][1000] - pval[1000]:+.4f} | {hyb[lab][1][1000] - hval[1000]:+.4f} |")
    print("\n'-' in L/T or head/bulk: a gap is <= 0, the ratio is not defined.")


main()
