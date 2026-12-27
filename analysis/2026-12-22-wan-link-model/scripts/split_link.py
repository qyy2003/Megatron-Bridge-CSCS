"""What the split probe's result means on a link (ways 1 and 2 of README "Other splits").

    python3 scripts/split_link.py [label=dir ...]     # default: 500, 1000, 1500 under data/probe_raw

Standard library only. Reads the probe's raw CSVs (train/splitprobe.py, brief S2) and the volumes and
times of scripts/link_model.py (35B-A3B, October data); writes data/split_link.md and split_link.csv.

Part 1, per run, snapshot size k and snapshot step ratio r (bits per value of the matrices):
  dictionary        the quantized snapshot, sent while the datacenter still computes
  index, head only  the head (rank bins 0-3, top 5% of the directions) of the full batch, coded against
                    the decoded snapshot
  bulk left         error variance of the bulk if no index is sent for it, in units of today's error
                    (= the full batch's noise variance; the codec B's cap), two decoders:
                      shrunk   best per-bin multiple of the decoded snapshot (the probe's res2)
                      plain    the decoded snapshot itself: (e_k - x)^2 + (r x final step)^2 / 12.
                               No factor, so no bias towards zero; by P.1 it is 2 (K / k - 1) + r^2.
Part 2, on a link: seconds added to a step ("exposed") for one direction at a given capacity.
  one message   today: (bits x values + Adam part) / capacity
  way 1         head-only index and Adam part after the last backward; the dictionary during the
                last K - k microbatches (window = (K - k) / K x forward-backward time - one
                intra-datacenter reduce-scatter); what does not fit is exposed too. Best (k, r)
                among those with bulk left <= 1 (plain decoder), i.e. no more error than today.
  way 2         head of today's message and Adam part after the last backward; the bulk of today's
                message during the next step. f = bulk transfer time / forward-backward time is the
                share of the next step's microbatches that run before the correction; the update error
                it causes is read off the probe (e_O / d_noise is linear in f). Conservative: the
                transfer is assumed to start with the next step's first microbatch.
Part 3 (added 2026-12-27), way 1 for the head only: the snapshot's head (rank bins 0-3) is sent in the
  last K - k microbatches and nothing after the last backward; bulk and Adam part cross during the
  next step, as in analysis/2026-12-25-adaptive-link-codec (bulk one step late, Adam part 1 bit).
  head left     the head's error variance without any late message, in units of today's error
  on a link     the previous step's bulk goes first from the start of the forward-backward phase;
                the head snapshot starts when it exists (k / K of the phase) and the link is free;
                exposed = what is still on the wire when the phase ends.
Not in the model: latency, the second orthogonalization way 2 needs per step, coding time.
"""
import csv
import glob
import io
import contextlib
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import link_model as lm   # rewrites its own tables (unchanged) and gives the 35B volumes

K = 32
HEAD, NB, SIDE = 4, 8, 16     # as scripts/summarize_probe.py
CAPS = [2.5, 5, 10, 25, 40, 100, 400]
MODEL_RUN = "1000"            # the run whose bits go into the link table


def fl(r, k):
    return float(r[k])


def read_run(d):
    snap, part = [], []
    for p in sorted(glob.glob(os.path.join(d, "snap_r*.csv"))):
        with open(p, newline="") as f:
            snap += list(csv.DictReader(f))
    for p in sorted(glob.glob(os.path.join(d, "provpart_r*.csv"))):
        with open(p, newline="") as f:
            part += list(csv.DictReader(f))
    if not snap or not part:
        raise SystemExit(f"{d}: no snap_r*.csv or provpart_r*.csv")
    return snap, part


def way1(snap):
    """{(k, ratio): dict} with bits per value and the bulk's left-over variance / noise."""
    msgs = len({(r["step"], r["name"], r["part"]) for r in snap})
    a = defaultdict(lambda: defaultdict(float))
    for r in snap:
        k, ratio, b, n = int(r["k"]), fl(r, "ratio"), int(r["bin"]), fl(r, "values")
        rec = a[(k, ratio)]
        one_u = fl(r, "one_ent_u") + fl(r, "one_tab_u")
        one_c = min(one_u, fl(r, "one_ent_c") + fl(r, "one_tab_c")) + 1
        d_u = fl(r, "d_ent_u") + fl(r, "d_tab_u")
        d_c = min(d_u, fl(r, "d_ent_c") + fl(r, "d_tab_c")) + 1
        i_u = fl(r, "i_ent_u") + fl(r, "i_tab_u")
        i_c = min(i_u, fl(r, "i_ent_c") + fl(r, "i_tab_c")) + 1
        dev2 = fl(r, "See") - 2 * fl(r, "Sxe") + fl(r, "Sxx")
        quant = (ratio * fl(r, "step_f")) ** 2 / 12.0 * n       # error energy of the dithered snapshot
        rec["n"] += n
        for key, v in (("one_u", one_u), ("one_c", one_c), ("d_u", d_u), ("d_c", d_c)):
            rec[key] += v
        g = "h" if b < HEAD else "b"
        for key, v in (("one_u", one_u), ("one_c", one_c), ("i_u", i_u), ("i_c", i_c), ("res", fl(r, "res2")),
                       ("plain", dev2 + quant), ("dev", dev2), ("nn", fl(r, "Snn")), ("d_u", d_u), ("d_c", d_c),
                       ("xx", fl(r, "Sxx")), ("n", n)):
            rec[f"{g}_{key}"] += v
    out = {}
    for (k, ratio), rec in sorted(a.items()):
        n, side = rec["n"], SIDE * NB * msgs
        out[(k, ratio)] = {
            "one_u": (rec["one_u"] + side) / n, "one_c": (rec["one_c"] + side) / n,
            "dict_u": (rec["d_u"] + side) / n, "dict_c": (rec["d_c"] + side) / n,
            "head_idx_u": (rec["h_i_u"] + 2 * side) / n, "head_idx_c": (rec["h_i_c"] + 2 * side) / n,
            "head_one_u": (rec["h_one_u"] + side * HEAD / NB) / n, "head_one_c": (rec["h_one_c"] + side * HEAD / NB) / n,
            "bulk_shrunk": rec["b_res"] / rec["b_nn"], "bulk_plain": rec["b_plain"] / rec["b_nn"],
            "bulk_scaling": rec["b_dev"] / (2 * rec["b_nn"]) / (K / k - 1),
            "head_plain": rec["h_plain"] / rec["h_nn"], "head_shrunk": rec["h_res"] / rec["h_nn"],
            "head_dict_u": (rec["h_d_u"] + side * HEAD / NB) / n, "head_dict_c": (rec["h_d_c"] + side * HEAD / NB) / n,
            "head_values": rec["h_n"] / n, "head_snr": rec["h_xx"] / (2 * rec["h_nn"]) - 1,
        }
    return out


def way2(part):
    """e_O / d_noise per unit of f (pooled over parts and steps) and the largest deviation from linear."""
    fs = sorted(float(c[len("eO2_f"):]) for c in part[0] if c.startswith("eO2_f"))
    dn2 = sum(fl(r, "dn2") for r in part)
    e = {f: math.sqrt(sum(fl(r, f"eO2_f{f:g}") for r in part) / dn2) for f in fs}
    slope = e[max(fs)] / max(fs)
    return e, slope, max(abs(e[f] / f / slope - 1) for f in fs)


def main():
    runs = dict(a.split("=", 1) for a in sys.argv[1:]) or {x: os.path.join(DATA, "probe_raw", x) for x in ("500", "1000", "1500")}
    L = []
    P = L.append

    def table(head, rows):
        P("| " + " | ".join(head) + " |")
        P("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
        for r in rows:
            P("| " + " | ".join(str(x) for x in r) + " |")
        P("")

    res, raw = {}, []
    for label, d in runs.items():
        snap, part = read_run(d)
        res[label] = (way1(snap), way2(part))

    P("# Ways 1 and 2 on a link")
    P("")
    P("Written by `scripts/split_link.py`; do not edit. Bits per value of the Muon matrices, plain coder")
    P("(bucketed coder in brackets), from the split probe (0.8B, 8 measured steps per run). \"Noise\" = the full")
    P("batch's noise variance = the error today's codec is allowed.")
    P("")
    P("## L.1 Way 1 without a bulk index")
    P("")
    P("plain = the decoded snapshot is used as it is; shrunk = times the best factor per bin (the probe's")
    P("number). Below 1.00 the bulk has less error than with today's codec. 2 (K / k - 1) + r^2 is the")
    P("plain decoder's value if a partial batch's noise scales as K / k.")
    P("")
    rows = []
    for label, (w1, _w2) in res.items():
        for (k, ratio), v in w1.items():
            rows.append([label, k, f"{ratio:g}", f"{v['dict_u']:.3f} ({v['dict_c']:.3f})",
                         f"{v['head_idx_u']:.3f} ({v['head_idx_c']:.3f})", f"{v['bulk_shrunk']:.3f}", f"{v['bulk_plain']:.3f}",
                         f"{2 * (K / k - 1) + ratio * ratio:.3f}", f"{v['head_plain']:.2f}"])
            raw.append([label, "way1", k, ratio, v["dict_u"], v["dict_c"], v["head_idx_u"], v["head_idx_c"],
                        v["bulk_shrunk"], v["bulk_plain"]])
    table(["run", "k", "ratio", "dictionary", "index, head only", "bulk left / noise: shrunk", "plain",
           "2 (K/k - 1) + r^2", "head left / noise without its index (plain)"], rows)

    P("## L.2 Way 2: today's message split into head and bulk")
    P("")
    rows = []
    for label, (w1, (e, slope, dev)) in res.items():
        v = next(iter(w1.values()))
        rows.append([label, f"{v['one_u']:.3f} ({v['one_c']:.3f})", f"{v['head_one_u']:.3f} ({v['head_one_c']:.3f})",
                     f"{v['one_u'] - v['head_one_u']:.3f} ({v['one_c'] - v['head_one_c']:.3f})", f"{slope:.3f}",
                     f"{100 * dev:.0f}%"])
        raw.append([label, "way2", "", "", v["one_u"], v["one_c"], v["head_one_u"], v["head_one_c"], slope, dev])
    table(["run", "one message", "head (before the step)", "bulk (during the next step)", "e_O / d_noise per unit of f",
           "largest deviation from linear in f"], rows)

    # ---------------------------------------------------------------- link
    w1, (e, slope, _dev) = res[MODEL_RUN] if MODEL_RUN in res else next(iter(res.values()))
    v0 = next(iter(w1.values()))
    gbit, adam = lm.MAT_VALUES / 1e9, lm.ADAM_GB * 8          # Gbit per bit per value; Gbit of the exact Adam part
    rs = lm.rs_intra["kernel_s"]
    P(f"## L.3 On a link: 35B-A3B, run {MODEL_RUN}'s bits")
    P("")
    P(f"{lm.MAT_VALUES / 1e9:.1f} G matrix values and an exact Adam part of {lm.ADAM_GB:.2f} GB per direction; step")
    P(f"{lm.T_MEAS:.2f} s, of which forward-backward {lm.T_FB:.2f} s; one intra-datacenter reduce-scatter {rs:.2f} s.")
    P("Seconds added per step. Way 1: best (k, ratio) with bulk left <= 1 (plain decoder); \"spill\" = part of")
    P("the dictionary that does not fit into its window. Way 2: f = share of the next step that runs before")
    P("the bulk has arrived.")
    P("")
    rows = []
    for c in CAPS:
        one = (v0["one_u"] * gbit + adam) / c
        cand = []
        for (k, ratio), v in w1.items():
            if v["bulk_plain"] > 1.0:
                continue
            win = max((K - k) * lm.T_FB / K - rs, 0.0)
            spill = max(v["dict_u"] * gbit / c - win, 0.0)
            cand.append(((v["head_idx_u"] * gbit + adam) / c + spill, k, ratio, spill))
        t1, k1, r1, sp1 = min(cand)
        t2 = (v0["head_one_u"] * gbit + adam) / c
        f = (v0["one_u"] - v0["head_one_u"]) * gbit / c / lm.T_FB
        w2 = f"{t2:.2f}" if f <= 1 else "-"
        rows.append([f"{c:g}", f"{one:.2f}", f"{t1:.2f} (k={k1}, {r1:g}; spill {sp1:.2f})", w2,
                     f"{f:.2f}" if f <= 1 else f"{f:.1f}: the bulk does not fit into a step",
                     f"{slope * f:.3f}" if f <= 1 else "-", f"{adam / c:.2f}",
                     f"{100 * adam / (v0['head_one_u'] * gbit + adam):.0f}%"])
        raw.append(["35B", "link", c, "", one, t1, t2 if f <= 1 else "", f, slope * f if f <= 1 else "", adam / c])
    table(["Gbit/s", "one message", "way 1", "way 2", "way 2: f", "way 2: e_O / d_noise",
           "of which the exact Adam part", "Adam part's share of way 2's window"], rows)
    P(f"Without the Adam part way 2 would expose {v0['head_one_u'] * gbit:.1f} Gbit per direction "
      f"({v0['head_one_u'] * gbit / 10:.2f} s at 10 Gbit/s), way 1 {min(v['head_idx_u'] for v in w1.values()) * gbit:.1f} to "
      f"{max(v['head_idx_u'] for v in w1.values()) * gbit:.1f} Gbit.")
    P("")

    # ---------------------------------------------------------------- head-only snapshot
    P("## L.4 Way 1 for the head only: nothing after the last backward")
    P("")
    P("The head (rank bins 0-3) of the snapshot after k microbatches, used as it is (plain decoder), and no")
    P("late message. Bits per value of the whole matrix. Below 1.00 the head has less error than with today's")
    P("codec. Signal / noise = the head's signal energy over one datacenter's noise energy there.")
    P("")
    rows = []
    for label, (w1x, _w2) in res.items():
        for (k, ratio), v in w1x.items():
            rows.append([label, k, f"{ratio:g}", f"{100 * v['head_values']:.1f}%",
                         f"{v['head_dict_u']:.3f} ({v['head_dict_c']:.3f})", f"{v['head_one_u']:.3f} ({v['head_one_c']:.3f})",
                         f"{v['head_plain']:.3f}", f"{2 * (K / k - 1) + ratio * ratio:.3f}", f"{v['head_snr']:.1f}"])
            raw.append([label, "headsnap", k, ratio, v["head_dict_u"], v["head_dict_c"], v["head_one_u"], v["head_plain"],
                        v["head_snr"], v["head_values"]])
    table(["run", "k", "ratio", "values in the head", "head snapshot (early)", "head of today's message (late)",
           "head left / noise", "2 (K/k - 1) + r^2", "signal / noise in the head"], rows)

    adam1 = lm.ADAM_GB * 8 / 16.0          # the Adam part at 1 bit per value (bf16 = 16), Gbit
    late = (v0["one_u"] - v0["head_one_u"]) * gbit + adam1
    P(f"On a link (35B, run {MODEL_RUN}'s bits). During a forward-backward phase of {lm.T_FB:.2f} s the link first carries")
    P(f"the previous step's bulk and 1-bit Adam part ({late:.1f} Gbit), then this step's head snapshot. Seconds")
    P("added per step; \"head first\" = the head of today's message after the last backward instead.")
    P("")
    rows = []
    picks = [(28, 0.5), (24, 0.5)]
    for c in CAPS:
        row = [f"{c:g}", f"{late / c:.2f}", f"{v0['head_one_u'] * gbit / c:.2f}"]
        rec = ["35B", "headsnap_link", c, "", late / c, v0["head_one_u"] * gbit / c]
        for k, ratio in picks:
            v = w1[(k, ratio)]
            start = max(k * lm.T_FB / K + rs * v["head_values"], late / c)
            t = max(start + v["head_dict_u"] * gbit / c - lm.T_FB, 0.0)
            row.append(f"{t:.2f}")
            rec.append(t)
        rows.append(row)
        raw.append(rec)
    table(["Gbit/s", "late bulk and Adam part on the wire, s", "head first"] +
          [f"head snapshot, k = {k}, ratio {r:g}" for k, r in picks], rows)
    for k, ratio in picks:
        v = w1[(k, ratio)]
        need = max(late / (k * lm.T_FB / K), v["head_dict_u"] * gbit / ((K - k) * lm.T_FB / K - rs * v["head_values"]))
        P(f"k = {k}, ratio {ratio:g}: head snapshot {v['head_dict_u'] * gbit:.1f} Gbit, head left / noise {v['head_plain']:.2f}; "
          f"nothing is exposed from {need:.1f} Gbit/s up.")
    P("")
    P("The snapshot's reduce-scatter inside the datacenter is charged with the head's share of the values.")
    P("")

    with open(os.path.join(DATA, "split_link.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(DATA, "split_link.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "what", "k_or_Gbit_s", "ratio", "v1", "v2", "v3", "v4", "v5", "v6"])
        for r in raw:
            w.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])
    print("\n".join(L))


if __name__ == "__main__":
    main()
