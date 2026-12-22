#!/usr/bin/env python3
"""Desk model of the cross-datacenter gradient exchange on a real WAN link (no GPU, no job).

Reads the measured traffic of the 35B-A3B 8-node runs (NCCL inspector, NIC counters, step times)
from analysis/2026-10-21-adam-muon-gdp2/data and analysis/2026-10-28-dion-xdc/data and writes
data/link_model.md plus CSVs:

  1. bytes per direction per step, per scheme
  2. exposed transfer time and slowdown against link capacity
  3. capacity needed against model size and step time
  4. latency: seconds per step against RTT and number of serial exchanges
  5. two-phase exchange ("dictionary" sent during compute, "index" in the critical window):
     a dithered-quantizer entropy model, checked against the measured bench rate, and the
     exposed time it leaves on a link

Standard library only. Usage: python3 link_model.py
"""
import csv
import math
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.normpath(os.path.join(HERE, "..", "data"))
GDP2 = os.path.join(AN, "2026-10-21-adam-muon-gdp2", "data")
DION = os.path.join(AN, "2026-10-28-dion-xdc", "data")

# ---------------------------------------------------------------- measured inputs (files)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def nccl_row(rows, shape, op, size):
    for r in rows:
        if r["shape"] == shape and r["op"] == op and r["size_class"] == size:
            return {"ranks": int(r["ranks"]), "ops": float(r["ops_per_step"]),
                    "GB": float(r["GB_per_step"]), "kernel_s": float(r["kernel_s_per_step"])}
    raise KeyError((shape, op, size))


muon = read_csv(os.path.join(GDP2, "nccl_muon-zero1-gdp2.csv"))
dion4 = read_csv(os.path.join(DION, "nccl_dion-r0.25-gdp2.csv"))
dion16 = read_csv(os.path.join(DION, "nccl_dion-r0.0625-gdp2.csv"))

XDC = "n2/nodes2/stride8"        # rank r <-> r+8: the same GPU of the other datacenter
STAGE = "n16/nodes4/stride1"     # the 16 GPUs of one pipeline stage = both datacenters
x_muon = nccl_row(muon, XDC, "AllReduce", "large")
x_d4 = nccl_row(dion4, XDC, "AllReduce", "large")
x_d16 = nccl_row(dion16, XDC, "AllReduce", "large")
small = nccl_row(muon, STAGE, "AllReduce", "small")
rs_intra = nccl_row(muon, "n2/nodes2/stride4", "ReduceScatter", "large")


def per_direction(x):
    """GB_per_step is the mean per rank; every rank sends its shard to its peer."""
    return x["GB"] * x["ranks"] / 2.0


steps = read_csv(os.path.join(GDP2, "steps.csv"))
t_all = [float(r["step_ms"]) / 1e3 for r in steps
         if r["run"] == "muon-zero1-gdp2" and 100 < int(r["iter"]) <= 500]
T_MEAS = st.median(t_all)

phase = [r for r in read_csv(os.path.join(GDP2, "nic_phase.csv")) if r["run"] == "muon-zero1-gdp2"]
nbin = 1 + max(int(r["bin"]) for r in phase)
tx = [sum(float(r["tx_GBps"]) for r in phase if int(r["bin"]) == b) for b in range(nbin)]
IDLE = sum(1 for v in tx if v < 0.05 * max(tx)) / nbin      # share of the step with an idle NIC

# ---------------------------------------------------------------- inputs copied from the reports
# Per-GPU cross-datacenter all-reduce, GB per step (analysis/2026-10-28-dion-xdc/REPORT.md, table).
PER_GPU = {"muon": (4.60, 8.90), "dion4": (1.53, 1.85), "dion16": (0.44, 0.79)}   # (stage 0, stage 1)
GPUS_PER_DC_STAGE = 8
K_MB = 32            # micro-batches per rank and step: GBS 512 / (16 DP ranks x MBS 1)
BITS_CODEC = 1.417   # B:1.4+EF in the loop, 0.8B (analysis/2026-12-09-xdc-gradient-codec)
BITS_DION_CODER = 2.6  # Dion factors, coder in the loop, 0.8B (analysis/2026-12-03-dion-codec)

# Dion sends a + k*r GB per GPU (a = parameters kept on Adam, exact; k*r = the rank-r factors).
fit = []
for s in (0, 1):
    k = (PER_GPU["dion4"][s] - PER_GPU["dion16"][s]) / (0.25 - 0.0625)
    a = PER_GPU["dion16"][s] - k * 0.0625
    fit.append((a, k))
# Stage 1 reduced twice per step in these runs (base patch 0002, WORKLOG section 20). Assumption:
# its volume, Adam part included, is twice what it is after the fix.
adam_gpu = (fit[0][0], fit[1][0] / 2.0)
mat_gpu = (PER_GPU["muon"][0] - adam_gpu[0], PER_GPU["muon"][1] / 2.0 - adam_gpu[1])
ADAM_GB = GPUS_PER_DC_STAGE * sum(adam_gpu)                 # per direction, after the fix
ADAM_GB_HI = GPUS_PER_DC_STAGE * (fit[0][0] + fit[1][0])    # if stage 1's Adam part is not doubled
MAT_GB = GPUS_PER_DC_STAGE * sum(mat_gpu)                   # Muon matrices in bf16, per direction
MAT_VALUES = MAT_GB * 1e9 / 2.0
DION4_FACTOR_GB = GPUS_PER_DC_STAGE * 0.25 * (fit[0][1] + fit[1][1])

T0 = T_MEAS - x_muon["kernel_s"]     # step without any cross-datacenter exchange
T_FB = IDLE * T_MEAS                  # forward/backward of the K_MB micro-batches (NIC idle)

SCHEMES = [
    ("Muon bf16, as measured (stage 1 synced twice)", per_direction(x_muon), "measured"),
    ("Muon bf16, after patch 0002", MAT_GB + ADAM_GB, "estimate"),
    ("Dion r=1/4, bf16 factors", per_direction(x_d4), "measured"),
    ("Dion r=1/16, bf16 factors", per_direction(x_d16), "measured"),
    ("Muon codec B:1.4+EF (1.42 bits) + exact Adam part",
     MAT_VALUES * BITS_CODEC / 8e9 + ADAM_GB, "estimate, bits from 0.8B"),
    ("Dion r=1/4 + factor coder (2.6 bits) + exact Adam part",
     DION4_FACTOR_GB * BITS_DION_CODER / 16.0 + ADAM_GB, "estimate, bits from 0.8B"),
]
CAPS = [1, 2.5, 10, 25, 40, 100, 200, 400, 800]            # Gbit/s per direction
RTTS = [1, 2, 5, 10, 20, 50, 100]                          # ms

# ---------------------------------------------------------------- quantizer entropy model
import sys  # noqa: E402

sys.path.insert(0, HERE)
from qmodel import h_cond, h_uncond  # noqa: E402

# Rank bins of the bench (analysis/2026-12-09-xdc-gradient-codec/README.md, "Sensitivity and
# predictability per rank bin"): share of the values and noise share |G_X - G|^2 / |G_X|^2 at the
# windows 494 and 1002. With per-datacenter noise variance 1 and signal variance q per value:
# noise share = 0.5 / (1 + q), so q = 0.5 / share - 1.
BINS = [  # name, share of values, noise share at 494, at 1002
    ("rank 1", 0.001, 0.011, 0.047), ("to 1%", 0.011, 0.06, 0.13), ("1-2%", 0.012, 0.12, 0.24),
    ("2-5%", 0.037, 0.19, 0.32), ("5-10%", 0.059, 0.28, 0.39), ("10-25%", 0.17, 0.33, 0.43),
    ("25-50%", 0.26, 0.39, 0.45), ("50-100%", 0.44, 0.42, 0.46),
]
WSUM = sum(b[1] for b in BINS)
BENCH_AT_CAP = {494: 1.35, 1002: 1.29}       # measured bits, B at the cap (alpha >= 1.4), no EF
DELTA_F = math.sqrt(12.0 * 0.5)              # final step: error variance = full-batch noise = 1/2


def bins_q(window):
    col = 2 if window == 494 else 3
    return [(b[1] / WSUM, max(0.5 / b[col] - 1.0, 0.0)) for b in BINS]


def one_shot_bits(window, cond=False):
    hf = h_cond if cond else h_uncond
    return sum(w * hf(math.sqrt(1.0 + q) / DELTA_F) for w, q in bins_q(window))


def two_phase(window, phi, ratio):
    """Snapshot after a share phi of the micro-batches, quantized with step ratio * DELTA_F and sent
    early ("dictionary"). At the end the residual of the full gradient against its best linear
    prediction from the decoded snapshot is quantized with the final step ("index"): the decoded
    gradient has exactly the one-shot codec's error. Returns (dictionary bits, index bits with the
    bench's coder, index bits with a dither-conditioned coder)."""
    d_e = (ratio * DELTA_F) ** 2 / 12.0
    dic = idx_u = idx_c = 0.0
    for w, q in bins_q(window):
        var_e = q + 1.0 / phi
        dic += w * h_uncond(math.sqrt(var_e) / (ratio * DELTA_F))
        res = (q + 1.0) - (q + 1.0) ** 2 / (var_e + d_e)
        idx_u += w * h_uncond(math.sqrt(res) / DELTA_F)
        idx_c += w * h_cond(math.sqrt(res) / DELTA_F)
    return dic, idx_u, idx_c


def no_index(window, phi):
    """Everything early: the snapshot is quantized so finely that the prediction alone has the
    one-shot codec's error variance (1/2). The last micro-batches' own noise is then not in this
    step's update (error feedback would carry it to the next). None if not reachable."""
    dic = 0.0
    for w, q in bins_q(window):
        d_e = (q + 1.0) ** 2 / (q + 0.5) - q - 1.0 / phi
        if d_e <= 0:
            return None
        dic += w * h_uncond(math.sqrt(q + 1.0 / phi) / math.sqrt(12.0 * d_e))
    return dic


# ---------------------------------------------------------------- output
L = []
P = L.append


def table(head, rows):
    P("| " + " | ".join(head) + " |")
    P("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
    for r in rows:
        P("| " + " | ".join(str(c) for c in r) + " |")
    P("")


def save(name, head, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


os.makedirs(OUT, exist_ok=True)
P("# WAN link model: generated tables")
P("")
P("Written by `scripts/link_model.py`; do not edit. 35B-A3B, 8 nodes (4 per datacenter), GBS 512,")
P("Muon ZeRO-1 + GLOBAL_DP=2. Capacity is per direction, for the whole datacenter pair.")
P("")
P("## 0. Inputs")
P("")
table(["input", "value", "source"], [
    ["median step, iterations 101-500", f"{T_MEAS:.2f} s", "steps.csv (muon-zero1-gdp2)"],
    ["cross-datacenter all-reduce on Slingshot", f"{x_muon['kernel_s']:.2f} s kernel time, "
     f"{x_muon['ops']:.0f} calls per rank", "nccl csv"],
    ["step without the exchange, T0", f"{T0:.2f} s", "difference"],
    ["share of the step with an idle NIC", f"{IDLE:.2f}", "nic_phase.csv (< 5% of the peak)"],
    ["forward/backward time, T_fb", f"{T_FB:.2f} s ({K_MB} micro-batches of {T_FB / K_MB:.2f} s)",
     "idle share x step"],
    ["tiny all-reduces over a stage's 16 GPUs", f"{small['ops']:.0f} per step", "nccl csv"],
    ["intra-datacenter reduce-scatter", f"{rs_intra['kernel_s']:.2f} s kernel time", "nccl csv"],
    ["Adam part, exact, per direction", f"{ADAM_GB:.1f} GB (up to {ADAM_GB_HI:.1f})",
     "two-point fit of the Dion runs"],
    ["Muon matrices, bf16, per direction", f"{MAT_GB:.1f} GB = {MAT_VALUES / 1e9:.1f}e9 values",
     "per-GPU volumes, stage 1 halved"],
])

P("## 1. Bytes per direction per step")
P("")
rows = [[n, f"{gb:.1f}", f"{gb * 8 / T0:.1f}", kind] for n, gb, kind in SCHEMES]
table(["scheme", "GB", "mean Gbit/s", "basis"], rows)
save("bytes_per_step.csv", ["scheme", "GB_per_direction", "mean_Gbit_s", "basis"], rows)

P("## 2. Exposed transfer time against capacity")
P("")
P("The message exists only when the last backward ends, so its transfer adds to the step:")
P("seconds = 8 x GB / capacity; in brackets the slowdown against T0.")
P("")
rows, raw = [], []
for n, gb, _ in SCHEMES:
    cells = []
    for c in CAPS:
        t = gb * 8.0 / c
        cells.append(f"{t:.2f} ({100 * t / T0:.0f}%)" if t < 100 else f"{t:.0f}")
        raw.append([n, c, round(t, 3), round(100 * t / T0, 2)])
    rows.append([n] + cells)
table(["scheme \\ Gbit/s"] + [str(c) for c in CAPS], rows)
save("exposed_vs_capacity.csv", ["scheme", "Gbit_s", "seconds", "slowdown_pct"], raw)
rows = [[n, f"{gb * 8 / (0.05 * T0):.0f}", f"{gb * 8 / (0.01 * T0):.0f}"] for n, gb, _ in SCHEMES]
table(["scheme", "Gbit/s for 5% slowdown", "for 1%"], rows)

P("## 3. Capacity for a 5% slowdown against model size and step time")
P("")
P("Gbit/s = values x bits / (0.05 x step). Matrix values only; 16 bits (bf16) / 1.42 bits (codec).")
P("")
rows = []
for pv in (35e9, 100e9, 400e9, 1000e9):
    row = [f"{pv / 1e9:.0f}e9"]
    for ts in (13.5, 5.0, 2.0, 1.0):
        row.append(f"{pv * 16 / (0.05 * ts) / 1e9:,.0f} / {pv * BITS_CODEC / (0.05 * ts) / 1e9:,.0f}")
    rows.append(row)
table(["values \\ step"] + [f"{t:g} s" for t in (13.5, 5.0, 2.0, 1.0)], rows)

P("## 4. Latency: seconds per step from serial exchanges")
P("")
P("One exchange in which both sides send at once costs one one-way delay (RTT / 2). Assumption for")
P("the tiny all-reduces: one RTT each (a tree over the 16 GPUs crosses the boundary up and down; a")
P("ring would cross it four times), serial, on the forward path.")
P("")
items = [
    (f"{small['ops']:.0f} tiny all-reduces x 1 RTT", small["ops"] * 1.0),
    (f"Muon: {x_muon['ops']:.0f} bucket calls x RTT/2, if serial", x_muon["ops"] * 0.5),
    (f"Dion r=1/4: {x_d4['ops']:.0f} calls x RTT/2, if serial", x_d4["ops"] * 0.5),
    ("one coded message per step x RTT/2", 0.5),
]
rows, raw = [], []
for name, n_rtt in items:
    cells = []
    for r in RTTS:
        t = n_rtt * r / 1e3
        cells.append(f"{t:.2f} ({100 * t / T0:.0f}%)" if t >= 0.005 else "0.00")
        raw.append([name, r, round(t, 4), round(100 * t / T0, 2)])
    rows.append([name] + cells)
table(["item \\ RTT ms"] + [str(r) for r in RTTS], rows)
save("latency.csv", ["item", "RTT_ms", "seconds", "slowdown_pct"], raw)

P("## 5. Two-phase exchange: dictionary during compute, index in the critical window")
P("")
P("Model: per value, per-datacenter noise variance 1 and signal variance q from the bench's noise")
P("share per rank bin; every bin at B's cap (final step sqrt(12) x full-batch noise rms, error")
P("variance 1/2). Bits = entropy of the dithered quantizer's symbols for a Gaussian input.")
P("")
rows = []
for wdw in (494, 1002):
    m = one_shot_bits(wdw)
    rows.append([wdw, f"{m:.2f}", f"{BENCH_AT_CAP[wdw]:.2f}", f"{m - BENCH_AT_CAP[wdw]:+.2f}",
                 f"{one_shot_bits(wdw, cond=True):.2f}"])
table(["window", "model, one message", "bench (B at the cap)", "difference",
       "model, coder conditioned on the dither"], rows)

PHIS = [16, 20, 24, 26, 28, 30]
RATIOS = [0.25, 0.35, 0.5, 0.71, 1.0]
W = 1002
P(f"Window {W}. phi = share of the {K_MB} micro-batches in the snapshot. Cells: dictionary bits /")
P("index bits (bench's coder) / index bits (dither-conditioned coder). The decoded gradient has the")
P("one-message codec's error in every cell; only the timing of the bits changes.")
P("")
rows, raw, grid = [], [], {}
for k in PHIS:
    phi = k / K_MB
    row = [f"{k}/{K_MB} = {phi:.2f}"]
    for r in RATIOS:
        d, iu, ic = two_phase(W, phi, r)
        grid[(k, r)] = (d, iu, ic)
        row.append(f"{d:.2f} / {iu:.2f} / {ic:.2f}")
        raw.append([W, k, phi, r, round(d, 3), round(iu, 3), round(ic, 3)])
    ni = no_index(W, phi)
    row.append("-" if ni is None else f"{ni:.2f}")
    rows.append(row)
table(["phi \\ snapshot step / final step"] + [f"{r:g}" for r in RATIOS] + ["no index: dictionary bits"],
      rows)
save("two_phase_bits.csv", ["window", "snapshot_mb", "phi", "step_ratio", "dict_bits",
                            "index_bits_uncond", "index_bits_cond"], raw)

P("### What it leaves exposed on a link")
P("")
P("Exposed seconds per step = index / capacity + whatever part of the dictionary does not fit into")
P("the window (K - k) x micro-batch time - snapshot cost (one extra intra-datacenter")
P(f"reduce-scatter, {rs_intra['kernel_s']:.2f} s). The exact Adam part stays in the critical window.")
P("Best (snapshot, step ratio) per capacity. 35B volumes, bits per value from the 0.8B model.")
P("")
one_u = one_shot_bits(W)
one_c = one_shot_bits(W, cond=True)
GBIT = MAT_VALUES / 1e9        # Gbit per bit-per-value
rows, raw = [], []
for c in CAPS:
    base_u = (one_u * GBIT + ADAM_GB * 8) / c
    base_c = (one_c * GBIT + ADAM_GB * 8) / c
    best = {}
    for mode in ("u", "c", "none"):
        cand = []
        for k in PHIS:
            win = max((K_MB - k) * T_FB / K_MB - rs_intra["kernel_s"], 0.0)
            if mode == "none":
                ni = no_index(W, k / K_MB)
                if ni is None:
                    continue
                t = ADAM_GB * 8 / c + max(ni * GBIT / c - win, 0.0)
                cand.append((t, k, "-", ni))
                continue
            for r in RATIOS:
                d, iu, ic = grid[(k, r)]
                idx = iu if mode == "u" else ic
                t = (idx * GBIT + ADAM_GB * 8) / c + max(d * GBIT / c - win, 0.0)
                cand.append((t, k, r, d + idx))
        best[mode] = min(cand)
    cell = lambda b: f"{b[0]:.2f} (k={b[1]}, {b[2]}, {b[3]:.1f} b)"
    rows.append([c, f"{base_u:.2f}", cell(best["u"]), f"{base_c:.2f}", cell(best["c"]),
                 cell(best["none"])])
    raw.append([c, round(base_u, 3), round(best["u"][0], 3), round(base_c, 3),
                round(best["c"][0], 3), round(best["none"][0], 3)])
table(["Gbit/s", "one message", "two-phase", "one message, cond. coder", "two-phase, cond. coder",
       "no index (+ error feedback)"], rows)
save("two_phase_exposed.csv", ["Gbit_s", "one_message_s", "two_phase_s", "one_message_cond_s",
                               "two_phase_cond_s", "no_index_s"], raw)
P(f"(k = micro-batches in the snapshot, then snapshot step / final step, then total bits per value."
  f" One message: {one_u:.2f} bits, {one_c:.2f} with the conditioned coder.)")
P("")

with open(os.path.join(OUT, "link_model.md"), "w") as f:
    f.write("\n".join(L))
print("\n".join(L))
