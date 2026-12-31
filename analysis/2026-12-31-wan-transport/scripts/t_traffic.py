"""Brief T: traffic recording for a later replay over a real path, from a wire run's xdc_wire_r*.csv.

  t_traffic.py <run dir> <first step> <last step> <policy name> <out.jsonl>

One line per training step, datacenter (optimizer instance) and class, aggregated over the datacenter's ranks; sizes
and times only, no payload. Times are seconds relative to the step's start, where a step starts when the previous
step's exchange calls have returned (then come the optimizer step, the forward and backward passes, and this step's
exchange). Fields:
  step, dc, class ("head" | "bulk"), ranks
  bytes       wire bytes of the class written by the datacenter's ranks for this step (frames with headers)
  ready_s     when the frames were handed to the sender (mean over ranks; max in ready_max_s)
  deadline_s  when the bytes are needed on the other side: head = ready_s (the step waits for it);
              bulk = the next step's first exchange call
  compute_s   the step's time without the exchange: start of the step to its first exchange call (mean over ranks)
  exchange_s  wall time inside the exchange calls on an unlimited link (packing, send, receive, decode; mean)
  cycle_s     first exchange call of this step to the next step's (rank 0)
A row's bytes are those written in the row's interval; on the unlimited link of the recording a step's bulk is
written within its own interval.
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

run, a, b, policy, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
rows = {}
for f in sorted(glob.glob(os.path.join(run, "logs/xdc_codec/xdc_wire_r*.csv"))):
    rank = int(re.search(r"_r(\d+)\.csv$", f).group(1))
    for r in csv.DictReader(open(f)):
        rows[(rank, int(r["step"]))] = {k: float(v) for k, v in r.items()}
ranks = sorted({k[0] for k in rows})
n = 0
with open(out, "w") as fo:
    for s in range(a, b + 1):
        if not all((r, s - 1) in rows and (r, s) in rows and (r, s + 1) in rows for r in ranks):
            continue
        for dc in (0, 1):
            rr = [r for r in ranks if int(rows[(r, s)]["instance"]) == dc]
            start = {r: rows[(r, s - 1)]["t0"] + rows[(r, s - 1)]["t_exch"] for r in rr}
            ready = [rows[(r, s)]["t_queued"] - start[r] for r in rr]
            nxt = statistics.mean(rows[(r, s + 1)]["t0"] - start[r] for r in rr)
            comp = statistics.mean(rows[(r, s)]["t0"] - start[r] for r in rr)
            exch = statistics.mean(rows[(r, s)]["t_exch"] for r in rr)
            cyc = rows[(rr[0], s + 1)]["t0"] - rows[(rr[0], s)]["t0"]
            for cls, col in (("head", "tx_head"), ("bulk", "tx_bulk")):
                by = int(sum(rows[(r, s)][col] for r in rr))
                if by == 0:
                    continue
                rd = statistics.mean(ready)
                fo.write(json.dumps(dict(policy=policy, step=s, dc=dc, **{"class": cls}, ranks=len(rr), bytes=by,
                                         ready_s=round(rd, 4), ready_max_s=round(max(ready), 4),
                                         deadline_s=round(rd if cls == "head" else nxt, 4), compute_s=round(comp, 4),
                                         exchange_s=round(exch, 4), cycle_s=round(cyc, 4))) + "\n")
                n += 1
print(f"{out}: {n} lines, steps {a}-{b}, {len(ranks)} ranks")
