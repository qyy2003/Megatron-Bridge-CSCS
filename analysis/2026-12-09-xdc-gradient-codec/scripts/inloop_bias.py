"""Per matrix kind: bits, one-step and accumulated update error, and two bias tests (in-loop codec).

    python3 scripts/inloop_bias.py OUT_CSV RUN_DIR

Per segment (a segment starts at each codec (re)start, nS = 1) and kind, at the segment's last step:
- bits/value (both instances, pooled over the segment's coded steps), e_A, e_O(1-step)/d_noise
  (pooled over the diagnostic steps), e_O(shadow) (rms over steps);
- f_shadow = |sum_t (O_hat - O*)|^2 / (T * mean_t |O_hat - O*|^2): zero-mean errors give a plateau at
  the integrated autocorrelation time (~1 for independent, ~(1+mu)/(1-mu) for momentum-filtered);
  a systematic bias b adds T * b^2 / e^2 (grows with T);
- r_1step = |sum_k (O_hat - O1)_k| / sqrt(n1 * mean_k |O_hat - O1|^2) over the diagnostic steps
  (one-step errors, ~5 steps apart): 1 for zero-mean independent errors, > 1 with a bias.
Standard library only.
"""

import csv
import glob
import math
import os
import sys
from collections import defaultdict


def main():
    out, run = sys.argv[1], sys.argv[2]
    acc = defaultdict(lambda: defaultdict(float))  # (step, kind) -> sums over ranks
    nS = {}
    for path in sorted(glob.glob(os.path.join(run, "logs", "xdc_codec", "xdc_r*.csv"))):
        with open(path) as f:
            for r in csv.DictReader(f):
                s, inst, kind = int(r["step"]), int(r["instance"]), r["kind"]
                a = acc[(s, kind)]
                a["bits"] += float(r["bits"])
                a["bvalues"] += float(r["values"])
                a["eA2"] += float(r["eA2"])
                a["A2"] += float(r["A2"])
                nS[s] = float(r["nS"])
                if inst == 0:
                    for k in ("values", "eO2", "O2", "bS2", "eO1_2", "O1_2", "dn2", "b1_2"):
                        v = float(r[k]) if r[k] not in ("", "nan") else float("nan")
                        if v == v:
                            a[k] += v
    steps = sorted(nS)
    segs, cur = [], []
    for s in steps:
        if nS[s] == 1 and cur:
            segs.append(cur)
            cur = []
        cur.append(s)
    segs.append(cur)
    kinds = sorted({k for _, k in acc})
    rows = []
    for seg in segs:
        for kind in kinds + ["all"]:
            ks = kinds if kind == "all" else [kind]
            S = defaultdict(float)
            eO_rel, eO1_rel, n1 = [], [], 0
            for s in seg:
                t = defaultdict(float)
                for k in ks:
                    for f_, v in acc[(s, k)].items():
                        t[f_] += v
                for f_ in ("bits", "bvalues", "eA2", "A2", "eO1_2", "dn2"):
                    S[f_] += t[f_]
                if t["O2"] > 0:
                    eO_rel.append(t["eO2"] / t["O2"])
                if t["O1_2"] > 0:
                    eO1_rel.append(t["eO1_2"] / t["O1_2"])
                    n1 += 1
            last = defaultdict(float)
            for k in ks:
                for f_, v in acc[(seg[-1], k)].items():
                    last[f_] += v
            T = nS[seg[-1]]
            # the last diagnostic step holds the latest one-step bias sum
            dlast = max(s for s in seg if any(acc[(s, k)]["O1_2"] > 0 for k in ks))
            dl = defaultdict(float)
            for k in ks:
                for f_, v in acc[(dlast, k)].items():
                    dl[f_] += v
            mean_eO = sum(eO_rel) / len(eO_rel)
            mean_eO1 = sum(eO1_rel) / len(eO1_rel)
            rows.append(dict(
                segment=f"{seg[0]}-{seg[-1]}", kind=kind, values=int(last["values"]), T=int(T),
                bits=S["bits"] / S["bvalues"], e_A=math.sqrt(S["eA2"] / S["A2"]),
                eO1_over_dnoise=math.sqrt(S["eO1_2"] / S["dn2"]), e_O_1step=math.sqrt(mean_eO1),
                e_O_shadow=math.sqrt(mean_eO), shadow_over_1step=math.sqrt(mean_eO / mean_eO1),
                f_shadow=(last["bS2"] / last["O2"]) / (T * mean_eO),
                r_1step=math.sqrt(dl["b1_2"] / dl["O1_2"]) / math.sqrt(n1 * mean_eO1), n1=n1,
            ))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("| segment | kind | values | bits | e_A | e_O1/d_noise | e_O shadow | shadow/1-step | f_shadow (T) | r_1step (n1) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['segment']} | {r['kind']} | {r['values']} | {r['bits']:.3f} | {r['e_A']:.3f} | {r['eO1_over_dnoise']:.3f} | "
              f"{r['e_O_shadow']:.3f} | {r['shadow_over_1step']:.2f} | {r['f_shadow']:.1f} ({r['T']}) | {r['r_1step']:.3f} ({r['n1']}) |")


if __name__ == "__main__":
    main()
