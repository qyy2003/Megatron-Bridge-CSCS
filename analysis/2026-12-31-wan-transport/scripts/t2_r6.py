"""Brief T2, R6: the runs of one policy side by side, from the JSON line of `t2_summary.py blocks` (data/r6_blocks_<job>.md).

  t2_r6.py <policy: head | all | delay> <blocks file of run 1> [<blocks file of run 2>]

Per limited block: ρ and slowdown with the two baselines (mean of the unlimited blocks around the block, as the brief
defines it; and the median over all unlimited steps of the job), the two runs' median step times and their difference,
the blocked times, and the simple model: head first: head share / ρ while ρ >= 1, else 1 / ρ - 1; everything before
the step: 1 / ρ.
"""
import json
import sys


def load(path):
    for line in open(path):
        if line.startswith("JSON "):
            return json.loads(line[5:].replace("Infinity", "1e99"))
    raise SystemExit(f"no JSON line in {path}")


def model(policy, rho, hs):
    if policy == "all":
        return 100.0 / rho
    return 100.0 * (hs / rho if rho >= 1 else 1.0 / rho - 1.0)


def main():
    policy = sys.argv[1]
    runs = [load(p) for p in sys.argv[2:]]
    lim = [[b for b in r if not b["unl"]] for r in runs]
    unl = [[b for b in r if b["unl"]] for r in runs]
    for i, r in enumerate(runs):
        print(f"run {i + 1}: pooled T0 {r[0]['pool']:.3f} s; unlimited blocks (median step s): "
              + ", ".join(f"{b['a']}–{b['b']}: {b['step']:.3f}" for b in unl[i]))
    two = len(runs) == 2
    hdr = ["steps", "Mbit/s"] + (["delay ms"] if policy == "delay" else []) + ["ρ (pooled T0)"]
    hdr += ["step s, run 1", "run 2", "difference"] if two else ["step s"]
    hdr += ["slowdown, blocks around" + (" (run 1 / run 2)" if two else ""), "slowdown, pooled T0" + (" (run 1 / run 2)" if two else ""),
            "simple model", "head wait s", "bulk wait s", "Adam wait s", "busy s"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for k, b in enumerate(lim[0]):
        bs = [l[k] for l in lim if k < len(l)]
        cells = [f"{b['a']}–{b['b']}", f"{b['mbit']:.0f}"] + ([f"{b['delay']:g}"] if policy == "delay" else [])
        cells.append(" / ".join(f"{x['rho_p']:.2f}" for x in bs))
        if two:
            d = f"{100 * (bs[1]['step'] / bs[0]['step'] - 1):+.1f}%" if len(bs) == 2 else "–"
            cells += [f"{bs[0]['step']:.3f}", f"{bs[1]['step']:.3f}" + (f" ({bs[1]['n']} steps)" if len(bs) == 2 and bs[1]["n"] != bs[0]["n"] else "")
                      if len(bs) == 2 else "–", d]
        else:
            cells.append(f"{b['step']:.3f}")
        cells.append(" / ".join(f"{x['slow']:+.1f}%" for x in bs))
        cells.append(" / ".join(f"{x['slow_p']:+.1f}%" for x in bs))
        cells.append(f"{model('head' if policy == 'delay' else policy, b['rho_p'], b['head_share']):+.1f}%")
        for key in ("head_wait", "bulk_wait", "adam_wait", "busy"):
            cells.append(" / ".join(f"{x[key]:.3f}" for x in bs))
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
