#!/usr/bin/env python3
"""Per-step table of an Adam-part run (brief A1) from its job log: train lm loss, paired gap against the control
5566130, and the fields of the module's "xdc_adam step N: ..." line (bits per value of the Adam part and of the coded
tensors, e_A, e_G, e_U against the shadow, |dv|/|v|, |eps|/|A|, one-step e_U / d_noise, adam_mismatch, seconds).

    python3.11 analysis/2026-12-25-adaptive-link-codec/scripts/smoke_steps_adam.py logs/<job log> [first-last]
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(HERE)), "2026-12-09-xdc-gradient-codec", "scripts"))
from inloop_gap import parse as parse_loss  # noqa: E402

CTL_LOG = ("logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log")
LINE = re.compile(r"xdc_adam step (\d+): (.*)")
FIELDS = (("bits/value", r"bits/value ([0-9.naN]+)"), ("coded", r"coded tensors ([0-9.naN-]+)"), ("e_A", r"e_A ([0-9.naN]+)"),
          ("e_G", r"e_G ([0-9.naN]+)"), ("e_U(shadow)", r"e_U\(shadow\) ([0-9.naN]+)"), ("\\|dv\\|/\\|v\\|", r"\|dv\|/\|v\| ([0-9.naN]+)"),
          ("\\|eps\\|/\\|A\\|", r"\|eps\|/\|A\| ([0-9.naN]+)"), ("e_U(1-step)", r"e_U\(1-step\) ([0-9.naN]+)"),
          ("d_noise", r"d_noise ([0-9.naN]+)"), ("e_U/d_noise", r"e_U/d_noise ([0-9.naN]+)"), ("mismatch", r"adam_mismatch ([0-9.naN]+)"),
          ("hook s", r"hook ([0-9.]+)"), ("before-step s", r"before-step ([0-9.]+)"))


def main():
    log = sys.argv[1]
    lo, hi = (int(x) for x in sys.argv[2].split("-")) if len(sys.argv) > 2 else (0, 10**9)
    run, ctl = parse_loss([log]), parse_loss([CTL_LOG])
    rows = {}
    with open(log, errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if m:
                rows[int(m.group(1))] = m.group(2)
    print("| step | lm loss | gap vs control | " + " | ".join(n for n, _ in FIELDS) + " |")
    print("|---|---|---|" + "---|" * len(FIELDS))
    for s in sorted(set(run) | set(rows)):
        if not lo <= s <= hi:
            continue
        txt = rows.get(s, "")
        vals = []
        for _, pat in FIELDS:
            m = re.search(pat, txt)
            vals.append(m.group(1) if m else "")
        gap = f"{run[s] - ctl[s]:+.6f}" if s in run and s in ctl else ""
        print(f"| {s} | {run.get(s, float('nan')):.6f} | {gap} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
