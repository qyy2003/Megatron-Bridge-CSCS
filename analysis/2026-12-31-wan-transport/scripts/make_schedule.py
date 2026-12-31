"""Brief T: schedule file for the limited link (xdc_wire.load_schedule) from rho = capacity x T0 / wire bits per step and
direction.   make_schedule.py <out.json> <T0 seconds> <wire bits per step and direction> <first step>:<rho|inf>[:<delay ms>] ...
"""
import json
import sys

out, T0, bits = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
segs = []
for a in sys.argv[4:]:
    f = a.split(":")
    rho = None if f[1] == "inf" else float(f[1])
    seg = {"step": int(f[0]), "mbit": None if rho is None else round(rho * bits / T0 / 1e6, 3), "rho_nominal": rho}
    if len(f) > 2:
        seg["delay_ms"] = float(f[2])
    segs.append(seg)
json.dump({"T0_s": T0, "wire_bits_per_step_and_direction": bits, "segments": segs}, open(out, "w"), indent=1)
print(open(out).read())
