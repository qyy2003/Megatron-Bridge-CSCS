"""Brief C: time and memory of the codec's per-part work at the 9B part shapes, one GPU (run_unit.sbatch, NPROC 1):

    TESTS=analysis/2026-12-24-codec-9b/scripts/time_parts_9b.py:1 SNAP=<snapshot with xdc-codec> sbatch ... run_unit.sbatch

Shapes (wide m x n) from 5594477's monitor logs: 4096 x 24576 (fc1), 4096 x 12352 (GDN in_proj), 4096 x 12288 (fc2),
4096 x 4096, 1024 x 4096 (K / V parts). TF32 on for fp32 matmuls (as in training). Prints one line per (shape, operation):
median seconds of 3 runs after a warm-up, and the peak extra memory of the operation. The per-rank step cost is summed on
the login node from these numbers and each rank's parts."""
import statistics
import time

import torch

from megatron.core.optimizer import xdc_codec as X

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = torch.device("cuda", 0)


def spectral(m, n, seed, decay=3.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(m, m, generator=g, device=dev))
    V, _ = torch.linalg.qr(torch.randn(n, m, generator=g, device=dev))
    s = torch.logspace(0, -decay, m, device=dev)
    return (U * s) @ V.T + 1e-3 * torch.randn(m, n, generator=g, device=dev)


def timed(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    out = []
    peak0 = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return statistics.median(out), (torch.cuda.max_memory_allocated() - peak0) / 2**30


for m, n in ((4096, 24576), (4096, 12352), (4096, 12288), (4096, 4096), (1024, 4096)):
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    p = X._Part(0, (m, n), "t", "B", dev)
    pl = X._Part(0, (m, n), "t", "B", dev, lean=True)
    persist = (torch.cuda.memory_allocated() - base) / 2**30
    M = spectral(m, n, 1)
    g = spectral(m, n, 2) + 0.3 * torch.randn(m, n, device=dev)
    D = 0.3 * torch.randn(m, n, device=dev)
    A = g + 0.5 * torch.randn(m, n, device=dev)
    dvar = torch.full((X.NB,), 1e-3, dtype=torch.float64, device=dev)
    p.update_state(M, g, D, dvar, 0.0975, 0.95, True, X.make_gen(dev, "g", 0), True)  # initial state with gains
    res = {}
    res["basis"] = timed(lambda: X.Basis.build(0.9025 * M + 0.0975 * g))
    res["state"] = timed(lambda: p.update_state(M, g, D, dvar, 0.0975, 0.95, True, X.make_gen(dev, "g", 1), False))
    res["state+gains"] = timed(lambda: p.update_state(M, g, D, dvar, 0.0975, 0.95, True, X.make_gen(dev, "g", 2), True))
    res["encodeB+bits"] = timed(lambda: (p.encode(A, "B", 1.4, X.make_gen(dev, "x", 3)), p.bits("B")))
    res["encodeE+bits"] = timed(lambda: (p.encode(A, "E", 1.89, X.make_gen(dev, "x", 4)), p.bits("E")))
    res["ns"] = timed(lambda: X.ns(torch.lerp(g, M, 0.95)))
    u = torch.rand((m, n), generator=X.make_gen(dev, "x", 3), device=dev) - 0.5
    res["bin_stats"] = timed(lambda: p.bin_stats(A, u, X.NB - 1))
    hb = X.CLOCK_HEAD_BINS[5]
    acc = 0.5 * torch.randn(m, n, device=dev)
    res["clock-nonsend"] = timed(lambda: p.encode_clock(A, A, 1.4, X.make_gen(dev, "x", 5), hb, False, None, "hold", torch.bfloat16))
    res["clock-send"] = timed(lambda: p.encode_clock(A, A, 1.4, X.make_gen(dev, "x", 6), hb, True, acc, "hold", torch.bfloat16))
    hbm = torch.arange(X.NB, device=dev) <= hb
    res["clock-state"] = timed(lambda: p.update_state_two(M, g, D, dvar, D, dvar, 2.0, hbm, 0.0975, 0.95, True, X.make_gen(dev, "g", 7), False))
    sym, ctx = p.q[: min(m, 512)].long().flatten().tolist(), p.bmap()[: min(m, 512)].flatten().tolist()
    tabs = X.rc_tables(sym, ctx)
    t0 = time.perf_counter()
    X.range_encode(sym, ctx, tabs)
    rc = (time.perf_counter() - t0) / len(sym)
    print(f"SHAPE {m}x{n}: persistent part state full {persist / 2:.3f} GiB (each of full / lean together {persist:.3f}); "
          f"per value full {(p.persistent_bytes()) / (m * n):.2f} B, lean {(pl.persistent_bytes()) / (m * n):.2f} B; "
          f"coder {rc * 1e6:.2f} us/symbol", flush=True)
    for k, (t, mem) in res.items():
        print(f"TIME {m}x{n} {k}: {t:.3f} s, peak extra {mem:.2f} GiB", flush=True)
    del p, pl, M, g, D, A, u, acc
print("ALL PASSED", flush=True)
