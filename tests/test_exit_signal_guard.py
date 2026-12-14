"""Exit-signal path: ExitSignalGuard (train/pretrain.py) and rank_wrapper.sh forwarding.

Job 5596507: USR1 reached the trainer but Bridge's flag was never set. Checks, without GPUs/torch:
  1. the guard's handler sets the flag, also after a Python-level or C-level replacement of the
     handler and after the signal was blocked in the main thread (all re-installed at a step end);
  2. the request file sets the flag;
  3. Bridge's DistributedSignalHandler still keeps its flag in ``_signal_received``;
  4. rank_wrapper.sh: a signal in the SIG_IGN window (before the handler exists) is dropped without
     killing the trainer; a later one is forwarded and written to $EXIT_REQUEST_FILE.

Run: python3.11 tests/test_exit_signal_guard.py   (login node is fine: no GPU, a few seconds)
"""
import ctypes
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mbcscs_pretrain", ROOT / "train" / "pretrain.py")
pt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pt)
SIG = signal.SIGUSR1


def ctx(flag, step=1):
    return SimpleNamespace(state=SimpleNamespace(signal_handler=flag, train_state=SimpleNamespace(step=step)))


def deliver():
    os.kill(os.getpid(), SIG)
    for _ in range(100):  # the Python-level handler runs at the next bytecode boundary
        time.sleep(0.001)


def test_guard(tmp):
    flag = SimpleNamespace(_signal_received=False)
    signal.signal(SIG, signal.SIG_IGN)  # as inherited from rank_wrapper.sh's subshell
    signal.signal(SIG, lambda *a: None)  # stands in for Bridge's handler
    req = tmp / "exit-request"
    g = pt.ExitSignalGuard(SIG, str(req))
    g.on_train_start(ctx(flag))
    assert g.c_addr not in (None, 0, 1), g.c_addr
    g.on_train_step_end(ctx(flag, 1))
    assert not g.seen and not flag._signal_received, g.seen  # nothing changed: nothing to report
    deliver()
    assert flag._signal_received, "guard handler did not set the flag"

    # Python-level replacement
    flag._signal_received = False
    signal.signal(SIG, lambda *a: None)
    g.on_train_step_end(ctx(flag, 2))
    assert any(k.startswith("Python handler") for k in g.seen), g.seen
    deliver()
    assert flag._signal_received, "not re-installed after a Python-level replacement"

    # C-level replacement (a library calling sigaction directly): Python's table does not see it
    flag._signal_received = False
    pt._libc().signal(int(SIG), ctypes.c_void_p(1))  # SIG_IGN behind Python's back
    assert signal.getsignal(SIG) is g.handler
    assert pt.c_signal_handler(SIG) == 1
    deliver()
    assert not flag._signal_received, "C-level SIG_IGN should have swallowed the signal"
    g.on_train_step_end(ctx(flag, 3))
    assert any(k.startswith("kernel handler is SIG_IGN") for k in g.seen), g.seen
    deliver()
    assert flag._signal_received, "not re-installed after a C-level replacement"

    # blocked in the main thread: pending until the step end unblocks it
    flag._signal_received = False
    signal.pthread_sigmask(signal.SIG_BLOCK, [SIG])
    deliver()
    assert not flag._signal_received
    g.on_train_step_end(ctx(flag, 4))
    deliver()
    assert flag._signal_received, "blocked signal not delivered after the step end"
    assert "blocked in the main thread" in g.seen, g.seen

    # request file
    flag._signal_received = False
    g.on_train_step_end(ctx(flag, 5))
    assert not flag._signal_received
    req.write_text("12:00:00 rank 0 SIGUSR1\n")
    g.on_train_step_end(ctx(flag, 6))
    assert flag._signal_received, "request file did not set the flag"
    assert len(g.seen) == 3, g.seen  # Python, kernel, blocked; clean step ends add nothing
    print("guard: OK", sorted(g.seen))
    print("  describe:", pt.describe_address(g.c_addr))


def test_bridge_flag_name():
    src = (ROOT / "Megatron-Bridge/src/megatron/bridge/training/utils/sig_utils.py").read_text()
    assert "self._signal_received = True" in src and "all_gather_item(self._signal_received" in src
    st = (ROOT / "Megatron-Bridge/src/megatron/bridge/training/state.py").read_text()
    assert "def signal_handler(self)" in st
    print("bridge flag name: OK")


TRAINER = textwrap.dedent("""
    import importlib.util, signal, sys, time
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("p", sys.argv[1]); p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    assert signal.getsignal(signal.SIGUSR1) == signal.SIG_IGN, signal.getsignal(signal.SIGUSR1)
    time.sleep(1.5)                      # SIG_IGN window: the test signals the wrapper here
    flag = SimpleNamespace(_signal_received=False)
    st = SimpleNamespace(signal_handler=flag, train_state=SimpleNamespace(step=0))
    g = p.ExitSignalGuard(signal.SIGUSR1, "")
    g.on_train_start(SimpleNamespace(state=st))
    print("READY", flush=True)
    t = time.time()
    while not flag._signal_received and time.time() - t < 20:
        time.sleep(0.01)
    print("FLAG" if flag._signal_received else "NOFLAG", flush=True)
    sys.exit(0 if flag._signal_received else 3)
""")


def test_wrapper(tmp):
    stub = tmp / "bin"
    stub.mkdir()
    (stub / "numactl").write_text('#!/bin/bash\nwhile [[ $1 == --* ]]; do shift; done\nexec "$@"\n')
    (stub / "numactl").chmod(0o755)
    (tmp / "trainer.py").write_text(TRAINER)
    req = tmp / "wrapper-request"
    env = dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}", SLURM_LOCALID="0", SLURM_PROCID="0",
               EXIT_SIGNAL="USR1", EXIT_REQUEST_FILE=str(req), NETLOG="0", NSYS="0")
    p = subprocess.Popen(["bash", str(ROOT / "train/rank_wrapper.sh"), sys.executable, str(tmp / "trainer.py"),
                          str(ROOT / "train/pretrain.py")], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    time.sleep(0.7)
    p.send_signal(SIG)  # before the handler: dropped, trainer must survive
    out = []
    for line in p.stdout:
        out.append(line.rstrip())
        if line.startswith("READY"):
            time.sleep(0.2)
            p.send_signal(SIG)
    rc = p.wait(timeout=30)
    text = "\n".join(out)
    assert rc == 0, f"wrapper rc {rc}\n{text}"
    assert "FLAG" in out and text.count("forwarded to the trainer") == 2, text
    assert "[exit signal] rank" in text, text
    assert len(req.read_text().splitlines()) == 2, req.read_text()
    print("wrapper: OK (early signal dropped, later one forwarded; request file has 2 lines)")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_guard(Path(d))
        test_bridge_flag_name()
        test_wrapper(Path(d))
    print("ALL OK")
