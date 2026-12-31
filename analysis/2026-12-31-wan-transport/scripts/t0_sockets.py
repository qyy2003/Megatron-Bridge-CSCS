"""Brief T, stage T0: plain TCP sockets between two compute nodes of one job (inside the training container).

One task per node (srun -N2 --ntasks-per-node=1). Task 0 (SLURM_NODEID 0) is the server, task 1 the client.
For every IPv4 address of the server node the client measures: connect (allowed / refused / timeout), round-trip
time of 64-byte ping-pongs (TCP_NODELAY), and throughput in both directions with 1 and 4 streams.
Rendezvous through files in the directory given as argv[1] (shared file system). Result: JSON lines on stdout
and argv[1]/t0_result.json.
"""
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time

PORT = 29700
CHUNK = 1 << 20
SECS = float(os.environ.get("T0_SECS", "4"))
NPING = 2000


def addrs():
    res = []
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            f = line.split()
            if f[1] != "lo":
                res.append((f[1], f[3].split("/")[0]))
    except OSError:
        pass
    if not res:  # no ip tool in the container: SIOCGIFADDR per interface
        import fcntl
        import struct
        for ifc in sorted(os.listdir("/sys/class/net")):
            if ifc == "lo":
                continue
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                a = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifc[:15].encode()))[20:24]
                res.append((ifc, socket.inet_ntoa(a)))
            except OSError:
                pass
            finally:
                s.close()
    return res


def link_info():
    info = {}
    for ifc in sorted(os.listdir("/sys/class/net")):
        d = {}
        for k in ("mtu", "speed", "operstate"):
            try:
                d[k] = open(f"/sys/class/net/{ifc}/{k}").read().strip()
            except OSError:
                d[k] = None
        info[ifc] = d
    return info


def recvn(s, n):
    buf = bytearray()
    while len(buf) < n:
        b = s.recv(n - len(buf))
        if not b:
            raise EOFError
        buf += b
    return bytes(buf)


def serve_conn(c):
    try:
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        mode = recvn(c, 1)
        if mode == b"P":  # echo
            while True:
                try:
                    c.sendall(recvn(c, 64))
                except EOFError:
                    break
        elif mode == b"S":  # sink: count until EOF of the write side, answer the total
            n = 0
            while True:
                b = c.recv(CHUNK)
                if not b:
                    break
                n += len(b)
            c.sendall(n.to_bytes(8, "big"))
        elif mode == b"G":  # generate for SECS seconds
            payload = os.urandom(CHUNK)
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < SECS:
                c.sendall(payload)
    finally:
        c.close()


def server(rdv):
    ls = socket.socket()
    ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    ls.bind(("0.0.0.0", PORT))
    ls.listen(64)
    ls.settimeout(1.0)
    json.dump({"host": socket.gethostname(), "addrs": addrs(), "links": link_info()}, open(rdv + "/t0_server.json.tmp", "w"))
    os.replace(rdv + "/t0_server.json.tmp", rdv + "/t0_server.json")
    t_end = time.time() + 420
    while not os.path.exists(rdv + "/t0_done") and time.time() < t_end:
        try:
            c, _ = ls.accept()
        except socket.timeout:
            continue
        threading.Thread(target=serve_conn, args=(c,), daemon=True).start()
    print("server: done", flush=True)


def conn(ip, mode):
    s = socket.create_connection((ip, PORT), timeout=5)
    s.settimeout(60)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall(mode)
    return s


def up(ip, res, i):  # client -> server
    s = conn(ip, b"S")
    payload = os.urandom(CHUNK)
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < SECS:
        s.sendall(payload)
        n += CHUNK
    s.shutdown(socket.SHUT_WR)
    got = int.from_bytes(recvn(s, 8), "big")
    res[i] = (got, time.perf_counter() - t0, got == n)
    s.close()


def down(ip, res, i):  # server -> client
    s = conn(ip, b"G")
    n = 0
    t0 = time.perf_counter()
    while True:
        b = s.recv(CHUNK)
        if not b:
            break
        n += len(b)
    res[i] = (n, time.perf_counter() - t0, True)
    s.close()


def streams(fn, ip, k):
    res = [None] * k
    th = [threading.Thread(target=fn, args=(ip, res, i)) for i in range(k)]
    t0 = time.perf_counter()
    for t in th:
        t.start()
    for t in th:
        t.join()
    dt = time.perf_counter() - t0
    tot = sum(r[0] for r in res)
    return {"streams": k, "bytes": tot, "secs": round(dt, 3), "gbit_s": round(tot * 8 / dt / 1e9, 2), "complete": all(r[2] for r in res)}


def client(rdv):
    t_end = time.time() + 120
    while not os.path.exists(rdv + "/t0_server.json"):
        if time.time() > t_end:
            print("client: no server file", flush=True)
            return 1
        time.sleep(0.5)
    time.sleep(1.0)
    srv = json.load(open(rdv + "/t0_server.json"))
    out = {"server": srv, "client": {"host": socket.gethostname(), "addrs": addrs(), "links": link_info()}, "tests": []}
    for ifc, ip in srv["addrs"]:
        r = {"server_if": ifc, "server_ip": ip}
        try:
            s = conn(ip, b"P")
        except OSError as e:
            r["connect"] = f"FAILED: {type(e).__name__}: {e}"
            out["tests"].append(r)
            print(json.dumps(r), flush=True)
            continue
        r["connect"] = "ok"
        r["client_ip"] = s.getsockname()[0]
        msg = b"x" * 64
        ts = []
        for _ in range(NPING):
            t0 = time.perf_counter()
            s.sendall(msg)
            recvn(s, 64)
            ts.append(time.perf_counter() - t0)
        s.close()
        ts = sorted(ts[100:])
        r["rtt_us"] = {"median": round(statistics.median(ts) * 1e6, 1), "p10": round(ts[len(ts) // 10] * 1e6, 1),
                       "p90": round(ts[len(ts) * 9 // 10] * 1e6, 1), "p99": round(ts[len(ts) * 99 // 100] * 1e6, 1),
                       "max": round(ts[-1] * 1e6, 1)}
        r["up"] = [streams(up, ip, k) for k in (1, 4)]
        r["down"] = [streams(down, ip, k) for k in (1, 4)]
        out["tests"].append(r)
        print(json.dumps(r), flush=True)
    json.dump(out, open(rdv + "/t0_result.json", "w"), indent=1)
    open(rdv + "/t0_done", "w").close()
    return 0


if __name__ == "__main__":
    rdv = sys.argv[1]
    node = int(os.environ.get("SLURM_NODEID", "0"))
    print(f"task node {node} on {socket.gethostname()}: addrs {addrs()}", flush=True)
    sys.exit(server(rdv) if node == 0 else client(rdv))
