"""Compare the token spans of the samples two runs draw from Megatron's dataset cache (seek-based npy reads)."""
import ast, struct, sys, json, os, hashlib, glob
C = "/iopsstor/scratch/cscs/yqin/mbcscs/cache/dataset_index"
CODES = {("i",1):"b",("u",1):"B",("i",2):"h",("u",2):"H",("i",4):"i",("u",4):"I",("i",8):"q",("u",8):"Q"}
class Npy:
    def __init__(self, path):
        self.f = open(path, "rb"); assert self.f.read(6) == b"\x93NUMPY"
        major = self.f.read(2)[0]
        hl = struct.unpack("<H" if major == 1 else "<I", self.f.read(2 if major == 1 else 4))[0]
        h = ast.literal_eval(self.f.read(hl).decode()); self.off = self.f.tell()
        self.size = int(h["descr"][2:]); self.code = CODES[(h["descr"][1], self.size)]
    def get(self, i, n=1):
        self.f.seek(self.off + i * self.size)
        return struct.unpack("<%d%s" % (n, self.code), self.f.read(n * self.size))
def gpt_hash(d):
    return hashlib.md5(json.dumps(d, indent=4).encode("utf-8")).hexdigest()
def spans(hsh, split, idxs):
    desc = json.load(open(f"{C}/{hsh}-BlendedDataset-{split}-description.txt"))
    di = Npy(f"{C}/{hsh}-BlendedDataset-{split}-dataset_index.npy"); si = Npy(f"{C}/{hsh}-BlendedDataset-{split}-dataset_sample_index.npy")
    out, opened = {}, {}
    for i in idxs:
        ds = di.get(i)[0]; k = si.get(i)[0]
        if ds not in opened:
            h = gpt_hash(desc["datasets"][ds])
            opened[ds] = [Npy(f"{C}/{h}-GPTDataset-{split}-{n}.npy") for n in ("document_index", "sample_index", "shuffle_index")]
        doc, smp, shf = opened[ds]
        j = shf.get(k)[0]; b0, o0, b1, o1 = smp.get(2 * j, 4)
        out[i] = (ds, doc.get(b0, b1 - b0 + 1), o0, o1)
    for v in opened.values():
        for x in v: x.f.close()
    return out
if __name__ == "__main__":
    split, ha, hb, ranges = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    for r in ranges:
        lo, hi = map(int, r.split("-"))
        A, B = spans(ha, split, range(lo, hi)), spans(hb, split, range(lo, hi))
        same = sum(A[i] == B[i] for i in A)
        print(f"{split} samples {lo}-{hi - 1}: same token span {same} / {hi - lo}")
