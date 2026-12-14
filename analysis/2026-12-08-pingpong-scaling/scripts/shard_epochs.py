import json, struct, sys, numpy as np
C = "/iopsstor/scratch/cscs/yqin/mbcscs/cache/dataset_index"
rows = []
for h in open(sys.argv[1]).read().split():
    d = json.load(open(f"{C}/{h}-GPTDataset-train-description.txt"))
    with open(d["dataset_path"] + ".idx", "rb") as f:
        assert f.read(9) == b"MMIDIDX\x00\x00"
        f.read(8 + 1)                      # version, dtype code
        seqs, docs = struct.unpack("<QQ", f.read(16))
    ndoc_train = round(0.999 * (docs - 1))   # document_count includes the leading 0
    di = np.load(f"{C}/{h}-GPTDataset-train-document_index.npy", mmap_mode="r").shape[0]
    si = np.load(f"{C}/{h}-GPTDataset-train-sample_index.npy", mmap_mode="r").shape[0] - 1
    rows.append((di / ndoc_train, si, d["num_samples"], d["dataset_path"].split("/qwen35/")[1]))
ep = np.array([r[0] for r in rows]); ratio = np.array([r[1] / r[2] for r in rows])
print("shards", len(rows), "epochs (doc_index / train docs) min %.4f max %.4f" % (ep.min(), ep.max()))
print("samples per epoch / target: min %.1f median %.1f" % (ratio.min(), np.median(ratio)))
print("sum of per-shard targets", sum(r[2] for r in rows))
for r in sorted(rows, key=lambda r: r[1] / r[2])[:3]: print("  tightest:", r)
