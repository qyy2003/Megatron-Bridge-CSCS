"""Read torch.save() files (zip format, uncompressed storages) without torch: numpy only.

load_pt(path) -> the pickled object, with every tensor replaced by a LazyTensor (file offset, dtype,
shape); LazyTensor.numpy() reads the bytes (bf16 -> float32 exactly: bf16 is the upper half of an fp32).
Only what the gradient traces of this project need (contiguous tensors, little endian).
"""
import pickle
import zipfile

import numpy as np

_DT = {"BFloat16Storage": ("bf16", 2), "FloatStorage": (np.float32, 4), "HalfStorage": (np.float16, 2),
       "DoubleStorage": (np.float64, 8), "LongStorage": (np.int64, 8), "IntStorage": (np.int32, 4),
       "BoolStorage": (np.bool_, 1)}


class _Storage:
    def __init__(self, kind, key):
        self.kind, self.key = kind, key


class LazyTensor:
    def __init__(self, path, offset, kind, storage_offset, shape, stride):
        self.path, self.offset, self.kind = path, offset, kind
        self.storage_offset, self.shape, self.stride = storage_offset, tuple(shape), tuple(stride)

    def numpy(self):
        dt, size = _DT[self.kind]
        n = int(np.prod(self.shape)) if self.shape else 1
        # contiguity check
        exp, acc = [], 1
        for s in reversed(self.shape):
            exp.append(acc)
            acc *= s
        assert tuple(reversed(exp)) == self.stride, (self.shape, self.stride)
        with open(self.path, "rb") as f:
            f.seek(self.offset + self.storage_offset * size)
            raw = f.read(n * size)
        if dt == "bf16":
            x = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return x.view(np.float32).reshape(self.shape)
        return np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<")).reshape(self.shape).copy()


class _StorageType:
    def __init__(self, name):
        self.name = name


def load_pt(path):
    z = zipfile.ZipFile(path)
    infos = {i.filename: i for i in z.infolist()}
    pkl = [n for n in infos if n.endswith("/data.pkl")][0]
    prefix = pkl[: -len("data.pkl")]
    with open(path, "rb") as raw:
        def data_offset(key):
            info = infos[prefix + "data/" + key]
            assert info.compress_type == 0
            raw.seek(info.header_offset)
            h = raw.read(30)
            assert h[:4] == b"PK\x03\x04"
            nlen, elen = int.from_bytes(h[26:28], "little"), int.from_bytes(h[28:30], "little")
            return info.header_offset + 30 + nlen + elen

        def rebuild_tensor(storage, storage_offset, size, stride, *rest):
            return LazyTensor(path, data_offset(storage.key), storage.kind, storage_offset, size, stride)

        class U(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return rebuild_tensor
                if module == "torch" and name.endswith("Storage"):
                    return _StorageType(name)
                if module == "collections" and name == "OrderedDict":
                    import collections
                    return collections.OrderedDict
                if module == "torch" and name == "Size":
                    return tuple
                raise pickle.UnpicklingError(f"unexpected global {module}.{name}")

            def persistent_load(self, pid):
                # ('storage', storage_type, key, location, numel)
                assert pid[0] == "storage"
                return _Storage(pid[1].name, pid[2])

        import io
        obj = U(io.BytesIO(z.read(pkl))).load()
    return obj
