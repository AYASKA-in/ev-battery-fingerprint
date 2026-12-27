"""Safe reader for EVBattery .pkl snippets (legacy torch.save format holding numpy data).
Only numpy array reconstruction is allowed; any other class is refused."""
import io, pickle

_ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
            ("numpy", "dtype"), ("_codecs", "encode"),
            ("numpy._core.multiarray", "_reconstruct"), ("collections", "OrderedDict"), ("numpy.core.multiarray", "scalar")}

class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            if module.startswith("numpy"):
                import numpy.core.multiarray as ma, numpy as np
                return {"scalar": ma.scalar, "_reconstruct": ma._reconstruct, "ndarray": np.ndarray, "dtype": np.dtype}[name]
            if module == "collections":
                import collections; return collections.OrderedDict
            import _codecs; return _codecs.encode
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")
    def persistent_load(self, pid):
        raise pickle.UnpicklingError("torch storages not expected")

def load_snippet(b: bytes):
    f = io.BytesIO(b)
    for _ in range(3):  # magic number, protocol, sys_info
        pickle.load(f)
    return _SafeUnpickler(f, encoding="latin1").load()
