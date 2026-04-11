# backend.py
import numpy as np

try:
    import cupy as cp
    _ = cp.array([1.0])
    xp            = cp
    GPU_AVAILABLE = True
    print("[backend] CuPy detected — training on GPU")

    mempool = cp.get_default_memory_pool()
    # Cap at 4.5 GB — leaves 1.5 GB headroom for Windows + display driver.
    # The crashed config tried to use the full 5 GB which hit the OS limit.
    mempool.set_limit(size=4_500 * 1024**2)

except Exception as e:
    import numpy as cp
    xp            = np
    GPU_AVAILABLE = False
    print(f"[backend] CuPy not available ({e}) — using NumPy (CPU)")


def to_gpu(arr):
    if not GPU_AVAILABLE:
        return arr
    if isinstance(arr, cp.ndarray):
        return arr
    return cp.asarray(arr)

def to_cpu(arr):
    if not GPU_AVAILABLE:
        return arr
    if isinstance(arr, np.ndarray):
        return arr
    return cp.asnumpy(arr)

def sync():
    if GPU_AVAILABLE:
        cp.cuda.Stream.null.synchronize()