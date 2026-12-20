"""Petite etape deterministe de reference (hash de sortie identique avant/apres)."""
import hashlib
import os

import numpy as np


def compute(ctx):
    rng = np.random.default_rng(12345)
    a = rng.standard_normal((1200, 600)).astype(np.float32)
    b = rng.standard_normal((600, 300)).astype(np.float32)
    c = a @ b
    arr = np.ascontiguousarray(c, dtype=np.float32)
    data = arr.tobytes()
    sha = hashlib.sha256(data).hexdigest()
    out_dir = ctx["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ref.bin"), "wb") as f:
        f.write(data)
    return {
        "metrics": {"sha256": sha, "sum": float(arr.astype(np.float64).sum()),
                    "bytes": len(data)},
        "outputs": [{"name": "ref.bin", "bytes": len(data)}],
    }
