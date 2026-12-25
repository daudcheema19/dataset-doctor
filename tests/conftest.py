"""One thread per test worker. Several workers using every core each stall on a busy machine."""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
