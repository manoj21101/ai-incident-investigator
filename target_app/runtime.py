import os

# Avoid OpenMP clashes between FAISS and PyTorch on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: F401, E402  (must load before faiss)