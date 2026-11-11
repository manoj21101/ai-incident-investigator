import os

# Avoid OpenMP clashes between FAISS and PyTorch on macOS.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Load torch's OpenMP runtime before faiss gets imported.
import torch  # noqa: F401, E402
