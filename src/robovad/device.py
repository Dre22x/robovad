"""Pick the best available compute device so the same code runs on a Mac or an AWS GPU."""
import torch


def get_device() -> torch.device:
    """Return CUDA (NVIDIA GPU, e.g. on AWS), else MPS (Apple GPU), else CPU.

    If an operation is not yet supported on MPS, run with the environment variable
    PYTORCH_ENABLE_MPS_FALLBACK=1 so that op falls back to the CPU instead of crashing.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
