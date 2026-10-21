"""Check the environment: versions, which device PyTorch will use, and a small speed test."""
import platform
import sys
import time

import torch

from robovad.device import get_device


def time_matmul(device: torch.device, n: int = 2048, reps: int = 20) -> float:
    """Average seconds per n-by-n matrix multiply on `device`."""
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)

    def sync():
        # GPU work is queued asynchronously; wait for it so the timing is honest.
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(3):  # warm-up: the first calls include one-time setup cost
        a @ b
    sync()
    start = time.perf_counter()
    for _ in range(reps):
        a @ b
    sync()
    return (time.perf_counter() - start) / reps


def main() -> None:
    print(f"Python   {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    print(f"PyTorch  {torch.__version__}")
    print(f"MPS built into this PyTorch: {torch.backends.mps.is_built()}")
    print(f"MPS available on this Mac:   {torch.backends.mps.is_available()}")

    device = get_device()
    print(f"Device the project will use: {device}")

    cpu_s = time_matmul(torch.device("cpu"))
    print(f"CPU: {cpu_s * 1000:.1f} ms per 2048x2048 matmul")
    if device.type != "cpu":
        dev_s = time_matmul(device)
        print(f"{device.type.upper()}: {dev_s * 1000:.1f} ms per matmul ({cpu_s / dev_s:.1f}x faster than CPU)")


if __name__ == "__main__":
    main()
