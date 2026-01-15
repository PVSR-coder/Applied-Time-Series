import torch
import time

def benchmark_matmul(size=10000):
    times = {}

    for device in ["cuda", "cpu"]:
        print(f"\nTesting on: {device.upper()}")

        # Create tensors
        a = torch.randn(size, size, device=device)
        b = torch.randn(size, size, device=device)

        if device == "cuda":
            torch.cuda.synchronize()

        start = time.time()
        c = a @ b
        if device == "cuda":
            torch.cuda.synchronize()

        elapsed = time.time() - start
        times[device] = elapsed

        print(f"{device} time: {elapsed:.4f} seconds")

    print(f"\nGPU is {times['cpu'] / times['cuda']:.2f}x faster for matmul!")

benchmark_matmul()
