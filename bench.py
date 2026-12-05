"""Pinned vs unpinned Windows R9700 VM: the GPU work that depends on where the
VM's CPUs run. One JSON line per round, then the medians."""
import json, statistics, time, torch

dev = torch.device("cuda")
torch.cuda.init()
print("device:", torch.cuda.get_device_name(0), "torch", torch.__version__)

def timed(fn, n):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t

def bandwidth(pinned):
    mb = 512
    host = torch.empty(mb * 2**20, dtype=torch.uint8, pin_memory=pinned)
    gpu = torch.empty_like(host, device=dev)
    h2d = timed(lambda: gpu.copy_(host, non_blocking=pinned), 20)
    d2h = timed(lambda: host.copy_(gpu, non_blocking=pinned), 20)
    return 20 * mb / 1024 / h2d, 20 * mb / 1024 / d2h

def matmul():
    n = 8192
    a = torch.randn(n, n, device=dev, dtype=torch.float16)
    b = torch.randn(n, n, device=dev, dtype=torch.float16)
    a @ b
    s = timed(lambda: a @ b, 30)
    return 30 * 2 * n**3 / s / 1e12

def launch_us():
    x = torch.zeros(16, device=dev)
    x.add_(1)
    return timed(lambda: x.add_(1), 5000) / 5000 * 1e6

def roundtrip_ms():
    # A training loop's host side: a CPU batch, to the GPU, compute, a scalar back.
    def step():
        b = torch.randn(256, 1024).to(dev)
        (b @ b.T).sum().item()
    step()
    return timed(step, 500) / 500 * 1e3

rounds = []
for r in range(5):
    ph2d, pd2h = bandwidth(True)
    gh2d, gd2h = bandwidth(False)
    row = {"round": r, "h2d_pinned_GBs": ph2d, "d2h_pinned_GBs": pd2h,
           "h2d_pageable_GBs": gh2d, "d2h_pageable_GBs": gd2h,
           "matmul_fp16_TFLOPS": matmul(), "launch_us": launch_us(),
           "roundtrip_ms": roundtrip_ms()}
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))
    rounds.append(row)
med = {k: round(statistics.median(r[k] for r in rounds), 3) for k in rounds[0] if k != "round"}
print("MEDIAN " + json.dumps(med))
