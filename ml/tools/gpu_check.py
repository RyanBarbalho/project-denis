"""Sanity check for the GPUs visible to this process.

Per GPU: allocate and verify ~20 GiB, compare a matmul against the CPU, and
measure fp16 matmul throughput. Then check peer access and copies between
every pair of visible GPUs.

Run with CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA indices match nvidia-smi.
"""

import time

import torch


def check_device(i: int, mem_gib: int = 20, size: int = 8192, iters: int = 20) -> None:
    dev = f"cuda:{i}"
    props = torch.cuda.get_device_properties(i)

    # Memory: write a known value over ~mem_gib GiB and read it back.
    x = torch.full((mem_gib * 2**30 // 4,), 1.0, device=dev)
    mem_ok = x.sum().item() == x.numel()
    del x
    torch.cuda.empty_cache()

    # Correctness: GPU matmul vs CPU (TF32 and summation order explain ~1e-3).
    a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
    max_err = ((a.to(dev) @ b.to(dev)).cpu() - a @ b).abs().max().item()

    # Throughput: fp16 matmul, after a short warm-up.
    a = torch.randn(size, size, device=dev, dtype=torch.half)
    b = torch.randn_like(a)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize(i)
    t0 = time.time()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize(i)
    tflops = iters * 2 * size**3 / (time.time() - t0) / 1e12

    print(
        f"[{dev}] {props.name} {props.total_memory / 2**30:.1f} GiB | "
        f"mem{mem_gib}GiB={'ok' if mem_ok else 'FAIL'} | "
        f"max_err={max_err:.1e} | fp16 {tflops:.1f} TFLOPS"
    )


def check_pairs(n: int) -> None:
    for i in range(n):
        for j in range(i + 1, n):
            t = torch.arange(10**7, device=f"cuda:{i}", dtype=torch.float32)
            ok = torch.equal(t.to(f"cuda:{j}").to(f"cuda:{i}"), t)
            print(
                f"cuda:{i}<->cuda:{j} P2P={torch.cuda.can_device_access_peer(i, j)} "
                f"copy={'ok' if ok else 'FAIL'}"
            )


def main() -> None:
    n = torch.cuda.device_count()
    print(f"torch {torch.__version__} | CUDA {torch.version.cuda} | visible GPUs: {n}")
    for i in range(n):
        check_device(i)
    check_pairs(n)


if __name__ == "__main__":
    main()
