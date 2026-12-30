import csv, subprocess, time
import numpy as np
import jax
import jax.numpy as jnp


def git_hash():
    try:
        return (subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip())
    except Exception:
        return "nogit"


def check_accuracy(fn_test, fn_oracle, args):
    out_test = fn_test(*args)
    out_ref = fn_oracle(*args)
    errs = jax.tree_util.tree_map(lambda a, b: float(jnp.max(jnp.abs(a - b))), out_test, out_ref)
    return max(jax.tree_util.tree_leaves(errs))


def benchmark_fn(fn, args, warmup=15, iters=100):
    # 1. Warmup: triggers JIT compilation + wakes GPU clocks/caches
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)

    l2_buf = jax.device_put(jnp.zeros(32 * 1024 * 1024, dtype=jnp.float32))  # 128 MB
    flush_l2 = jax.jit(lambda x: x + 1.0, donate_argnums=(0,))

    # 2. Timed steady-state loop
    times_ms = []
    for _ in range(iters):
        l2_buf = flush_l2(l2_buf)
        jax.block_until_ready(l2_buf)   # finish eviction BEFORE starting timer

        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    arr = np.array(times_ms)
    return {"median_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95)), "min_ms": float(np.min(arr))}


def log_result(csv_path, tag, config_name, dtype, max_err, stats):
    row = {
        "commit": git_hash(),
        "tag": tag,
        "config": config_name,
        "dtype": str(dtype),
        "max_err": f"{max_err:.3e}",
        "median_ms": f"{stats['median_ms']:.4f}",
        "p95_ms": f"{stats['p95_ms']:.4f}",
        "min_ms": f"{stats['min_ms']:.4f}"}
    write_header = False
    try:
        with open(csv_path, "r"):
            pass
    except FileNotFoundError:
        write_header = True
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    import argparse
    import jax.random as jrd
    from model import Transformer_QGA_SwiGLU

    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--iters", type=int, default=None)
    args = parser.parse_args()

    backend = jax.default_backend()
    print(f"Backend: {backend} | Devices: {jax.devices()}")

    # 1. Fast accuracy gate on a tiny shape (runs in <1s)
    tiny_model = Transformer_QGA_SwiGLU(depth=2, trans_hidden_dim=8, input_dim=16, out_dim=16, MLP_hidden_dim=32, Hq=4, Hkv=2, key=jrd.PRNGKey(0))
    X_tiny = jax.device_put(jrd.normal(jrd.PRNGKey(1), (8, 16)))
    # Match your forward readout shape: (8, 16) for per-token, or (16,) for summed
    g_tiny = jax.device_put(jrd.normal(jrd.PRNGKey(2), (8, 16)))

    manual_fn = jax.jit(lambda m, x, g: m.backwardgrad(g, *m.forward_training(x)[1:]))

    def oracle_fn(m, x, g):
        _, vjp_fn = jax.vjp(lambda mod: mod(x), m)
        (hm,) = vjp_fn(g)
        return hm.out_matrix, (hm.Trans_params, hm.SwiGLU_params, hm.qk_norml_params, hm.rmsnorm_params)

    max_err = check_accuracy(manual_fn, oracle_fn, (tiny_model, X_tiny, g_tiny))
    print(f"Accuracy check max_err: {max_err:.3e}")
    assert max_err < 1e-4, f"Gradient mismatch! max_err={max_err}"

    # 2. Speed benchmark (automatically scales iterations down on CPU)
    warmup = 2 if backend == "cpu" else 15
    iters = args.iters if args.iters is not None else (5 if backend == "cpu" else 100)

    model = Transformer_QGA_SwiGLU(depth=6, trans_hidden_dim=64, input_dim=512, out_dim=512, MLP_hidden_dim=1365, Hq=8, Hkv=2, key=jrd.PRNGKey(0))
    X = jax.device_put(jrd.normal(jrd.PRNGKey(1), (256, 512)))
    err_grad = jax.device_put(jrd.normal(jrd.PRNGKey(2), (256, 512)))  # (512,) if summed

    stats = benchmark_fn(manual_fn, (model, X, err_grad), warmup=warmup, iters=iters)
    print(stats)
    log_result("bench_log.csv", args.tag, "M256_D512_L6", X.dtype, max_err, stats)
