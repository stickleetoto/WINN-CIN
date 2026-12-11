"""V2/V3/V4 micro-probes (seconds of GPU time; no experiment-scale training).

1. E3 null model: how many E3 validation layouts are solved by doing nothing (all gates closed)?
2. Throughput of one training update for each candidate family, to ground the V4 compute budget:
   - CIN-T-R1-iso (torch, 4^3, batch 16, horizon 24 / 48)
   - Phase 2 JAX train_multi for T, cNCA(width 8/16), NCA, Tstateless (4^3, batch 16, 10 seeds vmapped, horizon 24)
   - official DT recall 2D width 128 (maze 9, batch 50, 30 iters + progressive) and 1D width 400 (prefix 32, batch 100)
3. CIN inference cost per step vs lattice size (eager PyTorch, batch 64) to show launch-overhead regime.
Writes review/results/cost_probe.json."""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

import src.common  # noqa: F401
from src.face import IsoRule, face_mask
import cin_p2 as ref

ROOT = Path(__file__).resolve().parents[1]
DEV = Path(os.environ["DEV"])
OUT = ROOT / "review/results/cost_probe.json"


def sync_time(fn, reps):
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def main():
    rep = {}
    # 1. E3 null model on the E3 validation layouts (seed 3102, 16 samples, 4^3)
    val = ref.gen_deliver((4, 4, 4), 16, 3102, T=24)
    rep["e3_validation_composition"] = {"n": 16, "target_label_zero(no connected source)": int((val["tgt"][:, 0] == 0).sum()),
                                        "all_connected": int(val["all_conn"].sum()),
                                        "mixed": int((val["any_conn"] & ~val["all_conn"]).sum())}
    import jax
    import jax.numpy as jnp
    md = ref.P2Model((4, 4, 4), rule="R1", iso=True)
    null = {"aiso": jnp.zeros((1, 4)), "kap": jnp.zeros((1, 2))}
    ok, _, _ = ref.evaluate(md, null, val, chunk=16)
    rep["e3_null_model_validation_success"] = float(ok[0])
    print("E3 null", rep["e3_null_model_validation_success"], rep["e3_validation_composition"], flush=True)

    # 2a. CIN torch update
    data = ref.gen_deliver((4, 4, 4), 256, 3101, T=1)
    rule = IsoRule(3).cuda()
    opt = torch.optim.Adam(rule.parameters(), 1e-3)
    T = lambda k: torch.as_tensor(data[k][:16], device="cuda")
    goal, mass0, valid, tgt, scale = T("X"), T("inj")[:, 0], face_mask(T("cm")), T("tgt")[:, 0], T("scale")

    def cin_update(H):
        def f():
            g, m = torch.zeros_like(valid), mass0
            for _ in range(H):
                g, m = rule(g, m, goal, valid)
            loss = (((m * goal[:, 0]).flatten(1).sum(1) - tgt) / scale).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return f
    rep["cin_torch_update_s"] = {f"H{H}": sync_time(cin_update(H), 20) for H in (24, 48)}
    print("cin", rep["cin_torch_update_s"], flush=True)

    # 2b. Phase 2 JAX train_multi (10 seeds vmapped) on GPU
    rep["jax_train_multi_10seeds_per_update_s"] = {}
    train = ref.gen_deliver((4, 4, 4), 2048, 1)
    for label, kw in (("T-R1-iso", dict(kind="T", rule="R1", iso=True)), ("cNCA-H8", dict(kind="cNCA", M=3, hidden=8)),
                      ("cNCA-H16", dict(kind="cNCA", M=3, hidden=16)), ("NCA-H8", dict(kind="NCA", M=4, hidden=8)),
                      ("Tstateless-M3", dict(kind="Tstateless", M=3))):
        m = ref.P2Model((4, 4, 4), K=1, **kw)
        t0 = time.perf_counter()
        ref.train_multi(m, train, iters=2, batch=16, lrs=(0.003,), n_seeds=10)
        compile_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ref.train_multi(m, train, iters=42, batch=16, lrs=(0.003,), n_seeds=10)
        per = (time.perf_counter() - t0 - compile_s) / 40  # subtract compile + 2-update run approx
        rep["jax_train_multi_10seeds_per_update_s"][label] = {"approx_per_update": per, "compile_plus_2_updates": compile_s}
        print(label, rep["jax_train_multi_10seeds_per_update_s"][label], flush=True)

    # 2c. official DT training steps (one progressive step = max-iter pass + progressive pass)
    sys.path[:0] = [str(DEV / "external/deep-thinking"), str(DEV / "external/easy-to-hard-data")]
    from deepthinking import models
    from deepthinking.utils.training import get_output_for_prog_loss
    import random
    random.seed(0)
    rep["dt_official_train_step_s"] = {}
    for task, dim, width, B, L, alpha in (("mazes", 2, 128, 50, 24, 0.01), ("prefix_sums", 1, 400, 100, 32, 1.0)):
        net = getattr(models, f"dt_net_recall_{dim}d")(width=width, in_channels=3 if dim == 2 else 1).cuda().train()
        o = torch.optim.Adam(net.parameters(), 1e-3)
        x = torch.rand((B, 3, L, L) if dim == 2 else (B, 1, L), device="cuda")
        y = torch.randint(0, 2, (B, L * L if dim == 2 else L), device="cuda")
        ce = torch.nn.CrossEntropyLoss()

        def step():
            out, _ = net(x, iters_to_do=30)
            loss = (1 - alpha) * ce(out.flatten(2), y)
            p, _ = get_output_for_prog_loss(x, 30, net)
            loss = loss + alpha * ce(p.flatten(2), y)
            o.zero_grad()
            loss.backward()
            o.step()
        rep["dt_official_train_step_s"][task] = sync_time(step, 5)
        print(task, rep["dt_official_train_step_s"][task], flush=True)
        del net, o

    # 3. CIN inference per step vs size
    rep["cin_infer_ms_per_step_batch64"] = {}
    with torch.no_grad():
        for n in (4, 8, 12, 16, 24, 32):
            d = ref.gen_deliver((n,) * 3, 64, 11, T=1)
            G = torch.as_tensor(d["X"], device="cuda")
            M = torch.as_tensor(d["inj"][:, 0], device="cuda")
            V = face_mask(torch.as_tensor(d["cm"], device="cuda"))
            st = [torch.zeros_like(V), M]

            def one():
                st[0], st[1] = rule(st[0], st[1], G, V)
            rep["cin_infer_ms_per_step_batch64"][f"{n}^3"] = 1000 * sync_time(one, 200)
    print("infer", rep["cin_infer_ms_per_step_batch64"], flush=True)
    rep["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    OUT.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
