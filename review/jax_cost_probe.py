"""Per-update cost of the Phase 2 JAX trainer (10 seeds vmapped, batch 16, 4^3, horizon 24) on GPU.
train_multi re-jits on every call, so cost = (t(52 updates) - t(12 updates)) / 40 with compile in both.
Merges into review/results/cost_probe.json."""
import json
import time
from pathlib import Path
import jax
import src.common  # noqa: F401
import cin_p2 as ref

OUT = Path(__file__).resolve().parents[1] / "review/results/cost_probe.json"


def timed(m, train, iters):
    t0 = time.perf_counter()
    P, _ = ref.train_multi(m, train, iters=iters, batch=16, lrs=(0.003,), n_seeds=10)[0]
    jax.block_until_ready(P)
    return time.perf_counter() - t0


def main():
    rep = json.loads(OUT.read_text())
    rep["jax_backend"] = jax.default_backend()
    train = ref.gen_deliver((4, 4, 4), 2048, 1)
    res = {}
    for label, kw in (("T-R1-iso", dict(kind="T", rule="R1", iso=True)), ("cNCA-H8", dict(kind="cNCA", M=3, hidden=8)),
                      ("cNCA-H16", dict(kind="cNCA", M=3, hidden=16)), ("NCA-H8", dict(kind="NCA", M=4, hidden=8)),
                      ("Tstateless-M3", dict(kind="Tstateless", M=3))):
        m = ref.P2Model((4, 4, 4), K=1, **kw)
        timed(m, train, 2)  # warm caches / allocator
        a, b = timed(m, train, 12), timed(m, train, 212)
        res[label] = {"per_update_10_seeds_s": (b - a) / 200, "t12": a, "t212": b}
        print(label, res[label], flush=True)
    rep["jax_train_multi_10seeds_per_update_s"] = res
    OUT.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
