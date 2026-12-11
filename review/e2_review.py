"""V3 independent overthinking analysis (evaluation only, no training).

(a) Replays Phase 2 G-1 val_4/big_6/big_8 with the ORIGINAL JAX code path (cin_p2.evaluate) at 6n/9n/12n.
(b) Fresh, larger, never-used layouts (seeds 7000+n): 10 original checkpoints vs. the same checkpoints with
    kappa_h clamped to 0 (no optimisation) vs. hand rule; horizons 6n, 9n, 12n, 24n; connected/disconnected/mixed.
(c) Egress decomposition on 4^3 val_4: cumulative content leaving the target between 24 and 48 steps.
(d) Value-scale probe (values x3) to test whether the drop is driven by content-dependent gating (kappa_h).
Writes review/results/e2_review.json (summary statistics only)."""
import json
import time
from pathlib import Path
import numpy as np
import torch

import src.common  # noqa: F401
from src.face import IsoRule, face_mask
import cin_p2 as ref

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review/results/e2_review.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
rng_boot = np.random.default_rng(0)

with np.load(ROOT / "reference/phase2/p2_params/G_T-signed-R1-iso.npz", allow_pickle=False) as ck:
    ORIG = {k: ck[k].astype(np.float32) for k in ("aiso", "kap")}
CLAMP = {"aiso": ORIG["aiso"].copy(), "kap": ORIG["kap"].copy()}
CLAMP["kap"][:, 0] = 0.0
HAND = {"aiso": np.array([[-6., -6., 0., 0.]], np.float32), "kap": np.array([[0., -6.]], np.float32)}


def rollout(params, data, horizons, track_goal=False):
    """Returns signed relative error [n_models, N, len(horizons)], and goal traces if requested."""
    n_models, N = len(params["kap"]), len(data["cm"])
    T = lambda k, dt=torch.float32: torch.as_tensor(data[k], device=DEV, dtype=dt)
    goal = T("X").repeat(n_models, 1, 1, 1, 1)
    mass = T("inj")[:, 0].repeat(n_models, 1, 1, 1)
    valid = face_mask(T("cm")).repeat(n_models, 1, 1, 1, 1)
    tgt = T("tgt")[:, 0].repeat(n_models)
    scale = T("scale").repeat(n_models)
    p = tuple(torch.as_tensor(params[k], device=DEV).repeat_interleave(N, 0) for k in ("aiso", "kap"))
    rule = IsoRule(3).to(DEV)
    gates = torch.zeros_like(valid)
    errs, trace, egress_cum = [], [], torch.zeros_like(tgt)
    egress_trace = []
    g0 = goal[:, 0]
    with torch.no_grad():
        for t in range(1, max(horizons) + 1):
            out_frac = sum(g.relu() + (-g).relu().roll(1, a) for a, g in enumerate(gates.unbind(1), 1)).clamp(max=1)
            egress_cum = egress_cum + (mass * out_frac * g0).flatten(1).sum(1)
            gates, mass = rule(gates, mass, goal, valid, p)
            at_goal = (mass * g0).flatten(1).sum(1)
            if track_goal:
                trace.append(((at_goal - tgt) / scale).cpu().numpy())
                egress_trace.append((egress_cum / scale).cpu().numpy())
            if t in horizons:
                errs.append(((at_goal - tgt) / scale).cpu().numpy())
        assert torch.isfinite(mass).all()
    E = np.stack(errs, -1).reshape(n_models, N, len(horizons))
    if track_goal:
        return E, np.stack(trace, -1).reshape(n_models, N, -1), np.stack(egress_trace, -1).reshape(n_models, N, -1)
    return E


def groups(data):
    return {"all": np.ones(len(data["cm"]), bool), "connected": data["all_conn"],
            "disconnected": ~data["any_conn"], "mixed": data["any_conn"] & ~data["all_conn"]}


def boot_ci(x, n=2000):
    x = np.asarray(x, float)
    idx = rng_boot.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarise(E, data, horizons):
    ok = np.abs(E) <= 0.15
    res = {}
    for g, m in groups(data).items():
        if not m.any():
            res[g] = None
            continue
        per_seed = ok[:, m].mean(1)  # [models, H]
        res[g] = {"n": int(m.sum()), "mean": per_seed.mean(0).round(4).tolist(),
                  "min": per_seed.min(0).round(4).tolist(), "max": per_seed.max(0).round(4).tolist()}
    first = ok[..., 0]
    retained = (first & ok[..., -1]).sum() / max(first.sum(), 1)
    res["retained_6n_to_last"] = float(retained)
    res["horizons"] = list(horizons)
    return res, ok


def main():
    report = {"device": DEV, "torch": torch.__version__}
    t0 = time.time()

    # (a) Original JAX code path, original G-1 layouts and tolerance.
    archive = json.loads((ROOT / "reference/phase2/p2_suiteG_part0.json").read_text())
    arch = next(r for r in archive if r["model"] == "T-signed-R1-iso")["tests"]
    import jax.numpy as jnp
    P = {k: jnp.asarray(v) for k, v in ORIG.items()}
    replay = {}
    for n, N, seed, name in ((4, 256, 2, "val_4"), (6, 128, 3, "big_6"), (8, 64, 4, "big_8")):
        row = {}
        for mult in (6, 9, 12):
            data = ref.gen_deliver((n,) * 3, N, seed, T=mult * n)
            md = ref.P2Model((n,) * 3, rule="R1", iso=True)
            ok, _, _ = ref.evaluate(md, P, data, chunk=64)
            row[mult * n] = np.asarray(ok).round(5).tolist()
        replay[name] = {"per_seed": row, "mean": {k: float(np.mean(v)) for k, v in row.items()},
                        "max_delta_vs_archive_at_6n": float(np.abs(np.array(row[6 * n]) - np.array(arch[name]["success"])).max())}
    report["a_jax_replay"] = replay
    report["a_kappa_h_by_seed"] = ORIG["kap"][:, 0].round(4).tolist()
    d4 = np.array(replay["val_4"]["per_seed"][24]) - np.array(replay["val_4"]["per_seed"][48])
    report["a_drop_24_48_by_seed"] = d4.round(4).tolist()
    report["a_corr_kappa_h_vs_drop"] = float(np.corrcoef(ORIG["kap"][:, 0], d4)[0, 1])
    print("(a) done", round(time.time() - t0, 1), flush=True)

    # (b) Fresh layouts, larger samples.
    fresh = {}
    for n, N in ((4, 512), (6, 512), (8, 512), (12, 256)):
        data = ref.gen_deliver((n,) * 3, N, 7000 + n, T=1)
        H = [6 * n, 9 * n, 12 * n, 24 * n]
        row = {"composition": {g: int(m.sum()) for g, m in groups(data).items()}}
        oks = {}
        for label, params in (("original", ORIG), ("kappa_h_clamped", CLAMP), ("hand", HAND)):
            s, ok = summarise(rollout(params, data, H), data, H)
            row[label] = s
            oks[label] = ok
        # paired per-seed difference clamp - original over all samples, per horizon, with bootstrap over samples
        diff = oks["kappa_h_clamped"].astype(float) - oks["original"].astype(float)  # [10, N, H]
        row["paired_clamp_minus_original"] = {
            str(h): {"mean": float(diff[..., j].mean()), "seeds_improved": int((diff[..., j].mean(1) > 0).sum()),
                     "seeds_worse": int((diff[..., j].mean(1) < 0).sum()), "ci95_over_samples": boot_ci(diff[..., j].mean(0))}
            for j, h in enumerate(H)}
        fresh[n] = row
        print("(b)", n, round(time.time() - t0, 1), flush=True)
    report["b_fresh"] = fresh

    # (c) Egress decomposition on the Phase 2 val_4 layouts.
    data = ref.gen_deliver((4, 4, 4), 256, 2, T=1)
    E, trace, egress = rollout(ORIG, data, [24, 48], track_goal=True)
    ok = np.abs(E) <= 0.15
    lost = ok[..., 0] & ~ok[..., 1]
    kept = ok[..., 0] & ok[..., 1]
    report["c_egress"] = {
        "success_at_24_then_fail_at_48": int(lost.sum()), "success_at_both": int(kept.sum()),
        "fail_at_48_sign": {"negative(content lost)": int((E[..., 1][lost] < -0.15).sum()),
                            "positive(excess)": int((E[..., 1][lost] > 0.15).sum())},
        "mean_cum_egress_24_48_over_scale_lost": float((egress[..., 47] - egress[..., 23])[lost].mean()),
        "mean_cum_egress_24_48_over_scale_kept": float((egress[..., 47] - egress[..., 23])[kept].mean()),
        "mean_error_trajectory_lost_every_6": trace[lost][:, 5::6].mean(0).round(4).tolist(),
        "mean_error_trajectory_kept_every_6": trace[kept][:, 5::6].mean(0).round(4).tolist(),
    }
    Ec, _, egc = rollout(CLAMP, data, [24, 48], track_goal=True)
    okc = np.abs(Ec) <= 0.15
    report["c_egress"]["clamped"] = {"success_24": float(okc[..., 0].mean()), "success_48": float(okc[..., 1].mean()),
                                     "mean_cum_egress_24_48_over_scale": float((egc[..., 47] - egc[..., 23]).mean())}
    report["c_egress"]["original_success_24_48"] = [float(ok[..., 0].mean()), float(ok[..., 1].mean())]
    print("(c) done", round(time.time() - t0, 1), flush=True)

    # (d) Value-scale probe (Phase 2 values_x3 generator, seed 5) at 24 and 48 steps.
    probe = {}
    for vr, name in (((0.5, 1.5), "values_x1"), ((1.5, 4.5), "values_x3")):
        data = ref.gen_deliver((4, 4, 4), 256, 5, T=1, vrange=vr)
        probe[name] = {}
        for label, params in (("original", ORIG), ("kappa_h_clamped", CLAMP)):
            ok = np.abs(rollout(params, data, [24, 48])) <= 0.15
            probe[name][label] = {"24": float(ok[..., 0].mean()), "48": float(ok[..., 1].mean())}
    report["d_value_scale"] = probe
    report["seconds"] = round(time.time() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
