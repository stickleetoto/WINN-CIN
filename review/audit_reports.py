"""V0: recompute every headline number of PHASE3_DEVELOPMENT_REPORT.md from the committed raw JSON.
Read-only: loads experiments/*.json and reference/phase2/*.json, prints a compact audit."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "experiments"


def e1():
    r = json.loads((E / "e1.json").read_text())
    print("E1 config", r["config"], r["device"], r["matmul_precision"], r["cudnn_tf32"])
    for task in ("mazes", "prefix_sums"):
        t = r[task]
        print(f"[{task}] oracle", {k: (v["correct"], v["count"], v["input_shape"]) for k, v in t["oracle"].items()})
        for kind, v in t["variants"].items():
            acc = {g: [(m["steps"], m["exact_count"]) for m in rows] for g, rows in v["results"].items()}
            lat = {g: [(m["steps"], round(float(np.median(m["batch_latency_ms"])), 2),
                        round(m["peak_increment_bytes"] / 2**20, 2)) for m in rows] for g, rows in v["results"].items()}
            print(f"  {kind}: params={v['params']} losses={[round(x, 4) for x in v['losses']]}")
            print(f"    exact={acc}")
            print(f"    unseen median_ms/peakMiB={lat['unseen_size']}")
        o = t["official_pretrained"]
        print(f"  official width={o['width']} epoch={o['epoch']} params={o['params']}")
        for g, rows in o["results"].items():
            print(f"    {g}: {[(m['steps'], m['exact_count'], m['count']) for m in rows]}")


def e2():
    r = json.loads((E / "e2.json").read_text())
    print("E2 config", r["config"])
    for name, v in r["phase2_replay"].items():
        rows = [(c["steps"], round(100 * c["success_rate"], 3)) for c in v["curve"]]
        print(f"  replay {name}: max_seed_delta={v['max_seed_rate_delta']} curve={rows}")
    base = r["baseline"]
    for label in ("ten_checkpoints", "hand", "seed0_clamped_no_updates"):
        for n, curve in base[label].items():
            print(f"  {label} {n}^3:", [(c["steps"], sum(c["successes_by_seed"]), c["count_per_seed"] * len(c["successes_by_seed"]),
                                         c["retained_continuously"], c["initially_successful"],
                                         {g: (d["examples"], sum(d["success_by_seed"])) for g, d in c["groups"].items()})
                                        for c in curve])
    seed0 = {n: [c["successes_by_seed"][0] for c in curve] for n, curve in base["ten_checkpoints"].items()}
    print("  seed-0 original checkpoint, no fine-tune:", seed0)
    orig = np.load(ROOT / "reference/phase2/p2_params/G_T-signed-R1-iso.npz", allow_pickle=False)
    print("  original seed0 aiso", orig["aiso"][0].tolist(), "kap", orig["kap"][0].tolist())
    print("  all-seed kap[:,0] (kappa_h)", np.round(orig["kap"][:, 0], 3).tolist())
    for arm, v in r["pilots"].items():
        p = v["parameters"]
        da = np.abs(np.array(p["aiso"][0]) - orig["aiso"][0]).max()
        dk = np.abs(np.array(p["kap"][0]) - orig["kap"][0]).max()
        ev = {n: [c["successes_by_seed"][0] for c in curve] for n, curve in v["evaluation"].items()}
        print(f"  pilot {arm}: max|d aiso|={da:.4g} max|d kap|={dk:.4g} horizons={[h['horizon'] for h in v['training']]}"
              f" losses={[round(h['loss'], 5) for h in v['training']]} eval={ev}")


def e3():
    rows = json.loads((E / "e3.json").read_text())
    for row in rows:
        print("E3", row["kind"], row["width"], "lr", row["lr"], "updates", row["updates"], "params", row["parameters"],
              "val", row["validation_success"], "n", row["validation_count"], "sec", round(row["train_seconds_including_compile"], 2))


if __name__ == "__main__":
    e1(); e2(); e3()
