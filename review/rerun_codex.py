"""Re-execute the candidate's own D0/E1/E2/E3 code paths with outputs redirected to $SCRATCH (never experiments/),
then diff against the committed raw JSON. Usage: bash review/run.sh review/rerun_codex.py {d0|d0default|e1|e2}"""
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEV = Path(os.environ["DEV"])
SCRATCH = Path(os.environ["SCRATCH"]) / "rerun"
SCRATCH.mkdir(parents=True, exist_ok=True)
RES = ROOT / "review/results"


def d0():
    from src.dynamics_check import check_device
    out = {}
    for dev in ("cpu", "cuda"):
        try:
            r = check_device(dev)
            r.pop("mass_checksum"), r.pop("gate_checksum")
            out[dev] = r
        except Exception as e:  # noqa: BLE001
            out[dev] = {"error": repr(e)}
    out["JAX_DEFAULT_MATMUL_PRECISION"] = os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")
    print(json.dumps(out, indent=1))
    return out


def e1():
    import torch
    sys.path[:0] = [str(DEV / "external/deep-thinking"), str(DEV / "external/easy-to-hard-data")]
    import src.e1 as e1mod
    e1mod.ROOT = DEV  # read official data/checkpoints from the dev checkout (read-only); run() itself writes nothing
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    cfg = json.loads((ROOT / "configs/e1.json").read_text())
    committed = json.loads((ROOT / "experiments/e1.json").read_text())
    diff = {}
    for task in ("mazes", "prefix_sums"):
        r = e1mod.run(task, cfg)
        for kind, v in r["variants"].items():
            c = committed[task]["variants"][kind]
            exact_same = all(a["exact_count"] == b["exact_count"] for g in v["results"]
                             for a, b in zip(v["results"][g], c["results"][g]))
            diff[f"{task}/{kind}"] = {"exact_counts_identical": exact_same,
                                      "max_abs_loss_diff": float(np.abs(np.array(v["losses"]) - np.array(c["losses"])).max()),
                                      "median_latency_ms_unseen_8": float(np.median(v["results"]["unseen_size"][-1]["batch_latency_ms"])),
                                      "committed_median_latency_ms_unseen_8": float(np.median(c["results"]["unseen_size"][-1]["batch_latency_ms"]))}
        o, c = r["official_pretrained"]["results"], committed[task]["official_pretrained"]["results"]
        diff[f"{task}/official"] = {g: [(a["steps"], a["exact_count"], b["exact_count"]) for a, b in zip(o[g], c[g])] for g in o}
    print(json.dumps(diff, indent=1))
    return diff


def e2():
    import src.e2 as e2mod
    cfg = e2mod.read_config()  # read config from the review checkout before redirecting outputs
    e2mod.ROOT = SCRATCH / "e2"  # experiments/e2.json and checkpoints/e2/*.pt land in scratch
    (SCRATCH / "e2").mkdir(exist_ok=True)
    for f in (SCRATCH / "e2/checkpoints/e2").glob("*.pt") if (SCRATCH / "e2/checkpoints/e2").exists() else []:
        f.unlink()  # fresh start: resume logic would otherwise reuse a previous scratch run
    import torch
    rep = e2mod.run(cfg, "cuda" if torch.cuda.is_available() else "cpu")
    committed = json.loads((ROOT / "experiments/e2.json").read_text())

    def counts(curves):
        return {n: [c["successes_by_seed"] for c in v] for n, v in curves.items()}
    out = {"baseline_identical": counts(rep["baseline"]["ten_checkpoints"]) == counts(committed["baseline"]["ten_checkpoints"]),
           "clamp_identical": counts(rep["baseline"]["seed0_clamped_no_updates"]) == counts(committed["baseline"]["seed0_clamped_no_updates"]),
           "pilots": {}}
    for arm, v in rep["pilots"].items():
        c = committed["pilots"][arm]
        out["pilots"][arm] = {"eval_identical": counts(v["evaluation"]) == counts(c["evaluation"]),
                              "max_param_diff": max(float(np.abs(np.array(v["parameters"][k]) - np.array(c["parameters"][k])).max())
                                                    for k in ("aiso", "kap")),
                              "loss_diff": float(np.abs(np.array([h["loss"] for h in v["training"]]) -
                                                        np.array([h["loss"] for h in c["training"]])).max())}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    result = {"d0": d0, "d0default": d0, "e1": e1, "e2": e2}[which]()
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"rerun_{which}.json").write_text(json.dumps(result, indent=1))
