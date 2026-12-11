"""V2 independent checks for E1 (inference only, no training).

1. Re-hash official archives / checkpoints (read-only, from the dev checkout's local-data).
2. Full-set leakage: exact-duplicate inputs between maze train_9 / test_9 / test_33 and inside prefix 32-bit data.
3. Author checkpoints evaluated with the official get_predicted at many more test iterations than E1 used
   (E1 stopped at 4/30/60), on the same 8 instances and on the first 100 test instances.
4. Steady-state latency of the author checkpoints at the iteration counts that actually solve the unseen size.
Writes review/results/e1_review.json."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEV = Path(os.environ["DEV"])
DATA = DEV / "local-data"
sys.path[:0] = [str(DEV / "external/deep-thinking"), str(DEV / "external/easy-to-hard-data")]
from deepthinking import models  # noqa: E402
from deepthinking.utils.testing import get_predicted  # noqa: E402

torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
OUT = ROOT / "review/results/e1_review.json"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_hash(x):
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(len(x), -1)
    return [hashlib.sha1(r.tobytes()).hexdigest() for r in x]


def load(task, size, train):
    if task == "mazes":
        d = DATA / f"maze_data_{'train' if train else 'test'}_{size}"
        return np.load(d / "inputs.npy", allow_pickle=False), np.load(d / "solutions.npy", allow_pickle=False)
    d = DATA / "prefix_sums_data"
    x = torch.load(d / f"{size}_data.pth", weights_only=True).numpy()
    y = torch.load(d / f"{size}_targets.pth", weights_only=True).numpy()
    return x[:, None] - 0.5, y


def net_for(task):
    ck = torch.load(DATA / f"{task}_official.pth", weights_only=True, map_location="cpu")
    w = {k.removeprefix("module."): v for k, v in ck["net"].items()}
    dim = 2 if task == "mazes" else 1
    net = getattr(models, f"dt_net_recall_{dim}d")(width=w["projection.0.weight"].shape[0], in_channels=3 if dim == 2 else 1)
    net.load_state_dict(w, strict=True)
    return net.cuda().eval(), ck.get("epoch")


@torch.no_grad()
def accuracy_curve(net, task, x, y, iters, checkpoints, batch):
    correct = np.zeros(len(checkpoints), int)
    for s in range(0, len(x), batch):
        xb = torch.as_tensor(np.asarray(x[s:s + batch], np.float32), device="cuda")
        yb = torch.as_tensor(np.asarray(y[s:s + batch]), device="cuda").long().flatten(1)
        out = net(xb, iters_to_do=iters)  # [B, iters, 2, ...]
        for j, t in enumerate(checkpoints):
            pred = get_predicted(xb, out[:, t - 1], task)
            correct[j] += int((pred == yb).all(1).sum())
        del out
    return {str(t): int(c) for t, c in zip(checkpoints, correct)}


@torch.no_grad()
def latency(net, x, iters, reps=5):
    xb = torch.as_tensor(np.asarray(x, np.float32), device="cuda")
    net(xb, iters_to_do=iters)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        net(xb, iters_to_do=iters)
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t0))
    return {"iters": iters, "batch": len(xb), "median_ms": float(np.median(ts)), "all_ms": ts,
            "peak_increment_MiB": (torch.cuda.max_memory_allocated() - base) / 2**20}


def main():
    rep = {"device": torch.cuda.get_device_name(), "hashes": {}}
    for name in ("maze_data_train_9.tar.gz", "maze_data_test_9.tar.gz", "maze_data_test_33.tar.gz",
                 "prefix_sums_data.tar.gz", "mazes_official.pth", "prefix_sums_official.pth"):
        rep["hashes"][name] = sha(DATA / name)

    # Full-set leakage.
    tr, te, big = load("mazes", 9, True)[0], load("mazes", 9, False)[0], load("mazes", 33, False)[0]
    htr, hte = rows_hash(tr), rows_hash(te)
    rep["leakage"] = {"maze_train9_n": len(tr), "maze_test9_n": len(te), "maze_test33_n": len(big),
                      "maze_train9_internal_duplicates": len(htr) - len(set(htr)),
                      "maze_test9_in_train9": len(set(hte) & set(htr))}
    px = load("prefix_sums", 32, True)[0]
    hp = rows_hash(px)
    perm = torch.randperm(len(px), generator=torch.Generator().manual_seed(42)).numpy()
    cut = int(0.8 * len(px))
    a, b = {hp[i] for i in perm[:cut]}, {hp[i] for i in perm[cut:]}
    rep["leakage"].update(prefix32_n=len(px), prefix32_internal_duplicates=len(hp) - len(set(hp)),
                          prefix32_heldout_in_train_split=len(a & b))
    print("leakage", rep["leakage"], flush=True)

    # Author checkpoints at many iterations.
    cps = {"mazes": [30, 60, 100, 150, 200, 300, 400, 500], "prefix_sums": [30, 60, 100, 150, 200, 300, 500, 1000]}
    rep["official"] = {}
    for task, small, large, batch in (("mazes", 9, 33, 10), ("prefix_sums", 32, 512, 25)):
        net, epoch = net_for(task)
        xs, ys = load(task, small, False) if task == "mazes" else load(task, small, True)
        if task == "prefix_sums":  # same-size held-out instances from the official 32-bit file (last 20% of perm)
            sel = perm[cut:cut + 100]
            xs, ys = xs[sel], ys[sel]
        xl, yl = load(task, large, False)
        r = {"epoch": epoch, "params": sum(p.numel() for p in net.parameters())}
        r["same_size_first100"] = accuracy_curve(net, task, xs[:100], ys[:100], 60, [30, 60], batch)
        r["unseen_first8_as_E1"] = accuracy_curve(net, task, xl[:8], yl[:8], max(cps[task]), cps[task], 8)
        r["unseen_first100"] = accuracy_curve(net, task, xl[:100], yl[:100], max(cps[task]), cps[task], batch)
        r["latency_unseen_batch8"] = [latency(net, xl[:8], t) for t in (60, 300 if task == "mazes" else 500)]
        rep["official"][task] = r
        print(task, json.dumps(r), flush=True)
        del net
        torch.cuda.empty_cache()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
