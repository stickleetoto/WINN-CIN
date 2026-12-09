"""Official DT and local CIN adapter on identical subsets of the official data."""
import hashlib
import json
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.common import ROOT, save_json
from src.face import AlgorithmAdapter
from src.tasks import assert_disjoint, exact_rows, maze_target, prefix_target

sys.path[:0] = [str(ROOT/"external/deep-thinking"), str(ROOT/"external/easy-to-hard-data")]
from deepthinking import models
from deepthinking.utils.training import get_output_for_prog_loss
from deepthinking.utils.testing import get_predicted

def data_arrays(task, size, train):
    root = ROOT / "local-data"
    if task == "mazes":
        folder = root / f"maze_data_{'train' if train else 'test'}_{size}"
        return tuple(np.load(folder/name, mmap_mode="r", allow_pickle=False) for name in ("inputs.npy", "solutions.npy"))
    folder = root / "prefix_sums_data"
    x, y = [torch.load(folder/f"{size}_{key}.pth", weights_only=True).numpy() for key in ("data","targets")]
    return x[:, None] - 0.5, y

def prepare(task):
    small, large = (9,33) if task == "mazes" else (32,512)
    train = data_arrays(task, small, True)
    perm = torch.randperm(len(train[0]), generator=torch.Generator().manual_seed(42)).numpy()
    cut = int(len(perm)*0.8)
    def subset(pair, inds):
        return np.asarray(pair[0][inds], dtype=np.float32), np.asarray(pair[1][inds], dtype=np.int64)
    groups = {"train": subset(train, perm[:32]), "validation": subset(train, perm[cut:cut+8])}
    if task == "mazes":
        groups["same_size"] = subset(data_arrays(task, small, False), np.arange(8))
    else:
        groups["same_size"] = subset(train, perm[cut+8:cut+16])
    groups["unseen_size"] = subset(data_arrays(task, large, False), np.arange(8))
    assert_disjoint([x for x,y in groups.values()])
    oracle = {}
    for name, (x, y) in groups.items():
        begin = time.perf_counter()
        output = np.stack([maze_target(v) if task == "mazes" else prefix_target(v[0]) for v in x])
        elapsed = time.perf_counter()-begin
        ok = exact_rows(output, y)
        if not ok.all():
            raise ValueError(f"{name} oracle mismatch: {ok.sum()}/{len(ok)}")
        oracle[name] = dict(count=len(y), correct=int(ok.sum()), cpu_ms_per_instance=1000*elapsed/len(y),
                            input_shape=list(x.shape), inputs_sha256=hashlib.sha256(x.tobytes()).hexdigest())
    return {k: (torch.as_tensor(x,device="cuda"),torch.as_tensor(y,device="cuda")) for k,(x,y) in groups.items()}, oracle

def loss(logits, x, target, task):
    per_site = F.cross_entropy(logits, target, reduction="none")
    return per_site[x.amax(1) > 0].mean() if task == "mazes" else per_site.mean()

def measure(net, x, y, task, steps):
    net.eval()
    with torch.no_grad():
        net(x, iters_to_do=steps)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            logits = net(x, iters_to_do=steps)
            torch.cuda.synchronize()
            durations.append(1000*(time.perf_counter()-start))
            del logits
        peak = torch.cuda.max_memory_allocated() - base
        logits = net(x, iters_to_do=steps)[:, -1]
        pred = get_predicted(x, logits, task)
        ok = (pred == y.flatten(1)).all(1)
        return dict(steps=steps, exact_count=int(ok.sum()), count=len(x), batch_latency_ms=durations,
                    peak_increment_bytes=peak, base_allocated_bytes=base)

def run(task, cfg):
    groups, oracle = prepare(task)
    dim = 2 if task == "mazes" else 1
    out = {"oracle": oracle, "variants": {}}
    for kind in ("dt", "dt_recall_progressive", "cin_adapter"):
        torch.manual_seed(cfg["seed"])
        random.seed(cfg["seed"])
        if kind == "cin_adapter":
            net = AlgorithmAdapter(dim)
        else:
            name = "dt_net_" + ("recall_" if kind == "dt_recall_progressive" else "") + f"{dim}d"
            net = getattr(models, name)(width=cfg["dt_width"], in_channels=3 if dim == 2 else 1)
        net = net.cuda().train()
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
        generator = torch.Generator().manual_seed(cfg["seed"]+1)
        curve = []
        alpha = (0.01 if dim == 2 else 1.) if kind == "dt_recall_progressive" else 0.
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(cfg["updates"]):
            ix = torch.randperm(32, generator=generator)[:cfg["batch"]]
            x,y = (v[ix] for v in groups["train"])
            logits,_ = net(x, iters_to_do=cfg["train_steps"])
            value = (1 - alpha)*loss(logits,x,y,task)
            if alpha:
                progressive,_ = get_output_for_prog_loss(x, cfg["train_steps"], net)
                value = value + alpha*loss(progressive,x,y,task)
            opt.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            curve.append(float(value.detach()))
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        results = {g:[measure(net,x,y,task,t) for t in cfg["eval_steps"]] for g,(x,y) in groups.items() if g != "train"}
        out["variants"][kind] = dict(params=sum(p.numel() for p in net.parameters()), losses=curve,
                                     train_seconds=seconds, alpha=alpha, results=results)
    del net, opt, logits, value
    path = ROOT / f"local-data/{task}_official.pth"
    expected = {"mazes":"0e81e4682ec206883be635ebc348043bf17a3bd27999abb9d2cc95b946cd0458",
                "prefix_sums":"081b44d4ff2f08354e7dd68372d5c1afd63aa1596d25b6f560c73ebae54e53c6"}
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[task]:
        raise ValueError("Official checkpoint hash mismatch")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    weights = {k.removeprefix("module."):v for k,v in checkpoint["net"].items()}
    width = weights["projection.0.weight"].shape[0]
    net = getattr(models,f"dt_net_recall_{dim}d")(width=width,in_channels=3 if dim==2 else 1)
    net.load_state_dict(weights,strict=True)
    net.cuda()
    out["official_pretrained"] = dict(width=width, epoch=checkpoint["epoch"], sha256=expected[task],
        params=sum(p.numel() for p in net.parameters()),
        results={g:[measure(net,x,y,task,t) for t in (4,30,60)] for g,(x,y) in groups.items()
                 if g in ("same_size","unseen_size")})
    return out

if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    cfg = json.loads((ROOT/"configs/e1.json").read_text())
    result = {"config":cfg, "device":torch.cuda.get_device_name(), "torch":str(torch.__version__),
              "matmul_precision":torch.get_float32_matmul_precision(),"cudnn_tf32":torch.backends.cudnn.allow_tf32}
    for task in ("mazes","prefix_sums"):
        result[task] = run(task,cfg)
        save_json(ROOT/"experiments/e1.json", result)
        print(task, "complete", flush=True)
