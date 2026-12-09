"""Paired horizon pilots and checkpoint evaluation on the Phase 2 delivery task."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch

from src.common import ROOT, REFERENCE, save_json
from src.face import IsoRule, face_mask
from src.tasks import assert_disjoint
import cin_p2 as ref

ARMS = ("fixed", "random", "tail", "progressive", "fixed_kh0")

def read_config():
    return json.loads((ROOT/"configs/pilot.json").read_text())

def initial(device):
    with np.load(REFERENCE/"p2_params/G_T-signed-R1-iso.npz", allow_pickle=False) as ck:
        return {k: torch.from_numpy(v.copy()).to(device) for k,v in ck.items()}

def delivery(n, count, seed):
    return ref.gen_deliver((n,)*3, count, seed, T=1)

def fingerprint(data):
    return np.concatenate((data["cm"][:,None], data["X"], data["inj"]), 1)

def tensors(data, device, indices):
    def get(k):
        return torch.as_tensor(data[k][indices], device=device)
    return get("X"), get("inj")[:,0], face_mask(get("cm")), get("tgt")[:,0], get("scale")

def differences(mass, goal, target, scale):
    return ((mass*goal[:,0]).flatten(1).sum(1) - target)/scale

def clamp_control(weights):
    clamped = {k:v[:1].clone() for k,v in weights.items()}
    clamped["kap"][0,0] = 0
    return clamped

def fit(arm, cfg, path, device="cuda", stop_after=None):
    if arm not in ARMS:
        raise ValueError(arm)
    cfg_key = hashlib.sha256(json.dumps([cfg,arm], sort_keys=True).encode()).hexdigest()
    model = IsoRule(3).to(device)
    orig = initial(device)
    with torch.no_grad():
        model.aiso.copy_(orig["aiso"][0])
        model.kap.copy_(orig["kap"][0])
        if arm == "fixed_kh0":
            model.kap[0] = 0
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    path = Path(path)
    past = []
    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        if ck["config_hash"] != cfg_key:
            raise ValueError("Checkpoint/config mismatch")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        past = ck["history"]
    data = delivery(cfg["grid"], cfg["train_count"], cfg["train_seed"])
    for step in range(len(past), min(cfg["updates"], stop_after or cfg["updates"])):
        indices = np.random.default_rng([cfg["seed"],step]).choice(cfg["train_count"], cfg["batch"], replace=False)
        horizons = np.random.default_rng([cfg["seed"],step,1])
        length = cfg["fixed_steps"]
        if arm == "random":
            length = int(horizons.integers(cfg["random_min"],cfg["random_max"]+1))
        goal, mass, valid, target, scale = tensors(data,device,indices)
        original = mass
        gates = torch.zeros_like(valid)
        losses = []
        start = time.perf_counter()
        for t in range(1,length+1):
            gates,mass = model(gates,mass,goal,valid)
            if t == length or (arm == "tail" and t > length-cfg["tail"]):
                losses.append(differences(mass,goal,target,scale).square().mean())
        value = torch.stack(losses).mean()
        segment = None
        if arm == "progressive":
            n = int(horizons.integers(length))
            k = int(horizons.integers(1,length-n+1))
            gates,mass = torch.zeros_like(valid), original
            with torch.no_grad():
                for _ in range(n):
                    gates,mass = model(gates,mass,goal,valid)
            for _ in range(k):
                gates,mass = model(gates,mass,goal,valid)
            value = .5*value + .5*differences(mass,goal,target,scale).square().mean()
            segment = [n,k]
        optimizer.zero_grad()
        value.backward()
        if arm == "fixed_kh0":
            model.kap.grad[0] = 0
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        loss = float(value.detach())
        if not np.isfinite(loss):
            raise FloatingPointError(arm)
        past.append(dict(step=step+1, horizon=length, segment=segment, loss=loss, seconds=time.perf_counter()-start))
        path.parent.mkdir(parents=True,exist_ok=True)
        temp = path.with_suffix(".tmp")
        torch.save(dict(config_hash=cfg_key, model=model.state_dict(), optimizer=optimizer.state_dict(), history=past), temp)
        os.replace(temp,path)
    return model,past

@torch.no_grad()
def evaluate(model, parameters, data, horizons, device):
    # One copy of the same input batch per checkpoint for paired seed comparisons.
    count = len(data["cm"])
    n_models = len(parameters["kap"])
    idx = np.tile(np.arange(count),n_models)
    goal,mass,valid,target,scale = tensors(data,device,idx)
    params = tuple(parameters[k].repeat_interleave(count,dim=0) for k in ("aiso","kap"))
    gates = torch.zeros_like(valid)
    total = mass.flatten(1).sum(1)
    masks = dict(connected=data["all_conn"], disconnected=~data["any_conn"],
                 mixed=data["any_conn"] & ~data["all_conn"])
    results = []
    kept = first = None
    peak_drift = 0.
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(1,max(horizons)+1):
        previous = mass
        old_gates = gates
        gates,mass = model(gates,mass,goal,valid,params)
        if step >= min(horizons):
            error = differences(mass,goal,target,scale)
            success = error.abs() <= .15
            if first is None:
                first = success.clone()
                kept = success.clone()
            kept &= success
        if step not in horizons:
            continue
        err = error.reshape(n_models,count).cpu().numpy()
        if not np.isfinite(err).all() or not torch.isfinite(gates).all():
            raise FloatingPointError("Nonfinite trajectory")
        ok = abs(err) <= .15
        peak_drift = max(peak_drift,float((mass.flatten(1).sum(1)-total).abs().max()))
        outward = sum(g.relu() + (-g).relu().roll(1,a) for a,g in enumerate(old_gates.unbind(1),1))
        egress = (previous * outward.clamp(max=1) * goal[:,0]).flatten(1).sum(1)/scale
        results.append(dict(steps=step, successes_by_seed=ok.sum(1).tolist(), count_per_seed=count,
                       success_rate=float(ok.mean()), mean_abs_error=float(abs(err).mean()),
                       retained_continuously=int(kept.sum()), initially_successful=int(first.sum()),
                       goal_outflow_over_scale=float(egress.mean()), max_sampled_mass_drift=peak_drift,
                       elapsed_batch_s=time.perf_counter()-start,
                       groups={g:dict(examples=int(m.sum()),success_by_seed=ok[:,m].sum(1).tolist()) for g,m in masks.items()},
                       signed_relative_error=err.tolist()))
    if peak_drift > 1e-4:
        raise ArithmeticError(f"Mass drift {peak_drift}")
    return results

def run(cfg, device):
    test = {n:delivery(n,cfg["eval_count"],cfg["eval_seed"]+n) for n in cfg["eval_sizes"]}
    val = delivery(cfg["grid"],cfg["val_count"],cfg["val_seed"])
    train = delivery(cfg["grid"],cfg["train_count"],cfg["train_seed"])
    assert_disjoint([fingerprint(train), fingerprint(val), fingerprint(test[cfg["grid"]])])
    original = initial(device)
    rule = IsoRule(3).to(device)
    report = {"config":cfg, "device":device, "initialization":"Phase 2 learned seed index 0 for all fine-tunes",
              "baseline":{}, "pilots":{}}
    def curves(weights):
        return {str(n):evaluate(rule,weights,d,[6*n,9*n,12*n],device) for n,d in test.items()}
    report["baseline"]["ten_checkpoints"] = curves(original)
    # Same generators, data seeds and sample counts as Phase 2 G-1. Keep the
    # longer-horizon re-evaluation separate from the newly seeded pilot.
    archive = json.loads((REFERENCE/"p2_suiteG_part0.json").read_text())
    archived = next(row for row in archive if row["model"] == "T-signed-R1-iso")["tests"]
    report["phase2_replay"] = {}
    for n,count,seed,name in [(4,256,2,"val_4"),(6,128,3,"big_6"),(8,64,4,"big_8")]:
        replay = evaluate(rule,original,delivery(n,count,seed),[6*n,9*n,12*n],device)
        rates = np.array(replay[0]["successes_by_seed"])/count
        report["phase2_replay"][name] = dict(data_seed=seed,curve=replay,
            max_seed_rate_delta=float(abs(rates-np.array(archived[name]["success"])).max()))
    hand = {"aiso":torch.tensor([[-6.,-6.,0.,0.]],device=device),"kap":torch.tensor([[0.,-6.]],device=device)}
    report["baseline"]["hand"] = curves(hand)
    # Follow-up diagnostic: isolate clamping from optimization of the remaining coefficients.
    report["baseline"]["seed0_clamped_no_updates"] = curves(clamp_control(original))
    report["clamp_comparison"] = "Post-hoc, seed index 0, same development layouts, no optimizer updates."
    save_json(ROOT/"experiments/e2.json",report)
    for arm in ARMS:
        fitted,log = fit(arm,cfg,ROOT/f"checkpoints/e2/{arm}.pt",device)
        weights = {k:getattr(fitted,k).detach()[None] for k in ("aiso","kap")}
        report["pilots"][arm] = dict(training=log, parameters={k:v.tolist() for k,v in weights.items()},
                    validation=evaluate(rule,weights,val,[24,36,48],device), evaluation=curves(weights))
        save_json(ROOT/"experiments/e2.json",report)
        print(arm, "complete", flush=True)
    return report

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    run(read_config(),args.device)
