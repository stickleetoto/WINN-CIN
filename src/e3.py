"""Original JAX controls. Default run is a validation-only two-update smoke."""
import argparse
import json
import time
import jax
import numpy as np
from src.common import ROOT, save_json
from src.tasks import assert_disjoint
import cin_p2 as ref

def trial(kind, width, lr, seeds, updates, cfg, device):
    smoke = cfg["smoke"]
    n = smoke["grid"]
    ntrain = 64 if updates <= smoke["updates"] else 2048
    train = ref.gen_deliver((n,)*3,ntrain,3101,T=smoke["horizon"])
    valid = ref.gen_deliver((n,)*3,16 if ntrain == 64 else 256,3102,T=smoke["horizon"])
    assert_disjoint([np.concatenate((d["X"],d["cm"][:,None],d["inj"][:,:1]),1) for d in (train,valid)])
    model_kind = "T" if kind == "hand" else kind
    model = ref.P2Model((n,)*3,kind=model_kind,rule="R1" if model_kind == "T" else "none",
                       iso=model_kind == "T",M=4 if kind == "NCA" else 3,hidden=width)
    start = time.perf_counter()
    if kind == "hand":
        params = {k:v[None] for k,v in ref.handbuilt_path_params().items()}
        losses = []
    else:
        params, losses = ref.train(model,train,iters=updates,batch=smoke["batch"],lr=lr,n_seeds=seeds,seed0=0)
    jax.block_until_ready(params)
    train_seconds = time.perf_counter()-start
    if not all(np.isfinite(np.asarray(v)).all() for v in params.values()) or not np.isfinite(losses).all():
        raise FloatingPointError(kind)
    rates,errors,_ = ref.evaluate(model,params,valid,chunk=4)
    if not np.isfinite(errors).all():
        raise FloatingPointError(kind)
    first = {k:v[0] for k,v in params.items()}
    return dict(kind=kind,width=width,lr=lr,seeds=len(rates),device=str(device),
                updates=0 if kind=="hand" else updates,train_seconds_including_compile=train_seconds,
                training_examples_seen=0 if kind=="hand" else updates*smoke["batch"],
                validation_count=len(valid["X"]), state_per_cell=model.state_floats_per_cell(),
                parameters=model.n_params(first), losses=losses, validation_success=rates.tolist(),
                validation_mean_error=errors.tolist())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",choices=["cNCA","NCA","Tstateless","T","hand"])
    p.add_argument("--width",type=int,default=8)
    p.add_argument("--lr",type=float,default=.003)
    p.add_argument("--updates",type=int,default=2)
    p.add_argument("--seeds",type=int,default=1)
    p.add_argument("--out",default="experiments/e3.json")
    args=p.parse_args()
    cfg=json.loads((ROOT/"configs/e3.json").read_text())
    variants = [(args.candidate,args.width)] if args.candidate else [
        ("cNCA",8),("cNCA",16),("NCA",8),("Tstateless",8),("T",8),("hand",8)]
    gpu=jax.devices("gpu")[0]
    rows=[]
    with jax.default_device(gpu):
        for kind,width in variants:
            rows.append(trial(kind,width,args.lr,args.seeds,args.updates,cfg,gpu))
            save_json(args.out,rows)
            print(kind,width,rows[-1]["validation_success"],flush=True)

if __name__ == "__main__":
    main()
