import platform
import shutil
import subprocess
import sys
from pathlib import Path
import jax
import jaxlib
import jax.numpy as jnp
import numpy as np
import torch
from src.common import REFERENCE, save_json
from src.face import IsoRule, face_mask
import cin_p2 as ref

def check_device(device):
    jdevice = jax.devices("gpu" if device == "cuda" else "cpu")[0]
    with jax.default_device(jdevice), torch.no_grad():
        size = (4, 4, 4)
        rng = np.random.default_rng(3060)
        cm = (rng.random(size) > .20).astype("float32")
        initial = rng.normal(size=size).astype("float32") * cm
        x = (cm * (rng.random(size) > .8)).astype("float32")[None]
        model = ref.P2Model(size, rule="R1", iso=True)
        with np.load(REFERENCE/"p2_params/G_T-signed-R1-iso.npz") as ck:
            params = {k: jnp.asarray(v[0]) for k, v in ck.items()}
        rule = IsoRule(3).to(device)
        t = lambda a: torch.tensor(np.asarray(a).copy(), device=device)
        rule.aiso.copy_(t(params["aiso"]))
        rule.kap.copy_(t(params["kap"]))
        mask = face_mask(t(cm)[None])
        gates, mass = torch.zeros_like(mask), t(initial)[None]
        fm = ref.face_masks(jnp.asarray(cm), model.edge)
        state = jnp.zeros((3,)+size), jnp.asarray(initial), jnp.zeros((0,)+size)
        frozen = jnp.zeros(size)
        key = jax.random.PRNGKey(1)
        step = jax.jit(lambda s: model.step(params, s, x, frozen, cm, fm, key, 0.0))
        delta, drift, growth, masked = 0., 0., 0., 0.
        for i in range(8):
            old_l1 = mass.abs().sum().item()
            gates, mass = rule(gates, mass, t(x)[None], mask)
            state = step(state)
            if i == 0:
                first = (mass - t(initial)).abs().max().item()
            delta = max(delta, (gates[0]-t(state[0])).abs().max().item(), (mass[0]-t(state[1])).abs().max().item())
            drift = max(drift, abs(mass.sum().item()-float(initial.sum())))
            growth = max(growth, mass.abs().sum().item()-old_l1)
            masked = max(masked, (gates*(1-mask)).abs().max().item())
            if not torch.isfinite(mass).all() or not torch.isfinite(gates).all():
                raise FloatingPointError("Nonfinite state")
        if first != 0 or masked != 0 or max(delta, drift, growth) >= 2e-5:
            raise ArithmeticError(f"{device}: first={first}, masked={masked}, delta={delta}, drift={drift}, growth={growth}")
        # Adjacent source and target make the three-step transfer differentiable.
        route = ref.P2Model((2,1,1), rule="R1", iso=True)
        marker = jnp.array([0.,1.]).reshape(1,2,1,1)
        impulse = jnp.zeros((3,2,1,1)).at[0,0,0,0].set(1)
        def loss(p):
            values,_ = route.rollout(p,marker,impulse,jnp.ones((2,1,1)),marker,key)
            return (1-values[-1,0])**2
        before, gradient = jax.jit(jax.value_and_grad(loss))(params)
        updated = jax.tree_util.tree_map(lambda p,g: p-.01*g, params, gradient)
        after = float(loss(updated))
        if not np.isfinite(after) or not after < float(before):
            raise ArithmeticError("Single-update JAX smoke did not decrease the fixture loss")
        return dict(device=str(jdevice), max_reference_delta=delta, max_mass_drift=drift,
                    max_l1_increase=growth, masked_max=masked, first_content_delta=first,
                    jax_update_loss_before=float(before), jax_update_loss_after=after,
                    mass_checksum=mass.flatten().cpu().tolist(), gate_checksum=gates.flatten().cpu().tolist())

def main():
    a, b = check_device("cpu"), check_device("cuda")
    delta = max(float(np.abs(np.array(a.pop(k))-np.array(b.pop(k))).max()) for k in ("mass_checksum","gate_checksum"))
    assert delta < 2e-5
    report = dict(cpu=a, gpu=b, max_cpu_gpu_delta=delta, platform=platform.platform(),
                  python=sys.version.split()[0], torch=str(torch.__version__), cuda=torch.version.cuda,
                  jax=jax.__version__, jaxlib=jaxlib.__version__, gpu_name=torch.cuda.get_device_name(),
                  wsl_meminfo=Path("/proc/meminfo").read_text().splitlines()[0], disk_free_bytes=shutil.disk_usage(".").free,
                  gpu_snapshot=subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi",
                  "--query-gpu=driver_version,memory.total,memory.used,utilization.gpu","--format=csv"],text=True).strip())
    save_json("experiments/d0.json", report)
    print(report)

if __name__ == "__main__":
    main()
