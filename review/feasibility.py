"""V3/V4: how many steps does delivery physically need? Hand rule success vs t, and BFS path-length statistics.
A training horizon shorter than the arrival time asks the model for an impossible target.
Writes review/results/feasibility.json."""
import json
from collections import deque
from pathlib import Path
import numpy as np
import torch

import src.common  # noqa: F401
from src.face import IsoRule, face_mask
import cin_p2 as ref

ROOT = Path(__file__).resolve().parents[1]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def bfs_max_dist(cm, tgt, srcs):
    dist = {tgt: 0}
    q = deque([tgt])
    while q:
        p = q.popleft()
        for a in range(3):
            for d in (-1, 1):
                r = list(p); r[a] += d; r = tuple(r)
                if all(0 <= r[i] < cm.shape[i] for i in range(3)) and cm[r] and r not in dist:
                    dist[r] = dist[p] + 1
                    q.append(r)
    ds = [dist[s] for s in srcs if s in dist]
    return max(ds) if ds else None


def main():
    out = {}
    rule = IsoRule(3).to(DEV)
    hand = (torch.tensor([[-6., -6., 0., 0.]], device=DEV), torch.tensor([[0., -6.]], device=DEV))
    for n, N in ((4, 1024), (6, 512), (8, 512), (12, 256)):
        d = ref.gen_deliver((n,) * 3, N, 9100 + n, T=1)
        T = lambda k: torch.as_tensor(d[k], device=DEV)
        goal, mass, valid = T("X"), T("inj")[:, 0], face_mask(T("cm"))
        tgt, scale = T("tgt")[:, 0], T("scale")
        p = tuple(x.repeat(N, 1) for x in hand)
        gates = torch.zeros_like(valid)
        curve = {}
        first_ok = np.full(N, -1)
        with torch.no_grad():
            for t in range(1, 12 * n + 1):
                gates, mass = rule(gates, mass, goal, valid, p)
                ok = ((((mass * goal[:, 0]).flatten(1).sum(1) - tgt) / scale).abs() <= .15).cpu().numpy()
                first_ok[(first_ok < 0) & ok] = t
                if t % max(1, n) == 0 or t in (12, 16, 20):
                    curve[t] = float(ok.mean())
        dists = []
        for s in range(N):
            if not d["any_conn"][s]:
                continue
            cm = d["cm"][s] > 0
            tg = tuple(np.argwhere(d["X"][s, 0] > 0)[0])
            srcs = [tuple(x) for x in np.argwhere(d["inj"][s, 0] != 0)]
            m = bfs_max_dist(cm, tg, srcs)
            if m is not None:
                dists.append(m)
        conn = d["any_conn"]
        ratio = first_ok[conn] / np.maximum(np.array([0] * 0 + dists), 1) if len(dists) == conn.sum() else None
        out[f"{n}^3"] = {"hand_success_by_step": curve,
                         "first_success_step_pct": {q: float(np.percentile(first_ok[conn & (first_ok > 0)], q)) for q in (50, 90, 99, 100)},
                         "never_within_12n": int(((first_ok < 0) & conn).sum()),
                         "bfs_max_source_distance_pct": {q: float(np.percentile(dists, q)) for q in (50, 90, 99, 100)},
                         "first_success_over_bfs_distance_median": float(np.median(ratio)) if ratio is not None else None}
        print(n, json.dumps(out[f"{n}^3"]), flush=True)
    (ROOT / "review/results/feasibility.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
