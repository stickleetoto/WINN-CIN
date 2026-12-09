"""cin_sparse.py -- R6: dense vs event-driven update of CIN-T (signed gates, rule R1 with cube symmetry), numpy.

The event-driven version recomputes a face only if one of its inputs changed by more than `thresh` in the previous
step, and transports content only from cells that hold content. Both versions are timed with the same library.
"""
import json, sys, time
import numpy as np
import cin_p2 as P2

RHO = 0.5


def dense_run(X, inj, cm, fm, T, a=6.0, k=6.0):
    S = np.zeros((3,) + X.shape, np.float32)
    H = np.zeros(X.shape, np.float32)
    relu = lambda x: np.maximum(x, 0.0)
    for t in range(T):
        H = H + inj[t]
        W = [x for ax in range(3) for x in (S[ax], -np.roll(S[ax], 1, axis=ax))]
        out_tot = sum(relu(w) for w in W)
        G = [-a * (out_tot - relu(w)) for w in W]
        pre = np.stack([-k * (X - np.roll(X, -1, axis=ax)) + 0.5 * (G[2 * ax] - np.roll(G[2 * ax + 1], -1, axis=ax)) for ax in range(3)])
        O = np.stack([relu(w) for w in W])
        pi = O / np.maximum(1.0, O.sum(0))
        f = pi * H
        Hn = H - f.sum(0)
        for ax in range(3):
            Hn = Hn + np.roll(f[2 * ax + 1], -1, axis=ax) + np.roll(f[2 * ax], 1, axis=ax)
        S = fm * ((1 - RHO) * S + RHO * np.tanh(pre))
        H = Hn
    return S, H


class Lattice:
    def __init__(self, n):
        self.n, self.N = n, n ** 3
        idx = np.arange(self.N).reshape(n, n, n)
        self.inc = np.zeros((self.N, 6), np.int64)        # face id of each of the 6 faces of a cell
        self.sgn = np.zeros((self.N, 6), np.float32)
        self.nbr = np.zeros((self.N, 6), np.int64)        # neighbour cell through each face
        for ax in range(3):
            self.inc[:, 2 * ax] = ax * self.N + idx.ravel()
            self.sgn[:, 2 * ax] = 1.0
            self.nbr[:, 2 * ax] = np.roll(idx, -1, axis=ax).ravel()
            self.inc[:, 2 * ax + 1] = ax * self.N + np.roll(idx, 1, axis=ax).ravel()
            self.sgn[:, 2 * ax + 1] = -1.0
            self.nbr[:, 2 * ax + 1] = np.roll(idx, 1, axis=ax).ravel()
        self.face_p = np.tile(idx.ravel(), 3)
        self.face_q = np.concatenate([np.roll(idx, -1, axis=ax).ravel() for ax in range(3)])
        self.face_slot = np.repeat(np.arange(3) * 2, self.N)


def event_run(lat, X, inj, cm, fm, T, a=6.0, k=6.0, thresh=0.0):
    N = lat.N
    S = np.zeros(3 * N, np.float32)
    H = np.zeros(N, np.float32)
    Xf, fmf = X.ravel(), fm.reshape(-1)
    drive0 = -k * (Xf[lat.face_p] - Xf[lat.face_q])
    dirty = np.nonzero((drive0 != 0) & (fmf > 0))[0]
    relu = lambda x: np.maximum(x, 0.0)
    n_face_updates = n_cell_transports = 0
    for t in range(T):
        if inj[t].any():
            H = H + inj[t].ravel()
        # transport from cells that hold content (uses the gates before this step's update)
        src = np.nonzero(H)[0]
        if len(src):
            O = relu(lat.sgn[src] * S[lat.inc[src]])
            f = O / np.maximum(1.0, O.sum(1, keepdims=True)) * H[src, None]
            Hn = H.copy()
            Hn[src] -= f.sum(1)
            np.add.at(Hn, lat.nbr[src].ravel(), f.ravel())
            n_cell_transports += len(src)
        else:
            Hn = H
        # gate update on dirty faces only
        if len(dirty):
            p, q, slot = lat.face_p[dirty], lat.face_q[dirty], lat.face_slot[dirty]
            cells, inv = np.unique(np.concatenate([p, q]), return_inverse=True)
            out_tot = relu(lat.sgn[cells] * S[lat.inc[cells]]).sum(1)
            s = S[dirty]
            Gp = -a * (out_tot[inv[:len(p)]] - relu(s))
            Gq = -a * (out_tot[inv[len(p):]] - relu(-s))
            new = fmf[dirty] * ((1 - RHO) * s + RHO * np.tanh(drive0[dirty] + 0.5 * (Gp - Gq)))
            ch = np.abs(new - s) > thresh
            S[dirty[ch]] = new[ch]
            n_face_updates += len(dirty)
            cc = np.concatenate([p[ch], q[ch]])
            dirty = np.unique(lat.inc[cc].ravel()) if len(cc) else cc
            dirty = dirty[fmf[dirty] > 0] if len(dirty) else dirty
        H = Hn
    return S.reshape((3,) + X.shape), H.reshape(X.shape), n_face_updates, n_cell_transports


def run(out='p2_sparse.json', sizes=(8, 16, 24, 32), n_samples=6):
    R = []
    for n in sizes:
        shape = (n, n, n)
        T = 12 * n
        data = P2.gen_deliver(shape, n_samples, seed=200 + n, T=T)
        lat = Lattice(n)
        edge = np.asarray(P2.L1.face_mask(shape, False))
        rec = {'n': n, 'T': T, 'samples': n_samples}
        td = 0.0
        outs = []
        for s in range(n_samples):
            cm = data['cm'][s]
            fm = np.stack([edge[ax] * cm * np.roll(cm, -1, axis=ax) for ax in range(3)]).astype(np.float32)
            t0 = time.perf_counter()
            Sd, Hd = dense_run(data['X'][s, 0], data['inj'][s], cm, fm, T)
            td += time.perf_counter() - t0
            outs.append((fm, Sd, Hd))
        rec['dense_seconds_per_sample'] = td / n_samples
        rec['dense_ns_per_cell_step'] = td / n_samples / T / n ** 3 * 1e9
        for th in (0.0, 1e-4, 1e-2):
            te, upd, trn, dS, dH, ok = 0.0, 0, 0, 0.0, 0.0, 0
            for s in range(n_samples):
                fm, Sd, Hd = outs[s]
                t0 = time.perf_counter()
                Se, He, nu, nt = event_run(lat, data['X'][s, 0], data['inj'][s], data['cm'][s], fm, T, thresh=th)
                te += time.perf_counter() - t0
                upd += nu
                trn += nt
                dS = max(dS, float(np.abs(Se - Sd).max()))
                dH = max(dH, float(np.abs(He - Hd).max()))
                y = float((He * data['R'][s, 0]).sum())
                ok += abs(y - data['tgt'][s, 0]) / data['scale'][s] <= P2.TOL
            rec[f'event_thresh_{th}'] = {'seconds_per_sample': te / n_samples, 'speedup_vs_dense': td / te,
                                         'face_updates_fraction': upd / (n_samples * T * 3 * n ** 3),
                                         'cell_transport_fraction': trn / (n_samples * T * n ** 3),
                                         'max_abs_gate_diff_vs_dense': dS, 'max_abs_content_diff_vs_dense': dH,
                                         'success_fraction': ok / n_samples}
        # same thing with a shorter horizon (activity still spreading)
        R.append(rec)
        json.dump(R, open(out, 'w'), indent=1)
        print(json.dumps(rec), flush=True)
    return R


if __name__ == '__main__':
    run()
